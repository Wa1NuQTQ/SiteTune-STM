"""Read historical U-Net weights and predict instance masks on local STM scans."""
from __future__ import annotations

from io import BytesIO
from math import isfinite
from pickle import UnpicklingError

import cv2 as cv
import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
from torch.nn import functional as F

from sitetune_stm.ai.molecule_masks import MaskInstance


INPUT = 256
OFFSET_UNIT = 32.0  # Network displacement units in the 256-pixel model image.


def _channels(raw):
    """Level the scan and retain both whole-image and local contrast."""
    raw = np.asarray(raw, np.float64)
    valid = np.isfinite(raw)
    z = np.where(valid, raw, np.median(raw[valid]))
    z = cv.resize(z, (INPUT, INPUT), interpolation=cv.INTER_AREA)
    y, x = np.mgrid[-1:1:complex(INPUT), -1:1:complex(INPUT)]
    design = np.stack((x, y, np.ones_like(z)), axis=-1)[::4, ::4].reshape(-1, 3)
    heights = z[::4, ::4].ravel()
    weights = np.ones_like(heights)
    for _ in range(3):
        plane = np.linalg.lstsq(design * weights[:, None], heights * weights, rcond=None)[0]
        residual = heights - design @ plane
        scale = max(np.median(np.abs(residual - np.median(residual))) * 1.4826, np.finfo(float).tiny)
        weights = np.minimum(1, 2 * scale / (np.abs(residual) + np.finfo(float).tiny)) ** 0.5
    z = z - (plane[0]*x + plane[1]*y + plane[2])

    def contrast(channel):
        lo, hi = np.percentile(channel, [1, 99])
        return np.float32(np.clip((channel-lo) / max(hi-lo, 1e-30), 0, 1))

    return np.stack((contrast(z), contrast(z - cv.GaussianBlur(z, (0, 0), 12))), axis=-1)


def _block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.GroupNorm(4, outputs), nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.GroupNorm(4, outputs), nn.SiLU(),
    )


class _Network(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (16, 24, 36, 48, 72)
        self.enc = nn.ModuleList(_block(a, b) for a, b in zip((2, *channels[:-1]), channels))
        self.dec = nn.ModuleList(_block(a+b, b) for a, b in zip(channels[:0:-1], channels[-2::-1]))
        self.out = nn.Conv2d(channels[0], 4, 1)

    def forward(self, image):
        features = []
        for level, block in enumerate(self.enc):
            if level:
                image = F.max_pool2d(image, 2)
            image = block(image)
            features.append(image)
        for block, skip in zip(self.dec, features[-2::-1]):
            image = F.interpolate(image, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            image = block(torch.cat((image, skip), dim=1))
        return self.out(image)


class InstanceUNet:
    def __init__(self, data):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            checkpoint = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
            if checkpoint["pixels"] != INPUT:
                raise ValueError("Unexpected boundary model input size.")
            self.area, self.minor, self.major = (float(checkpoint[k]) for k in ("area","minor","major"))
            if not (isfinite(self.area) and self.area > 0 and 0 < self.minor <= self.major <= 2*INPUT):
                raise ValueError("Invalid molecular geometry in the boundary model.")
            self.net = _Network()
            self.net.load_state_dict(checkpoint["state"])
            if any(not parameter.isfinite().all() for parameter in self.net.parameters()):
                raise ValueError("Nonfinite boundary model weights.")
        except (RuntimeError, KeyError, TypeError, EOFError, UnpicklingError) as error:
            raise ValueError("Cannot parse the U-Net boundary model.") from error
        self.net.eval().to(self.device)

    @torch.inference_mode()
    def _fields(self, z):
        image = torch.from_numpy(_channels(z).transpose(2, 0, 1).copy()).to(self.device)
        batch = []
        for turns in range(4):
            rotated = torch.rot90(image, turns, (-2, -1))
            batch.extend((rotated, rotated.flip(-1)))
        fields = self.net(torch.stack(batch))
        fields[:, :2] = fields[:, :2].sigmoid()
        restored = []
        for index, field in enumerate(fields):
            turns = index//2
            if index % 2:
                field = field.flip(-1)
                field[2] = -field[2]
            field = torch.rot90(field, -turns, (-2, -1)).clone()
            # Inverse-transform the displacement vectors as well as their sample positions.
            for _ in range(turns):
                field[2:] = torch.stack((-field[3], field[2]))
            restored.append(field)
        return torch.stack(restored).mean(0).cpu().numpy()

    def predict(self, z, valid):
        fg, heat, vx, vy = self._fields(z)
        trusted = cv.resize(valid.astype("uint8"), (INPUT, INPUT), interpolation=cv.INTER_NEAREST).astype(bool)
        radius = max(2, round(self.minor*.7))
        peaks = (ndi.maximum_filter(heat, size=2*radius+1) == heat) & (heat>.32) & (fg>.28) & trusted
        centers_y, centers_x = np.where(peaks)
        y, x = np.where((fg>=.49) & trusted)
        if not len(x) or not len(centers_x):
            return []

        # Bound the size of the pixel-to-center distance matrix on dense noisy images.
        assignments = np.empty(len(x), np.int32)
        chunk = max(1, 1_000_000 // len(centers_x))
        for start in range(0, len(x), chunk):
            region = slice(start, start+chunk)
            xx, yy = x[region, None], y[region, None]
            votes_x = xx + OFFSET_UNIT*vx[yy, xx]
            votes_y = yy + OFFSET_UNIT*vy[yy, xx]
            distance = (votes_x-centers_x)**2 + (votes_y-centers_y)**2
            distance += .16*((xx-centers_x)**2 + (yy-centers_y)**2)
            assignments[region] = distance.argmin(axis=1)
        result = []
        for i, (cx, cy) in enumerate(zip(centers_x, centers_y)):
            keep = (assignments == i) & ((x-cx)**2 + (y-cy)**2 < (1.8*self.major)**2)
            instance = np.zeros(fg.shape, dtype=bool)
            instance[y[keep], x[keep]] = True
            components, count = ndi.label(instance)
            if not count:
                continue
            label = components[cy, cx] or np.argmax(np.bincount(components.ravel())[1:])+1
            support = components == label
            if support.sum() < max(5, .14*self.area):
                continue
            mask = cv.resize(support.astype("uint8"), (z.shape[1], z.shape[0]), interpolation=cv.INTER_NEAREST).astype(bool)
            mask &= valid
            if mask.any():
                result.append(MaskInstance(mask, float(heat[cy, cx])))
        return result
