"""Session mask predictors, image-quality checks and archived pixel-forest support."""
from dataclasses import dataclass
import gzip
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy import ndimage as ndi

from sitetune_stm.domain.scan import MAP_PIXELS


@dataclass(frozen=True, eq=False)
class MaskInstance:
    mask: np.ndarray
    score: float


class MoleculeImageQualityError(ValueError):
    """The scan contains insufficient usable signal to segment molecules."""


def normalized_image(raw, *, check_signal=False, allow_flat=False):
    z = np.asarray(raw, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] != z.shape[1] or z.shape[0] < 16:
        raise ValueError("Boundary detection requires a square local Z scan.")
    valid = np.isfinite(z)
    if valid.sum() < 16:
        raise MoleculeImageQualityError("Too few valid Z pixels.")
    values = z[valid]
    lo, hi = np.percentile(values, [1, 99])
    if hi <= lo:
        lo, hi = values.min(), values.max()
    if hi <= lo:
        if allow_flat:
            return np.zeros(z.shape, np.float32), valid
        raise MoleculeImageQualityError("Insufficient Z contrast.")
    img = np.where(valid, (z-lo)/(hi-lo), 0.5).clip(0, 1).astype(np.float32)
    if check_signal:
        # Scaling a featureless noise field to its own quantiles can make it
        # look as bright as a molecule. Require coherent contrast in native pixels.
        paired = valid[:, 1:] & valid[:, :-1]
        if not paired.any():
            raise MoleculeImageQualityError("No adjacent valid Z pixels.")
        differences = np.diff(img, axis=1)[paired]
        noise = np.median(np.abs(differences - np.median(differences))) / (0.6745 * np.sqrt(2))
        smooth = cv.GaussianBlur(img, (0, 0), 2)
        limits = np.percentile(smooth[valid], [0.1, 99.9])
        if np.ptp(limits) <= noise:
            raise MoleculeImageQualityError("Too little connected signal at the molecular scale for reliable segmentation.")
    return img, valid


def _features(view, radius):
    """Rotation-invariant brightness, edge and ridge features at molecular length scales."""
    channels = []
    for scale in (0.08, 0.30, 0.75, 1.5):
        sigma = max(0.8, radius * scale)
        smooth = cv.GaussianBlur(view, (0, 0), sigma)
        dx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
        dy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
        xx = cv.Sobel(smooth, cv.CV_32F, 2, 0)
        yy = cv.Sobel(smooth, cv.CV_32F, 0, 2)
        xy = cv.Sobel(smooth, cv.CV_32F, 1, 1)
        channels.extend((smooth, cv.magnitude(dx, dy)*sigma,
                         (xx+yy)*sigma**2, cv.magnitude(xx-yy, 2*xy)*sigma**2))
    return np.stack(channels, axis=-1)


class MoleculeMaskModel:
    def __init__(self):
        self._forest = None
        self._unet = None
        self.model_id = None

    def load(self, path):
        path = Path(path)
        data = path.read_bytes()
        if path.suffix.lower() == ".pt":
            from sitetune_stm.ai.molecule_unet import InstanceUNet

            self._unet = InstanceUNet(data)
            self._forest = None
            self.model_id = sha256(data).hexdigest()
            return
        fs = cv.FileStorage()
        try:
            if not fs.open(gzip.decompress(data).decode("utf-8"), cv.FILE_STORAGE_READ | cv.FILE_STORAGE_MEMORY):
                raise ValueError("Cannot read the boundary model.")
            if fs.getNode("format_version").real() != 1:
                raise ValueError("Unsupported boundary model version.")
            radius, min_area = (float(fs.getNode(key).real()) for key in ("radius", "min_area"))
            forest = cv.ml.RTrees_create()
            forest.read(fs.getNode("forest"))
            if not forest.isTrained() or not (0 < radius <= 2*MAP_PIXELS and min_area > 0):
                raise ValueError("Incomplete boundary model.")
        except (cv.error, gzip.BadGzipFile, EOFError) as exc:
            raise ValueError("Cannot parse the boundary model.") from exc
        finally:
            fs.release()
        self.model_id = sha256(data).hexdigest()
        self._unet = None
        self.radius, self.min_area, self._forest = radius, min_area, forest

    def predict(self, z):
        if self._forest is None and self._unet is None:
            raise RuntimeError("Load a boundary model first.")
        z = np.asarray(z)
        img, valid = normalized_image(z, check_signal=True)
        if self._unet is not None:
            return self._unet.predict(z, valid)
        size = (MAP_PIXELS, MAP_PIXELS)
        view = cv.resize(img, size, interpolation=cv.INTER_AREA if len(z) >= MAP_PIXELS else cv.INTER_LINEAR)
        valid = cv.resize(valid.astype("uint8"), size, interpolation=cv.INTER_NEAREST).astype(bool)
        feature = _features(view, self.radius).reshape(view.size, -1)
        votes = self._forest.getVotes(feature, 0)
        label_ids, counts = votes[0], votes[1:]
        probability = (counts / counts.sum(axis=1, keepdims=True)).astype(np.float32)
        fg = (1-probability[:, label_ids == 0]).reshape(view.shape)
        core = probability[:, label_ids == 2].reshape(view.shape)
        support = valid & (fg >= 0.5)
        components, _ = ndi.label(support)
        instances = []
        # Foreground support follows the actual image, including cuts and indentations.
        # Only split a connected object when separate interior seeds were observed.
        for region_id, box in enumerate(ndi.find_objects(components), 1):
            local = components[box] == region_id
            if local.sum() < self.min_area:
                continue
            # Two touching bright instances can have a continuous foreground.
            # Their narrow contact is too thin to be the interior of a training ellipse.
            padded = np.pad(local, 1)
            thickness = ndi.distance_transform_edt(padded)[1:-1, 1:-1]
            interior = local & (thickness >= self.radius * 0.55)
            seeds, count = ndi.label(interior & (core[box] > 0.5))
            if count > 1:
                areas = np.bincount(seeds.ravel())
                keep = areas >= max(3, self.min_area/2)
                keep[0] = False
                seeds, count = ndi.label(keep[seeds])
            if count > 1:
                near = ndi.distance_transform_edt(seeds == 0, return_distances=False, return_indices=True)
                pieces = np.where(local, seeds[tuple(near)], 0)
            else:
                pieces, count = local, 1
            for idx in range(1, count+1):
                piece = pieces == idx
                if piece.sum() < self.min_area:
                    continue
                mask = np.zeros(view.shape, dtype="uint8")
                mask[box] = piece
                mask = cv.resize(mask, (z.shape[1], z.shape[0]), interpolation=cv.INTER_NEAREST).astype(bool)
                mask &= np.isfinite(z)
                if mask.any():
                    instances.append(MaskInstance(mask, float(fg[box][piece].mean())))
        return sorted(instances, key=lambda instance: -instance.score)
