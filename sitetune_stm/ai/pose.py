"""Read historical center and axis models for inference on STM tiles."""

from __future__ import annotations

from hashlib import sha256
from math import atan2, degrees
from pathlib import Path
from threading import RLock

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sitetune_stm.domain.pose import PosePrediction, PoseWindow
from sitetune_stm.domain.scan import MAP_PIXELS


PIXELS = MAP_PIXELS
STRIDE = 4
MODEL_FORMAT = 1
DINO = "dinov3-convnext-tiny"
STM_POSE = "stm-pose-convnet"
INPUT_PIXELS = PIXELS // 2


def normalized_z(z: np.ndarray) -> np.ndarray:
    """Scale a full Z image without losing the contrast of meter-valued data."""
    raw = np.asarray(z, dtype=np.float64)
    if raw.shape != (PIXELS, PIXELS):
        raise ValueError("The molecular model needs a raw 512 × 512 Z scan.")
    valid = np.isfinite(raw)
    if not valid.any():
        raise ValueError("No valid Z pixels.")
    lo, hi = np.percentile(raw[valid], [2, 98])
    if hi <= lo:
        raise ValueError("No usable Z contrast.")
    raw = np.where(valid, raw, (lo + hi) / 2)
    return np.clip((raw - lo) / (hi - lo), 0, 1).astype(np.float32)


def _layer(in_channels: int, out_channels: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride, dilation=dilation, padding=dilation, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )


def _unit_contrast(z: np.ndarray) -> np.ndarray:
    raw = np.asarray(z, dtype=np.float64)
    if raw.shape != (PIXELS, PIXELS):
        raise ValueError("The molecular model needs a raw 512 × 512 Z scan.")
    valid = np.isfinite(raw)
    if not valid.any():
        raise ValueError("No valid Z pixels.")
    lo, hi = raw[valid].min(), raw[valid].max()
    if hi <= lo:
        raise ValueError("No usable Z contrast.")
    return np.where(valid, (raw - lo) / (hi - lo), 0.5).astype(np.float32)


def _model_view(image: np.ndarray) -> np.ndarray:
    view = cv.resize(image, (INPUT_PIXELS, INPUT_PIXELS), interpolation=cv.INTER_AREA)
    # Estimate contrast away from borders, which may include large scan offsets.
    lo, hi = np.percentile(view[24:-24, 24:-24], [2, 98])
    return np.clip((view - lo) / max(hi - lo, 0.1), 0, 1).astype(np.float32)


class _STMPoseNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = _layer(1, 16, stride=2)
        self.context = nn.Sequential(
            _layer(16, 32, stride=2), _layer(32, 32),
            _layer(32, 32, dilation=2), _layer(32, 32, dilation=4), _layer(32, 32, dilation=7),
        )
        self.fuse = _layer(48, 24)
        self.center = nn.Conv2d(24, 1, 1)
        self.pose = nn.Conv2d(24, 4, 1)
        nn.init.constant_(self.center.bias, -2.19)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fine = self.detail(image)
        context = F.interpolate(self.context(fine), size=fine.shape[-2:], mode="bilinear", align_corners=False)
        features = self.fuse(torch.cat((fine, context), dim=1))
        return self.center(features), self.pose(features)


class _PoseNetwork(nn.Module):
    """Stride-4 center head with offset and doubled-angle direction channels."""

    def __init__(self, weights_dir: Path):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel

        self.weights_hash = self._weights_hash(weights_dir)
        self.backbone = AutoModel.from_pretrained(weights_dir, local_files_only=True, trust_remote_code=False)
        if self.backbone.config.model_type != "dinov3_convnext":
            raise ValueError("Select the DINOv3 ConvNeXt-Tiny weights folder.")
        sizes = self.backbone.config.hidden_sizes
        if list(sizes[:2]) != [96, 192]:
            raise ValueError("Feature channels do not match DINOv3 ConvNeXt-Tiny.")
        self.backbone.requires_grad_(False).eval()
        processor = AutoImageProcessor.from_pretrained(weights_dir, local_files_only=True, trust_remote_code=False)
        self.register_buffer("mean", torch.tensor(processor.image_mean)[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor(processor.image_std)[None, :, None, None], persistent=False)
        self.detail = nn.Conv2d(sizes[0], 24, 1)
        self.semantic = nn.Conv2d(sizes[1], 24, 1)
        self.fuse = _layer(48, 24)
        self.center = nn.Conv2d(24, 1, 1)
        self.pose = nn.Conv2d(24, 4, 1)
        nn.init.constant_(self.center.bias, -2.19)

    @staticmethod
    def _weights_hash(directory: Path) -> str:
        digest = sha256()
        files = [directory / "config.json", directory / "preprocessor_config.json"]
        files.extend(sorted(directory.glob("*.safetensors")))
        files.extend(sorted(directory.glob("pytorch_model*.bin")))
        for path in files:
            digest.update(path.name.encode("utf-8"))
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        return digest.hexdigest()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = (image.expand(-1, 3, -1, -1) - self.mean) / self.std
        with torch.no_grad():
            states = self.backbone(pixel_values=rgb, output_hidden_states=True).hidden_states
            fine, coarse = states[1:3]
        coarse = F.interpolate(self.semantic(coarse), size=fine.shape[-2:], mode="bilinear", align_corners=False)
        features = self.fuse(torch.cat((self.detail(fine), coarse), dim=1))
        return self.center(features), self.pose(features)

    def load_head(self, state: dict[str, torch.Tensor]) -> None:
        expected = {key for key in self.state_dict() if not key.startswith("backbone.")}
        if state.keys() != expected:
            raise ValueError("Checkpoint and prediction head differ.")
        self.load_state_dict(state, strict=False)


class MoleculeModel:
    """Local model for molecular center and main-axis prediction."""

    def __init__(self, weights_dir: Path | None = None):
        self.weights_dir = Path(weights_dir) if weights_dir is not None else None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._net: nn.Module | None = None
        self._backend = STM_POSE
        self.annotation_window: PoseWindow | None = None
        self._lock = RLock()

    @property
    def kind(self) -> str:
        return "DINOv3 ConvNeXt-Tiny" if self._backend == DINO else "STM center and axis"

    @property
    def ready(self) -> bool:
        with self._lock:
            return self._net is not None

    def _activate(self, network: nn.Module, backend: str, window: PoseWindow | None) -> None:
        with self._lock:
            self._net = network.eval()
            self._backend = backend
            self.annotation_window = window

    def load(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format") != MODEL_FORMAT:
            raise ValueError("Incompatible model format or backbone.")
        backend = payload.get("backend")
        stored_window = payload.get("window")
        window = PoseWindow(**stored_window) if stored_window is not None else None
        if backend == STM_POSE:
            network = _STMPoseNetwork()
            network.load_state_dict(payload["state"])
        elif backend == DINO:
            if self.weights_dir is None:
                raise ValueError("This legacy DINOv3 model requires local weights.")
            network = _PoseNetwork(self.weights_dir)
            if payload.get("weights_hash") != network.weights_hash:
                raise ValueError("DINOv3 weights or preprocessing differ from training.")
            network.load_head(payload["head"])
        else:
            raise ValueError("Incompatible backbone.")
        self._activate(network.to(self.device), backend, window)

    def predict(self, z: np.ndarray) -> list[PosePrediction]:
        with self._lock, torch.inference_mode():
            if self._net is None:
                raise RuntimeError("Save labels and train a model first.")
            backend, window = self._backend, self.annotation_window
            normalized = normalized_z(z) if backend == DINO else _model_view(_unit_contrast(z))
            image = torch.from_numpy(normalized)[None, None].to(self.device)
            center, pose = self._net(image)
            heat = center.sigmoid()
            maxima = F.max_pool2d(heat, kernel_size=7, stride=1, padding=3)
            peaks = (heat == maxima) & (heat >= 0.25)
            ys, xs = torch.where(peaks[0, 0])
            scores = heat[0, 0, ys, xs]
            offsets = pose[0, :, ys, xs].T
            candidates = torch.cat((xs[:, None], ys[:, None], scores[:, None], offsets), dim=1).cpu().tolist()
        result = []
        offset_limit = 0.95 if backend == DINO else 0.65
        for x, y, score, dx, dy, cosine, sine in sorted(candidates, key=lambda item: -item[2]):
            if not all(map(np.isfinite, (dx, dy, cosine, sine, score))):
                continue
            x = (x + float(np.clip(dx, -offset_limit, offset_limit))) * STRIDE
            y = (y + float(np.clip(dy, -offset_limit, offset_limit))) * STRIDE
            if not (0 <= x < PIXELS and 0 <= y < PIXELS and cosine**2 + sine**2 >= 0.1):
                continue
            if window is not None and not window.contains(x, y):
                continue
            angle = (degrees(atan2(sine, cosine)) / 2) % 180
            result.append(PosePrediction(float(x), float(y), float(angle), float(score)))
        return result
