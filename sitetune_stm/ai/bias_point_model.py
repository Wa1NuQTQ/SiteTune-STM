"""Frozen DINO spatial features and a small, class-specific point heatmap head."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading

import numpy as np

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.science.bias_point import (
    POINT_METHOD, SUPPORTED_POINT_METHODS, POINT_HEATMAP_SIZE, POINT_INFERENCE_SCALES, PointCrop,
    crop_point_rgb, decode_point_views, point_crop, point_heatmap_mask,
    point_rgb, validate_point_contrast, validate_point_image,
)

_device_lock = threading.RLock()
_backbones: dict[Path, object] = {}
_backbone_fingerprints: dict[Path, tuple[tuple, str]] = {}


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def backbone_fingerprint(path: Path) -> str:
    path = Path(path).resolve()
    files = [path/name for name in ("config.json","preprocessor_config.json","model.safetensors")]
    stamp = tuple((p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in files)
    cached = _backbone_fingerprints.get(path)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    digest = hashlib.sha256()
    for p in files:
        digest.update(p.name.encode()); digest.update(sha256_file(p).encode())
    value = digest.hexdigest()
    _backbone_fingerprints[path] = stamp,value
    _backbones.pop(path,None)
    return value


def build_point_head():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class PointHeatmapHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.projections = nn.ModuleList(nn.Conv2d(c,24,1) for c in (96,192,384,768))
            self.decoder = nn.Sequential(nn.Conv2d(97,48,3,padding=1),nn.GELU(),
                                         nn.Conv2d(48,24,3,padding=1),nn.GELU(),nn.Conv2d(24,1,1))

        def forward(self, features, gray):
            maps = [F.interpolate(layer(feature.float()),size=(POINT_HEATMAP_SIZE,)*2,
                                  mode="bilinear",align_corners=False)
                    for layer,feature in zip(self.projections,features,strict=True)]
            maps.append(F.interpolate(gray.float(),size=(POINT_HEATMAP_SIZE,)*2,
                                      mode="bilinear",align_corners=False))
            return self.decoder(torch.cat(maps,dim=1))[:,0]

    return PointHeatmapHead()


def extract_point_features(images: list[np.ndarray], backbone_dir: Path, *, device: str):
    import torch
    from transformers import AutoModel

    path = Path(backbone_dir).resolve()
    model = _backbones.get(path)
    if model is None:
        config = json.loads((path/"config.json").read_text(encoding="utf-8"))
        if config.get("model_type") != "dinov3_convnext" or config.get("hidden_sizes") != [96,192,384,768]:
            raise ValueError("The site model requires a local DINOv3 ConvNeXt-Tiny backbone")
        model = AutoModel.from_pretrained(path,local_files_only=True).eval()
        model.requires_grad_(False)
        _backbones[path] = model
    processor = json.loads((path/"preprocessor_config.json").read_text(encoding="utf-8"))
    values = torch.from_numpy(np.stack(images).transpose(0,3,1,2).copy()).to(device).float()/255
    mean = torch.tensor(processor["image_mean"],device=device)[None,:,None,None]
    std = torch.tensor(processor["image_std"],device=device)[None,:,None,None]
    gray = values.mean(dim=1,keepdim=True)
    model.to(device)
    # no_grad tensors remain usable by trainable convolution heads.
    with torch.no_grad():
        output = model(pixel_values=(values-mean)/std,output_hidden_states=True)
    return tuple(x.detach() for x in output.hidden_states[1:]), gray


def release_point_backbones() -> None:
    import torch
    for model in _backbones.values():
        model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class PointPrediction:
    point: PixelPoint
    heatmap: np.ndarray
    crop: PointCrop
    evidence: dict


class BiasPointPredictor:
    def __init__(self, package: Path, backbone_dir: Path):
        self.package = Path(package).resolve()
        self.backbone_dir = Path(backbone_dir).resolve()
        self._head = None
        self._stamp = None
        self._last_key = None
        self._last_result = None

    def validate_model(self) -> dict:
        """Load and validate the small head before any experimental operation."""
        import torch
        with _device_lock:
            metadata = json.loads((self.package / "point_manifest.json").read_text(encoding="utf-8"))
            if metadata.get("method") not in SUPPORTED_POINT_METHODS:
                raise ValueError("Incompatible site model. Retrain it.")
            backbone_id = backbone_fingerprint(self.backbone_dir)
            if metadata.get("backbone_fingerprint") != backbone_id:
                raise ValueError("The DINO backbone changed. Retrain the site model.")
            checkpoint = self.package / "point_head.pt"
            stat = checkpoint.stat()
            stamp = stat.st_size, stat.st_mtime_ns, metadata.get("checkpoint_sha256")
            if self._stamp != stamp:
                if sha256_file(checkpoint) != metadata.get("checkpoint_sha256"):
                    raise ValueError("Site model integrity check failed. Retrain it.")
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                head = build_point_head()
                head.load_state_dict(state, strict=True)
                self._head, self._stamp = head.eval(), stamp
                self._last_result = None
            return metadata

    def predict(self, image: np.ndarray, bbox: BoundingBox) -> PointPrediction:
        import torch

        raw = validate_point_image(image,bbox)
        with _device_lock:
            metadata = self.validate_model()
            backbone_id = metadata["backbone_fingerprint"]
            digest = hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
            key = (digest,raw.shape,str(raw.dtype),bbox,self._stamp,backbone_id,
                   metadata["method"],metadata["fingerprint"])
            if key == self._last_key and self._last_result is not None:
                return self._last_result
            rgb = point_rgb(raw)
            validate_point_contrast(rgb, bbox)
            crops = [point_crop(bbox, scale=s) for s in POINT_INFERENCE_SCALES]
            modern = metadata["method"] == POINT_METHOD
            inputs = [crop_point_rgb(rgb,crop,normalize=modern) for crop in crops]
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                features,gray = extract_point_features(inputs,self.backbone_dir,device=device)
                self._head.to(device)
                with torch.no_grad():
                    maps = self._head(features,gray).sigmoid().cpu().numpy()
                del features,gray
            finally:
                if self._head is not None:
                    self._head.to("cpu")
                release_point_backbones()
            maps = [np.where(point_heatmap_mask(crop,bbox),scores,0.)
                    for scores,crop in zip(maps,crops,strict=True)]
            point, quality = decode_point_views(maps, crops, bbox, raw.shape, consensus=modern)
            # The displayed heatmap must support the consensus, rather than
            # showing a weak or ambiguous base crop rejected by the v2 checks.
            preview_view = (max(quality["view_quality"], key=lambda view: view["peak"])["view"]
                            if modern else 0)
            preview_crop = crops[preview_view]
            heatmap = maps[preview_view].copy(); heatmap.setflags(write=False)
            evidence = {"method":metadata["method"],"model_id":metadata["checkpoint_sha256"],
                        "training_fingerprint":metadata["fingerprint"],
                        "backbone_fingerprint":backbone_id,"crop":preview_crop.__dict__,
                        "preview_view":preview_view,
                        **quality,
                        "evaluation":{k:v for k,v in metadata["evaluation"].items()
                                      if k not in {"predictions", "folds"}}}
            result = PointPrediction(point,heatmap,preview_crop,evidence)
            self._last_key,self._last_result = key,result
            return result
