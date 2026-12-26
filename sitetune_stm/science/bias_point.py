"""Pixel geometry shared by point-label training, prediction and preview."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np

from sitetune_stm.ai.preprocessing import stm_to_rgb8
from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.domain.values import finite_float
from sitetune_stm.science.leveling import subtract_plane

LEGACY_POINT_METHOD = "dino-tiny-point-heatmap-v1"
POINT_METHOD = "dino-tiny-point-heatmap-v2"
SUPPORTED_POINT_METHODS = (LEGACY_POINT_METHOD, POINT_METHOD)
POINT_INPUT_SIZE = 256
POINT_HEATMAP_SIZE = 64
POINT_CONTEXT_RATIO = 1.5
POINT_INFERENCE_SCALES = (1., .9, 1.1)
MIN_POINT_SAMPLES = 3


class PointLocalizationError(ValueError):
    """The current target cannot be localized with sufficient image evidence."""


@dataclass(frozen=True)
class PointCrop:
    x: int
    y: int
    side: int

    def encode(self, point: PixelPoint, size: int = POINT_HEATMAP_SIZE) -> tuple[float, float]:
        return ((point.u-self.x+.5)/self.side*size-.5,
                (point.v-self.y+.5)/self.side*size-.5)

    def decode(self, u: float, v: float, size: int = POINT_HEATMAP_SIZE) -> PixelPoint:
        return PixelPoint(self.x+(u+.5)/size*self.side-.5,
                          self.y+(v+.5)/size*self.side-.5)


def validate_point_image(image: np.ndarray, bbox: BoundingBox) -> np.ndarray:
    raw = np.asarray(image)
    if (raw.ndim != 2 or not raw.size or not np.isrealobj(raw)
            or not np.issubdtype(raw.dtype, np.number) or not np.isfinite(raw).all()):
        raise ValueError("Site prediction requires a finite 2D grayscale image")
    if (bbox.x < 0 or bbox.y < 0 or bbox.x+bbox.width > raw.shape[1]
            or bbox.y+bbox.height > raw.shape[0] or min(bbox.width, bbox.height) < 3):
        raise PointLocalizationError("Target box too small or outside the image")
    return raw


def point_rgb(image: np.ndarray) -> np.ndarray:
    """Only a calculation copy is leveled; raw Z and STM coordinates are untouched."""
    return stm_to_rgb8(subtract_plane(image))


def validate_point_contrast(rgb: np.ndarray, bbox: BoundingBox) -> None:
    x0, y0 = max(0, int(bbox.x)), max(0, int(bbox.y))
    target = rgb[y0:math.ceil(bbox.y+bbox.height), x0:math.ceil(bbox.x+bbox.width)]
    if not target.size or float(target.std()) < 1:
        raise PointLocalizationError("Insufficient target contrast for site detection")


def point_crop(bbox: BoundingBox, scale: float = 1., dx: float = 0., dy: float = 0.) -> PointCrop:
    scale = finite_float(scale, "Point crop scale")
    if not .5 <= scale <= 2:
        raise ValueError("Invalid crop scale")
    side = max(4, math.ceil(max(bbox.width, bbox.height)*POINT_CONTEXT_RATIO*scale))
    return PointCrop(math.floor(bbox.x+bbox.width/2+dx*bbox.width-side/2),
                     math.floor(bbox.y+bbox.height/2+dy*bbox.height-side/2), side)


def crop_point_rgb(rgb: np.ndarray, crop: PointCrop, *, normalize: bool = False) -> np.ndarray:
    h, w = rgb.shape[:2]
    # Padding preserves a square crop and its exact coordinate map at scan edges.
    pad_left, pad_top = max(0, -crop.x), max(0, -crop.y)
    pad_right, pad_bottom = max(0, crop.x+crop.side-w), max(0, crop.y+crop.side-h)
    padded = np.pad(rgb, ((pad_top,pad_bottom),(pad_left,pad_right),(0,0)), mode="edge")
    x, y = crop.x+pad_left, crop.y+pad_top
    result = cv2.resize(padded[y:y+crop.side,x:x+crop.side],
                        (POINT_INPUT_SIZE,POINT_INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    if normalize:
        # The target's contrast should not depend on extrema elsewhere in a scan.
        gray = result[..., 0].astype(np.float32)
        low, high = np.percentile(gray, (2, 98))
        if high > low:
            gray = np.clip((gray-low)/(high-low)*255, 0, 255).round().astype(np.uint8)
            result = np.repeat(gray[..., None], 3, axis=2)
    return result


def point_heatmap_mask(crop: PointCrop, bbox: BoundingBox) -> np.ndarray:
    """Only the labeled molecule box is supervised/searched, not its neighbors."""
    y,x = np.indices((POINT_HEATMAP_SIZE,POINT_HEATMAP_SIZE))
    u = crop.x+(x+.5)/POINT_HEATMAP_SIZE*crop.side-.5
    v = crop.y+(y+.5)/POINT_HEATMAP_SIZE*crop.side-.5
    return ((u >= bbox.x) & (u <= bbox.x+bbox.width)
            & (v >= bbox.y) & (v <= bbox.y+bbox.height))


def decode_point_heatmap(heatmap: np.ndarray, crop: PointCrop, *,
                         check_quality: bool = True) -> tuple[PixelPoint, dict]:
    scores = np.asarray(heatmap, dtype=np.float32)
    if (scores.shape != (POINT_HEATMAP_SIZE,POINT_HEATMAP_SIZE)
            or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1):
        raise ValueError("Invalid site heatmap")
    v, u = np.unravel_index(int(scores.argmax()), scores.shape)
    peak = float(scores[v,u])
    yy, xx = np.indices(scores.shape)
    outside = (xx-u)**2+(yy-v)**2 > 5**2
    second = float(scores[outside].max()) if outside.any() else 0.
    # These are image-quality gates, not calibrated physical accuracy bounds.
    if check_quality and peak < .35:
        raise PointLocalizationError(f"Low site confidence (peak {peak:.4f} < 0.35). Add or correct site labels.")
    if check_quality and second > peak*.85:
        raise PointLocalizationError("Multiple similar peaks. Check orientation and site labels.")
    x0,x1,y0,y1 = max(0,u-2),min(scores.shape[1],u+3),max(0,v-2),min(scores.shape[0],v+3)
    weights = np.maximum(scores[y0:y1,x0:x1]-float(np.median(scores)),0)
    if weights.sum() <= 0:
        if check_quality:
            raise PointLocalizationError("No valid site peak")
        return crop.decode(float(u),float(v)), {"peak":peak,"second_peak_ratio":1.}
    local_y,local_x = np.indices(weights.shape)
    pu = x0+float((weights*local_x).sum()/weights.sum())
    pv = y0+float((weights*local_y).sum()/weights.sum())
    return crop.decode(pu,pv), {"peak":peak, "second_peak_ratio":second/max(peak,1e-8)}


def decode_point_views(heatmaps: Sequence[np.ndarray], crops: Sequence[PointCrop], bbox: BoundingBox,
                       shape: tuple[int, int], *, consensus: bool = False) -> tuple[PixelPoint, dict]:
    """Apply the same per-crop and consensus checks in training evaluation and operation."""
    if len(heatmaps) != len(POINT_INFERENCE_SCALES):
        raise ValueError("Unexpected number of crops returned")
    if len(crops) != len(heatmaps):
        raise ValueError("Unexpected number of crops returned")
    if consensus:
        return _decode_consensus_views(heatmaps, crops, bbox, shape)
    decoded = [decode_point_heatmap(scores, crop) for scores, crop in zip(heatmaps, crops, strict=True)]
    coordinates = np.array([[point.u, point.v] for point, _ in decoded])
    center = np.median(coordinates, axis=0)
    spread = float(np.linalg.norm(coordinates-center, axis=1).max())
    if spread > max(2., min(bbox.width, bbox.height)*.08):
        raise PointLocalizationError("Unstable site across crops. Add examples for this class.")
    point = PixelPoint(float(center[0]), float(center[1]))
    validate_predicted_point(point, bbox, shape)
    return point, {"crop_jitter_spread_px": spread, **decoded[0][1]}


def _decode_consensus_views(heatmaps, crops, bbox, shape):
    """Require two individually reliable views; a confident disagreement vetoes.

    A weak crop is not positive evidence and never overrides the other views.
    Peak and ambiguity gates are the same as v1, applied before consensus.
    """
    decoded, rejected = [], []
    for index, (scores, crop) in enumerate(zip(heatmaps, crops, strict=True)):
        try:
            point, quality = decode_point_heatmap(scores, crop)
        except PointLocalizationError as error:
            rejected.append({"view": index, "reason": str(error)})
        else:
            decoded.append((index, point, quality))
    if len(decoded) < 2:
        raise PointLocalizationError("Fewer than two reliable crops agree. " +
                                     " · ".join(item["reason"] for item in rejected))
    coordinates = np.array([[point.u, point.v] for _, point, _ in decoded])
    center = np.median(coordinates, axis=0)
    spread = float(np.linalg.norm(coordinates-center, axis=1).max())
    if spread > max(2., min(bbox.width, bbox.height)*.08):
        raise PointLocalizationError("Site predictions disagree. Check orientation and labels.")
    point = PixelPoint(float(center[0]), float(center[1]))
    validate_predicted_point(point, bbox, shape)
    return point, {"crop_jitter_spread_px": spread, "supporting_views": len(decoded),
                   "peak": min(item[2]["peak"] for item in decoded),
                   "second_peak_ratio": max(item[2]["second_peak_ratio"] for item in decoded),
                   "view_quality": [{"view": i, **q} for i, _, q in decoded],
                   "rejected_views": rejected}


def validate_predicted_point(point: PixelPoint, bbox: BoundingBox, shape: tuple[int,int]) -> None:
    if not (0 <= point.u <= shape[1]-1 and 0 <= point.v <= shape[0]-1
            and bbox.x <= point.u <= bbox.x+bbox.width
            and bbox.y <= point.v <= bbox.y+bbox.height):
        raise PointLocalizationError("Predicted site outside the box or image. Check the target and add labels.")
