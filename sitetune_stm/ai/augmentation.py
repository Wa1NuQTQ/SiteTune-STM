"""Training-time augmentation policy for SiteTune-STM.

The policy is deliberately kept in one place so that the two model workers do
not accidentally share class-changing transforms. YOLO now distinguishes
user classes, including orientation, so rotation and mirroring are disabled.
DINO only receives small bounding-box jitter before its frozen backbone.
"""

from __future__ import annotations


# Ultralytics samples 1 +/- scale. The wider 0.25..1.75 range covers
# different scan magnifications; proportional subcrops add further zoom-in.
YOLO_AUGMENTATION = {
    "translate": 0.10,
    "degrees": 0.0,
    "scale": 0.75,
    "multi_scale": 0.25,
    "crop_min_fraction": 0.70,
    "crop_max_fraction": 1.00,
    "crop_probability": 0.50,
    "fliplr": 0.0,
    "flipud": 0.0,
    "mosaic": 0.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,
    "perspective": 0.0,
    "shear": 0.0,
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,
}


def yolo_scale_range() -> tuple[float, float]:
    """Translate Ultralytics' scale magnitude into its sampled factor range."""
    magnitude = float(YOLO_AUGMENTATION["scale"])
    return 1.0 - magnitude, 1.0 + magnitude


DINO_CENTER_JITTER_RATIO = 0.05
DINO_SCALE_JITTER_MIN = 0.95
DINO_SCALE_JITTER_MAX = 1.05
