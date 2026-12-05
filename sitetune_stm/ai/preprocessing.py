from __future__ import annotations

import numpy as np


def has_image_contrast(image: np.ndarray) -> bool:
    """Reject empty/constant images without inventing a physical noise floor."""
    raw = np.asarray(image)
    if raw.ndim != 2:
        return False
    finite = raw[np.isfinite(raw)]
    return bool(finite.size >= 2 and finite.max() > finite.min())


def stm_to_rgb8(image: np.ndarray) -> np.ndarray:
    raw = np.asarray(image, dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError("STM preprocessing expects a two-dimensional array")
    finite = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    low, high = np.percentile(finite, (1.0, 99.0))
    if high <= low:
        low, high = float(finite.min()), float(finite.max())
    if high > low:
        normalized = np.clip((finite - low) / (high - low), 0.0, 1.0)
    else:
        normalized = np.zeros_like(finite)
    gray = np.rint(normalized * 255.0).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)
