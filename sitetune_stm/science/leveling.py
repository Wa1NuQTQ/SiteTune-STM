from __future__ import annotations

import numpy as np


HEIGHT_DISPLAY_STYLE = "robust-plane-p01-p99-row0-top-v2"


def subtract_plane(image: np.ndarray, *, fit_max_side: int = 512) -> np.ndarray:
    """Return a plane-subtracted analysis/display copy, preserving pixel positions.

    Fit finite values on a grid bounded by fit_max_side samples per axis. Iteratively
    exclude large residuals from the fit so scratch spikes do not tilt the
    whole background. Subtraction retains all pixels at their original positions.
    """
    raw = np.asarray(image)
    if raw.ndim != 2 or not np.isrealobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise ValueError("Plane leveling requires a two-dimensional real numeric image")
    leveled = np.array(raw, dtype=np.float64, copy=True)
    if not leveled.size:
        return leveled
    height, width = leveled.shape
    x = (np.arange(width) - (width - 1) / 2) / max(width - 1, 1)
    y = (np.arange(height) - (height - 1) / 2) / max(height - 1, 1)
    step_x = (width + fit_max_side - 1) // fit_max_side
    step_y = (height + fit_max_side - 1) // fit_max_side
    sample = leveled[::step_y, ::step_x]
    valid = np.isfinite(sample)
    if not valid.any():
        return leveled
    values = sample[valid]
    xx = np.broadcast_to(x[None, ::step_x], sample.shape)[valid]
    yy = np.broadcast_to(y[::step_y, None], sample.shape)[valid]
    design = np.column_stack((np.ones(values.size), xx, yy))
    offset = float(values.mean())
    coefficients = np.linalg.lstsq(design, values - offset, rcond=None)[0]
    tolerance = 16 * np.finfo(np.float64).eps * float(np.abs(values).max())
    inliers = np.ones(values.size, dtype=bool)
    for _ in range(5):
        residual = values - offset - design @ coefficients
        center = float(np.median(residual))
        scale = 1.4826 * float(np.median(np.abs(residual - center)))
        mask = np.abs(residual - center) <= 5 * max(scale, tolerance)
        if np.array_equal(mask, inliers) or mask.sum() < min(3, values.size):
            break
        inliers = mask
        coefficients = np.linalg.lstsq(design[mask], values[mask] - offset, rcond=None)[0]
    leveled -= offset + coefficients[0]
    leveled -= coefficients[1] * x[None, :]
    leveled -= coefficients[2] * y[:, None]
    # Avoid stretching roundoff in a perfectly planar image into visible bands.
    leveled[np.abs(leveled) <= tolerance] = 0.0
    return leveled


def height_display_levels(image: np.ndarray) -> tuple[float, float]:
    """Use robust 1st/99th percentile levels without altering image values."""
    array = np.asarray(image)
    finite = array[np.isfinite(array)]
    if not finite.size:
        return 0.0, 1.0
    center = float(np.median(finite))
    deviation = np.abs(finite - center)
    scale = float(np.median(deviation))
    if scale == 0 and np.any(deviation > 0):
        scale = float(np.median(deviation[deviation > 0]))
    # Scratches can span more than 1% of a frame. Exclude remote values from
    # the contrast estimate as well; their original pixels still saturate.
    central = finite[deviation <= 6 * 1.4826 * scale] if scale > 0 else finite
    lo, hi = np.percentile(central, (1.0, 99.0))
    if hi <= lo:
        # Sparse features should remain visible on an otherwise flat image.
        lo, hi = central.min(), central.max()
    if hi <= lo:
        return float(lo), float(lo) + max(1.0, abs(float(lo)) * 1e-6)
    return float(lo), float(hi)
