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
    xs, ys = x[::step_x], y[::step_y]
    complete = valid.all()
    values = sample if complete else sample[valid]
    offset = float(values.mean())
    tolerance = 16 * np.finfo(np.float64).eps * float(np.abs(values).max())
    centered = sample - offset
    mask = valid
    # One initial fit, then at most five refits after rejection of outliers.
    max_refits = 5
    for attempt in range(max_refits + 1):
        if attempt == 0 and complete and step_x == step_y == 1 and min(height, width) > 1:
            # On the full centered grid, 1, x and y are orthogonal. The least-squares
            # slopes follow from the column and row means without an N × 3 matrix.
            c = 0.
            dx = centered.mean(axis=0) @ xs / (xs @ xs)
            dy = centered.mean(axis=1) @ ys / (ys @ ys)
        else:
            rows, cols = np.nonzero(mask)
            design = np.column_stack((np.ones(rows.size), xs[cols], ys[rows]))
            c, dx, dy = np.linalg.lstsq(design, centered[mask], rcond=None)[0]
        if attempt == max_refits:
            break
        residual = centered - c - dx * xs[None, :] - dy * ys[:, None]
        finite = residual if complete else residual[valid]
        center = np.median(finite)
        scale = 1.4826 * np.median(np.abs(finite - center))
        inliers = valid & (np.abs(residual - center) <= 5 * max(scale, tolerance))
        if np.array_equal(mask, inliers) or inliers.sum() < min(3, values.size):
            break
        mask = inliers
    leveled -= offset + c
    leveled -= dx * x[None, :]
    leveled -= dy * y[:, None]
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
