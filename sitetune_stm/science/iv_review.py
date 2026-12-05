"""Saved measurement evidence shared by review and export."""
from __future__ import annotations

import math

import numpy as np

from sitetune_stm.domain.experiment import PhysicalPoint, PixelPoint
from sitetune_stm.science.coordinates import pixel_to_stm, stm_to_pixel


def jump_marker_position(record) -> tuple[float, float] | None:
    """Return the recorded event's bias (V) and current (A), including legacy flags."""
    candidate_v = record.candidate_voltage_v
    event = (record.stage_workpoints or {}).get("current_jump_event") or {}
    voltage = event.get("voltage_v", candidate_v)
    current = event.get("current_a")
    if (isinstance(voltage, (float, int)) and math.isfinite(voltage)
            and isinstance(current, (float, int)) and math.isfinite(current)):
        return voltage, current
    for series in (record.live_points, record.points):
        for point in series:
            if point.candidate and (candidate_v is None or math.isclose(
                    point.voltage_v, candidate_v, rel_tol=1e-6, abs_tol=1e-6)):
                return point.voltage_v, point.mean_current_a
    # A voltage alone cannot identify which readback on a plateau triggered.
    return None


def alignment_transform(comparison):
    """Before-to-after image matrix, with legacy translation compatibility."""
    if comparison is None:
        return None
    if comparison.alignment_matrix is not None:
        return np.asarray(comparison.alignment_matrix, dtype=np.float32)
    if comparison.alignment_dx_px is None or comparison.alignment_dy_px is None:
        return None
    return np.float32(((1, 0, comparison.alignment_dx_px),
                       (0, 1, comparison.alignment_dy_px)))


def aligned_after(sweep, before, after):
    transform = alignment_transform(sweep.comparison)
    if before is None or after is None or transform is None:
        return None
    import cv2
    return cv2.warpAffine(after, transform, (before.shape[1], before.shape[0]),
                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderValue=float(np.nanmedian(after)))


def needle_points(sweep, scans):
    """Project the commanded XY, not a relocated molecule or an intensity peak.

    The aligned image samples raw After using the before-to-after matrix.
    Its command-point marker uses the inverse matrix. Off-image points are
    not clamped into view; image alignment never changes a hardware command.
    """
    points = {name: None for name in ("Coarse", "Fifth", "Sixth", "Before", "After", "Changes")}
    if sweep.selected_u is not None:
        points["Before"] = (sweep.selected_u, sweep.selected_v)
    physical = None
    if sweep.physical_x is not None:
        physical = PhysicalPoint(sweep.physical_x, sweep.physical_y)
    elif points["Before"] is not None and scans.get("Before") is not None:
        config = scans["Before"].config
        u, v = points["Before"]
        if 0 <= u <= config.pixels_x - 1 and 0 <= v <= config.pixels_y - 1:
            physical = pixel_to_stm(PixelPoint(u, v), config)
    if physical is not None:
        for name in ("Coarse", "Fifth", "Sixth", "Before", "After"):
            if scans.get(name) is not None and (name != "Before" or points[name] is None):
                point = stm_to_pixel(physical, scans[name].config)
                points[name] = (point.u, point.v)
    transform = alignment_transform(sweep.comparison)
    if points["After"] is not None and transform is not None:
        import cv2
        u, v = points["After"]
        inverse = cv2.invertAffineTransform(transform.astype(np.float64))
        point = inverse @ np.array((u, v, 1.0))
        points["Changes"] = (float(point[0]), float(point[1]))
    for name, point in points.items():
        scan = scans.get("Before" if name == "Changes" else name)
        if point is not None and scan is not None:
            u, v = point
            if not (-1e-6 <= u <= scan.config.pixels_x - 1 + 1e-6
                    and -1e-6 <= v <= scan.config.pixels_y - 1 + 1e-6):
                points[name] = None
    return points
