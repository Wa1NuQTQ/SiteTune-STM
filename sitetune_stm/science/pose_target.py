"""Place a signed bias offset and describe the corresponding arm region."""

from __future__ import annotations

import math

import numpy as np

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.domain.scan import ScanConfig, ScanDirection


ARM_RADIUS_NM = 0.18


def oriented_axis(config: ScanConfig, angle_deg: float) -> tuple[float, float]:
    """Positive map offset points along the sample +X half-axis (then image +Y at vertical)."""
    dx, dy = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    # Keep the signed offset in sample coordinates even when native row direction differs.
    sample_dx = -dx if config.direction is ScanDirection.BACKWARD else dx
    if sample_dx < -1e-6 or (abs(sample_dx) <= 1e-6 and dy < 0):
        dx, dy = -dx, -dy
    return dx, dy


def arm_placement(config: ScanConfig, prediction, offset_nm: float):
    """Return the commanded pixel, its arm bounding box, and reproducible mask geometry."""
    cx, cy, axis, score = map(float, (prediction.x, prediction.y, prediction.angle_deg, prediction.score))
    if not all(map(math.isfinite, (cx, cy, axis, score))) or not 0 <= score <= 1:
        return None
    dx, dy = oriented_axis(config, axis)
    if offset_nm < 0:
        dx, dy = -dx, -dy
    step_x = config.size_x_nm / (config.pixels_x - 1)
    step_y = config.size_y_nm / (config.pixels_y - 1)
    scale = math.hypot(dx * step_x, dy * step_y)
    ux, uy = dx / scale, dy / scale
    distance = abs(offset_nm)
    point = PixelPoint(cx + distance * ux, cy + distance * uy)
    # Start at the selected half-axis, away from the common node.
    start_distance = max(ARM_RADIUS_NM, distance / 3)
    end_distance = distance + ARM_RADIUS_NM / 2
    start = (cx + start_distance * ux, cy + start_distance * uy)
    end = (cx + end_distance * ux, cy + end_distance * uy)
    rx, ry = ARM_RADIUS_NM / step_x, ARM_RADIUS_NM / step_y
    x0, x1 = math.floor(min(start[0], end[0]) - rx), math.ceil(max(start[0], end[0]) + rx + 1)
    y0, y1 = math.floor(min(start[1], end[1]) - ry), math.ceil(max(start[1], end[1]) + ry + 1)
    if not (0 <= cx < config.pixels_x and 0 <= cy < config.pixels_y
            and 0 <= x0 < x1 <= config.pixels_x and 0 <= y0 < y1 <= config.pixels_y):
        return None
    return point, BoundingBox(x0, y0, x1 - x0, y1 - y0), {
        "basis": "learned_center_axis", "center_uv_px": [cx, cy], "axis_deg": axis,
        "arm_start_uv_px": list(start), "arm_end_uv_px": list(end), "arm_radius_nm": ARM_RADIUS_NM,
        "placement_settings": {"offset": offset_nm, "unit": "nm"}, "pose_score": score,
    }


def arm_mask(config: ScanConfig, evidence: dict) -> np.ndarray:
    step_x = config.size_x_nm / (config.pixels_x - 1)
    step_y = config.size_y_nm / (config.pixels_y - 1)
    ax, ay = evidence["arm_start_uv_px"]
    bx, by = evidence["arm_end_uv_px"]
    y, x = np.ogrid[:config.pixels_y, :config.pixels_x]
    x, y = (x - ax) * step_x, (y - ay) * step_y
    dx, dy = (bx - ax) * step_x, (by - ay) * step_y
    span_squared = dx * dx + dy * dy
    t = np.clip((x * dx + y * dy) / span_squared, 0.0, 1.0) if span_squared > 0.0 else 0.0
    return (x - t * dx) ** 2 + (y - t * dy) ** 2 <= evidence["arm_radius_nm"] ** 2
