"""Calibrated scan-centre correction for a tracked corral, with explicit scope."""
from dataclasses import replace
import math

import numpy as np

from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.science.coordinates import pixel_to_stm


CORRAL_RECENTER_POLICY = "restore-plan-pixel-position-v1"
RECENTER_TOLERANCE_PX = 25.


def corral_frames_compatible(before, after):
    """Allow only centre changes belonging to the same authorised recenter plan."""
    a, b = before.config, after.config
    if a == b:
        return True
    first, second = before.grid_context or {}, after.grid_context or {}
    keys = ("corral_run_id", "corral_planning_scan_id", "coordinate_id", "map_acquisition_id")
    return (first.get("corral_recenter_policy") == second.get("corral_recenter_policy") == CORRAL_RECENTER_POLICY
            and all(first.get(key) and first[key] == second.get(key) for key in keys)
            and a.pixels_x == b.pixels_x and a.pixels_y == b.pixels_y
            and a.channels == b.channels and a.direction == b.direction
            and all(math.isclose(getattr(a, key), getattr(b, key), rel_tol=1e-6, abs_tol=0)
                    for key in ("size_x", "size_y")))


def recentered_corral_config(config, observed_outline, planned_outline, overview_config):
    """Return a new centre placing the observed fence at its original pixel position.

    Both outlines are in image coordinates (u right, v down). Shared calibrated
    coordinate conversion handles Y inversion and backward channels. Pixels and
    scan size are unchanged; no acquired frame or measured coordinate is edited.
    """
    observed, planned = np.asarray(observed_outline, float), np.asarray(planned_outline, float)
    if (observed.shape != planned.shape or observed.ndim != 2 or observed.shape[1] != 2
            or len(observed) < 3 or not np.isfinite(observed).all() or not np.isfinite(planned).all()):
        raise ValueError("围栏回中需要对应且有效的前后轮廓")
    offsets = observed-planned
    offset = np.median(offsets, axis=0)
    if not np.allclose(offsets, offset, rtol=0, atol=1e-4):
        raise ValueError("围栏轮廓变化不能用一次平移描述，未调整扫描中心")
    measured = pixel_to_stm(PixelPoint(*observed.mean(axis=0)), config)
    desired = pixel_to_stm(PixelPoint(*planned.mean(axis=0)), config)
    corrected = replace(config, center_x=config.center_x+measured.x-desired.x,
                        center_y=config.center_y+measured.y-desired.y)
    for axis in ("x", "y"):
        distance = abs(getattr(corrected, f"center_{axis}")-getattr(overview_config, f"center_{axis}"))
        if distance+getattr(corrected, f"size_{axis}")/2 > getattr(overview_config, f"size_{axis}")/2+1e-18:
            raise ValueError("回中后的扫描视野超出当前概览，保持当前已确认视野")
    return corrected, tuple(float(value) for value in offset)
