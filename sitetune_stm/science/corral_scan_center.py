"""Calibrated scan-centre correction for a tracked corral, with explicit scope."""
from dataclasses import replace
import math

import numpy as np

from sitetune_stm.domain.experiment import PhysicalPoint, PixelPoint
from sitetune_stm.science.coordinates import pixel_to_stm, stm_to_pixel


CORRAL_RECENTER_POLICY = "restore-plan-pixel-position-v1"
RECENTER_TOLERANCE_PX = 25.


def corral_frames_compatible(before, after):
    """Allow only centre changes belonging to the same authorised recenter plan."""
    a, b = before.config, after.config
    first, second = before.grid_context or {}, after.grid_context or {}
    keys = ("coordinate_id", "map_acquisition_id", "corral_run_id", "corral_planning_scan_id")
    if any(first.get(k) and second.get(k) and first[k] != second[k] for k in keys):
        return False
    if a == b:
        return True
    planning_frame = (first.get("corral_stage") == "source" and second.get("corral_stage") == "baseline"
                      and before.id == second.get("corral_planning_scan_id") and second.get("corral_run_id"))
    same_run = (first.get("corral_recenter_policy") == CORRAL_RECENTER_POLICY
                and first.get("corral_run_id") and first.get("corral_planning_scan_id"))
    return (second.get("corral_recenter_policy") == CORRAL_RECENTER_POLICY
            and all(second.get(k) for k in keys)
            and first.get("coordinate_id") == second["coordinate_id"]
            and first.get("map_acquisition_id") == second["map_acquisition_id"]
            and bool(planning_frame or same_run)
            and a.pixels_x == b.pixels_x and a.pixels_y == b.pixels_y
            and a.channels == b.channels and a.direction == b.direction
            and all(math.isclose(getattr(a, key), getattr(b, key), rel_tol=1e-6, abs_tol=0)
                    for key in ("size_x", "size_y")))


def expected_corral_offset(config, corrected, offset):
    """Expected residual in the new frame, including an overview-limited correction."""
    origin = stm_to_pixel(PhysicalPoint(config.center_x, config.center_y), corrected)
    return (float(offset[0]+origin.u-(corrected.pixels_x-1)/2),
            float(offset[1]+origin.v-(corrected.pixels_y-1)/2))


def recentered_corral_config(config, observed_outline, planned_outline, overview_config):
    """Return the closest allowed centre that keeps the whole projected ring in view.

    The apparent fence centre may be outside the frame. Convert its displacement
    using in-frame calibration points, never an off-image tip position.
    """
    observed, planned = np.asarray(observed_outline, float), np.asarray(planned_outline, float)
    if (observed.shape != planned.shape or observed.ndim != 2 or observed.shape[1] != 2
            or len(observed) < 3 or not np.isfinite(observed).all() or not np.isfinite(planned).all()):
        raise ValueError("Recentering needs valid corresponding outlines")
    offsets = observed-planned
    offset = np.median(offsets, axis=0)
    if not np.allclose(offsets, offset, rtol=0, atol=1e-4):
        raise ValueError("Outline change exceeds a translation. Scan center unchanged.")
    limit = np.array([config.pixels_x-1, config.pixels_y-1])
    if (limit < 1).any() or (planned < 0).any() or (planned > limit).any():
        raise ValueError("Planned corral outside the original field")
    start = pixel_to_stm(PixelPoint(0, 0), config)
    end = pixel_to_stm(PixelPoint(*limit), config)
    step = np.array([end.x-start.x, end.y-start.y])/limit
    radius = np.array([overview_config.size_x-config.size_x, overview_config.size_y-config.size_y])/2
    if (radius < 0).any():
        raise ValueError("Overview too small for the cell")
    origin = np.array([overview_config.center_x, overview_config.center_y])
    center = np.array([config.center_x, config.center_y]) + offset*step
    x, y = np.clip(center, origin-radius, origin+radius)
    corrected = replace(config, center_x=float(x), center_y=float(y))
    expected = planned + expected_corral_offset(config, corrected, offset)
    if (expected < 0).any() or (expected > limit).any():
        raise ValueError("Cannot cover the corral within this overview. Rescan the overview.")
    return corrected, tuple(float(value) for value in offset)
