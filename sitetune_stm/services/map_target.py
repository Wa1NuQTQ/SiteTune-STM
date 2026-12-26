"""Keep a map molecule and its chosen axial end through a fresh STM scan."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, Scan, ScanConfig
from sitetune_stm.science.scan_stability import compare_scan_stability
from sitetune_stm.science.pose_target import arm_placement, oriented_axis


@dataclass(frozen=True)
class MapTarget:
    scan_id: str
    config: ScanConfig
    x: float
    y: float
    angle_deg: float
    score: float
    bbox: BoundingBox
    # Keep the detected molecule's rectangle independent of the return-to-site matching radius.
    obb_corners_px: tuple[tuple[float, float], ...] = ()


def placement_rank(target, offset_nm):
    """Rank by signed-offset site distance in nm, then confidence; infeasible sites sort last."""
    cfg = target.config
    placement = arm_placement(cfg, target, offset_nm)
    if placement is None:
        return (math.inf, -target.score)
    point, _, _ = placement
    dx_nm = (point.u - (cfg.pixels_x - 1) / 2) * cfg.size_x_nm / (cfg.pixels_x - 1)
    dy_nm = (point.v - (cfg.pixels_y - 1) / 2) * cfg.size_y_nm / (cfg.pixels_y - 1)
    return (math.hypot(dx_nm, dy_nm), -target.score)


def closest_placement(candidates, offset_nm):
    """Choose the feasible signed-offset site nearest the center of this local scan (nm)."""
    target = min(candidates, key=lambda item: placement_rank(item, offset_nm), default=None)
    if target is None:
        return None
    placement = arm_placement(target.config, target, offset_nm)
    return (target, placement[0]) if placement is not None else None


def same_arm(source: Scan, fresh: Scan, planned: MapTarget, candidates):
    """Translate the source center, require a unique nearby detection and resolve axis sign."""
    if not candidates:
        return None, "No candidate in the new pre-scan"
    if source.config.direction != fresh.config.direction:
        return None, "Fast-scan direction differs. Cannot verify the selected end."
    if source.channels[ANALYSIS_CHANNEL].shape != fresh.channels[ANALYSIS_CHANNEL].shape:
        return None, "New pre-scan sampling differs from the source cell"
    # Registration measures before→after displacement and rejects periodic aliases.
    # A shift larger than half a molecule width risks locking on an adjacent repeat.
    radius = max(2., min(planned.bbox.width, planned.bbox.height) * .5)
    motion = compare_scan_stability(source.channels[ANALYSIS_CHANNEL],
                                    fresh.channels[ANALYSIS_CHANNEL], tolerance_px=radius)
    if not motion.stable:
        return None, f"Cannot verify the original molecule · {motion.reason}"
    center = np.array((planned.x + motion.dx_px, planned.y + motion.dy_px))
    near = [(p, m) for p, m in candidates if np.linalg.norm(center - (p.x, p.y)) <= radius]
    if len(near) != 1:
        return None, "No unique match for the original molecule"
    prediction, molecule = near[0]
    cosine = float(np.dot(oriented_axis(source.config, planned.angle_deg),
                          oriented_axis(fresh.config, prediction.angle_deg)))
    if abs(cosine) < math.cos(math.radians(30)):
        return None, "Molecular axis differs from the original"
    return (prediction, molecule, 1 if cosine >= 0 else -1), ""
