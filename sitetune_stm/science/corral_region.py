"""A clearing region enclosed by an ordered ring of detected molecular rods."""
import math

import cv2
import numpy as np

from sitetune_stm.science.corral_registration import locate_corral_field, register_corral_translation
from sitetune_stm.science.corral_vacancy import CorralVacancy
from sitetune_stm.science.corral_scan_center import RECENTER_TOLERANCE_PX, corral_frames_compatible
from sitetune_stm.domain.workpoint import compare_imaging_workpoints


MIN_BOUNDARY_FRACTION = .8
REGION_MATCH_POLICY = "detected-boundary-80-v1"
CORRAL_COMPLETION_POLICY = "all-boundaries-empty-single-frame-v1"


class CorralRegionUnresolved(ValueError):
    """A valid scan lacks enough information to identify one planned boundary."""


def _intersect(a, b, c, d):
    """Include collinear contact between non-adjacent boundary segments."""
    if (np.maximum(np.minimum(a, b), np.minimum(c, d)) >
            np.minimum(np.maximum(a, b), np.maximum(c, d))).any():
        return False

    def side(p, q, r):
        x, y = q - p
        u, v = r - p
        return x*v - y*u

    return side(a, b, c)*side(a, b, d) <= 0 and side(c, d, a)*side(c, d, b) <= 0


def boundary_outline(molecules):
    """Join facing rod ends; each rod must connect to its two neighbors at opposite ends."""
    ring = tuple(molecules)
    if len(ring) < 3 or len({tuple(m.center) for m in ring}) != len(ring):
        raise ValueError("请依次选择至少三个不同的边界分子。")
    ends = np.asarray([m.ends for m in ring], dtype=float)
    corners = np.asarray([m.corners for m in ring], dtype=float)
    if not np.isfinite(ends).all() or not np.isfinite(corners).all():
        raise ValueError("边界分子坐标无效。")
    lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    widths = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).min(axis=1)
    if np.any(widths <= 0) or np.any(lengths < 1.2*widths):
        raise ValueError("边界分子的主轴不明确。")
    incoming, outgoing, polygon = {}, {}, []
    for i, obj in enumerate(ring):
        j = (i + 1) % len(ring)
        distances = np.linalg.norm(ends[i, :, None] - ends[j, None, :], axis=2)
        a, b = np.unravel_index(distances.argmin(), distances.shape)
        # A fitted box need not end exactly on the junction. Allow at most a
        # molecular width, capped below half a rod to avoid bridging an open site.
        if distances[a, b] > min((widths[i]+widths[j])/2, .45*min(lengths[i], lengths[j])):
            raise ValueError("相邻边界分子的末端不相接，请补选缺口处的分子。")
        outgoing[i], incoming[j] = a, b
        polygon.extend((obj.center, (ends[i, a] + ends[j, b]) / 2))
    if any(incoming[i] == outgoing[i] for i in incoming):
        raise ValueError("边界在同一端折返，请沿分子逐个闭合。")
    pts = np.asarray(polygon, dtype=float)
    n = len(pts)
    if (cv2.contourArea(pts.astype(np.float32)) < 1 or
            any(_intersect(pts[i], pts[(i+1) % n], pts[j], pts[(j+1) % n])
                for i in range(n) for j in range(i+2, n) if (j+1) % n != i)):
        raise ValueError("分子边界自交或没有围成区域。")
    return tuple(map(tuple, pts))


def region_occupants(molecules, outline, *, boundary_molecules=()):
    protected = {tuple(m.center) for m in boundary_molecules}
    polygon = np.asarray(outline, dtype=np.float32)
    return tuple(m for m in molecules if tuple(m.center) not in protected and
                 cv2.pointPolygonTest(polygon, tuple(m.center), False) > 0)


def region_center(outline):
    moments = cv2.moments(np.asarray(outline, dtype=np.float32))
    return np.array([moments["m10"], moments["m01"]]) / moments["m00"]


def mapped_region(reference, latest, outline, tolerance_px):
    """Translate the reference frame's ring without capping its measured shift."""
    if not math.isfinite(tolerance_px) or tolerance_px < 0:
        raise ValueError("扫描稳定性容差须为非负有限值。")
    if not corral_frames_compatible(reference, latest):
        raise ValueError("清除区域的视野或采样已改变。")
    points = np.asarray(outline, dtype=np.float64)
    height, width = reference.channels["Z"].shape
    limit = (width-1, height-1)
    if not np.isfinite(points).all() or (points < 0).any() or (points > limit).any():
        raise ValueError("围栏边界超出原始扫描视野。")
    if reference.id != latest.id:
        pair = CorralVacancy(reference, latest, tolerance_px)
        if pair.reason:
            raise ValueError(pair.reason)
        excluded = np.zeros((height, width), np.uint8)
        cv2.fillPoly(excluded, [np.rint(points).astype(np.int32)], 1)
        evidence = register_corral_translation(pair.before, pair.after, before_valid=pair.before_valid,
                                              after_valid=pair.after_valid, excluded_before=excluded.astype(bool),
                                              region_outline=points)
        if not evidence["verified"]:
            raise ValueError(evidence["reason"])
        shift = np.asarray(evidence["shift_px"])
        # This is drift accumulated since planning, not motion between adjacent
        # scans. Reliable registration and complete measured coverage locate
        # the ring; displacement magnitude alone must not reject it.
        points = points + shift
        if (points < 0).any() or (points > limit).any():
            raise ValueError("复扫未覆盖完整围栏。")
        roi = np.zeros((height, width), np.uint8)
        cv2.fillPoly(roi, [np.rint(points).astype(np.int32)], 1)
        if not pair.after_valid[roi.astype(bool)].all():
            raise ValueError("围栏内有坏扫线或无效高度，需重新扫描。")
    return points


def boundary_matches(ring, detected, shift):
    """Return one-to-one observed wall members without inventing missing ones."""
    if not ring or not detected:
        return {}
    old_centers = np.asarray([obj.center for obj in ring]) + shift
    centers = np.asarray([obj.center for obj in detected])
    axes = np.asarray([np.subtract(*obj.ends) for obj in ring])
    other_axes = np.asarray([np.subtract(*obj.ends) for obj in detected])
    lengths, other_lengths = np.linalg.norm(axes, axis=1), np.linalg.norm(other_axes, axis=1)
    distances = np.linalg.norm(old_centers[:, None]-centers[None], axis=2)
    compatible = ((distances <= .25*lengths[:, None])
                  & (other_lengths[None] >= .7*lengths[:, None])
                  & (other_lengths[None] <= 1.3*lengths[:, None])
                  & (np.abs(axes @ other_axes.T) >= lengths[:, None]*other_lengths[None]*math.cos(math.radians(25))))
    matches = [np.flatnonzero(row).tolist() for row in compatible]
    unique = [values[0] for values in matches if len(values) == 1]
    return {i: values[0] for i, values in enumerate(matches)
            if len(values) == 1 and unique.count(values[0]) == 1}


def find_boundary(ring, detected, shift, *, minimum_fraction=1.):
    matches = boundary_matches(ring, detected, shift)
    required = max(3, math.ceil(len(ring)*minimum_fraction))
    if len(matches) < required:
        raise ValueError(f"围栏边界确认 {len(matches)}/{len(ring)}，未达到 {minimum_fraction:.0%}，继续寻找目标围栏。")
    return [detected[j] for j in matches.values()]


def locate_detected_region(reference, latest, outline, ring, detected, *, evidence):
    """Keep the original site through large jumps and fit its wall on the latest frame."""
    if not corral_frames_compatible(reference, latest):
        raise ValueError("清除区域的视野或采样已改变。")
    workpoint = compare_imaging_workpoints(reference.workpoint, latest.workpoint)
    if workpoint["status"] in {"mismatch", "feedback_inactive"}:
        raise ValueError("前后图的成像工作点或反馈状态不一致")
    required = max(3, math.ceil(len(ring)*MIN_BOUNDARY_FRACTION))
    evidence.update(method=REGION_MATCH_POLICY, boundary_total=len(ring), boundary_required=required,
                    boundary_min_fraction=MIN_BOUNDARY_FRACTION,
                    reference_scan_id=reference.id, current_scan_id=latest.id)
    points = np.asarray(outline, float)
    old_centers = np.asarray([m.center for m in ring])
    tolerance = .25*float(np.median([math.dist(*m.ends) for m in ring]))
    limit = np.array(latest.channels["Z"].shape[::-1])-1
    field = {}
    seed = np.zeros(2)
    if reference.id != latest.id:
        pair = CorralVacancy(reference, latest)
        if pair.reason:
            raise CorralRegionUnresolved(pair.reason)
        interior = np.zeros(pair.before.shape, np.uint8)
        cv2.fillPoly(interior, [np.rint(points).astype(np.int32)], 1)
        interior = interior.astype(bool)
        field = locate_corral_field(pair, interior)
        evidence["field_match"] = field
        if "shift_px" not in field:
            raise CorralRegionUnresolved("复扫与前图缺少可核对的共同视野")
        seed = np.asarray(field["shift_px"])
        if not field["verified"]:
            if np.linalg.norm(seed) > RECENTER_TOLERANCE_PX:
                raise CorralRegionUnresolved("大幅位移未通过原围栏特征核对，不能用相似分子圈代替")
            # For a small ambiguous shift, independently check the undisturbed
            # background. Repeated wall geometry alone cannot identify the site.
            background = register_corral_translation(
                pair.before, pair.after, before_valid=pair.before_valid, after_valid=pair.after_valid,
                excluded_before=interior, region_outline=points)
            evidence["background"] = {key: background[key] for key in
                ("verified", "reason_code", "reason", "candidates", "shift_px") if key in background}
            if not background["verified"] or math.dist(seed, background["shift_px"]) > tolerance:
                raise CorralRegionUnresolved("整图和圈外背景无法共同确认原围栏位置，继续复扫")
        if (points+seed < 0).any() or (points+seed > limit).any():
            raise CorralRegionUnresolved("原围栏部分移出视野，此图仅用于定位，不能提取")

    # Refine only the image-supported location. A second search over all rods
    # could jump one lattice period to a more complete but unrelated wall.
    shift = seed
    for _ in range(3):
        matches = boundary_matches(ring, detected, shift)
        if not matches:
            break
        refined = np.median([np.asarray(detected[j].center)-old_centers[i] for i, j in matches.items()], axis=0)
        if math.dist(refined, shift) < .001:
            break
        shift = refined
    matches = boundary_matches(ring, detected, shift)
    evidence["boundary_best_count"] = len(matches)
    if len(matches) < required:
        raise CorralRegionUnresolved(f"围栏边界确认 {len(matches)}/{len(ring)}，未达到 80%，继续寻找目标围栏。")
    if math.dist(shift, seed) > tolerance:
        raise CorralRegionUnresolved("边界位置与整图位移不一致，需重新确认原围栏")
    if np.linalg.norm(shift) > RECENTER_TOLERANCE_PX and not field.get("landmark", {}).get("distinctive"):
        raise CorralRegionUnresolved("仅有相似分子圈，缺少大幅位移的原围栏证据")
    if (points+shift < 0).any() or (points+shift > limit).any():
        raise CorralRegionUnresolved("未完整覆盖原围栏，不能继续提取")
    wall = [detected[j] for j in matches.values()]
    residuals = [np.linalg.norm(np.asarray(detected[j].center)-old_centers[i]-shift)
                 for i, j in matches.items()]
    evidence.update(verified=True, shift_px=shift.tolist(), boundary_confirmed=len(wall),
                    boundary_fraction=len(wall)/len(ring),
                    uncertainty_px=max(.5, .3+float(np.percentile(residuals, 90))),
                    reason="原围栏位置核对通过，边界确认达到 80%",
                    matched_boundary_indices=[i+1 for i in matches],
                    missing_boundary_indices=[i+1 for i in range(len(ring)) if i not in matches])
    return points+shift, wall
