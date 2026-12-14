"""A clearing region enclosed by an ordered ring of detected molecular rods."""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from sitetune_stm.science.corral_registration import register_corral_translation
from sitetune_stm.science.corral_vacancy import CorralVacancy
from sitetune_stm.science.corral_scan_center import corral_frames_compatible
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
    """Use the observed fence to choose translation; background ambiguity is advisory."""
    if not corral_frames_compatible(reference, latest):
        raise ValueError("清除区域的视野或采样已改变。")
    workpoint = compare_imaging_workpoints(reference.workpoint, latest.workpoint)
    if workpoint["status"] in {"mismatch", "feedback_inactive"}:
        raise ValueError("前后图的成像工作点或反馈状态不一致")
    required = max(3, math.ceil(len(ring)*MIN_BOUNDARY_FRACTION))
    evidence.update(method=REGION_MATCH_POLICY, boundary_total=len(ring), boundary_required=required,
                    boundary_min_fraction=MIN_BOUNDARY_FRACTION, background_is_advisory=True,
                    reference_scan_id=reference.id, current_scan_id=latest.id)
    points = np.asarray(outline, float)
    old_centers = np.asarray([m.center for m in ring])
    lengths = np.asarray([math.dist(*m.ends) for m in ring])
    seeds = [np.zeros(2)] if reference.id == latest.id else []
    background = {}
    if reference.id != latest.id:
        # Keep the image proposals, including all alternatives rejected by the
        # former background-ambiguity gate. A weak image cannot veto the fence.
        try:
            pair = CorralVacancy(reference, latest)
            if not pair.reason:
                excluded = np.zeros(pair.before.shape, np.uint8)
                cv2.fillPoly(excluded, [np.rint(points).astype(np.int32)], 1)
                background = register_corral_translation(pair.before, pair.after,
                    before_valid=pair.before_valid, after_valid=pair.after_valid,
                    excluded_before=excluded, region_outline=points)
                seeds.extend(np.asarray(c["shift_px"]) for c in background.get("candidates", ()))
                if background.get("verified"):
                    seeds.append(np.asarray(background["shift_px"]))
            else:
                background = {"reason": pair.reason}
        except (ValueError, cv2.error, FloatingPointError) as error:
            background = {"reason_code": "background_diagnostic_failed", "reason": str(error)}
        # Translation votes from the boundary detections also work when the
        # outside texture is blurred, periodic, masked or otherwise unhelpful.
        vectors, owners = [], []
        for i, old in enumerate(ring):
            axis = np.subtract(*old.ends)
            for obj in detected:
                other = np.subtract(*obj.ends)
                length = np.linalg.norm(other)
                if (.7*lengths[i] <= length <= 1.3*lengths[i] and
                        abs(axis @ other) >= lengths[i]*length*math.cos(math.radians(25))):
                    vectors.append(np.subtract(obj.center, old.center))
                    owners.append(i)
        if vectors:
            vectors, owners = np.asarray(vectors), np.asarray(owners)
            neighborhoods = cKDTree(vectors).query_ball_point(vectors, max(2., .5*float(lengths.max())))
            order = sorted(range(len(vectors)), key=lambda i: -len(np.unique(owners[neighborhoods[i]])))
            seen = set()
            for i in order:
                shift = np.median(vectors[neighborhoods[i]], axis=0)
                key = tuple(np.rint(shift).astype(int))
                if key not in seen:
                    seeds.append(shift)
                    seen.add(key)
                if len(seen) >= 128:
                    break
    evidence["background"] = {key: background[key] for key in
        ("verified", "reason_code", "reason", "candidates") if key in background}
    candidates, identities = [], set()
    for seed in seeds:
        shift = np.asarray(seed, float)
        for _ in range(3):
            matches = boundary_matches(ring, detected, shift)
            if not matches:
                break
            refined = np.median([np.asarray(detected[j].center)-old_centers[i] for i, j in matches.items()], axis=0)
            if np.linalg.norm(refined-shift) < .001:
                break
            shift = refined
        matches = boundary_matches(ring, detected, shift)
        evidence["boundary_best_count"] = max(evidence.get("boundary_best_count", 0), len(matches))
        if len(matches) < required:
            continue
        identity = tuple(sorted(matches.items()))
        if identity in identities:
            continue
        identities.add(identity)
        error = float(np.median([np.linalg.norm(np.asarray(detected[j].center)-old_centers[i]-shift)/lengths[i]
                                for i, j in matches.items()]))
        scores = [c["score"] for c in background.get("candidates", ())
                  if np.linalg.norm(np.asarray(c["shift_px"])-shift) < .25*float(np.median(lengths))]
        candidates.append({"shift_px": shift.tolist(), "matches": matches, "count": len(matches),
                           "relative_error": error, "background_score": max(scores, default=-1.)})
    candidates.sort(key=lambda c: (-c["count"], c["relative_error"], -c["background_score"]))
    evidence["candidates"] = [{key: c[key] for key in ("shift_px", "count", "relative_error", "background_score")}
                              for c in candidates[:8]]
    if not candidates:
        raise CorralRegionUnresolved(f"围栏边界确认 {evidence.get('boundary_best_count', 0)}/{len(ring)}，未达到 80%，继续寻找目标围栏。")
    # Alternatives supported by the same observed rods are one fence. Only
    # genuinely distinct physical fences need target-identity disambiguation.
    groups = []
    for candidate in candidates:
        ids = set(candidate["matches"].values())
        for group in groups:
            if any(len(ids & set(other["matches"].values())) / min(candidate["count"], other["count"]) >= .8
                   for other in group):
                group.append(candidate)
                break
        else:
            groups.append([candidate])
    evidence["fence_locations"] = len(groups)
    if len(groups) > 1:
        scores = sorted(((max(c["background_score"] for c in group), i) for i, group in enumerate(groups)), reverse=True)
        if scores[0][0] < .7 or scores[0][0]-scores[1][0] < .025:
            raise CorralRegionUnresolved("检测到两处不同位置的相似围栏，尚不能确认哪一处是目标围栏")
        best = groups[scores[0][1]][0]
    else:
        best = groups[0][0]
    shift = np.asarray(best["shift_px"])
    wall = [detected[j] for j in best["matches"].values()]
    residuals = [np.linalg.norm(np.asarray(detected[j].center)-old_centers[i]-shift)
                 for i, j in best["matches"].items()]
    evidence.update(verified=True, shift_px=best["shift_px"], boundary_confirmed=len(wall),
                    boundary_fraction=len(wall)/len(ring),
                    uncertainty_px=max(.5, .3+float(np.percentile(residuals, 90))),
                    reason="目标围栏边界确认达到 80%，按分子识别继续",
                    matched_boundary_indices=[i+1 for i in best["matches"]],
                    missing_boundary_indices=[i+1 for i in range(len(ring)) if i not in best["matches"]])
    return points+shift, wall
