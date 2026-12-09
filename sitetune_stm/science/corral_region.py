"""A clearing region enclosed by an ordered ring of detected molecular rods."""
import math

import cv2
import numpy as np

from sitetune_stm.science.corral_registration import register_corral_translation
from sitetune_stm.science.corral_vacancy import CorralVacancy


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
    if not math.isfinite(tolerance_px) or tolerance_px < 0:
        raise ValueError("围栏允许位移须为非负有限值。")
    if reference.config != latest.config:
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
                                              after_valid=pair.after_valid, excluded_before=excluded.astype(bool))
        if not evidence["verified"]:
            raise ValueError(evidence["reason"])
        shift = np.asarray(evidence["shift_px"])
        if np.linalg.norm(shift) > tolerance_px:
            raise ValueError("围栏相对原始扫描的位移超限。")
        points = points + shift
        if (points < 0).any() or (points > limit).any():
            raise ValueError("复扫未覆盖完整围栏。")
        roi = np.zeros((height, width), np.uint8)
        cv2.fillPoly(roi, [np.rint(points).astype(np.int32)], 1)
        if not pair.after_valid[roi.astype(bool)].all():
            raise ValueError("围栏内有坏扫线或无效高度，需重新扫描。")
    return points


def find_boundary(ring, detected, shift):
    """A missing or nonunique wall member cannot authorize clearing."""
    wall = []
    for old in ring:
        expected = np.asarray(old.center) + shift
        axis = np.subtract(*old.ends)
        length = np.linalg.norm(axis)
        matches = []
        for obj in detected:
            if np.linalg.norm(expected-obj.center) > .25*length:
                continue
            new_axis = np.subtract(*obj.ends)
            new_length = np.linalg.norm(new_axis)
            if (.7*length <= new_length <= 1.3*length and
                    abs(axis @ new_axis) >= length*new_length*math.cos(math.radians(25))):
                matches.append(obj)
        if len(matches) != 1:
            raise ValueError("复扫未能唯一确认全部边界分子，已暂停清除。")
        wall.append(matches[0])
    return wall
