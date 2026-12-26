"""Compare DBPE molecule classes at corresponding locations in two STM scans."""
from dataclasses import dataclass

import cv2
import numpy as np

from sitetune_stm.data.molecule_rectangles import DBPE_MOLECULE_CLASSES
from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import ComparisonResult, ImageChangeOutcome
from sitetune_stm.science.coordinates import box_center_axis, molecule_in_view, scan_outline

CHANGED = ImageChangeOutcome.CHANGED
UNCHANGED = ImageChangeOutcome.UNCHANGED
UNCERTAIN = ImageChangeOutcome.UNCERTAIN


@dataclass
class Footprint:
    mask: np.ndarray
    center: np.ndarray
    area: int
    score: float
    contour: np.ndarray
    category: str | None = None

    def evidence(self):
        result = {"contour": self.contour.tolist(), "center": self.center.tolist(), "score": self.score}
        if self.category is not None:
            result["category"] = self.category
        return result


def footprint(mask, score):
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != bool or not mask.any() or not 0 <= score <= 1:
        raise ValueError("Invalid molecule mask or score")
    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(contours, key=cv2.contourArea)
    y, x = np.nonzero(mask)
    return Footprint(mask, np.array([x.mean(), y.mean()]), len(x), float(score),
                     cv2.approxPolyDP(outline, .65, True).reshape(-1, 2))


def predict_instances(model, image):
    output = []
    predict = getattr(model, "predict_instances", None) or model.predict
    for prediction in predict(image):
        category = getattr(prediction, "category", None)
        if category not in DBPE_MOLECULE_CLASSES:
            continue
        obj = footprint(prediction.mask, prediction.score)
        obj.category = category
        if obj.mask.shape != image.shape:
            raise ValueError("Mask is not in scan pixel coordinates")
        if getattr(model, "geometry_kind", None) == "oriented_box":
            # Archive the detector's subpixel geometry. Only the support used to
            # sample and compare the original Z images is rasterized.
            obj.contour = np.asarray(prediction.corners, dtype=np.float32)
            obj.center = np.asarray(prediction.center, dtype=float)
        output.append(obj)
    return output


def target_instance(instances, center):
    if center is None:
        return None
    x, y = round(center.u), round(center.v)
    inside = [i for i, obj in enumerate(instances) if 0 <= x < obj.mask.shape[1]
              and 0 <= y < obj.mask.shape[0] and obj.mask[y, x]]
    if len(inside) == 1:
        return inside[0]
    # Adjacent OBBs can overlap. A saved detector center still identifies its
    # source box to subpixel precision, including a historical clipped target.
    centered = [i for i in inside if np.all(np.abs(instances[i].center - (center.u, center.v)) <= .5)]
    return centered[0] if len(centered) == 1 else None


def _pair_locations(before, after):
    """One-to-one assignment with an unmatched option and no penalty for turning."""
    from scipy.optimize import linear_sum_assignment

    cost = np.full((len(before), len(after) + len(before)), 1.)
    for i, old in enumerate(before):
        search_radius = max(3., 2 * np.sqrt(old.area / np.pi),
                            float(np.max(np.linalg.norm(old.contour-old.center, axis=1))))
        for j, new in enumerate(after):
            if new is None:
                cost[i, j] = 2.
                continue
            displacement = np.linalg.norm(old.center - new.center) / search_radius
            area_difference = min(abs(np.log(new.area / old.area)), 1.)
            cost[i, j] = displacement + .1 * area_difference
    rows, cols = linear_sum_assignment(cost)
    matches = {i: j for i, j in zip(rows.tolist(), cols.tolist()) if j < len(after) and cost[i, j] < 1.}
    ambiguous = set()
    for i, j in matches.items():
        # A competing detection/identity within the gate must be distinguishable.
        contenders = np.flatnonzero((cost[:, j] < 1.) & (cost[:, j] <= cost[i, j] + .15))
        alternatives = np.delete(cost[i, :len(after)], j)
        if len(contenders) > 1 or any((alternatives < 1.) & (alternatives <= cost[i, j] + .15)):
            ambiguous.add(i)
            ambiguous.update(k for k in contenders.tolist() if k not in matches)
    return matches, ambiguous


def _visible_along_axis(obj, valid):
    """Require a majority of measured pixels at each end and in the middle."""
    measured = valid[obj.mask]
    if measured.all():
        return True
    rect = cv2.boxPoints(cv2.minAreaRect(obj.contour.astype(np.float32)))
    _, axis = box_center_axis(rect)
    y, x = np.nonzero(obj.mask)
    positions = x * axis[0] + y * axis[1]
    span = np.ptp(positions)
    if span == 0:
        return measured.mean() > .5
    thirds = np.minimum((3 * (positions - positions.min()) / span).astype(int), 2)
    total = np.bincount(thirds, minlength=3)
    seen = np.bincount(thirds[measured], minlength=3)
    return bool(np.all(2 * seen > total))


def _field_matches(old, after, inside_old, inside_after):
    """Match observable molecules first; a truncated neighbor cannot take an interior match."""
    def assign(left, right):
        matches, ambiguous = _pair_locations([old[i] for i in left], [after[j] for j in right])
        return {left[i]: right[j] for i, j in matches.items()}, {left[i] for i in ambiguous}

    matches, ambiguous = assign(sorted(inside_old), sorted(inside_after))
    # A molecule can be complete in only one observation. Identify the clipped
    # counterpart only at the same location; a nearby orphan must stay uncertain.
    left = [i for i in range(len(old)) if i not in matches and i not in ambiguous]
    right = [j for j, obj in enumerate(after) if obj is not None and j not in matches.values()]
    if left and right:
        remaining, unclear = assign(left, right)
        for i, j in remaining.items():
            if i in unclear or (i in inside_old) == (j in inside_after):
                continue
            a, b = old[i], after[j]
            if (cv2.pointPolygonTest(a.contour.astype(np.float32), tuple(b.center), False) >= 0
                    and cv2.pointPolygonTest(b.contour.astype(np.float32), tuple(a.center), False) >= 0):
                matches[i] = j
    return matches, ambiguous


def compare_molecules(old, new_raw, target, pair, valid, evidence, *, before_valid, pixel_size_nm,
                      after_valid=None):
    """Compare classes only inside the geometric field measured by both scans."""
    quality = evidence["scan_quality"]
    report = quality["molecules"]
    report["pixel_size_nm"] = list(pixel_size_nm)
    shape = before_valid.shape
    after_shape = after_valid.shape if after_valid is not None else shape
    inverse = cv2.invertAffineTransform(pair.warp)
    before_field, after_field = scan_outline(shape), scan_outline(after_shape)
    # Intersect the actual fields once; opposite clipped corners in the two
    # images must both count against the same box's visible area.
    mapped_after_field = cv2.transform(after_field[None, :, :], inverse)[0]
    _, common = cv2.intersectConvexConvex(before_field, mapped_after_field)
    common_before = common.reshape(-1, 2) if common is not None else np.empty((0, 2), np.float32)
    common_after = (cv2.transform(common_before[None, :, :], pair.warp)[0]
                    if len(common_before) >= 3 else common_before)
    inside_old = {i for i, obj in enumerate(old) if molecule_in_view(obj.contour, common_before)}
    inside_after = set()
    after = []
    for j, obj in enumerate(new_raw):
        mask = cv2.warpAffine(obj.mask.astype("uint8"), pair.warp, shape[::-1],
                              flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP).astype(bool)
        if not mask.any():
            after.append(None)
            continue
        center = obj.center @ inverse[:, :2].T + inverse[:, 2]
        contour = obj.contour @ inverse[:, :2].T + inverse[:, 2]
        if molecule_in_view(obj.contour, common_after):
            inside_after.add(j)
        after.append(Footprint(mask, center, int(mask.sum()), obj.score, contour, obj.category))

    # Registration pads its borders for pixel interpolation. The classifier saw
    # the native images: use their actual data masks and the rejected scan bands.
    usable = before_valid.copy() if after_valid is not None else (before_valid & valid)
    if after_valid is not None and not after_valid.all():
        usable &= cv2.warpAffine(after_valid.astype(np.float32), pair.warp, shape[::-1],
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) >= 1
    for start, end in (quality.get("band_alignment") or {}).get("excluded_rows_px", ()):
        usable[start:end] = False

    matches, ambiguous = _field_matches(old, after, inside_old, inside_after)
    extra = sorted(inside_after.difference(matches.values()))
    excluded_old = set(range(len(old))) - inside_old
    excluded_after = set(range(len(new_raw))) - inside_after
    for i, j in matches.items():
        if i not in inside_old or j not in inside_after:
            excluded_old.add(i)
            excluded_after.add(j)
    report.update(target_after=None if target in ambiguous else matches.get(target), unassigned_after=extra,
                  excluded_before=sorted(excluded_old), excluded_after=sorted(excluded_after))
    regions = []
    for i, obj in enumerate(old):
        j = matches.get(i)
        other = after[j] if j is not None else None
        match_state = "ambiguous" if i in ambiguous else "unmatched" if other is None else "matched"
        entry = dict(before=i, after=j if match_state == "matched" else None, match_state=match_state,
                     before_center=obj.center.tolist(), before_category=obj.category, before_confidence=obj.score,
                     status="uncertain", appearance="unresolved", regions=[])
        if i in excluded_old:
            entry.update(match_state="excluded", status="excluded", appearance="outside_common_field",
                         reason="Too little box area or axis visible in the shared field")
        elif match_state == "ambiguous":
            entry["reason"] = "Ambiguous molecule match"
        elif other is None:
            entry["reason"] = "No match in the after scan"
        else:
            delta = other.center - obj.center
            entry.update(after_center=other.center.tolist(), after_category=other.category,
                         after_confidence=other.score, movement_px=float(np.linalg.norm(delta)),
                         movement_nm=float(np.linalg.norm(delta * pixel_size_nm)))
            if (not _visible_along_axis(obj, usable) or not _visible_along_axis(other, usable)
                    or (after_valid is not None and not _visible_along_axis(new_raw[j], after_valid))):
                entry["reason"] = "Invalid pixels or bad lines obscure the center or an end"
            elif obj.category == other.category:
                entry.update(status="present", appearance="class_retained",
                             reason=f"Class {obj.category} retained")
            else:
                x, y, w, h = cv2.boundingRect(obj.mask.astype("uint8"))
                regions.append(BoundingBox(x, y, w, h))
                entry.update(status="class_changed", appearance="class_changed",
                             reason=f"Class {obj.category} → {other.category}", regions=[[x, y, w, h]])
        report["pairs"].append(entry)

    def category_outcome(entries, *, incomplete=False):
        if any(p["status"] == "class_changed" for p in entries):
            return CHANGED
        if not entries or incomplete or any(p["status"] != "present" for p in entries):
            return UNCERTAIN
        return UNCHANGED

    entries = report["pairs"]
    comparable = [p for p in entries if p["status"] != "excluded"]
    incomplete = bool(extra) or valid.mean() < .70

    def summary(entries, state):
        if state is CHANGED:
            return "Class change detected"
        if extra:
            return "Unmatched molecule in the after scan"
        if not entries:
            return "No molecule is sufficiently visible for comparison"
        if valid.mean() < .70:
            return "Insufficient valid overlap"
        if state is UNCERTAIN:
            return next(p["reason"] for p in entries if p["status"] == "uncertain")
        return "All comparable pairs retained their class"

    evidence["change_regions"] = tuple(regions)
    retry = (bool(extra) or valid.mean() < .70 <= before_valid.mean()
             or any(p["status"] == "uncertain" and _visible_along_axis(old[p["before"]], before_valid)
                    for p in comparable))
    if target is None:
        field = category_outcome(comparable, incomplete=incomplete)
        report["field_outcome"] = field.value
        if field is UNCERTAIN and retry:
            quality["retry_post_scan"] = True
        return ComparisonResult(**evidence, outcome=field, reason=summary(comparable, field),
                                target_change=UNCERTAIN, outside_change=UNCERTAIN,
                                target_reason="No target specified", outside_reason="Cannot distinguish the target from other molecules")

    chosen = entries[target]
    target_state = category_outcome([chosen])
    others = [p for p in comparable if p["before"] != target]
    outside = category_outcome(others, incomplete=incomplete)
    if chosen["status"] == "excluded" and molecule_in_view(old[target].contour, before_field):
        retry = True  # A new after scan can bring the pre-scan target back into view.
    if UNCERTAIN in (target_state, outside) and retry:
        quality["retry_post_scan"] = True
    evidence.update(target_detected=chosen["match_state"] == "matched",
                    before_class=chosen["before_category"], before_confidence=chosen["before_confidence"],
                    after_class=chosen.get("after_category"), after_confidence=chosen.get("after_confidence"))
    outside_reason = summary(others, outside)
    reason = f"Target molecule · {chosen['reason']}. Other molecules · {outside_reason}"
    outcome = (CHANGED if CHANGED in (target_state, outside) else
               UNCERTAIN if UNCERTAIN in (target_state, outside) else UNCHANGED)
    return ComparisonResult(**evidence, outcome=outcome, reason=reason,
                            target_change=target_state, outside_change=outside,
                            target_reason=chosen["reason"], outside_reason=outside_reason)
