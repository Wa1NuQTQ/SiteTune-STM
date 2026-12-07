"""Compare instance locations and retained STM contrast under in-plane rigid rotations."""
from dataclasses import dataclass

import cv2
import numpy as np

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import ComparisonResult, ImageChangeOutcome

METHOD = "molecule-loss-paired-profile-v5"
# A quarter of the original end contrast exceeds the largest end-to-end
# imbalance in the calibration repeat scans. Local noise still has to agree.
END_CONTRAST_MARGIN = .25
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
    clipped: bool = False
    morphology: str | None = None
    category: str | None = None

    def evidence(self):
        result = {"contour": self.contour.tolist(), "center": self.center.tolist(), "score": self.score}
        if self.morphology is not None:
            result["morphology"] = self.morphology
        if self.category is not None:
            result["category"] = self.category
        return result


def footprint(mask, score):
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != bool or not mask.any() or not 0 <= score <= 1:
        raise ValueError("分子模型返回的实例掩码或分数无效")
    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(contours, key=cv2.contourArea)
    y, x = np.nonzero(mask)
    return Footprint(mask, np.array([x.mean(), y.mean()]), len(x), float(score),
                     cv2.approxPolyDP(outline, .65, True).reshape(-1, 2))


def predict_instances(model, image):
    output = []
    predict = getattr(model, "predict_instances", None) or model.predict
    for prediction in predict(image):
        obj = footprint(prediction.mask, prediction.score)
        if obj.mask.shape != image.shape:
            raise ValueError("分子掩码未映射回扫描图像素")
        if getattr(model, "geometry_kind", None) == "oriented_box":
            # Archive the detector's subpixel geometry. Only the support used to
            # sample and compare the original Z images is rasterized.
            obj.contour = np.asarray(prediction.corners, dtype=np.float32)
            obj.center = np.asarray(prediction.center, dtype=float)
            obj.morphology = getattr(prediction, "morphology", None)
            obj.category = getattr(prediction, "category", None)
            obj.clipped = bool(np.any(obj.contour < 0) or np.any(obj.contour > np.array(image.shape[::-1]) - 1))
        output.append(obj)
    return output


def target_instance(instances, center):
    if center is None:
        return None
    x, y = round(center.u), round(center.v)
    inside = [i for i, obj in enumerate(instances) if 0 <= x < obj.mask.shape[1]
              and 0 <= y < obj.mask.shape[0] and obj.mask[y, x]]
    return inside[0] if len(inside) == 1 else None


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


def _axes(obj):
    y, x = np.where(obj.mask)
    coords = np.stack((x - obj.center[0], y - obj.center[1]))
    values, vectors = np.linalg.eigh(coords @ coords.T / obj.area)
    return vectors[:, 1], np.maximum(1., 2 * np.sqrt(np.maximum(values[::-1], 0.)))


def _affected_end(strips, noise):
    """A local end change needs a surviving opposite end and middle."""
    if not {"end_a", "middle", "end_b"} <= strips.keys():
        return None
    gain = {}
    for name, section in strips.items():
        pre = section["before_contrast"]
        if pre <= max(.035, 4 * noise):
            return None
        gain[name] = section["after_contrast"] / pre
    for name, other in (("end_a", "end_b"), ("end_b", "end_a")):
        if (abs(gain[other]-1) <= END_CONTRAST_MARGIN and abs(gain["middle"]-1) <= END_CONTRAST_MARGIN
                and min(1., gain[other])-gain[name] >= END_CONTRAST_MARGIN
                and strips[name]["before_contrast"]-strips[name]["after_contrast"] >= 4 * noise):
            return name
    return None


def _assembly_shaft_vacancy(ref, post, support, features, core, valid, neighbors, background_limit, amplitude):
    """A missing bridge can leave bright shared junctions at both ends."""
    shaft = features & core
    core_support = support & core
    if shaft.sum() < 12 or (valid & core_support).sum() < .95 * core_support.sum():
        return False
    if np.percentile(np.abs(post[shaft]), 90) > max(background_limit, .18 * amplitude):
        return False
    if np.median(np.abs(ref[shaft] - post[shaft])) < .45 * amplitude:
        return False
    bright = valid & (np.abs(post) > max(2 * background_limit, .32 * amplitude))
    count, labels = cv2.connectedComponents(bright.astype("uint8"), connectivity=8)
    if count <= 1:
        return True
    anchored = np.unique(labels[neighbors & bright])
    residual = bright & features & ~np.isin(labels, anchored)
    # A resolved fragment on the former arm prevents a whole-removal claim.
    return residual.sum() < max(4, .08 * features.sum())


def _loss_in_frame(old, new, reference, aligned, valid, noise, occupied, other_after, *, check_shaft=False):
    """Search orientation at the measured site, then test for coherent lost contrast.

    Resampling uses a compact square centered on the old molecule and never
    rescales one molecule to fit the other. All reported boxes stay in before pixels.
    """
    x, y, w, h = cv2.boundingRect(old.contour)
    if old.clipped or x <= 0 or y <= 0 or x+w >= valid.shape[1] or y+h >= valid.shape[0]:
        return "uncertain", "前图分子位于视野边界", [], {"before_insufficient": True, "clipped_before": True}
    if new is not None and new.clipped:
        return "uncertain", "后图分子位于视野边界", [], {"clipped_after": True}
    if old.area < 24 or len(old.contour) < 3:
        return "uncertain", "分子轮廓过小", [], {"before_insufficient": True}
    reach = np.max(np.linalg.norm(old.contour - old.center, axis=1))
    axis, lengths = _axes(old)
    major, minor = lengths
    # Sample substrate on both sides of the shaft. The ends of a bridge
    # frequently join other bright molecules and make poor background probes.
    yy, xx = np.ogrid[:valid.shape[0], :valid.shape[1]]
    xoff, yoff = xx-old.center[0], yy-old.center[1]
    axial = xoff * axis[0] + yoff * axis[1]
    lateral = yoff * axis[0] - xoff * axis[1]
    outer = (np.abs(axial) <= .85*major) & (np.abs(lateral) >= 1.2*minor) & (np.abs(lateral) <= 2.6*minor)
    outer &= ~old.mask & ~occupied & ~other_after & valid
    if new is not None:
        outer &= ~new.mask
    if old.area - np.count_nonzero(valid & old.mask) > .08 * old.area or outer.sum() < 12:
        return "uncertain", "分子或周围背景的有效面积不足", [], {}
    if new is not None and np.count_nonzero(valid & new.mask) < .92 * new.area:
        return "uncertain", "后图分子有效面积不足", [], {}
    if new is not None and np.count_nonzero(other_after & new.mask) > .15 * new.area:
        return "uncertain", "后图相邻分子的轮廓重叠", [], {}
    outer_values = reference[outer]
    polarity = 1. if np.median(reference[old.mask & valid]) >= np.median(outer_values) else -1.
    # Use the substrate-like half of these pre-defined bands. Selecting by
    # before intensity avoids selecting away an actual post-manipulation change.
    outer &= polarity*reference <= np.median(polarity*outer_values)
    if min((outer & (lateral < 0)).sum(), (outer & (lateral >= 0)).sum()) < 4:
        return "uncertain", "分子两侧缺少可比较的背景", [], {}
    background = float(np.median(reference[outer]))
    difference = (aligned-reference)[outer]
    delta_bg = float(np.median(difference))
    variance = max(.008, float(1.4826 * np.median(np.abs(difference-delta_bg))))
    step = max(1., reach / 32.)
    radius = int(np.ceil(reach / step)) + 2
    uy, ux = np.mgrid[-radius:radius+1, -radius:radius+1].astype("float32") * step
    cx, cy = old.center
    mx, my = ux + np.float32(cx), uy + np.float32(cy)

    def sample(image, px, py, interp=cv2.INTER_LINEAR):
        return cv2.remap(image, px, py, interp, borderMode=cv2.BORDER_CONSTANT)

    # Match the effective resolution of old and rotated samples.
    ref = sample(reference, mx, my) - background
    support = sample(old.mask.astype("uint8"), mx, my, cv2.INTER_NEAREST).astype(bool)
    validity = valid.astype("float32")
    after_validity = (valid & ~other_after).astype("float32")
    supported = support & (sample(validity, mx, my) >= .999)
    supported &= ~sample(occupied.astype("uint8"), mx, my, cv2.INTER_NEAREST).astype(bool)
    if np.count_nonzero(supported) < .85 * support.sum():
        return "uncertain", "相邻分子重叠或有效覆盖不足", [], {
            "before_insufficient": bool((occupied & old.mask).sum() > .15*old.area)}
    signal = np.abs(ref)
    if supported.sum() < 12:
        return "uncertain", "有效分子像素不足", [], {}
    amplitude = max(.035, float(np.percentile(signal[supported], 80)))
    # Whether the BEFORE image contains a bridge is independent of the AFTER
    # image. Estimate its noise from neighbouring before substrate pixels.
    outer0 = reference[outer]
    before_noise = float(1.4826*np.median(np.abs(outer0-background)))
    floor = max(.035, .28*amplitude, 2*before_noise)
    features = supported & (signal >= floor)
    if features.sum() < max(9, .20 * support.sum()):
        return "uncertain", "分子与背景的起伏不足", [], {
            "before_insufficient": True, "amplitude": amplitude, "before_sideband_noise": before_noise}
    # A lost end can move the estimated mask centroid. Compare about both
    # centers as well as the unshifted site, using translations only.
    centers = [old.center]
    if new is not None:
        if np.linalg.norm(new.center-old.center) > .5:
            centers.extend([new.center, .5*(old.center + new.center)])
        # A change of one end can pull a mask centroid a few samples. Permit
        # small rigid corrections only, never a local stretch to fit the end.
        correction = max(1., .12*minor)
        centers.extend(new.center + correction*np.asarray([ox,oy]) for ox,oy in
                       ((1,0),(-1,0),(0,1),(0,-1)))
        new_support = new.mask.astype("uint8")
    def match_angle(angle, best, trial_centers):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        dx, dy = c*ux - s*uy, s*ux + c*uy
        for center in trial_centers:
            px = dx + np.float32(center[0])
            py = dy + np.float32(center[1])
            good = features & (sample(after_validity, px, py) >= .999)
            if good.sum() < .90 * features.sum():
                continue
            post = sample(aligned, px, py) - (background + delta_bg)
            error = np.abs((ref-post)[good])
            # Robust to a missing branch while keeping its error in the evidence.
            metric = float(np.mean(np.minimum(error / amplitude, 1.)))
            if new is not None:
                overlap = sample(new_support, px, py, cv2.INTER_NEAREST)[good].mean()
                if overlap < .20:
                    continue
                cost = metric + .10 * (1-overlap)
            else:
                cost = metric
            if best is None or cost < best[0]:
                best = (cost, angle, good, post, px, py, metric, center)
        return best

    best = None
    # Independent axes give a direct rotation estimate up to a half turn.
    # Include zero because a partially missing end can skew a fitted ellipse.
    angles = range(0, 360, 10)
    if new is not None and major > 1.3*minor:
        new_axis, new_lengths = _axes(new)
        if new_lengths[0] > 1.3*new_lengths[1]:
            turn = np.rad2deg(np.arctan2(new_axis[1],new_axis[0]) - np.arctan2(axis[1],axis[0]))
            angles = sorted({int(round(a + d)) % 360 for a in (0., 180., turn, turn+180.)
                             for d in (-12,-6,0,6,12)})
    for angle in angles:
        best = match_angle(angle, best, centers)
    if new is None:
        # A missed instance has no after centroid. A fixed rotation centre can
        # turn a small translation of an intact molecule into a spurious lost end.
        shift = max(1, int(np.ceil(min(.65 * reach, 2 * minor) / step)))
        span = radius + shift
        by, bx = np.mgrid[-span:span+1, -span:span+1].astype("float32") * step
        roi = sample(aligned, bx + np.float32(cx), by + np.float32(cy)) - (background + delta_bg)
        roi_valid = (sample(after_validity, bx + np.float32(cx), by + np.float32(cy)) >= .999).astype("float32")
        dims = (2*radius+1, 2*radius+1)
        feature_mask = features.astype("float32")
        for angle in angles:
            rotate = cv2.getRotationMatrix2D((radius, radius), -angle, 1.)
            pattern = cv2.warpAffine(ref, rotate, dims)
            weight = cv2.warpAffine(feature_mask, rotate, dims)
            weight = (weight >= .95).astype("uint8")
            if weight.sum() < 9:
                continue
            cost = cv2.matchTemplate(roi, pattern, cv2.TM_SQDIFF, mask=weight)
            coverage = cv2.matchTemplate(roi_valid, weight.astype("float32"), cv2.TM_CCORR)
            cost[coverage < .98*weight.sum()] = np.inf
            if not np.isfinite(cost).any():
                continue
            iy, ix = np.unravel_index(np.argmin(cost), cost.shape)
            candidate = old.center + step * np.array([ix-shift, iy-shift])
            best = match_angle(angle, best, [candidate])
    if best is None:
        return "uncertain", "旋转对应位置超出有效视野", [], {}
    coarse_angle = best[1]
    for offset in (-2, -1, 1, 2, 3):
        best = match_angle((coarse_angle + offset) % 360, best, [best[-1]])
    _, angle, good, post, aligned_x, aligned_y, metric, _ = best
    # Count loss only when the old contrast approaches local background.
    near_background = np.abs(post) < np.maximum(2.5*variance, .36*signal)
    lost = good & near_background & (np.abs(ref-post) > max(.14*amplitude, 4*variance))
    retained = good & (np.abs(ref-post) <= np.maximum(3*variance, .32*signal))
    loss_fraction = float(lost.sum() / good.sum())
    retained_fraction = float(retained.sum() / good.sum())
    local_axis = (ux*axis[0]+uy*axis[1])/major
    strips = {}
    for name, section in (("end_a", local_axis <= -.35), ("middle", np.abs(local_axis) < .35),
                          ("end_b", local_axis >= .35)):
        section = good & section
        if section.sum() < max(4, .04*good.sum()):
            continue
        strips[name] = {
            "before_contrast": float(np.median(polarity*ref[section])),
            "after_contrast": float(np.median(polarity*post[section])),
            "lost_fraction": float(lost[section].mean()),
        }
    # Require spatial support at two smoothing scales. Invalid source samples
    # contribute to neither the numerator nor the weight of a local estimate.
    # A small uniform gain changes levels throughout a molecule but keeps
    # its shape. Correct gain for the SHAPE test alone. Loss below still uses
    # the common registered height scale, so a disappearing end is not fitted away.
    gain = float(np.median(post[good] / ref[good]))
    deviation = post - np.clip(gain, .75, 1.33)*ref
    signed_maps = []
    for sigma in (1., 2.):
        weights = cv2.GaussianBlur(good.astype("float32"), (0, 0), sigma)
        mean = cv2.GaussianBlur(np.where(good, deviation, 0.), (0, 0), sigma)/np.maximum(.01, weights)
        signed_maps.append(np.where(weights >= .55, mean, 0.))
    change_floor = max(.10*amplitude, 3.5*variance, .035)
    persistent = (good & (signed_maps[0]*signed_maps[1] > 0)
                  & (np.minimum(np.abs(signed_maps[0]),np.abs(signed_maps[1])) > change_floor))
    _, _, var_stats, _ = cv2.connectedComponentsWithStats(persistent.astype("uint8"), connectivity=8)
    changed_fraction = float(np.max(var_stats[1:,cv2.CC_STAT_AREA], initial=0) / good.sum())
    n, labels, stats, _ = cv2.connectedComponentsWithStats(lost.astype("uint8"), connectivity=8)
    min_size = max(4, round(.06 * good.sum()))
    boxes = []
    for index in range(1, n):
        if stats[index, cv2.CC_STAT_AREA] >= min_size:
            rows, cols = np.nonzero(labels == index)
            # Draw the missing part where it would lie in the registered after image.
            left, right = float(aligned_x[rows, cols].min()), float(aligned_x[rows, cols].max())
            top, bottom = float(aligned_y[rows, cols].min()), float(aligned_y[rows, cols].max())
            boxes.append(BoundingBox(max(0., left), max(0., top), right-left+1, bottom-top+1))
    details = {"relative_angle_deg": angle, "loss_fraction": loss_fraction,
               "retained_fraction": retained_fraction, "normalized_difference": metric,
               "background_noise": variance, "field_noise": noise,
               "before_sideband_noise": before_noise, "amplitude": amplitude, "axial_profile": strips,
               "coherent_difference_fraction": changed_fraction, "contrast_ratio": gain}
    disc = (ux*ux+uy*uy <= (reach+step)**2)
    if boxes and (sample(validity, mx, my)[disc] >= .999).mean() < .94:
        return "uncertain", "可能的转动范围超出有效视野", [], details
    whole_loss = bool(boxes) and loss_fraction >= .83 and retained_fraction < .12
    sectional_loss = any(s["lost_fraction"] >= .25 for s in strips.values())
    partial_loss = bool(boxes) and sectional_loss and loss_fraction >= .10 and retained_fraction >= .24
    shaft_vacant = False
    if check_shaft and new is None and not whole_loss and retained_fraction < .50 and metric > .30:
        valid_support = sample(validity, mx, my) >= .999
        background_contrast = float(np.percentile(np.abs(aligned[outer] - background-delta_bg), 90))
        background_limit = max(.035, 3 * variance, 1.5 * background_contrast)
        raw_after = sample(aligned, mx, my) - (background+delta_bg)
        neighbors = sample(other_after.astype("uint8"), mx, my, cv2.INTER_NEAREST).astype(bool)
        if valid_support[disc].mean() >= .94:
            shaft_vacant = _assembly_shaft_vacancy(
                ref, raw_after, support, features, np.abs(local_axis) <= .34,
                valid_support, neighbors, background_limit, amplitude)
    if new is None and (whole_loss or partial_loss or shaft_vacant):
        # A missed detection can move beyond the local fit. Test new contrast
        # elsewhere against the original Z pattern, without assigning an identity.
        gain = polarity * (aligned - reference - delta_bg)
        candidate_pixels = valid & ~(old.mask | occupied | other_after)
        candidate_pixels &= gain >= max(.28 * amplitude, 4 * variance, 4 * noise)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(
            candidate_pixels.astype("uint8"), connectivity=8)
        minimum_area = max(9, .18 * features.sum() * step**2)
        for index in range(1, count):
            if stats[index, cv2.CC_STAT_AREA] < minimum_area:
                continue
            best_elsewhere = None
            for turn in angles:
                best_elsewhere = match_angle(turn, best_elsewhere, [centroids[index]])
            if best_elsewhere is None:
                continue
            _, turn, usable, values, _, _, error, location = best_elsewhere
            retained_elsewhere = np.abs(ref - values) <= np.maximum(3 * variance, .32 * signal)
            fraction = float(retained_elsewhere[usable].mean())
            if error <= .22 and fraction >= .65:
                details["possible_relocation"] = {"center_px": location.tolist(), "rotation_deg": turn,
                                                  "retained_fraction": fraction, "normalized_difference": error}
                return "uncertain", "后图另一处出现相符的形貌，无法排除移位或漏检", [], details
    if shaft_vacant:
        details["vacancy_basis"] = "assembly_shaft"
        return "missing", "分子中段已空缺，共享节点由相邻分子保留", [BoundingBox(x, y, w, h)], details
    if whole_loss:
        # For whole-object loss, reject a displaced/rotated lobe still visible
        # in the immediate neighborhood outside the original footprint.
        near = disc & ~sample((occupied | other_after).astype("uint8"), mx, my, cv2.INTER_NEAREST).astype(bool)
        if (sample(validity, mx, my)[near] < .999).any():
            return "uncertain", "分子附近的扫描覆盖不全", [], details
        raw_after = sample(aligned, mx, my) - (background+delta_bg)
        # A visible but uniformly dimmer molecule can also yield a large
        # relative decrease. Check its remaining signal against actual substrate.
        background_contrast = float(np.percentile(np.abs(aligned[outer] - background-delta_bg), 90))
        if np.median(np.abs(post[good])) > max(.035, 3 * variance, 1.5 * background_contrast):
            return "uncertain", "分子对比度变弱，但仍高于邻近背景", [], details
        strong = near & (np.abs(raw_after) >= max(.55*amplitude, 4*variance))
        if strong.sum() > .18 * features.sum():
            return "uncertain", "原位置附近仍有显著结构", [], details
        return "missing", "整体缺失", [BoundingBox(x, y, w, h)], details
    # A distinct end/section can be missing even when the remaining fragment
    # is too short for the model to detect. Keep the original measured proof.
    if partial_loss:
        details["affected_end"] = _affected_end(strips, variance)
        return "partial", "局部缺失", boxes, details
    end = _affected_end(strips, variance)
    if end and changed_fraction >= .08 and retained_fraction >= .50:
        # The mask may miss a weakened molecule. Use coherent loss of
        # contrast at that same end, independently of whether it was detected.
        end_pixels = local_axis <= -.35 if end == "end_a" else local_axis >= .35
        weakened = end_pixels & persistent & (polarity * deviation < 0)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(weakened.astype("uint8"), connectivity=8)
        if count > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            if stats[largest, cv2.CC_STAT_AREA] >= min_size:
                where = labels == largest
                px, py = aligned_x[where], aligned_y[where]
                details.update(appearance="morphology_changed", affected_end=end,
                               appearance_regions=[[float(px.min()), float(py.min()),
                                                    float(px.max()-px.min()+1), float(py.max()-py.min()+1)]])
                return "uncertain", "原位置一端表观对比度减弱，缺失未证实", [], details
    if changed_fraction >= .08 and new is not None:
        details["appearance"] = "morphology_changed"
        return "uncertain", "形貌有变化，缺失未证实", [], details
    if new is not None and not boxes and variance < .22*amplitude and retained_fraction >= .75 and metric <= .20:
        return "present", "分子保留", [], details
    if new is None and retained_fraction >= .65 and metric <= .22:
        details["appearance"] = "possible_missed_detection"
        return "uncertain", "原位置仍有可对应结构，疑似后图漏检", [], details
    return "uncertain", "实例漏检或局部结构不足以确定缺失", [], details


def _post_box_already_visible(obj, pair, valid):
    rows, cols = np.nonzero(obj.mask & valid)
    needed = max(24, .90 * obj.area)
    if obj.clipped or len(rows) < needed:
        return False
    height, width = valid.shape
    noise = pair.background_noise
    # Allow residual local registration error, bounded to two pixels and
    # well below the size of one molecule.
    for dy in (0, -1, 1, -2, 2):
        for dx in (0, -1, 1, -2, 2):
            y, x = rows + dy, cols + dx
            inside = np.flatnonzero((y >= 0) & (y < height) & (x >= 0) & (x < width))
            keep = inside[valid[y[inside], x[inside]]]
            if len(keep) < needed:
                continue
            before, after = pair.before[y[keep], x[keep]], pair.after[rows[keep], cols[keep]]
            if np.percentile(np.abs(after - before), 90) > max(.035, 3.5 * noise):
                continue
            low, high = np.percentile([before, after], [10, 90], axis=1)
            if (high - low).min() >= max(.08, 4 * noise) and np.corrcoef(before, after)[0, 1] >= .95:
                return True
    return False


def compare_molecules(old, new_raw, target, pair, valid, evidence, *,
                      target_site=None, target_center=None, pixel_size_nm=None, check_shaft=False):
    width, height = valid.shape[::-1]
    report = evidence["scan_quality"]["molecules"]
    if pixel_size_nm is not None:
        report["pixel_size_nm"] = list(pixel_size_nm)
    inverse = cv2.invertAffineTransform(pair.warp) if report.get("geometry") == "oriented_box" else None
    after = []
    for obj in new_raw:
        mask = cv2.warpAffine(obj.mask.astype("uint8"), pair.warp, (width, height),
                             flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP).astype(bool)
        aligned = footprint(mask, obj.score) if mask.any() else None
        if aligned is not None and inverse is not None:
            aligned.contour = obj.contour @ inverse[:, :2].T + inverse[:, 2]
            aligned.center = obj.center @ inverse[:, :2].T + inverse[:, 2]
            aligned.clipped = obj.clipped or bool(np.any(aligned.contour < 0) or
                                                  np.any(aligned.contour > np.array((width - 1, height - 1))))
        after.append(aligned)
    matches, ambiguous = _pair_locations(old, after)
    unassigned = [j for j, inst in enumerate(after) if inst is not None and j not in matches.values()
                  and (valid & inst.mask).any()]
    if check_shaft:
        # A newly detected box can cover structure that was visible all along.
        # Keep truly new or insufficiently sampled structures as relocation candidates.
        already_visible = [j for j in unassigned if _post_box_already_visible(after[j], pair, valid)]
        if already_visible:
            report["previously_visible_after"] = already_visible
            unassigned = [j for j in unassigned if j not in already_visible]
    quality = evidence["scan_quality"]
    report.update(target_after=None if target in ambiguous else matches.get(target), unassigned_after=unassigned)
    union = np.zeros(valid.shape, dtype=np.uint16)
    for obj in old:
        union += obj.mask
    after_union = np.zeros_like(union)
    for obj in after:
        if obj is not None:
            after_union += obj.mask
    changed = {"partial", "missing"}
    regions = []
    for i, obj in enumerate(old):
        j = matches.get(i)
        if i in ambiguous:
            status, reason, boxes, metrics = "uncertain", "多个分子的位置对应存在歧义", [], {}
        else:
            status, reason, boxes, metrics = _loss_in_frame(
                obj, after[j] if j is not None else None, pair.before, pair.after,
                valid, pair.background_noise, (union - obj.mask) > 0,
                (after_union - after[j].mask > 0) if j is not None else (after_union > 0),
                check_shaft=check_shaft)
            # Nearby fragments or a distant unassigned intact molecule of the
            # same size can be relocated material. A disappeared mask alone
            # cannot distinguish migration from physical disappearance.
            reach = float(np.max(np.linalg.norm(obj.contour-obj.center, axis=1)))
            nearby = [k for k in unassigned if np.linalg.norm(after[k].center-obj.center) <= 2.5*reach
                      or .65 <= after[k].area/obj.area <= 1.55]
            if j is None and nearby and status in changed:
                status, reason, boxes = "uncertain", "后图另有未配对分子，无法排除移位", []
                metrics["possible_after"] = nearby
        match_state = "ambiguous" if i in ambiguous else "unmatched" if j is None else "matched"
        center = after[j].center if j is not None else None
        delta = (center - obj.center if match_state == "matched" and not obj.clipped
                 and not after[j].clipped else None)
        appearance = {"missing":"whole_loss", "partial":"partial_loss", "present":"preserved"}
        entry = {
            "before": i, "after": j, "status": status, "reason": reason,
            "match_state": match_state, "before_center": obj.center.tolist(),
            "after_center": center.tolist() if center is not None else None,
            "movement_px": float(np.linalg.norm(delta)) if delta is not None else None,
            "movement_nm": (float(np.linalg.norm(delta * pixel_size_nm))
                            if delta is not None and pixel_size_nm is not None else None),
            "appearance": metrics.get("appearance", appearance.get(status, "unresolved")),
            **metrics, "regions": [[b.x, b.y, b.width, b.height] for b in boxes],
        }
        # State is a per-image observation; it does not constrain correspondence or establish loss.
        if obj.morphology is not None:
            entry["before_morphology"] = obj.morphology
        if obj.category is not None:
            entry["before_category"] = obj.category
        if match_state == "matched":
            if new_raw[j].morphology is not None:
                entry["after_morphology"] = new_raw[j].morphology
            if new_raw[j].category is not None:
                entry["after_category"] = new_raw[j].category
        report["pairs"].append(entry)
        regions.extend(boxes)
    def summarize(items):
        if any(item["status"] in changed for item in items):
            return CHANGED
        if not items or any(item["status"] != "present" for item in items):
            return UNCERTAIN
        return UNCHANGED

    if target is None:
        field = summarize(report["pairs"])
        if field is UNCHANGED and (unassigned or valid.mean() < .7):
            field = UNCERTAIN
        report["field_outcome"] = field.value
        reason = {CHANGED: "视野内检出分子缺失", UNCHANGED: "可比较分子的形貌均保留",
                  UNCERTAIN: "视野内存在无法判定的分子或区域"}[field]
        return ComparisonResult(**{**evidence, "change_regions": tuple(regions)}, outcome=field,
                                reason=reason, target_change=UNCERTAIN, outside_change=UNCERTAIN,
                                target_reason="未指定施压目标", outside_reason="无法划分目标与目标外")
    chosen = report["pairs"][target]
    if target_site is not None:
        obj = old[target]
        axis, (major, minor) = _axes(obj)
        # Both site and center come from the actual manipulation record when available.
        origin = obj.center if target_center is None else np.array([target_center.u, target_center.v])
        displacement = np.array([target_site.u, target_site.v]) - origin
        axial_px = float(displacement @ axis)
        transverse_px = float(displacement @ np.array([-axis[1], axis[0]]))
        along, cross = axial_px / major, transverse_px / minor
        selected = None
        # The recorded offset selects a half-axis even when the site is short of the outer end strip.
        selected_side = (abs(axial_px) > max(1., abs(transverse_px)) if target_center is not None
                         else abs(along) > .35)
        if major > 1.3 * minor and selected_side and abs(along) <= 1.3 and abs(cross) <= 1.:
            selected = "end_a" if along < 0 else "end_b"
        observed = (chosen.get("affected_end")
                    if chosen["appearance"] in ("partial_loss", "morphology_changed") else None)
        if observed:
            # The rigid fit can use the equivalent half-turn of a symmetric
            # long axis. Report the side in registered image coordinates.
            alignment = np.cos(np.deg2rad(chosen["relative_angle_deg"]))
            if abs(alignment) < .9:
                observed = None
            elif alignment < 0:
                observed = "end_a" if observed == "end_b" else "end_b"
        relation = "unassigned"
        if selected and observed:
            relation = "selected_end" if selected == observed else "other_end"
        report["site_relation"] = {"selected_end": selected, "affected_end": observed, "relation": relation,
                                   "axial_position": along, "transverse_position": cross}
    others = [p for p in report["pairs"] if p is not chosen]
    target_state, outside_state = summarize([chosen]), summarize(others)
    if outside_state is UNCHANGED and (unassigned or valid.mean() < .7):
        outside_state = UNCERTAIN
    outside_reason = ("其他分子有局部或整体缺失" if outside_state is CHANGED else
                      "可对应的其他分子均保留" if outside_state is UNCHANGED else
                      "其他分子对应或有效视野不足")
    outcome = (CHANGED if CHANGED in (target_state, outside_state) else
               UNCERTAIN if UNCERTAIN in (target_state, outside_state) else UNCHANGED)
    if outside_state is UNCERTAIN and others:
        retained = sum(item["status"] == "present" for item in others)
        unresolved = sum(item["status"] == "uncertain" for item in others)
        outside_reason += f"（保留 {retained} 个，待核对 {unresolved} 个"
        outside_reason += f"，后图未配对 {len(unassigned)} 个）" if unassigned else "）"
    reason = (f"仅目标分子{chosen['reason']}" if target_state is CHANGED and outside_state is UNCHANGED
              else f"目标：{chosen['reason']}。{outside_reason}")
    if UNCERTAIN in (target_state, outside_state):
        # A prior benign line mask sets this flag False. New evidence can still
        # require another post scan. Missing before evidence cannot be recovered.
        post_can_help = bool(unassigned)
        for item in report["pairs"]:
            if item["status"] != "uncertain" or item.get("before_insufficient"):
                continue
            obj = old[item["before"]]
            if np.count_nonzero(pair.frame_support[0] & obj.mask) >= .92 * obj.area:
                post_can_help = True
        quality["retry_post_scan"] = bool(quality.get("retry_post_scan") or post_can_help)
    evidence.update(target_detected=chosen["match_state"] == "matched", change_regions=tuple(regions))
    return ComparisonResult(**evidence, outcome=outcome, reason=reason, target_change=target_state,
                            outside_change=outside_state, target_reason=chosen["reason"],
                            outside_reason=outside_reason)
