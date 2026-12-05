"""Group measured change into molecular events and attribute them to the pressure site."""
from __future__ import annotations

import math

import cv2
import numpy as np

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.science.image_change import DIFFERENCE_THRESHOLD, structural_difference


MIN_OUTSIDE_RECHECK_COVERAGE = .68
MIN_OUTSIDE_QUADRANT_COVERAGE = .45


def _artifact_regions(mask: np.ndarray) -> list[list[int]]:
    if not mask.any():
        return []
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return stats[1:, :4].tolist()


def _change_components(changed, difference, target_pixels, minimum_area, *,
                       guard, weak_labels, merge_radius, scars=(), outside_check=None,
                       contrast_sensitive=None, merge_linked_fragments=False):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(changed, 8)
    regions, strong = [], np.zeros_like(changed, bool)
    candidates = []
    target_links = set()
    for i in range(1, count):
        x, y, width, height, area = map(int, stats[i])
        if area < minimum_area:
            continue
        window = np.s_[y:y+height, x:x+width]
        component = labels[window] == i
        if np.count_nonzero(component & (difference[window] > 2*DIFFERENCE_THRESHOLD)) < max(4, round(area*.05)):
            continue
        on_target = np.count_nonzero(component & target_pixels[window]) >= max(4, area*.2)
        links = set(np.unique(weak_labels[window][component])) - {0}
        if on_target:
            target_links.update(links)
        candidates.append((window, component, area, on_target, links, [x, y, width, height]))
    target_mask = np.zeros_like(strong)
    boundary, scanline_candidates = [], []
    fragment_limit = .10*np.count_nonzero(target_pixels) if merge_linked_fragments else 0
    for window, component, area, on_target, links, box in candidates:
        if not on_target:
            linked = bool(target_links & links)
            if np.count_nonzero(component & ~guard[window]) < minimum_area:
                if not linked:
                    boundary.append(box)
                    continue
                on_target = True
            elif linked and area <= fragment_limit:
                on_target = True
        if not on_target and _overlaps_scanline_cluster(box, scars):
            scanline_candidates.append(box)
            continue
        if not on_target and outside_check is not None:
            measured = outside_check[window][component & ~guard[window]]
            agreeing = np.count_nonzero(measured > DIFFERENCE_THRESHOLD)
            strong_agreement = np.count_nonzero(measured > 2*DIFFERENCE_THRESHOLD)
            if agreeing < minimum_area or strong_agreement < max(4, round(agreeing*.05)):
                contrast_sensitive.append(box)
                continue
        if on_target:
            target_mask[window] |= component
        else:
            regions.append(BoundingBox(*map(float, box)))
        strong[window] |= component
    target_regions = _target_region_boxes(target_mask, merge_radius)
    return target_regions, regions, strong, boundary, scanline_candidates


def _recheck_outside_coverage(reference, moving, valid, target_pixels, visible_outside, component_inputs,
                              minimum_area, guard, merge_radius, scars):
    # Recover supported comparisons near excluded lines with the same change
    # thresholds. No negative verdict from a single clean side of the frame.
    shape, measured = structural_difference(reference, moving, valid, minimum_window_support=.80)
    changed, difference, weak_labels = component_inputs(shape, measured)
    _, independent, _, boundary, artifacts = _change_components(
        changed, difference, target_pixels, minimum_area, guard=guard, weak_labels=weak_labels,
        merge_radius=merge_radius, scars=scars, merge_linked_fragments=True)
    coverage = np.count_nonzero(measured & ~target_pixels)/max(1, visible_outside)
    tiles = []
    for rows in np.array_split(np.arange(valid.shape[0]), 2):
        for columns in np.array_split(np.arange(valid.shape[1]), 2):
            tile = np.ix_(rows, columns)
            outside = ~target_pixels[tile]
            if outside.any():
                tiles.append(float(measured[tile][outside].mean()))
    recovered = (coverage >= MIN_OUTSIDE_RECHECK_COVERAGE and len(tiles) == 4
                 and min(tiles) >= MIN_OUTSIDE_QUADRANT_COVERAGE
                 and not (independent or boundary or artifacts))
    return recovered, {"coverage": coverage, "tiles": tiles, "independent": len(independent),
                       "boundary": len(boundary), "scars": len(artifacts)}


def _corroborated_regions(changed, target_pixels, guard, minimum_area, side, scars):
    # Recover two separate events when both background fits support them.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(changed, 8)
    inside = np.bincount(labels[target_pixels], minlength=count)
    areas = stats[:, cv2.CC_STAT_AREA]
    on_target = (areas >= minimum_area) & (inside >= .5*areas)
    on_target[0] = False
    if not on_target.any():
        return [], []
    outside = np.bincount(labels[~guard], minlength=count)
    target_regions, outside_regions = [], []
    for index in range(1, count):
        x, y, width, height, area = map(int, stats[index])
        if on_target[index]:
            target_regions.append(BoundingBox(float(x), float(y), float(width), float(height)))
            continue
        if min(width, height) < .18*side or inside[index] > .35*area or outside[index] < 2*minimum_area:
            continue
        # A dense 2-D difference can survive adjacent scars; sparse residuals
        # between several affected lines cannot establish a separate event.
        if area < .55*width*height and _overlaps_scanline_cluster((x, y, width, height), scars):
            continue
        outside_regions.append(BoundingBox(float(x), float(y), float(width), float(height)))
    return target_regions, outside_regions


def _scanline_residual(box, side, scars):
    x, y, width, height = box
    if height > .20*side or width < 1.5*height:
        return False
    lo, hi = max(0, x-width//2), x+width+width//2
    pad = 16
    return any(
        all(rows.size and np.any(rows.sum(axis=1) >= max(4, width*.22)) for rows in
            (scar[max(0, y-pad):y, lo:hi], scar[y+height:y+height+pad, lo:hi]))
        for scar in scars
    )


def _site_attribution(site: PixelPoint, side, measured, accepted, delta):
    """Reassign a single supported event using measured pixels around the bias site."""
    ys, xs = np.nonzero(accepted)
    if not xs.size:
        return None
    weights = delta[accepted].astype(np.float64)
    total = weights.sum()
    if total <= 0:
        return None
    cx, cy = np.average(xs, weights=weights), np.average(ys, weights=weights)
    Y, X = np.ogrid[:accepted.shape[0], :accepted.shape[1]]

    def test(u, v):
        distance = float(math.hypot(u-cx, v-cy)/side)
        disk = (X-u)**2+(Y-v)**2 <= (.25*side)**2
        coverage = float(np.count_nonzero(disk & measured)/max(1, np.count_nonzero(disk)))
        share = float(delta[accepted & disk].sum()/total)
        decision = "target"
        if distance > .30 and coverage >= .60 and share <= .25:
            decision = "outside"
        return {"decision": decision, "relative_distance": distance,
                "site_coverage": coverage, "site_change_share": share}

    evidence = test(site.u, site.v)
    if evidence["decision"] == "target":
        return None
    offsets = ((5, 0), (-5, 0), (0, 5), (0, -5))
    stable = all(test(site.u+du, site.v+dv)["decision"] == evidence["decision"] for du, dv in offsets)
    return {**evidence, "candidate": evidence["decision"], "decision": evidence["decision"] if stable else "target",
            "point_px": [site.u, site.v], "perturbation_px": 5, "stable": stable}


def _target_region_boxes(target_mask, radius):
    if not target_mask.any():
        return []
    # A narrow gap can split the visible difference on one molecule. Group
    # nearby target fragments, then bound only their measured pixels.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    _, groups = cv2.connectedComponents(cv2.dilate(target_mask.astype(np.uint8), kernel))
    regions = []
    for index in np.unique(groups[target_mask]):
        box = cv2.boundingRect((target_mask & (groups == index)).astype(np.uint8))
        regions.append(BoundingBox(*map(float, box)))
    return regions


def _overlaps_scanline_cluster(box, scars):
    # Residuals between parallel damaged lines can survive the pixel mask.
    # Mark a candidate as ambiguous only when several distinct scars span it
    # in the same frame. Isolated lines do not veto a nearby change.
    x, y, width, height = box
    for mask in scars:
        affected = np.count_nonzero(mask[y:y+height, x:x+width], axis=1) >= max(8, .18*width)
        if np.count_nonzero(affected & ~np.r_[False, affected[:-1]]) >= 3:
            return True
    return False
