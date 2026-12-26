"""Locate the original field, then measure motion outside the pickup sites."""

import math

import cv2
import numpy as np

from sitetune_stm.science.corral_scan_center import RECENTER_TOLERANCE_PX
from sitetune_stm.science.scan_stability import (
    MIN_OVERLAP_FRACTION,
    _compare_aliases,
    _correlation_candidates,
    _peak_offset,
)


# A large jump must be more distinctive than an ordinary adjacent-frame shift.
# These are image-correlation cutoffs, not calibrated probabilities.
MIN_FIELD_NCC = .85
MIN_RELOCATION_NCC = .90
MIN_LANDMARK_NCC = .80
MIN_LANDMARK_MARGIN = .05
MIN_VISIBLE_LANDMARK = .25


def _landmark_match(a, b, ma, mb, inside, shift):
    """Check that the visible part of the old cavity is distinctive in BOTH images."""
    dx, dy = np.rint(shift).astype(int)
    h, w = a.shape
    valid = cv2.warpAffine(mb.astype(np.uint8), np.float32([[1, 0, -dx], [0, 1, -dy]]),
                           (w, h), flags=cv2.INTER_NEAREST)
    mask = (inside & ma & (valid > 0)).astype(np.uint8)
    fraction = float(mask.sum()/max(1, inside.sum()))
    result = {"visible_fraction": fraction, "distinctive": False}
    x, y, width, height = cv2.boundingRect(mask)
    if fraction < MIN_VISIBLE_LANDMARK or min(width, height) < 12:
        return result
    mask = mask[y:y+height, x:x+width]

    def match(template, image, tx, ty, px, py):
        patch = template[ty:ty+height, tx:tx+width]
        if patch[mask > 0].std() < .05:
            return -1., 1.
        scores = cv2.matchTemplate(image, patch, cv2.TM_CCOEFF_NORMED, mask=mask)
        scores[~np.isfinite(scores)] = -1.
        np.clip(scores, -1., 1., out=scores)
        score = float(scores[py, px])
        # Exclude the peak's own immediate neighbourhood, not other lattice cells.
        cv2.circle(scores, (int(px), int(py)), max(3, round(.05*min(h, w))), -1., -1)
        return score, float(scores.max())

    score, alternate = match(a, b, x, y, x+dx, y+dy)
    reverse, other = match(b, a, x+dx, y+dy, x, y)
    margin = min(score-alternate, reverse-other)
    return {**result, "score": min(score, reverse), "margin": margin,
            "distinctive": min(score, reverse) >= MIN_LANDMARK_NCC and margin >= MIN_LANDMARK_MARGIN}


def locate_corral_field(pair, interior):
    """Coarse search for a scan centre only. Never authorise a pickup from this shift.

    Preserve the void left by previous removals. Excluding it up front and rejecting
    clipped polygons can make a neighbouring period win even on a clean rescan.
    """
    a, b = pair.before, pair.after
    ma, mb = pair.before_valid, pair.after_valid
    h, w = a.shape
    scale = min(1., 256/max(h, w))
    size = (round(w*scale), round(h*scale))
    small_a, small_b, am, bm, roi = [
        cv2.resize(v.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        for v in (a, b, ma, mb, interior)]
    am, bm = am >= .99, bm >= .99
    peaks = _correlation_candidates(small_a, small_b, reference_valid=am, moving_valid=bm,
                                    ncc_only=True)
    result = {"method": "whole-field-ncc-landmark-v1", "verified": False}
    if not peaks:
        return result
    x, y, score = peaks[0]
    shift = np.array([x*w/size[0], y*h/size[1]])
    alternate = max((s for u, v, s in peaks[1:] if math.hypot(u-x, v-y) > .025*min(size)), default=0.)
    result.update(shift_px=shift.tolist(), score=score, margin=score-alternate)
    large = np.linalg.norm(shift) > RECENTER_TOLERANCE_PX
    if score < (MIN_RELOCATION_NCC if large else MIN_FIELD_NCC) or score-alternate < max(.025, .25*(1-score)):
        return result
    # The search permits a few pixels of scan distortion. A control position still
    # needs a fresh molecular fit; this agreement only supports moving the field.
    radius = max(3, math.ceil(.01*max(h, w))+1)
    kernel = np.ones((2*radius+1, 2*radius+1), np.uint8)
    search = cv2.erode(mb.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    blocks, _ = _block_shifts(a, b, ma & ~interior, search > 0, shift, radius)
    centers = [v["center_px"] for v in blocks if v["score"] >= .8 and
               np.linalg.norm(v["shift_px"]-shift) <= radius-1]
    result["agreeing_blocks"] = len(centers)
    if len(centers) < 5 or min(np.ptp(centers, axis=0)/([w, h]-np.abs(shift))) < .35:
        return result
    if large:
        result["landmark"] = _landmark_match(small_a, small_b, am, bm, roi > .5, (x, y))
        if not result["landmark"]["distinctive"]:
            return result
    result["verified"] = True
    return result


def _normalized(image, mask):
    measured = image[mask]
    low, high = np.percentile(measured, (.5, 99.5))
    if high <= low:
        return None
    clipped = np.clip(measured, low, high).astype(np.float32)
    result = np.zeros(image.shape, np.float32)
    result[mask] = (clipped-clipped.mean())/clipped.std()
    return result


def _block_shifts(a, b, ma, mb, seed, radius):
    """Find local subpixel peaks using identical measured pixels at every trial offset."""
    height, width = a.shape
    dx, dy = (int(round(v)) for v in seed)
    x0, x1 = max(0, radius-dx), min(width, width-dx-radius)
    y0, y1 = max(0, radius-dy), min(height, height-dy-radius)
    if min(x1-x0, y1-y0) < 30:
        return [], []
    x_edges = np.linspace(x0, x1, 4, dtype=int)
    y_edges = np.linspace(y0, y1, 4, dtype=int)
    blocks = []
    unmatched = []
    for row in range(3):
        top, bottom = y_edges[row:row+2]
        for col in range(3):
            left, right = x_edges[col:col+2]
            template = a[top:bottom, left:right]
            good = ma[top:bottom, left:right] & mb[top+dy:bottom+dy, left+dx:right+dx]
            if np.count_nonzero(good) < max(64, .35*template.size) or template[good].std() < .12:
                continue
            # An untextured pore, straight stripe or a mask boundary cannot
            # independently identify both components of a translation.
            interior = cv2.erode(good.astype(np.uint8), np.ones((3, 3), np.uint8),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
            if interior.sum() < 32:
                continue
            gy, gx = np.gradient(template)
            gradients = np.array([gx[interior], gy[interior]])
            eigenvalues = np.linalg.eigvalsh(gradients @ gradients.T / gradients.shape[1])
            if eigenvalues[0] <= max(1.e-6, .005*eigenvalues[1]):
                continue
            search = b[top+dy-radius:bottom+dy+radius, left+dx-radius:right+dx+radius]
            scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED, mask=good.astype(np.uint8))
            scores[~np.isfinite(scores)] = -1
            _, score, _, (px, py) = cv2.minMaxLoc(scores)
            if score < .70 or min(px, py) <= 0 or max(px, py) >= 2*radius:
                unmatched.append([row, col])
                continue
            blocks.append({
                "center_px": [float((left+right-1)/2), float((top+bottom-1)/2)],
                "shift_px": [float(dx+px-radius+_peak_offset(scores[py], px)),
                             float(dy+py-radius+_peak_offset(scores[:, px], py))],
                "score": float(score),
            })
    return blocks, unmatched


def _candidate(a, b, ma, mb, search_mask, seed, radius, *, distributed=True):
    blocks, unmatched = _block_shifts(a, b, ma, search_mask, seed, radius)
    minimum_blocks = 5 if distributed else 3
    if len(blocks) < minimum_blocks:
        return None
    shifts = np.array([block["shift_px"] for block in blocks])
    shift = np.median(shifts, axis=0)
    residuals = np.linalg.norm(shifts-shift, axis=1)
    height, width = a.shape
    extent = np.array([width, height])-np.abs(shift)
    centers = np.array([block["center_px"] for block in blocks])
    agreeing = residuals <= 1.25
    if agreeing.sum() < minimum_blocks:
        return None
    spread = float(min(np.ptp(centers[agreeing], axis=0)/extent))
    if distributed and spread < .35:
        return None
    matrix = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    support = ma & (cv2.warpAffine(mb.astype(np.float32), matrix, (width, height), flags=flags) >= 1.)
    overlap = float(np.prod(extent) / a.size)
    if support.mean() < max(.18, .4*overlap):
        return None
    aligned = cv2.warpAffine(b, matrix, (width, height), flags=flags)
    a_values, b_values = a[support], aligned[support]
    if min(a_values.std(), b_values.std()) < .12:
        return None
    score = float(np.corrcoef(a_values, b_values)[0, 1])
    if not math.isfinite(score) or score < .70:
        return None
    return {"shift_px": shift.tolist(), "score": score, "overlap_fraction": overlap,
            "background_fraction": float(support.mean()), "background_blocks": blocks,
            "unmatched_textured_blocks": unmatched,
            "agreeing_blocks": int(agreeing.sum()), "background_spread_fraction": spread,
            "residual_p90_px": float(np.percentile(residuals, 90))}


def register_corral_translation(before_z, after_z, *, before_valid=None, after_valid=None,
                                excluded_before=None, region_outline=None):
    """Estimate apparent sample drift in original pixels, with x right and y down.

    Positive shifts map a feature in the before frame to its position in the
    after frame. The exclusion mask is in before coordinates and can contain
    multiple manipulated molecules. Only measured background can verify a
    shift. With region_outline, locate a complete fence by translation without
    requiring distributed agreement or uniform motion outside that fence.
    Callers must still check the detected boundary and occupants. The default
    remains the stricter registration used for molecular vacancy comparisons.
    The returned diagnostic dictionary contains no hardware coordinates.
    """
    evidence = {"method": "masked-background-ncc-block-translation-v1", "verified": False,
                "shift_px": None, "uncertainty_px": None}

    def reject(code, reason):
        return {**evidence, "reason_code": code, "reason": reason}

    a, b = np.asarray(before_z), np.asarray(after_z)
    if a.ndim != 2 or b.shape != a.shape or min(a.shape) < 48:
        return reject("input_shape", "Registration requires equal images of at least 48 × 48 pixels")
    region = None
    if region_outline is not None:
        region = np.asarray(region_outline, dtype=np.float64)
        if (region.ndim != 2 or region.shape[1] != 2 or len(region) < 3 or
                not np.isfinite(region).all() or (region < 0).any() or
                (region > (a.shape[1]-1, a.shape[0]-1)).any() or
                cv2.contourArea(region.astype(np.float32)) < 1):
            return reject("input_region", "Invalid original boundary or boundary outside scan")
        evidence["method"] = "fence-translation-background-advisory-v2"
    ma, mb = np.isfinite(a), np.isfinite(b)
    for support, requested in ((ma, before_valid), (mb, after_valid)):
        if requested is not None:
            if np.shape(requested) != a.shape:
                return reject("input_shape", "Validity mask does not match Z image size")
            support &= np.asarray(requested, dtype=bool)
    if excluded_before is not None:
        if np.shape(excluded_before) != a.shape:
            return reject("input_shape", "Target mask does not match the before image")
        ma &= ~np.asarray(excluded_before, dtype=bool)
    if min(ma.mean(), mb.mean()) < .25:
        return reject("background_insufficient", "Insufficient background outside the target and bad lines")
    a, b = _normalized(a, ma), _normalized(b, mb)
    if a is None or b is None:
        return reject("low_texture", "Background has too little height variation for alignment")

    # Search all translations with meaningful overlap, including alternatives
    # one or more lattice periods away; no preference for a small shift.
    height, width = a.shape
    scale = min(1., 384/max(a.shape))
    size = (round(width*scale), round(height*scale))
    if min(size) < 32:
        return reject("input_shape", "Too few samples across the shorter axis to resolve 2D motion")
    ca, cb, cma, cmb = [cv2.resize(v.astype(np.float32), size, interpolation=cv2.INTER_AREA)
                        for v in (a, b, ma, mb)]
    proposals = _correlation_candidates(ca, cb, reference_valid=cma >= .99, moving_valid=cmb >= .99)
    source_scale = np.array([width/size[0], height/size[1]])
    radius = max(3, math.ceil(max(source_scale))+1)
    kernel = np.ones((2*radius+1, 2*radius+1), np.uint8)
    search_mask = cv2.erode(mb.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    candidates = []
    tested = []
    for x, y, _ in proposals:
        seed = np.array((x, y))*source_scale
        if any(np.linalg.norm(seed-other) < .9 for other in tested):
            continue
        tested.append(seed)
        entry = _candidate(a, b, ma, mb, search_mask, seed, radius,
                           distributed=region is None)
        if entry is not None and region is not None:
            mapped = region + entry["shift_px"]
            if ((mapped < 0).any() or (mapped > (width-1, height-1)).any()):
                continue
            roi = np.zeros(a.shape, np.uint8)
            cv2.fillPoly(roi, [np.rint(mapped).astype(np.int32)], 1)
            if not mb[roi.astype(bool)].all():
                continue
        if entry is not None and not any(
                np.linalg.norm(np.subtract(entry["shift_px"], item["shift_px"])) < 1.5 for item in candidates):
            candidates.append(entry)
    if not candidates:
        return reject("matching_failed", "No reliable translation covering the full corral" if region is not None else
                      "Insufficient distributed background support for the shift")
    candidates.sort(key=lambda item: -item["score"])
    best = candidates[0]
    evidence["candidates"] = [{k: item[k] for k in ("shift_px", "score", "overlap_fraction")}
                              for item in candidates]
    contenders = [item for item in candidates if best["score"]-item["score"] < max(.025, .25*(1-best["score"]))]
    if len(contenders) > 1:
        wins = [0]*len(contenders)
        evidence["alias_comparisons"] = []
        for i, first in enumerate(contenders):
            for j in range(i+1, len(contenders)):
                comparison = _compare_aliases(a, b, first["shift_px"], contenders[j]["shift_px"],
                                              reference_valid=ma, moving_valid=mb)
                evidence["alias_comparisons"].append(comparison)
                if comparison["winner"] is not None:
                    wins[i if comparison["winner"] == 0 else j] += 1
        if max(wins) != len(contenders)-1:
            return reject("ambiguous_translation", "Periodic structures yield several plausible shifts")
        best = contenders[wins.index(max(wins))]
    evidence.update({k: v for k, v in best.items() if k != "shift_px"})
    if region is None and best["overlap_fraction"] < MIN_OVERLAP_FRACTION:
        return reject("insufficient_overlap", "Less than half of the field overlaps after drift")
    unmatched = {tuple(tile) for tile in best["unmatched_textured_blocks"]}
    # A displaced scan band can fall outside all local searches in that
    # band. The surviving blocks alone would then underestimate the error.
    adjacent_failures = any((r+1, c) in unmatched or (r, c+1) in unmatched for r, c in unmatched)
    if region is None and (adjacent_failures or best["residual_p90_px"] > 1.25):
        return reject("nonuniform_motion", "Background patches disagree. A single translation cannot recover the site.")
    if region is not None:
        evidence["background_warnings"] = {
            "few_agreeing_blocks": best["agreeing_blocks"] < 5,
            "narrow_distribution": best["background_spread_fraction"] < .35,
            "adjacent_unmatched_blocks": adjacent_failures,
            "nonuniform_motion": best["residual_p90_px"] > 1.25,
            "limited_overlap": best["overlap_fraction"] < MIN_OVERLAP_FRACTION,
        }
    return {**evidence, "verified": True, "shift_px": best["shift_px"], "reason_code": "verified",
            "uncertainty_px": max(.5, .3 + best["residual_p90_px"]),
            "reason": "Full corral located by translation. Patch distribution and local errors are advisory." if region is not None else
                      "Distributed background patches confirm the shift"}
