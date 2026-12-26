"""Conservative review of local translation and shared contrast changes."""
from __future__ import annotations

import cv2
import numpy as np


MIN_MEASURED_SUPPORT = .95
MIN_FEATURE_SUPPORT = .80
MIN_PHOTOMETRIC_CORRELATION = .99
MAX_PHOTOMETRIC_RMS = .035
MAX_P95_RESIDUAL = .09
MAX_BRANCH_GAIN_CHANGE = .12


def review_target_appearance(reference, moving, bounds, reference_valid, moving_valid):
    """Return a review reason if a bounded translation or contrast fit explains the target."""
    x0, y0, x1, y1 = bounds
    target_side = min(x1-x0, y1-y0)
    if target_side < 16:
        return None
    limit = max(2., target_side*.20)
    pad = int(np.ceil(limit))
    if min(x0-pad, y0-pad, reference.shape[1]-x1-pad, reference.shape[0]-y1-pad) < 0:
        return None
    target = np.s_[y0:y1, x0:x1]
    area = np.s_[y0-pad:y1+pad, x0-pad:x1+pad]
    template, measured = reference[target], reference_valid[target]
    if measured.mean() < MIN_MEASURED_SUPPORT:
        return None
    contrast = float(np.diff(np.percentile(template[measured], (5, 95)))[0])
    if contrast < .05:
        return None
    patch, after = reference[area], moving[area]
    before_valid, after_valid = reference_valid[area], moving_valid[area]
    if after_valid.all():
        scores = cv2.matchTemplate(after, template, cv2.TM_CCOEFF_NORMED, mask=measured.astype(np.uint8))
    else:
        search = np.where(after_valid, after, 0)
        scores = _masked_ncc(search, search*search, after_valid.astype(np.float32), template, measured)
    yy, xx = np.ogrid[-pad:pad+1, -pad:pad+1]
    scores[(xx*xx+yy*yy > limit*limit) | ~np.isfinite(scores)] = -1
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < MIN_PHOTOMETRIC_CORRELATION:
        return None
    dx, dy = x-pad, y-pad
    dims = patch.shape[::-1]
    transform = np.float32(((1, 0, dx), (0, 1, dy)))
    source = np.zeros(patch.shape, np.uint8)
    source[pad:pad+y1-y0, pad:pad+x1-x0] = 1
    footprint = (source | cv2.warpAffine(source, transform, dims)) > 0
    shifted_valid = cv2.warpAffine(before_valid.astype(np.uint8), transform, dims) > 0
    valid_support = before_valid & shifted_valid & after_valid
    support = footprint & valid_support
    if (support.sum() < MIN_MEASURED_SUPPORT*footprint.sum()
            or not _spatial_support(footprint, valid_support, (dims[0]//2, dims[1]//2))):
        return None
    trial = cv2.warpAffine(patch, transform, dims)
    model = _photometric_agreement(trial[support], after[support], contrast)
    if model is None:
        return None
    unshifted = cv2.warpAffine(after, transform, dims, flags=cv2.WARP_INVERSE_MAP)
    valid_unshifted = cv2.warpAffine(after_valid.astype(np.uint8), transform, dims,
                                     flags=cv2.WARP_INVERSE_MAP) > 0
    branches = _branch_consistency(
        patch, unshifted, source > 0, before_valid, valid_unshifted, contrast, target_side)
    if not _features_agree(branches, model["gain"]):
        return None
    if dx or dy:
        return "Local motion may explain the target difference. Review the structure."
    if abs(model["gain"]-1.) > MAX_BRANCH_GAIN_CHANGE or abs(model["offset"]) > .04*contrast:
        return "Target shape matches but local contrast changed. Review required."
    return None


def target_shape_agreement(reference, moving, valid, bounds, *, residual_limit):
    """Test for brightness-only differences on the registered, measured target."""
    x0, y0, x1, y1 = bounds
    area = np.s_[y0:y1, x0:x1]
    a, b, measured = reference[area], moving[area], valid[area]
    left, right = a[measured], b[measured]
    if min(a.shape) < 16 or measured.mean() < .60 or min(left.std(), right.std()) < .035:
        return None
    gain, offset = np.linalg.lstsq(
        np.stack((left, np.ones_like(left)), axis=1), right, rcond=None)[0]
    residual = float(np.percentile(np.abs(right-(gain*left+offset)), 95))
    correlation = _correlation(left, right)
    tiles = []
    for ys in (slice(None, a.shape[0]//2), slice(a.shape[0]//2, None)):
        for xs in (slice(None, a.shape[1]//2), slice(a.shape[1]//2, None)):
            support = measured[ys, xs]
            aa, bb = a[ys, xs][support], b[ys, xs][support]
            if support.mean() < .50 or min(aa.std(), bb.std()) < .025:
                return None
            tiles.append(_correlation(aa, bb))
    return {"correlation": correlation, "tile_correlations": tiles, "gain": float(gain),
            "residual_p95": residual, "residual_limit": residual_limit,
            "agrees": (correlation >= .98 and min(tiles) >= .94
                       and .75 <= float(gain) <= 1.25 and residual <= residual_limit)}


def _masked_ncc(search, search_squared, weights, template, support):
    """Normalized template correlation over actual pixel pairs at each offset."""
    selected = support.astype(np.float32)
    values = np.where(support, template, 0)

    def correlate(image, pattern):
        return cv2.matchTemplate(image, pattern, cv2.TM_CCORR)

    count = correlate(weights, selected)
    divisor = np.maximum(count, 1)
    left, right = correlate(weights, values), correlate(search, selected)
    covariance = correlate(search, values)-left*right/divisor
    v1 = np.maximum(correlate(weights, values*values)-left*left/divisor, 0)
    v2 = np.maximum(correlate(search_squared, selected)-right*right/divisor, 0)
    norm = np.sqrt(v1*v2)
    enough = count >= MIN_MEASURED_SUPPORT*support.sum()
    score = np.divide(covariance, norm, out=np.full_like(norm, -1), where=enough & (norm > 1e-6))
    return np.clip(score, -1, 1)


def _spatial_support(footprint, valid, center):
    x, y = map(round, center)
    for rows in (slice(None, y), slice(y, None)):
        for columns in (slice(None, x), slice(x, None)):
            region = footprint[rows, columns]
            if np.count_nonzero(region & valid[rows, columns]) < .90*region.sum():
                return False
    return True


def _correlation(left, right):
    left, right = left-left.mean(), right-right.mean()
    denominator = float(np.linalg.norm(left)*np.linalg.norm(right))
    if denominator <= np.finfo(np.float32).eps:
        return 0.
    return float(np.clip(np.dot(left, right)/denominator, -1, 1))


def _features_agree(branches, gain):
    return len(branches) >= 2 and all(_feature_agrees(item, gain) for item in branches)


def _feature_agrees(item, gain):
    return ("gain" in item and abs(item["gain"]/gain-1.) <= MAX_BRANCH_GAIN_CHANGE
            and item["correlation"] >= .95)


def _photometric_agreement(before, after, contrast):
    correlation = _correlation(before, after)
    if correlation < MIN_PHOTOMETRIC_CORRELATION:
        return None
    x, y = before-before.mean(), after-after.mean()
    gain = float(np.dot(x, y)/np.dot(x, x))
    if not .35 <= gain <= 2.5:
        return None
    offset = float(after.mean()-gain*before.mean())
    error = np.abs(after-(before*gain+offset))/(contrast*gain)
    rms = float(np.sqrt(np.mean(error**2)))
    p95 = float(np.percentile(error, 95))
    if rms > MAX_PHOTOMETRIC_RMS or p95 > MAX_P95_RESIDUAL or (error > .15).mean() > .005:
        return None
    return {"gain": gain, "offset": offset, "correlation": correlation, "rms": rms, "p95": p95}


def _branch_consistency(reference, moving, source, before_valid, after_valid, contrast, target_side):
    smoothed = cv2.GaussianBlur(reference, (0, 0), 1.)
    spacing = max(5, round(target_side*.12)) | 1
    kernel = np.ones((spacing, spacing), np.uint8)
    baseline = float(np.median(reference[source & before_valid]))
    # STM contrast can invert with imaging bias: depressions are as meaningful
    # as protrusions. Do not assume that molecules are always bright features.
    peaks = ((smoothed >= cv2.dilate(smoothed, kernel)) & (smoothed > baseline+contrast*.35))
    valleys = ((smoothed <= cv2.erode(smoothed, kernel)) & (smoothed < baseline-contrast*.35))
    valid_nearby = cv2.erode(before_valid.astype(np.uint8), np.ones((spacing+6, spacing+6), np.uint8)) > 0
    peaks = (peaks | valleys) & source & valid_nearby
    candidates = sorted(np.argwhere(peaks), key=lambda item: abs(smoothed[tuple(item)]-baseline), reverse=True)
    locations = []
    for point in candidates:
        if all(np.linalg.norm(point-previous) >= spacing for previous in locations):
            locations.append(point)
            if len(locations) >= 16:
                break
    radius = max(3, round(target_side*.08))
    minimum_std = .08
    if len(locations) < 2:
        # Broad STM junctions may lack distinct peaks but still have several
        # well-separated edges. The caller also checks stricter full-shape error.
        radius = max(radius, round(target_side*.12))
        minimum_std = .035
        usable = cv2.erode(before_valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        corners = cv2.goodFeaturesToTrack(reference, 8, .06, max(spacing, 2*radius+1),
                                         mask=(source & usable).astype(np.uint8), blockSize=5)
        locations = [] if corners is None else np.rint(corners[:, 0, ::-1]).astype(int)
    branches = []
    for y, x in locations:
        ys, xs = slice(y-radius, y+radius+1), slice(x-radius, x+radius+1)
        if y < radius or x < radius or y+radius >= reference.shape[0] or x+radius >= reference.shape[1]:
            continue
        window = source[ys, xs]
        if window.sum() < .6*window.size:
            continue
        support = window & before_valid[ys, xs] & after_valid[ys, xs]
        fraction = float(support.sum()/window.sum())
        evidence = {"x": int(x), "y": int(y), "support_fraction": fraction}
        if fraction < MIN_FEATURE_SUPPORT:
            branches.append(evidence)
            continue
        a, b = reference[ys, xs][support], moving[ys, xs][support]
        a, b = a-a.mean(), b-b.mean()
        if a.std() < contrast*minimum_std:
            continue
        gain = float(np.dot(a, b)/np.dot(a, a))
        branches.append({**evidence, "gain": gain, "correlation": _correlation(a, b)})
    return branches
