"""Align STM frames using measured background, keeping target changes observable."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.science.leveling import subtract_plane


@dataclass(frozen=True)
class AlignedFrames:
    before: np.ndarray
    after: np.ndarray
    background: np.ndarray
    valid: np.ndarray
    frame_support: tuple[np.ndarray, np.ndarray]
    masked: bool
    visible_outside: int
    warp: np.ndarray
    background_noise: float
    focus_matched: bool
    evidence: dict


class RegistrationRejected(ValueError):
    """Keep an attempted alignment with the reason it could not support comparison."""

    def __init__(self, reason: str, evidence: dict):
        super().__init__(reason)
        self.evidence = evidence


def align_frames(reference, moving, leveled, source_valid, target_pixels, outside_target) -> AlignedFrames:
    """Register on measured background and fit global contrast and focus there."""
    target_area = np.count_nonzero(target_pixels)
    evidence = {}
    source_background = tuple(outside_target & valid for valid in source_valid)
    if min(bg.mean() for bg in source_background) < .25:
        raise RegistrationRejected("Too little background outside the target for registration", evidence)
    masked = not all(valid.all() for valid in source_valid)
    # Normalize each frame for registration only; intensity comparison below
    # uses a separate background-supported photometric fit.
    def normalized(raw, level, valid, background):
        if not valid.all():
            level = subtract_plane(np.where(valid, raw, np.nan))
        lo, hi = np.percentile(level[background], (2, 98))
        scaled = (level-lo)/max(float(hi-lo), np.finfo(np.float32).tiny)
        return np.where(valid, scaled, .5).astype(np.float32)

    a, b = (normalized(raw, level, valid, bg) for raw, level, valid, bg in
            zip((reference, moving), leveled, source_valid, source_background, strict=True))
    background = source_background[0]
    # Buffer ECC and interpolation support around excluded pixels.
    registration_masks = tuple(
        cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        for valid in source_valid
    ) if masked else source_valid
    try:
        score, warp, registration_method = register_background(
            a, b, background & registration_masks[0],
            moving_valid=registration_masks[1] if masked else None)
    except cv2.error as exc:
        raise RegistrationRejected("Cannot align the background reliably", evidence) from exc
    dx, dy = float(warp[0, 2]), float(warp[1, 2])
    evidence.update(alignment_dx_px=dx, alignment_dy_px=dy, alignment_confidence=float(score),
                    alignment_matrix=tuple(tuple(float(v) for v in row) for row in warp),
                    registration_method=registration_method)
    if score < .75:
        raise RegistrationRejected(f"Low alignment score ({score:.3f} < 0.750)", evidence)
    aligned = cv2.warpAffine(b, warp, (a.shape[1], a.shape[0]),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
    valid = cv2.warpAffine(np.ones(a.shape, np.uint8), warp, (a.shape[1], a.shape[0]),
                          flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    # Exclude interpolation boundaries before evaluating local structures.
    valid = cv2.erode(valid.astype(np.uint8), np.ones((17, 17), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if valid.mean() < .5:
        raise RegistrationRejected("Less than half the field overlaps", evidence)
    if (np.count_nonzero(valid & target_pixels) < target_area * .98
            or np.count_nonzero(outside_target & valid) < a.size*.2):
        raise RegistrationRejected("Target or background outside the shared field", evidence)
    visible_outside = int(np.count_nonzero(valid & ~target_pixels))
    aligned_valid = valid, valid
    if masked:
        mapped_valid = cv2.warpAffine(source_valid[1].astype(np.float32), warp,
            (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) >= 1
        aligned_valid = valid & source_valid[0], valid & mapped_valid
        valid = aligned_valid[0] & aligned_valid[1]
    bg = background & valid
    if np.count_nonzero(bg) < a.size*.2:
        raise RegistrationRejected("Too little valid background after alignment", evidence)
    # Median/IQR matching removes uniform brightness changes without fitting
    # away a local molecular change.
    qa, qb = np.percentile(a[bg], (25, 75)), np.percentile(aligned[bg], (25, 75))
    if qb[1]-qb[0] < 1e-6:
        raise RegistrationRejected("Insufficient background contrast", evidence)
    gain = float((qa[1]-qa[0])/(qb[1]-qb[0]))
    if not .5 <= gain <= 2:
        raise RegistrationRejected("Background contrast changed too much", evidence)
    corrected = aligned*gain + np.median(a[bg])-np.median(aligned[bg]*gain)
    focus_matched = False
    if not masked:
        a, corrected, focus_matched = _match_background_focus(a, corrected, bg)
    large_translation = abs(dx) > a.shape[1]*.1 or abs(dy) > a.shape[0]*.1
    if large_translation and not _background_confirms_translation(a, corrected, bg, score):
        raise RegistrationRejected("Large shift not confirmed across background regions", evidence)
    background_delta = corrected[bg] - a[bg]
    center = float(np.median(background_delta))
    noise = float(1.4826*np.median(np.abs(background_delta-center)))
    if noise > .10:
        raise RegistrationRejected("Background noise or sharpness changed too much", evidence)

    return AlignedFrames(a, corrected, bg, valid, aligned_valid, masked, visible_outside,
                         warp, noise, focus_matched, evidence)


def register_background(reference, moving, background, *, moving_valid=None):
    """Return a before-to-after matrix; apply with WARP_INVERSE_MAP.

    Only a single global affine correction is allowed. Local deformation could
    erase the very molecular change being measured.
    """
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-5)
    mask = background.astype(np.uint8)*255
    height, width = reference.shape
    moving_mask = None if moving_valid is None else moving_valid.astype(np.uint8)*255

    def fit(seed, motion):
        input_mask = mask
        if moving_mask is not None:
            # ECC's inputMask is in moving coordinates, while the background
            # mask is attached to the reference image.
            input_mask = cv2.warpAffine(mask, seed, (width, height), flags=cv2.INTER_NEAREST)
            input_mask &= moving_mask
        fit_score, matrix = cv2.findTransformECC(
            reference, moving, seed, motion, criteria, inputMask=input_mask, gaussFiltSize=5)
        if moving_mask is not None:
            if not np.isfinite(matrix).all():
                return -np.inf, matrix
            mapped = cv2.warpAffine(moving_mask, matrix, (width, height),
                                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            common = background & (mapped > 0)
            if common.mean() < .2:
                return -np.inf, matrix
            aligned = cv2.warpAffine(moving, matrix, (width, height),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            fit_score = cv2.computeECC(reference, aligned, common.astype(np.uint8))
        return fit_score, matrix

    matrix = np.eye(2, 3, dtype=np.float32)
    score, initial_error = -np.inf, None
    try:
        score, matrix = fit(matrix, cv2.MOTION_TRANSLATION)
    except cv2.error as error:
        # A failed zero-shift start must not prevent feature/coarse alignment.
        initial_error = error
    method = "translation"
    candidates = []
    if score < .9:
        shift, response = cv2.phaseCorrelate(reference.copy(), moving.copy(),
            cv2.createHanningWindow((width, height), cv2.CV_32F))
        if response > .15 and np.isfinite(shift).all():
            seed = np.float32(((1, 0, shift[0]), (0, 1, shift[1])))
            candidates.append(("phase-translation", seed, cv2.MOTION_TRANSLATION))
    sift = cv2.SIFT_create(nfeatures=1500)
    keys_a, descriptors_a = sift.detectAndCompute(np.uint8(np.clip(reference, 0, 1)*255), mask)
    keys_b, descriptors_b = sift.detectAndCompute(np.uint8(np.clip(moving, 0, 1)*255), moving_mask)
    if descriptors_a is not None and descriptors_b is not None:
        pairs = cv2.BFMatcher().knnMatch(descriptors_a, descriptors_b, k=2)
        matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .7*pair[1].distance]
        if len(matches) >= 8:
            seed, _ = cv2.estimateAffinePartial2D(
                np.float32([keys_a[m.queryIdx].pt for m in matches]),
                np.float32([keys_b[m.trainIdx].pt for m in matches]),
                method=cv2.RANSAC, ransacReprojThreshold=1.5)
            if seed is not None:
                candidates.append(("sift-affine", seed.astype(np.float32), cv2.MOTION_AFFINE))
    if np.isfinite(score):
        candidates.append(("ecc-affine", matrix.copy(), cv2.MOTION_AFFINE))
    for name, seed, motion in candidates:
        try:
            candidate_score, candidate = fit(seed, motion)
        except cv2.error:
            # A failed optional refinement leaves the translation estimate intact.
            continue
        if not np.isfinite(candidate).all() or not np.isfinite(candidate_score):
            continue
        linear = candidate[:, :2]
        singular_values = np.linalg.svd(linear, compute_uv=False)
        angle = np.degrees(np.arctan2(linear[1, 0], linear[0, 0]))
        if (np.linalg.det(linear) > 0
                and np.all(singular_values > .96) and np.all(singular_values < 1.04)
                and abs(angle) < 2 and candidate_score > score+.005):
            score, matrix, method = candidate_score, candidate, name
    if not np.isfinite(score):
        raise initial_error or cv2.error("No registration candidate converged")
    return float(score), matrix, method


def _background_confirms_translation(reference, aligned, background, score):
    """Require matching structure across at least three background quadrants."""
    if score < .95:
        return False
    correlations = []
    for rows in np.array_split(np.arange(reference.shape[0]), 2):
        for columns in np.array_split(np.arange(reference.shape[1]), 2):
            region = np.ix_(rows, columns)
            pixels = background[region]
            before, after = reference[region][pixels], aligned[region][pixels]
            if before.size >= 64 and min(before.std(), after.std()) > 1e-6:
                correlations.append(float(np.corrcoef(before, after)[0, 1]))
    return len(correlations) >= 3 and all(np.isfinite(value) and value >= .9 for value in correlations)


def _match_background_focus(reference, moving, background):
    """Accept one mild global blur only when distributed background supports it.

    Never choose a blur from the target itself, or locally deform a molecule.
    This sacrifices fine-detail sensitivity rather than claiming such detail is
    unchanged after matching the images to their common resolution.
    """
    baseline_delta = np.abs(moving-reference)
    baseline = float(np.percentile(baseline_delta[background], 70))
    best = (baseline, reference, moving)
    height, width = reference.shape
    tiles = []
    for y0, y1 in ((0, height//2), (height//2, height)):
        for x0, x1 in ((0, width//2), (width//2, width)):
            tile = np.zeros_like(background)
            tile[y0:y1, x0:x1] = background[y0:y1, x0:x1]
            if tile.sum() > reference.size*.05:
                tiles.append((tile, float(np.percentile(baseline_delta[tile], 70))))
    for sigma in (.7, 1.4, 2.1, 2.8, 3.5):
        for blur_reference in (True, False):
            a = cv2.GaussianBlur(reference, (0, 0), sigma) if blur_reference else reference
            b = moving if blur_reference else cv2.GaussianBlur(moving, (0, 0), sigma)
            delta = np.abs(b-a)
            loss = float(np.percentile(delta[background], 70))
            supported = sum(float(np.percentile(delta[tile], 70)) < baseline_loss*.9
                            for tile, baseline_loss in tiles)
            if loss < best[0] and loss < baseline*.85 and supported >= 3:
                best = (loss, a, b)
    return best[1], best[2], best[0] < baseline


def scan_band_disagreement(reference, moving, background, target_rows):
    """Find residual fast-axis offsets shared by distant background patches.

    A pair can show a line-wise registration conflict without enough evidence
    to identify which frame caused it. This is a quality check, not a warp.
    """
    height, width = reference.shape
    radius = min(18, max(4, round(width*.05)))
    tile_width = max(24, width//7)
    step = max(16, height//16)
    if width < 2*radius+3*tile_width or height < 3*step:
        return None
    # Require common measured background over every tested horizontal offset.
    interior = cv2.erode(background.astype(np.uint8), np.ones((1, 2*radius+1), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    stride = step//2

    def measure_windows(offset):
        rows = []
        for y in range(offset, height-step+1, stride):
            patches = []
            for x in range(radius, width-radius-tile_width+1, tile_width):
                area = np.s_[y:y+step, x:x+tile_width]
                support = interior[area]
                tile = reference[area]
                if support.mean() < .80 or float(tile[support].std()) < .04:
                    continue
                search = moving[y:y+step, x-radius:x+tile_width+radius]
                scores = cv2.matchTemplate(search, tile, cv2.TM_CCOEFF_NORMED,
                                           mask=support.astype(np.uint8)).ravel()
                scores[~np.isfinite(scores)] = -1.
                peak = int(np.argmax(scores))
                score = float(scores[peak])
                if score >= .96:
                    patches.append((x+tile_width//2, peak-radius, score, score-float(scores[radius])))
            rows.append((y, patches))
        return rows

    minimum_shift = max(3., .007*width)

    def confirm_windows(rows, minimum_patch_gain):
        # Compare with a quiet, separate band so a small uniform offset is
        # insufficient evidence for scan-line damage.
        quiet_rows = [y for y, patches in rows if sum(abs(p[1]) <= 1 for p in patches) >= 2]
        evidence = []
        for y, patches in rows:
            if (y+step <= target_rows[0] or y >= target_rows[1]
                    or not any(abs(y-q) >= step for q in quiet_rows)):
                continue
            moved = [p for p in patches if abs(p[1]) >= minimum_shift and p[3] >= minimum_patch_gain]
            for i, left in enumerate(moved):
                right = [p for p in moved[i+1:] if p[0]-left[0] >= width*.30
                         and abs(p[1]-left[1]) <= 2 and max(p[3], left[3]) >= .025]
                if right:
                    evidence.append({"row_range_px": [y, y+step], "patches": [
                        {"x_px": p[0], "dx_px": p[1], "correlation": p[2], "correlation_gain": p[3],
                         "at_search_limit": abs(p[1]) == radius}
                        for p in (left, *right)]})
                    break
        return evidence

    rows = measure_windows(0)
    evidence = confirm_windows(rows, .008)
    if not evidence:
        # A short displaced band may straddle the original window grid.
        # Require stronger improvement in both independent patches when
        # only the staggered grid finds it.
        staggered = measure_windows(stride//2)
        evidence = confirm_windows(sorted(rows+staggered), .04)
    if not evidence:
        return None
    ranges = []
    for window in evidence:
        start, end = window["row_range_px"]
        if ranges and start <= ranges[-1][1]:
            ranges[-1][1] = end
        else:
            ranges.append([start, end])
    return {**evidence[0], "row_ranges_px": ranges, "supporting_windows": evidence}


def transform_box(box: BoundingBox, matrix) -> BoundingBox:
    """Axis-aligned enclosure of all four transformed corners."""
    corners = np.array([[box.x, box.y, 1], [box.x+box.width, box.y, 1],
                        [box.x, box.y+box.height, 1], [box.x+box.width, box.y+box.height, 1]])
    points = corners@np.asarray(matrix).T
    lo, hi = points.min(axis=0), points.max(axis=0)
    return BoundingBox(float(lo[0]), float(lo[1]), float(hi[0]-lo[0]), float(hi[1]-lo[1]))
