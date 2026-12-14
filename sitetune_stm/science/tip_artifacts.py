"""Spatial replica evidence for suspected multi-apex STM imaging."""
from __future__ import annotations

import math
from itertools import combinations

import cv2
import numpy as np

from sitetune_stm.science.tip_cepstrum import lattice_repeat, periodic_replica_hint


MULTI_TIP_METHOD = "spatial-cepstral-replica-v9"
MAX_ANALYSIS_SIDE = 256
MIN_ANALYSIS_SIDE = 96
MIN_VALID_FRACTION = .70
MIN_REPLICA_CORRELATION = .20
MIN_PEAK_PROMINENCE = .045
MIN_BLOCK_CORRELATION = .12
MIN_DIRECTIONAL_CORRELATION = .10
MAX_COARSE_CORRELATION = .55
MIN_AXIS_REPLICA_CORRELATION = .28
MIN_SUPPORTING_BLOCKS = 3
MIN_AUTOMATIC_SHIFT_FRACTION = .05
MIN_MATCHED_LOBE_PAIRS = 8


def tip_resolution_supported(shape: tuple[int, int]) -> bool:
    short, long = sorted(shape)
    if short < MIN_ANALYSIS_SIDE:
        return False
    return round(short * min(1., MAX_ANALYSIS_SIDE / long)) >= MIN_ANALYSIS_SIDE


def _autocorrelation(values, radius):
    """Linear autocorrelation, normalized by zero-lag energy."""
    height, width = values.shape
    fft_shape = (cv2.getOptimalDFTSize(2 * height), cv2.getOptimalDFTSize(2 * width))
    fourier = np.fft.rfft2(values, s=fft_shape, axes=(0, 1))
    correlation = np.fft.fftshift(np.fft.irfft2(fourier * fourier.conj(), s=fft_shape, axes=(0, 1)))
    center_y, center_x = (size // 2 for size in fft_shape)
    area = correlation[center_y - radius:center_y + radius + 1,
                       center_x - radius:center_x + radius + 1]
    return area / max(float(correlation[center_y, center_x]), np.finfo(float).tiny)


def _gaussian_measured(image, valid, sigma):
    weight = cv2.GaussianBlur(valid, (0, 0), sigma)
    average = cv2.GaussianBlur(image, (0, 0), sigma) / np.maximum(weight, 1e-6)
    return average, weight >= .86


def _taper(shape, power):
    return np.outer(np.hanning(shape[0]) ** power, np.hanning(shape[1]) ** power)


def _separated_support(band, dx, dy):
    """Measure pair products in separate areas about their spatial midpoints."""
    height, width = band.shape
    y0, y1 = max(0, -dy), min(height, height - dy)
    x0, x1 = max(0, -dx), min(width, width - dx)
    first = band[y0:y1, x0:x1]
    second = band[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    gap = max(3, round(.035 * min(height, width)))
    middle_y, middle_x = (y1 - y0) // 2, (x1 - x0) // 2
    total_energy = float(np.sum(band * band))
    scores = []
    for ys in (slice(0, middle_y - gap), slice(middle_y + gap, None)):
        for xs in (slice(0, middle_x - gap), slice(middle_x + gap, None)):
            a, b = first[ys, xs], second[ys, xs]
            energy = math.sqrt(float(np.sum(a * a)) * float(np.sum(b * b)))
            score = float(np.sum(a * b)) / energy if energy >= .06 * total_energy else 0.
            scores.append(score)
    return scores


def _scan_axis_pattern(details, mask, taper, dx, dy, correlation):
    """Check whether a peak survives removal of common row and column offsets."""
    if mask.all():
        residual = details - np.median(details, axis=1, keepdims=True)
        residual -= np.median(residual, axis=0, keepdims=True)
    else:
        measured = np.ma.array(details, mask=~mask)
        centered = measured - np.ma.median(measured, axis=1, keepdims=True)
        residual = (centered - np.ma.median(centered, axis=0, keepdims=True)).filled(0.)
    return _weakened_replica(details, residual, taper, dx, dy, correlation)


def _weakened_replica(details, residual, taper, dx, dy, original_peak=None):
    """Measure the loss of detail energy and of the peak at the same lag."""
    energy = np.sum(details * details)
    if energy <= 0:
        return None
    energy_fraction = float(np.sum(residual * residual) / energy)
    if energy_fraction >= .5:
        return None
    radius = max(abs(dx), abs(dy)) + 1
    correlations = _autocorrelation(residual * taper, radius)
    # Allow the original peak to move by one analysis pixel after detrending.
    y, x = radius + dy, radius + dx
    residual_peak = float(correlations[y-1:y+2, x-1:x+2].max())
    if original_peak is None:
        original_peak = float(_autocorrelation(details * taper, radius)[y, x])
    if residual_peak >= .5 * original_peak:
        return None
    return {"residual_energy_fraction": energy_fraction, "original_peak": original_peak,
            "residual_peak": residual_peak, "search_tolerance_analysis_px": 1}


def _coherent_stripe_pattern(levels, dx, dy, fine_sigma, smooth_sigma):
    """Test whether a long, narrow texture accounts for an otherwise strong replica."""
    def detail_band(image):
        fine = cv2.GaussianBlur(image, (0, 0), fine_sigma)
        smooth = cv2.GaussianBlur(image, (0, 0), smooth_sigma)
        return fine - smooth

    taper = _taper(levels.shape, .6)
    filtered = cv2.medianBlur(levels, 5)
    loss = _weakened_replica(detail_band(levels), detail_band(filtered), taper, dx, dy)
    # A double tip can coexist with narrow stripes. Preserve the candidate
    # when its filtered peak still meets the original detection threshold.
    if loss is None or loss["residual_peak"] >= MIN_REPLICA_CORRELATION:
        return None
    removed = levels - filtered
    gx = cv2.Sobel(removed, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(removed, cv2.CV_32F, 0, 1)
    cross = np.sum(gx * gy)
    energies, axes = np.linalg.eigh([[np.sum(gx * gx), cross], [cross, np.sum(gy * gy)]])
    if energies[1] <= 0 or energies[0] >= .25 * energies[1]:
        return None
    # Aligned short molecules can also disappear under the median filter.
    # Require long-range support at both distances along one stripe direction.
    tangent = math.atan2(axes[1, 0], axes[0, 0])
    angles = tangent + np.deg2rad(np.arange(-12, 13))
    side = min(levels.shape)
    radius = math.ceil(.31 * side) + 1
    correlation = _autocorrelation((removed - removed.mean()) * taper, radius)
    near_peak = cv2.dilate(correlation, np.ones((3, 3), np.uint8))
    scores = []
    for distance in (.17 * side, .31 * side):
        x = np.rint(np.cos(angles) * distance).astype(int)
        y = np.rint(np.sin(angles) * distance).astype(int)
        scores.append(near_peak[radius + y, radius + x])
    continuity = float(np.max(np.minimum(scores[0], scores[1])))
    if continuity < MIN_REPLICA_CORRELATION:
        return None
    return {**loss, "gradient_eigenvalue_ratio": float(energies[0] / energies[1]),
            "longitudinal_correlation": continuity}


def _periodic_spacing(correlation, dx, dy, peak, ring_y, ring_x):
    """A peak at half or double this lag supports a repeated row of features."""
    center = correlation.shape[0] // 2
    for multiple in (.5, 2.):
        x = center + round(multiple * dx)
        y = center + round(multiple * dy)
        patch = correlation[y-1:y+2, x-1:x+2]
        iy, ix = np.unravel_index(np.argmax(patch), patch.shape)
        py, px = y + int(iy) - 1, x + int(ix) - 1
        strength = correlation[py, px]
        if (math.hypot(px - center - multiple * dx, py - center - multiple * dy) > 1.5
                or strength < max(MIN_REPLICA_CORRELATION, .65 * peak)
                or strength < correlation[py-1:py+2, px-1:px+2].max()):
            continue
        if strength - np.percentile(correlation[py + ring_y, px + ring_x], 75) >= MIN_PEAK_PROMINENCE:
            return True
    return False


def _lobe_shapes(band, intact, radius):
    """Half-height lobes with a complete contour, strongest first."""
    threshold = max(.015, .25 * np.percentile(band[intact], 99))
    maxima = cv2.dilate(band, np.ones((5, 5), np.uint8))
    peaks = np.argwhere(intact & (band > threshold) & (band == maxima))
    order = np.argsort(-band[peaks[:, 0], peaks[:, 1]], kind="stable")
    lobes = []
    occupied = np.zeros_like(intact)
    for y, x in peaks[order[:600]]:
        if occupied[y, x]:
            continue
        patch = band[y-radius:y+radius+1, x-radius:x+radius+1]
        half = .5 * band[y, x]
        _, labels, stats, _ = cv2.connectedComponentsWithStats((patch > max(.008, half)).astype(np.uint8))
        label = labels[radius, radius]
        left, top, width, height, area = stats[label]
        if (not label or area < 8 or min(left, top) == 0
                or left + width >= patch.shape[1] or top + height >= patch.shape[0]):
            continue
        moments = cv2.moments(np.where(labels == label, np.maximum(patch - half, 0), 0))
        trace = moments["mu20"] + moments["mu02"]
        if moments["m00"] < .01 or trace <= 0:
            continue
        # Covariance shape in double-angle coordinates. Its norm is zero for
        # a round lobe and increases with elongation, independent of contrast.
        elongation_x = (moments["mu20"] - moments["mu02"]) / trace
        elongation_y = 2 * moments["mu11"] / trace
        rms_radius = math.sqrt(trace / moments["m00"])
        lobes.append((x, y, band[y, x], rms_radius, elongation_x, elongation_y))
        occupied[y-2:y+3, x-2:x+3] = True
    return np.asarray(lobes)


def _matched_lobes(lobes, dx, dy):
    """Choose distinct lobe pairs at the candidate separation, in either direction."""
    centers = lobes[:, :2]
    strength = lobes[:, 2]
    used = np.zeros(len(lobes), dtype=bool)
    matched = []
    offset = np.array([dx, dy])
    tolerance = max(2., .10 * math.hypot(dx, dy))
    for i, center in enumerate(centers):
        if used[i]:
            continue
        displacement = centers - center
        errors = np.minimum(np.linalg.norm(displacement - offset, axis=1),
                            np.linalg.norm(displacement + offset, axis=1))
        errors[used | (strength < .25 * strength[i]) | (strength > 1.04 * strength[i])] = np.inf
        errors[i] = np.inf
        j = int(np.argmin(errors))
        if errors[j] <= tolerance:
            used[[i, j]] = True
            matched.append((i, j))
    return np.asarray(matched, dtype=int)


def _repeated_landmark_shape(levels, coverage, dx, dy):
    """Can a single family of paired lobes explain the shared offset?"""
    height, width = levels.shape
    side = min(height, width)
    radius = max(4, min(round(.48 * math.hypot(dx, dy)), side // 14))
    fine, fine_valid = _gaussian_measured(levels, coverage, side / 192)
    coarse, coarse_valid = _gaussian_measured(levels, coverage, side / 32)
    valid = fine_valid & coarse_valid & (coverage >= .99)
    kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
    intact = cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                       borderValue=0).astype(bool)
    if not intact.any():
        return None
    ambiguous = []
    for polarity in (1, -1):
        lobes = _lobe_shapes(polarity * (fine - coarse), intact, radius)
        if len(lobes) < 2 * MIN_MATCHED_LOBE_PAIRS:
            continue
        pairs = _matched_lobes(lobes, dx, dy)
        if len(pairs) < MIN_MATCHED_LOBE_PAIRS:
            continue
        main, replica = lobes[pairs[:, 0]], lobes[pairs[:, 1]]
        shape_difference = np.linalg.norm(main[:, 4:] - replica[:, 4:], axis=1)
        similar = (shape_difference < .28) & (np.abs(np.log(main[:, 3] / replica[:, 3])) < .4)
        centers = main[similar, :2]
        quadrants = {(2 * x >= width, 2 * y >= height) for x, y in centers}
        if len(centers) < MIN_MATCHED_LOBE_PAIRS or len(quadrants) < 3:
            continue
        shapes = (main[similar, 4:] + replica[similar, 4:]) / 2
        anisotropy = float(np.percentile(np.linalg.norm(shapes, axis=1), 75))
        i, j = np.triu_indices(len(shapes), 1)
        spread = float(np.percentile(np.linalg.norm(shapes[i] - shapes[j], axis=1), 70))
        # Round pairs or aligned pairs of alike shape also occur on a healthy
        # tip. Diverse, well-matched lobes of either polarity retain priority.
        if anisotropy >= .23 and spread >= .20:
            return None
        ambiguous.append({"paired_landmarks": len(centers), "quadrants": len(quadrants),
                          "polarity": "bright" if polarity == 1 else "dark",
                          "anisotropy_p75": anisotropy, "shape_spread_p70": spread})
    return max(ambiguous, key=lambda item: item["paired_landmarks"], default=None)


def multi_tip_evidence(
    image: np.ndarray, valid: np.ndarray | None = None, *, scanline_rescan: dict | None = None,
) -> dict | None:
    """Find a repeated 2D detail offset shared across spatially separated areas.

    Spatially periodic samples can imitate a second apex. Broad feature shifts,
    ridge-like correlation peaks and competing directions cannot establish
    this evidence. A miss only means that this check found no clear replica.
    """
    raw = np.asarray(image)
    if raw.ndim != 2 or not np.isrealobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise ValueError("针尖重影检查需要二维实数图像")
    if valid is not None and (valid.shape != raw.shape or valid.dtype != np.bool_):
        raise ValueError("针尖重影有效区域必须是与图像同尺寸的布尔矩阵")
    # A frame already rejected for scanlines cannot corroborate a tip fault.
    # The acquisition path will obtain another independent measurement.
    if scanline_rescan is not None:
        return None
    measured = np.isfinite(raw)
    if valid is not None:
        measured &= valid
    if not tip_resolution_supported(raw.shape):
        return None
    scale = min(1., MAX_ANALYSIS_SIDE / max(raw.shape))
    height, width = (round(size * scale) for size in raw.shape)
    side = min(height, width)
    if measured.mean() < MIN_VALID_FRACTION:
        return None
    lo, hi = np.percentile(raw[measured], (1, 99))
    if not math.isfinite(hi - lo) or hi <= lo:
        return None
    levels = np.where(measured, (np.clip(raw, lo, hi) - lo) / (hi - lo), 0.).astype(np.float32)
    coverage = measured.astype(np.float32)
    if scale < 1:
        levels = cv2.resize(levels, (width, height), interpolation=cv2.INTER_AREA)
        coverage = cv2.resize(coverage, (width, height), interpolation=cv2.INTER_AREA)
    levels -= float(levels.sum() / coverage.sum()) * coverage
    for fine_sigma, smooth_sigma, confidence in (
        (side / 192, side / 64, "strong"),
        (side / 512, side / 145, "review"),
    ):
        evidence = _replica_evidence(levels, coverage, fine_sigma, smooth_sigma,
                                     check_scan_axes=confidence == "strong")
        if evidence is not None:
            dx, dy = evidence.pop("shift")
            dy_px = dy * raw.shape[0] / height
            if math.hypot(dx, dy) < MIN_AUTOMATIC_SHIFT_FRACTION * side:
                confidence = "review"
            if "scan_axis_support" in evidence:
                confidence = "review"
            if confidence == "strong":
                repeat = lattice_repeat(levels, dx, dy)
                if repeat is not None:
                    evidence.update(evidence_kind="lattice_repeat", **repeat)
                    confidence = "review"
            if confidence == "strong":
                repeated_shape = _repeated_landmark_shape(levels, coverage, dx, dy)
                if repeated_shape is not None:
                    evidence["repeated_landmark_shape"] = repeated_shape
                    confidence = "review"
            if confidence == "strong" and measured.all():
                stripe = _coherent_stripe_pattern(levels, dx, dy, fine_sigma, smooth_sigma)
                if stripe is not None:
                    evidence.update(evidence_kind="coherent_stripe_pattern", stripe_support=stripe)
                    confidence = "review"
            for block in evidence["supporting_blocks"]:
                block["x_px"] = round(block.pop("x_analysis_px") * raw.shape[1] / width)
                block["y_px"] = round(block.pop("y_analysis_px") * raw.shape[0] / height)
            return {**evidence, "method": MULTI_TIP_METHOD, "reason_code": "multi_tip_ghost",
                    "dx_px": dx * raw.shape[1] / width, "dy_px": dy_px,
                    "confidence": confidence}
    # Mask edges or padding introduce strong frequency components. A complete
    # measured field is required for this supplementary, nonblocking hint.
    if measured.all():
        frame = raw.astype(np.float64, copy=False)
        if scale < 1:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        hint = periodic_replica_hint(frame)
        if hint:
            return {"method": MULTI_TIP_METHOD, "reason_code": "multi_tip_ghost",
                    "confidence": "review", "evidence_kind": "periodic_cepstrum",
                    "dx_px": hint["dx"] * raw.shape[1] / width,
                    "dy_px": hint["dy"] * raw.shape[0] / height,
                    "analysis_shape": (height, width), "score": hint["score"],
                    "supporting_windows": hint["supporting_windows"]}
    return None


def _replica_evidence(levels, coverage, fine_sigma, smooth_sigma, *, check_scan_axes=False):
    height, width = levels.shape
    side = min(height, width)
    fine, fine_valid = _gaussian_measured(levels, coverage, fine_sigma)
    smooth, smooth_valid = _gaussian_measured(levels, coverage, smooth_sigma)
    mask = fine_valid & smooth_valid & (coverage >= .99)
    if mask.mean() < MIN_VALID_FRACTION:
        return None
    details = np.where(mask, fine - smooth, 0.)
    # A large row-wide impulse can dominate the frequency band. Suppress its
    # row offsets only when this component exceeds the detail variation.
    row_levels = np.median(details, axis=1, keepdims=True)
    if np.max(np.abs(row_levels)) > 3 * np.std(details[mask]):
        details = np.where(mask, details - row_levels, 0.)
    if np.std(details[mask]) < .008:
        return None
    low, low_valid = _gaussian_measured(levels, coverage, side * 7 / 256.)
    taper = _taper(details.shape, .6)
    band = details * taper
    max_shift = max(10, round(.15 * side))
    min_shift = max(4, round(.028 * side))
    ring_radius = max(3, round(.024 * side))
    radius = max_shift + ring_radius
    # Include the next repeat even when the candidate is near the edge of
    # the replica search window. The original window is used for detection.
    wide_radius = 2 * max_shift + ring_radius + 2
    wide = _autocorrelation(band, wide_radius)
    origin = wide_radius - radius
    correlations = wide[origin:origin+2*radius+1, origin:origin+2*radius+1]
    coarse = _autocorrelation(np.where(low_valid, low, 0.) * _taper(low.shape, .6), radius)
    peak_filter = np.ones((3, 3), np.uint8)
    coarse_peaks = np.argwhere((coarse > MAX_COARSE_CORRELATION)
                              & (coarse >= cv2.dilate(coarse, peak_filter) - 1e-10))
    # Two independent short-period translations identify a regular lattice.
    # Its autocorrelation cannot separate true repeated sites from a replica.
    periodic = [(int(x - radius), int(y - radius)) for y, x in coarse_peaks
                if min_shift <= math.hypot(x - radius, y - radius) <= max_shift]
    for (x1, y1), (x2, y2) in combinations(periodic, 2):
        if abs(x1 * x2 + y1 * y2) < .85 * math.hypot(x1, y1) * math.hypot(x2, y2):
            return None
    peaks = np.argwhere((correlations >= MIN_REPLICA_CORRELATION)
                        & (correlations >= cv2.dilate(correlations, peak_filter) - 1e-10))
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring_y = np.rint(ring_radius * np.cos(angles)).astype(int)
    ring_x = np.rint(ring_radius * np.sin(angles)).astype(int)
    candidates = []
    for y, x in peaks:
        dy, dx = int(y - radius), int(x - radius)
        if dy < 0 or (dy == 0 and dx <= 0) or not min_shift <= math.hypot(dx, dy) <= max_shift:
            continue
        if (min(abs(dx), abs(dy)) < .29 * math.hypot(dx, dy)
                and correlations[y, x] < MIN_AXIS_REPLICA_CORRELATION):
            continue
        prominence = float(correlations[y, x] - np.percentile(correlations[y + ring_y, x + ring_x], 75))
        structure_peak = (coarse[y, x] > MAX_COARSE_CORRELATION
                          and coarse[y, x] >= coarse[y - 2:y + 3, x - 2:x + 3].max() - .025)
        coarse_overlap = coarse[y, x] > .60 and math.hypot(dx, dy) > .05 * side
        if prominence < MIN_PEAK_PROMINENCE or structure_peak or coarse_overlap:
            continue
        candidates.append((float(correlations[y, x]), prominence, dx, dy))
    if not candidates:
        return None

    # Row scars can be strong in only one gradient component. Require replica
    # support on both image axes in addition to the band-pass correlation.
    grad_x = _autocorrelation(cv2.Sobel(band, cv2.CV_64F, 1, 0), radius)
    grad_y = _autocorrelation(cv2.Sobel(band, cv2.CV_64F, 0, 1), radius)
    blocks = []
    block_h = height * 2 // 3
    block_w = width * 2 // 3
    for top in (0, height - block_h):
        for left in (0, width - block_w):
            ys = slice(top, top + block_h)
            xs = slice(left, left + block_w)
            if mask[ys, xs].mean() >= MIN_VALID_FRACTION:
                block = band[ys, xs] * _taper((block_h, block_w), .5)
                blocks.append((top, left, _autocorrelation(block, radius)))
    if len(blocks) < MIN_SUPPORTING_BLOCKS:
        return None
    supported = []
    for correlation, prominence, dx, dy in sorted(candidates, reverse=True)[:12]:
        y, x = dy + radius, dx + radius
        direction = [float(grad_x[y, x]), float(grad_y[y, x])]
        if min(direction) < MIN_DIRECTIONAL_CORRELATION:
            continue
        block_evidence = []
        for top, left, block in blocks:
            score = float(block[y, x])
            prominence_local = score - float(np.percentile(block[y + ring_y, x + ring_x], 75))
            if score >= MIN_BLOCK_CORRELATION and prominence_local >= MIN_PEAK_PROMINENCE * .75:
                block_evidence.append({"x_analysis_px": left, "y_analysis_px": top,
                                       "correlation": score, "prominence": prominence_local})
        separated = _separated_support(band, dx, dy)
        if (len(block_evidence) >= MIN_SUPPORTING_BLOCKS
                and sum(score >= .075 for score in separated) >= MIN_SUPPORTING_BLOCKS):
            supported.append((correlation, prominence, dx, dy, direction, block_evidence, separated))
    if not supported:
        return None
    correlation, prominence, dx, dy, direction, block_evidence, separated = supported[0]
    for other_score, _, other_x, other_y, *_ in supported[1:]:
        distance = math.hypot(dx, dy) * math.hypot(other_x, other_y)
        aligned = abs(dx * other_x + dy * other_y) >= .85 * distance
        if other_score >= .9 * correlation and not aligned:
            return None
    # Veto only the selected peak. Removing candidates before comparing
    # competing directions could promote an ambiguous lattice peak.
    if _periodic_spacing(wide, dx, dy, correlation, ring_y, ring_x):
        return None
    evidence = {"shift": (dx, dy), "analysis_shape": (height, width),
                "correlation": correlation, "prominence": prominence,
                "directional_correlation": direction, "supporting_blocks": block_evidence,
                "separated_correlations": separated, "valid_fraction": float(mask.mean())}
    if check_scan_axes:
        pattern = _scan_axis_pattern(details, mask, taper, dx, dy, correlation)
        if pattern is not None:
            evidence.update(evidence_kind="scan_axis_pattern", scan_axis_support=pattern)
    return evidence
