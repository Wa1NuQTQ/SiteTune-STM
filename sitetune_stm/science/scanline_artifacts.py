"""Scan-axis quality evidence for bounded reacquisition, never reconstructed pixels."""
from __future__ import annotations

import math

import cv2
import numpy as np

from sitetune_stm.science.leveling import subtract_plane
from sitetune_stm.science.scan_stability import _scanline_quality


SCANLINE_RESCAN_METHOD = "local-texture-scanline-v2"
MIN_LINE_LENGTH_FRACTION = .05
HARD_CONTRAST_FRACTION = .05
SOFT_CONTRAST_FRACTION = .025
MIN_HARD_SUPPORT_FRACTION = .5
LOCAL_TEXTURE_MULTIPLIER = 2.
MIN_DENSE_RESCAN_FRACTION = .0025
MIN_STRONG_LINE_CONTRAST = .2
MIN_LONG_LINE_FRACTION = .2
MIN_CLUSTER_BANDS = 3
MAX_CLUSTER_HEIGHT_FRACTION = .12


def scanline_artifact_evidence(image: np.ndarray, valid: np.ndarray | None = None, *,
                               check_dense_texture: bool = True) -> dict | None:
    """Identify isolated scars and dense disturbances on native horizontal scan axes.

    Hard/soft line evidence follows SPM scar marking: values must be outliers
    against BOTH neighbouring profiles, not merely differ from an interpolated
    slope. Local texture checks prevent dark pores from diluting the global
    noise estimate. Detection is separate from the reacquisition policy: an
    isolated thin line need not reject the whole frame. Very faint/short lines
    can be missed, and a genuinely narrow horizontal ridge remains ambiguous.
    The dense two-dimensional texture check can be disabled independently of
    the horizontal scar and sustained noise-band checks for I–V survey frames.
    """
    raw = np.asarray(image)
    if raw.ndim != 2 or not np.isrealobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise ValueError("Scan-line checks require a real 2D image")
    if valid is not None and (valid.shape != raw.shape or valid.dtype != np.bool_):
        raise ValueError("Use a boolean validity mask matching the image size")
    measured = np.isfinite(raw)
    if valid is not None:
        measured &= valid
    height, width = raw.shape
    if min(height, width) < 5 or not measured.any():
        return None
    leveled = subtract_plane(np.where(measured, raw, np.nan))
    leveled = np.where(measured, leveled, np.median(leveled[measured]))
    contrast = float(np.diff(np.percentile(leveled[measured], (5, 95)))[0])
    if contrast <= np.finfo(float).tiny:
        return None

    curvature = leveled[:-2] - 2 * leveled[1:-1] + leveled[2:]
    curvature_valid = measured[:-2] & measured[1:-1] & measured[2:]
    if not curvature_valid.any():
        return None
    values = curvature[curvature_valid]
    noise = 1.4826 * float(np.median(np.abs(values - np.median(values)))) / math.sqrt(6)
    hard = max(HARD_CONTRAST_FRACTION * contrast, 6 * noise)
    soft = max(SOFT_CONTRAST_FRACTION * contrast, 3 * noise)
    min_length = max(12, math.ceil(MIN_LINE_LENGTH_FRACTION * width))
    max_width = max(4, min(8, round(.012 * height)))
    lines = []
    core = np.zeros(raw.shape, np.uint8)
    # Every accepted scar needs this many same-sign, strong edges on both
    # sides. Reject impossible rows in one pass before inspecting horizontal runs.
    min_support = max(3, math.ceil(MIN_HARD_SUPPORT_FRACTION * min_length))
    entering = leveled[2:] - 2 * leveled[1:-1] + leveled[:-2]
    for thickness in range(1, min(max_width, height - 4) + 1):
        shift = thickness + 1
        above, below = entering[:-shift], curvature[shift:]
        bright = (above > hard) & (below > hard)
        dark = (above < -hard) & (below < -hard)
        possible = (bright.sum(axis=1) >= min_support) | (dark.sum(axis=1) >= min_support)
        for row in np.flatnonzero(possible):
            y0 = int(row) + 2
            y1 = y0 + thickness
            upper, lower = leveled[y0 - 1], leveled[y1]
            support = measured[y0 - 2:y1 + 2].all(axis=0)
            enter, leave = above[row], below[row]
            for sign in (-1, 1):
                envelope = np.maximum(upper, lower) if sign > 0 else np.minimum(upper, lower)
                excursion = sign * (leveled[y0:y1] - envelope)
                low = ((np.min(excursion, axis=0) > soft) & (sign * enter > soft)
                       & (sign * leave > soft) & support)
                high = ((np.max(excursion, axis=0) > hard) & (sign * enter > hard)
                        & (sign * leave > hard) & support)
                joined = cv2.morphologyEx(low.astype(np.uint8)[None, :], cv2.MORPH_CLOSE,
                                         np.ones((1, 3), np.uint8))[0] > 0
                bounds = np.flatnonzero(np.diff(np.r_[False, joined, False])).reshape(-1, 2)
                for x0, x1 in bounds:
                    length = int(x1 - x0)
                    hard_count = int(np.count_nonzero(high[x0:x1]))
                    if length < min_length or hard_count < max(3, math.ceil(MIN_HARD_SUPPORT_FRACTION * length)):
                        continue
                    # Keep the line and its boundary out of the local reference.
                    rows = np.r_[np.arange(max(1, y0 - 12), max(1, y0 - 4)),
                                 np.arange(min(height - 1, y1 + 4), min(height - 1, y1 + 12))]
                    neighbours = np.abs(curvature[rows - 1, x0:x1])[
                        curvature_valid[rows - 1, x0:x1]]
                    if neighbours.size < max(32, 4 * length):
                        continue
                    local_p90 = float(np.quantile(neighbours, .9))
                    amplitude = float(np.median(excursion[:, x0:x1]))
                    if amplitude <= max(hard, LOCAL_TEXTURE_MULTIPLIER * local_p90):
                        continue
                    core[y0:y1, x0:x1] = 1
                    lines.append({"box": [int(x0), y0, int(x1), y1], "sign": sign,
                                  "length_px": length, "width_px": thickness,
                                  "hard_pixels": hard_count,
                                  "peak_over_contrast": float(excursion[:, x0:x1].max() / contrast),
                                  "median_over_contrast": amplitude / contrast,
                                  "ring_curvature_p90_over_contrast": local_p90 / contrast,
                                  "ring_multiplier": LOCAL_TEXTURE_MULTIPLIER})
    selected = []
    for line in sorted(lines, key=lambda row: -row["length_px"] * row["width_px"]):
        x0, y0, x1, y1 = line["box"]
        if not any(item["box"][0] <= x0 and item["box"][1] <= y0
                   and item["box"][2] >= x1 and item["box"][3] >= y1 for item in selected):
            selected.append(line)

    # Short dense scratches may not contain a long intact line. Require excess
    # curvature on both axes over a patch, not a smooth molecular edge.
    fast = np.pad(np.abs(np.diff(leveled, n=2, axis=1)), ((0, 0), (1, 1)))
    slow = np.pad(np.abs(curvature), ((1, 1), (0, 0)))
    safe = cv2.erode(measured.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    noise_regions = []
    dense_core = np.zeros(raw.shape, np.uint8)
    if check_dense_texture and safe.any():
        fast_limit = max(.055 * contrast, 8 * float(np.median(fast[safe])))
        slow_limit = max(.09 * contrast, 6 * float(np.median(slow[safe])))
        seeds = (fast > fast_limit) & (slow > slow_limit) & safe
        window = (max(9, round(width * .035) | 1), max(7, round(height * .023) | 1))
        density = cv2.boxFilter(seeds.astype(np.float32), -1, window, borderType=cv2.BORDER_CONSTANT)
        dense = (density >= .20) & safe
        count, labels, stats, _ = cv2.connectedComponentsWithStats(dense.astype(np.uint8))
        for index in range(1, count):
            x, y, w, h, area = map(int, stats[index])
            if h >= 3 and w >= 7 and area >= 20:
                dense_core[labels == index] = 1
                noise_regions.append({"box": [x, y, x + w, y + h], "area_px": area,
                                      "max_seed_density": float(density[labels == index].max())})
    band = _scanline_quality(leveled, "current") if measured.all() else None
    if band:
        for y0, y1 in band["row_ranges_px"]:
            dense_core[y0:y1] = 1
    if not selected and not noise_regions and band is None:
        return None
    exclusion = ((cv2.dilate(core, np.ones((3, 3), np.uint8)) > 0)
                 | (cv2.dilate(dense_core, np.ones((5, 9), np.uint8)) > 0)) & measured
    return {"method": SCANLINE_RESCAN_METHOD, "reason_code": "scanline_artifact",
            "lines": selected, "noise_regions": noise_regions, "band": band,
            "core_fraction": float(np.count_nonzero(core & measured) / measured.sum()),
            "exclusion_fraction": float(exclusion.sum() / measured.sum()),
            "contrast": contrast, "noise_sigma": noise, "hard": hard, "soft": soft,
            "min_length_px": min_length, "max_width_px": max_width,
            "local_texture_multiplier": LOCAL_TEXTURE_MULTIPLIER}


def _separate_scanline_bands(lines: list[dict]) -> list[dict]:
    """Count physical bands, not adjacent signs or repeated width hypotheses."""
    bands = []
    for line in sorted(lines, key=lambda item: item["box"][1]):
        _, y0, _, y1 = line["box"]
        if bands and y0 <= bands[-1]["end"] + 2:
            bands[-1]["end"] = max(bands[-1]["end"], y1)
            bands[-1]["lines"].append(line)
        else:
            bands.append({"start": y0, "end": y1, "lines": [line]})
    return bands


def scanline_rescan_evidence(image: np.ndarray, valid: np.ndarray | None = None, *,
                            check_dense_texture: bool = True) -> dict | None:
    """Request a bounded retry for substantial damage, tolerate isolated fine lines.

    Exclusion of minor scanlines remains independent in scanline_artifact_mask.
    Dense patches, sustained noisy bands and multiple strong scars warrant a
    new measured frame; this does not diagnose a particular tip fault.
    """
    raw = np.asarray(image)
    evidence = scanline_artifact_evidence(raw, valid, check_dense_texture=check_dense_texture)
    if evidence is None:
        return None
    height, width = raw.shape
    measured = np.isfinite(raw)
    if valid is not None:
        measured &= valid
    area = int(np.count_nonzero(measured))
    dense_area = sum(region["area_px"] for region in evidence["noise_regions"])
    # On a coarse survey a whole lattice row can resemble a thick horizontal scar.
    # Require narrow scan-line support there, while retaining sustained noise bands.
    strong = [line for line in evidence["lines"]
              if line["median_over_contrast"] >= MIN_STRONG_LINE_CONTRAST
              and (check_dense_texture or line["width_px"] <= 2)]
    long_bands = _separate_scanline_bands(
        [line for line in strong if line["length_px"] >= MIN_LONG_LINE_FRACTION * width])
    bands = _separate_scanline_bands(strong)
    clusters = []
    for start in range(len(bands)):
        selected = []
        for band in bands[start:]:
            if band["end"] - bands[start]["start"] > max(12, math.ceil(MAX_CLUSTER_HEIGHT_FRACTION * height)):
                break
            selected.append(band)
        if len(selected) < MIN_CLUSTER_BANDS:
            continue
        support = np.zeros((len(selected), width), bool)
        for index, band in enumerate(selected):
            for line in band["lines"]:
                x0, _, x1, _ = line["box"]
                support[index, x0:x1] = True
        shared = support.sum(axis=0) >= MIN_CLUSTER_BANDS
        if shared.sum() < max(4, math.ceil(.01 * width)):
            continue
        participating = [band for index, band in enumerate(selected) if (support[index] & shared).any()]
        y0, y1 = participating[0]["start"], participating[-1]["end"]
        core = np.zeros((y1 - y0, width), bool)
        for band in participating:
            for line in band["lines"]:
                x0, a, x1, b = line["box"]
                if shared[x0:x1].any():
                    core[a-y0:b-y0, x0:x1] = True
        if core.sum() >= max(64, math.ceil(.0005 * area)):
            clusters.append({"rows": [y0, y1], "separate_bands": len(participating),
                             "common_columns_px": int(shared.sum()), "core_area_px": int(core.sum())})
    reasons = []
    if evidence["band"]:
        reasons.append("sustained_noisy_band")
    if dense_area >= max(64, MIN_DENSE_RESCAN_FRACTION * area):
        reasons.append("dense_disturbance_patch")
    if len(long_bands) >= 2:
        reasons.append("multiple_separate_long_strong_scars")
    if clusters:
        reasons.append("local_cluster_of_separate_strong_scars")
    if not reasons:
        return None
    return {**evidence, "rescan_policy": {"reasons": reasons,
            "dense_area_px": dense_area, "dense_fraction": dense_area / max(1, area),
            "dense_threshold": MIN_DENSE_RESCAN_FRACTION,
            "separate_long_bands": [[band["start"], band["end"]] for band in long_bands],
            "short_clusters": clusters}}
