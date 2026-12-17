"""Find molecular assembly in a survey Z image and select fully covered I–V cells."""
from __future__ import annotations

from dataclasses import replace
from math import ceil, floor

import cv2
import numpy as np

from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, MAP_PIXELS, Scan, ScanConfig, ScanDirection
from sitetune_stm.science.leveling import subtract_plane
from sitetune_stm.science.scan_grid import GRID_SIDE_M
from sitetune_stm.science.scan_stability import scanline_artifact_mask
from sitetune_stm.science.scanline_artifacts import scanline_artifact_evidence


SMOOTHING_M = 0.25e-9
BACKGROUND_RADIUS_M = 1.55e-9
RIDGE_GAP_RADIUS_M = 0.4e-9
MAX_PORE_AREA_M2 = 13e-18
MIN_CELL_COVERAGE = 0.95
MIN_QUADRANT_COVERAGE = 0.90


def _ellipse(radius_m: float, dx: float, dy: float) -> np.ndarray:
    rx, ry = max(1, round(radius_m / dx)), max(1, round(radius_m / dy))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rx + 1, 2 * ry + 1))


def coarse_survey(dx: float, dy: float) -> bool:
    # A molecular ridge sampled in fewer than three pixels looks like a noisy band.
    return max(dx, dy) * 3 > RIDGE_GAP_RADIUS_M


def _assembly_mask(raw: np.ndarray, dx: float, dy: float) -> np.ndarray:
    valid = np.isfinite(raw)
    empty = np.zeros_like(valid)
    if not valid.any():
        return empty
    leveled = subtract_plane(raw)
    leveled[~valid] = np.median(leveled[valid])
    if coarse_survey(dx, dy):
        evidence = scanline_artifact_evidence(leveled, valid, check_dense_texture=False)
        for line in (evidence or {}).get("lines", ()):
            if line["width_px"] <= 2:
                x0, y0, x1, y1 = line["box"]
                valid[y0:y1, x0:x1] = False
    else:
        valid &= ~scanline_artifact_mask(leveled, valid)
    if not valid.any():
        return empty
    values = leveled[valid]
    span = float(np.ptp(values))
    if span <= np.finfo(float).tiny:
        return empty
    image = np.where(valid, (leveled - np.median(values)) / span, 0).astype(np.float32)
    smooth = cv2.GaussianBlur(image, (0, 0), max(.75, SMOOTHING_M / dx),
                              sigmaY=max(.75, SMOOTHING_M / dy))
    contrast = cv2.morphologyEx(smooth, cv2.MORPH_TOPHAT, _ellipse(BACKGROUND_RADIUS_M, dx, dy))
    upper = float(np.percentile(contrast[valid], 99))
    if upper <= np.finfo(np.float32).eps:
        return empty
    # Otsu separates bright ridges even when the assembly fills the field.
    # The noise floor suppresses structureless scans that also split into two levels.
    scaled = np.clip(contrast * (255 / upper), 0, 255).astype(np.uint8)
    threshold, _ = cv2.threshold(scaled[valid], 0, 255, cv2.THRESH_OTSU)
    residual = (image - cv2.medianBlur(image, 3))[valid]
    noise = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    ridges = valid & (scaled > threshold) & (contrast > 3 * noise)
    ridges = cv2.morphologyEx(ridges.astype(np.uint8), cv2.MORPH_CLOSE,
                              _ellipse(RIDGE_GAP_RADIUS_M, dx, dy)).astype(bool)
    # The network's enclosed pores belong to the assembly. The open substrate,
    # large voids and unknown pixels must not turn into usable molecular area.
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~ridges).astype(np.uint8), connectivity=4)
    enclosed = stats[:, cv2.CC_STAT_AREA] * (dx * dy) <= MAX_PORE_AREA_M2
    enclosed[0] = False
    enclosed[np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))] = False
    return (ridges | enclosed[labels]) & valid


def survey_assembly_mask(overview: Scan, cell_side_m: float) -> np.ndarray | None:
    """Return usable assembly pixels in increasing STM X and Y order."""
    config = overview.config
    if min(config.pixels_x, config.pixels_y) < 2:
        return None
    dx = config.size_x / (config.pixels_x - 1)
    dy = config.size_y / (config.pixels_y - 1)
    if cell_side_m / max(dx, dy) < 4:
        return None
    area = _assembly_mask(overview.channels[ANALYSIS_CHANNEL], dx, dy)[::-1]
    if not area.any():
        return None
    if config.direction is ScanDirection.BACKWARD:
        area = area[:, ::-1]
    return area


def _axis_tiles(center: float, extent: float, pixels: int, grid_center: float = 0., tolerance: float = 1e-9):
    """Full fixed-lattice intervals and their pixel-centre slices, in increasing STM coordinates."""
    step = extent / (pixels - 1)
    origin = center - extent / 2
    first = ceil((origin + GRID_SIDE_M / 2 - grid_center) / GRID_SIDE_M - tolerance)
    last = floor((center + extent / 2 - GRID_SIDE_M / 2 - grid_center) / GRID_SIDE_M + tolerance)
    for index in range(first, last + 1):
        left = (grid_center + (index - 0.5) * GRID_SIDE_M - origin) / step
        right = (grid_center + (index + 0.5) * GRID_SIDE_M - origin) / step
        yield index, slice(max(0, ceil(left - tolerance)), min(pixels, floor(right + tolerance) + 1))


def survey_tiles(overview: Scan, *, centered: bool = False,
                 assembly_only: bool = True) -> tuple[tuple[str, ScanConfig], ...]:
    """Select full cells, optionally centering the lattice on a new experiment region."""
    config = overview.config
    if min(config.size_x, config.size_y) < GRID_SIDE_M:
        return ()
    area = (survey_assembly_mask(overview, GRID_SIDE_M) if assembly_only
            else np.ones((config.pixels_y, config.pixels_x), dtype=bool))
    if area is None:
        return ()
    anchor_x = config.center_x if centered else 0.
    anchor_y = config.center_y if centered else 0.
    tolerance = 1e-6 if centered else 1e-9
    if centered:
        # Even cell counts straddle the region center. Odd counts include a
        # central cell. This also keeps native float32 round-off at full edges.
        if floor(config.size_x / GRID_SIDE_M + tolerance) % 2 == 0:
            anchor_x += GRID_SIDE_M / 2
        if floor(config.size_y / GRID_SIDE_M + tolerance) % 2 == 0:
            anchor_y += GRID_SIDE_M / 2
    columns = list(_axis_tiles(config.center_x, config.size_x, config.pixels_x, anchor_x, tolerance))
    candidates = []
    for row, ys in _axis_tiles(config.center_y, config.size_y, config.pixels_y, anchor_y, tolerance):
        for column, xs in (columns if row % 2 == 0 else reversed(columns)):
            cell = area[ys, xs]
            if cell.mean() < MIN_CELL_COVERAGE:
                continue
            quarters = (part for half in np.array_split(cell, 2) for part in np.array_split(half, 2, axis=1))
            if any(part.mean() < MIN_QUADRANT_COVERAGE for part in quarters):
                continue
            scan = replace(config, center_x=anchor_x + column * GRID_SIDE_M, center_y=anchor_y + row * GRID_SIDE_M,
                           size_x=GRID_SIDE_M, size_y=GRID_SIDE_M, pixels_x=MAP_PIXELS, pixels_y=MAP_PIXELS)
            candidates.append((f"{column}:{row}", scan))
    return tuple(candidates)
