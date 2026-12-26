"""Select clean-tip sites on flat, uncovered substrate in the overview."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, ScanDirection
from sitetune_stm.science.leveling import subtract_plane
from sitetune_stm.science.scan_stability import scanline_artifact_mask
from sitetune_stm.science.survey import survey_assembly_mask


SITE_CLEARANCE_M = 4e-9
SITE_SPACING_M = 10e-9
SITE_SPACING_STEPS_M = (SITE_SPACING_M, 7e-9, 5e-9, 3e-9)
CLEAN_SITE_POLICY = "largest-bare-region-spacing-ladder-v2"


class CorralCleanSites:
    def __init__(self, overview, source_config, used_sites):
        cfg = overview.config
        assembly = survey_assembly_mask(overview, source_config.size_x)
        if assembly is None:
            raise ValueError("Cannot distinguish bare gold from the assembly. Rescan the overview.")

        # Work in the raw scan direction when finding artifacts, then orient for STM X/Y.
        z = subtract_plane(overview.channels[ANALYSIS_CHANNEL])
        valid = np.isfinite(z)
        z[~valid] = np.median(z[valid])
        valid &= ~scanline_artifact_mask(z, valid)
        z, valid = z[::-1], valid[::-1]
        if cfg.direction is ScanDirection.BACKWARD:
            z, valid = z[:, ::-1], valid[:, ::-1]

        dy, dx = cfg.size_y / (cfg.pixels_y - 1), cfg.size_x / (cfg.pixels_x - 1)
        smooth = ndimage.gaussian_filter(z, 1.)
        window = tuple(2 * max(1, round(1e-9 / step)) + 1 for step in (dy, dx))
        relief = ndimage.maximum_filter(smooth, window) - ndimage.minimum_filter(smooth, window)
        noise = float(np.median(np.abs(z[valid] - smooth[valid])))
        # A step edge or a particle should not qualify as a locally flat patch.
        flat = relief <= max(4 * noise, .25 * float(np.median(relief[assembly])))
        x = np.linspace(cfg.center_x - cfg.size_x / 2, cfg.center_x + cfg.size_x / 2, cfg.pixels_x)
        y = np.linspace(cfg.center_y - cfg.size_y / 2, cfg.center_y + cfg.size_y / 2, cfg.pixels_y)
        in_source = ((np.abs(x - source_config.center_x) <= source_config.size_x / 2)[None, :]
                     & (np.abs(y - source_config.center_y) <= source_config.size_y / 2)[:, None])
        bare = valid & flat & ~assembly & ~in_source
        bare[[0, -1], :] = bare[:, [0, -1]] = False
        # Rank measured connected surface area, not its bounding rectangle.
        # Four-connectivity avoids joining separate patches at a single corner.
        regions, _ = ndimage.label(bare)
        self._region_areas_m2 = np.bincount(regions.ravel()) * dx * dy
        clearance = ndimage.distance_transform_edt(bare, sampling=(dy, dx))
        rows, cols = np.nonzero(clearance >= SITE_CLEARANCE_M)
        self._overview_clearance = clearance
        self._candidate_pixels = rows, cols
        self._pixel_size_m = dy, dx
        self.x, self.y = x[cols], y[rows]
        self.clearance = clearance[rows, cols]
        self._regions = regions[rows, cols]
        self._preferred_region = None
        self._previous_site = None
        self._spacing_index = 0
        self._field_clearance = np.full(rows.size, np.inf)
        self.separation = np.full(rows.size, np.inf)
        for xy in used_sites:
            self._exclude_near(xy)

    def _exclude_near(self, xy):
        np.minimum(self.separation, np.hypot(self.x - xy[0], self.y - xy[1]), out=self.separation)

    def exclude_scan_field(self, config, *, sample_shift_m=None):
        """Protect the new field and recheck bare gold against apparent sample motion."""
        dx = np.maximum(np.abs(self.x-config.center_x)-config.size_x/2, 0.)
        dy = np.maximum(np.abs(self.y-config.center_y)-config.size_y/2, 0.)
        np.minimum(self._field_clearance, np.hypot(dx, dy), out=self._field_clearance)
        if sample_shift_m is not None:
            # A local shift may not apply to the entire overview. Keep only sites
            # that qualify both with and without that translation. Never move a site.
            shift_x, shift_y = sample_shift_m
            rows, cols = self._candidate_pixels
            pitch_y, pitch_x = self._pixel_size_m
            projected = ndimage.map_coordinates(
                self._overview_clearance, (rows-shift_y/pitch_y, cols-shift_x/pitch_x),
                order=1, mode="constant", cval=0.)
            np.minimum(self._field_clearance, projected, out=self._field_clearance)

    @property
    def current_spacing_m(self):
        return SITE_SPACING_STEPS_M[self._spacing_index]

    def next_site(self):
        """Exhaust all regions at each spacing before using the next smaller one."""
        while True:
            available = np.flatnonzero((self.separation >= self.current_spacing_m)
                                      & (self._field_clearance >= SITE_CLEARANCE_M))
            if available.size:
                break
            if self._spacing_index == len(SITE_SPACING_STEPS_M)-1:
                return None
            self._spacing_index += 1
            # Reconsider the largest region when a tighter spacing creates
            # new usable locations there. All old/reserved points still count.
            self._preferred_region = None
        eligible_regions = np.unique(self._regions[available])
        if self._preferred_region not in eligible_regions:
            self._preferred_region = max(eligible_regions, key=lambda region: (
                self._region_areas_m2[region],
                self.clearance[available[self._regions[available] == region]].max(),
                -int(region)))
        candidates = available[self._regions[available] == self._preferred_region]
        if self._previous_site is None:
            selected = candidates[self.clearance[candidates].argmax()]
        else:
            distances = np.hypot(self.x[candidates]-self._previous_site[0],
                                 self.y[candidates]-self._previous_site[1])
            order = np.lexsort((-self.clearance[candidates], distances))
            selected = candidates[order[0]]
        xy = float(self.x[selected]), float(self.y[selected])
        self._exclude_near(xy)
        self._previous_site = xy
        return xy
