"""Select clean-tip sites on flat, uncovered substrate in the overview."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, ScanDirection
from sitetune_stm.science.leveling import subtract_plane
from sitetune_stm.science.scan_stability import scanline_artifact_mask
from sitetune_stm.science.survey import survey_assembly_mask


SITE_CLEARANCE_M = 4e-9
SITE_SPACING_M = 4e-9


class CorralCleanSites:
    def __init__(self, overview, source_config, used_sites):
        cfg = overview.config
        assembly = survey_assembly_mask(overview, source_config.size_x)
        if assembly is None:
            raise ValueError("概览图缺少可区分的分子组装与裸金，请重扫概览")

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
        clearance = ndimage.distance_transform_edt(bare, sampling=(dy, dx))
        rows, cols = np.nonzero(clearance >= SITE_CLEARANCE_M)
        self.x, self.y = x[cols], y[rows]
        self.clearance = clearance[rows, cols]
        self.separation = np.full(rows.size, np.inf)
        for xy in used_sites:
            self._exclude_near(xy)

    def _exclude_near(self, xy):
        np.minimum(self.separation, np.hypot(self.x - xy[0], self.y - xy[1]), out=self.separation)

    def next_site(self):
        """Maximise distance from the nearest used site, then clearance from features."""
        distance = self.separation.max(initial=0.)
        if distance < SITE_SPACING_M:
            return None
        farthest = np.flatnonzero(self.separation == distance)
        selected = farthest[self.clearance[farthest].argmax()]
        xy = float(self.x[selected]), float(self.y[selected])
        self._exclude_near(xy)
        return xy
