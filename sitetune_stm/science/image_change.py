"""Normalized intensity and multiscale structural evidence for registered STM frames."""
from __future__ import annotations

import cv2
import numpy as np

from sitetune_stm.science.registration import (
    register_background as register_background,
    scan_band_disagreement as scan_band_disagreement,
    transform_box as transform_box,
)


COMPARISON_METHOD = "plane-affine-regional-ssim-v17"
ARM_COMPARISON_METHOD = "plane-affine-ssim-site-contrast-v18"
# Initial normalized-image thresholds calibrated on synthetic nuisance controls.
# They describe visible structural change, not reaction probability.
DIFFERENCE_THRESHOLD = .121
STRUCTURE_THRESHOLD = .486
MIN_BACKGROUND_TONE_IMPROVEMENT = .05


def site_contrast_change(delta, valid, background, arm, site, spacing_nm):
    """Measure a bias site's apparent contrast relative to the surrounding scan."""
    dx, dy = spacing_nm
    height, width = delta.shape
    if min(dx, dy) <= 0 or max(dx, dy) > .06:
        return None
    # A .06 nm blur rejects pixel noise. Work only on a patch where its full
    # kernel is measured, including interpolation and scan-line exclusions.
    sx, sy = .06 / dx, .06 / dy
    kx, ky = (int(np.ceil(3 * s)) for s in (sx, sy))
    rx, ry = int(np.ceil(.5 / dx)), int(np.ceil(.5 / dy))
    x, y = site.u, site.v
    x0, x1 = int(np.floor(x)) - rx - kx, int(np.ceil(x)) + rx + kx + 1
    y0, y1 = int(np.floor(y)) - ry - ky, int(np.ceil(y)) + ry + ky + 1
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        return None
    ax, ay, aw, ah = cv2.boundingRect(arm.astype(np.uint8))
    x0, x1 = min(x0, max(0, ax-kx)), max(x1, min(width, ax+aw+kx))
    y0, y1 = min(y0, max(0, ay-ky)), max(y1, min(height, ay+ah+ky))
    region = np.s_[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    radius = np.hypot((xx-x)*dx, (yy-y)*dy)
    core = radius <= .12
    ring = (radius >= .35) & (radius <= .50)
    # The annulus samples neighbouring image structure. It may itself change;
    # both the absolute core change and the core-minus-ring change must agree.
    if np.count_nonzero(core & arm[region]) < .9 * core.sum():
        return None
    core &= arm[region]
    kernel = (2*kx+1, 2*ky+1)
    supported = cv2.erode(valid[region].astype(np.uint8), np.ones(kernel[::-1], np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    core_support, ring_support = core & supported, ring & supported
    if min(core_support.sum()/core.sum(), ring_support.sum()/ring.sum()) < .70:
        return None
    zero = float(np.median(delta[background]))
    smooth = cv2.GaussianBlur(delta[region], kernel, sx, sigmaY=sy) - zero
    center = float(np.median(smooth[core_support]))
    surround = float(np.median(smooth[ring_support]))
    excess = center-surround
    changed = (abs(center) > DIFFERENCE_THRESHOLD and abs(excess) > DIFFERENCE_THRESHOLD
               and center*excess > 0)
    evidence = dict(changed=changed, core_delta=center, ring_delta=surround,
                    difference=excess, threshold=DIFFERENCE_THRESHOLD,
                    core_coverage=float(core_support.sum()/core.sum()),
                    ring_coverage=float(ring_support.sum()/ring.sum()))
    if changed:
        sign = np.sign(center)
        pixels = core_support & (sign*smooth > DIFFERENCE_THRESHOLD) & (sign*(smooth-surround) > DIFFERENCE_THRESHOLD)
        u, v, w, h = cv2.boundingRect(pixels.astype(np.uint8))
        evidence["support_box_px"] = [x0+u, y0+v, w, h]
    else:
        # Check the entire arm for a resolved lobe, including beside the tip.
        # Opposite-sign changes can cancel in the median of the core.
        measured_arm = arm[region] & supported
        largest = 0
        for sign in (-1, 1):
            local = measured_arm & (sign*smooth > DIFFERENCE_THRESHOLD) & (sign*(smooth-surround) > DIFFERENCE_THRESHOLD)
            count, _, stats, _ = cv2.connectedComponentsWithStats(local.astype(np.uint8))
            if count > 1:
                largest = max(largest, int(stats[1:, cv2.CC_STAT_AREA].max()))
        evidence["arm_coverage"] = float(measured_arm.sum()/arm.sum())
        evidence["largest_residual_nm2"] = largest*dx*dy
        evidence["quiet_arm"] = bool(evidence["arm_coverage"] >= .90 and largest*dx*dy < np.pi*.06**2)
    return evidence


def background_tone_check(reference, moving, background):
    """Propose one global gain/offset only if each held-out quadrant improves.

    Inputs already share the normal background intensity scale. Fit on paired
    measured pixels; the caller excludes the target and candidate regions.
    """
    height, width = reference.shape
    tiles = []
    for ys in (slice(0, height//2), slice(height//2, height)):
        for xs in (slice(0, width//2), slice(width//2, width)):
            mask = background[ys, xs]
            x, y = moving[ys, xs][mask], reference[ys, xs][mask]
            if x.size < 256 or np.std(x) < .04:
                return None
            stride = max(1, (x.size+8191)//8192)
            tiles.append((x[::stride].astype(np.float64), y[::stride].astype(np.float64)))

    def fit(indices):
        x, y = (np.concatenate([tiles[i][channel] for i in indices]) for channel in (0, 1))
        design = np.column_stack((x, np.ones_like(x)))
        weights = np.ones_like(x)
        for _ in range(6):
            gain, offset = np.linalg.lstsq(design*weights[:, None], y*weights, rcond=None)[0]
            residual = y-gain*x-offset
            spread = 1.4826*np.median(np.abs(residual-np.median(residual)))
            if spread < 1e-6:
                break
            # Huber weights keep a few changed junctions or stray lines from
            # dominating the fit for the whole field of view.
            weights = np.sqrt(np.minimum(1., 1.345*spread/np.maximum(np.abs(residual), 1e-6)))
        if .67 <= gain <= 1.5 and abs(offset) <= .20:
            return float(gain), float(offset)
        return None

    ratios = []
    for i, (x, y) in enumerate(tiles):
        model = fit([j for j in range(4) if j != i])
        if model is None:
            return None
        gain, offset = model
        baseline = float(np.percentile(np.abs(y-x), 80))
        error = float(np.percentile(np.abs(y-gain*x-offset), 80))
        if baseline < .01 or error > baseline*(1-MIN_BACKGROUND_TONE_IMPROVEMENT):
            return None
        ratios.append(error/baseline)
    model = fit(range(4))
    if model is None:
        return None
    gain, offset = model
    return moving*gain+offset, {"gain": gain, "offset": offset, "held_out_error_ratios": ratios}


def structural_difference(reference, moving, valid=None, *, minimum_window_support=.90):
    """Difference must persist across 15 and 31 pixel uniform SSIM windows.

    Uses the standard sample-covariance SSIM formula, data range 1, with the
    existing OpenCV dependency. This is independent of a learned classifier.
    """
    differences = []
    support = np.ones(reference.shape, bool) if valid is None else valid.copy()
    if valid is not None:
        reference = np.where(valid, reference, 0)
        moving = np.where(valid, moving, 0)
        weights = valid.astype(np.float32)
    for size in (15, 31):
        kernel = (size, size)
        if valid is None:
            count = size*size
            divisor = count
            border = cv2.BORDER_REFLECT
        else:
            border = cv2.BORDER_CONSTANT
            count = cv2.boxFilter(weights, -1, kernel, normalize=False, borderType=border)
            support &= count >= minimum_window_support*size*size
            divisor = np.maximum(count, 2)

        def mean(image):
            return cv2.boxFilter(image, -1, kernel, normalize=False, borderType=border)/divisor

        ux, uy = mean(reference), mean(moving)
        covariance_scale = divisor/(divisor-1)
        vx = covariance_scale*(mean(reference*reference)-ux*ux)
        vy = covariance_scale*(mean(moving*moving)-uy*uy)
        vxy = covariance_scale*(mean(reference*moving)-ux*uy)
        ssim = ((2*ux*uy+.01**2)*(2*vxy+.03**2)
                / ((ux*ux+uy*uy+.01**2)*(vx+vy+.03**2)))
        differences.append(np.clip(1-ssim, 0, 2))
    return np.minimum(*differences), support
