"""Nonblocking echo diagnostics for a fully measured, periodic STM image."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


MIN_CEPSTRAL_SUPPORT = .16


@lru_cache(maxsize=8)
def _frequency_grid(shape):
    height, width = shape
    y, x = np.ogrid[:height, :width]
    frequency = np.hypot((y - height // 2) / height, (x - width // 2) / width)
    rings = np.rint(frequency * min(shape)).astype(int)
    order = np.argsort(rings, axis=None)
    boundaries = np.flatnonzero(np.diff(rings.ravel()[order])) + 1
    window = np.outer(np.hanning(height), np.hanning(width))
    return frequency, rings, order, boundaries, window


def _cepstrum(image, gain):
    low, high = np.percentile(image, (1, 99))
    if high <= low:
        return np.zeros(image.shape)
    levels = (image - low) / (high - low)
    if gain:
        levels = np.exp(np.clip(gain * (levels - 1), -10., 4.))
    frequency, rings, order, boundaries, window = _frequency_grid(image.shape)
    power = np.fft.fftshift(np.abs(np.fft.fft2((levels - levels.mean()) * window)) ** 2)
    log_power = np.log(np.maximum(power, 1e-30))
    ring_medians = [np.median(group) for group in np.split(log_power.ravel()[order], boundaries)]
    background = np.asarray(ring_medians)[rings]
    noise = np.median(power[(frequency > .34) & (frequency < .48)])
    weight = np.clip((np.exp(background) / max(noise, 1e-30) - 1) / 5, 0, 1)
    weight[frequency <= .008] = 0
    spectrum = np.clip(log_power - background, -2.8, 2.8) * weight
    peaks = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(spectrum)).real) / max(weight.mean(), 1e-15)
    return peaks - cv2.GaussianBlur(peaks, (0, 0), 5)


def _lattice_exclusion(image, x, y, distance):
    """Locate two nonparallel periodic translations and exclude lattice peaks."""
    side = min(image.shape)
    coarse = cv2.GaussianBlur(image, (0, 0), 1.5)
    coarse -= cv2.GaussianBlur(coarse, (0, 0), .12 * side)
    window = np.sqrt(_frequency_grid(image.shape)[-1])
    power = np.abs(np.fft.fft2(coarse * window)) ** 2
    ac = np.fft.fftshift(np.fft.ifft2(power).real)
    ac /= max(ac[image.shape[0] // 2, image.shape[1] // 2], np.finfo(float).tiny)
    peaks = (ac > .38) & (distance > 8) & (ac == cv2.dilate(ac, np.ones((7, 7), np.uint8)))
    candidates = peaks & (distance < .40 * side) & (y >= 0)
    if not np.any(candidates):
        return None
    ux, uy = x[candidates] / distance[candidates], y[candidates] / distance[candidates]
    if not any(np.any(np.abs(vx * uy - vy * ux) > .40) for vx, vy in zip(ux, uy)):
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    return cv2.dilate(peaks.astype(np.uint8), kernel).astype(bool)


_ANGLES = np.linspace(0, 2 * np.pi, 16, endpoint=False)
_RING_X = np.rint(5 * np.cos(_ANGLES)).astype(int)
_RING_Y = np.rint(5 * np.sin(_ANGLES)).astype(int)


def _peak_support(peaks, dx, dy):
    y = peaks.shape[0] // 2 + dy
    x = peaks.shape[1] // 2 + dx
    patch = peaks[y-2:y+3, x-2:x+3]
    iy, ix = np.unravel_index(np.argmax(patch), patch.shape)
    y, x = y + int(iy) - 2, x + int(ix) - 2
    return min(peaks[y, x], peaks[y, x] - np.percentile(peaks[y + _RING_Y, x + _RING_X], 75))


def periodic_replica_hint(image):
    """Find a non-lattice echo supported in at least three overlapping image windows."""
    height, width = image.shape
    y, x = np.indices(image.shape)
    y -= height // 2
    x -= width // 2
    distance = np.hypot(x, y)
    exclude = _lattice_exclusion(image, x, y, distance)
    if exclude is None:
        return None
    side = min(image.shape)
    search = ((distance > max(8, .03 * side)) & (distance < .15 * side) & ~exclude
              & ((y > 0) | ((y == 0) & (x > 0))))
    h, w = 2 * height // 3, 2 * width // 3
    best = None
    for gain in (0, 3):
        peaks = _cepstrum(image, gain)
        maxima = search & (peaks == cv2.dilate(peaks, np.ones((5, 5), np.uint8)))
        choices = sorted(np.argwhere(maxima), key=lambda p: peaks[tuple(p)], reverse=True)[:5]
        windows = []
        for iy, ix in choices:
            dx, dy = int(x[iy, ix]), int(y[iy, ix])
            full = _peak_support(peaks, dx, dy)
            if full < MIN_CEPSTRAL_SUPPORT:
                continue
            if not windows:
                windows = [_cepstrum(image[top:top+h, left:left+w], gain)
                           for top in (0, height - h) for left in (0, width - w)]
            local = sorted(_peak_support(window, dx, dy) for window in windows)
            score = min(full, local[1])
            if score >= MIN_CEPSTRAL_SUPPORT and (best is None or score > best["score"]):
                best = {"dx": dx, "dy": dy, "score": float(score),
                        "supporting_windows": int(np.count_nonzero(np.asarray(local) >= MIN_CEPSTRAL_SUPPORT))}
    if best and min(abs(best["dx"]), abs(best["dy"])) > .15 * np.hypot(best["dx"], best["dy"]):
        return best
    return None
