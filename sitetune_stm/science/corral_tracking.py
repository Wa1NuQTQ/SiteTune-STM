"""Corroborate an intact bridge close to its registered pre-extraction site."""

import math

import cv2
import numpy as np


def _sample(image, points):
    # Flatten the pose and cross-profile axes, preserving the longitudinal samples.
    coordinates = points.reshape(-1, points.shape[-2], 2).astype(np.float32)
    return cv2.remap(image, coordinates, None, cv2.INTER_LINEAR).reshape(points.shape[:-1])


def _section_correlation(reference, current):
    a = reference - reference.mean()
    b = current - current.mean(axis=(-2, -1), keepdims=True)
    denom = np.sqrt(np.sum(a*a) * np.sum(b*b, axis=(-2, -1)))
    return np.sum(a*b, axis=(-2, -1)) / np.maximum(denom, 1e-10)


def _relief(samples):
    ridge = np.median(samples[6:9], axis=0)
    left, right = np.median(samples[:2], axis=0), np.median(samples[-2:], axis=0)
    return ridge - .5*(left + right), ridge - np.maximum(left, right)


def track_retained_bridge(before, after, before_valid, after_valid, molecule, pickup_xy, pixel_nm):
    """Fit a rigid local pose to both ends and the shaft on registered, same-scale Z.

    This is image evidence only. The caller independently identifies the molecule
    in the current scan and locates the planned pickup before another attempt.
    """
    center = np.asarray(molecule.center, dtype=float)
    ends = np.asarray(molecule.ends, dtype=float)
    corners = np.asarray(molecule.corners, dtype=float)
    pickup = np.asarray(pickup_xy, dtype=float)
    spacing = np.asarray(pixel_nm, dtype=float)
    if (center.shape != (2,) or ends.shape != (2, 2) or corners.shape != (4, 2)
            or pickup.shape != (2,) or spacing.shape != (2,) or np.any(spacing <= 0)
            or not all(np.isfinite(a).all() for a in (center, ends, corners, pickup, spacing))
            or before.shape != after.shape or before.shape != before_valid.shape or after.shape != after_valid.shape):
        return None
    vector = ends[1] - ends[0]
    length = float(np.linalg.norm(vector))
    if length < 12:
        return None
    axis = vector / length
    normal = np.array((-axis[1], axis[0]))
    width = 2*float(np.max(np.abs((corners-center) @ normal)))
    pickup_u = float(2*(pickup-center) @ axis / length)
    if width < 5 or length < 1.35*width or abs(pickup_u) > 1 or abs((pickup-center) @ normal) > .15*width:
        return None
    # Sample the whole molecule, including both ends, its shaft and both flanks.
    axial = np.linspace(-1, 1, 21)
    cross = np.linspace(-1.45, 1.45, 15)
    local = axial[None, :, None]*(length/2)*axis + cross[:, None, None]*(width/2)*normal
    if np.any(_sample(before_valid.astype(np.float32), center+local) < .9999):
        return None
    reference = _sample(before, center+local)
    original_relief, original_bilateral = _relief(reference)
    if (np.min(original_relief) < .12 or np.median(original_bilateral) < .12
            or not np.isfinite(reference).all()):
        return None

    # Search slightly beyond the accepted range, so a bridge displaced farther
    # away cannot be accepted just because the best pose landed on a search edge.
    radius = min(14, math.ceil(.32*length))
    dx, dy = np.meshgrid(np.arange(-radius, radius+1), np.arange(-radius, radius+1))
    offsets = np.column_stack((dx.ravel(), dy.ravel()))
    angles = np.arange(-32, 33, 4)
    theta = np.radians(angles)
    transforms = np.array([((c, -s), (s, c)) for c, s in zip(np.cos(theta), np.sin(theta))])
    valid = after_valid.astype(np.float32)
    scores, sectors = [], []
    for transform in transforms:
        points = center + offsets[:, None, None] + local @ transform.T
        current = _sample(after, points)
        valid_pose = (_sample(valid, points) >= .9999).all(axis=(1, 2))
        correlations = np.stack([_section_correlation(reference[:, i:i+7], current[:, :, i:i+7])
                                 for i in (0, 7, 14)], axis=-1)
        score = .5*(correlations.mean(axis=1) + correlations.min(axis=1))
        scores.append(np.where(valid_pose & np.isfinite(score), score, -np.inf))
        sectors.append(correlations)
    scores = np.asarray(scores)
    i, j = np.unravel_index(np.argmax(scores), scores.shape)
    score = scores[i, j]
    delta, rotation = offsets[j], transforms[i]
    if (score < .93 or min(sectors[i][j]) < .90 or abs(angles[i]) > 24
            or np.linalg.norm(delta) > min(.24*length, radius-1)):
        return None
    tracked_point = center + delta + rotation @ (pickup-center)
    # Similar scores on a different branch or with a materially different pickup
    # leave the identity unresolved. Local one-pixel fitting noise is expected.
    ai, aj = np.nonzero(scores >= score-.003)
    pickups = center + offsets[aj] + transforms[ai] @ (pickup-center)
    spread = float(np.linalg.norm((pickups-tracked_point)*spacing, axis=1).max())
    if spread > min(.16, .14*length*np.min(spacing)) or np.any(np.abs(angles[ai]-angles[i]) > 12):
        return None
    # The profile lattice need not pass through the exact requested subpixel point.
    x, y = np.meshgrid([-1., 0., 1.], [-1., 0., 1.])
    neighborhood = np.stack((x, y), axis=-1)
    if (np.any(_sample(before_valid.astype(np.float32), pickup+neighborhood) < .9999)
            or np.any(_sample(valid, tracked_point+neighborhood) < .9999)):
        return None

    matched = _sample(after, center + delta + local @ rotation.T)
    relief, bilateral = _relief(matched)
    ratios = relief / original_relief
    # Even a well-correlated outline can enclose an empty shaft or a damaged
    # end. Require measured contrast along the entire ridge and around the
    # actual pickup. Compare raw relief before/after in the same height units.
    near = np.abs(axial-pickup_u) <= .17
    if (np.min(relief) < .12 or np.min(ratios) < .65 or np.median(bilateral) < .12
            or np.median(ratios[near]) < .70):
        return None
    # Validate both end transitions beyond the fitted interval. A truncated rod
    # can match its intact middle by sliding the template along the long axis.
    end_u = np.r_[np.linspace(-1.25, -.60, 9), np.linspace(.60, 1.25, 9)]
    local_caps = end_u[None, :, None]*(length/2)*axis + cross[:, None, None]*(width/2)*normal
    pre_caps = center + local_caps
    post_caps = center + delta + local_caps @ rotation.T
    if (np.any(_sample(before_valid.astype(np.float32), pre_caps) < .9999)
            or np.any(_sample(valid, post_caps) < .9999)):
        return None
    pre_z, post_z = _sample(before, pre_caps), _sample(after, post_caps)
    caps = [slice(0, 9), slice(9, 18)]
    cap_correlations = [float(_section_correlation(pre_z[:, s], post_z[:, s])) for s in caps]
    # Learn a common photometric adjustment only on the fitted interval; test
    # the independently sampled end transitions in original relief units.
    slope = np.sum((reference-reference.mean())*(matched-matched.mean())) / np.sum((reference-reference.mean())**2)
    end_error = post_z - (matched.mean() + slope*(pre_z-reference.mean()))
    cap_errors = [float(np.percentile(np.abs(end_error[4:11, s]), 95) / np.median(original_relief)) for s in caps]
    if (not np.isfinite(cap_correlations + cap_errors).all() or min(cap_correlations) < .90
            or max(cap_errors) > .30 or not .55 <= slope <= 1.65):
        return None
    return {
        "method": "registered-bridge-rigid-profile-v1", "coordinate_frame": "registered_before_px",
        "aligned_corners_px": (center + delta + (corners-center) @ rotation.T).tolist(),
        "tracked_pickup_px": tracked_point.tolist(), "local_shift_px": delta.tolist(),
        "rotation_deg": float(angles[i]), "section_correlations": sectors[i][j].tolist(),
        "score": float(score), "min_relief_ratio": float(ratios.min()),
        "pickup_relief_ratio": float(np.median(ratios[near])),
        "median_bilateral_relief": float(np.median(bilateral)), "pickup_spread_nm": spread,
        "end_correlations": cap_correlations, "end_error_relative_to_relief": cap_errors,
    }
