"""Test whether a gain at the edge of a vacancy follows a pre-existing molecular bridge."""

from itertools import product
from types import SimpleNamespace

import cv2
import numpy as np


class _Rod:
    def __init__(self, molecule, shift):
        self.center = np.asarray(molecule.center) - shift
        self.ends = np.asarray(molecule.ends) - shift
        vector = self.ends[1] - self.ends[0]
        self.length = float(np.linalg.norm(vector))
        self.axis = vector / max(self.length, 1e-9)
        self.normal = np.array((-self.axis[1], self.axis[0]))
        self.width = 2 * float(np.max(np.abs((np.asarray(molecule.corners) - shift - self.center) @ self.normal)))
        self.basis = np.stack((self.axis, self.normal))
        self.radii = np.array((self.length, self.width)) / 2
        self.usable = self.width >= 4 and self.length >= max(8, 1.45*self.width)

    def uv(self, points):
        return ((points - self.center) @ self.basis.T) / np.maximum(self.radii, 1e-9)

    def xy(self, uv):
        return self.center + (uv * self.radii) @ self.basis


def _anchor(old, new):
    # Count stationary matches too. These compete for the identity of a proposed rotating pair.
    if not (old.usable and new.usable and .75 <= new.length/old.length <= 1.33
            and .65 <= new.width/old.width <= 1.54):
        return None
    length = min(old.length, new.length)
    center_error = float(np.linalg.norm(old.center - new.center))
    if center_error > .55*length:
        return None
    if center_error <= .16*length:
        return "center", center_error
    end_error = float(np.min(np.linalg.norm(old.ends[:, None] - new.ends, axis=2)))
    if end_error <= .17*length:
        return "end", end_error
    return None


def _sample(image, points):
    # OpenCV limits either remap dimension to fewer than 32767 elements.
    xy = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 1, 2)
    samples = [cv2.remap(image, xy[i:i+30000], None, cv2.INTER_LINEAR) for i in range(0, len(xy), 30000)]
    return np.concatenate(samples).reshape(points.shape[:-1])


def _profile(image, valid, rod, target):
    """Confirm a longitudinal ridge with measured flanks, mostly outside the target."""
    along = np.linspace(-.8, .8, 13)
    across = np.array((-1.5, -1.25, -.3, 0, .3, 1.25, 1.5))
    points = rod.xy(np.stack(np.meshgrid(along, across), axis=-1))
    usable = (_sample(valid, points) >= .9999).all(axis=0)
    usable &= (np.abs(target.uv(points[3])) > 1).any(axis=-1)
    if usable.sum() < 8 or np.ptp(along[usable]) < .9:
        return None
    heights = _sample(image, points)
    shaft = np.median(heights[2:5], axis=0)
    flank = np.minimum(heights[:2].mean(axis=0), heights[-2:].mean(axis=0))
    relief = (shaft - flank)[usable]
    contrast = float(np.median(relief))
    relief_both = (shaft - np.maximum(heights[:2].mean(axis=0), heights[-2:].mean(axis=0)))[usable]
    if (contrast < .15 or np.count_nonzero(relief >= max(.10, .45*contrast)) < .80*len(relief)
            or np.median(relief_both) < .25*contrast):
        return None
    return float(np.median(shaft[usable])), contrast


def _swept_change(before, after, valid, old, new, target, profiles, gain_points):
    """Require reciprocating loss and gain along the same bridge outside the manipulated box."""
    low = np.maximum(0, np.floor(np.minimum(old.ends.min(axis=0)-old.width,
                                            new.ends.min(axis=0)-new.width)).astype(int))
    high = np.minimum(before.shape[::-1], 1+np.ceil(np.maximum(old.ends.max(axis=0)+old.width,
                                                               new.ends.max(axis=0)+new.width)).astype(int))
    xx, yy = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
    points = np.stack((xx, yy), axis=-1)
    outside = (np.abs(target.uv(points)) > 1).any(axis=-1)
    old_uv, new_uv = old.uv(points), new.uv(points)
    (old_level, old_contrast), (new_level, new_contrast) = profiles
    delta = (after[yy, xx]-new_level)/new_contrast - (before[yy, xx]-old_level)/old_contrast
    counts = []
    for own, other, sign in ((old_uv, new_uv, -1), (new_uv, old_uv, 1)):
        # Compare non-overlapping shafts, omitting the shared pivot and old target.
        stripe = ((np.abs(own[..., 0]) <= .85) & (np.abs(own[..., 1]) <= .55)
                  & ((np.abs(other[..., 0]) > 1) | (np.abs(other[..., 1]) >= .85)) & outside)
        region = stripe & valid[yy, xx]
        support = region & (sign*delta >= .25)
        axial_positions = own[..., 0][support]
        if (region.sum() < max(6, .80*stripe.sum()) or support.sum() < .60*region.sum()
                or axial_positions.size < 6 or np.ptp(axial_positions) < .30):
            return None
        counts.append(int(support.sum()))
    # The new bright tip must be physically connected on the measured post image to a
    # substantial length of the exterior shaft. A detached spot inside the same OBB fails.
    post_ridge = (np.abs(new_uv) <= 1.35).all(axis=-1) & valid[yy, xx]
    post_ridge &= after[yy, xx] >= new_level-.82*new_contrast
    _, labels = cv2.connectedComponents(post_ridge.astype(np.uint8), connectivity=8)
    gx, gy = (gain_points-low).T
    if np.any((gx < 0) | (gy < 0) | (gx >= labels.shape[1]) | (gy >= labels.shape[0])):
        return None
    population = np.bincount(labels[gy, gx])
    if len(population) < 2:
        return None
    ridge_id = 1 + int(np.argmax(population[1:]))
    detached = len(gain_points) - int(population[ridge_id])
    exterior = (labels == ridge_id) & outside & (np.abs(new_uv) <= (.80, .35)).all(axis=-1)
    if detached >= max(1, min(6, .05*len(gain_points))) or not exterior.any() or np.ptp(new_uv[..., 0][exterior]) < .9:
        return None
    return counts, detached


def _fit_missing_source(before, after, valid, new, target, points):
    """Recover a missed pre-frame ridge using a bounded center/endpoint-pivot search."""
    measured = valid.astype(np.float32)
    new_profile = _profile(after, measured, new, target)
    if new_profile is None:
        return None
    local = np.stack(np.meshgrid(np.linspace(-.8, .8, 13),
                                 [-1.5, -1.25, -.3, 0, .3, 1.25, 1.5]), axis=-1)
    post_points = new.xy(local)
    post_samples = _sample(after, post_points)
    post_columns = (_sample(measured, post_points) >= .9999).all(axis=0)
    post_columns &= (np.abs(target.uv(post_points[3])) > 1).any(axis=-1)
    gain_uv = new.uv(points)
    budget = max(1, min(6, .05*len(points)))
    candidates = []
    offsets = (-.18*new.width, 0., .18*new.width)
    angles = np.deg2rad(np.arange(0, 360, 5))
    pivots = [(new.center, 0.), *((end, .5) for end in new.ends)]
    for (pivot, center_offset), scale, dx, dy, theta in product(pivots, (.85, 1., 1.15), offsets, offsets, angles):
        length = new.length*scale
        start = pivot + (dx, dy)
        axis = np.array([np.cos(theta), np.sin(theta)])
        normal = np.array([-axis[1], axis[0]])
        center = start + center_offset*length*axis
        corners = np.array([center+u*.5*length*axis+v*.5*new.width*normal
                            for u, v in ((-1,-1), (1,-1), (1,1), (-1,1))])
        old = _Rod(SimpleNamespace(center=center, ends=[center-.5*length*axis, center+.5*length*axis],
                                   corners=corners), np.zeros(2))
        if _anchor(old, new) is None:
            continue
        sign = 1 if old.axis @ new.axis >= 0 else -1
        source = old.xy(sign*gain_uv)
        core = int(np.count_nonzero((np.abs(target.uv(source)) <= (.65, .55)).all(axis=1)))
        if core >= budget:
            continue
        old_points = old.xy(sign*local)
        columns = post_columns & (_sample(measured, old_points) >= .9999).all(axis=0)
        columns &= (np.abs(target.uv(old_points[3])) > 1).any(axis=-1)
        indices = np.flatnonzero(columns)
        if len(indices) < 8:
            continue
        old_samples = _sample(before, old_points)
        # Alternate longitudinal sections are held out from pose selection.
        scores = [float(np.corrcoef(old_samples[:, ix].ravel(),
                                    post_samples[:, ix].ravel())[0, 1])
                  for ix in (indices[::2], indices[1::2])]
        if not np.isfinite(scores).all() or scores[0] < .90:
            continue
        old_profile = _profile(before, measured, old, target)
        if old_profile is None:
            continue
        sweep = _swept_change(before, after, valid, old, new, target,
                              (old_profile, new_profile), points)
        if sweep is None or core+sweep[1] >= budget:
            continue
        candidates.append((scores, old, core, scale))
    if not candidates:
        return None
    candidates.sort(key=lambda item: -item[0][0])
    scores, best, core, scale = candidates[0]
    if scores[1] < .90:
        return None
    close = [item[1] for item in candidates if item[0][0] >= scores[0]-.02]
    spread = max(float(np.linalg.norm(old.center-best.center)) for old in close)
    angle_spread = max(float(np.degrees(np.arccos(np.clip(abs(old.axis @ best.axis), 0, 1))))
                       for old in close)
    if spread > .20*best.length or angle_spread > 15:
        return None
    return best, {"method": "pivot-z-ridge-v1", "discovery_ncc": scores[0],
                  "validation_ncc": scores[1], "candidate_count": len(candidates),
                  "center_spread_px": spread, "angle_spread_deg": angle_spread,
                  "length_scale": scale, "target_core_source_px": core,
                  "corners_px": best.xy(np.array([[-1,-1], [1,-1], [1,1], [-1,1]])).tolist()}


def explain_neighbor_gain(before, after, valid, before_molecules, after_molecules, shift,
                          target, excluded_targets, gain, origin, margin):
    """Attribute one complete significant gain component; ambiguity returns no attribution.

    Images and gain coordinates (translated by origin) are registered to the pre frame.
    The detector's post-frame boxes still include the measured before-to-after translation.
    """
    if not before_molecules or not after_molecules:
        return None
    gy, gx = np.nonzero(gain)
    if not len(gy):
        return None
    points = np.column_stack((gx, gy)) + np.asarray(origin)
    zero = np.zeros(2)
    site = _Rod(target, zero)
    if not site.usable or len(gy) > .40*site.length*site.width:
        return None
    u, v = np.abs(site.uv(points)).T
    overlap = int(np.count_nonzero((u <= 1) & (v <= 1)))
    if overlap > .12*site.length*site.width or np.any((u <= .65) & (v <= .55)):
        return None
    olds = [_Rod(obj, zero) for obj in before_molecules]
    news = [_Rod(obj, shift) for obj in after_molecules]
    excluded = [site, *(_Rod(obj, zero) for obj in excluded_targets)]
    destinations = []
    for j, new in enumerate(news):
        if not new.usable or margin > .25*new.width:
            continue
        absolute = np.abs(new.uv(points))
        # The whole connected component must lie along the new bridge, with most pixels
        # inside its detected box. Allow its measured, rounded end to extend past the OBB.
        if (np.any(absolute > (1.30, 1.32)) or np.mean((absolute <= 1).all(axis=1)) < .70
                or np.max(np.abs(site.uv(new.center))) <= 1):
            continue
        destinations.append(j)
    if len(destinations) != 1:
        return None
    j = destinations[0]
    new = news[j]
    matches = [(i, _anchor(old, new)) for i, old in enumerate(olds)]
    matches = [(i, anchor) for i, anchor in matches if anchor is not None]
    source_fit = {}
    if len(matches) > 1:
        return None
    if matches:
        i, (anchor, anchor_error) = matches[0]
        old = olds[i]
    else:
        fitted = _fit_missing_source(before, after, valid, new, site, points)
        if fitted is None:
            return None
        old, source_fit = fitted
        i = None
        anchor, anchor_error = _anchor(old, new)
    if (any(np.linalg.norm(old.center - other.center) < .22*old.length
            or _anchor(other, new) is not None for other in excluded)
            or any(k != j and _anchor(old, other) is not None for k, other in enumerate(news))):
        return None
    cosine = float(np.clip(old.axis @ new.axis, -1, 1))
    angle = float(np.degrees(np.arccos(abs(cosine))))
    if angle < 10 or np.sin(np.radians(angle))*min(old.length, new.length) < 2*margin:
        return None
    sign = 1 if cosine >= 0 else -1
    measured = valid.astype(np.float32)
    old_profile = _profile(before, measured, old, site)
    new_profile = _profile(after, measured, new, site)
    if old_profile is None or new_profile is None:
        return None
    sweep = _swept_change(before, after, valid, old, new, site, (old_profile, new_profile), points)
    if sweep is None:
        return None
    # Inverse-map the observed gain onto the original ridge. A bright addition extending
    # beyond what the original height profile could supply remains unexplained.
    source = old.xy(sign*new.uv(points))
    if np.any(_sample(measured, source) < .9999) or not valid[points[:, 1], points[:, 0]].all():
        return None
    predicted = (_sample(before, source)-old_profile[0])/old_profile[1]
    observed = (after[points[:, 1], points[:, 0]]-new_profile[0])/new_profile[1]
    counts, detached = sweep
    unsupported = (observed-predicted > .42) | (predicted < -1)
    if (detached + np.count_nonzero(unsupported) + source_fit.get("target_core_source_px", 0)
            >= max(1, min(6, .05*len(points)))
            or np.median(np.abs(observed-predicted)) > .35):
        return None
    return {
        "before_index": i, "after_index": j, "before_center_px": old.center.tolist(),
        "after_center_px": np.asarray(after_molecules[j].center, dtype=float).tolist(),
        "aligned_after_center_px": new.center.tolist(),
        "angle_deg": angle, "anchor": anchor, "anchor_error_px": anchor_error,
        "gain_area_px": len(gy), "target_overlap_px": overlap, "target_core_overlap_px": 0,
        "source_loss_px": counts[0], "destination_gain_px": counts[1],
        "before_ridge_contrast": old_profile[1], "after_ridge_contrast": new_profile[1],
        "unsupported_gain_px": int(unsupported.sum()), "detached_gain_px": detached,
        "before_source": "z_ridge_fit" if source_fit else "detector", "before_ridge_fit": source_fit,
    }
