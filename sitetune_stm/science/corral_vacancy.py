"""Check whether a molecular bridge has dropped in a same-site Z profile."""

import math

import cv2
import numpy as np

from sitetune_stm.domain.scan import ANALYSIS_CHANNEL
from sitetune_stm.domain.workpoint import compare_imaging_workpoints
from sitetune_stm.science.corral_neighbor import explain_neighbor_gain
from sitetune_stm.science.corral_registration import register_corral_translation
from sitetune_stm.science.corral_tracking import track_retained_bridge
from sitetune_stm.science.corral_scan_center import corral_frames_compatible
from sitetune_stm.science.leveling import subtract_plane
from sitetune_stm.science.scan_stability import scanline_artifact_mask


def _frame(scan):
    raw = scan.channels.get(ANALYSIS_CHANNEL)
    if raw is None or min(raw.shape) < 16:
        return None
    finite = np.isfinite(raw)
    if finite.mean() < .80:
        return None
    image = subtract_plane(raw)
    image[~finite] = np.median(image[finite])
    valid = finite & ~scanline_artifact_mask(image, finite)
    if valid.mean() < .80:
        return None
    low, high = np.percentile(image[valid], (1, 99))
    if high <= low:
        return None
    span = float(high-low)
    image = ((image-low)/span).astype(np.float32)
    weights = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), .8)
    smoothed = cv2.GaussianBlur(np.where(valid, image, np.float32(0)), (0, 0), .8)
    np.divide(smoothed, weights, out=smoothed, where=weights > 0)
    return smoothed, valid, span


def _longest_run(mask):
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
    return int(np.max(ends-starts+1, initial=0))


def observed_ridge_at_pickup(scan, point, corners):
    """Check the actual detector-derived retry point on the measured post-frame Z."""
    frame = _frame(scan)
    if frame is None:
        return False
    image, valid, _ = frame
    quad = np.asarray(corners)
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    axis = edges[lengths.argmax()] / lengths.max()
    normal = np.array((-axis[1], axis[0]))
    pickup = np.array((point.u, point.v))
    # Sample both flanks at the same longitudinal position as the command point.
    ridge = quad.mean(axis=0) + axis * ((pickup-quad.mean(axis=0)) @ axis)
    width = lengths.min()
    centers = np.stack([pickup, ridge, ridge-.65*width*normal, ridge+.65*width*normal])
    offsets = np.stack(np.meshgrid([-1., 0., 1.], [-1., 0., 1.]), axis=-1).reshape(9, 2)
    coordinates = (centers[:, None] + offsets).astype(np.float32)
    if np.any(cv2.remap(valid.astype(np.float32), coordinates, None, cv2.INTER_LINEAR) < .9999):
        return False
    z = np.median(cv2.remap(image, coordinates, None, cv2.INTER_LINEAR), axis=1)
    background = float(np.mean(z[2:]))
    return z[0]-background >= max(.12, .65*(z[1]-background))


class CorralVacancy:
    """Compare a narrow height profile along the original molecular axis."""

    METHOD = "axial-z-vacancy-registered-v5"

    def __init__(self, before, after, tolerance_px=5., *, detect=None, registration=None):
        self.reason = ""
        self.registration = None
        self._scans = (before, after)
        self._detect = detect
        self._detections = {}
        self._registration_hint = registration
        workpoint = compare_imaging_workpoints(before.workpoint, after.workpoint)
        self.workpoint_status = workpoint["status"]
        if not corral_frames_compatible(before, after):
            self.reason = "Scan fields or sampling differ"
            return
        if self.workpoint_status in {"mismatch", "feedback_inactive"}:
            self.reason = "Imaging setpoints or feedback differ between scans"
            return
        tolerance_px = float(tolerance_px)
        if not math.isfinite(tolerance_px) or tolerance_px < 0:
            raise ValueError("Vacancy drift limit must be finite and nonnegative")
        first, second = _frame(before), _frame(after)
        if first is None or second is None:
            self.reason = "Insufficient valid Z data or height contrast"
            return
        self.before, self.before_valid, self.before_span = first
        self.after, self.after_valid, self.after_span = second
        cfg = before.config
        self.pixel_nm = np.array([cfg.size_x_nm/(cfg.pixels_x-1), cfg.size_y_nm/(cfg.pixels_y-1)])

    def molecules(self, frame):
        """Cache original-coordinate detections for the local and final checks."""
        if frame not in self._detections:
            self._detections[frame] = tuple(self._detect(self._scans[frame])) if self._detect else ()
        return self._detections[frame]

    def register(self, targets, *, occupancy_outline=None):
        """Fit the background once for this pair and sample the post image on the pre grid."""
        if self.reason or self.registration is not None:
            return
        excluded = np.zeros(self.before.shape, dtype=np.uint8)
        self._targets = tuple(targets)
        for target in self._targets:
            quad = np.asarray(target.corners, dtype=float)
            if quad.shape != (4, 2) or not np.isfinite(quad).all():
                self.reason = "Invalid target coordinates"
                return
            center = quad.mean(axis=0)
            # Omit the bridge and its immediate surroundings from the registration evidence.
            quad = center + 1.6 * (quad - center)
            cv2.fillConvexPoly(excluded, np.rint(quad).astype(np.int32), 1)
        if occupancy_outline is not None:
            # Several rods may already have been removed from the same ring.
            cv2.fillPoly(excluded, [np.rint(occupancy_outline).astype(np.int32)], 1)
        if self._registration_hint is not None:
            hint = self._registration_hint
            shift = np.asarray(hint.get("shift_px"), dtype=float)
            if (not hint.get("verified") or hint.get("reference_scan_id") != self._scans[0].id
                    or hint.get("current_scan_id") != self._scans[1].id or shift.shape != (2,)
                    or not np.isfinite(shift).all() or hint.get("boundary_total", 0) < 3
                    or hint.get("boundary_confirmed", 0) < math.ceil(.8*hint["boundary_total"])):
                raise ValueError("Corral registration does not belong to this scan pair")
            self.registration = dict(hint)
        else:
            self.registration = register_corral_translation(
                self.before, self.after, before_valid=self.before_valid,
                after_valid=self.after_valid, excluded_before=excluded.astype(bool),
                region_outline=occupancy_outline)
        if not self.registration["verified"]:
            self.reason = self.registration["reason"]
            return
        dx, dy = self.registration["shift_px"]
        # For pre(x,y), read post(x+dx,y+dy). Require every interpolation contributor to be valid.
        matrix = np.float64([[1, 0, dx], [0, 1, dy]])
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        size = (self.before.shape[1], self.before.shape[0])
        self.after = cv2.warpAffine(self.after, matrix, size, flags=flags)
        coverage = cv2.warpAffine(self.after_valid.astype(np.float32), matrix, size, flags=flags)
        self.after_valid = coverage >= .9999

    def _result(self, decision, reason, **evidence):
        return {"decision": decision, "reason": reason, "method": self.METHOD,
                "workpoint_status": self.workpoint_status, "registration": self.registration, **evidence}

    def check(self, molecule, point=None, *, track_present=False, occupancy_outline=None):
        self.register((molecule,), occupancy_outline=occupancy_outline)
        if self.reason:
            return self._result("uncertain", self.reason)
        center = np.asarray(molecule.center, dtype=float)
        ends = np.asarray(molecule.ends, dtype=float)
        corners = np.asarray(molecule.corners, dtype=float)
        pickup = center if point is None else np.array((point.u, point.v), dtype=float)
        if not all(np.isfinite(p).all() for p in (center, ends, corners, pickup)):
            return self._result("uncertain", "Invalid target coordinates")
        shift = np.asarray(self.registration["shift_px"])
        height, width = self.before.shape
        limits = np.array([width-1, height-1])
        corners_after = corners + shift
        if not all(np.all((quad >= 0) & (quad <= limits)) for quad in (corners, corners_after)):
            return self._result("uncertain", "Target partly outside the aligned overlap")
        axis = ends[1] - ends[0]
        half_length = float(np.linalg.norm(axis)/2)
        if half_length < 4:
            return self._result("uncertain", "Target midsection too short")
        axis /= 2 * half_length
        normal = np.array((-axis[1], axis[0]))
        half_width = float(np.max(np.abs((corners-center) @ normal)))
        if half_width < 2:
            return self._result("uncertain", "Target midsection too narrow")
        # The profile follows the picked axis through the actual probe position.
        # Shared ends lie out of the measured middle, even for an end pickup.
        axial_offset = float((pickup-center) @ axis)
        cross_offset = float((pickup-center) @ normal)
        if abs(cross_offset) > half_width:
            return self._result("uncertain", "Pickup site off the long axis")
        center = center + cross_offset*normal
        # Only the residual registration error matters at the matched site.
        margin = math.ceil(self.registration["uncertainty_px"])
        if margin > .4 * half_length:
            return self._result("uncertain", "Registration error too large relative to molecular length")
        radius = math.ceil(math.hypot(1.55*half_length, 2.15*half_width) + margin)
        cx, cy = center
        x0, x1 = max(0, math.floor(cx)-radius), min(width, math.ceil(cx)+radius+1)
        y0, y1 = max(0, math.floor(cy)-radius), min(height, math.ceil(cy)+radius+1)
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            return self._result("uncertain", "Target outside the rescan")
        yy, xx = np.ogrid[y0:y1, x0:x1]
        u = ((xx-cx)*axis[0] + (yy-cy)*axis[1])/half_length
        v = ((xx-cx)*normal[0] + (yy-cy)*normal[1])/half_width
        crop = np.s_[y0:y1, x0:x1]
        sides = (np.abs(u) <= .60) & (np.abs(v) >= 1.15) & (np.abs(v) <= 2.15)
        before, after = self.before[crop], self.after[crop]
        first_valid, second_valid = self.before_valid[crop], self.after_valid[crop]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*margin+1, 2*margin+1))
        valid = first_valid & second_valid
        safe = cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        if min(np.count_nonzero(sides & valid & (v > 0)), np.count_nonzero(sides & valid & (v < 0))) < 8:
            return self._result("uncertain", "Bad lines or invalid pixels at the target or nearby background")

        # Compare bridge height against the two flanking pores, independently
        # in each frame so a uniform height offset does not look like loss.
        background_before = float(np.percentile(before[sides & valid], 30))
        background_after = float(np.percentile(after[sides & valid], 30))
        old = before - background_before
        new = (after - background_after) * (self.after_span/self.before_span)
        upper_after = cv2.dilate(new, kernel)

        scale_nm = float(np.linalg.norm(axis*self.pixel_nm))
        end_check_radius = max(1., .15 / scale_nm)
        pickup_near_molecule = abs(axial_offset) <= half_length + end_check_radius
        middle_radius = .58 * half_length
        start, end = -middle_radius, middle_radius
        if pickup_near_molecule:
            start = min(start, axial_offset-end_check_radius)
            end = max(end, axial_offset+end_check_radius)
        along = np.linspace(start, end, max(9, round(end-start)+1))
        middle = np.abs(along) <= middle_radius
        pickup_near = np.abs(along-axial_offset) <= end_check_radius
        across = np.linspace(-.40*half_width, .40*half_width, max(3, round(.8*half_width)+1))
        coords = along[None, :, None]*axis + across[:, None, None]*normal + center - (x0, y0)
        mx, my = coords.astype(np.float32).transpose(2, 0, 1)

        def sample(image):
            return cv2.remap(image, mx, my, cv2.INTER_LINEAR)

        measured = (sample(safe.astype(np.float32)) >= .999).all(axis=0)
        if measured[middle].mean() < .85:
            return self._result("uncertain", "Too few valid profiles across the target")
        previous = np.median(sample(old), axis=0)
        current = np.median(sample(new), axis=0)
        upper = np.median(sample(upper_after), axis=0)
        contrast = float(np.percentile(previous[middle & measured], 75))
        if contrast < .15:
            return self._result("uncertain", "Target not clearly above background before pickup")
        bright = middle & measured & (previous >= .60*contrast)
        kept = bright & (upper >= .65*previous)
        dropped = bright & (upper <= .38*contrast) & (previous - upper >= .45*contrast)
        run = _longest_run(dropped)
        step_nm = float(along[1]-along[0]) * scale_nm
        evidence = {
            "target_center_px": center.tolist(), "pickup_px": pickup.tolist(),
            "target_corners_after_px": corners_after.tolist(),
            "drift_margin_px": margin, "retained_fraction": float(kept.sum()/bright.sum()),
            "drop_length_nm": run * step_nm,
            "distance_nm": ((along-axial_offset)*scale_nm).tolist(),
            "relative_z_before": [float(z*self.before_span) if valid else None for z, valid in zip(previous, measured)],
            "relative_z_after": [float(z*self.before_span) if valid else None for z, valid in zip(current, measured)],
        }
        retained = kept.sum() >= .85*bright.sum()
        present = retained
        if retained and point is not None:
            if not pickup_near_molecule or not pickup_near.any() or measured[pickup_near].mean() < .85:
                return self._result("uncertain", "Midsection visible. Check the pickup site.", **evidence)
            lost_end = measured & pickup_near & (previous-current >= .45*contrast)
            present = _longest_run(lost_end)*step_nm < .10
        if present and not track_present:
            return self._result("present", "Molecular midsection still visible at the original site", **evidence)
        if run < .65*middle.sum():
            # The shaft may have shifted away from the original pickup. A fitted ridge is
            # only a candidate until another stable scan and current-frame detection agree.
            if (point is not None and self.workpoint_status == "matched" and run == 0
                    and kept.sum() >= .50*bright.sum() and pickup_near_molecule
                    and pickup_near.any() and measured[pickup_near].all()):
                tracked = track_retained_bridge(
                    self.before, self.after * (self.after_span/self.before_span),
                    self.before_valid, self.after_valid, molecule, pickup, self.pixel_nm)
                if tracked is not None:
                    tracked["post_corners_px"] = (np.asarray(tracked["aligned_corners_px"]) + shift).tolist()
                    tracked["post_pickup_px"] = (np.asarray(tracked["tracked_pickup_px"]) + shift).tolist()
                    return self._result("uncertain", "Ridge shifted away from the original site. Verify the molecule and selected end.",
                                        retained_bridge=tracked, **evidence)
            reason = "Midsection visible. Check the pickup site." if retained else "Height drop too short along the midsection"
            return self._result("uncertain", reason, **evidence)

        # Resolved new height near the former bridge can be redeposited or
        # displaced material. Do not equate an empty original site with removal.
        nearby = (np.abs(u) <= 1.55) & (np.abs(v) <= 2.15) & safe
        gain = nearby & (new - cv2.dilate(old, kernel) >= max(.35*contrast, .12))
        if occupancy_outline is not None:
            # Both images are now on the pre-scan grid. A brightening outside
            # the protected wall cannot fill a vacancy in its interior.
            interior = np.zeros(gain.shape, dtype=np.uint8)
            polygon = np.asarray(occupancy_outline) - (x0, y0)
            cv2.fillPoly(interior, [np.rint(polygon).astype(np.int32)], 1)
            gain &= interior.astype(bool)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(gain.astype(np.uint8), connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        threshold = max(6, math.ceil(.18 * int(middle.sum()) * len(across)))
        significant = np.flatnonzero(areas >= threshold)
        evidence.update(nearby_gain_px=int(np.max(areas, initial=0)), nearby_gain_threshold_px=threshold)
        rotations = []
        if significant.size:
            before_molecules = self.molecules(0)
            after_molecules = self.molecules(1)
            valid_full = self.before_valid & self.after_valid
            for index in significant:
                rotation = None
                if before_molecules and after_molecules:
                    rotation = explain_neighbor_gain(
                        self.before, self.after, valid_full, before_molecules, after_molecules,
                        shift, molecule, self._targets, labels == index + 1, (x0, y0), margin,
                    )
                if rotation is None:
                    evidence.update(neighbor_rotations=rotations, unexplained_gain_px=int(areas[index]))
                    return self._result("paused", "Site darkened. New bright structure cannot be attributed to neighbor rotation. Review required.", **evidence)
                rotations.append(rotation)
            evidence["neighbor_rotations"] = rotations
        neighborhood_area = (2*1.55*half_length) * (2*2.15*half_width)
        if np.count_nonzero(nearby) < .85 * neighborhood_area:
            return self._result("uncertain", "Site darkened. Too little shared neighborhood to verify.", **evidence)
        if rotations:
            return self._result("removed", "Midsection at background height. Brightening matches neighbor rotation. Site vacant.", **evidence)
        return self._result("removed", "Axial height fell to background over a continuous interval. Site vacant.", **evidence)
