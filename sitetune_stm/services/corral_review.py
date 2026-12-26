"""Verify a corral against the last accepted image. This code never moves the tip."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.science.corral import region_pickup
from sitetune_stm.science.corral_region import CorralRegionUnresolved
from sitetune_stm.science.corral_scan_center import expected_corral_offset, recentered_corral_config
from sitetune_stm.science.corral_sites import (
    SAME_POSE_FRACTION, RegionSite, same_pose, shift_molecule, visible_region_sites,
)

if TYPE_CHECKING:
    from sitetune_stm.services.corral import _CorralRun


def offset_from(reference, current):
    """Translation in image pixels, anchored on the first boundary vertex."""
    return tuple(float(b - a) for a, b in zip(reference[0], current[0], strict=True))


class CorralReview:
    """Hold one pre-action reference across rescans, any cleaning and a possible recenter."""

    def __init__(self, run: _CorralRun, stage, previous, prior_view, pickup):
        self.run = run
        self.stage = stage
        self.previous = previous
        self.prior_area = prior_view[0]
        self.pickup = pickup
        self.geometry = run.service.geometry
        self.tolerance_px = run.service.scan_settings.tolerance_px
        self.record = run.record
        self.sites = tuple(run.seen_sites)
        shift = offset_from(run.outline, self.prior_area)
        self.boundary = tuple(shift_molecule(obj, shift) for obj in run.boundary)
        self.references = [previous]
        self.locator = None
        self.expected_offset = None
        self.recenter_request = None
        self.adopted = None
        self.next_sites = []
        self.reason = "No reliable corral rescan"

    def after_cleaning(self):
        # Cleaning breaks the evidence for deepening a pickup or predicting residual drift.
        self.pickup = self.expected_offset = self.locator = None
        self.reason = "No reliable corral rescan"

    def after_recenter(self, locator, expected_offset):
        self.locator = locator
        self.references.append(locator)
        self.expected_offset = expected_offset
        self.pickup = self.recenter_request = None
        self.reason = "No reliable corral rescan"

    def _request_recenter(self, frame, area, *, clipped=False):
        corrected, delta = recentered_corral_config(frame.config, area, self.run.outline, self.run.overview.config)
        residual = expected_corral_offset(frame.config, corrected, delta)
        if not clipped and math.dist(residual, delta) <= self.run.recenter_tolerance:
            return False
        self.recenter_request = corrected, delta, residual
        frame.preparation["corral_recenter"] = {
            "stage": "localization_only", "control_adopted": False, "offset_px": delta,
            "expected_offset_px": residual, "next_center_m": [corrected.center_x, corrected.center_y]}
        return True

    def _unresolved(self, frame, error):
        self.reason = str(error)
        evidence = self.geometry.region_evidence(frame.id)
        if evidence:
            frame.preparation["corral_region"] = evidence
        self.record("region", self.reason, scan_id=frame.id, scan_stage=self.stage, decision="uncertain",
                    before_scan_id=self.previous.id, evidence=evidence)
        field = evidence.get("field_match", {})
        if not self.run.recenter_enabled or self.expected_offset is not None or not field.get("verified"):
            return False
        # A clipped wall is a search hint only. Project from the last accepted frame.
        dx, dy = field["shift_px"]
        projected = [(x + dx, y + dy) for x, y in self.prior_area]
        outside = any(not (0 <= x <= frame.config.pixels_x - 1 and 0 <= y <= frame.config.pixels_y - 1)
                      for x, y in projected)
        if outside or math.dist(projected[0], self.run.outline[0]) > self.run.recenter_tolerance:
            try:
                return self._request_recenter(frame, projected, clipped=outside)
            except ValueError as exc:
                self.reason = str(exc)
        return False

    def check(self, number, frame):
        """Return True for either a locator or an accepted image. Only the latter can control pickup."""
        if any(frame.id == old.id or np.array_equal(frame.channels["Z"], old.channels["Z"])
               for old in self.references):
            self.reason = "Repeated frame. Waiting for an independent scan."
            self.record("region", self.reason, scan_id=frame.id, scan_stage=self.stage,
                        decision="duplicate_frame", before_scan_id=self.previous.id)
            return False
        if frame.preparation is None:
            frame.preparation = {}
        try:
            view = self.geometry.inspect_region(self.previous, frame, self.prior_area,
                                                tolerance_px=self.tolerance_px, boundary_molecules=self.boundary)
        except CorralRegionUnresolved as error:
            return self._unresolved(frame, error)

        evidence = self.geometry.region_evidence(frame.id)
        frame.preparation["corral_region"] = evidence
        area, _, occupants = view
        offset = offset_from(self.run.outline, area)
        if self.expected_offset is not None and (
                math.dist(offset, self.expected_offset) > self.run.recenter_tolerance
                or not evidence.get("verified") or not evidence.get("field_match", {}).get("verified")):
            self.reason = "Recentered scan differs from the predicted corral. Pickup blocked."
            self.record("recenter", self.reason, decision="center_unconfirmed",
                        before_scan_id=self.previous.id, after_scan_id=frame.id,
                        offset_px=offset, expected_offset_px=self.expected_offset)
            return False

        self._record_view(frame, view, evidence)
        complete = evidence.get("completion", {}).get("confirmed")
        if (self.run.recenter_enabled and self.expected_offset is None
                and math.hypot(*offset) > self.run.recenter_tolerance and (occupants or not complete)):
            try:
                if self._request_recenter(frame, area):
                    return True
            except ValueError as error:
                self.reason = str(error)
                return False
        if self.run.complete_on_empty_frame and not occupants:
            if not complete:
                self.reason = "No pickup candidates. Rescanning to verify the boundary and interior in one frame."
                self.record("region", self.reason, scan_id=frame.id, scan_stage=self.stage,
                            before_scan_id=self.previous.id, decision="completion_unconfirmed", evidence=evidence)
                return False
            self.adopted = view, None
            self.next_sites = []
            return True

        registration = {"registration": evidence} if evidence.get("verified") else {}
        heights = []
        sites = self._track_sites(frame, area, occupants, registration, heights)
        if sites is None:
            return False
        retry = self._retry_site(frame, view, registration, heights)
        if heights:
            self.record("region_evidence", "Checking height at the observed site", scan_id=frame.id,
                        scan_stage=self.stage, height_checks=heights)
        self.adopted = view, retry
        self.next_sites = sites
        return True

    def _record_view(self, frame, view, evidence):
        area, _, occupants = view
        detail = (f" · Boundary {evidence['boundary_confirmed']}/{evidence['boundary_total']}"
                  if evidence.get("verified") else "")
        self.record("region", f"{len(occupants)} molecules detected inside{detail}", scan_id=frame.id,
                    scan_stage=self.stage, outline_px=[list(p) for p in area], remaining_count=len(occupants),
                    occupied_centers_px=[m.center for m in occupants], before_scan_id=self.previous.id,
                    evidence=evidence)

    def _track_sites(self, frame, area, occupants, registration, heights):
        """A missing detection alone cannot turn a previously occupied site into a vacancy."""
        shift = offset_from(self.prior_area, area)
        projected = tuple(shift_molecule(site.molecule, shift) for site in self.sites)
        visible = visible_region_sites(self.sites, projected, occupants)
        remaining = []
        for i, site in enumerate(self.sites):
            if i in visible:
                continue  # Add the actual detections once, including rotated rods.
            point = (PixelPoint(site.pickup.u + shift[0], site.pickup.v + shift[1])
                     if site.pickup is not None else None)
            vacant = site.vacant
            if not vacant:
                try:
                    evidence = self.geometry.compare(
                        self.previous, frame, site.molecule, pickup=site.pickup,
                        tolerance_px=self.tolerance_px, occupancy_outline=self.prior_area, **registration)
                except ValueError as error:
                    self.reason = f"Site height could not be compared · {error}"
                    self.record("result", self.reason, before_scan_id=self.previous.id,
                                after_scan_id=frame.id, decision="uncertain")
                    if not occupants:
                        return None
                    evidence = {"decision": "uncertain", "reason": str(error)}
                heights.append({"before_scan_id": self.previous.id, "center_px": site.molecule.center,
                                "decision": evidence["decision"], "drop_length_nm": evidence.get("drop_length_nm")})
                vacant = evidence["decision"] == "removed"
                if not vacant and not occupants:
                    self.reason = f"Height does not confirm a vacancy. {evidence['reason']}"
                    self.record("result", self.reason, before_scan_id=self.previous.id, after_scan_id=frame.id,
                                decision="uncertain", evidence=evidence)
                    return None
            remaining.append(RegionSite(projected[i], point, vacant))
        remaining.extend(RegionSite(obj) for obj in occupants)
        return remaining

    def _retry_site(self, frame, view, registration, heights):
        """Allow another depth only for a unique matching molecule and the same inward end."""
        area, neighbors, occupants = view
        track = self.run.active_track
        if not occupants or self.pickup is None or not self.run.clean_depth_confirmed:
            return None
        if track is None or track.count >= self.run.max_attempts:
            return None
        obj, end, point = self.pickup
        similar = [m for m in occupants if same_pose(obj, m, self.prior_area, area)]
        if len(similar) != 1:
            if similar:
                self.record("retry_reset", "Target identity ambiguous. Select a verified target at the first depth.",
                            before_scan_id=self.previous.id, after_scan_id=frame.id)
            return None
        candidate = similar[0]
        try:
            evidence = self.geometry.compare(self.previous, frame, obj, pickup=point,
                                             tolerance_px=self.tolerance_px, **registration)
            next_end, next_point = region_pickup(frame, candidate, area, self.run.offset_nm, neighbors=neighbors)
        except ValueError as error:
            self.record("retry_reset", f"No deeper pickup · {error}. Select a fresh target at the first depth.",
                        before_scan_id=self.previous.id, after_scan_id=frame.id)
            return None

        shift = offset_from(self.prior_area, area)
        expected_end = tuple(a + b for a, b in zip(obj.ends[end], shift, strict=True))
        retained = evidence["decision"] == "present"
        ridge = evidence.get("retained_bridge")
        reason = "Site height or inward end does not support a deeper attempt"
        if not retained and ridge:
            try:
                found, found_end, _ = self.geometry.locate_with_evidence(
                    self.previous, frame, obj, end, offset_nm=self.run.offset_nm,
                    post_clean_targets=(obj,), retained_bridge=ridge)
            except ValueError as error:
                reason = str(error)
            else:
                retained = found == candidate and found_end == next_end
        if retained and math.dist(expected_end, candidate.ends[next_end]) <= SAME_POSE_FRACTION * math.dist(*obj.ends):
            heights.append({"before_scan_id": self.previous.id, "center_px": obj.center,
                            "retained_fraction": evidence.get("retained_fraction"),
                            "decision": "present", "retained_bridge": ridge})
            return candidate, next_end, next_point
        self.record("retry_reset", f"{reason}. Select a new target at the first depth.",
                    before_scan_id=self.previous.id, after_scan_id=frame.id, evidence=evidence)
        return None
