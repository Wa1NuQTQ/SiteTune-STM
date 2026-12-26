"""Clear the interior of a protected molecular boundary, with stable imaging between pickups."""
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from threading import Event
from uuid import uuid4

from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.domain.scan import MAP_PIXELS, ScanConfig, ScanRole, ScanSettings
from sitetune_stm.domain.workpoint import Workpoint, imaging_readback
from sitetune_stm.domain.tip_recovery import CleanRecipe
from sitetune_stm.services.tip_contact import JunctionNotSettled, TipContact
from sitetune_stm.science.coordinates import pixel_to_stm
from sitetune_stm.science.corral import (
    CorralMolecule,
    CorralTargetUnresolved,
    SOURCE_NM,
    corral_cells,
    corral_grid,
    boundary_outline,
    region_center,
    region_pickup,
)
from sitetune_stm.science.corral_surface import (
    CLEAN_SITE_POLICY, SITE_SPACING_M, SITE_SPACING_STEPS_M, CorralCleanSites,
)
from sitetune_stm.science.corral_scan_center import (
    CORRAL_RECENTER_POLICY, RECENTER_TOLERANCE_PX,
)
from sitetune_stm.science.corral_region import (
    CORRAL_COMPLETION_POLICY, REGION_MATCH_POLICY, MIN_BOUNDARY_FRACTION,
)
from sitetune_stm.ai.double_tip import DOUBLE_TIP_METHOD, bundled_double_tip
from sitetune_stm.science.corral_sites import RegionSite, TargetAttempts, associate_targets
from sitetune_stm.services.corral_review import CorralReview, offset_from
from sitetune_stm.services.frame_quality import TIP_PROBLEM_LABELS, validate_tip_scan_resolution
from sitetune_stm.services.scan_service import StableScanFailure, apply_imaging_workpoint


PICKUP_DEPTHS_PM = (-400., -430., -460., -490., -500.)


def _restore_molecule(data):
    return CorralMolecule(tuple(data["center"]), tuple(map(tuple, data["ends"])),
                          tuple(map(tuple, data["corners"])), data["score"])


@dataclass(frozen=True)
class CorralRecipe(CleanRecipe):
    pickup_pm: tuple[float, ...] = PICKUP_DEPTHS_PM

    def __post_init__(self):
        super().__post_init__()
        steps = tuple(float(v) for v in self.pickup_pm)
        if (not 1 <= len(steps) <= 5 or any(not -500 <= v < 0 for v in steps)
                or any(b >= a for a, b in zip(steps, steps[1:]))):
            raise ValueError("Increase depth stepwise. Use up to five depths and no more than 500 pm of approach.")
        object.__setattr__(self, "pickup_pm", steps)


def _cancelled(stop):
    if stop.is_set():
        raise CancelledError("Run stopped")


def _point_in_frame(xy_nm, config, margin_nm=0.):
    x, y = xy_nm
    padding = 1e-9  # nm; keep a mathematically exact boundary despite conversion round-off.
    return (abs(x - config.center_x_nm) + margin_nm <= config.size_x_nm / 2 + padding
            and abs(y - config.center_y_nm) + margin_nm <= config.size_y_nm / 2 + padding)


def _image_point(scan):
    state = imaging_readback(scan.workpoint)
    if not state.get("z_feedback") or "bias_v" not in state or "setpoint_a" not in state:
        raise ValueError("Selected scan lacks imaging readback")
    return Workpoint(state["bias_v"], state["setpoint_a"])


class CorralService:

    suggest_cells = staticmethod(corral_cells)
    all_cells = staticmethod(corral_grid)

    def __init__(self, scans, device, geometry, store, tolerance_px=5.):
        self.scans, self.device = scans, device
        self.geometry, self.store = geometry, store
        self.scan_settings = ScanSettings(tolerance_px=tolerance_px)
        self.contact = TipContact(device)
        self._recovery_used = False
        self._detected_scan_id = None
        self._detected_molecules = ()

    def _capture(self, config, context, *, confirmed, stop, progress, role=ScanRole.PREPARATION,
                 reference=None, on_frame=None, accept=None, on_preview=None, streak_reference=None):
        def before_frame(_):
            _cancelled(stop)
            if not self.device.corral_coordinate_id or context["coordinate_id"] != self.device.corral_coordinate_id:
                raise ValueError("Connection or coarse position changed. Rescan the overview.")
            self.store.assert_coordinate_current(datetime.fromisoformat(context["overview_started_at"]))
            if self.scans.repository.session_id != self.store.session_id:
                raise RuntimeError("Session changed. Corral run stopped.")
            return True

        post_review = role is ScanRole.POST and context.get("corral_stage") == "verification"
        settings = self.scan_settings
        duration = settings.overview_s if context["corral_stage"] == "overview" else settings.local_s
        return self.scans.acquire_stable(config, settings.tolerance_px,
            frame_duration_s=duration, max_frames=settings.max_frames, tip_profile=settings.tip_profile,
            role=role, grid_context=context,
            operator_confirmed=confirmed, cancel_event=stop, on_progress=progress, before_frame=before_frame,
            workpoint=reference, on_frame=on_frame, check_tip_problems=accept is not None,
            accept_stable_frame=None if post_review else accept,
            corral_review_frame=accept if post_review else None,
            on_preview=on_preview,
            streak_reference=streak_reference)

    def acquire_overview(self, center_nm, *, operator_confirmed, cancel_event=None,
                         on_progress=None, on_preview=None, imaging=None):
        self.store.assert_idle()
        config = ScanConfig.from_nanometres(*center_nm, 100, 100, MAP_PIXELS, MAP_PIXELS, ("Z",))
        self.scan_settings.validate_timeout(self.device.connection.scan_timeout_ms)
        reference = apply_imaging_workpoint(self.device, imaging, operator_confirmed, cancel_event)
        context = {"map_acquisition_id": uuid4().hex, "sample_map_kind": "overview",
                   "device_source": "nanonis",
                   "coordinate_id": self.device.corral_coordinate_id, "corral_stage": "overview",
                   "overview_started_at": datetime.now(timezone.utc).isoformat()}
        return self._capture(config, context, reference=reference,
                             confirmed=operator_confirmed, stop=cancel_event or Event(),
                             progress=on_progress, role=ScanRole.INITIAL, on_preview=on_preview)

    def _live_scan(self, scan, stage):
        ctx = scan.grid_context or {}
        if (ctx.get("device_source") != "nanonis" or not ctx.get("map_acquisition_id")
                or not ctx.get("overview_started_at") or ctx.get("corral_stage") != stage
                or not self.device.corral_coordinate_id or ctx.get("coordinate_id") != self.device.corral_coordinate_id
                or not (scan.stability or {}).get("adopted")):
            raise ValueError("Use a stable corral scan from this connection and coordinate frame.")
        self.store.assert_coordinate_current(datetime.fromisoformat(ctx["overview_started_at"]))
        return ctx

    def acquire_source(self, overview, center_nm, *, operator_confirmed, cancel_event=None,
                       on_progress=None, cell_id=None, on_preview=None, imaging=None):
        self.store.assert_idle()
        ctx = self._live_scan(overview, "overview")
        if not _point_in_frame(center_nm, overview.config, SOURCE_NM / 2):
            raise ValueError("Keep the assembly scan inside the overview")
        config = ScanConfig.from_nanometres(*center_nm, SOURCE_NM, SOURCE_NM, MAP_PIXELS, MAP_PIXELS, ("Z",))
        context = {**ctx, "sample_map_kind": "corral", "corral_stage": "source", "overview_scan_id": overview.id}
        if cell_id is not None:
            context["corral_cell_id"] = str(cell_id)
        validate_tip_scan_resolution(config, self.scan_settings.tip_profile)
        self.scan_settings.validate_timeout(self.device.connection.scan_timeout_ms)
        reference = apply_imaging_workpoint(self.device, imaging, operator_confirmed, cancel_event)
        return self._capture(config, context,
                             confirmed=operator_confirmed, stop=cancel_event or Event(),
                             progress=on_progress, role=ScanRole.INITIAL, reference=reference or overview.workpoint,
                             on_preview=on_preview)

    def _check_pair(self, overview, source):
        base = self._live_scan(overview, "overview")
        ctx = self._live_scan(source, "source")
        if ctx["map_acquisition_id"] != base["map_acquisition_id"] or ctx.get("overview_scan_id") != overview.id:
            raise ValueError("Assembly must belong to the current overview")

    def detect(self, source):
        if self._detected_scan_id != source.id:
            self._detected_molecules = tuple(self.geometry.detect(source))
            self._detected_scan_id = source.id
        return self._detected_molecules

    def create_region_plan(self, overview, source, boundary_molecules, recipe, *, offset_nm, auto_clean=False):
        self.store.assert_idle()
        self._check_pair(overview, source)
        if (not isinstance(recipe, CorralRecipe) or not isinstance(offset_nm, (int, float))
                or not math.isfinite(offset_nm) or offset_nm < 0):
            raise ValueError("Choose a valid recipe and a nonnegative offset")
        boundary = tuple(boundary_molecules)
        observed = self.detect(source)
        if len(set(boundary)) != len(boundary) or any(m not in observed for m in boundary):
            raise ValueError("Choose distinct boundary molecules from the current scan")
        outline = boundary_outline(boundary)
        for xy in outline:
            pixel_to_stm(PixelPoint(*xy), source.config)
        _, _, occupants = self.geometry.inspect_region(source, source, outline,
            tolerance_px=self.scan_settings.tolerance_px, boundary_molecules=boundary)
        tip_model = bundled_double_tip(self.scan_settings.tip_profile)
        return self.store.create({"mode": "clear_region", "overview_id": overview.id, "source_id": source.id,
            "coordinate_id": overview.grid_context["coordinate_id"], "recipe": asdict(recipe),
            "outline": [list(p) for p in outline], "boundary_molecules": [asdict(m) for m in boundary],
            "auto_clean": auto_clean is True, "offset_nm": float(offset_nm),
            "scan_settings": asdict(self.scan_settings),
            "replica_confirmation": "two-consecutive-model-positives-v1",
            "post_scan_policy": "single-reviewable-region-v1", "tip_review_profile": DOUBLE_TIP_METHOD,
            "tip_model_sha256": tip_model.sha256, "tip_cutoff": tip_model.cutoff,
            "contact_sequence": "feedback-off-hold-delayed-reset-v2",
            "clean_tip_lift_wait_s": self.contact.CLEAN_TIP_LIFT_WAIT_S,
            "clean_site_policy": CLEAN_SITE_POLICY, "clean_site_spacing_m": SITE_SPACING_M,
            "clean_site_spacing_steps_m": list(SITE_SPACING_STEPS_M),
            "target_retry_policy": "skip-exhausted-targets-v1",
            "scan_center_policy": CORRAL_RECENTER_POLICY,
            "recenter_tolerance_px": RECENTER_TOLERANCE_PX,
            "region_match_policy": REGION_MATCH_POLICY, "boundary_min_fraction": MIN_BOUNDARY_FRACTION,
            "completion_policy": CORRAL_COMPLETION_POLICY,
            "max_attempts_per_target": len(recipe.pickup_pm),
            "cell_id": (source.grid_context or {}).get("corral_cell_id"),
            "targets": [{"molecule": asdict(m)} for m in occupants]})

    def _ready(self, image, imaging):
        """Refuse a changed XY frame or a scan/spectrum started outside the application."""
        if (self.scans.repository.session_id != self.store.session_id
                or self.device.corral_coordinate_id != image.grid_context["coordinate_id"]):
            raise ValueError("Session or instrument coordinates changed. Rescan.")
        return self.contact.ready(image, imaging)

    def run(self, run_id, *, operator_confirmed, cancel_event=None, on_progress=None):
        if operator_confirmed is not True:
            raise PermissionError("Confirm the corral location, pickup and cleaning recipe")
        stop = cancel_event or Event()
        _cancelled(stop)
        return _CorralRun(self, run_id, stop, on_progress).execute()


class _CorralRun:
    """One authorized plan. Only this object advances the pickup and cleaning sequence."""

    def __init__(self, service, run_id, stop, on_progress):
        self.service = service
        self.run_id = run_id
        self.stop = stop
        self.on_progress = on_progress
        self.plan = service.store.get(run_id)["plan"]
        self._validate_plan()
        lookup = service.scans.repository.get
        self.overview = lookup(self.plan["overview_id"])
        self.source = lookup(self.plan["source_id"])
        if self.overview is None or self.source is None:
            raise ValueError("Plan references a scan missing from this session")
        service._check_pair(self.overview, self.source)
        self.imaging = _image_point(self.source)
        self.active_scan_config = self.source.config
        self.boundary = tuple(_restore_molecule(m) for m in self.plan["boundary_molecules"])
        self.outline = boundary_outline(self.boundary)
        self.approved = tuple(_restore_molecule(item["molecule"]) for item in self.plan["targets"])
        self.tracks = [TargetAttempts(obj) for obj in self.approved]
        self.seen_sites = [RegionSite(obj) for obj in self.approved]
        self.contact_limit = (len(self.approved) + 1) * self.max_attempts
        self.contacts = 0
        self.active_track = None
        self.target = self.attempt = self.depth_step = self.next_target_number = 0
        self.in_contact = self.clean_depth_confirmed = False

    def _validate_plan(self):
        plan = self.plan
        if plan.get("mode") != "clear_region":
            raise ValueError("This legacy plan is read-only. Select a closed boundary and replan.")
        if "scan_settings" not in plan:
            raise ValueError("This plan is missing its scan settings. Create a new plan.")
        settings = ScanSettings(**plan["scan_settings"])
        settings.validate_timeout(self.service.device.connection.scan_timeout_ms)
        model = bundled_double_tip(settings.tip_profile)
        if (plan.get("tip_review_profile") != DOUBLE_TIP_METHOD
                or plan.get("tip_model_sha256") != model.sha256 or plan.get("tip_cutoff") != model.cutoff):
            raise ValueError("Double-tip settings changed. Review the settings and create a new plan.")
        self.recipe = CorralRecipe(**plan["recipe"])
        self.offset_nm = plan["offset_nm"]
        if type(self.offset_nm) not in (int, float) or not math.isfinite(self.offset_nm) or self.offset_nm < 0:
            raise ValueError("Invalid pickup offset. Replan.")
        if plan.get("target_retry_policy") not in (None, "skip-exhausted-targets-v1"):
            raise ValueError("Unsupported retry policy. Create a new plan.")
        self.max_attempts = plan.get("max_attempts_per_target", len(self.recipe.pickup_pm))
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= len(self.recipe.pickup_pm):
            raise ValueError("Attempt limit exceeds the saved pickup recipe. Replan.")
        recenter_policy = plan.get("scan_center_policy")
        if recenter_policy not in (None, CORRAL_RECENTER_POLICY):
            raise ValueError("Unsupported recentering policy. Replan.")
        self.recenter_enabled = recenter_policy == CORRAL_RECENTER_POLICY
        self.recenter_tolerance = float(plan.get("recenter_tolerance_px", RECENTER_TOLERANCE_PX))
        if not math.isfinite(self.recenter_tolerance) or self.recenter_tolerance < 0:
            raise ValueError("Use a finite nonnegative recentering tolerance in pixels. Replan.")
        self.complete_on_empty_frame = plan.get("completion_policy") == CORRAL_COMPLETION_POLICY
        self.service.scan_settings = settings

    def record(self, stage, message, *, state="running", **details):
        event = {"stage": stage, "target": self.target, "attempt": self.attempt, "message": message, **details}
        self.service.store.update(self.run_id, state, event, expected_state="running")
        if self.on_progress:
            self.on_progress(message)

    def execute(self):
        _cancelled(self.stop)
        self.service.store.claim(self.run_id)
        try:
            with self.service.device.corral_access():
                used = self.service.store.used_clean_sites(self.service.device.corral_coordinate_id)
                self.sites = CorralCleanSites(self.overview, self.source.config, used)
                return self._clear_region()
        except Exception as error:
            if self.in_contact or isinstance(error, (ConnectionError, TimeoutError, OSError)):
                state = "hardware_uncertain"
            elif isinstance(error, CancelledError):
                state = "cancelled"
            elif isinstance(error, (JunctionNotSettled, CorralTargetUnresolved)):
                state = "paused"
            else:
                state = "failed"
            fields = ("contact_hold", "height_check", "restored_before_approach", "restored_after_contact")
            details = {key: getattr(error, key) for key in fields if hasattr(error, key)}
            if hasattr(error, "tip_lift_evidence"):
                details["contact"] = error.tip_lift_evidence
            if "restored_before_approach" in details:
                details["samples"] = getattr(error, "samples", [])
            self.record("error", str(error), state=state, **details)
            if state == "paused":
                return state
            raise

    def _clear_region(self):
        reference = self.source
        current = self._acquire_view("baseline", reference, (self.outline, (), self.approved))
        while current is not None:
            _cancelled(self.stop)
            before, view, retry = current
            if not view[2]:
                message = ("Boundary fully verified and interior empty. Corral complete."
                           if self.complete_on_empty_frame else "Stable rescan confirms a preserved boundary and empty interior")
                self.record("pattern", message, state="completed", decision="empty", remaining_count=0,
                            outline_px=[list(p) for p in view[0]], completion_policy=self.plan.get("completion_policy"),
                            before_scan_id=reference.id, after_scan_id=before.id, plan_scan_id=self.source.id)
                return "completed"

            chosen = self._choose_target(before, view, retry)
            if chosen is None:
                break
            clean_xy = self.sites.next_site()
            if clean_xy is None:
                self.record("finish", "No bare gold site meets the spacing requirement. Rescan the overview.",
                            state="paused", stop_reason="no_clean_site")
                break
            verified = self._pickup(before, chosen, len(view[2]))
            self._clean(clean_xy, before)
            reference = before
            # An unconfirmed pickup consumes an attempt but cannot authorize a deeper contact.
            current = self._acquire_view("verification", before, view, chosen if verified else None)
            if current is not None:
                frame, measured, retained = current
                if retained:
                    outcome, reason = "present", "Position, axis, inward end and site height confirm the same molecule remains"
                elif measured[2]:
                    outcome, reason = "occupied", "Molecules remain. Select a new site at the first depth."
                else:
                    outcome, reason = "empty", "Area empty"
                self.record("result", reason, decision=outcome, remaining_count=len(measured[2]),
                            before_scan_id=before.id, after_scan_id=frame.id)
        return "paused"

    def _eligible_targets(self, before, view):
        assignments, uncertain = associate_targets(view[2], view[0], self.outline, self.tracks)
        # Grow the total budget only for independently located targets inside this boundary.
        self.contact_limit = max(self.contact_limit, (len(self.tracks) + 1) * self.max_attempts)
        available = {}
        for obj, track in assignments.items():
            if track is None:
                continue
            if track.count < self.max_attempts:
                available[obj] = track
            elif not track.skip_recorded:
                track.skip_recorded = True
                self.record("target_skipped", f"Target {track.number} remains after {track.count} attempts. Skipping it.",
                            target=track.number, attempt=track.count, total_attempts=track.count,
                            max_attempts=self.max_attempts, center_px=obj.center, after_scan_id=before.id,
                            skip_reason="attempts_exhausted")
        if not available:
            exhausted = all(track is not None for track in assignments.values())
            remaining = [{"center_px": obj.center, "target": track.number if track else None,
                          "attempts": track.count if track else None} for obj, track in assignments.items()]
            message = (f"All remaining targets reached the {self.max_attempts} attempt limit. Corral incomplete."
                       if exhausted else "Remaining identities ambiguous. Unfinished targets saved. Run paused.")
            self.record("finish", message, state="paused", remaining_count=len(view[2]), after_scan_id=before.id,
                        stop_reason="targets_exhausted" if exhausted else "target_identity_unconfirmed",
                        ambiguous_centers_px=uncertain, remaining_targets=remaining)
        elif self.contacts >= self.contact_limit:
            self.record("finish", f"Area limit of {self.contact_limit} pickups reached. Molecules remain inside.",
                        state="paused", stop_reason="contact_limit", remaining_count=len(view[2]), after_scan_id=before.id)
            return {}
        return available

    def _choose_target(self, before, view, retry):
        available = self._eligible_targets(before, view)
        if not available:
            return None
        if retry is not None and self.active_track is not None and available.get(retry[0]) is self.active_track:
            obj, end, point = retry
            self.depth_step += 1
        else:
            area, neighbors, _ = view
            center = region_center(area)
            self.depth_step = 0
            reason = "No safe pickup site inside the corral"
            for obj in sorted(available, key=lambda m: (math.dist(m.center, center), -m.score)):
                try:
                    end, point = region_pickup(before, obj, area, self.offset_nm, neighbors=neighbors)
                except ValueError as error:
                    reason = str(error)
                    continue
                break
            else:
                self.record("finish", reason, state="paused", stop_reason="no_safe_target",
                            remaining_count=len(view[2]), after_scan_id=before.id)
                return None

        self.active_track = track = available[obj]
        if not track.number:
            self.next_target_number += 1
            track.number = self.next_target_number
        self.target, self.attempt = track.number, track.count + 1
        for index, site in enumerate(self.seen_sites):
            if not site.vacant and site.molecule == obj:
                self.seen_sites[index] = RegionSite(site.molecule, point)
                return obj, end, point
        raise CorralTargetUnresolved("Target location missing from the accepted frame")

    def _contact(self, xy, depth, state, *, cleaning):
        _cancelled(self.stop)
        self.in_contact = True
        try:
            result = self.service.contact.perform(
                xy, depth, self.recipe, self.imaging, state, self.stop, cleaning=cleaning)
        except (JunctionNotSettled, CancelledError) as error:
            if getattr(error, "restored_before_approach", None) or getattr(error, "restored_after_contact", None):
                self.in_contact = False
            raise
        # The pickup cycle remains unresolved until routine cleaning returns.
        self.in_contact = not cleaning
        return result

    def _pickup(self, before, chosen, remaining):
        obj, end, point = chosen
        site = pixel_to_stm(point, before.config)
        xy, depth = (site.x, site.y), self.recipe.pickup_pm[self.depth_step]
        state = self.service._ready(before, self.imaging)
        _cancelled(self.stop)
        self.record("pickup", f"Target {self.target} · Attempt {self.attempt}/{self.max_attempts} · Pickup {depth:g} pm",
                    xy_m=xy, depth_pm=depth, pickup_px=(point.u, point.v), selected_end=end, offset_nm=self.offset_nm,
                    target_corners_px=obj.corners, before_scan_id=before.id, remaining_count=remaining,
                    contact_count=self.contacts + 1, contact_limit=self.contact_limit,
                    total_attempts=self.attempt, max_attempts=self.max_attempts, depth_step=self.depth_step + 1)
        pickup = self._contact(xy, depth, state, cleaning=False)
        self.contacts += 1
        self.active_track.count = self.attempt
        verified = pickup.get("depth_confirmed") is True
        message = ("Pickup complete. Feedback restored." if verified else
                   "Pickup height unverified. Feedback restored. Continue based on the rescan.")
        self.record("pickup", message, readback=pickup, contact_depth_confirmed=verified)
        return verified

    def _clean(self, xy, image, *, purpose="after_pickup"):
        _cancelled(self.stop)
        self.service._check_pair(self.overview, self.source)
        state = self.service._ready(image, self.imaging)
        x_nm, y_nm = (value * 1e9 for value in xy)
        action = "Moving to bare gold for cleaning" if purpose == "after_pickup" else "Bare gold cleaning after a faulty rescan"
        # Reserve the site before contact so a timeout cannot result in reuse.
        self.record("clean", f"{action} · ({x_nm:.2f}, {y_nm:.2f}) nm · {self.recipe.clean_pm:g} pm",
                    xy_m=xy, depth_pm=self.recipe.clean_pm, purpose=purpose, clean_site_policy=CLEAN_SITE_POLICY,
                    minimum_spacing_m=getattr(self.sites, "current_spacing_m", None))
        readback = self._contact(xy, self.recipe.clean_pm, state, cleaning=True)
        self.clean_depth_confirmed = readback.get("depth_confirmed") is True
        message = ("Cleaning complete. Imaging setpoints restored." if self.clean_depth_confirmed else
                   "Cleaning height unverified. Feedback and imaging setpoints restored.")
        self.record("clean", message, purpose=purpose, readback=readback, contact_depth_confirmed=self.clean_depth_confirmed)
        _cancelled(self.stop)

    def _recover_imaging(self, problem, observations, before):
        """Spend at most one optional cleaning per Start, never on a recognition failure."""
        label = TIP_PROBLEM_LABELS[problem]
        context = {"before_scan_id": before.id, "after_scan_id": observations[-1].id,
                   "scan_ids": [s.id for s in observations], "diagnosis": problem}
        if self.plan.get("auto_clean") is not True or self.service._recovery_used:
            reason = "Already cleaned once this cycle" if self.service._recovery_used else "Automatic cleaning off"
            self.record("finish", f"{label} · {reason} · Paused", state="paused", stop_reason=problem, **context)
            return False
        xy = self.sites.next_site()
        if xy is None:
            self.record("finish", "No unused bare gold site. Rescan the overview.", state="paused",
                        stop_reason="no_recovery_site", **context)
            return False
        self.service._recovery_used = True
        self.record("tip_recovery", f"{label} · Moving to bare gold for cleaning", recovery_number=1, **context)
        self._clean(xy, observations[-1], purpose="imaging_anomaly_recovery")
        if not self.clean_depth_confirmed:
            self.record("finish", "Extra cleaning height unverified. Paused.", state="paused",
                        stop_reason="unconfirmed_clean_depth", **context)
            return False
        self.record("verification", "Imaging restored. Returning for a rescan.", recovery_number=1,
                    contact_depth_confirmed=True, **context)
        return True

    def _scan(self, review):
        stage = review.stage
        verification = stage == "verification"
        ctx = {**self.source.grid_context, "corral_stage": stage, "corral_run_id": self.run_id,
               "corral_reference_scan_id": review.previous.id, "corral_reference_policy": "pre-action-frame-v1"}
        if self.plan.get("region_match_policy") == REGION_MATCH_POLICY:
            ctx["corral_region_policy"] = REGION_MATCH_POLICY
        if self.recenter_enabled:
            ctx.update(corral_recenter_policy=CORRAL_RECENTER_POLICY, corral_planning_scan_id=self.source.id)

        def report_frame(number, frame):
            stability = frame.stability or {}
            message = f"{'Assembly rescan' if verification else 'Pre-scan'} · Frame {number}"
            if stability.get("quality_gate_overridden_by_region"):
                message += " · Periodic ambiguity resolved using the boundary"
            elif stability.get("reason_code") == "multi_tip":
                message += f" · {stability['reason']} · Frame excluded"
            elif stability.get("corral_streaks"):
                widespread = stability["corral_streaks"].get("evidence_kind") == "widespread_scanline_disturbance"
                label = "widespread band discontinuity" if widespread else "local horizontal streaks"
                message += f" · Detected {label} · Frame excluded"
            self.record(stage, message, scan_id=frame.id, stable=stability.get("state") == "stable",
                        adopted=stability.get("adopted", False), review_accepted=stability.get("review_accepted"),
                        before_scan_id=review.previous.id)

        return self.service._capture(
            self.active_scan_config, ctx, confirmed=True, stop=self.stop, progress=self.on_progress,
            reference=self.source.workpoint, role=ScanRole.POST if verification else ScanRole.PREPARATION,
            on_frame=report_frame, accept=review.check, streak_reference=review.previous if verification else None)

    def _protect_field(self, config, offset_px):
        # Include residual motion when the overview limits the center correction.
        center = region_center(self.outline)
        planned = pixel_to_stm(PixelPoint(*center), self.source.config)
        observed = pixel_to_stm(PixelPoint(*(center + offset_px)), config)
        self.sites.exclude_scan_field(config, sample_shift_m=(observed.x - planned.x, observed.y - planned.y))

    def _recenter(self, review, frame):
        corrected, offset, expected = review.recenter_request
        _cancelled(self.stop)
        self.service._ready(frame, self.imaging)
        _cancelled(self.stop)
        self.record("recenter", f"Corral offset ({offset[0]:+.1f}, {offset[1]:+.1f}) px. Recenter and rescan before pickup.",
                    decision="center_requested", before_scan_id=review.previous.id, after_scan_id=frame.id,
                    offset_px=offset, expected_offset_px=expected,
                    old_center_m=[frame.config.center_x, frame.config.center_y],
                    new_center_m=[corrected.center_x, corrected.center_y],
                    target_outline_px=[list(p) for p in self.outline])
        self._protect_field(corrected, expected)
        self.active_scan_config = corrected
        review.after_recenter(frame, expected)

    def _save_location(self, review, frame):
        offset = offset_from(self.outline, review.adopted[0][0])
        centered = review.expected_offset is not None
        frame.preparation["corral_recenter"] = {
            "stage": "center_verified" if centered else "kept_current_field",
            "control_adopted": True, "offset_px": list(offset), "expected_offset_px": review.expected_offset,
            "localization_scan_id": review.locator.id if centered else None,
            "center_m": [frame.config.center_x, frame.config.center_y]}
        self.service.scans.repository.update_preparation(frame)
        if centered:
            self._protect_field(frame.config, offset)
            self.record("recenter", f"Recentered scan verified. Residual ({offset[0]:+.2f}, {offset[1]:+.2f}) px. Resuming.",
                        decision="center_verified", before_scan_id=review.previous.id, after_scan_id=frame.id,
                        localization_scan_id=review.locator.id, offset_px=offset, expected_offset_px=review.expected_offset,
                        center_m=[frame.config.center_x, frame.config.center_y])

    def _acquire_view(self, stage, previous, prior_view, pickup=None):
        review = CorralReview(self, stage, previous, prior_view, pickup)
        recovered = False
        while True:
            try:
                frame = self._scan(review)
                if review.recenter_request is not None:
                    self._recenter(review, frame)
                    continue
                if review.adopted is None:
                    raise StableScanFailure(review.reason, (frame,))
            except StableScanFailure as error:
                _cancelled(self.stop)
                problem = error.persistent_tip_problem
                if problem:
                    if not self._recover_imaging(problem, error.scans[-2:], previous):
                        return None
                    recovered = True
                    review.after_cleaning()
                    continue
                reason = f"Rescan after extra cleaning inconclusive. {review.reason}" if recovered else review.reason
                self.record("finish", f"{reason.rstrip('.')}. {error}", state="paused", stop_reason="region_unconfirmed",
                            before_scan_id=previous.id, scan_ids=[f.id for f in error.scans],
                            after_scan_id=error.scans[-1].id if error.scans else None)
                return None

            if self.recenter_enabled and (stage == "verification" or review.expected_offset is not None):
                self._save_location(review, frame)
            self.seen_sites = review.next_sites
            return frame, *review.adopted
