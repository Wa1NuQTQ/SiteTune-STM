"""Clear the interior of a protected molecular boundary, with stable imaging between pickups."""
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from threading import Event
import time
from uuid import uuid4

from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, MAP_PIXELS, ScanConfig, ScanRole
from sitetune_stm.domain.workpoint import Workpoint, imaging_readback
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
    CORRAL_RECENTER_POLICY, RECENTER_TOLERANCE_PX, recentered_corral_config,
)
from sitetune_stm.science.corral_region import (
    CORRAL_COMPLETION_POLICY, REGION_MATCH_POLICY, MIN_BOUNDARY_FRACTION, CorralRegionUnresolved,
)
from sitetune_stm.science.corral_tip import (
    CORRAL_LOCAL_REPLICA_METHOD, CORRAL_TIP_REVIEW_PROFILE, corral_streak_evidence,
)
from sitetune_stm.science.scan_grid import validate_grid_frame
from sitetune_stm.services.scan_service import (
    CORRAL_IMAGE_RECOVERY_POLICY, StableScanFailure, against_reference, matching_tip_offset_pair,
)


PICKUP_DEPTHS_PM = (-400., -430., -460., -490., -500.)
OVERVIEW_FRAME_S = 210.
SOURCE_FRAME_S = 105.
# Closed-loop motion at a contact site should settle well within a 30 pm recipe step.
CLOSED_LOOP_Z_SPAN_M = 10e-12
CLOSED_LOOP_CURRENT_FRACTION = .20
SAME_POSE_FRACTION = .12  # endpoint error relative to the measured molecular length
POST_BLOCK_RECOVERY = "clean-and-rescan-v1"


class JunctionNotSettled(RuntimeError):
    """Feedback remained on, but the readbacks did not authorize opening it."""


class ContactDepthUnconfirmed(ValueError):
    """The contact ended without a confirmed depth; restore before rescanning."""


def _restore_molecule(data):
    return CorralMolecule(tuple(data["center"]), tuple(map(tuple, data["ends"])),
                          tuple(map(tuple, data["corners"])), data["score"])


def _shift_molecule(molecule, shift):
    """Carry an observed pose to the next image; never use it as a device command."""
    point = lambda p: tuple(a+b for a, b in zip(p, shift, strict=True))
    return CorralMolecule(point(molecule.center), tuple(map(point, molecule.ends)),
                          tuple(map(point, molecule.corners)), molecule.score)


@dataclass(frozen=True)
class _RegionSite:
    molecule: CorralMolecule
    pickup: PixelPoint | None = None
    vacant: bool = False


def _visible_region_sites(sites, projected, occupants):
    """A single detected rod must not erase two remembered occupied sites."""
    distances = {(i, j): math.dist(obj.center, old.center)
                 for i, (site, old) in enumerate(zip(sites, projected, strict=True)) if not site.vacant
                 for j, obj in enumerate(occupants)
                 if math.dist(obj.center, old.center) <= _target_distance_limit(obj, old)}

    def nearest(options, molecule):
        options = sorted(options)
        if not options or (len(options) > 1 and
                           options[1][0]-options[0][0] < max(1., .05*math.dist(*molecule.ends))):
            return None
        return options[0][1]

    by_site = {i: nearest(((d, j) for (k, j), d in distances.items() if k == i), old)
               for i, old in enumerate(projected)}
    by_object = {j: nearest(((d, i) for (i, k), d in distances.items() if k == j), obj)
                 for j, obj in enumerate(occupants)}
    return {i for i, j in by_site.items() if j is not None and by_object[j] == i}


def _same_pose(before, after, before_outline, after_outline):
    """Match both ends after correcting the measured translation; the model axis is unsigned."""
    dx, dy = (b-a for a, b in zip(before_outline[0], after_outline[0], strict=True))
    expected = [(x+dx, y+dy) for x, y in before.ends]
    limit = SAME_POSE_FRACTION * math.dist(*before.ends)
    return any(all(math.dist(a, b) <= limit for a, b in zip(expected, ends, strict=True))
               for ends in (after.ends, after.ends[::-1]))


@dataclass
class _TargetAttempts:
    molecule: CorralMolecule  # Coordinates relative to the original planned field.
    number: int = 0
    count: int = 0
    skip_recorded: bool = False


def _target_distance_limit(first, second):
    # A rotation can move the centre by about half a molecular length. Do not
    # use the unsigned axis to create a fresh attempt budget for a rotated rod.
    return max(2., .55 * max(math.dist(*first.ends), math.dist(*second.ends)))


def _associate_targets(occupants, mapped, original_outline, tracks):
    """Associate unique, drift-corrected centres without resetting ambiguous IDs."""
    dx, dy = (a-b for a, b in zip(mapped[0], original_outline[0], strict=True))
    def reference_pose(obj):
        point = lambda p: (p[0]-dx, p[1]-dy)
        return CorralMolecule(point(obj.center), tuple(map(point, obj.ends)),
                              tuple(map(point, obj.corners)), obj.score)
    references = [reference_pose(obj) for obj in occupants]
    distances = {(j, i): math.dist(obj.center, track.molecule.center)
                 for j, obj in enumerate(references) for i, track in enumerate(tracks)
                 if math.dist(obj.center, track.molecule.center) <= _target_distance_limit(obj, track.molecule)}
    pending_objects, pending_tracks = set(range(len(references))), set(range(len(tracks)))
    matches_by_object = {}

    def unique_nearest(options, margin):
        ordered = sorted(options)
        if not ordered or (len(ordered) > 1 and ordered[1][0] - ordered[0][0] < margin):
            return None
        return ordered[0][1]

    while pending_objects and pending_tracks:
        object_choice = {j: unique_nearest(((distances[j, i], i) for i in pending_tracks if (j, i) in distances),
                                           max(1., .05 * math.dist(*references[j].ends))) for j in pending_objects}
        track_choice = {i: unique_nearest(((distances[j, i], j) for j in pending_objects if (j, i) in distances),
                                          max(1., .05 * math.dist(*tracks[i].molecule.ends))) for i in pending_tracks}
        pairs = [(j, i) for j, i in object_choice.items() if i is not None and track_choice[i] == j]
        if not pairs:
            break
        for j, i in pairs:
            matches_by_object[j] = tracks[i]
            pending_objects.remove(j)
            pending_tracks.remove(i)
    assigned, uncertain = {}, []
    for j, (original, obj) in enumerate(zip(occupants, references, strict=True)):
        if j in matches_by_object:
            track = matches_by_object[j]
            track.molecule = obj
            assigned[original] = track
        elif any(index == j for index, _ in distances):
            assigned[original] = None
            uncertain.append(original.center)
        else:
            # An unassociated rod beside a previously contacted target could be
            # that rod after a larger move. Never silently restart its budget.
            near_contacted = any(track.count and math.dist(obj.center, track.molecule.center)
                                 <= max(math.dist(*obj.ends), math.dist(*track.molecule.ends)) for track in tracks)
            if near_contacted:
                assigned[original] = None
                uncertain.append(original.center)
            else:
                track = _TargetAttempts(obj)
                tracks.append(track)
                assigned[original] = track
    return assigned, uncertain


@dataclass(frozen=True)
class CorralRecipe:
    # Total requested hold after feedback is confirmed Off, including Z verification.
    hold_s: float
    bias_v: float = -.5
    setpoint_pa: float = 100.
    pickup_pm: tuple[float, ...] = PICKUP_DEPTHS_PM
    clean_pm: float = -900.

    def __post_init__(self):
        steps = tuple(float(v) for v in self.pickup_pm)
        if not steps or any(not -500 <= v < 0 for v in steps) or any(b >= a for a, b in zip(steps, steps[1:])):
            raise ValueError("提取深度须逐档增加，最大下降幅度为 500 pm")
        if len(steps) > 5 or not -900 <= self.clean_pm < 0 or not 0 < self.hold_s <= 5:
            raise ValueError("提取最多五档，清针下降幅度不超过 900 pm，关闭反馈后停留时间须在 0～5 s 内且大于零")
        Workpoint(self.bias_v, self.setpoint_pa * 1e-12)
        object.__setattr__(self, "pickup_pm", steps)


def _cancelled(stop):
    if stop.is_set():
        raise CancelledError("围栏任务已停止")


def _point_in_frame(xy_nm, config, margin_nm=0.):
    x, y = xy_nm
    padding = 1e-9  # nm; keep a mathematically exact boundary despite conversion round-off.
    return (abs(x - config.center_x_nm) + margin_nm <= config.size_x_nm / 2 + padding
            and abs(y - config.center_y_nm) + margin_nm <= config.size_y_nm / 2 + padding)


def _image_point(scan):
    state = imaging_readback(scan.workpoint)
    if not state.get("z_feedback") or "bias_v" not in state or "setpoint_a" not in state:
        raise ValueError("所选扫描缺少成像工作点读回")
    return Workpoint(state["bias_v"], state["setpoint_a"])


class CorralService:
    SETTLE_S = 2.
    SETTLE_TIMEOUT_S = SETTLE_S + 5
    FEEDBACK_RECOVERY_WAIT_S = 2.
    CLEAN_TIP_LIFT_WAIT_S = 2.
    READBACK_INTERVAL_S = .1
    APPROACH_TIMEOUT_S = 5.
    suggest_cells = staticmethod(corral_cells)
    all_cells = staticmethod(corral_grid)

    def __init__(self, scans, device, geometry, store, tolerance_px=5.):
        self.scans, self.device = scans, device
        self.geometry, self.store = geometry, store
        self.tolerance_px = tolerance_px
        self._detected_scan_id = None
        self._detected_molecules = ()

    def _capture(self, config, context, *, frame_duration_s, confirmed, stop, progress, role=ScanRole.PREPARATION,
                 reference=None, on_frame=None, accept=None, on_preview=None, replica_check=None, streak_check=None):
        def before_frame(_):
            _cancelled(stop)
            if not self.device.corral_coordinate_id or context["coordinate_id"] != self.device.corral_coordinate_id:
                raise ValueError("设备已重连或粗移位置已改变，请重扫围栏概览")
            self.store.assert_coordinate_current(datetime.fromisoformat(context["overview_started_at"]))
            if self.scans.repository.session_id != self.store.session_id:
                raise RuntimeError("当前会话已切换，已停止围栏任务")
            return True

        post_review = role is ScanRole.POST and context.get("corral_stage") == "verification"
        return self.scans.acquire_stable(config, self.tolerance_px, frame_duration_s=frame_duration_s,
            role=role, grid_context=context,
            operator_confirmed=confirmed, cancel_event=stop, on_progress=progress, before_frame=before_frame,
            workpoint=reference, on_frame=on_frame,
            accept_stable_frame=None if post_review else accept,
            corral_review_frame=accept if post_review else None,
            frame_quality_profile="corral" if post_review else "default", on_preview=on_preview,
            replica_check=replica_check, streak_check=streak_check)

    def acquire_overview(self, center_nm, *, operator_confirmed, cancel_event=None,
                         on_progress=None, on_preview=None):
        self.store.assert_idle()
        config = ScanConfig.from_nanometres(*center_nm, 100, 100, MAP_PIXELS, MAP_PIXELS, ("Z",))
        context = {"map_acquisition_id": uuid4().hex, "sample_map_kind": "overview",
                   "device_source": "nanonis",
                   "coordinate_id": self.device.corral_coordinate_id, "corral_stage": "overview",
                   "overview_started_at": datetime.now(timezone.utc).isoformat()}
        return self._capture(config, context, frame_duration_s=OVERVIEW_FRAME_S,
                             confirmed=operator_confirmed, stop=cancel_event or Event(),
                             progress=on_progress, role=ScanRole.INITIAL, on_preview=on_preview)

    def _live_scan(self, scan, stage):
        ctx = scan.grid_context or {}
        if (ctx.get("device_source") != "nanonis" or not ctx.get("map_acquisition_id")
                or not ctx.get("overview_started_at") or ctx.get("corral_stage") != stage
                or not self.device.corral_coordinate_id or ctx.get("coordinate_id") != self.device.corral_coordinate_id
                or not (scan.stability or {}).get("adopted")):
            raise ValueError("请使用本次连接、同一坐标组连续扫描确认稳定的围栏实扫图")
        self.store.assert_coordinate_current(datetime.fromisoformat(ctx["overview_started_at"]))
        return ctx

    def acquire_source(self, overview, center_nm, *, operator_confirmed, cancel_event=None,
                       on_progress=None, cell_id=None, on_preview=None):
        self.store.assert_idle()
        ctx = self._live_scan(overview, "overview")
        if not _point_in_frame(center_nm, overview.config, SOURCE_NM / 2):
            raise ValueError("整个组装区须位于概览内")
        config = ScanConfig.from_nanometres(*center_nm, SOURCE_NM, SOURCE_NM, MAP_PIXELS, MAP_PIXELS, ("Z",))
        context = {**ctx, "sample_map_kind": "corral", "corral_stage": "source", "overview_scan_id": overview.id}
        if cell_id is not None:
            context["corral_cell_id"] = str(cell_id)
        return self._capture(config, context, frame_duration_s=SOURCE_FRAME_S,
                             confirmed=operator_confirmed, stop=cancel_event or Event(),
                             progress=on_progress, role=ScanRole.INITIAL, reference=overview.workpoint,
                             on_preview=on_preview)

    def _check_pair(self, overview, source):
        base = self._live_scan(overview, "overview")
        ctx = self._live_scan(source, "source")
        if ctx["map_acquisition_id"] != base["map_acquisition_id"] or ctx.get("overview_scan_id") != overview.id:
            raise ValueError("组装区须来自当前概览")

    def detect(self, source):
        if self._detected_scan_id != source.id:
            self._detected_molecules = tuple(self.geometry.detect(source))
            self._detected_scan_id = source.id
        return self._detected_molecules

    def create_region_plan(self, overview, source, boundary_molecules, recipe, *, offset_nm):
        self.store.assert_idle()
        self._check_pair(overview, source)
        if (not isinstance(recipe, CorralRecipe) or not isinstance(offset_nm, (int, float))
                or not math.isfinite(offset_nm) or offset_nm < 0):
            raise ValueError("请选择有效配方及非负的中心偏移")
        boundary = tuple(boundary_molecules)
        observed = self.detect(source)
        if len(set(boundary)) != len(boundary) or any(m not in observed for m in boundary):
            raise ValueError("边界必须由当前实扫图上的不同分子组成")
        outline = boundary_outline(boundary)
        for xy in outline:
            pixel_to_stm(PixelPoint(*xy), source.config)
        _, _, occupants = self.geometry.inspect_region(source, source, outline,
            tolerance_px=self.tolerance_px, boundary_molecules=boundary)
        return self.store.create({"mode": "clear_region", "overview_id": overview.id, "source_id": source.id,
            "coordinate_id": overview.grid_context["coordinate_id"], "recipe": asdict(recipe),
            "outline": [list(p) for p in outline], "boundary_molecules": [asdict(m) for m in boundary],
            "recover_double_tip": True, "recover_local_streaks": True, "offset_nm": float(offset_nm),
            "replica_confirmation": "two-independent-rescans-v1",
            "post_scan_policy": "single-reviewable-region-v1", "tip_review_profile": CORRAL_TIP_REVIEW_PROFILE,
            "post_block_recovery": POST_BLOCK_RECOVERY,
            "image_recovery_policy": CORRAL_IMAGE_RECOVERY_POLICY,
            "contact_sequence": "feedback-off-hold-delayed-reset-v2",
            "clean_tip_lift_wait_s": self.CLEAN_TIP_LIFT_WAIT_S,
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
            raise ValueError("会话或设备坐标已改变，请重新扫描")
        readback = self.device.read_scan_parameters()
        x, y, sx, sy, angle = readback["frame"]
        px, py = readback["buffer"][-2:]
        if readback["scanning"] or not math.isclose(angle, 0., abs_tol=1e-4):
            raise ValueError("扫描仍在运行或视野已旋转")
        planned = image.config
        validate_grid_frame(planned, ScanConfig(x, y, sx, sy, px, py, planned.channels), label="围栏")
        state = self.device.read_relocation_state()
        if ((px, py) != (planned.pixels_x, planned.pixels_y) or not imaging.matches(state)
                or not state["z_feedback"] or state["z_status"] != 2):
            raise ValueError("当前视野采样、反馈或工作点与采用帧不符")
        return state

    def _settled_junction(self, xy, workpoint, stop, *, cleaning=False):
        """Wait at the contact site, allowing a loaded tip to reach bare-gold cleaning."""
        start = time.monotonic()
        recent = []
        while True:
            _cancelled(stop)
            state = self.device.read_workpoint()
            measured_xy = self.device.tip_position()
            if (not workpoint.matches(state) or not state["z_feedback"] or state["z_status"] != 2
                    or any(not math.isclose(a, b, rel_tol=0, abs_tol=self.device.TIP_XY_READBACK_TOLERANCE_M)
                           for a, b in zip(xy, measured_xy, strict=True))):
                raise ValueError("等待期间反馈、工作点或针尖位置已改变，未执行接近")
            recent = (recent + [{"z_m":state["z_m"], "current_a":state["current_a"],
                                  "elapsed_s":time.monotonic()-start}])[-3:]
            currents = [s["current_a"] for s in recent]
            heights = [s["z_m"] for s in recent]
            expected = abs(workpoint.setpoint_a)
            # Nanonis can use an unsigned setpoint with a signed tunnelling current.
            tolerance = expected * CLOSED_LOOP_CURRENT_FRACTION
            if (recent[-1]["elapsed_s"] >= self.SETTLE_S and len(recent) == 3
                    and (cleaning or (all(abs(abs(i) - expected) <= tolerance for i in currents)
                                      and max(currents)-min(currents) <= tolerance
                                      and max(heights)-min(heights) <= CLOSED_LOOP_Z_SPAN_M))):
                return {"samples":recent, "readback":state, "xy_m":list(measured_xy),
                        "max_z_span_m": None if cleaning else CLOSED_LOOP_Z_SPAN_M,
                        "current_tolerance_a": None if cleaning else tolerance,
                        "requested_wait_s": self.SETTLE_S,
                        "preparation_mode": "bare_gold_cleaning" if cleaning else "molecule_pickup",
                        "on_current_a": currents[-1], "on_z_span_m": max(heights)-min(heights)}
            if recent[-1]["elapsed_s"] >= self.SETTLE_TIMEOUT_S:
                error = JunctionNotSettled("反馈开启时电流或高度未稳定，未执行接近")
                error.samples = recent
                raise error
            stop.wait(self.READBACK_INTERVAL_S)

    def _verify_depth(self, evidence, closed_loop, xy, stop, *, cleaning=False, hold_deadline=None):
        """Compare frozen Z with the measured feedback-On reference for this contact."""
        requested = evidence["requested_m"]
        baseline = [evidence["before"]["z_m"]]
        if not cleaning:
            baseline = [s["z_m"] for s in closed_loop["samples"]] + baseline
        tolerance = max(2 * CLOSED_LOOP_Z_SPAN_M, .05 * abs(requested))
        trace = {"requested_m": requested, "on_z_range_m": [min(baseline), max(baseline)],
                 "tolerance_m": tolerance, "observed_motion_m": [],
                 "baseline_source": "last_feedback_on_readback" if cleaning else "settled_on_envelope"}
        if max(baseline) - min(baseline) <= CLOSED_LOOP_Z_SPAN_M:
            deadline = time.monotonic() + evidence.get("switch_off_delay_s", 0.) + self.APPROACH_TIMEOUT_S
            if hold_deadline is not None:
                deadline = min(deadline, hold_deadline)
                trace["hold_deadline_monotonic"] = hold_deadline
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    settled = self.device.read_settled_iv_tip_lift(evidence, expected_xy=xy, cancel_event=stop,
                        **({"timeout_s": remaining} if hold_deadline is not None else {}))
                except TimeoutError as error:
                    diagnostic = getattr(error, "height_check", {})
                    if (diagnostic.get("deadline_basis") != "bounded_read_only_tip_lift_check"
                            or diagnostic.get("read_error")):
                        raise  # A TCP timeout is not a completed local height check.
                    trace["settling_deadline"] = diagnostic
                    break
                measured = settled["readback"]["z_m"] - sum(baseline) / len(baseline)
                trace["observed_motion_m"].append(measured)
                if (measured * requested > 0 and abs(measured - requested) <= tolerance
                        and time.monotonic() <= deadline):
                    return {**settled, "approach": trace}
                # A stationary initial read can precede native motion. Opposite motion or
                # overshoot is different: restore feedback immediately, without a hold.
                if measured > tolerance or measured < requested - tolerance or time.monotonic() >= deadline:
                    break
                _cancelled(stop)
                stop.wait(min(self.READBACK_INTERVAL_S, max(0., deadline - time.monotonic())))
        error = ContactDepthUnconfirmed("Tip Lift 后实测 Z 位移未能确认方向和幅度；结束本次接近")
        error.height_check = trace
        raise error

    def _contact(self, xy, depth_pm, recipe, imaging, state, stop, *, cleaning=False):
        """One XY move, a single native feedback cycle, then verified restoration before travel."""
        _cancelled(stop)
        actual_xy = self.device.move_tip(*xy, operator_confirmed=True)
        _cancelled(stop)
        workpoint = Workpoint(recipe.bias_v, recipe.setpoint_pa * 1e-12)
        state = self.device.apply_workpoint(workpoint, expected_state=state, operator_confirmed=True,
                                             cancel_event=stop)
        try:
            closed_loop = self._settled_junction(xy, workpoint, stop, cleaning=cleaning)
        except (JunctionNotSettled, CancelledError) as error:
            # No Off command was sent. Restore the known workpoint only with feedback verified On.
            error.restored_before_approach = self.device.apply_workpoint(imaging, expected_state=state,
                                                                        operator_confirmed=True)
            raise
        try:
            evidence = self.device.prepare_iv_tip_lift(depth_pm * 1e-12,
                expected_state=closed_loop["readback"], expected_xy=xy,
                operator_confirmed=True, cancel_event=stop,
                **({"feedback_off_wait_s": self.CLEAN_TIP_LIFT_WAIT_S} if cleaning else {}))
        except CancelledError as error:
            if cleaning and getattr(error, "tip_lift_evidence", {}).get("feedback_off_requested") is False:
                # Cancelling the new On wait must not issue Off. Restore only
                # the imaging point after the controller confirms feedback On.
                error.restored_before_approach = self.device.apply_workpoint(
                    imaging, expected_state=closed_loop["readback"], operator_confirmed=True)
            raise
        # Once the controller acknowledges Off, finish the known restoration even on Stop.
        # A failed/ambiguous acknowledgement never reaches here and is not retried.
        contact_error = None
        settled = None
        hold = {"requested_s": recipe.hold_s, "timing_reference": "feedback_off_confirmed"}
        try:
            confirmed_at = float(evidence.get("feedback_off_confirmed_monotonic", time.monotonic()))
            if not math.isfinite(confirmed_at) or confirmed_at > time.monotonic():
                raise ValueError("关闭反馈的计时证据无效，未继续停留")
            hold_deadline = confirmed_at + recipe.hold_s
            hold["started_monotonic"] = confirmed_at
            settled = self._verify_depth(evidence, closed_loop, xy, stop, cleaning=cleaning,
                                         hold_deadline=hold_deadline)
            remaining = max(0., hold_deadline - time.monotonic())
            stop.wait(remaining)
            hold["elapsed_s"] = time.monotonic() - confirmed_at
            _cancelled(stop)
        except Exception as error:
            contact_error = error
            if "started_monotonic" in hold:
                hold["elapsed_s"] = time.monotonic() - hold["started_monotonic"]
            error.contact_hold = hold
            # End an unconfirmed approach immediately, then use imaging to
            # review it. All other errors still propagate after restoration.
            if not isinstance(error, ContactDepthUnconfirmed):
                raise
        finally:
            restored = self.device.restore_iv_tip_lift(
                evidence, expected_xy=xy, operator_confirmed=True,
                restored_tip_lift_m=PICKUP_DEPTHS_PM[0] * 1e-12 if cleaning else None,
                reset_tip_lift=cleaning,
                feedback_on_wait_s=self.FEEDBACK_RECOVERY_WAIT_S if cleaning else 0.)
            if "feedback_on_confirmed_monotonic" in restored and "started_monotonic" in hold:
                hold["feedback_off_until_on_confirmed_s"] = (
                    restored["feedback_on_confirmed_monotonic"] - hold["started_monotonic"])
            image_state = self.device.apply_workpoint(imaging, expected_state=restored["after"], operator_confirmed=True)
            if contact_error is not None:
                contact_error.restored_after_contact = image_state
        recovery_wait = (restored["feedback_on_wait"] if cleaning else
                         {"requested_s": self.FEEDBACK_RECOVERY_WAIT_S,
                          "started_at_utc": datetime.now(timezone.utc).isoformat()})
        try:
            _cancelled(stop)
            if not cleaning:
                started = time.monotonic()
                stop.wait(self.FEEDBACK_RECOVERY_WAIT_S)
                recovery_wait["elapsed_s"] = time.monotonic() - started
            _cancelled(stop)
        except CancelledError as error:
            error.restored_after_contact = image_state
            raise
        if contact_error is not None:
            # Only a completed, freshly confirmed restoration authorizes return
            # travel. In particular a failed On command must never be softened.
            image_state = self.device.read_workpoint()
            measured_xy = self.device.tip_position()
            if (not imaging.matches(image_state) or not image_state["z_feedback"] or image_state["z_status"] != 2
                    or not all(math.isfinite(image_state[key]) for key in ("bias_v", "setpoint_a", "current_a", "z_m"))
                    or any(not math.isclose(a, b, rel_tol=0, abs_tol=self.device.TIP_XY_READBACK_TOLERANCE_M)
                           for a, b in zip(xy, measured_xy, strict=True))):
                raise ValueError("接近高度未确认，且反馈、成像工作点或位置恢复未通过核对，不能返回复扫")
            _cancelled(stop)
        result = {"actual_xy_m": list(actual_xy), "closed_loop":closed_loop, "contact": evidence, "settled": settled,
                  "hold": hold, "restored": restored, "imaging_readback": image_state,
                  "feedback_recovery_wait": recovery_wait, "depth_confirmed": contact_error is None,
                  "contact_sequence": "feedback-off-hold-delayed-reset-v2"}
        if contact_error is not None:
            result.update(warning=str(contact_error), height_check=contact_error.height_check,
                          contact_outcome="unconfirmed_depth_return_to_rescan")
        return result

    def run(self, run_id, *, operator_confirmed, cancel_event=None, on_progress=None):
        if operator_confirmed is not True:
            raise PermissionError("请确认本次围栏位置、提取与清针配方")
        stop = cancel_event or Event()
        _cancelled(stop)
        plan = self.store.get(run_id)["plan"]
        if plan.get("mode") != "clear_region":
            raise ValueError("旧计划只供查看，请选择闭合的边界分子并重新规划。")
        lookup = self.scans.repository.get
        overview, source = lookup(plan["overview_id"]), lookup(plan["source_id"])
        if overview is None or source is None:
            raise ValueError("本会话没有计划中指定的原始扫描")
        self._check_pair(overview, source)
        recipe = CorralRecipe(**plan["recipe"])
        offset_nm = plan["offset_nm"]
        boundary = tuple(_restore_molecule(m) for m in plan["boundary_molecules"])
        outline = boundary_outline(boundary)
        approved = tuple(_restore_molecule(item["molecule"]) for item in plan["targets"])
        policy = plan.get("target_retry_policy")
        if policy not in (None, "skip-exhausted-targets-v1"):
            raise ValueError("围栏目标重试策略版本无法识别，请重新规划")
        max_attempts = plan.get("max_attempts_per_target", len(recipe.pickup_pm))
        if type(max_attempts) is not int or not 1 <= max_attempts <= len(recipe.pickup_pm):
            raise ValueError("目标尝试次数超出本轮已保存的提取配方，请重新规划")
        recovery_policy = plan.get("post_block_recovery")
        if recovery_policy not in (None, POST_BLOCK_RECOVERY):
            raise ValueError("围栏复扫修针策略版本无法识别，请重新规划")
        recover_post_blocks = recovery_policy == POST_BLOCK_RECOVERY
        recenter_policy = plan.get("scan_center_policy")
        if recenter_policy not in (None, CORRAL_RECENTER_POLICY):
            raise ValueError("围栏回中策略版本无法识别，请重新规划")
        recenter_enabled = recenter_policy == CORRAL_RECENTER_POLICY
        complete_on_empty_frame = plan.get("completion_policy") == CORRAL_COMPLETION_POLICY
        recenter_tolerance = float(plan.get("recenter_tolerance_px", RECENTER_TOLERANCE_PX))
        if not math.isfinite(recenter_tolerance) or recenter_tolerance < 0:
            raise ValueError("围栏回中容差须为非负有限像素值，请重新规划")
        active_scan_config = source.config
        tracks = [_TargetAttempts(obj) for obj in approved]
        contact_limit = (len(approved) + 1) * max_attempts
        imaging = _image_point(source)
        self.store.claim(run_id)
        target = attempt = 0
        depth_step = 0
        next_target_number = 0
        active_track = None
        verification_reference = verification_view = verification_pickup = verification_sites = None
        in_contact = False
        clean_depth_confirmed = False
        recovery_count = 0
        # Sites are in the most recently adopted frame. Keep confirmed vacancies
        # and unresolved sites rather than re-registering old source images.
        seen_sites = [_RegionSite(obj) for obj in approved]

        def record(stage, message, *, state="running", **details):
            self.store.update(run_id, state, {"stage": stage, "target": target, "attempt": attempt,
                              "message": message, **details}, expected_state="running")
            if on_progress:
                on_progress(message)

        def scan(stage, accept=None, *, replica_check=None, streak_check=None, reference_scan_id):
            ctx = {**source.grid_context, "corral_stage": stage, "corral_run_id": run_id,
                   "corral_reference_scan_id": reference_scan_id,
                   "corral_reference_policy": "pre-action-frame-v1"}
            if plan.get("region_match_policy") == REGION_MATCH_POLICY:
                ctx["corral_region_policy"] = REGION_MATCH_POLICY
            if stage == "verification" and plan.get("image_recovery_policy") == CORRAL_IMAGE_RECOVERY_POLICY:
                ctx["corral_image_recovery_policy"] = CORRAL_IMAGE_RECOVERY_POLICY
            if recenter_enabled:
                ctx.update(corral_recenter_policy=CORRAL_RECENTER_POLICY, corral_planning_scan_id=source.id)

            def report_frame(number, frame):
                stability = frame.stability or {}
                message = f"{'原区复扫' if stage == 'verification' else '操作前扫描'} · {number} 帧"
                if stability.get("image_recovery_required"):
                    message += f" · {stability.get('reason', '检出成像异常')}，先清针再复扫"
                elif stability.get("quality_gate_overridden_by_region"):
                    message += " · 成像提示已留档，目标围栏已确认，继续"
                elif stability.get("corral_streaks"):
                    label = ("大范围横向断带" if stability["corral_streaks"].get("evidence_kind") == "widespread_scanline_disturbance"
                             else "局部成片横向拖痕")
                    message += f" · 检出{label}，此帧不用于判断"
                elif stability.get("reason_code") == "multi_tip":
                    message += f" · {stability['reason']}，此帧不用于判断"
                record(stage, message, scan_id=frame.id, stable=stability.get("state") == "stable",
                       adopted=stability.get("adopted", False), review_accepted=stability.get("review_accepted"),
                       before_scan_id=reference_scan_id)

            return self._capture(active_scan_config, ctx, frame_duration_s=SOURCE_FRAME_S,
                confirmed=True, stop=stop, progress=on_progress,
                reference=source.workpoint, role=ScanRole.POST if stage == "verification" else ScanRole.PREPARATION,
                on_frame=report_frame, accept=accept, replica_check=replica_check, streak_check=streak_check)

        def clean(xy, image, *, purpose="after_pickup"):
            nonlocal in_contact, clean_depth_confirmed
            _cancelled(stop)
            self._check_pair(overview, source)
            state = self._ready(image, imaging)
            x_nm, y_nm = (value * 1e9 for value in xy)
            action = {"after_pickup": "移至裸金清针", "double_tip_recovery": "重影补清",
                      "imaging_anomaly_recovery": "成像异常补清",
                      "post_review_recovery": "复扫拦截补清"}[purpose]
            # Recording the coordinate before issuing the contact reserves it even if
            # the controller subsequently times out or the process exits mid-contact.
            record("clean", f"{action} · ({x_nm:.2f}, {y_nm:.2f}) nm · {recipe.clean_pm:g} pm",
                   xy_m=xy, depth_pm=recipe.clean_pm, purpose=purpose,
                   clean_site_policy=CLEAN_SITE_POLICY,
                   minimum_spacing_m=getattr(sites, "current_spacing_m", None))
            _cancelled(stop)
            in_contact = True
            try:
                readback = self._contact(xy, recipe.clean_pm, recipe, imaging, state, stop, cleaning=True)
            except (JunctionNotSettled, CancelledError) as error:
                if (getattr(error, "restored_before_approach", None)
                        or getattr(error, "restored_after_contact", None)):
                    in_contact = False
                raise
            in_contact = False
            clean_depth_confirmed = readback.get("depth_confirmed") is True
            message = ("清针高度未确认，反馈与成像工作点已恢复，返回原区复扫"
                       if not clean_depth_confirmed else "清针动作完成，成像工作点已恢复")
            record("clean", message, purpose=purpose, readback=readback,
                   contact_depth_confirmed=clean_depth_confirmed)
            _cancelled(stop)

        def recover_imaging(problem, observations, before, sites, *, reason=None, details=None):
            nonlocal recovery_count
            _cancelled(stop)
            images = {"before_scan_id": before.id,
                      "after_scan_id": observations[-1].id if observations else None}
            if problem == "corral_streaks":
                streaks = [frame.stability["corral_streaks"] for frame in observations]
                label = ("大范围横向断带" if all(e.get("evidence_kind") == "widespread_scanline_disturbance" for e in streaks)
                         else "成片横向拖痕")
                purpose, stop_reason = "imaging_anomaly_recovery", "corral_streaks"
                authorized = plan.get("recover_local_streaks") is True
                evidence = {"streaks": streaks}
                message = f"复扫检出{label}，准备按本轮配方补清"
            elif problem == "multi_tip":
                label, purpose, stop_reason = "重影", "double_tip_recovery", "double_tip"
                authorized = plan.get("recover_double_tip") is True
                replicas = [frame.stability["multi_tip"] for frame in observations]
                evidence = {"replicas": replicas, "matched_offsets_px": matching_tip_offset_pair(*replicas)}
                message = ("连续两张复扫在同一区域检出一致的局部重影"
                           if replicas[0].get("method") == CORRAL_LOCAL_REPLICA_METHOD else "连续两张复扫有一致重影")
            elif problem == "image_quality":
                label, purpose, stop_reason = "成像异常", "imaging_anomaly_recovery", problem
                authorized = plan.get("image_recovery_policy") == CORRAL_IMAGE_RECOVERY_POLICY
                evidence = {"image_quality": (observations[-1].preparation or {}).get("frame_quality"),
                            "blocked_reason": reason}
                message = f"{reason or '复扫检出成像异常'}，准备按本轮配方到裸金修针"
            else:
                label, purpose, stop_reason = "复扫拦截", "post_review_recovery", problem
                authorized = recover_post_blocks
                evidence = {"blocked_reason": reason, "blocked_details": details or {},
                            "frame_checks": [{"scan_id": frame.id, "stability": frame.stability,
                                              "quality": (frame.preparation or {}).get("frame_quality")}
                                             for frame in observations]}
                message = "复扫未通过核对，准备按本轮配方到裸金修针"
            record("tip_recovery", f"{message}，分子提取结果待核对", diagnosis=problem,
                   recovery_number=recovery_count + 1, recovery_policy=recovery_policy,
                   scan_ids=[f.id for f in observations], **evidence, **images)
            if not authorized or (not recover_post_blocks and recovery_count):
                reason = (f"本轮已补清一次，又检测到{label}，请检查针尖"
                          if recovery_count else f"本计划未包含{label}补清，请重新生成构筑计划")
                record("finish", reason, state="paused", stop_reason=stop_reason, **images)
                return False
            if not observations:
                record("finish", "复扫没有可核对设备视野的完整帧，未移动修针", state="paused",
                       stop_reason="no_recovery_frame", **images)
                return False
            xy = sites.next_site()
            if xy is None:
                record("finish", f"{label}需要修针，但没有满足最低 3 nm 间距的未用裸金点，请换区重扫概览",
                       state="paused", stop_reason="no_recovery_site", **images)
                return False
            recovery_count += 1
            clean(xy, observations[-1], purpose=purpose)
            message = (f"第 {recovery_count} 次补清高度未确认，反馈已恢复，返回原区重新复扫"
                       if not clean_depth_confirmed else
                       f"第 {recovery_count} 次补清完成，返回原区重新复扫")
            record("verification", message, recovery_number=recovery_count,
                   contact_depth_confirmed=clean_depth_confirmed, **images)
            return True

        def observe(previous, prior_view, frame):
            # The polygon retains its plan-relative origin for target budgets,
            # but the image registration always starts at this action's pre-frame.
            shift = tuple(b-a for a, b in zip(outline[0], prior_view[0][0], strict=True))
            prior_boundary = tuple(_shift_molecule(obj, shift) for obj in boundary)
            return self.geometry.inspect_region(previous, frame, prior_view[0],
                tolerance_px=self.tolerance_px, boundary_molecules=prior_boundary)

        def record_view(frame, stage, view, previous):
            mapped, _, occupants = view
            evidence = getattr(self.geometry, "region_evidence", lambda key: {})(frame.id)
            if evidence:
                frame.preparation = {**(frame.preparation or {}), "corral_region": evidence}
            detail = (f" · 边界 {evidence['boundary_confirmed']}/{evidence['boundary_total']}"
                      if evidence.get("verified") else "")
            record("region", f"边界内识别到 {len(occupants)} 颗分子{detail}", scan_id=frame.id, scan_stage=stage,
                   outline_px=[list(p) for p in mapped], remaining_count=len(occupants),
                   occupied_centers_px=[m.center for m in occupants], before_scan_id=previous.id, evidence=evidence)
            return evidence

        def choose(frame, view, assignments):
            mapped, neighbors, occupied = view
            # region_pickup chooses the inward end; an inaccessible molecule can
            # become accessible after another interior molecule has been removed.
            last_reason = "围栏内未找到安全落点"
            center = region_center(mapped)
            for obj in sorted(occupied, key=lambda m: (math.dist(m.center, center), -m.score)):
                track = assignments[obj]
                if track is None or track.count >= max_attempts:
                    continue
                try:
                    end, point = region_pickup(frame, obj, mapped, offset_nm, neighbors=neighbors)
                except ValueError as error:
                    last_reason = str(error)
                    continue
                return (obj, end, point), track
            raise CorralTargetUnresolved(last_reason)

        def remember(chosen):
            for i, site in enumerate(seen_sites):
                if not site.vacant and site.molecule == chosen[0]:
                    seen_sites[i] = _RegionSite(site.molecule, chosen[2])
                    return
            raise CorralTargetUnresolved("当前目标缺少采用帧中的位置证据")

        def acquire_view(stage, previous, prior_view, pickup=None, *, reference_sites=None):
            """Adopt a frame confirming the target fence and its current occupants."""
            nonlocal active_scan_config
            # Freeze all reference evidence across the five attempts, extra tip
            # repairs and rechecks of the same contact. Rejected frames never
            # become a comparison reference.
            sites_before = tuple(seen_sites) if reference_sites is None else reference_sites
            recovered = False
            recenter_attempted = False
            recenter_source_id = None
            while True:
                adopted = None
                adopted_sites = None
                last_reason = "未取得可靠的围栏复扫"

                def check(number, frame):
                    nonlocal adopted, adopted_sites, last_reason
                    try:
                        view = observe(previous, prior_view, frame)
                    except CorralRegionUnresolved as error:
                        last_reason = str(error)
                        region_evidence = getattr(self.geometry, "region_evidence", lambda key: {})(frame.id)
                        if region_evidence:
                            frame.preparation = {**(frame.preparation or {}), "corral_region": region_evidence}
                        record("region", last_reason, scan_id=frame.id, scan_stage=stage, decision="uncertain",
                               before_scan_id=previous.id, evidence=region_evidence)
                        return False
                    # Storage/notification errors must propagate, rather than
                    # being mistaken for image evidence that cleaning can fix.
                    region_evidence = record_view(frame, stage, view, previous)
                    height_registration = {"registration": region_evidence} if region_evidence.get("verified") else {}
                    area, neighbors, occupants = view
                    if complete_on_empty_frame and not occupants:
                        completion = region_evidence.get("completion", {})
                        if not completion.get("confirmed"):
                            last_reason = ("圈内未检出可提取分子，但尚未在同一张图完整确认全部边界和内部区域，继续复扫")
                            record("region", last_reason, scan_id=frame.id, scan_stage=stage,
                                   before_scan_id=previous.id, decision="completion_unconfirmed",
                                   evidence=region_evidence)
                            return False
                        adopted = view, None
                        adopted_sites = []
                        return True
                    retry_obj = None
                    height_checks = []
                    shift = tuple(b-a for a, b in zip(prior_view[0][0], area[0], strict=True))
                    next_sites = []
                    projected_sites = tuple(_shift_molecule(site.molecule, shift) for site in sites_before)
                    visible = _visible_region_sites(sites_before, projected_sites, occupants)
                    for i, (site, projected) in enumerate(zip(sites_before, projected_sites, strict=True)):
                        # Orientation may change. A nearby detected occupant is
                        # positive presence evidence, not a new vacancy.
                        if i in visible:
                            continue  # Current detections are added once below.
                        point = (PixelPoint(site.pickup.u+shift[0], site.pickup.v+shift[1])
                                 if site.pickup is not None else None)
                        vacant = site.vacant
                        if not vacant:
                            try:
                                evidence = self.geometry.compare(previous, frame, site.molecule,
                                    pickup=site.pickup, tolerance_px=self.tolerance_px, occupancy_outline=prior_view[0],
                                    **height_registration)
                            except ValueError as error:
                                last_reason = f"分子未被检出，操作前后原位高度无法核对：{error}"
                                record("result", last_reason, before_scan_id=previous.id,
                                       after_scan_id=frame.id, decision="uncertain")
                                if not occupants:
                                    return False
                                evidence = {"decision": "uncertain", "reason": str(error)}
                            height_checks.append({"before_scan_id": previous.id, "center_px": site.molecule.center,
                                                  "decision": evidence["decision"], "drop_length_nm": evidence.get("drop_length_nm")})
                            vacant = evidence["decision"] == "removed"
                            # While other targets remain, keep unresolved sites
                            # as unresolved. They must never become a vacancy
                            # merely because the model missed them again.
                            if not vacant and not occupants:
                                last_reason = "未检出分子的原位高度尚未确认空缺。" + evidence["reason"]
                                record("result", last_reason, before_scan_id=previous.id, after_scan_id=frame.id,
                                       decision="uncertain", evidence=evidence)
                                return False
                        next_sites.append(_RegionSite(projected, point, vacant))
                    next_sites.extend(_RegionSite(obj) for obj in occupants)
                    if (occupants and pickup is not None and clean_depth_confirmed
                            and active_track is not None and active_track.count < max_attempts):
                        obj, end, point = pickup
                        similar = [m for m in occupants if _same_pose(obj, m, prior_view[0], area)]
                        if len(similar) == 1:
                            candidate = similar[0]
                            try:
                                evidence = self.geometry.compare(previous, frame, obj, pickup=point,
                                                                 tolerance_px=self.tolerance_px, **height_registration)
                                next_end, next_point = region_pickup(frame, candidate, area, offset_nm,
                                                                    neighbors=neighbors)
                            except ValueError as error:
                                record("retry_reset", f"本次不增加提取深度：{error}；按当前图重新选首档目标",
                                       before_scan_id=previous.id, after_scan_id=frame.id)
                            else:
                                # Deeper contact still requires the same verified end.
                                # A first-depth attempt at a freshly located molecule
                                # does not need to assert that the old pickup survived.
                                shift = tuple(b-a for a, b in zip(prior_view[0][0], area[0], strict=True))
                                expected_end = tuple(a+b for a, b in zip(obj.ends[end], shift, strict=True))
                                retained = evidence["decision"] == "present"
                                ridge = evidence.get("retained_bridge")
                                ridge_reason = None
                                if not retained and ridge:
                                    try:
                                        found, found_end, _ = self.geometry.locate_with_evidence(
                                            previous, frame, obj, end, offset_nm=offset_nm,
                                            post_clean_targets=(obj,), retained_bridge=ridge)
                                    except ValueError as error:
                                        ridge_reason = str(error)
                                    else:
                                        retained = found == candidate and found_end == next_end
                                if (retained and math.dist(expected_end, candidate.ends[next_end])
                                        <= SAME_POSE_FRACTION*math.dist(*obj.ends)):
                                    height_checks.append({"before_scan_id": previous.id, "center_px": obj.center,
                                                          "retained_fraction": evidence.get("retained_fraction"),
                                                          "decision": "present", "retained_bridge": ridge})
                                    retry_obj = candidate, next_end, next_point
                                else:
                                    reason = ridge_reason or "原位高度或内侧端未支持继续加深"
                                    record("retry_reset", f"{reason}；按当前图重新选首档目标",
                                           before_scan_id=previous.id, after_scan_id=frame.id, evidence=evidence)
                        elif similar:
                            record("retry_reset", "原目标身份不唯一，本次不加深，按当前图选择其他可确认目标",
                                   before_scan_id=previous.id, after_scan_id=frame.id)
                    # New plans use this regional observation after at least two
                    # baseline captures, or on any single post frame. Image-only
                    # diagnostics do not veto the confirmed fence and occupants.
                    if height_checks:
                        record("region_evidence", "核对已观察位置的原位高度", scan_id=frame.id,
                               scan_stage=stage, height_checks=height_checks)
                    adopted = view, retry_obj
                    adopted_sites = next_sites
                    return True

                after_contact = stage == "verification"
                try:
                    frame = scan(stage, check,
                        replica_check=against_reference(previous) if after_contact else None,
                        streak_check=against_reference(previous, corral_streak_evidence) if after_contact else None,
                        reference_scan_id=previous.id)
                    if adopted is None:
                        raise StableScanFailure(last_reason, (frame,))
                    finished_on_frame = complete_on_empty_frame and not adopted[0][2]
                    if after_contact and recenter_enabled and not finished_on_frame:
                        area = adopted[0][0]
                        offset = tuple(float(b-a) for a, b in zip(outline[0], area[0], strict=True))
                        residual = math.hypot(*offset)
                        if not recenter_attempted and residual > recenter_tolerance:
                            try:
                                corrected, offset = recentered_corral_config(frame.config, area, outline, overview.config)
                            except ValueError as error:
                                record("recenter", str(error), decision="kept_current_field", before_scan_id=previous.id,
                                       after_scan_id=frame.id, offset_px=offset)
                            else:
                                _cancelled(stop)
                                self._ready(frame, imaging)
                                _cancelled(stop)
                                # The first image locates the fence. Only a new
                                # measured frame can authorise pickup in the changed field.
                                frame.preparation["corral_recenter"] = {
                                    "stage": "localization_only", "control_adopted": False,
                                    "offset_px": list(offset), "next_center_m": [corrected.center_x, corrected.center_y]}
                                self.scans.repository.update_preparation(frame)
                                record("recenter", f"围栏偏移 ({offset[0]:+.2f}, {offset[1]:+.2f}) px，调整扫描中心并回中复扫",
                                       decision="center_requested", before_scan_id=previous.id, after_scan_id=frame.id,
                                       offset_px=offset, old_center_m=[frame.config.center_x, frame.config.center_y],
                                       new_center_m=[corrected.center_x, corrected.center_y],
                                       target_outline_px=[list(p) for p in outline])
                                sites.exclude_scan_field(corrected)
                                active_scan_config = corrected
                                recenter_attempted = True
                                recenter_source_id = frame.id
                                continue
                        frame.preparation["corral_recenter"] = {
                            "stage": "center_verified" if recenter_attempted else "kept_current_field",
                            "control_adopted": True, "offset_px": list(offset),
                            "localization_scan_id": recenter_source_id,
                            "center_m": [frame.config.center_x, frame.config.center_y]}
                        self.scans.repository.update_preparation(frame)
                        if recenter_attempted:
                            record("recenter", f"回中复扫核对通过，剩余偏移 ({offset[0]:+.2f}, {offset[1]:+.2f}) px，继续原计划",
                                   decision="center_verified", before_scan_id=previous.id, after_scan_id=frame.id,
                                   localization_scan_id=recenter_source_id, offset_px=offset,
                                   center_m=[frame.config.center_x, frame.config.center_y])
                    seen_sites[:] = adopted_sites
                    return frame, *adopted
                except StableScanFailure as error:
                    _cancelled(stop)
                    if after_contact and error.image_recovery_required:
                        if recover_imaging("image_quality", error.scans[-1:], previous, sites,
                                           reason=error.scans[-1].stability.get("reason")):
                            recovered = True
                            recenter_attempted = False
                            recenter_source_id = None
                            continue
                        return None
                    problem = error.persistent_tip_problem
                    if after_contact and problem in ("multi_tip", "corral_streaks"):
                        observations = error.scans[-1:] if problem == "corral_streaks" else error.scans[-2:]
                        if recover_imaging(problem, observations, previous, sites):
                            recovered = True
                            recenter_attempted = False
                            recenter_source_id = None
                            continue
                        return None
                    # Failed replica confirmation cannot be reclassified as a generic cleaning request.
                    unconfirmed_replica = any((s.stability or {}).get("reason_code") == "multi_tip"
                                              for s in error.scans)
                    if after_contact and recover_post_blocks and not unconfirmed_replica:
                        if recover_imaging("region_unconfirmed", error.scans, previous, sites,
                                           reason=f"{last_reason}。{error}"):
                            recovered = True
                            recenter_attempted = False
                            recenter_source_id = None
                            continue
                        return None
                    reason = f"补清后复扫未获可靠结论。{last_reason}" if recovered else last_reason
                    record("finish", f"{reason}。{error}", state="paused", stop_reason="region_unconfirmed",
                           before_scan_id=previous.id, scan_ids=[f.id for f in error.scans],
                           after_scan_id=error.scans[-1].id if error.scans else None)
                    return None

        try:
            with self.device.corral_access():
                sites = CorralCleanSites(overview, source.config,
                                         self.store.used_clean_sites(self.device.corral_coordinate_id))
                current = acquire_view("baseline", source, (outline, (), approved))
                contacts = 0
                while current is not None:
                    _cancelled(stop)
                    before, view, retry = current
                    if not view[2]:
                        message = ("复扫完整确认全部边界分子，围栏内部没有其他分子，构筑成功"
                                   if complete_on_empty_frame else "稳定复扫确认边界保留、区域内已清空")
                        record("pattern", message, state="completed",
                               decision="empty", remaining_count=0, outline_px=[list(p) for p in view[0]],
                                completion_policy=plan.get("completion_policy"),
                               before_scan_id=verification_reference.id if verification_reference is not None else source.id,
                               after_scan_id=before.id, plan_scan_id=source.id)
                        return "completed"
                    assignments, uncertain = _associate_targets(view[2], view[0], outline, tracks)
                    # The budget grows only when another independently located
                    # target is observed inside this same protected boundary.
                    contact_limit = max(contact_limit, (len(tracks) + 1) * max_attempts)
                    for obj, tracked in assignments.items():
                        if tracked is not None and tracked.count >= max_attempts and not tracked.skip_recorded:
                            tracked.skip_recorded = True
                            record("target_skipped", f"目标 {tracked.number} 已尝试 {tracked.count} 次仍在，本轮跳过并换其他目标",
                                   target=tracked.number, attempt=tracked.count, total_attempts=tracked.count,
                                   max_attempts=max_attempts, center_px=obj.center, after_scan_id=before.id,
                                   skip_reason="attempts_exhausted")
                    available = [(obj, tracked) for obj, tracked in assignments.items()
                                 if tracked is not None and tracked.count < max_attempts]
                    if not available:
                        exhausted = all(tracked is not None and tracked.count >= max_attempts
                                        for tracked in assignments.values())
                        remaining = [{"center_px": obj.center, "target": tracked.number if tracked else None,
                                      "attempts": tracked.count if tracked else None}
                                     for obj, tracked in assignments.items()]
                        if not exhausted and recover_post_blocks and verification_reference is not None:
                            if recover_imaging("target_identity_unconfirmed", (before,), verification_reference, sites,
                                    reason="剩余目标身份无法唯一确认",
                                    details={"ambiguous_centers_px": uncertain, "remaining_targets": remaining}):
                                current = acquire_view("verification", verification_reference,
                                                       verification_view, verification_pickup,
                                                       reference_sites=verification_sites)
                                continue
                            return "paused"
                        record("finish", (f"所有剩余目标均已达到各自 {max_attempts} 次尝试上限，本轮结束，围栏尚未清空"
                                           if exhausted else "剩余目标身份无法唯一确认，保留未完成目标后暂停"),
                               state="paused", stop_reason="targets_exhausted" if exhausted else "target_identity_unconfirmed",
                               remaining_count=len(view[2]), after_scan_id=before.id,
                               ambiguous_centers_px=uncertain,
                               remaining_targets=remaining)
                        return "paused"
                    if contacts >= contact_limit:
                        record("finish", f"已达本区 {contact_limit} 次提取上限，区内仍有分子", state="paused",
                               stop_reason="contact_limit", remaining_count=len(view[2]), after_scan_id=before.id)
                        return "paused"
                    deeper = (retry is not None and active_track is not None
                              and assignments.get(retry[0]) is active_track and active_track.count < max_attempts)
                    if deeper:
                        obj, end, point = retry
                        tracked = active_track
                        depth_step += 1
                    else:
                        try:
                            (obj, end, point), tracked = choose(before, view, assignments)
                        except CorralTargetUnresolved as error:
                            if recover_post_blocks and verification_reference is not None:
                                if recover_imaging("no_safe_target", (before,), verification_reference, sites,
                                                   reason=str(error)):
                                    current = acquire_view("verification", verification_reference,
                                                           verification_view, verification_pickup,
                                                           reference_sites=verification_sites)
                                    continue
                                return "paused"
                            record("finish", str(error), state="paused", stop_reason="no_safe_target",
                                   remaining_count=len(view[2]), after_scan_id=before.id)
                            return "paused"
                        depth_step = 0
                    if not tracked.number:
                        next_target_number += 1
                        tracked.number = next_target_number
                    active_track = tracked
                    target, attempt = tracked.number, tracked.count + 1
                    remember((obj, end, point))
                    clean_xy = sites.next_site()
                    if clean_xy is None:
                        record("finish", "没有满足最低 3 nm 间距的未用裸金点，请换区重扫概览",
                               state="paused", stop_reason="no_clean_site")
                        return "paused"
                    site = pixel_to_stm(point, before.config)
                    xy, depth = (site.x, site.y), recipe.pickup_pm[depth_step]
                    state = self._ready(before, imaging)
                    _cancelled(stop)
                    record("pickup", f"区内目标 {target} · 第 {attempt}/{max_attempts} 次 · 提取 {depth:g} pm", xy_m=xy, depth_pm=depth,
                           pickup_px=(point.u, point.v), selected_end=end, offset_nm=offset_nm,
                           target_corners_px=obj.corners, before_scan_id=before.id,
                           remaining_count=len(view[2]), contact_count=contacts+1, contact_limit=contact_limit,
                           total_attempts=attempt, max_attempts=max_attempts, depth_step=depth_step+1)
                    in_contact = True
                    try:
                        pickup = self._contact(xy, depth, recipe, imaging, state, stop)
                    except (JunctionNotSettled, CancelledError) as error:
                        if (getattr(error, "restored_before_approach", None)
                                or getattr(error, "restored_after_contact", None)):
                            in_contact = False
                        raise
                    contacts += 1
                    tracked.count = attempt
                    depth_confirmed = pickup.get("depth_confirmed") is True
                    record("pickup", ("提取高度未确认，反馈已恢复，按复扫结果继续"
                                      if not depth_confirmed else "提取动作完成，反馈已恢复"),
                           readback=pickup, contact_depth_confirmed=depth_confirmed)
                    clean(clean_xy, before)
                    verification_reference, verification_view = before, view
                    # An unconfirmed pickup still consumes an attempt, but must
                    # not authorize a deeper contact from that uncertain depth.
                    verification_pickup = (obj, end, point) if depth_confirmed else None
                    verification_sites = tuple(seen_sites)
                    current = acquire_view("verification", verification_reference, verification_view, verification_pickup,
                                           reference_sites=verification_sites)
                    if current is not None:
                        frame, measured, retained = current
                        if retained:
                            outcome, reason = "present", "同一位置、朝向及内侧端经复扫和原位高度核对仍在"
                        elif measured[2]:
                            outcome, reason = "occupied", "区内仍有分子，将按最新位置从首档提取"
                        else:
                            outcome, reason = "empty", "区域已空"
                        record("result", reason, decision=outcome, remaining_count=len(measured[2]),
                               before_scan_id=before.id, after_scan_id=frame.id)
                return "paused"
        except Exception as error:
            if in_contact or isinstance(error, (ConnectionError, TimeoutError, OSError)):
                state = "hardware_uncertain"
            elif isinstance(error, CancelledError):
                state = "cancelled"
            elif isinstance(error, (JunctionNotSettled, CorralTargetUnresolved)):
                state = "paused"
            else:
                state = "failed"
            details = {}
            if hasattr(error, "tip_lift_evidence"):
                details["contact"] = error.tip_lift_evidence
            if hasattr(error, "contact_hold"):
                details["contact_hold"] = error.contact_hold
            if hasattr(error, "height_check"):
                details["height_check"] = error.height_check
            if hasattr(error, "restored_before_approach"):
                details["restored_before_approach"] = error.restored_before_approach
                details["samples"] = getattr(error, "samples", [])
            if hasattr(error, "restored_after_contact"):
                details["restored_after_contact"] = error.restored_after_contact
            record("error", str(error), state=state, **details)
            if state == "paused":
                return state
            raise
