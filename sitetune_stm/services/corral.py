"""Clear the interior of a protected molecular boundary, with stable imaging between pickups."""
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from threading import Event
from uuid import uuid4

import numpy as np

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
    CORRAL_RECENTER_POLICY, RECENTER_TOLERANCE_PX, expected_corral_offset, recentered_corral_config,
)
from sitetune_stm.science.corral_region import (
    CORRAL_COMPLETION_POLICY, REGION_MATCH_POLICY, MIN_BOUNDARY_FRACTION, CorralRegionUnresolved,
)
from sitetune_stm.ai.double_tip import DOUBLE_TIP_METHOD, bundled_double_tip
from sitetune_stm.services.scan_service import (
    StableScanFailure, apply_imaging_workpoint, TIP_PROBLEM_LABELS,
)


PICKUP_DEPTHS_PM = (-400., -430., -460., -490., -500.)
SAME_POSE_FRACTION = .12  # endpoint error relative to the measured molecular length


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
class CorralRecipe(CleanRecipe):
    pickup_pm: tuple[float, ...] = PICKUP_DEPTHS_PM

    def __post_init__(self):
        super().__post_init__()
        steps = tuple(float(v) for v in self.pickup_pm)
        if (not 1 <= len(steps) <= 5 or any(not -500 <= v < 0 for v in steps)
                or any(b >= a for a, b in zip(steps, steps[1:]))):
            raise ValueError("提取深度须逐档增加，最多五档，最大下降幅度为 500 pm")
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
                raise ValueError("设备已重连或粗移位置已改变，请重扫围栏概览")
            self.store.assert_coordinate_current(datetime.fromisoformat(context["overview_started_at"]))
            if self.scans.repository.session_id != self.store.session_id:
                raise RuntimeError("当前会话已切换，已停止围栏任务")
            return True

        post_review = role is ScanRole.POST and context.get("corral_stage") == "verification"
        settings = self.scan_settings
        duration = settings.overview_s if context["corral_stage"] == "overview" else settings.local_s
        return self.scans.acquire_stable(config, settings.tolerance_px,
            frame_duration_s=duration, max_frames=settings.max_frames,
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
            raise ValueError("请使用本次连接、同一坐标组连续扫描确认稳定的围栏实扫图")
        self.store.assert_coordinate_current(datetime.fromisoformat(ctx["overview_started_at"]))
        return ctx

    def acquire_source(self, overview, center_nm, *, operator_confirmed, cancel_event=None,
                       on_progress=None, cell_id=None, on_preview=None, imaging=None):
        self.store.assert_idle()
        ctx = self._live_scan(overview, "overview")
        if not _point_in_frame(center_nm, overview.config, SOURCE_NM / 2):
            raise ValueError("整个组装区须位于概览内")
        config = ScanConfig.from_nanometres(*center_nm, SOURCE_NM, SOURCE_NM, MAP_PIXELS, MAP_PIXELS, ("Z",))
        context = {**ctx, "sample_map_kind": "corral", "corral_stage": "source", "overview_scan_id": overview.id}
        if cell_id is not None:
            context["corral_cell_id"] = str(cell_id)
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
            raise ValueError("组装区须来自当前概览")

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
            raise ValueError("请选择有效配方及非负的中心偏移")
        boundary = tuple(boundary_molecules)
        observed = self.detect(source)
        if len(set(boundary)) != len(boundary) or any(m not in observed for m in boundary):
            raise ValueError("边界必须由当前实扫图上的不同分子组成")
        outline = boundary_outline(boundary)
        for xy in outline:
            pixel_to_stm(PixelPoint(*xy), source.config)
        _, _, occupants = self.geometry.inspect_region(source, source, outline,
            tolerance_px=self.scan_settings.tolerance_px, boundary_molecules=boundary)
        tip_model = bundled_double_tip()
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
            raise ValueError("会话或设备坐标已改变，请重新扫描")
        return self.contact.ready(image, imaging)

    def run(self, run_id, *, operator_confirmed, cancel_event=None, on_progress=None):
        if operator_confirmed is not True:
            raise PermissionError("请确认本次围栏位置、提取与清针配方")
        stop = cancel_event or Event()
        _cancelled(stop)
        plan = self.store.get(run_id)["plan"]
        if plan.get("mode") != "clear_region":
            raise ValueError("旧计划只供查看，请选择闭合的边界分子并重新规划。")
        auto_clean = plan.get("auto_clean") is True
        if auto_clean and (plan.get("tip_review_profile") != DOUBLE_TIP_METHOD
                           or plan.get("tip_model_sha256") != bundled_double_tip().sha256):
            raise ValueError("自动补清判据已更新，请核对清针设置并重新生成围栏计划。")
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
        if "scan_settings" not in plan:
            raise ValueError("请按当前扫描和清针设置重新生成计划。旧计划可在记录中查看。")
        self.scan_settings = ScanSettings(**plan["scan_settings"])
        self.scan_settings.validate_timeout(self.device.connection.scan_timeout_ms)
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
        verification_reference = None
        in_contact = False
        clean_depth_confirmed = False

        # Sites are in the most recently adopted frame. Keep confirmed vacancies
        # and unresolved sites rather than re-registering old source images.
        seen_sites = [_RegionSite(obj) for obj in approved]

        def protect_recentered_field(config, offset_px):
            # Include residual motion when the overview limits the centre correction.
            center = region_center(outline)
            planned = pixel_to_stm(PixelPoint(*center), source.config)
            observed = pixel_to_stm(PixelPoint(*(center + offset_px)), config)
            sites.exclude_scan_field(config, sample_shift_m=(observed.x-planned.x, observed.y-planned.y))

        def record(stage, message, *, state="running", **details):
            self.store.update(run_id, state, {"stage": stage, "target": target, "attempt": attempt,
                              "message": message, **details}, expected_state="running")
            if on_progress:
                on_progress(message)

        def scan(stage, accept=None, *, streak_reference=None, reference_scan_id):
            ctx = {**source.grid_context, "corral_stage": stage, "corral_run_id": run_id,
                   "corral_reference_scan_id": reference_scan_id,
                   "corral_reference_policy": "pre-action-frame-v1"}
            if plan.get("region_match_policy") == REGION_MATCH_POLICY:
                ctx["corral_region_policy"] = REGION_MATCH_POLICY

            if recenter_enabled:
                ctx.update(corral_recenter_policy=CORRAL_RECENTER_POLICY, corral_planning_scan_id=source.id)

            def report_frame(number, frame):
                stability = frame.stability or {}
                message = f"{'原区复扫' if stage == 'verification' else '操作前扫描'} · {number} 帧"
                if stability.get("quality_gate_overridden_by_region"):
                    message += " · 周期位移有歧义，已按围栏边界核对"
                elif stability.get("reason_code") == "multi_tip":
                    message += f" · {stability['reason']}，此帧不用于判断"
                elif stability.get("corral_streaks"):
                    label = ("大范围横向断带" if stability["corral_streaks"].get("evidence_kind") == "widespread_scanline_disturbance"
                             else "局部成片横向拖痕")
                    message += f" · 检出{label}，此帧不用于判断"
                record(stage, message, scan_id=frame.id, stable=stability.get("state") == "stable",
                       adopted=stability.get("adopted", False), review_accepted=stability.get("review_accepted"),
                       before_scan_id=reference_scan_id)

            return self._capture(active_scan_config, ctx,
                confirmed=True, stop=stop, progress=on_progress,
                reference=source.workpoint, role=ScanRole.POST if stage == "verification" else ScanRole.PREPARATION,
                on_frame=report_frame, accept=accept, streak_reference=streak_reference)

        def clean(xy, image, *, purpose="after_pickup"):
            nonlocal in_contact, clean_depth_confirmed
            _cancelled(stop)
            self._check_pair(overview, source)
            state = self._ready(image, imaging)
            x_nm, y_nm = (value * 1e9 for value in xy)
            action = "移至裸金清针" if purpose == "after_pickup" else "异常复扫后裸金清针"
            # Recording the coordinate before issuing the contact reserves it even if
            # the controller subsequently times out or the process exits mid-contact.
            record("clean", f"{action} · ({x_nm:.2f}, {y_nm:.2f}) nm · {recipe.clean_pm:g} pm",
                   xy_m=xy, depth_pm=recipe.clean_pm, purpose=purpose,
                   clean_site_policy=CLEAN_SITE_POLICY,
                   minimum_spacing_m=getattr(sites, "current_spacing_m", None))
            _cancelled(stop)
            in_contact = True
            try:
                readback = self.contact.perform(xy, recipe.clean_pm, recipe, imaging, state, stop, cleaning=True)
            except (JunctionNotSettled, CancelledError) as error:
                if (getattr(error, "restored_before_approach", None)
                        or getattr(error, "restored_after_contact", None)):
                    in_contact = False
                raise
            in_contact = False
            clean_depth_confirmed = readback.get("depth_confirmed") is True
            message = ("清针高度未确认，反馈与成像工作点已恢复"
                       if not clean_depth_confirmed else "清针动作完成，成像工作点已恢复")
            record("clean", message, purpose=purpose, readback=readback,
                   contact_depth_confirmed=clean_depth_confirmed)
            _cancelled(stop)

        def recover_imaging(problem, observations, before):
            """Spend at most one optional cleaning per Start, never on a recognition failure."""
            label = TIP_PROBLEM_LABELS[problem]
            context = {"before_scan_id": before.id, "after_scan_id": observations[-1].id,
                       "scan_ids": [s.id for s in observations], "diagnosis": problem}
            if not auto_clean or self._recovery_used:
                reason = "本轮已清针一次" if self._recovery_used else "自动清针未开启"
                record("finish", f"{label}，{reason}，已暂停", state="paused", stop_reason=problem, **context)
                return False
            xy = sites.next_site()
            if xy is None:
                record("finish", "没有可用的未用裸金点，请重扫概览", state="paused",
                       stop_reason="no_recovery_site", **context)
                return False
            self._recovery_used = True
            record("tip_recovery", f"{label}，移至裸金清针", recovery_number=1, **context)
            clean(xy, observations[-1], purpose="imaging_anomaly_recovery")
            if not clean_depth_confirmed:
                record("finish", "补清高度未能核实，已暂停", state="paused",
                       stop_reason="unconfirmed_clean_depth", **context)
                return False
            record("verification", "已恢复成像工作点，返回原区复扫", recovery_number=1,
                   contact_depth_confirmed=clean_depth_confirmed, **context)
            return True

        def observe(previous, prior_view, frame):
            # The polygon retains its plan-relative origin for target budgets,
            # but the image registration always starts at this action's pre-frame.
            shift = tuple(b-a for a, b in zip(outline[0], prior_view[0][0], strict=True))
            prior_boundary = tuple(_shift_molecule(obj, shift) for obj in boundary)
            return self.geometry.inspect_region(previous, frame, prior_view[0],
                tolerance_px=self.scan_settings.tolerance_px, boundary_molecules=prior_boundary)

        def record_view(frame, stage, view, previous, evidence):
            mapped, _, occupants = view
            detail = (f" · 边界 {evidence['boundary_confirmed']}/{evidence['boundary_total']}"
                      if evidence.get("verified") else "")
            record("region", f"边界内识别到 {len(occupants)} 颗分子{detail}", scan_id=frame.id, scan_stage=stage,
                   outline_px=[list(p) for p in mapped], remaining_count=len(occupants),
                   occupied_centers_px=[m.center for m in occupants], before_scan_id=previous.id, evidence=evidence)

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
            # Freeze all reference evidence across attempts, extra tip
            # repairs and rechecks of the same contact. Rejected frames never
            # become a comparison reference.
            sites_before = tuple(seen_sites) if reference_sites is None else reference_sites
            recovered = False
            expected_offset = None
            locator = None
            # A fresh scan ID is assigned even when the device repeats a buffer.
            # Neither a pre-contact image nor a locator may authorise another pickup.
            reference_frames = [previous]
            while True:
                adopted = None
                adopted_sites = None
                recenter_request = None
                last_reason = "未取得可靠的围栏复扫"

                def request_recenter(frame, area, *, clipped=False):
                    nonlocal recenter_request
                    corrected, delta = recentered_corral_config(frame.config, area, outline, overview.config)
                    residual = expected_corral_offset(frame.config, corrected, delta)
                    # Near an overview edge the planned pixel position may be
                    # unreachable. Do not repeatedly rescan for a tiny adjustment.
                    if not clipped and math.dist(residual, delta) <= recenter_tolerance:
                        return False
                    recenter_request = corrected, delta, residual
                    frame.preparation["corral_recenter"] = {
                        "stage": "localization_only", "control_adopted": False, "offset_px": delta,
                        "expected_offset_px": residual, "next_center_m": [corrected.center_x, corrected.center_y]}
                    return True

                def check(number, frame):
                    nonlocal adopted, adopted_sites, last_reason
                    if any(frame.id == old.id or np.array_equal(frame.channels["Z"], old.channels["Z"])
                           for old in reference_frames):
                        last_reason = "扫描返回旧帧，等待新的独立扫描"
                        record("region", last_reason, scan_id=frame.id, scan_stage=stage,
                               decision="duplicate_frame", before_scan_id=previous.id)
                        return False
                    try:
                        view = observe(previous, prior_view, frame)
                    except CorralRegionUnresolved as error:
                        last_reason = str(error)
                        region_evidence = self.geometry.region_evidence(frame.id)
                        if region_evidence:
                            frame.preparation = {**(frame.preparation or {}), "corral_region": region_evidence}
                        record("region", last_reason, scan_id=frame.id, scan_stage=stage, decision="uncertain",
                               before_scan_id=previous.id, evidence=region_evidence)
                        field = region_evidence.get("field_match", {})
                        if recenter_enabled and expected_offset is None and field.get("verified"):
                            # A clipped wall is a search hint only. Project from the last
                            # accepted pre-contact frame, never from a rejected rescan.
                            dx, dy = field["shift_px"]
                            projected = [(x+dx, y+dy) for x, y in prior_view[0]]
                            outside = any(not (0 <= x <= frame.config.pixels_x-1 and 0 <= y <= frame.config.pixels_y-1)
                                          for x, y in projected)
                            if outside or math.dist(projected[0], outline[0]) > recenter_tolerance:
                                try:
                                    return request_recenter(frame, projected, clipped=outside)
                                except ValueError as error:
                                    last_reason = str(error)
                        return False
                    # Storage/notification errors must propagate, rather than
                    # being mistaken for image evidence that cleaning can fix.
                    region_evidence = self.geometry.region_evidence(frame.id)
                    frame.preparation = {**(frame.preparation or {}), "corral_region": region_evidence}
                    height_registration = {"registration": region_evidence} if region_evidence.get("verified") else {}
                    area, neighbors, occupants = view
                    offset = tuple(float(b-a) for a, b in zip(outline[0], area[0], strict=True))
                    if expected_offset is not None:
                        if (math.dist(offset, expected_offset) > recenter_tolerance
                                or not region_evidence.get("verified")
                                or not region_evidence.get("field_match", {}).get("verified")):
                            last_reason = "回中复扫与预计围栏位置不一致，不能继续提取"
                            record("recenter", last_reason, decision="center_unconfirmed",
                                   before_scan_id=previous.id, after_scan_id=frame.id,
                                   offset_px=offset, expected_offset_px=expected_offset)
                            return False
                    record_view(frame, stage, view, previous, region_evidence)
                    if recenter_enabled and expected_offset is None and math.hypot(*offset) > recenter_tolerance and (
                            occupants or not region_evidence.get("completion", {}).get("confirmed")):
                        try:
                            if request_recenter(frame, area):
                                return True
                        except ValueError as error:
                            last_reason = str(error)
                            return False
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
                                    pickup=site.pickup, tolerance_px=self.scan_settings.tolerance_px, occupancy_outline=prior_view[0],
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
                                                                 tolerance_px=self.scan_settings.tolerance_px, **height_registration)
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
                    if height_checks:
                        record("region_evidence", "核对已观察位置的原位高度", scan_id=frame.id,
                               scan_stage=stage, height_checks=height_checks)
                    adopted = view, retry_obj
                    adopted_sites = next_sites
                    return True

                after_contact = stage == "verification"
                try:
                    frame = scan(stage, check,
                        streak_reference=previous if after_contact else None,
                        reference_scan_id=previous.id)
                    if recenter_request is not None:
                        corrected, offset, expected_offset = recenter_request
                        _cancelled(stop)
                        self._ready(frame, imaging)
                        _cancelled(stop)
                        record("recenter", f"围栏偏移 ({offset[0]:+.1f}, {offset[1]:+.1f}) px，仅定位，调整中心后重新实扫",
                               decision="center_requested", before_scan_id=previous.id, after_scan_id=frame.id,
                               offset_px=offset, expected_offset_px=expected_offset,
                               old_center_m=[frame.config.center_x, frame.config.center_y],
                               new_center_m=[corrected.center_x, corrected.center_y],
                               target_outline_px=[list(p) for p in outline])
                        protect_recentered_field(corrected, expected_offset)
                        active_scan_config = corrected
                        locator = frame
                        reference_frames.append(frame)
                        pickup = None  # Do not deepen a contact across a field relocation.
                        continue
                    if adopted is None:
                        raise StableScanFailure(last_reason, (frame,))
                    if recenter_enabled and (after_contact or expected_offset is not None):
                        area = adopted[0][0]
                        offset = tuple(float(b-a) for a, b in zip(outline[0], area[0], strict=True))
                        frame.preparation["corral_recenter"] = {
                            "stage": "center_verified" if expected_offset is not None else "kept_current_field",
                            "control_adopted": True, "offset_px": list(offset),
                            "expected_offset_px": expected_offset,
                            "localization_scan_id": locator.id if locator is not None else None,
                            "center_m": [frame.config.center_x, frame.config.center_y]}
                        self.scans.repository.update_preparation(frame)
                        if expected_offset is not None:
                            protect_recentered_field(frame.config, offset)
                            record("recenter", f"回中复扫核对通过，剩余偏移 ({offset[0]:+.2f}, {offset[1]:+.2f}) px，继续原计划",
                                   decision="center_verified", before_scan_id=previous.id, after_scan_id=frame.id,
                                   localization_scan_id=locator.id, offset_px=offset, expected_offset_px=expected_offset,
                                   center_m=[frame.config.center_x, frame.config.center_y])
                    seen_sites[:] = adopted_sites
                    return frame, *adopted
                except StableScanFailure as error:
                    _cancelled(stop)
                    problem = error.persistent_tip_problem
                    if problem:
                        if not recover_imaging(problem, error.scans[-2:], previous):
                            return None
                        recovered = True
                        pickup = None  # A treatment breaks the evidence for deepening a pickup.
                        expected_offset = None
                        locator = None
                        continue
                    reason = f"补清后复扫未获可靠结论。{last_reason}" if recovered else last_reason
                    record("finish", f"{reason.rstrip('。')}。{error}", state="paused", stop_reason="region_unconfirmed",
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
                        record("finish", "没有同时满足裸金范围和最小间距的清针点，请重扫概览",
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
                        pickup = self.contact.perform(xy, depth, recipe, imaging, state, stop)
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
                    verification_reference = before
                    # An unconfirmed pickup still consumes an attempt, but must
                    # not authorize a deeper contact from that uncertain depth.
                    verification_pickup = (obj, end, point) if depth_confirmed else None
                    verification_sites = tuple(seen_sites)
                    current = acquire_view("verification", before, view, verification_pickup,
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
