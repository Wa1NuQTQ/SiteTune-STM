"""Clear the interior of a protected molecular boundary, with stable imaging between pickups."""
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from threading import Event
import time
from uuid import uuid4

import numpy as np

from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, MAP_PIXELS, Scan, ScanConfig, ScanRole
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
from sitetune_stm.science.corral_surface import CorralCleanSites
from sitetune_stm.science.corral_tip import CORRAL_LOCAL_REPLICA_METHOD, corral_replica_evidence, corral_streak_evidence
from sitetune_stm.science.scan_grid import validate_grid_frame
from sitetune_stm.services.scan_service import StableScanFailure, matching_tip_offset_pair


PICKUP_DEPTHS_PM = (-400., -430., -460., -490., -500.)
OVERVIEW_FRAME_S = 210.
SOURCE_FRAME_S = 105.
# Closed-loop motion at a contact site should settle well within a 30 pm recipe step.
CLOSED_LOOP_Z_SPAN_M = 10e-12
CLOSED_LOOP_CURRENT_FRACTION = .20
SAME_POSE_FRACTION = .12  # endpoint error relative to the measured molecular length


class JunctionNotSettled(RuntimeError):
    """Feedback remained on, but the readbacks did not authorize opening it."""


def _restore_molecule(data):
    return CorralMolecule(tuple(data["center"]), tuple(map(tuple, data["ends"])),
                          tuple(map(tuple, data["corners"])), data["score"])


def _same_pose(before, after, before_outline, after_outline):
    """Match both ends after correcting the measured translation; the model axis is unsigned."""
    dx, dy = (b-a for a, b in zip(before_outline[0], after_outline[0], strict=True))
    expected = [(x+dx, y+dy) for x, y in before.ends]
    limit = SAME_POSE_FRACTION * math.dist(*before.ends)
    return any(all(math.dist(a, b) <= limit for a, b in zip(expected, ends, strict=True))
               for ends in (after.ends, after.ends[::-1]))


@dataclass(frozen=True)
class _RegionSample:
    number: int
    frame: Scan
    state: str
    retry_molecule: CorralMolecule | None
    outline: tuple
    occupants: tuple[CorralMolecule, ...]


@dataclass(frozen=True)
class CorralRecipe:
    # Additional hold at verified settled Z, separate from the native switch delay.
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
            raise ValueError("提取最多五档，清针下降幅度不超过 900 pm，稳定后停留时间须在 0～5 s 内且大于零")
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

        return self.scans.acquire_stable(config, self.tolerance_px, frame_duration_s=frame_duration_s,
            role=role, grid_context=context,
            operator_confirmed=confirmed, cancel_event=stop, on_progress=progress, before_frame=before_frame,
            workpoint=reference, on_frame=on_frame, accept_stable_frame=accept, on_preview=on_preview,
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

    def _verify_depth(self, evidence, closed_loop, xy, stop, *, cleaning=False):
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
            while True:
                settled = self.device.read_settled_iv_tip_lift(evidence, expected_xy=xy, cancel_event=stop)
                measured = settled["readback"]["z_m"] - sum(baseline) / len(baseline)
                trace["observed_motion_m"].append(measured)
                if measured * requested > 0 and abs(measured - requested) <= tolerance:
                    return {**settled, "approach": trace}
                # A stationary initial read can precede native motion. Opposite motion or
                # overshoot is different: restore feedback immediately, without a hold.
                if measured > tolerance or measured < requested - tolerance or time.monotonic() >= deadline:
                    break
                _cancelled(stop)
                stop.wait(self.READBACK_INTERVAL_S)
        error = ValueError("Tip Lift 后实测 Z 位移未能确认方向和幅度；停止本次接近")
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
        evidence = self.device.prepare_iv_tip_lift(depth_pm * 1e-12, expected_state=closed_loop["readback"], expected_xy=xy,
                                                  operator_confirmed=True, cancel_event=stop)
        # Once the controller acknowledges Off, finish the known restoration even on Stop.
        # A failed/ambiguous acknowledgement never reaches here and is not retried.
        try:
            settled = self._verify_depth(evidence, closed_loop, xy, stop, cleaning=cleaning)
            stop.wait(recipe.hold_s)
        finally:
            restored = self.device.restore_iv_tip_lift(
                evidence, expected_xy=xy, operator_confirmed=True,
                restored_tip_lift_m=PICKUP_DEPTHS_PM[0] * 1e-12 if cleaning else None,
                reset_tip_lift=cleaning)
            image_state = self.device.apply_workpoint(imaging, expected_state=restored["after"], operator_confirmed=True)
        recovery_wait = {"requested_s": self.FEEDBACK_RECOVERY_WAIT_S,
                         "started_at_utc": datetime.now(timezone.utc).isoformat()}
        started = time.monotonic()
        try:
            _cancelled(stop)
            stop.wait(self.FEEDBACK_RECOVERY_WAIT_S)
            _cancelled(stop)
        except CancelledError as error:
            error.restored_after_contact = image_state
            raise
        recovery_wait["elapsed_s"] = time.monotonic() - started
        return {"actual_xy_m": list(actual_xy), "closed_loop":closed_loop, "contact": evidence, "settled": settled,
                "restored": restored, "imaging_readback": image_state, "feedback_recovery_wait": recovery_wait}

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
        # One additional occupant may enter during clearing. Bound the total contact
        # count even if detections keep changing and each new pose restarts at step 1.
        contact_limit = (len(approved) + 1) * len(recipe.pickup_pm)
        imaging = _image_point(source)
        self.store.claim(run_id)
        target = attempt = 0
        in_contact = False
        recovery_used = False
        # A detector can lose a molecule while another still appears. Keep its
        # last confirmed pose until the final empty scan also shows a vacancy there.
        seen_sites = [(source, outline, obj, None) for obj in approved]

        def record(stage, message, *, state="running", **details):
            self.store.update(run_id, state, {"stage": stage, "target": target, "attempt": attempt,
                              "message": message, **details}, expected_state="running")
            if on_progress:
                on_progress(message)

        def scan(stage, accept=None, *, replica_check=None, streak_check=None):
            ctx = {**source.grid_context, "corral_stage": stage, "corral_run_id": run_id}

            def report_frame(number, frame):
                stability = frame.stability or {}
                message = f"{'原区复扫' if stage == 'verification' else '操作前扫描'} · {number} 帧"
                if stability.get("corral_streaks"):
                    label = ("大范围横向断带" if stability["corral_streaks"].get("evidence_kind") == "widespread_scanline_disturbance"
                             else "局部成片横向拖痕")
                    message += f" · 检出{label}，此帧不用于判断"
                elif stability.get("reason_code") == "multi_tip":
                    local = (stability.get("multi_tip") or {}).get("method") == CORRAL_LOCAL_REPLICA_METHOD
                    message += " · 检出局部重影，此帧不用于判断" if local else " · 检出重影，此帧不用于判断"
                record(stage, message, scan_id=frame.id, stable=stability.get("adopted", False))

            return self._capture(source.config, ctx, frame_duration_s=SOURCE_FRAME_S,
                confirmed=True, stop=stop, progress=on_progress,
                reference=source.workpoint, role=ScanRole.POST if stage == "verification" else ScanRole.PREPARATION,
                on_frame=report_frame, accept=accept, replica_check=replica_check, streak_check=streak_check)

        def clean(xy, image, *, purpose="after_pickup"):
            nonlocal in_contact
            _cancelled(stop)
            self._check_pair(overview, source)
            state = self._ready(image, imaging)
            x_nm, y_nm = (value * 1e9 for value in xy)
            action = {"after_pickup": "移至裸金清针", "double_tip_recovery": "重影补清",
                      "imaging_anomaly_recovery": "成像异常补清"}[purpose]
            # Recording the coordinate before issuing the contact reserves it even if
            # the controller subsequently times out or the process exits mid-contact.
            record("clean", f"{action} · ({x_nm:.2f}, {y_nm:.2f}) nm · {recipe.clean_pm:g} pm",
                   xy_m=xy, depth_pm=recipe.clean_pm, purpose=purpose)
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
            record("clean", "清针动作完成，成像工作点已恢复", purpose=purpose, readback=readback)
            _cancelled(stop)

        def recover_imaging(problem, observations, before, sites):
            nonlocal recovery_used
            images = {"before_scan_id": before.id, "after_scan_id": observations[-1].id}
            if problem == "corral_streaks":
                streaks = [frame.stability["corral_streaks"] for frame in observations]
                label = ("大范围横向断带" if all(e.get("evidence_kind") == "widespread_scanline_disturbance" for e in streaks)
                         else "成片横向拖痕")
                purpose, stop_reason = "imaging_anomaly_recovery", "corral_streaks"
                authorized = plan.get("recover_local_streaks") is True
                evidence = {"streaks": streaks}
                message = f"复扫检出{label}，准备按本轮配方补清"
            else:
                label, purpose, stop_reason = "重影", "double_tip_recovery", "double_tip"
                authorized = plan.get("recover_double_tip") is True
                replicas = [frame.stability["multi_tip"] for frame in observations]
                evidence = {"replicas": replicas, "matched_offsets_px": matching_tip_offset_pair(*replicas)}
                message = ("连续两张复扫在同一区域检出一致的局部重影"
                           if replicas[0].get("method") == CORRAL_LOCAL_REPLICA_METHOD else "连续两张复扫有一致重影")
            record("tip_recovery", f"{message}，分子提取结果待核对", diagnosis=problem,
                   scan_ids=[f.id for f in observations], **evidence, **images)
            if recovery_used or not authorized:
                reason = (f"本轮已补清一次，又检测到{label}，请检查针尖"
                          if recovery_used else f"本计划未包含{label}补清，请检查针尖")
                record("finish", reason, state="paused", stop_reason=stop_reason, **images)
                return False
            xy = sites.next_site()
            if xy is None:
                record("finish", f"复扫有{label}，没有未用过的裸金清针点，请换区重扫概览",
                       state="paused", stop_reason="no_recovery_site", **images)
                return False
            recovery_used = True
            clean(xy, observations[-1], purpose=purpose)
            record("verification", f"{label}补清完成，返回原区重新采集稳定复扫", **images)
            return True

        def observe(frame, stage):
            mapped, all_objects, occupants = self.geometry.inspect_region(
                source, frame, outline, tolerance_px=self.tolerance_px, boundary_molecules=boundary)
            record("region", f"边界内识别到 {len(occupants)} 颗分子", scan_id=frame.id, scan_stage=stage,
                   outline_px=[list(p) for p in mapped], remaining_count=len(occupants),
                   occupied_centers_px=[m.center for m in occupants])
            return mapped, all_objects, occupants

        def choose(frame, view):
            mapped, neighbors, occupied = view
            # region_pickup chooses the inward end; an inaccessible molecule can
            # become accessible after another interior molecule has been removed.
            last_reason = "围栏内未找到安全落点"
            center = region_center(mapped)
            for obj in sorted(occupied, key=lambda m: (math.dist(m.center, center), -m.score)):
                try:
                    end, point = region_pickup(frame, obj, mapped, offset_nm, neighbors=neighbors)
                except ValueError as error:
                    last_reason = str(error)
                    continue
                return obj, end, point
            raise CorralTargetUnresolved(last_reason)

        def remember(frame, view, chosen):
            for obj in view[2]:
                point = chosen[2] if obj == chosen[0] else None
                entry = frame, view[0], obj, point
                matches = [i for i, (_, area, old, _) in enumerate(seen_sites)
                           if _same_pose(old, obj, area, view[0])]
                if len(matches) == 1:
                    seen_sites[matches[0]] = entry
                else:
                    seen_sites.append(entry)

        def acquire_view(stage, previous, prior_view, pickup=None):
            """Return only fresh evidence; a recovery cycle starts a new confirmation pair."""
            recovered = False
            while True:
                previous_observation = None
                adopted = None
                last_reason = "未取得可靠的围栏复扫"

                def check(number, frame):
                    nonlocal previous_observation, adopted, last_reason
                    try:
                        view = observe(frame, stage)
                    except ValueError as error:
                        last_reason = str(error)
                        previous_observation = None
                        record("region", last_reason, scan_id=frame.id, scan_stage=stage, decision="uncertain")
                        return False
                    area, neighbors, occupants = view
                    state = "occupied" if occupants else "empty"
                    retry_obj = None
                    height_checks = []
                    if not occupants:
                        # Two empty detections alone cannot rule out a repeated miss.
                        for observed_on, old_area, old, old_point in seen_sites:
                            evidence = self.geometry.compare(observed_on, frame, old,
                                pickup=old_point, tolerance_px=self.tolerance_px, occupancy_outline=old_area)
                            height_checks.append({"before_scan_id": observed_on.id, "center_px": old.center,
                                                  "decision": evidence["decision"], "drop_length_nm": evidence.get("drop_length_nm")})
                            if evidence["decision"] != "removed":
                                last_reason = "区内没有检测框，但原位高度尚未确认空缺。" + evidence["reason"]
                                previous_observation = None
                                record("result", last_reason, before_scan_id=observed_on.id, after_scan_id=frame.id,
                                       decision="uncertain", evidence=evidence)
                                return False
                    elif pickup is not None:
                        obj, end, point = pickup
                        similar = [m for m in occupants if _same_pose(obj, m, prior_view[0], area)]
                        if similar:
                            if len(similar) != 1:
                                last_reason = "同一位置有多个近似分子，不能确定下一次提取位置"
                                previous_observation = None
                                return False
                            candidate = similar[0]
                            evidence = self.geometry.compare(previous, frame, obj, pickup=point,
                                                             tolerance_px=self.tolerance_px)
                            try:
                                next_end, next_point = region_pickup(frame, candidate, area, offset_nm,
                                                                    neighbors=neighbors)
                            except ValueError as error:
                                last_reason = str(error)
                                previous_observation = None
                                return False
                            # Do not transfer a deeper step to a different end or to a
                            # rotated neighbor that merely overlays the original bridge.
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
                            if (not retained or
                                    math.dist(expected_end, candidate.ends[next_end]) > SAME_POSE_FRACTION*math.dist(*obj.ends)):
                                last_reason = ridge_reason or "仍有相近分子，但原位高度或内侧端不一致，已停止加深"
                                previous_observation = None
                                record("result", last_reason, before_scan_id=previous.id, after_scan_id=frame.id,
                                       decision="uncertain", evidence=evidence)
                                return False
                            height_checks.append({"before_scan_id": previous.id, "center_px": obj.center,
                                                  "retained_fraction": evidence.get("retained_fraction"),
                                                  "decision": "present", "retained_bridge": ridge})
                            retry_obj = candidate, next_end, next_point
                            state = "present"
                    agreed = (previous_observation is not None and
                              number == previous_observation.number+1 and frame.id != previous_observation.frame.id and
                              state == previous_observation.state and
                              not np.array_equal(frame.channels[ANALYSIS_CHANNEL],
                                                 previous_observation.frame.channels[ANALYSIS_CHANNEL]))
                    if agreed and retry_obj:
                        agreed = _same_pose(previous_observation.retry_molecule, retry_obj[0], previous_observation.outline, area)
                    if agreed and state == "occupied" and stage == "verification":
                        next_obj, _, _ = choose(frame, view)
                        agreed = any(_same_pose(old, next_obj, previous_observation.outline, area)
                                     for old in previous_observation.occupants)
                    previous_observation = _RegionSample(number, frame, state, retry_obj[0] if retry_obj else None,
                                                         area, occupants)
                    if not agreed and not (stage == "baseline" and occupants):
                        last_reason = "须连续两张稳定图确认区内占据情况一致"
                        return False
                    if height_checks:
                        record("region_evidence", "核对已观察位置的原位高度", scan_id=frame.id,
                               scan_stage=stage, height_checks=height_checks)
                    adopted = view, retry_obj
                    return True

                def against_before(detector):
                    def inspect(frame):
                        evidence = detector(previous.channels[ANALYSIS_CHANNEL], frame.channels[ANALYSIS_CHANNEL])
                        return {**evidence, "reference_scan_id": previous.id} if evidence is not None else None
                    return inspect

                after_contact = stage == "verification"
                try:
                    frame = scan(stage, check,
                        replica_check=against_before(corral_replica_evidence) if after_contact else None,
                        streak_check=against_before(corral_streak_evidence) if after_contact else None)
                    if adopted is None:
                        raise CorralTargetUnresolved(last_reason)
                    return frame, *adopted
                except StableScanFailure as error:
                    _cancelled(stop)
                    problem = error.persistent_tip_problem
                    if after_contact and problem in ("multi_tip", "corral_streaks"):
                        observations = error.scans[-1:] if problem == "corral_streaks" else error.scans[-2:]
                        if recover_imaging(problem, observations, previous, sites):
                            recovered = True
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
                        record("pattern", "连续稳定复扫确认边界保留、区域内已清空", state="completed",
                               decision="empty", remaining_count=0, outline_px=[list(p) for p in view[0]],
                               before_scan_id=source.id, after_scan_id=before.id)
                        return "completed"
                    if contacts >= contact_limit:
                        record("finish", f"已达本区 {contact_limit} 次提取上限，区内仍有分子", state="paused",
                               stop_reason="contact_limit", remaining_count=len(view[2]), after_scan_id=before.id)
                        return "paused"
                    if retry is None:
                        target += 1
                        attempt = 1
                        obj, end, point = choose(before, view)
                    else:
                        if attempt >= len(recipe.pickup_pm):
                            record("finish", "同一姿态仍在，已用完本轮配方的提取深度", state="paused",
                                   stop_reason="recipe_exhausted", after_scan_id=before.id)
                            return "paused"
                        attempt += 1
                        obj, end, point = retry
                    remember(before, view, (obj, end, point))
                    clean_xy = sites.next_site()
                    if clean_xy is None:
                        record("finish", "没有未用过的裸金清针点，请换区重扫概览", state="paused")
                        return "paused"
                    site = pixel_to_stm(point, before.config)
                    xy, depth = (site.x, site.y), recipe.pickup_pm[attempt-1]
                    state = self._ready(before, imaging)
                    _cancelled(stop)
                    record("pickup", f"区内目标 {target} · 提取 {depth:g} pm", xy_m=xy, depth_pm=depth,
                           pickup_px=(point.u, point.v), selected_end=end, offset_nm=offset_nm,
                           target_corners_px=obj.corners, before_scan_id=before.id,
                           remaining_count=len(view[2]), contact_count=contacts+1, contact_limit=contact_limit)
                    in_contact = True
                    try:
                        pickup = self._contact(xy, depth, recipe, imaging, state, stop)
                    except (JunctionNotSettled, CancelledError) as error:
                        if (getattr(error, "restored_before_approach", None)
                                or getattr(error, "restored_after_contact", None)):
                            in_contact = False
                        raise
                    contacts += 1
                    record("pickup", "提取动作完成，反馈已恢复", readback=pickup)
                    clean(clean_xy, before)
                    current = acquire_view("verification", before, view, (obj, end, point))
                    if current is not None:
                        frame, measured, retained = current
                        if retained:
                            outcome, reason = "present", "同一位置、朝向及内侧端经连续复扫和原位高度核对仍在"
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
