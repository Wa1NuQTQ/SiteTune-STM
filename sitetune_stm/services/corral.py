"""Sequential removal of selected molecules, using bare gold only to clean the tip."""
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from threading import Event
import time
from uuid import uuid4

from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.domain.scan import MAP_PIXELS, ScanConfig, ScanRole
from sitetune_stm.domain.workpoint import Workpoint, imaging_readback
from sitetune_stm.science.coordinates import pixel_to_stm
from sitetune_stm.science.corral import (
    CorralMolecule,
    SOURCE_NM,
    corral_cells,
    corral_grid,
    molecule_pickup_point,
    removal_candidates,
)
from sitetune_stm.science.corral_surface import CorralCleanSites
from sitetune_stm.science.scan_grid import validate_grid_frame
from sitetune_stm.services.experiment_service import ExperimentService


PICKUP_DEPTHS_PM = (-400., -430., -460., -490., -500.)
# Closed-loop motion at a contact site should settle well within a 30 pm recipe step.
CLOSED_LOOP_Z_SPAN_M = 10e-12
CLOSED_LOOP_CURRENT_FRACTION = .20


class JunctionNotSettled(RuntimeError):
    """Feedback remained on, but the readbacks did not authorize opening it."""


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
    SETTLE_S = ExperimentService.IV_PREPARATION_SETTLE_S
    SETTLE_TIMEOUT_S = SETTLE_S + 5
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

    def _capture(self, config, context, *, confirmed, stop, progress, role=ScanRole.PREPARATION,
                 reference=None, on_frame=None, accept=None, on_preview=None):
        def before_frame(_):
            _cancelled(stop)
            if not self.device.corral_coordinate_id or context["coordinate_id"] != self.device.corral_coordinate_id:
                raise ValueError("设备已重连或粗移位置已改变，请重扫围栏概览")
            self.store.assert_coordinate_current(datetime.fromisoformat(context["overview_started_at"]))
            if self.scans.repository.session_id != self.store.session_id:
                raise RuntimeError("当前会话已切换，已停止围栏任务")
            return True

        return self.scans.acquire_stable(config, self.tolerance_px, role=role, grid_context=context,
            operator_confirmed=confirmed, cancel_event=stop, on_progress=progress, before_frame=before_frame,
            workpoint=reference, on_frame=on_frame, accept_stable_frame=accept, on_preview=on_preview)

    def acquire_overview(self, center_nm, *, operator_confirmed, cancel_event=None,
                         on_progress=None, on_preview=None):
        self.store.assert_idle()
        config = ScanConfig.from_nanometres(*center_nm, 100, 100, MAP_PIXELS, MAP_PIXELS, ("Z",))
        context = {"map_acquisition_id": uuid4().hex, "sample_map_kind": "overview",
                   "device_source": "nanonis",
                   "coordinate_id": self.device.corral_coordinate_id, "corral_stage": "overview",
                   "overview_started_at": datetime.now(timezone.utc).isoformat()}
        return self._capture(config, context, confirmed=operator_confirmed, stop=cancel_event or Event(),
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
        return self._capture(config, context, confirmed=operator_confirmed, stop=cancel_event or Event(),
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

    def create_plan(self, overview, source, targets, recipe, *, outline=(), offset_nm=None):
        self.store.assert_idle()
        self._check_pair(overview, source)
        outline = tuple(outline) if outline is not None else ()
        targets = list(targets)
        if not targets or not isinstance(recipe, CorralRecipe):
            raise ValueError("请选择要移除的分子和有效配方")
        for xy in outline:
            pixel_to_stm(PixelPoint(*xy), source.config)
        objs = [m for m, _ in targets]
        if len({tuple(m.center) for m in objs}) != len(objs):
            raise ValueError("同一分子不能重复加入计划")
        for obj, end in targets:
            if end not in (0, 1):
                raise ValueError("请选择有效分子末端")
            for xy in (*obj.corners, *obj.ends):
                pixel_to_stm(PixelPoint(*xy), source.config)
        observed = self.detect(source)
        removable = set(observed)
        if len(outline):
            eligible = removal_candidates(observed, outline)
            if len(eligible) == len(observed):
                raise ValueError("保留轮廓需要覆盖至少一个已识别的分子")
            removable = {observed[i] for i in eligible}
        if any(obj not in removable for obj in objs):
            raise ValueError("移除目标不在本张实扫图的可移除分子中")
        for obj, end in targets:
            molecule_pickup_point(source, obj, end, offset_nm, neighbors=observed, keep_polygon=outline)
        return self.store.create({"overview_id": overview.id, "source_id": source.id,
            "coordinate_id": overview.grid_context["coordinate_id"],
            "outline": [list(p) for p in outline], "recipe": asdict(recipe),
            "offset_nm": float(offset_nm) if offset_nm is not None else None,
            "cell_id": (source.grid_context or {}).get("corral_cell_id"),
            "targets": [{"molecule": asdict(m), "end_index": end} for m, end in targets]})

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

    def _settled_junction(self, xy, workpoint, stop):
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
                    and all(abs(abs(i) - expected) <= tolerance for i in currents)
                    and max(currents)-min(currents) <= tolerance
                    and max(heights)-min(heights) <= CLOSED_LOOP_Z_SPAN_M):
                return {"samples":recent, "readback":state, "xy_m":list(measured_xy),
                        "max_z_span_m":CLOSED_LOOP_Z_SPAN_M, "current_tolerance_a":tolerance}
            if recent[-1]["elapsed_s"] >= self.SETTLE_TIMEOUT_S:
                error = JunctionNotSettled("反馈开启时电流或高度未稳定，未执行接近")
                error.samples = recent
                raise error
            stop.wait(self.READBACK_INTERVAL_S)

    def _verify_depth(self, evidence, closed_loop, xy, stop):
        """Compare motion to the settled closed-loop Z envelope, not to a presumed exact native latch."""
        requested = evidence["requested_m"]
        baseline = [s["z_m"] for s in closed_loop["samples"]] + [evidence["before"]["z_m"]]
        tolerance = max(2 * CLOSED_LOOP_Z_SPAN_M, .05 * abs(requested))
        trace = {"requested_m": requested, "on_z_range_m": [min(baseline), max(baseline)],
                 "tolerance_m": tolerance, "observed_motion_m": []}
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

    def _contact(self, xy, depth_pm, recipe, imaging, state, stop):
        """One XY move, a single native feedback cycle, then verified restoration before travel."""
        _cancelled(stop)
        actual_xy = self.device.move_tip(*xy, operator_confirmed=True)
        _cancelled(stop)
        workpoint = Workpoint(recipe.bias_v, recipe.setpoint_pa * 1e-12)
        state = self.device.apply_workpoint(workpoint, expected_state=state, operator_confirmed=True,
                                             cancel_event=stop)
        try:
            closed_loop = self._settled_junction(xy, workpoint, stop)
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
            settled = self._verify_depth(evidence, closed_loop, xy, stop)
            stop.wait(recipe.hold_s)
        finally:
            restored = self.device.restore_iv_tip_lift(evidence, expected_xy=xy, operator_confirmed=True)
            image_state = self.device.apply_workpoint(imaging, expected_state=restored["after"], operator_confirmed=True)
        return {"actual_xy_m": list(actual_xy), "closed_loop":closed_loop, "contact": evidence, "settled": settled,
                "restored": restored, "imaging_readback": image_state}

    def run(self, run_id, *, operator_confirmed, cancel_event=None, on_progress=None):
        if operator_confirmed is not True:
            raise PermissionError("请确认本次围栏位置、提取与清针配方")
        stop = cancel_event or Event()
        _cancelled(stop)
        plan = self.store.get(run_id)["plan"]
        lookup = self.scans.repository.get
        overview, source = lookup(plan["overview_id"]), lookup(plan["source_id"])
        if overview is None or source is None:
            raise ValueError("本会话没有计划中指定的原始扫描")
        self._check_pair(overview, source)
        recipe = CorralRecipe(**plan["recipe"])
        offset_nm = plan.get("offset_nm")
        outline = plan.get("outline") or ()
        targets = [(CorralMolecule(**item["molecule"]), item["end_index"]) for item in plan["targets"]]
        for molecule, end in targets:
            molecule_pickup_point(source, molecule, end, offset_nm)
        imaging = _image_point(source)
        self.store.claim(run_id)
        target = attempt = 0
        in_contact = False

        def record(stage, message, *, state="running", **details):
            self.store.update(run_id, state, {"stage": stage, "target": target, "attempt": attempt,
                              "message": message, **details}, expected_state="running")
            if on_progress:
                on_progress(message)

        def scan(stage, accept=None):
            ctx = {**source.grid_context, "corral_stage": stage, "corral_run_id": run_id}
            return self._capture(source.config, ctx, confirmed=True, stop=stop, progress=on_progress,
                reference=source.workpoint, role=ScanRole.POST if accept else ScanRole.PREPARATION,
                on_frame=lambda n, f: record(stage, f"{'原区复扫' if accept else '操作前扫描'} · {n} 帧",
                                              scan_id=f.id, stable=(f.stability or {}).get("adopted", False)),
                accept=accept)

        try:
            with self.device.corral_access():
                sites = CorralCleanSites(overview, source.config,
                                         self.store.used_clean_sites(self.device.corral_coordinate_id))
                before = scan("baseline")
                for target, (reference, end_index) in enumerate(targets, 1):
                    for attempt, depth in enumerate(recipe.pickup_pm, 1):
                        _cancelled(stop)
                        clean_xy = sites.next_site()
                        if clean_xy is None:
                            record("finish", "没有未用过的裸金清针点，请换区重扫概览", state="paused")
                            return "paused"
                        molecule, end = self.geometry.locate(
                            source, before, reference, end_index, keep_polygon=outline,
                            tolerance_px=self.tolerance_px, offset_nm=offset_nm,
                        )
                        # Only the original planned molecule can own the measured pickup point.
                        # Re-check neighbors on the newest stable source image after realignment.
                        neighbors = self.detect(before) if offset_nm is not None else ()
                        point = molecule_pickup_point(before, molecule, end, offset_nm, neighbors=neighbors)
                        site = pixel_to_stm(point, before.config)
                        _cancelled(stop)
                        state = self._ready(before, imaging)
                        xy = (site.x, site.y)
                        record("pickup", f"分子 {target} · 提取 {depth:g} pm", xy_m=xy, depth_pm=depth,
                               pickup_px=(point.u, point.v), offset_nm=offset_nm,
                               before_scan_id=before.id)
                        in_contact = True
                        try:
                            pickup = self._contact(xy, depth, recipe, imaging, state, stop)
                        except (JunctionNotSettled, CancelledError) as error:
                            if getattr(error, "restored_before_approach", None):
                                in_contact = False
                            raise
                        record("pickup", "提取动作完成，反馈已恢复", readback=pickup)
                        _cancelled(stop)
                        self._check_pair(overview, source)
                        state = self._ready(before, imaging)
                        x_nm, y_nm = (value * 1e9 for value in clean_xy)
                        record("clean", f"移至裸金清针 · ({x_nm:.2f}, {y_nm:.2f}) nm",
                               xy_m=clean_xy, depth_pm=recipe.clean_pm)
                        cleaned = self._contact(clean_xy, recipe.clean_pm, recipe, imaging, state, stop)
                        in_contact = False
                        record("clean", "清针动作完成，成像工作点已恢复", readback=cleaned)
                        _cancelled(stop)
                        comparisons = []

                        def verify(number, after):
                            comparison = self.geometry.compare(before, after, molecule)
                            verdict = (comparison.scan_quality or {}).get("corral_verification", {})
                            decision = verdict.get("decision", "uncertain")
                            msg = verdict.get("reason") or comparison.reason
                            comparisons.append(decision)
                            report = (comparison.scan_quality or {}).get("molecules", {})
                            record("result", msg, before_scan_id=before.id, after_scan_id=after.id,
                                   decision=decision, evidence=verdict, target_before=report.get("target_before"),
                                   molecule_pairs=report.get("pairs", []))
                            # One further stable candidate may resolve an ambiguous image pair.
                            return decision != "uncertain" or len(comparisons) >= 2 or number >= self.scans.STABILITY_MAX_FRAMES

                        after = scan("verification", verify)
                        _cancelled(stop)
                        decision = comparisons[-1]
                        before = after
                        if decision == "removed":
                            break
                        if decision != "present" or attempt == len(recipe.pickup_pm):
                            record("finish", "已暂停，请检查原区复扫结果", state="paused")
                            return "paused"
                _cancelled(stop)
                pattern = self.geometry.verify_pattern(source, before, plan["targets"], outline)
                matched = pattern["decision"] == "matched"
                state = "completed" if matched else "paused"
                record("pattern", pattern["reason"], state=state, evidence=pattern,
                       before_scan_id=source.id, after_scan_id=before.id)
                return state
        except Exception as error:
            if in_contact or isinstance(error, (ConnectionError, TimeoutError, OSError)):
                state = "hardware_uncertain"
            elif isinstance(error, CancelledError):
                state = "cancelled"
            elif isinstance(error, JunctionNotSettled):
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
            record("error", str(error), state=state, **details)
            if state == "paused":
                return state
            raise
