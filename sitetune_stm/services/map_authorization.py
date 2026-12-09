"""Device operations allowed by one press of Start on the experiment map."""

import math
from dataclasses import dataclass, field

from sitetune_stm.domain.bias_spectroscopy import NativeIVConfig
from sitetune_stm.domain.scan import ScanConfig
from sitetune_stm.domain.tip_recovery import TipRecoveryPlan
from sitetune_stm.domain.workpoint import ManipulationWorkpoints
from sitetune_stm.science.scan_grid import GRID_SIDE_M
from sitetune_stm.services.scan_service import ScanService, iv_frame_duration_s


def _same_frame(actual: ScanConfig, expected: ScanConfig) -> bool:
    dimensions = ("center_x", "center_y", "size_x", "size_y")
    sampling = ("pixels_x", "pixels_y", "channels", "direction")
    return (
        all(math.isclose(getattr(actual, key), getattr(expected, key), rel_tol=1e-6, abs_tol=1e-12)
            for key in dimensions)
        and all(getattr(actual, key) == getattr(expected, key) for key in sampling)
    )


def _inside(frame: ScanConfig, x_m: float, y_m: float) -> bool:
    return (abs(x_m - frame.center_x) <= frame.size_x / 2 + 1e-12
            and abs(y_m - frame.center_y) <= frame.size_y / 2 + 1e-12)


@dataclass
class MapRunAuthorization:
    frames: tuple[ScanConfig, ...]
    iv_config: NativeIVConfig
    workpoints: ManipulationWorkpoints | None
    recovery: TipRecoveryPlan | None
    stability_tolerance_px: float
    overview: ScanConfig | None = None
    _region_planned: bool = field(init=False, default=False)
    _active_cell: int = field(init=False, default=0)
    _frame_numbers: dict[tuple[int, str], int] = field(init=False, default_factory=dict)

    def install_frames(self, frames: tuple[ScanConfig, ...]) -> None:
        """Authorize the derived 7 nm cells inside this Start's frozen region."""
        if self.overview is None or self.frames or self._region_planned:
            raise ValueError("本次区域的局部格计划已确定，不能替换")
        frames = tuple(frames)
        centers = set()
        for frame in frames:
            if (any(not math.isclose(size, GRID_SIDE_M, rel_tol=1e-6, abs_tol=1e-15)
                    for size in (frame.size_x, frame.size_y))
                    or (frame.pixels_x, frame.pixels_y, frame.channels, frame.direction) != (
                        self.overview.pixels_x, self.overview.pixels_y,
                        self.overview.channels, self.overview.direction)
                    or not _inside(self.overview, frame.center_x - frame.size_x / 2,
                                   frame.center_y - frame.size_y / 2)
                    or not _inside(self.overview, frame.center_x + frame.size_x / 2,
                                   frame.center_y + frame.size_y / 2)):
                raise ValueError("局部格的范围或采样超出本次设定区域")
            center = (round(frame.center_x * 1e12), round(frame.center_y * 1e12))
            if center in centers:
                raise ValueError("本次区域包含重复局部格")
            centers.add(center)
        self.frames = frames
        self._region_planned = True

    def select_cell(self, index: int) -> None:
        if not 0 <= index < len(self.frames):
            raise ValueError("格号超出本次启动计划")
        self._active_cell = index

    def check(self, action: str, payload: dict) -> None:
        if action == "overview_scan":
            if self.overview is None or self._region_planned:
                raise ValueError("概览扫描超出本次启动计划")
            self._check_scan(action, payload, self.overview)
            return
        frame = self.frames[self._active_cell] if self.frames else self.overview
        if frame is None or (not self.frames and action not in {
                "set_workpoint", "open_native_iv_module", "configure_native_iv"}):
            raise ValueError("尚未确定本次区域的局部格计划")
        if action in {"wide_scan", "rescan", "tip_baseline_scan"}:
            self._check_scan(action, payload, frame)
        elif action in {"tip_recovery_move", "tip_condition", "tip_verification_scan"}:
            self._check_recovery(action, payload, frame)
        elif action in {"open_native_iv_module", "configure_native_iv", "native_start"}:
            if payload["config"] != self.iv_config:
                raise ValueError("I–V 参数超出本次启动计划，已停止队列")
        elif action == "move_tip":
            if not _inside(frame, payload["x_m"], payload["y_m"]):
                raise ValueError("针尖落点超出本次扫描范围，已停止队列")
        elif action == "set_workpoint":
            planned = getattr(self.workpoints, payload["phase"], None)
            if planned is None:
                raise ValueError("工作点超出本次启动计划，已停止队列")
            for key in ("bias_v", "setpoint_a"):
                value = getattr(planned, key)
                if value is not None and not math.isclose(value, getattr(payload["target"], key), rel_tol=1e-6):
                    raise ValueError("工作点超出本次启动计划，已停止队列")
        elif action in {"prepare_iv_tip_lift", "restore_iv_tip_lift"}:
            requested = payload["tip_lift_m"] if action == "prepare_iv_tip_lift" else payload["evidence"]["requested_m"]
            if (self.workpoints is None or self.workpoints.tip_lift_m is None
                    or not math.isclose(requested, self.workpoints.tip_lift_m, rel_tol=0, abs_tol=1e-15)):
                raise ValueError("Tip Lift 超出本次启动计划，已停止队列")
            if not _inside(frame, *payload["expected_xy"]):
                raise ValueError("Tip Lift 落点超出本次扫描范围，已停止队列")
        elif action == "grid_origin":
            raise ValueError("地图实验队列没有授权换位操作")
        else:
            raise ValueError(f"未知设备操作：{action}")

    def _check_scan(self, action: str, payload: dict, frame: ScanConfig) -> None:
        if payload.get("frame_duration_s") != iv_frame_duration_s(frame):
            raise ValueError("单帧扫描用时超出本次 I–V 计划")
        limit = ScanService.POST_MAX_FRAMES if action == "rescan" else ScanService.STABILITY_MAX_FRAMES
        number = payload.get("frame_number")
        if action == "tip_baseline_scan" and self.recovery is None:
            raise ValueError("修针后基准扫描未纳入本次计划")
        key = (self._active_cell, action)
        if (type(number) is not int or not 1 <= number <= limit or payload.get("frame_count") != limit
                or number != self._frame_numbers.get(key, 0) + 1
                or payload.get("stability_tolerance_px") != self.stability_tolerance_px):
            raise ValueError("稳定扫描帧序号、预算或允许位移超出本次计划")
        if action == "rescan" and payload.get("post_attempt") != number:
            raise ValueError("复扫帧序号不一致")
        if not _same_frame(payload["config"], frame):
            raise ValueError("扫描范围超出本次启动计划，已停止队列")
        self._frame_numbers[key] = number

    def _check_recovery(self, action: str, payload: dict, frame: ScanConfig) -> None:
        plan = self.recovery
        if plan is None or payload.get("plan") != plan:
            raise ValueError("针尖恢复操作超出本轮已确认计划")

        def at_treatment_point(x_m, y_m):
            return (math.isclose(x_m, plan.x_nm * 1e-9, rel_tol=0, abs_tol=1e-12)
                    and math.isclose(y_m, plan.y_nm * 1e-9, rel_tol=0, abs_tol=1e-12))

        if action == "tip_condition":
            expected = payload.get("expected_snapshot")
            if (not isinstance(expected, dict)
                    or any(expected.get(key) != plan.recipe_snapshot.get(key)
                           for key in ("recipe", "endpoint", "version"))
                    or payload.get("timeout_s") != plan.timeout_s):
                raise ValueError("针尖恢复配方或超时超出本轮计划")
            device = expected.get("device", {})
            xy = device.get("xy_m") if isinstance(device, dict) else None
            if (not isinstance(xy, (list, tuple)) or len(xy) != 2 or not at_treatment_point(*xy)
                    or device.get("z_feedback") is not True or device.get("z_status") != 2
                    or device.get("scan_running") is not False):
                raise ValueError("针尖恢复启动位置或反馈状态不符合本轮计划")
        elif action == "tip_recovery_move":
            x, y = payload["x_m"], payload["y_m"]
            phase = payload.get("phase")
            if not ((phase == "to_region" and at_treatment_point(x, y))
                    or (phase == "return" and _inside(frame, x, y))):
                raise ValueError("针尖恢复移动超出已确认区域或返回范围")
        else:  # tip_verification_scan
            limit = ScanService.STABILITY_MAX_FRAMES
            actual = payload["config"]
            if (not 1 <= payload.get("frame_number", 0) <= limit or payload.get("max_frames") != limit
                    or not isinstance(actual, ScanConfig) or not _same_frame(actual, plan.region_config(frame))):
                raise ValueError("针尖恢复验证扫描超出已确认区域或帧数")
