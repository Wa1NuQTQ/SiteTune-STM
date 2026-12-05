from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from copy import deepcopy
from datetime import datetime, timezone
import logging
import math
import json
from threading import Event
from uuid import uuid4

import numpy as np

from sitetune_stm.ai.preprocessing import has_image_contrast
from sitetune_stm.data.repositories import ScanRepository
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, Scan, ScanConfig, ScanRole
from sitetune_stm.domain.values import finite_float, integer_at_least
from sitetune_stm.domain.workpoint import imaging_readback
from sitetune_stm.science.scan_stability import compare_scan_stability
from sitetune_stm.science.scanline_artifacts import scanline_rescan_evidence
from sitetune_stm.science.scan_grid import GRID_SIDE_M, validate_grid_frame
from sitetune_stm.science.survey import MAP_PIXELS, survey_tiles
from sitetune_stm.science.tip_artifacts import (
    MIN_ANALYSIS_SIDE, MULTI_TIP_METHOD, multi_tip_evidence, tip_resolution_supported,
)
from sitetune_stm.device.controller import NanonisService


_logger = logging.getLogger(__name__)
MAX_SCAN_FRAMES = 5


def _scan_workpoint_matches(readback: dict, reference: dict) -> bool:
    return (
        readback["z_feedback"] and readback["z_status"] == 2
        and all(math.isclose(readback[key], reference[key], rel_tol=1e-6, abs_tol=0)
                for key in ("bias_v", "setpoint_a"))
    )


def validate_tip_scan_resolution(config: ScanConfig) -> None:
    if not tip_resolution_supported((config.pixels_y, config.pixels_x)):
        raise ValueError(f"针尖质量检查的有效短边至少需要 {MIN_ANALYSIS_SIDE} 像素，请提高扫描分辨率")


def inspect_frame_quality(image, valid=None) -> dict:
    """Keep nonblocking replica hints alongside the frame's rescan decision."""
    result = {"tip_check_method": MULTI_TIP_METHOD, "frame_quality": None}
    if not has_image_contrast(image):
        result["frame_quality"] = {"state": "quality_error", "reason_code": "no_contrast",
                                   "reason": "Z 图像缺少对比度"}
        return result
    scanlines = scanline_rescan_evidence(image, valid)
    if scanlines is not None:
        result["frame_quality"] = {"state": "quality_error", "reason_code": "scanline_rescan",
                                   "reason": "发现异常扫线", "scanline_rescan": scanlines}
        return result
    ghosts = multi_tip_evidence(image, valid)
    if ghosts is not None:
        if ghosts["confidence"] == "strong":
            result["frame_quality"] = {"state": "quality_error", "reason_code": "multi_tip",
                                       "reason": "检测到高可信重影", "multi_tip": ghosts}
        else:
            result["tip_replica_hint"] = ghosts
    return result


def matching_tip_ghosts(first: dict | None, second: dict | None) -> bool:
    if first is None or second is None:
        return False
    if first.get("confidence") != "strong" or second.get("confidence") != "strong":
        return False
    ax, ay = first["dx_px"], first["dy_px"]
    bx, by = second["dx_px"], second["dy_px"]
    # The sign of the replica displacement can swap between frames.
    error = min(math.hypot(ax - bx, ay - by), math.hypot(ax + bx, ay + by))
    return error <= max(1.5, .15 * min(math.hypot(ax, ay), math.hypot(bx, by)))


class StableScanFailure(RuntimeError):
    """Retain completed frames so quality failures cannot be mistaken for drift."""

    def __init__(self, message: str, scans: tuple[Scan, ...]) -> None:
        super().__init__(message)
        self.scans = scans

    @property
    def persistent_tip_problem(self) -> str | None:
        if len(self.scans) < 2 or self.scans[-1].id == self.scans[-2].id:
            return None
        first, second = (scan.stability or {} for scan in self.scans[-2:])
        if matching_tip_ghosts(first.get("multi_tip"), second.get("multi_tip")):
            return "multi_tip"
        return None


@dataclass(frozen=True)
class ScanFailure:
    failed_index: int
    cause: Exception

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "failed_index",
            integer_at_least(self.failed_index, "failed_index", 0),
        )
        if not isinstance(self.cause, Exception):
            raise ValueError("A scan failure must retain its originating exception")

    @property
    def message(self) -> str:
        return f"{type(self.cause).__name__}: {self.cause}"


@dataclass(frozen=True)
class ScanBatchResult:
    scans: tuple[Scan, ...]
    failure: ScanFailure | None = None
    completed_items: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "scans", tuple(self.scans))
        if any(not isinstance(scan, Scan) for scan in self.scans):
            raise ValueError("scans must contain only Scan values")
        if self.failure is not None and not isinstance(self.failure, ScanFailure):
            raise ValueError("failure must be a ScanFailure when present")
        if self.failure is None and not self.scans:
            raise ValueError("A successful scan batch must contain at least one scan")
        # A map queue item can yield an overview and several local images.
        count = len(self.scans) if self.completed_items is None else integer_at_least(
            self.completed_items, "completed_items", 0)
        if count > len(self.scans):
            raise ValueError("Completed queue items must have a saved scan")
        object.__setattr__(self, "completed_items", count)
        if self.failure is not None and self.failure.failed_index != count:
            raise ValueError(
                "A sequential scan batch must preserve exactly the completed prefix"
            )

    @property
    def complete(self) -> bool:
        return self.failure is None

    @property
    def cancelled(self) -> bool:
        return self.failure is not None and isinstance(self.failure.cause, CancelledError)


class ScanService:
    STABILITY_MAX_FRAMES = MAX_SCAN_FRAMES

    def __init__(
        self,
        nanonis_service: NanonisService,
        repository: ScanRepository,
    ) -> None:
        self.nanonis_service = nanonis_service
        self.repository = repository
        self._next_scan_direction = "up"
        # A reconnect or process restart cannot prove an interrupted native
        # operation completed. Restore the device write gate before any writes.
        with repository.database.connect() as connection:
            pending = connection.execute(
                "SELECT id, state FROM tip_recovery_events "
                "WHERE state IN ('pending', 'executing', 'unknown') LIMIT 1"
            ).fetchone()
            events = connection.execute(
                "SELECT evidence_json FROM tip_recovery_events ORDER BY created_at DESC"
            ).fetchall()
        self.tip_epoch = next((value["tip_epoch"] for row in events
                               if (value := json.loads(row["evidence_json"])).get("tip_epoch")), "")
        if pending is not None:
            nanonis_service.restore_tip_shaper_unknown(dict(pending))

    @property
    def next_scan_direction(self) -> str:
        return self._next_scan_direction

    def acquire(
        self,
        config: ScanConfig,
        timeout_ms: int | None = None,
        *,
        role: ScanRole | str = ScanRole.INITIAL,
        operator_confirmed: bool = False,
        cancel_event: Event | None = None,
        workpoint: dict | None = None,
        grid_context: dict | None = None,
        on_preview: Callable[[ScanConfig, np.ndarray], None] | None = None,
    ) -> Scan:
        """Return the final frame of a stable sequence using the default tolerance."""
        return self.acquire_stable(
            config, 5.0, timeout_ms, role=role, operator_confirmed=operator_confirmed,
            cancel_event=cancel_event, workpoint=workpoint, grid_context=grid_context,
            on_preview=(lambda number, cfg, image: on_preview(cfg, image)) if on_preview else None,
        )

    def _acquire_frame(
        self, config, timeout_ms=None, *, operator_confirmed=False, cancel_event=None,
        workpoint=None, grid_context=None, on_preview=None,
    ) -> Scan:
        if operator_confirmed is not True:
            raise PermissionError("请先确认本次扫描的具体参数与开始/结束操作")
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("扫描已取消")
        self._validate_analysis_config(config)
        effective_timeout_ms = (
            None if timeout_ms is None
            else integer_at_least(timeout_ms, "timeout_ms", 1)
        )
        acquired = self.nanonis_service.acquire_scan(
            config, timeout_ms=effective_timeout_ms, operator_confirmed=True,
            cancel_event=cancel_event, scan_direction=self._next_scan_direction,
            **({"on_preview": on_preview} if on_preview is not None else {}),
        )
        self._next_scan_direction = "down" if self._next_scan_direction == "up" else "up"
        # The device returns only complete frames. A Stop received during the
        # transfer must not discard that evidence; callers stop before the next action.
        scan_workpoint = deepcopy(workpoint) if workpoint is not None else {}
        scan_workpoint["tip_epoch"] = self.tip_epoch
        return Scan(config=acquired.config, channels=acquired.channels, workpoint=scan_workpoint,
                    grid_context=deepcopy(grid_context))

    def acquire_stable(
        self, config: ScanConfig, tolerance_px: float, timeout_ms: int | None = None, *,
        operator_confirmed: bool = False, cancel_event: Event | None = None,
        on_progress: Callable[[str], None] | None = None,
        role: ScanRole | str = ScanRole.INITIAL,
        workpoint: dict | None = None, grid_context: dict | None = None,
        before_frame: Callable[[int], None] | None = None,
        on_frame: Callable[[int, Scan], None] | None = None,
        accept_stable_frame: Callable[[int, Scan], bool] | None = None,
        on_preview: Callable[[int, ScanConfig, np.ndarray], None] | None = None,
    ) -> Scan:
        """Return a stable frame. Additional scientific checks can request another
        adjacent comparison using the remaining budget of this same sequence.
        """
        role = self.repository.validate_role(role)
        if role not in {ScanRole.INITIAL, ScanRole.APPLICATION, ScanRole.PREPARATION, ScanRole.POST}:
            raise ValueError("历史局部图角色不能用于新的稳定扫描")
        if role is not ScanRole.INITIAL and before_frame is None:
            raise PermissionError("真机稳定扫描需要逐帧操作授权")
        tolerance_px = finite_float(tolerance_px, "允许位移")
        if tolerance_px < 0:
            raise ValueError("允许位移不能小于零")
        self._validate_analysis_config(config)
        validate_tip_scan_resolution(config)
        if operator_confirmed is not True:
            raise PermissionError("请先确认稳定扫描参数及最多五帧的稳定性检查")
        sequence_id = uuid4().hex
        previous = previous_state = None
        previous_quality_bad = False
        attempts = []
        frame_ids = []
        frames = []
        last_reason = "尚无相邻帧"
        for number in range(1, self.STABILITY_MAX_FRAMES + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("稳定扫描已停止；已完成帧保留")
            if on_progress is not None:
                on_progress(f"稳定扫描 {number}/{self.STABILITY_MAX_FRAMES} · 等待完整帧")
            if before_frame is not None and before_frame(number) is False:
                raise PermissionError("未授权本帧扫描，已停止")
            before = self.nanonis_service.read_workpoint()
            if not before["z_feedback"] or before["z_status"] != 2:
                raise ValueError("稳定扫描需要 Z 反馈为 On；未启动本帧扫描")
            expected = imaging_readback(workpoint)
            if any(not math.isclose(before[key], expected[key], rel_tol=1e-6)
                   for key in ("bias_v", "setpoint_a") if key in expected):
                raise ValueError("本帧与预定成像工作点不同，未启动扫描")
            if previous_state is not None and not _scan_workpoint_matches(before, previous_state):
                raise ValueError("相邻帧的成像工作点已改变，未启动本帧扫描")
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("稳定扫描已停止；尚未启动下一帧")
            direction = self.next_scan_direction
            # Stable-scan Stop takes effect between full frames. Do not send a
            # cancellation to the controller halfway through this acquisition.
            scan_workpoint = deepcopy(workpoint) if workpoint is not None else deepcopy(before)
            scan_workpoint.update(scan_start_readback=deepcopy(before),
                                  scan_start_readback_at_utc=datetime.now(timezone.utc).isoformat())
            scan = self._acquire_frame(config, timeout_ms, operator_confirmed=True,
                                       workpoint=scan_workpoint, grid_context=grid_context,
                                       **({"on_preview": lambda cfg, image: on_preview(number, cfg, image)}
                                          if on_preview is not None else {}))
            frame_ids.append(scan.id)
            frames.append(scan)
            scan.preparation = {"kind": "stable_scan", "sequence_id": sequence_id,
                "frame_number": number, "frame_count": number,
                "max_frames": self.STABILITY_MAX_FRAMES, "scan_direction": direction,
                "frame_ids": list(frame_ids)}
            adopted = False
            quality_error = False
            evidence = {"state": "reference", "reason": "首帧，等待下一帧比较"}
            try:
                try:
                    after = self.nanonis_service.read_workpoint()
                except Exception as error:
                    scan.workpoint.update(scan_end_readback=None, scan_end_readback_error=str(error))
                    raise
                finally:
                    scan.workpoint["scan_end_readback_at_utc"] = datetime.now(timezone.utc).isoformat()
                scan.workpoint["scan_end_readback"] = deepcopy(after)
                if not _scan_workpoint_matches(after, before):
                    raise ValueError("扫描期间成像工作点或反馈状态改变，完整帧未采用")
                validate_tip_scan_resolution(scan.config)
                validate_grid_frame(config, scan.config, label="稳定")
                if role is not ScanRole.INITIAL or (grid_context or {}).get("sample_map_kind") in {"overview", "local"}:
                    if (config.pixels_x, config.pixels_y, config.channels, config.direction) != (
                            scan.config.pixels_x, scan.config.pixels_y, scan.config.channels, scan.config.direction):
                        raise ValueError("视野采样或通道读回与计划不一致")
                if not np.isfinite(scan.channels[ANALYSIS_CHANNEL]).all():
                    evidence = {"state": "quality_error", "reason_code": "invalid_pixels", "reason": "Z 图含无效像素"}
                    scan.preparation["frame_quality"] = evidence
                else:
                    scan.preparation.update(inspect_frame_quality(scan.channels[ANALYSIS_CHANNEL]))
                quality = scan.preparation["frame_quality"]
                quality_error = quality is not None
                if quality_error:
                    evidence = quality
                if previous is not None:
                    a, b = previous.config, scan.config
                    if (a.pixels_x != b.pixels_x or a.pixels_y != b.pixels_y
                            or a.channels != b.channels or a.direction != b.direction
                            or any(not math.isclose(getattr(a, key), getattr(b, key), rel_tol=1e-6, abs_tol=1e-12)
                                   for key in ("center_x", "center_y", "size_x", "size_y"))):
                        raise ValueError("稳定扫描视野或采样配置改变，不能比较相邻帧")
                    if not quality_error and previous_quality_bad:
                        # Keep adjacent-frame geometry/workpoint checks above,
                        # but require two clean frames after a rejected frame.
                        evidence = {"state": "reference", "previous_scan_id": previous.id,
                                    "reason": "上一帧存在成像异常，等待下一张清晰帧比较"}
                    elif not quality_error:
                        result = compare_scan_stability(
                            previous.channels[ANALYSIS_CHANNEL], scan.channels[ANALYSIS_CHANNEL], tolerance_px,
                        )
                        evidence = result.to_dict()
                        evidence.update(
                            previous_scan_id=previous.id,
                            dx_nm=(result.dx_px * scan.config.size_x_nm / (scan.config.pixels_x - 1)
                                   if result.motion_px is not None else None),
                            dy_nm=(result.dy_px * scan.config.size_y_nm / (scan.config.pixels_y - 1)
                                   if result.motion_px is not None else None),
                        )
                        adopted = result.stable
                last_reason = evidence["reason"]
            except Exception as error:
                evidence = {"state": "error", "reason": f"{type(error).__name__}: {error}"}
                error.completed_scan = scan
                raise
            finally:
                cancelled = cancel_event is not None and cancel_event.is_set()
                adopted = adopted and not cancelled
                attempts.append({"scan_id": scan.id, "frame_number": number,
                                 "scan_direction": direction, **evidence})
                scan.stability = {"kind": "stable_scan", "sequence_id": sequence_id,
                    "tolerance_px": tolerance_px, "max_frames": self.STABILITY_MAX_FRAMES,
                    "adopted": adopted, "cancelled": cancelled, "attempts": deepcopy(attempts), **evidence}
                scan.preparation["adopted"] = adopted
                # Keep even rejected post-bias images on the post side of the archive.
                saved_role = role if adopted or role is ScanRole.POST else ScanRole.PREPARATION
                self.repository.add(scan, role=saved_role)
                _logger.info(
                    "扫描稳定检查 %d/%d：sequence=%s scan=%s state=%s adopted=%s cancelled=%s path=%s",
                    number, self.STABILITY_MAX_FRAMES, sequence_id, scan.id,
                    evidence["state"], adopted, cancelled, scan.zarr_path,
                )
                if on_frame is not None:
                    on_frame(number, scan)
            if cancelled or (cancel_event is not None and cancel_event.is_set()):
                raise CancelledError("稳定扫描已停止；完整帧已留档，不进入后续流程")
            if on_progress is not None:
                motion = evidence.get("motion_px")
                detail = f" · 整体 {motion:.3f} px · 局部残差 {evidence['deformation_px']:.3f} px" if motion is not None else ""
                on_progress(f"稳定扫描 {number}/{self.STABILITY_MAX_FRAMES} · {last_reason}{detail}")
            if adopted and (accept_stable_frame is None or accept_stable_frame(number, scan)):
                return scan
            previous, previous_state = scan, before
            previous_quality_bad = quality_error
        raise StableScanFailure(
            f"稳定扫描 {self.STABILITY_MAX_FRAMES} 帧内未稳定：{last_reason}；完整帧已留档，已停止后续操作",
            tuple(frames),
        )

    def scan_sample_map(
        self, configs: Sequence[ScanConfig], tolerance_px: float, *,
        operator_confirmed: bool = False, cancel_event: Event | None = None,
        on_scan: Callable[[Scan], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_preview: Callable[[int, ScanConfig, np.ndarray], None] | None = None,
        on_map_start: Callable[[str], None] | None = None,
    ) -> ScanBatchResult:
        """Measure each overview and its assembly-interior cells in a single coordinate frame."""
        if operator_confirmed is not True:
            raise PermissionError("请先确认概览及其范围内的局部扫描")
        configs = tuple(configs)
        if not configs:
            raise ValueError("请至少设置一个概览")
        for config in configs:
            self._validate_analysis_config(config)
            if min(config.size_x, config.size_y) < GRID_SIDE_M:
                raise ValueError("概览宽高至少为 7 nm")
            if (config.pixels_x, config.pixels_y) != (MAP_PIXELS, MAP_PIXELS):
                raise ValueError("地图概览与局部扫描采用 512 × 512 像素")
        acquisition = {
            "map_acquisition_id": uuid4().hex,
            "device_source": "nanonis",
        }
        if on_map_start is not None:
            on_map_start(acquisition["map_acquisition_id"])
        measured: set[str] = set()
        scans: list[Scan] = []

        def capture(config: ScanConfig, context: dict, label: str, reference: dict | None = None) -> Scan:
            def report(message: str) -> None:
                if on_progress is not None:
                    on_progress(f"{label} · {message}")

            return self.acquire_stable(
                config, tolerance_px, role=ScanRole.INITIAL, operator_confirmed=True,
                cancel_event=cancel_event, grid_context={**acquisition, **context},
                workpoint=reference, on_progress=report, on_preview=on_preview,
            )

        for index, config in enumerate(configs):
            try:
                overview = capture(config, {"sample_map_kind": "overview"}, f"概览 {index + 1}/{len(configs)}")
                scans.append(overview)
                tiles = survey_tiles(overview)
                overview.preparation["survey_tiles"] = [
                    {"tile_id": key, "config": tile.to_dict()} for key, tile in tiles
                ]
                self.repository.update_preparation(overview)
                if on_scan is not None:
                    on_scan(overview)
                pending = [(key, tile) for key, tile in tiles if key not in measured]
                for number, (key, tile) in enumerate(pending, 1):
                    local = capture(
                        tile, {"sample_map_kind": "local", "tile_id": key, "overview_scan_id": overview.id},
                        f"局部格 {number}/{len(pending)}", overview.workpoint,
                    )
                    scans.append(local)
                    measured.add(key)
                    if on_scan is not None:
                        on_scan(local)
            except Exception as error:
                return ScanBatchResult(tuple(scans), ScanFailure(index, error), completed_items=index)
        return ScanBatchResult(tuple(scans), completed_items=len(configs))

    def acquire_many(
        self,
        configs: Sequence[ScanConfig],
        timeout_ms: int | None = None,
        *,
        role: ScanRole | str = ScanRole.INITIAL,
        operator_confirmed: bool = False,
        cancel_event: Event | None = None,
        on_scan: Callable[[Scan], None] | None = None,
        stability_tolerance_px: float | None = 5.0,
        on_progress: Callable[[str], None] | None = None,
    ) -> ScanBatchResult:
        """Save one adopted image for each stable queue item."""
        configs = tuple(configs)
        if operator_confirmed is not True:
            raise PermissionError("请先确认扫描队列中每个扫描的具体参数和动作")
        if not configs:
            raise ValueError("At least one scan configuration is required")
        role = self.repository.validate_role(role)
        tolerance = finite_float(5.0 if stability_tolerance_px is None else stability_tolerance_px, "允许位移")
        if tolerance < 0:
            raise ValueError("允许位移不能小于零")
        effective_timeout_ms = (
            None if timeout_ms is None
            else integer_at_least(timeout_ms, "timeout_ms", 1)
        )
        for index, config in enumerate(configs):
            try:
                self._validate_analysis_config(config)
                validate_tip_scan_resolution(config)
            except ValueError as error:
                raise ValueError(f"Scan {index + 1}: {error}") from error
        completed: list[Scan] = []
        for index, config in enumerate(configs):
            try:
                scan = self.acquire_stable(
                    config, tolerance, effective_timeout_ms, role=role, operator_confirmed=True,
                    cancel_event=cancel_event, on_progress=on_progress,
                )
                completed.append(scan)
            except Exception as error:
                return ScanBatchResult(
                    tuple(completed),
                    failure=ScanFailure(index, error),
                )
            if on_scan is not None:
                on_scan(completed[-1])
        return ScanBatchResult(tuple(completed))

    @staticmethod
    def _validate_analysis_config(config: ScanConfig) -> None:
        if ANALYSIS_CHANNEL not in config.channels:
            raise ValueError(
                "Analysis scans require the Z channel for annotation, training, "
                "recognition, and before/after comparison"
            )
