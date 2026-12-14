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
from sitetune_stm.science.corral_tip import (
    CORRAL_LOCAL_REPLICA_METHOD, CORRAL_REPLICA_METHOD, CORRAL_STREAK_METHOD, consistent_replica_offsets,
    corral_replica_evidence, corral_tip_evidence,
)
from sitetune_stm.science.scan_stability import compare_scan_stability
from sitetune_stm.science.scanline_artifacts import scanline_rescan_evidence
from sitetune_stm.science.scan_grid import GRID_SIDE_M, validate_grid_frame
from sitetune_stm.science.survey import MAP_PIXELS, survey_tiles
from sitetune_stm.science.tip_artifacts import (
    MIN_ANALYSIS_SIDE, MULTI_TIP_METHOD, multi_tip_evidence, tip_resolution_supported,
)
from sitetune_stm.device.controller import NanonisService
from sitetune_stm.science.corral_region import REGION_MATCH_POLICY


_logger = logging.getLogger(__name__)
MAX_SCAN_FRAMES = 5
OPERATOR_IMAGE_PROFILES = frozenset({"iv_overview", "corral_initial"})
CORRAL_IMAGE_RECOVERY_POLICY = "repair-image-quality-v1"


def iv_frame_duration_s(config: ScanConfig) -> float | None:
    """Nominal raster time for one I–V image, including forward and return lines."""
    for side, seconds in ((100e-9, 210.), (GRID_SIDE_M, 105.)):
        if all(math.isclose(extent, side, rel_tol=1e-6) for extent in (config.size_x, config.size_y)):
            return seconds
    return None


def _scan_workpoint_matches(readback: dict, reference: dict) -> bool:
    return (
        readback["z_feedback"] and readback["z_status"] == 2
        and all(math.isclose(readback[key], reference[key], rel_tol=1e-6, abs_tol=0)
                for key in ("bias_v", "setpoint_a"))
    )


def validate_tip_scan_resolution(config: ScanConfig) -> None:
    if not tip_resolution_supported((config.pixels_y, config.pixels_x)):
        raise ValueError(f"针尖质量检查的有效短边至少需要 {MIN_ANALYSIS_SIDE} 像素，请提高扫描分辨率")


def _multi_tip_quality(ghosts):
    message = ("操纵前后对照检出局部重影" if ghosts.get("method") == CORRAL_LOCAL_REPLICA_METHOD
               else "检测到高可信重影")
    if ghosts.get("review_profile"):
        message = "复扫检出明显重影"
    return {"state": "quality_error", "reason_code": "multi_tip",
            "reason": message, "multi_tip": ghosts}


def against_reference(reference: Scan, detector=corral_replica_evidence):
    """Bind each post-contact check to the same pre-contact Z measurement."""
    def inspect(frame):
        evidence = detector(reference.channels[ANALYSIS_CHANNEL], frame.channels[ANALYSIS_CHANNEL])
        return {**evidence, "reference_scan_id": reference.id} if evidence is not None else None
    return inspect


def inspect_frame_quality(image, valid=None, *, profile="default") -> dict:
    """Keep nonblocking replica hints alongside the frame's rescan decision."""
    if profile not in {"default", "corral", *OPERATOR_IMAGE_PROFILES}:
        raise ValueError("未知的扫描图像质量检查配置")
    result = {"tip_check_method": MULTI_TIP_METHOD, "frame_quality": None}
    if profile in OPERATOR_IMAGE_PROFILES:
        return {**result, "frame_quality_profile": profile, "dense_texture_check": False,
                "scanline_check": False, "replica_check": False, "pixel_integrity_check": False,
                "image_quality_source": "operator"}
    if profile == "corral":
        result["tip_quality_profile"] = profile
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
    if profile == "corral":
        ghosts = corral_tip_evidence(ghosts)
    if ghosts is not None:
        if ghosts["confidence"] == "strong":
            result["frame_quality"] = _multi_tip_quality(ghosts)
        else:
            result["tip_replica_hint"] = ghosts
    return result


def _strong_tip_offsets(evidence):
    if not evidence or evidence.get("confidence") != "strong":
        return ()
    primary = (evidence.get("dx_px"), evidence.get("dy_px"))

    def valid(pair):
        return (isinstance(pair, (list, tuple)) and len(pair) == 2
                and all(isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(v) for v in pair)
                and math.hypot(*pair) > 0)

    if not valid(primary):
        return ()
    if evidence.get("method") == CORRAL_REPLICA_METHOD:
        # Only the reference comparison publishes independently validated equivalent
        # image offsets. Other detectors may publish unverified search candidates.
        offsets = evidence.get("supported_image_offsets_px")
        if isinstance(offsets, (list, tuple)):
            verified = [tuple(pair) for pair in offsets if valid(pair)]
            if primary in verified:
                return verified
    return (primary,)


def _local_replica_pair(first, second):
    if (first.get("method") != CORRAL_LOCAL_REPLICA_METHOD or second.get("method") != CORRAL_LOCAL_REPLICA_METHOD
            or not first.get("reference_scan_id") or first["reference_scan_id"] != second.get("reference_scan_id")):
        return None
    for a in first.get("local_windows") or ():
        for b in second.get("local_windows") or ():
            if a["bounds_px"] != b["bounds_px"]:
                continue
            offsets = (a["dx_px"], a["dy_px"]), (b["dx_px"], b["dy_px"])
            if not consistent_replica_offsets(*offsets):
                continue
            blocks_a, blocks_b = ({(item["row"], item["col"]) for item in window["block_evidence"]}
                                  for window in (a, b))
            common = blocks_a & blocks_b
            if len(common) >= 3 and len({r for r, _ in common}) >= 2 and len({c for _, c in common}) >= 2:
                return offsets
    return None


def matching_tip_offset_pair(first: dict | None, second: dict | None) -> tuple[tuple[float, float], tuple[float, float]] | None:
    a, b = _strong_tip_offsets(first), _strong_tip_offsets(second)
    if not a or not b:
        return None
    if CORRAL_LOCAL_REPLICA_METHOD in (first.get("method"), second.get("method")):
        return _local_replica_pair(first, second)
    for before in a:
        for after in b:
            if consistent_replica_offsets(before, after):
                return before, after
    return None


def matching_tip_ghosts(first: dict | None, second: dict | None) -> bool:
    return matching_tip_offset_pair(first, second) is not None


def confirmed_tip_pair(first, second) -> bool:
    """Matching single-frame peaks can also persist on a periodic surface."""
    if not first or not second or not first.get("reference_scan_id"):
        return False
    return (first["reference_scan_id"] == second.get("reference_scan_id")
            and first.get("method") in (CORRAL_REPLICA_METHOD, CORRAL_LOCAL_REPLICA_METHOD)
            and first["method"] == second.get("method") and matching_tip_ghosts(first, second))


def _streak_region(evidence):
    if (not isinstance(evidence, dict) or evidence.get("method") != CORRAL_STREAK_METHOD
            or evidence.get("confidence") != "strong"
            or not isinstance(evidence.get("reference_scan_id"), str) or not evidence["reference_scan_id"]):
        return None
    bounds = evidence.get("region_norm_xyxy")
    if (not isinstance(bounds, (list, tuple)) or len(bounds) != 4
            or not all(isinstance(v, (float, int, np.floating, np.integer))
                       and not isinstance(v, bool) and 0 <= v <= 1 for v in bounds)):
        return None
    x0, y0, x1, y1 = bounds
    return bounds if x0 < x1 and y0 < y1 else None


def _independent_verification_pair(first: Scan, second: Scan, reference_id: str) -> bool:
    p, q = first.preparation or {}, second.preparation or {}
    return (bool(p.get("sequence_id")) and p["sequence_id"] == q.get("sequence_id")
            and isinstance(p.get("frame_number"), int) and q.get("frame_number") == p["frame_number"] + 1
            and reference_id not in (first.id, second.id)
            and not np.array_equal(first.channels[ANALYSIS_CHANNEL], second.channels[ANALYSIS_CHANNEL]))


def _persistent_tip_problem(scans: Sequence[Scan]) -> str | None:
    if not scans:
        return None
    last = scans[-1]
    streaks = (last.stability or {}).get("corral_streaks")
    if _streak_region(streaks) is not None and streaks["reference_scan_id"] != last.id:
        return "corral_streaks"
    if len(scans) < 2:
        return None
    first, second = scans[-2:]
    if first.id == second.id:
        return None
    a, b = first.stability or {}, second.stability or {}
    if b.get("duplicate_replica_frame_id") == first.id or b.get("duplicate_streak_frame_id") == first.id:
        return None
    if (confirmed_tip_pair(a.get("multi_tip"), b.get("multi_tip"))
            and _independent_verification_pair(first, second, a["multi_tip"]["reference_scan_id"])):
        return "multi_tip"
    return None


class StableScanFailure(RuntimeError):
    """Retain completed frames so quality failures cannot be mistaken for drift."""

    def __init__(self, message: str, scans: tuple[Scan, ...]) -> None:
        super().__init__(message)
        self.scans = scans

    @property
    def persistent_tip_problem(self) -> str | None:
        return _persistent_tip_problem(self.scans)

    @property
    def image_recovery_required(self) -> bool:
        return bool(self.scans and (self.scans[-1].stability or {}).get("image_recovery_required"))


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
    POST_MAX_FRAMES = 2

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
        workpoint=None, grid_context=None, on_preview=None, frame_duration_s=None,
        accept_nonfinite_pixels=False,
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
            **({"frame_duration_s": frame_duration_s} if frame_duration_s is not None else {}),
            **({"on_preview": on_preview} if on_preview is not None else {}),
            **({"accept_nonfinite_pixels": True} if accept_nonfinite_pixels else {}),
        )
        self._next_scan_direction = "down" if self._next_scan_direction == "up" else "up"
        # Preserve the native arrays, including operator-accepted undefined
        # survey pixels. Stop during transfer must not discard received evidence.
        scan_workpoint = deepcopy(workpoint) if workpoint is not None else {}
        scan_workpoint["tip_epoch"] = self.tip_epoch
        timing = getattr(acquired, "scan_timing", None)
        return Scan(config=acquired.config, channels=acquired.channels, workpoint=scan_workpoint,
                    grid_context=deepcopy(grid_context),
                    preparation={"scan_timing": timing} if timing is not None else None)

    def acquire_stable(
        self, config: ScanConfig, tolerance_px: float, timeout_ms: int | None = None, *,
        operator_confirmed: bool = False, cancel_event: Event | None = None,
        frame_duration_s: float | None = None,
        on_progress: Callable[[str], None] | None = None,
        role: ScanRole | str = ScanRole.INITIAL,
        workpoint: dict | None = None, grid_context: dict | None = None,
        before_frame: Callable[[int], None] | None = None,
        on_frame: Callable[[int, Scan], None] | None = None,
        accept_stable_frame: Callable[[int, Scan], bool] | None = None,
        review_post_frame: Callable[[int, Scan], bool] | None = None,
        corral_review_frame: Callable[[int, Scan], bool] | None = None,
        frame_quality_profile: str = "default",
        replica_check: Callable[[Scan], dict | None] | None = None,
        streak_check: Callable[[Scan], dict | None] | None = None,
        on_preview: Callable[[int, ScanConfig, np.ndarray], None] | None = None,
    ) -> Scan:
        """Use adjacent baseline stability, or the designated post-frame reviewer.

        Each I–V post frame is saved before review. Its reviewer compares it with
        the original pre-bias image and can request one more acquisition.
        Corral verification accepts the first frame identifying the target fence,
        within five captures. Replica recovery requires two independent matching
        post frames even when other image faults allow immediate cleaning.
        """
        role = self.repository.validate_role(role)
        if role not in {ScanRole.INITIAL, ScanRole.APPLICATION, ScanRole.PREPARATION, ScanRole.POST}:
            raise ValueError("历史局部图角色不能用于新的稳定扫描")
        post_review = review_post_frame is not None
        corral_review = corral_review_frame is not None
        if frame_quality_profile not in {"default", "corral"}:
            raise ValueError("未知的扫描图像质量检查配置")
        if corral_review and (role is not ScanRole.POST or post_review or accept_stable_frame is not None
                or (grid_context or {}).get("corral_stage") != "verification"
                or not (grid_context or {}).get("corral_run_id") or frame_quality_profile != "corral"):
            raise ValueError("单帧围栏复核仅用于已授权围栏任务的操纵后原区复扫")
        if post_review and (role is not ScanRole.POST or accept_stable_frame is not None):
            raise ValueError("逐帧复核仅用于 I–V 后图")
        if replica_check is not None and role is not ScanRole.POST:
            raise ValueError("参考图重影核对仅用于操纵后复扫")
        if streak_check is not None and (role is not ScanRole.POST or post_review
                or (grid_context or {}).get("corral_stage") != "verification"
                or not (grid_context or {}).get("corral_run_id")):
            raise ValueError("局部横向拖痕核对仅用于围栏操纵后的原区复扫")
        context = grid_context or {}
        model_region_review = context.get("corral_region_policy") == REGION_MATCH_POLICY
        repair_image_quality = (corral_review and context.get("corral_image_recovery_policy")
                                == CORRAL_IMAGE_RECOVERY_POLICY)
        baseline_region_review = (model_region_review and role is ScanRole.PREPARATION
                                  and context.get("corral_stage") == "baseline"
                                  and context.get("corral_run_id") and accept_stable_frame is not None)
        if (frame_quality_profile == "default" and role is ScanRole.INITIAL
                and context.get("device_source") == "nanonis"
                and context.get("sample_map_kind") == "overview"
                and context.get("map_acquisition_id")
                and not context.get("corral_stage") and not context.get("corral_run_id")
                and all(math.isclose(extent, 100e-9, rel_tol=1e-6)
                        for extent in (config.size_x, config.size_y))):
            frame_quality_profile = "iv_overview"
        corral_stage = context.get("corral_stage")
        initial_corral_side = {"overview": 100e-9, "source": 20e-9, "baseline": 20e-9}.get(corral_stage)
        if (frame_quality_profile == "default" and initial_corral_side is not None
                and context.get("device_source") == "nanonis" and context.get("map_acquisition_id")
                and context.get("coordinate_id") and context.get("overview_started_at")
                and ((corral_stage in {"overview", "source"} and role is ScanRole.INITIAL)
                     or (corral_stage == "baseline" and role is ScanRole.PREPARATION and context.get("corral_run_id")))
                and all(math.isclose(extent, initial_corral_side, rel_tol=1e-6)
                        for extent in (config.size_x, config.size_y))):
            frame_quality_profile = "corral_initial"
        operator_image_quality = frame_quality_profile in OPERATOR_IMAGE_PROFILES
        max_frames = self.POST_MAX_FRAMES if post_review else self.STABILITY_MAX_FRAMES
        sequence_kind = "corral_post_review" if corral_review else "post_scan" if post_review else "stable_scan"
        label = "围栏操纵后复扫" if corral_review else "操纵后复扫" if post_review else "稳定扫描"
        if role is not ScanRole.INITIAL and before_frame is None:
            raise PermissionError("真机稳定扫描需要逐帧操作授权")
        tolerance_px = finite_float(tolerance_px, "允许位移")
        if tolerance_px < 0:
            raise ValueError("允许位移不能小于零")
        self._validate_analysis_config(config)
        validate_tip_scan_resolution(config)
        if operator_confirmed is not True:
            raise PermissionError(f"请先确认{label}参数及最多 {max_frames} 帧的计划")
        sequence_id = uuid4().hex
        previous = previous_state = None
        previous_quality_bad = False
        attempts = []
        frame_ids = []
        frames = []
        last_reason = "尚无相邻帧"
        for number in range(1, max_frames + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("稳定扫描已停止；已完成帧保留")
            if on_progress is not None:
                timing = f" · 预计每帧 {frame_duration_s:g} 秒" if frame_duration_s is not None else ""
                on_progress(f"{label} {number}/{max_frames}{timing} · 等待完整帧")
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
                                       frame_duration_s=frame_duration_s,
                                       **({"accept_nonfinite_pixels": True}
                                          if operator_image_quality or (corral_review and model_region_review) else {}),
                                       **({"on_preview": lambda cfg, image: on_preview(number, cfg, image)}
                                          if on_preview is not None else {}))
            frame_ids.append(scan.id)
            frames.append(scan)
            scan.preparation = {**(scan.preparation or {}), "kind": sequence_kind, "sequence_id": sequence_id,
                "frame_number": number, "frame_count": number,
                "max_frames": max_frames, "scan_direction": direction,
                "frame_ids": list(frame_ids)}
            adopted = False
            quality_error = False
            evidence = {"state": "reference", "reason": "首帧，等待下一帧比较"}
            try:
                restore_error = scan.preparation.get("scan_timing", {}).get("restore_error")
                try:
                    after = self.nanonis_service.read_workpoint()
                except Exception as error:
                    scan.workpoint.update(scan_end_readback=None, scan_end_readback_error=str(error))
                    if not restore_error:
                        raise
                else:
                    scan.workpoint["scan_end_readback"] = deepcopy(after)
                finally:
                    scan.workpoint["scan_end_readback_at_utc"] = datetime.now(timezone.utc).isoformat()
                if restore_error:
                    raise ValueError(f"扫描完成后未能恢复原生扫速：{restore_error}")
                if not _scan_workpoint_matches(after, before):
                    raise ValueError("扫描期间成像工作点或反馈状态改变，完整帧未采用")
                validate_tip_scan_resolution(scan.config)
                validate_grid_frame(config, scan.config, label="稳定")
                if role is not ScanRole.INITIAL or (grid_context or {}).get("sample_map_kind") in {"overview", "local"}:
                    if (config.pixels_x, config.pixels_y, config.channels, config.direction) != (
                            scan.config.pixels_x, scan.config.pixels_y, scan.config.channels, scan.config.direction):
                        raise ValueError("视野采样或通道读回与计划不一致")
                if not operator_image_quality and not np.isfinite(scan.channels[ANALYSIS_CHANNEL]).all():
                    evidence = {"state": "quality_error", "reason_code": "invalid_pixels", "reason": "Z 图含无效像素"}
                    scan.preparation["frame_quality"] = evidence
                else:
                    scan.preparation.update(inspect_frame_quality(scan.channels[ANALYSIS_CHANNEL],
                                                                 profile=frame_quality_profile))
                quality = scan.preparation["frame_quality"]
                # A real second image can overlap a lattice peak. Always
                # compare with the baseline, even for a single-frame hit.
                suspect = quality is not None and quality.get("reason_code") == "multi_tip"
                if replica_check is not None and (suspect or quality is None):
                    ghosts = replica_check(scan)
                    if frame_quality_profile == "corral":
                        ghosts = corral_tip_evidence(ghosts)
                    if ghosts is not None and ghosts["confidence"] == "strong":
                        quality = _multi_tip_quality(ghosts)
                    elif suspect:
                        # Keep the rescan request without authorizing a tip contact.
                        quality = {**quality, "reason": "疑似重影，前后图未确认新增副像",
                                   "multi_tip": {**quality["multi_tip"], "confidence": "review"}}
                    elif ghosts is not None:
                        scan.preparation.setdefault("tip_replica_hint", ghosts)
                    scan.preparation["frame_quality"] = quality
                if streak_check is not None and (quality is None or quality.get("reason_code") in
                                                 {"multi_tip", "scanline_rescan"}):
                    streaks = streak_check(scan)
                    if _streak_region(streaks) is not None:
                        streak_label = ("大范围横向断带" if streaks.get("evidence_kind") == "widespread_scanline_disturbance"
                                        else "局部成片横向拖痕")
                        reason = f"操纵前后对照检出{streak_label}"
                        if quality is None:
                            quality = {"state": "quality_error", "reason_code": "corral_streaks"}
                        else:
                            reason = f"{quality['reason']}；{reason}"
                        quality = {**quality, "reason": reason, "corral_streaks": streaks}
                        scan.preparation["frame_quality"] = quality
                quality_error = quality is not None
                if quality_error:
                    evidence = quality
                elif post_review:
                    evidence = {"state": "captured", "reason": "复扫图已通过采集检查"}
                elif corral_review:
                    evidence = {"state": "reviewable", "reason": "单帧达到围栏复核等级",
                                "method": "corral-single-frame-review-v1",
                                "review_confidence": "review" if scan.preparation.get("tip_replica_hint") else "clear"}
                if previous is not None:
                    a, b = previous.config, scan.config
                    if (a.pixels_x != b.pixels_x or a.pixels_y != b.pixels_y
                            or a.channels != b.channels or a.direction != b.direction
                            or any(not math.isclose(getattr(a, key), getattr(b, key), rel_tol=1e-6, abs_tol=1e-12)
                                   for key in ("center_x", "center_y", "size_x", "size_y"))):
                        raise ValueError("稳定扫描视野或采样配置改变，不能比较相邻帧")
                    replica = replica_check is not None and evidence.get("reason_code") == "multi_tip"
                    streaks = evidence.get("corral_streaks")
                    if (replica or streaks) and np.array_equal(
                            previous.channels[ANALYSIS_CHANNEL], scan.channels[ANALYSIS_CHANNEL]):
                        evidence = {**evidence, "reason": "相邻异常帧的原始 Z 图完全相同，等待独立复扫"}
                        if replica:
                            evidence["duplicate_replica_frame_id"] = previous.id
                        if streaks:
                            evidence["duplicate_streak_frame_id"] = previous.id
                    if not post_review and not corral_review and not quality_error and previous_quality_bad:
                        # Keep adjacent-frame geometry/workpoint checks above,
                        # but require two clean frames after a rejected frame.
                        evidence = {"state": "reference", "previous_scan_id": previous.id,
                                    "reason": "上一帧存在成像异常，等待下一张清晰帧比较"}
                    elif not post_review and not corral_review and not quality_error:
                        result = compare_scan_stability(
                            previous.channels[ANALYSIS_CHANNEL], scan.channels[ANALYSIS_CHANNEL], tolerance_px,
                            **({"check_scanline_quality": False, "allow_nonfinite": True}
                               if operator_image_quality else {}),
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
                # A lattice repeat in one image is not evidence for a tip contact.
                ghost = evidence.get("reason_code") == "multi_tip"
                if repair_image_quality and quality_error and not ghost:
                    evidence = {**evidence, "image_recovery_required": True,
                                "image_recovery_policy": CORRAL_IMAGE_RECOVERY_POLICY}
                # A recognizable boundary can disambiguate a periodic translation,
                # but must never override measured drift or invalid pixels.
                review_baseline = baseline_region_review and (
                    adopted or evidence.get("reason_code") == "ambiguous_translation")
                review_corral = corral_review and not quality_error
                if (review_corral or review_baseline) and not (cancel_event is not None and cancel_event.is_set()):
                    # The reviewer only measures the completed frame. Persist its
                    # decision and pixels together before returning control to the queue.
                    scan.stability = {"kind": sequence_kind, "sequence_id": sequence_id,
                                      "adopted": False, **evidence}
                    callback = corral_review_frame if corral_review else accept_stable_frame
                    adopted = bool(callback(number, scan))
                    if adopted and baseline_region_review and evidence.get("state") != "stable":
                        evidence = {**evidence, "stability_warning": dict(evidence),
                                    "quality_gate_overridden_by_region": True}
                    evidence = {**evidence, "review_accepted": adopted,
                                "state": "reviewed" if adopted else evidence["state"],
                                "reason": ("目标围栏边界与区域核对通过，按识别结果继续" if adopted else
                                           "目标围栏尚未确认，继续补扫")}
                last_reason = evidence["reason"]
            except Exception as error:
                adopted = False
                evidence = {"state": "error", "reason": f"{type(error).__name__}: {error}"}
                error.completed_scan = scan
                raise
            finally:
                cancelled = cancel_event is not None and cancel_event.is_set()
                adopted = adopted and not cancelled
                attempts.append({"scan_id": scan.id, "frame_number": number,
                                 "scan_direction": direction, **evidence})
                scan.stability = {"kind": sequence_kind, "sequence_id": sequence_id,
                    "tolerance_px": tolerance_px, "max_frames": max_frames,
                    "adopted": adopted, "cancelled": cancelled, "attempts": deepcopy(attempts), **evidence}
                scan.preparation["adopted"] = adopted
                # Keep even rejected post-bias images on the post side of the archive.
                saved_role = role if adopted or role is ScanRole.POST else ScanRole.PREPARATION
                self.repository.add(scan, role=saved_role)
                _logger.info(
                    "扫描稳定检查 %d/%d：sequence=%s scan=%s state=%s adopted=%s cancelled=%s path=%s",
                    number, max_frames, sequence_id, scan.id,
                    evidence["state"], adopted, cancelled, scan.zarr_path,
                )
                if on_frame is not None:
                    on_frame(number, scan)
            if cancelled or (cancel_event is not None and cancel_event.is_set()):
                raise CancelledError("稳定扫描已停止；完整帧已留档，不进入后续流程")
            if on_progress is not None:
                motion = evidence.get("motion_px")
                detail = f" · 整体 {motion:.3f} px · 局部残差 {evidence['deformation_px']:.3f} px" if motion is not None else ""
                on_progress(f"{label} {number}/{max_frames} · {last_reason}{detail}")
            if evidence.get("image_recovery_required"):
                raise StableScanFailure(f"{last_reason}；完整帧已留档，先清针再复扫", tuple(frames))
            if not adopted and ((not post_review and replica_check is not None and evidence.get("reason_code") == "multi_tip")
                    or evidence.get("corral_streaks")):
                problem = _persistent_tip_problem(frames)
                if problem:
                    if cancel_event is not None and cancel_event.is_set():
                        raise CancelledError("稳定扫描已停止；完整帧已留档，不进入后续流程")
                    description = ("复扫检出成片横向拖痕" if problem == "corral_streaks"
                                   else "连续两张复扫检出相同位移的高可信重影")
                    raise StableScanFailure(f"{description}，完整帧已留档", tuple(frames))
            if corral_review:
                if adopted:
                    return scan
            elif baseline_region_review:
                if adopted:
                    return scan
            elif review_post_frame is not None:
                if review_post_frame(number, scan):
                    return scan
            elif adopted and (accept_stable_frame is None or accept_stable_frame(number, scan)):
                return scan
            previous, previous_state = scan, before
            previous_quality_bad = quality_error
        if post_review:
            raise StableScanFailure(f"复扫已达 {max_frames} 帧，完整帧已留档", tuple(frames))
        if corral_review:
            raise StableScanFailure(f"围栏复扫 {max_frames} 帧内未取得可采用图：{last_reason}；完整帧已留档", tuple(frames))
        raise StableScanFailure(
            f"稳定扫描 {max_frames} 帧内未稳定：{last_reason}；完整帧已留档，已停止后续操作",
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
                frame_duration_s=iv_frame_duration_s(config),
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
