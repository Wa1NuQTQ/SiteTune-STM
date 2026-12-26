from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from copy import deepcopy
from datetime import datetime, timezone
import logging
import math
import json
from threading import Event
from uuid import uuid4

import numpy as np

from sitetune_stm.data.repositories import ScanRepository
from sitetune_stm.services.frame_quality import (
    TIP_PROBLEM_LABELS, acquisition_quality, frame_evidence, persistent_tip_problem, validate_tip_scan_resolution,
)
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, TIP_PROFILES, MAX_SCAN_FRAMES, Scan, ScanConfig, ScanRole, ScanSettings
from sitetune_stm.domain.values import finite_float, integer_at_least
from sitetune_stm.domain.workpoint import Workpoint, imaging_readback
from sitetune_stm.science.scan_grid import GRID_SIDE_M, validate_grid_frame
from sitetune_stm.science.survey import MAP_PIXELS, survey_tiles
from sitetune_stm.device.controller import NanonisService
from sitetune_stm.science.corral_region import REGION_MATCH_POLICY


_logger = logging.getLogger(__name__)


def apply_imaging_workpoint(device, point: Workpoint | None, confirmed, stop, authorize=None, phase="scan"):
    """Read back optional imaging settings once before a sequence of frames."""
    if point is None or not point.configured:
        return None
    if confirmed is not True:
        raise PermissionError("Scan setpoint not confirmed")
    if stop is not None and stop.is_set():
        raise CancelledError("Scan canceled")
    before = device.read_relocation_state()
    if not before["z_feedback"] or before["z_status"] != 2:
        raise ValueError("Verify feedback On before changing setpoints")
    target = point.resolve(before)
    after = before
    if not target.matches(before):
        if authorize:
            authorize("set_workpoint", {"phase": phase, "before": before, "target": target})
        after = device.apply_workpoint(target, expected_state=before, operator_confirmed=True, cancel_event=stop)
    if not after["z_feedback"] or after["z_status"] != 2 or not target.matches(after):
        raise ValueError("Setpoint or feedback readback differs from plan")
    return {"phase": phase, "requested": asdict(target), "before": before, "after": after,
            "readback_at_utc": datetime.now(timezone.utc).isoformat()}


def _scan_workpoint_matches(readback: dict, reference: dict) -> bool:
    return (
        readback["z_feedback"] and readback["z_status"] == 2
        and all(math.isclose(readback[key], reference[key], rel_tol=1e-6, abs_tol=0)
                for key in ("bias_v", "setpoint_a"))
    )


class StableScanFailure(RuntimeError):
    """Retain completed frames so quality failures cannot be mistaken for drift."""

    def __init__(self, message: str, scans: tuple[Scan, ...]) -> None:
        super().__init__(message)
        self.scans = scans

    @property
    def persistent_tip_problem(self) -> str | None:
        return persistent_tip_problem(*self.scans[-2:]) if len(self.scans) >= 2 else None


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
    def __init__(
        self,
        nanonis_service: NanonisService,
        repository: ScanRepository,
    ) -> None:
        self.nanonis_service = nanonis_service
        self.repository = repository
        self._next_scan_direction = "up"
        self.gold_overview = None
        # A reconnect or process restart cannot prove an interrupted tip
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
            raise PermissionError("Confirm scan settings and start/stop actions")
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Scan canceled")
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
        max_frames: int = MAX_SCAN_FRAMES,
        check_tip_problems: bool = False,
        tip_profile: str = TIP_PROFILES[0],
        streak_reference: Scan | None = None,
        on_preview: Callable[[int, ScanConfig, np.ndarray], None] | None = None,
    ) -> Scan:
        """All acquisitions share frame validation, drift and tip anomaly checks.

        Pre-action frames need a stable pair. Post-action reviewers can accept
        a clear frame immediately. They may request more within the same cap.
        """
        role = self.repository.validate_role(role)
        if role not in {ScanRole.INITIAL, ScanRole.APPLICATION, ScanRole.PREPARATION, ScanRole.POST}:
            raise ValueError("Legacy local scan role cannot start a stable scan")
        post_review = review_post_frame is not None
        corral_review = corral_review_frame is not None
        max_frames = integer_at_least(max_frames, "Frame count", 2)
        if max_frames > MAX_SCAN_FRAMES:
            raise ValueError(f"Up to {MAX_SCAN_FRAMES} frames per scan sequence")
        if corral_review and (role is not ScanRole.POST or post_review or accept_stable_frame is not None
                or (grid_context or {}).get("corral_stage") != "verification"
                or not (grid_context or {}).get("corral_run_id")):
            raise ValueError("Single-frame corral review requires an authorized post-action rescan of the assembly")
        if post_review and (role is not ScanRole.POST or accept_stable_frame is not None):
            raise ValueError("Frame-by-frame review is limited to I–V post-scans")
        if streak_reference is not None and role is not ScanRole.POST:
            raise ValueError("Reference scan-line checks require a post-scan")
        context = dict(grid_context or {})
        coordinate_id = getattr(self.nanonis_service, "corral_coordinate_id", None)
        if coordinate_id and context.get("device_source") == "nanonis":
            context.setdefault("coordinate_id", coordinate_id)
            context.setdefault("overview_started_at", datetime.now(timezone.utc).isoformat())
            grid_context = context
        model_region_review = context.get("corral_region_policy") == REGION_MATCH_POLICY

        baseline_region_review = (model_region_review and role is ScanRole.PREPARATION
                                  and context.get("corral_stage") == "baseline"
                                  and context.get("corral_run_id") and accept_stable_frame is not None)
        self._validate_analysis_config(config)
        validate_tip_scan_resolution(config, tip_profile)
        overview = role is ScanRole.INITIAL and context.get("sample_map_kind") == "overview"
        if overview and coordinate_id and min(config.size_x_nm, config.size_y_nm) >= 99.99:
            self.gold_overview = None
        sequence_kind = "corral_post_review" if corral_review else "post_scan" if post_review else "stable_scan"
        label = "Corral rescan" if corral_review else "Post-scan" if post_review else "Stability scan"
        if role is not ScanRole.INITIAL and before_frame is None:
            raise PermissionError("Instrument scans require per-frame authorization")
        tolerance_px = finite_float(tolerance_px, "Drift limit")
        if tolerance_px < 0:
            raise ValueError("Drift limit must be nonnegative")
        if operator_confirmed is not True:
            raise PermissionError(f"Confirm {label} settings and a limit of {max_frames} frames")
        sequence_id = uuid4().hex
        previous = previous_state = None
        attempts = []
        frame_ids = []
        frames = []
        last_reason = "No adjacent frame yet"
        for number in range(1, max_frames + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Scan stopped. Complete frames retained.")
            if on_progress is not None:
                timing = f" · About {frame_duration_s:g} s per frame" if frame_duration_s is not None else ""
                on_progress(f"{label} {number}/{max_frames}{timing} · Waiting for full frame")
            if coordinate_id and getattr(self.nanonis_service, "corral_coordinate_id", None) != coordinate_id:
                raise ValueError("Instrument coordinates changed. Rescan the overview.")
            if before_frame is not None and before_frame(number) is False:
                raise PermissionError("Frame not authorized. Stopped.")
            before = self.nanonis_service.read_workpoint()
            if not before["z_feedback"] or before["z_status"] != 2:
                raise ValueError("Z feedback must be On. Frame not started.")
            expected = imaging_readback(workpoint)
            if any(not math.isclose(before[key], expected[key], rel_tol=1e-6)
                   for key in ("bias_v", "setpoint_a") if key in expected):
                raise ValueError("Imaging setpoint differs from the plan. Frame not started.")
            if previous_state is not None and not _scan_workpoint_matches(before, previous_state):
                raise ValueError("Imaging setpoint changed between frames. Frame not started.")
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Stopped before starting another frame")
            direction = self.next_scan_direction
            # Stable-scan Stop takes effect between full frames. Do not send a
            # cancellation to the controller halfway through this acquisition.
            scan_workpoint = deepcopy(workpoint) if workpoint is not None else deepcopy(before)
            scan_workpoint.update(scan_start_readback=deepcopy(before),
                                  scan_start_readback_at_utc=datetime.now(timezone.utc).isoformat())
            scan = self._acquire_frame(config, timeout_ms, operator_confirmed=True,
                                       workpoint=scan_workpoint, grid_context=grid_context,
                                       frame_duration_s=frame_duration_s,
                                       accept_nonfinite_pixels=True,
                                       **({"on_preview": lambda cfg, image: on_preview(number, cfg, image)}
                                          if on_preview is not None else {}))
            frame_ids.append(scan.id)
            frames.append(scan)
            scan.preparation = {**(scan.preparation or {}), "kind": sequence_kind, "sequence_id": sequence_id,
                "frame_number": number, "frame_count": number,
                "max_frames": max_frames, "scan_direction": direction, "frame_duration_s": frame_duration_s,
                "frame_ids": list(frame_ids)}
            adopted = False
            localized = False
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
                if coordinate_id and getattr(self.nanonis_service, "corral_coordinate_id", None) != coordinate_id:
                    raise ValueError("Instrument coordinates changed during scanning. Frame rejected.")
                if restore_error:
                    raise ValueError(f"Cannot restore native scan speed · {restore_error}")
                if not _scan_workpoint_matches(after, before):
                    raise ValueError("Setpoint or feedback changed during acquisition. Frame rejected.")
                validate_tip_scan_resolution(scan.config, tip_profile)
                validate_grid_frame(config, scan.config, label="Stable")
                if role is not ScanRole.INITIAL or (grid_context or {}).get("sample_map_kind") in {"overview", "local"}:
                    if (config.pixels_x, config.pixels_y, config.channels, config.direction) != (
                            scan.config.pixels_x, scan.config.pixels_y, scan.config.channels, scan.config.direction):
                        raise ValueError("Sampling or channel readback differs from the plan")
                scan.preparation.update(acquisition_quality(
                    scan, overview=overview, tip_profile=tip_profile, streak_reference=streak_reference))
                evidence = frame_evidence(scan, previous, kind=sequence_kind,
                                          tolerance_px=tolerance_px, overview=overview)
                adopted = evidence["state"] == "stable"
                # A recognizable boundary can disambiguate a periodic translation,
                # but must never override measured drift or invalid pixels.
                review_baseline = baseline_region_review and (
                    adopted or evidence.get("reason_code") == "ambiguous_translation")
                review_corral = corral_review and evidence["state"] == "reviewable"
                if (review_corral or review_baseline) and not (cancel_event is not None and cancel_event.is_set()):
                    # The reviewer only measures the completed frame. Persist its
                    # decision and pixels together before returning control to the queue.
                    scan.stability = {"kind": sequence_kind, "sequence_id": sequence_id,
                                      "adopted": False, **evidence}
                    callback = corral_review_frame if corral_review else accept_stable_frame
                    adopted = bool(callback(number, scan))
                    # A locator ends this batch, but is never a usable control frame.
                    localized = adopted and (scan.preparation.get("corral_recenter") or {}).get("stage") == "localization_only"
                    if localized:
                        adopted = False
                    if adopted and baseline_region_review and evidence.get("state") != "stable":
                        evidence = {**evidence, "stability_warning": dict(evidence),
                                    "quality_gate_overridden_by_region": True}
                    evidence = {**evidence, "review_accepted": adopted,
                                "state": "reviewed" if adopted else evidence["state"],
                                "reason": ("Corral boundary and interior verified. Proceeding with detections." if adopted else
                                           "Corral unconfirmed. Rescanning.")}
                    if localized:
                        evidence.update(state="localized", reason="Corral located. Recenter and rescan before proceeding.")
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
                    "Scan stability %d/%d sequence=%s scan=%s state=%s adopted=%s cancelled=%s path=%s",
                    number, max_frames, sequence_id, scan.id,
                    evidence["state"], adopted, cancelled, scan.zarr_path,
                )
                if on_frame is not None:
                    on_frame(number, scan)
            if cancelled or (cancel_event is not None and cancel_event.is_set()):
                raise CancelledError("Stopped. Full frames archived. No subsequent actions.")
            if on_progress is not None:
                motion = evidence.get("motion_px")
                detail = f" · Drift {motion:.3f} px · Local residual {evidence['deformation_px']:.3f} px" if motion is not None else ""
                on_progress(f"{label} {number}/{max_frames} · {last_reason}{detail}")
            problem = evidence.get("tip_problem")
            if problem and not post_review and check_tip_problems:
                raise StableScanFailure(f"{TIP_PROBLEM_LABELS[problem]}. Full frames saved.", tuple(frames))
            if corral_review or baseline_region_review:
                if adopted or localized:
                    return scan
            elif review_post_frame is not None:
                if review_post_frame(number, scan):
                    return scan
            elif adopted and (accept_stable_frame is None or accept_stable_frame(number, scan)):
                if (overview and coordinate_id and min(config.size_x_nm, config.size_y_nm) >= 99.99
                        and context.get("coordinate_id") == coordinate_id and context.get("device_source") == "nanonis"):
                    self.gold_overview = (self.repository.session_id, scan)
                return scan
            previous, previous_state = scan, before
        if post_review:
            raise StableScanFailure(f"Rescan limit of {max_frames} reached. Full frames saved.", tuple(frames))
        if corral_review:
            raise StableScanFailure(f"No usable corral scan in {max_frames} frames · {last_reason}. Full frames saved.", tuple(frames))
        raise StableScanFailure(
            f"No stable pair in {max_frames} frames · {last_reason}. Full frames saved. Run halted.",
            tuple(frames),
        )

    def covering_overview(self, region: ScanConfig) -> Scan | None:
        """Only reuse a measured overview in this session and live coordinate system."""
        cached = self.gold_overview
        if not cached or cached[0] != self.repository.session_id:
            return None
        scan = cached[1]
        coordinate = getattr(self.nanonis_service, "corral_coordinate_id", None)
        if not coordinate or (scan.grid_context or {}).get("coordinate_id") != coordinate:
            return None
        cfg = scan.config
        if (abs(cfg.center_x-region.center_x) + region.size_x/2 > cfg.size_x/2 + 1e-12
                or abs(cfg.center_y-region.center_y) + region.size_y/2 > cfg.size_y/2 + 1e-12):
            return None
        return scan

    def scan_sample_map(
        self, configs: Sequence[ScanConfig], tolerance_px: float = 5., *,
        operator_confirmed: bool = False, cancel_event: Event | None = None,
        on_scan: Callable[[Scan], None] | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_preview: Callable[[int, ScanConfig, np.ndarray], None] | None = None,
        on_map_start: Callable[[str], None] | None = None,
        settings: ScanSettings | None = None, imaging: Workpoint | None = None,
        overview_only: bool = False,
    ) -> ScanBatchResult:
        """Measure each overview and its assembly-interior cells in a single coordinate frame."""
        if operator_confirmed is not True:
            raise PermissionError("Confirm the overview and local scans inside it")
        configs = tuple(configs)
        if not configs:
            raise ValueError("Set at least one overview")
        for config in configs:
            self._validate_analysis_config(config)
            if min(config.size_x, config.size_y) < GRID_SIDE_M:
                raise ValueError("Overview must span at least 7 nm per axis")
            if (config.pixels_x, config.pixels_y) != (MAP_PIXELS, MAP_PIXELS):
                raise ValueError("Map overview and local scans require 512 × 512 pixels")
        settings = settings or ScanSettings(tolerance_px=tolerance_px)
        settings.validate_timeout(self.nanonis_service.connection.scan_timeout_ms)
        acquisition = {
            "map_acquisition_id": uuid4().hex,
            "device_source": "nanonis",
        }
        for config in configs:
            validate_tip_scan_resolution(config, settings.tip_profile)
        if on_map_start is not None:
            on_map_start(acquisition["map_acquisition_id"])
        measured: set[str] = set()
        scans: list[Scan] = []

        def capture(config: ScanConfig, context: dict, label: str, reference: dict | None = None) -> Scan:
            def report(message: str) -> None:
                if on_progress is not None:
                    on_progress(f"{label} · {message}")

            return self.acquire_stable(
                config, settings.tolerance_px, role=ScanRole.INITIAL, operator_confirmed=True,
                frame_duration_s=settings.overview_s if context["sample_map_kind"] == "overview" else settings.local_s,
                max_frames=settings.max_frames, tip_profile=settings.tip_profile,
                cancel_event=cancel_event, grid_context={**acquisition, **context},
                workpoint=reference, on_progress=report, on_preview=on_preview,
            )

        for index, config in enumerate(configs):
            try:
                workpoint = apply_imaging_workpoint(self.nanonis_service, imaging, operator_confirmed, cancel_event)
                overview = capture(config, {"sample_map_kind": "overview"}, f"Overview {index + 1}/{len(configs)}", workpoint)
                scans.append(overview)
                tiles = survey_tiles(overview)
                overview.preparation["survey_tiles"] = [
                    {"tile_id": key, "config": tile.to_dict()} for key, tile in tiles
                ]
                self.repository.update_preparation(overview)
                if on_scan is not None:
                    on_scan(overview)
                if overview_only:
                    continue
                pending = [(key, tile) for key, tile in tiles if key not in measured]
                for number, (key, tile) in enumerate(pending, 1):
                    local = capture(
                        tile, {"sample_map_kind": "local", "tile_id": key, "overview_scan_id": overview.id},
                        f"Cell {number}/{len(pending)}", overview.workpoint,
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
            raise PermissionError("Confirm settings and actions for every scan in the queue")
        if not configs:
            raise ValueError("At least one scan configuration is required")
        role = self.repository.validate_role(role)
        tolerance = finite_float(5.0 if stability_tolerance_px is None else stability_tolerance_px, "Drift limit")
        if tolerance < 0:
            raise ValueError("Drift limit must be nonnegative")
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
