from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
from copy import deepcopy
import logging
import math
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

from sitetune_stm.data.repositories import IVSweepRepository
from sitetune_stm.data.molecule_rectangles import DBPE_MOLECULE_CLASSES
from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.molecule import Molecule
from sitetune_stm.services.map_target import MapTarget, placement_rank, same_arm
from sitetune_stm.science.centroid_point import locate_centroid_pca
from sitetune_stm.science.pose_target import arm_mask, arm_placement, oriented_axis
from sitetune_stm.domain.bias_spectroscopy import NativeIVConfig
from sitetune_stm.domain.experiment import (
    ComparisonResult,
    ConfirmedScanConfig,
    ExperimentCancelled,
    ExperimentProgress,
    ExperimentState,
    ExperimentStage,
    ImageChangeOutcome,
    PendingTargetMeasurement,
    PixelPoint,
)
from sitetune_stm.domain.iv_sweep import (
    IVBatchResult,
    IVPoint,
    IVSweepConfig,
    IVSweepRecord,
    IVSweepStatus,
    PreparedIVBatch,
    PreparedIVTarget,
)
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, MAP_PIXELS, Scan, ScanConfig, ScanRole, ScanSettings
from sitetune_stm.domain.tip_recovery import CleanRecipe
from sitetune_stm.domain.values import finite_float, integer_at_least
from sitetune_stm.domain.workpoint import ManipulationWorkpoints, Workpoint
from sitetune_stm.services.comparison_service import ComparisonService
from sitetune_stm.services.inference_service import InferenceService
from sitetune_stm.device.controller import NanonisService
from sitetune_stm.device.spectroscopy import validate_native_settings
from sitetune_stm.services.iv_sweep_service import IVSweepService
from sitetune_stm.services.frame_quality import TIP_PROBLEM_LABELS, validate_tip_scan_resolution
from sitetune_stm.services.scan_service import ScanService, StableScanFailure, apply_imaging_workpoint
from sitetune_stm.services.tip_recovery_service import TipRecoveryService
from sitetune_stm.services.bias_point_service import BiasPointService
from sitetune_stm.science.bias_point import PointLocalizationError
from sitetune_stm.science.coordinates import molecule_in_view, pixel_to_stm, scan_outline
from sitetune_stm.science.scan_grid import GRID_SIDE_M, validate_grid_frame
from sitetune_stm.science.survey import survey_tiles


LivePointsReady = Callable[[IVSweepRecord, tuple[IVPoint, ...]], None]
StageReady = Callable[[str, dict], None]


def _publish_stage(callback: StageReady | None, kind: str, **payload) -> None:
    if callback is not None:
        try:
            callback(kind, payload)
        except Exception:
            logging.getLogger(__name__).exception("Could not display manipulation stage %s", kind)


@contextmanager
def _live_iv_stream(record: IVSweepRecord, publish: LivePointsReady | None):
    if publish is None:
        yield None
        return

    # Only enqueue an immutable point on the monitoring thread. A slow plot
    # or a closed window must not delay its next measurement or a native Stop.
    samples: SimpleQueue[IVPoint | None] = SimpleQueue()
    expired = Event()

    def send_updates():
        try:
            if expired.is_set():
                return
            publish(record, ())
            first = True
            while not expired.is_set() and (point := samples.get()) is not None:
                batch = [point]
                deadline = monotonic() + 0.08
                while not first and not point.candidate:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        break
                    try:
                        point = samples.get(timeout=remaining)
                    except Empty:
                        break
                    if point is None:
                        break
                    batch.append(point)
                if expired.is_set():
                    return
                publish(record, tuple(batch))
                if point is None:
                    return
                first = False
        except Exception:
            logging.getLogger(__name__).exception("Could not publish live I–V preview for %s", record.id)

    sender = Thread(target=send_updates, name="iv-curve-preview", daemon=True)
    sender.start()
    try:
        yield samples.put
    finally:
        samples.put(None)
        # The final record carries every point. Never hold feedback restoration
        # or sweep completion waiting for an unresponsive preview consumer.
        sender.join(timeout=0.02)
        expired.set()


def _finish_cell(cell: dict, result: IVBatchResult) -> None:
    cell["iv_ids"] = [record.id for record in result.records]
    if result.cancelled:
        reason = result.records[-1].error if result.records else None
        raise ExperimentCancelled(reason or "Cell stopped")
    if any(record.status is not IVSweepStatus.COMPLETE for record in result.records):
        raise RuntimeError("Cell run incomplete")
    cell["status"] = "review_required" if result.review_required else "completed"


class ExperimentService:
    """Manipulate once on a stable pre-bias image, then review within the shared frame budget."""

    RESTARTABLE_STATES = frozenset({
        ExperimentState.IDLE, ExperimentState.DONE, ExperimentState.CANCELLED,
        ExperimentState.ERROR, ExperimentState.REVIEW_REQUIRED, ExperimentState.PREPARED,
    })
    # Detector confidence ranks molecule detection, not pressure-point reliability.
    # Search the bounded frame instead of giving up after three unsuitable poses.
    MAX_POINT_CANDIDATES = 64
    IV_PREPARATION_SETTLE_S = 3.0
    POST_IV_SETTLE_S = 3.0

    @staticmethod
    def validate_tip_lift_plan(workpoints, config) -> None:
        if workpoints is not None and workpoints.tip_lift_m is not None:
            if not isinstance(config, NativeIVConfig) or config.z_offset_m != 0:
                raise ValueError("Set native I–V Z offset to 0 when using tip lift to avoid applying a second height change")

    def __init__(
        self,
        scan_service: ScanService,
        inference_service: InferenceService,
        nanonis_service: NanonisService,
        comparison_service: ComparisonService,
        iv_sweeps: IVSweepRepository,
        *,
        local_detection_fallback_threshold: float = 0.03,
        bias_points: BiasPointService | None = None,
        pose_model=None,
    ) -> None:
        local_detection_fallback_threshold = finite_float(
            local_detection_fallback_threshold,
            "local_detection_fallback_threshold",
        )
        if not 0.0 <= local_detection_fallback_threshold < 1.0:
            raise ValueError(
                "local_detection_fallback_threshold must be between 0 and 1"
            )
        dependencies = {
            "scan_service": scan_service,
            "Positioning model": pose_model if pose_model is not None else inference_service,
            "nanonis_service": nanonis_service,
            "comparison_service": comparison_service,
            "iv_sweeps": iv_sweeps,
        }
        missing = [name for name, dependency in dependencies.items() if dependency is None]
        if missing:
            raise ValueError(
                "ExperimentService requires: " + ", ".join(missing)
            )
        self.scan_service = scan_service
        self.inference_service = inference_service
        self.nanonis_service = nanonis_service
        self.comparison_service = comparison_service
        self.iv_sweeps = iv_sweeps
        self.local_detection_fallback_threshold = local_detection_fallback_threshold
        self.bias_points = bias_points
        self.pose_model = pose_model
        self._point_signature: str | None = None
        self.state = ExperimentState.IDLE
        self.pending: PendingTargetMeasurement | None = None
        self.prepared_iv_batch: PreparedIVBatch | None = None
        self._stop_requested = Event()
        self._confirm_operation: Callable[[str, dict], bool] | None = None
        self._position_sequence_running = False
        self._phase_workpoints: ManipulationWorkpoints | None = None
        self._coarse_workpoint = None
        self._last_application_scan = None
        self.scan_settings = ScanSettings()
        self.tip_recovery_service = TipRecoveryService(scan_service)
        self._tip_recovery_plan: CleanRecipe | None = None
        self._tip_recovery_used = False
        self._gold_overview = None
        self._protected_fields = ()

    def request_stop(self) -> bool:
        """Cancel between operations or request native Stop during I–V."""
        active = {
            ExperimentState.PREPARING_IV,
            ExperimentState.PREPARED,
            ExperimentState.SCANNING,
            ExperimentState.MOVING,
            ExperimentState.SWEEPING_IV,
            ExperimentState.RESCANNING,
        }
        if self.state not in active and not self._position_sequence_running:
            return False
        self._stop_requested.set()
        return True

    def _check_stop(self) -> None:
        if self._stop_requested.is_set():
            raise ExperimentCancelled("Automatic I–V queue stopped by operator")

    def _validate_comparison_model(self) -> None:
        comparison = self.comparison_service
        if (comparison.compares_molecules and not comparison.supports_class_comparison):
            raise ValueError("Run not started. The I–V review model must detect classes 1 and 2.")

    def prepare_iv_batch(
        self,
        confirmed_config: ConfirmedScanConfig,
        target_class: str,
        progress: Callable[[ExperimentProgress], None] | None = None,
        target_count: int = 1,
        *, native_config: IVSweepConfig | NativeIVConfig | None = None,
        stage_ready: StageReady | None = None,
        confirm_operation: Callable[[str, dict], bool] | None = None,
        workpoints: ManipulationWorkpoints | None = None,
        grid_context: dict | None = None,
        map_source_scan_id: str | None = None,
        map_target: MapTarget | None = None,
        map_offset_nm: float = .6,
        stability_tolerance_px: float = 5.0,
        tip_recovery: CleanRecipe | None = None,
    ) -> PreparedIVBatch:
        """Locate the target on the latest stable pre-bias frame."""
        if self.state not in self.RESTARTABLE_STATES:
            raise RuntimeError("An experiment is already in progress")
        if not isinstance(confirmed_config, ConfirmedScanConfig):
            raise PermissionError("Application Scan Config must be explicitly confirmed")
        if not isinstance(target_class, str) or not target_class.strip():
            raise ValueError("A target class is required")
        target_count = integer_at_least(target_count, "Target molecule count", 1)
        if target_count != 1:
            raise ValueError("Select exactly one target per 7 × 7 nm field")
        self._validate_comparison_model()
        self._require_full_frame(confirmed_config.config)
        if map_target is not None:
            map_source_scan_id = map_target.scan_id
        region_cell = (grid_context is not None and self._position_sequence_running
                       and grid_context.get("sample_map_kind") == "local"
                       and bool(grid_context.get("map_acquisition_id"))
                       and bool(grid_context.get("tile_id")))
        if map_source_scan_id is not None:
            source = self.scan_service.repository.get(map_source_scan_id)
            if grid_context is not None or not self._is_map_source(source, confirmed_config.config):
                raise ValueError("Selected cell and scan differ. Select the cell again.")
        if native_config is not None and not native_config.stop_on_jump:
            raise ValueError("Enable stop on current jump for automated runs")
        self.validate_tip_lift_plan(workpoints, native_config)
        self.tip_recovery_service.assert_ready()
        if tip_recovery is not None and type(tip_recovery) is not CleanRecipe:
            raise ValueError("Confirm the bare gold recipe for this run")
        if not self._position_sequence_running:
            self._tip_recovery_used = False
            self.scan_settings = ScanSettings(tolerance_px=stability_tolerance_px)
            self._gold_overview = self.scan_service.covering_overview(confirmed_config.config) if tip_recovery else None
            self._protected_fields = (confirmed_config.config,)
        self._tip_recovery_plan = tip_recovery

        self.prepared_iv_batch = None
        self._last_application_scan = None
        self.pending = None
        if not self._position_sequence_running:
            self._stop_requested.clear()
        self._confirm_operation = confirm_operation
        self.state = ExperimentState.PREPARING_IV
        try:
            if self.pose_model is None:
                if self.bias_points is None or not self.bias_points.has_definitions():
                    raise ValueError("Set a site on the labeling page first")
                self.bias_points.require_ready(target_class)
            elif map_target is None and not region_cell:
                raise ValueError("Select a map cell before using the center and axis model")
            if confirm_operation is None:
                raise PermissionError("Provide authorization for this instrument queue")
            if native_config is None:
                raise PermissionError("Supply native I–V settings for read-only checks. Scan not started.")
            self._phase_workpoints = self._resolve_workpoints(workpoints)
            self._prepare_native_iv(native_config)
            scan_workpoint = self._use_workpoint("scan")
            if grid_context is not None and not region_cell and grid_context["cell_number"] == 1:
                self._confirm_grid_center(confirmed_config.config, grid_context)
            self._notify(progress, ExperimentStage.WIDE_SCAN)
            stage_options = {"stage_ready": stage_ready} if stage_ready is not None else {}
            try:
                coarse_scan = self._acquire_scan(confirmed_config.config, ScanRole.APPLICATION, scan_workpoint,
                    grid_context=grid_context, progress=progress, **stage_options)
            except StableScanFailure as error:
                problem = error.persistent_tip_problem
                if not problem:
                    raise
                if not self._can_recover_tip():
                    raise StableScanFailure(self._pause_reason(problem), error.scans) from error
                recovery = self._recover_tip(error.scans[-2:], progress, phase="before_bias")
                # Discard all pre-clean coordinates. Only the new stable scan can be used to move.
                coarse_scan = self._acquire_scan(confirmed_config.config, ScanRole.APPLICATION, scan_workpoint,
                    grid_context=grid_context, progress=progress, after_clean=True, **stage_options)
                coarse_scan.preparation["tip_recovery"] = recovery
                self.scan_service.repository.update_preparation(coarse_scan)
            self._last_application_scan = coarse_scan
            validate_grid_frame(confirmed_config.config, coarse_scan.config, label="Manipulation")
            if map_source_scan_id is not None:
                coarse_scan.preparation = {**(coarse_scan.preparation or {}),
                                           "sample_map_source_scan_id": map_source_scan_id}
                self.scan_service.repository.update_preparation(coarse_scan)
            self._coarse_workpoint = coarse_scan.workpoint or scan_workpoint
            self._check_stop()
            self._notify(progress, ExperimentStage.WIDE_RECOGNITION, "Detecting and positioning on the pre-scan")
            signature = self.bias_points.signature if self.bias_points else None
            _publish_stage(stage_ready, "detection_start", scan=coarse_scan, target_class=target_class)
            if map_target is not None:
                selected = self._relocate_map_target(source, coarse_scan, map_target, target_class,
                                                     map_offset_nm, stage_ready)
            elif self.pose_model is not None:
                selected = self._select_pose_target(coarse_scan, target_class, map_offset_nm, stage_ready)
            else:
                selected = self._select_point_target(coarse_scan, target_class, progress, **stage_options)
            if self.bias_points is not None and self.bias_points.signature != signature:
                raise ValueError("Bias site changed. Detect again and verify the plan.")
            self._point_signature = signature

            prepared = PreparedIVBatch(coarse_scan, target_class, (selected,) if selected else ())
            self.prepared_iv_batch = prepared
            self.state = ExperimentState.PREPARED
            return prepared
        except ExperimentCancelled:
            self.state = ExperimentState.CANCELLED
            raise
        except BaseException:
            self.state = ExperimentState.ERROR
            raise

    def _confirm_grid_center(self, config, grid_context):
        center = (config.center_x, config.center_y)
        state = self.nanonis_service.read_workpoint()
        if not state["z_feedback"] or state["z_status"] != 2:
            raise ValueError("Grid requires feedback On. No move or scan started.")
        center_readback = grid_context.get("center_xy_readback_m")
        if center_readback is None and center == (0.0, 0.0):
            center_readback = grid_context.get("origin_xy_readback_m")
        if center_readback is None:
            self._approve("grid_origin", {"x_m": center[0], "y_m": center[1],
                "position_number": grid_context.get("position_number", 1), "snapshot": state})
            fresh = self.nanonis_service.read_workpoint()
            if not fresh["z_feedback"] or fresh["z_status"] != 2:
                raise ValueError("Feedback changed after confirmation. XY not moved.")
            self.state = ExperimentState.MOVING
            xy = self.nanonis_service.move_tip(*center, operator_confirmed=True)
        else:
            xy = self.nanonis_service.tip_position()
        if xy is None or len(xy) != 2 or any(
                not math.isfinite(value) or abs(value - expected) > 2e-11
                for value, expected in zip(xy, center)):
            raise ValueError("Grid center XY readback mismatch. Scan not started.")
        grid_context["center_xy_readback_m"] = list(xy)
        if center == (0.0, 0.0):
            grid_context["origin_xy_readback_m"] = list(xy)
        self._check_stop()

    def _map_candidates(self, scan, target_class):
        config = scan.config
        candidates = []
        if self.pose_model is not None:
            predict = getattr(self.pose_model, "predict_poses", None) or self.pose_model.predict
            image = scan.channels[ANALYSIS_CHANNEL]
            field = scan_outline(image.shape)
            for prediction in predict(image):
                if getattr(self.pose_model, "categories", ()) and prediction.category not in DBPE_MOLECULE_CLASSES:
                    continue
                corners = getattr(prediction, "corners", ())
                if len(corners) and not molecule_in_view(corners, field):
                    continue
                placement = arm_placement(config, prediction, 0.)
                if placement is None:
                    continue
                _, box, _ = placement
                class_name = getattr(prediction, "category", None) or "Molecule"
                molecule = Molecule(box, prediction.score, "pose", class_name, prediction.score, None)
                target = MapTarget(scan.id, config, prediction.x, prediction.y,
                                   prediction.angle_deg, prediction.score, box,
                                   obb_corners_px=corners)
                candidates.append((target, molecule))
        else:
            spacing = (config.size_x_nm / (config.pixels_x - 1), config.size_y_nm / (config.pixels_y - 1))
            for _, molecule in self.inference_service.ranked_targets(scan, target_class):
                try:
                    center, axis = locate_centroid_pca(scan.channels[ANALYSIS_CHANNEL], molecule.bbox,
                                                      spacing=spacing)
                except PointLocalizationError:
                    continue
                if not axis["axis_reliable"]:
                    continue
                ux, uy = axis["axis_pixel_unit"]
                target = MapTarget(scan.id, config, center.u, center.v, math.degrees(math.atan2(uy, ux)),
                                   molecule.detection_confidence, molecule.bbox)
                candidates.append((target, molecule))
        return candidates

    def map_targets(self, scan: Scan, target_class: str = "Molecule") -> tuple[MapTarget, ...]:
        return tuple(target for target, _ in self._map_candidates(scan, target_class))

    def preview_cells(self, scans, category):
        """Keep valid predictions if an individual archived frame is unreadable."""
        targets, failures = {}, []
        for scan in scans:
            try:
                targets[scan.id] = self.map_targets(scan, category)
            except (ValueError, RuntimeError, OSError) as exc:
                failures.append(f"{scan.id[:8]} · {exc}")
        return targets, failures

    def _detect_map_targets(self, scan, category, stage_ready):
        candidates = self._map_candidates(scan, category)
        self._check_stop()
        # The arm's axis-aligned analysis window is not the molecule outline.
        reported = tuple(dict(index=i, bbox=m.bbox, obb_corners_px=p.obb_corners_px,
                              class_id=m.class_id, class_name=m.class_name,
                              detection_confidence=p.score) for i, (p, m) in enumerate(candidates))
        _publish_stage(stage_ready, "detections", scan=scan, target_class=category, candidates=reported)
        return candidates

    def _map_placement(self, scan, prediction, offset_nm, *, sign=1, context=None):
        resolved = arm_placement(scan.config, prediction, sign * offset_nm)
        if resolved is None:
            return None
        point, arm_box, evidence = resolved
        ux, uy = oriented_axis(scan.config, prediction.angle_deg)
        corners = prediction.obb_corners_px
        if corners:
            length = max(math.dist(corners[i - 1], p) for i, p in enumerate(corners)) / 2
        else:
            length = max(6., min(prediction.bbox.width, prediction.bbox.height) / 2)
        evidence = {**evidence,
                    "basis": "learned_center_axis" if self.pose_model else "centroid_pca",
                    "center_px": [prediction.x, prediction.y], "axis_pixel_unit": [ux, uy],
                    "axis_endpoints_px": [[prediction.x - length * ux, prediction.y - length * uy],
                                          [prediction.x + length * ux, prediction.y + length * uy]],
                    "selected_axis_sign": sign, "planned_offset_nm": offset_nm,
                    "map_tile": dict(context or scan.grid_context or {})}
        if corners:
            evidence["obb_corners_px"] = corners
        return point, arm_box, evidence

    def _select_pose_target(self, scan, category, offset_nm, stage_ready):
        self._check_stop()
        candidates = self._detect_map_targets(scan, category, stage_ready)
        checked = []
        # Rank every site before applying the detailed-check limit. Keep detection indices for the UI and archive.
        by_site = sorted(range(len(candidates)), key=lambda i: placement_rank(candidates[i][0], offset_nm))
        for rank, index in enumerate(by_site[:self.MAX_POINT_CANDIDATES], 1):
            self._check_stop()
            prediction, molecule = candidates[index]
            placed = self._map_placement(scan, prediction, offset_nm)
            reason = None if placed is not None else "Bias site outside the cell"
            checked.append(dict(rank=rank, index=index, bbox=asdict(molecule.bbox),
                                detection_confidence=prediction.score, reason=reason))
            if placed is None:
                continue
            point, box, evidence = placed
            self._save_point_selection(scan, category, checked, "accepted", selected_index=index)
            _publish_stage(stage_ready, "selection", scan=scan, target_class=category,
                           outcome="accepted", candidates=tuple(checked), selected_index=index)
            return PreparedIVTarget(index, replace(molecule, bbox=box), tuple(checked[:-1]),
                                    map_placement=(point, evidence))
        outcome = "all_rejected" if checked else "no_targets"
        self._save_point_selection(scan, category, checked, outcome)
        reason = "No candidate passed the site check" if checked else "No target detected in this cell"
        scan.preparation = {**(scan.preparation or {}), "map_skip_reason": reason}
        self.scan_service.repository.update_preparation(scan)
        _publish_stage(stage_ready, "selection", scan=scan, target_class=category,
                       outcome=outcome, candidates=tuple(checked), selected_index=None)
        return None

    def _relocate_map_target(self, source, scan, planned, category, offset_nm, stage_ready):
        candidates = self._detect_map_targets(scan, category, stage_ready)
        match, reason = same_arm(source, scan, planned, candidates)
        if match is not None:
            prediction, molecule, sign = match
            resolved = self._map_placement(scan, prediction, offset_nm, sign=sign,
                context={**(source.grid_context or {}), "sample_map_source_scan_id": source.id})
            if resolved is None:
                reason = "Offset site outside the new pre-scan"
            else:
                point, arm_box, evidence = resolved
                box = molecule.bbox
                if (self.pose_model is None and not
                    (box.x <= point.u <= box.x + box.width and box.y <= point.v <= box.y + box.height)):
                    reason = "Offset site outside the detected box"
                else:
                    i = next(i for i, (p, _) in enumerate(candidates) if p is prediction)
                    molecule = replace(molecule, bbox=arm_box)
                    self._save_point_selection(scan, category, [dict(rank=1,index=i,bbox=asdict(arm_box),
                        detection_confidence=prediction.score, reason=None)], "accepted", selected_index=i)
                    return PreparedIVTarget(i, molecule, map_placement=(point, evidence))
        scan.preparation = {**(scan.preparation or {}), "map_skip_reason": reason}
        self.scan_service.repository.update_preparation(scan)
        return None

    def _select_point_target(self, scan, target_class, progress, *, stage_ready=None) -> PreparedIVTarget | None:
        rejected = []
        def report_detections(items):
            _publish_stage(stage_ready, "detections", scan=scan, target_class=target_class, candidates=items)

        def report_selection(outcome, checked, selected_index=None):
            _publish_stage(stage_ready, "selection", scan=scan, target_class=target_class,
                           outcome=outcome, candidates=tuple(checked), selected_index=selected_index)

        candidates = iter(self.inference_service.ranked_targets(scan, target_class,
            **({"detections_ready": report_detections} if stage_ready is not None else {})))
        for rank in range(1, self.MAX_POINT_CANDIDATES + 1):
            # The iterator can compute an embedding; check cancellation before
            # advancing it as well as before/after pressure-point prediction.
            self._check_stop()
            try:
                index, molecule = next(candidates)
            except StopIteration:
                break
            self._check_stop()
            try:
                self.bias_points.resolve(molecule.class_id, molecule.bbox,
                                         image=scan.channels[ANALYSIS_CHANNEL],
                                         scan_config=self.bias_points.calibrated_scan_config(scan))
            except PointLocalizationError as error:
                rejected.append({"rank": rank, "index": index, "bbox": asdict(molecule.bbox),
                                 "detection_confidence": molecule.detection_confidence,
                                 "reason": str(error)})
                self._notify(progress, ExperimentStage.WIDE_RECOGNITION,
                             f"Candidate {rank} failed site check")
                report_selection("checking", rejected)
                continue
            self._check_stop()
            checked = [*rejected, {
                "rank": rank, "index": index, "bbox": asdict(molecule.bbox),
                "detection_confidence": molecule.detection_confidence, "reason": None,
            }]
            self._save_point_selection(scan, target_class, checked, "accepted", selected_index=index)
            report_selection("accepted", checked, index)
            return PreparedIVTarget(index, molecule, tuple(rejected))
        self._check_stop()
        outcome = "all_rejected" if rejected else "no_targets"
        self._save_point_selection(scan, target_class, rejected, outcome)
        report_selection(outcome, rejected)
        if rejected:
            limit_note = " (frame limit reached)" if len(rejected) == self.MAX_POINT_CANDIDATES else ""
            error = PointLocalizationError(
                f"{len(rejected)} candidates failed the site check{limit_note}. Details saved."
            )
            error.rejected_candidates = tuple(rejected)
            raise error
        return None

    def _save_point_selection(self, scan, target_class, candidates, outcome, *, selected_index=None):
        scan.preparation = {**(scan.preparation or {}), "point_selection": {
            "target_class": target_class, "checked_count": len(candidates),
            "candidate_limit": self.MAX_POINT_CANDIDATES, "outcome": outcome,
            "selected_index": selected_index, "candidates": candidates,
        }}
        self.scan_service.repository.update_preparation(scan)

    def run_iv_batch(
        self,
        prepared: PreparedIVBatch,
        config: IVSweepConfig | NativeIVConfig,
        *,
        operator_confirmed: bool,
        progress: Callable[[ExperimentProgress], None] | None = None,
        stage_ready: StageReady | None = None,
        target_ready: Callable[[PendingTargetMeasurement], None] | None = None,
        point_ready: Callable[[IVSweepRecord], None] | None = None,
        live_points_ready: LivePointsReady | None = None,
        record_ready: Callable[[IVSweepRecord], None] | None = None,
        confirm_operation: Callable[[str, dict], bool] | None = None,
        batch_id: str | None = None,
        target_order_offset: int = 0,
        position_index: int = 0,
    ) -> IVBatchResult:
        """Run the already displayed and explicitly confirmed target queue."""
        if not isinstance(prepared, PreparedIVBatch):
            raise TypeError("prepared must be a PreparedIVBatch")
        if not isinstance(config, (IVSweepConfig, NativeIVConfig)):
            raise TypeError("config must be IVSweepConfig or NativeIVConfig")
        if not config.stop_on_jump:
            raise ValueError("Enable stop on current jump for automated runs")
        if len(prepared.targets) > 1:
            raise ValueError("One attempt per 7 × 7 nm scan. Prepare a single target.")
        self._validate_comparison_model()
        if operator_confirmed is not True:
            raise PermissionError("The I–V batch plan is not confirmed")
        if confirm_operation is None:
            raise PermissionError("Authorize the instrument queue for this run")
        if self.state is not ExperimentState.PREPARED:
            raise RuntimeError("A prepared experiment is required before running the queue")
        if prepared is not self.prepared_iv_batch:
            raise ValueError("The prepared target list is stale or belongs to another session")
        self._require_full_frame(prepared.coarse_scan.config)
        self._confirm_operation = confirm_operation
        if prepared.targets:
            self._check_points()

        batch_id = batch_id if batch_id is not None else uuid4().hex
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise ValueError("batch_id must be non-empty")
        target_order_offset = integer_at_least(target_order_offset, "target_order_offset", 0)
        position_index = integer_at_least(position_index, "position_index", 0)
        completed: list[IVSweepRecord] = []
        try:
            self._check_stop()
            if not prepared.targets:
                self.state = ExperimentState.DONE
                return IVBatchResult(batch_id, ())

            self._check_stop()
            self._check_points()
            before = prepared.coarse_scan
            item = prepared.targets[0]
            record = self._prepare_target_record(
                before, item, config, batch_id, target_order_offset, position_index, progress, target_ready,
            )
            try:
                self.iv_sweeps.save(record)
                self._check_stop()
                self._check_points()
                self._notify(progress, ExperimentStage.MOVEMENT, "Target 1/1")
                self.state = ExperimentState.MOVING
                record = self._move_to_target(before, record, stage_ready)
                self._check_stop()
                self._check_points()

                use_tip_lift = (self._phase_workpoints is not None
                                and self._phase_workpoints.tip_lift_m is not None)
                if use_tip_lift:
                    record = self._settle_before_iv(record, "after_move", progress)
                record, manipulation_workpoint = self._record_workpoint(record, "manipulation")
                if use_tip_lift:
                    record = self._settle_before_iv(record, "after_workpoint", progress)
                    record = self._prepare_iv_height(record, manipulation_workpoint)
                    record = self._settle_before_iv(record, "after_tip_lift", progress)
                    record = self._confirm_iv_height(record, progress)
                record = self._run_iv_sweep(
                    record, config, progress=progress, point_ready=point_ready,
                    live_points_ready=live_points_ready,
                )

                self._check_stop()
                if use_tip_lift:
                    record = self._restore_iv_height(record)
                self._notify(progress, ExperimentStage.RESCAN, "Target 1/1")
                self.state = ExperimentState.RESCANNING
                record, rescan_workpoint = self._record_workpoint(record, "rescan")
                record = self._review_post_scans(
                    before, item.molecule.bbox, record, rescan_workpoint, progress,
                    **({"stage_ready": stage_ready} if stage_ready is not None else {}),
                )
                completed.append(record)
                if record_ready is not None:
                    record_ready(record)

                needs_review = record.needs_review
                detail = "Target 1/1"
                if needs_review:
                    detail = "Cell complete · Queued for review · " + " · ".join(record.review_reasons)
                self._notify(progress, ExperimentStage.RESULT, detail)
                if needs_review and not self._position_sequence_running:
                    self.state = ExperimentState.REVIEW_REQUIRED
                    self._confirm_operation = None
                else:
                    self.state = ExperimentState.DONE
                return IVBatchResult(batch_id, tuple(completed))
            except ExperimentCancelled as error:
                checkpoint = self.iv_sweeps.get(record.id) or record
                if checkpoint.status is not IVSweepStatus.COMPLETE:
                    checkpoint = replace(checkpoint, status=IVSweepStatus.CANCELLED, error=str(error))
                    self.iv_sweeps.save(checkpoint)
                completed.append(checkpoint)
                raise
            except BaseException as error:
                self._save_failed_record(getattr(error, "iv_record", record), str(error))
                raise
        except ExperimentCancelled:
            self.state = ExperimentState.CANCELLED
            return IVBatchResult(batch_id, tuple(completed), cancelled=True)
        except BaseException:
            self.state = ExperimentState.ERROR
            raise
        finally:
            self.pending = None
            self.prepared_iv_batch = None

    def _prepare_target_record(self, before, item, config, batch_id, target_order,
                               position_index, progress, target_ready) -> IVSweepRecord:
        target = item.molecule
        target_bbox = target.bbox
        self._check_stop()
        self._check_points()
        if item.map_placement is not None:
            point, placement = item.map_placement
        else:
            point, placement = self.bias_points.resolve_with_evidence(
                target.class_id, target_bbox, image=before.channels[ANALYSIS_CHANNEL],
                scan_config=self.bias_points.calibrated_scan_config(before))
        physical = pixel_to_stm(point, before.config)
        pending = PendingTargetMeasurement(
            before_scan=before,
            target=target,
            selected_point=point,
            physical_point=physical,
            local_target_bbox=target_bbox,
            point_placement=placement,
        )
        self.pending = pending
        self._notify(progress, ExperimentStage.POINT, "Target 1/1")
        if target_ready is not None:
            target_ready(pending)

        return IVSweepRecord(
            batch_id=batch_id,
            target_order=target_order,
            target_index=item.index,
            coarse_scan_id=before.id,
            before_scan_id=before.id,
            fifth_scan_id=(before.preparation or {}).get("fifth_scan_id"),
            sixth_scan_id=(before.id if before.preparation
                           and before.preparation.get("kind") not in {
                               "stable_scan", "single_pre_bias"} else None),
            target_class_id=target.class_id,
            target_class_name=target.class_name,
            detection_confidence=float(target.detection_confidence),
            classification_confidence=float(target.classification_confidence),
            target_bbox=target.bbox,
            local_target_bbox=target_bbox,
            selected_u=point.u,
            selected_v=point.v,
            physical_x=physical.x,
            physical_y=physical.y,
            config=config,
            position_index=position_index, start_attempted=False,
            grid_context=deepcopy(placement.get('map_tile') or before.grid_context),
            stage_workpoints=({"plan": asdict(self._phase_workpoints),
                "coarse_scan": self._coarse_workpoint, "scan": before.workpoint}
                if self._phase_workpoints is not None else None),
            bias_point_reference={"signature": self._point_signature, **placement,
                                  "rejected_candidates": item.rejected_candidates},
        )

    def _move_to_target(self, before, record, stage_ready):
        x, y = record.physical_x, record.physical_y
        self._approve("move_tip", {"x_m": x, "y_m": y})
        self._check_points()
        validation = self._validate_before_move(before)
        self._check_stop()
        record = replace(record, bias_point_reference={
            **record.bias_point_reference, "pre_move_validation": validation})

        scan_id, record_id = before.id, record.id

        def report_position(xy, *, final=False):
            _publish_stage(stage_ready, "tip_position", scan_id=scan_id, record_id=record_id,
                           xy_m=tuple(xy), final=final)

        readback = self.nanonis_service.move_tip(
            x, y, operator_confirmed=True,
            **({"position_ready": report_position} if stage_ready is not None else {}),
        )
        if readback is not None:
            record = replace(record, tip_xy_readback_m=tuple(readback))
            report_position(readback, final=True)
        self.iv_sweeps.save(record)
        return record

    def _record_workpoint(self, record, phase):
        applied = self._use_workpoint(phase)
        if applied is not None:
            record = replace(record, stage_workpoints={**record.stage_workpoints, phase: applied})
            self.iv_sweeps.save(record)
        return record, applied

    def _is_map_source(self, scan, config) -> bool:
        if scan is None or scan.config != config:
            return False
        context = scan.grid_context or {}
        return (context.get("sample_map_kind") == "local" and bool(context.get("map_acquisition_id"))
                and context.get("device_source") == "nanonis" and (scan.preparation or {}).get("adopted") is True)

    def _plan_map_cells(self, targets):
        """Reject reused tiles, mixed grid coordinates and non-device scans before starting a queue."""
        cells, keys = [], set()
        acquired_ids = set()
        consumed = set()
        consumed_sources = set()
        for record in self.iv_sweeps.list():
            if record.start_attempted is False and record.status is not IVSweepStatus.RUNNING:
                continue
            context = record.grid_context or {}
            if context.get("map_acquisition_id"):
                consumed.add((context["map_acquisition_id"], context.get("tile_id")))
            elif record.before_scan_id:
                before = self.scan_service.repository.get(record.before_scan_id)
                if before is not None:
                    source_id = (before.preparation or {}).get("sample_map_source_scan_id")
                    if source_id:
                        consumed_sources.add(source_id)
        for index, planned in enumerate(targets, 1):
            source = self.scan_service.repository.get(planned.scan_id)
            context = (source.grid_context or {}) if source else {}
            key = (context.get("map_acquisition_id"), context.get("tile_id"))
            if not self._is_map_source(source, planned.config) or not all(key):
                raise ValueError("Plan contains cells not acquired on this instrument")
            if key in keys or key in consumed or planned.scan_id in consumed_sources:
                raise ValueError("Duplicate, previously measured or unverified cell in the plan")
            keys.add(key)
            acquired_ids.add(key[0])
            frame = planned.config
            self._require_full_frame(frame)
            cells.append(dict(position_number=1, cell_number=index, cell_name=key[1],
                              map_acquisition_id=key[0], sample_map_source_scan_id=planned.scan_id,
                              center_x_m=frame.center_x, center_y_m=frame.center_y,
                              size_x_m=frame.size_x, size_y_m=frame.size_y, status="pending"))
        if len(acquired_ids) != 1:
            raise ValueError("All queued cells must share a coordinate frame")
        return cells

    def run_region_experiment(self, region, target_class, config, *, offset_nm, operator_confirmed,
                              confirm_operation, cells_ready=None, progress=None, stage_ready=None,
                              target_ready=None, point_ready=None, live_points_ready=None,
                              record_ready=None, workpoints=None, stability_tolerance_px=5.,
                              tip_recovery=None, cell_started=None, scan_settings=None):
        """Scan one region, then acquire local fields selected from its molecular assembly."""
        if operator_confirmed is not True:
            raise PermissionError("Confirm the region and I–V settings first")
        if self._position_sequence_running or self.state not in self.RESTARTABLE_STATES:
            raise RuntimeError("An experiment is already running")
        self._validate_comparison_model()
        if not isinstance(region, ScanConfig) or min(region.size_x, region.size_y) < GRID_SIDE_M:
            raise ValueError("The experiment area must be at least 7 nm on each axis")
        self.scan_service._validate_analysis_config(region)
        if (region.pixels_x, region.pixels_y) != (MAP_PIXELS, MAP_PIXELS):
            raise ValueError("Overview and local scans require 512 × 512 pixels")
        if not isinstance(target_class, str) or not target_class.strip():
            raise ValueError("Select a target class")
        if not isinstance(config, NativeIVConfig) or not config.stop_on_jump:
            raise ValueError("Use native I–V with stop on jump enabled")
        if confirm_operation is None:
            raise PermissionError("Authorize this region run")
        offset_nm = finite_float(offset_nm, "Site offset")
        self.scan_settings = scan_settings or ScanSettings(tolerance_px=stability_tolerance_px)
        validate_tip_scan_resolution(region, self.scan_settings.tip_profile)
        tolerance = self.scan_settings.tolerance_px
        self.scan_settings.validate_timeout(self.nanonis_service.connection.scan_timeout_ms)
        self.validate_tip_lift_plan(workpoints, config)
        if tip_recovery is not None and type(tip_recovery) is not CleanRecipe:
            raise ValueError("Confirm the bare gold cleaning recipe")
        batch_id, map_id = uuid4().hex, uuid4().hex
        started_at = datetime.now(timezone.utc).isoformat()
        context = dict(batch_id=batch_id, position_number=1, map_acquisition_id=map_id,
                       device_source="nanonis")
        cells, records = [], []
        cell, overview = None, None
        self._stop_requested.clear()
        self._position_sequence_running = True
        self._tip_recovery_used = False
        self._gold_overview = None
        self._protected_fields = ()
        self._confirm_operation = confirm_operation
        self._last_application_scan = None
        self.pending = self.prepared_iv_batch = None
        self.state = ExperimentState.SCANNING

        def journal(scan=None):
            self.iv_sweeps.archive.save_grid(batch_id, started_at, cells, scan=scan,
                geometry="7 nm squares within molecular assembly, on a lattice centered on the survey region; scanner X/Y")

        try:
            journal()
            workpoints = self._resolve_workpoints(workpoints)
            self._phase_workpoints = workpoints
            self.tip_recovery_service.assert_ready()
            self._prepare_native_iv(config)
            scan_workpoint = self._use_workpoint("scan")
            self._notify(progress, ExperimentStage.WIDE_SCAN, "Region overview")
            overview = self._acquire_scan(region, ScanRole.INITIAL, scan_workpoint,
                grid_context={**context, "sample_map_kind": "overview"},
                progress=progress, stage_ready=stage_ready)
            self._check_stop()
            validate_grid_frame(region, overview.config, label="Region overview")
            self._notify(progress, ExperimentStage.WIDE_SCAN, "Locating assemblies on the stable overview")
            tiles = survey_tiles(overview, centered=True)
            if tip_recovery:
                self._gold_overview = self.scan_service.covering_overview(region) or overview
                self._protected_fields = ((region,) if self._gold_overview.id != overview.id else
                                          tuple(config for _, config in tiles))
            overview.preparation = {**(overview.preparation or {}), "survey_tiles": [
                {"tile_id": key, "config": frame.to_dict()} for key, frame in tiles]}
            self.scan_service.repository.update_preparation(overview)
            for index, (key, frame) in enumerate(tiles, 1):
                cells.append(dict(position_number=1, cell_number=index, cell_name=key,
                    map_acquisition_id=map_id, overview_scan_id=overview.id,
                    center_x_m=frame.center_x, center_y_m=frame.center_y,
                    size_x_m=frame.size_x, size_y_m=frame.size_y, status="pending"))
            journal(overview)
            self._check_stop()
            if cells_ready is not None:
                cells_ready(tuple(frame for _, frame in tiles))
            _publish_stage(stage_ready, "overview_ready", scan=overview, tiles=tiles,
                           map_acquisition_id=map_id)
            self._check_stop()
            if not tiles:
                self._notify(progress, ExperimentStage.RESULT,
                             "Overview saved · No 7 × 7 nm cell meets coverage criteria. Run ended.")
            self.state = ExperimentState.IDLE
            for index, ((key, frame), cell) in enumerate(zip(tiles, cells, strict=True)):
                self._last_application_scan = None
                self._check_stop()
                if cell_started is not None:
                    cell_started(index)
                cell["status"] = "scanning"
                journal()
                _publish_stage(stage_ready, "map_cell", index=index, total=len(tiles),
                               scan_id="", tile_id=key, config=frame)
                prepared = self.prepare_iv_batch(ConfirmedScanConfig(frame), target_class,
                    progress=progress, native_config=config, map_offset_nm=offset_nm,
                    confirm_operation=confirm_operation, workpoints=workpoints, stage_ready=stage_ready,
                    stability_tolerance_px=tolerance, tip_recovery=tip_recovery,
                    grid_context={**context, "sample_map_kind": "local", "tile_id": key,
                                  "overview_scan_id": overview.id, "cell_number": index + 1})
                scan = prepared.coarse_scan
                cell.update(scan_id=scan.id, attempt_scan_ids=(scan.preparation or {}).get("frame_ids", [scan.id]))
                if not prepared.targets:
                    reason = (scan.preparation or {}).get("map_skip_reason") or "No eligible target in this cell"
                    cell.update(status="no_targets", error=reason, iv_ids=[])
                    journal(scan)
                    _publish_stage(stage_ready, "map_skip", reason=reason)
                    self.state = ExperimentState.DONE
                    continue
                _publish_stage(stage_ready, "prepared", prepared=prepared)
                cell["status"] = "manipulating"
                journal(scan)
                result = self.run_iv_batch(prepared, config, operator_confirmed=True, progress=progress,
                    stage_ready=stage_ready, target_ready=target_ready, point_ready=point_ready,
                    live_points_ready=live_points_ready, record_ready=record_ready,
                    confirm_operation=confirm_operation, batch_id=batch_id, target_order_offset=index)
                records.extend(result.records)
                _finish_cell(cell, result)
                journal()
                if result.pause_reason:
                    self.state = ExperimentState.REVIEW_REQUIRED
                    return IVBatchResult(batch_id, tuple(records), grid_cells=tuple(cells))
            self.state = ExperimentState.DONE
            return IVBatchResult(batch_id, tuple(records), grid_cells=tuple(cells))
        except (ExperimentCancelled, CancelledError) as error:
            self.state = ExperimentState.CANCELLED
            if cell is not None:
                cell.update(status="cancelled", error=str(error))
                if self._last_application_scan is not None:
                    cell.setdefault("attempt_scan_ids", (self._last_application_scan.preparation or {}).get("frame_ids", []))
            try:
                journal()
            except Exception:
                self.state = ExperimentState.ERROR
                raise
            return IVBatchResult(batch_id, tuple(records), cancelled=True, grid_cells=tuple(cells))
        except Exception as error:
            self.state = ExperimentState.ERROR
            if cell is not None:
                cell.update(status="failed", error=str(error))
                if self._last_application_scan is not None:
                    cell["attempt_scan_ids"] = (self._last_application_scan.preparation or {}).get("frame_ids", [])
                try:
                    cell["iv_ids"] = [record.id for record in self.iv_sweeps.list(batch_id)
                                      if record.target_order == cell["cell_number"] - 1]
                except Exception as record_error:
                    error.add_note(f"Cannot retrieve the failed run ID · {record_error}")
            try:
                journal()
            except Exception as archive_error:
                error.add_note(f"Cannot archive the final state · {archive_error}")
            raise
        finally:
            self._position_sequence_running = False
            self.pending = self.prepared_iv_batch = None
            self._confirm_operation = None

    def run_map_queue(self, targets, target_class, config, *, offset_nm, operator_confirmed,
                      confirm_operation, progress=None, stage_ready=None, target_ready=None,
                      point_ready=None, live_points_ready=None, record_ready=None,
                      workpoints=None, stability_tolerance_px=5., tip_recovery=None, cell_started=None,
                      scan_settings=None):
        """Use the same supervised acquisition and spectroscopy path for every selected map tile."""
        targets = tuple(targets)
        if not targets or operator_confirmed is not True:
            raise ValueError("Select map cells and confirm the run")
        if self._position_sequence_running or self.state not in self.RESTARTABLE_STATES:
            raise RuntimeError("An experiment is already running")
        self._validate_comparison_model()
        offset_nm = finite_float(offset_nm, "Site offset")
        if not isinstance(config, NativeIVConfig) or not config.stop_on_jump:
            raise ValueError("Use native I–V with stop on jump enabled")
        if confirm_operation is None:
            raise PermissionError("Authorize this map queue")
        batch_id = uuid4().hex
        started_at = datetime.now(timezone.utc).isoformat()
        cells = self._plan_map_cells(targets)
        records = []
        self.validate_tip_lift_plan(workpoints, config)
        self.scan_settings = scan_settings or ScanSettings(tolerance_px=stability_tolerance_px)
        self.scan_settings.validate_timeout(self.nanonis_service.connection.scan_timeout_ms)
        self._protected_fields = tuple(t.config for t in targets)
        self._gold_overview = None
        if tip_recovery:
            if type(tip_recovery) is not CleanRecipe:
                raise ValueError("Confirm the bare gold cleaning recipe")
            self._gold_overview = self.scan_service.covering_overview(targets[0].config)
            if self._gold_overview is None or any(self.scan_service.covering_overview(t.config) is None for t in targets):
                raise ValueError("Acquire an overview covering all cells in this connection")
        self._stop_requested.clear()
        self._position_sequence_running = True
        self._tip_recovery_used = False
        cell = None
        archive = self.iv_sweeps.archive
        def journal():
            archive.save_grid(batch_id, started_at, cells)

        def skip_cell(planned, index, cell, reason, attempts, accepted=None):
            context = {"map_acquisition_id": cell["map_acquisition_id"], "tile_id": cell["cell_name"],
                       "sample_map_source_scan_id": planned.scan_id, "attempt_scan_ids": list(attempts)}
            record = IVSweepRecord(batch_id=batch_id, target_order=index, target_index=0,
                coarse_scan_id=attempts[-1] if attempts else planned.scan_id,
                before_scan_id=accepted, target_bbox=planned.bbox,
                target_class_id=target_class, target_class_name=target_class,
                detection_confidence=planned.score, classification_confidence=planned.score,
                status=IVSweepStatus.SKIPPED, start_attempted=False, error=reason,
                config=config, grid_context=context, acquisition_method="native_bias_spectroscopy")
            self.iv_sweeps.save(record)
            records.append(record)
            cell.update(status="skipped", error=reason, scan_id=accepted, iv_ids=[record.id],
                        attempt_scan_ids=list(attempts))
            journal()
            _publish_stage(stage_ready, "map_skip", reason=reason)
            if record_ready:
                record_ready(record)
        try:
            journal()
            workpoints = self._resolve_workpoints(workpoints)
            for index, (planned, cell) in enumerate(zip(targets, cells, strict=True)):
                self._last_application_scan = None
                self._check_stop()
                if cell_started:
                    cell_started(index)
                cell["status"] = "scanning"
                journal()
                _publish_stage(stage_ready, "map_cell", index=index, total=len(targets),
                               scan_id=planned.scan_id, tile_id=cell["cell_name"])
                self._check_stop()
                prepared = self.prepare_iv_batch(ConfirmedScanConfig(planned.config), target_class,
                    progress=progress, native_config=config, map_target=planned, map_offset_nm=offset_nm,
                    confirm_operation=confirm_operation, workpoints=workpoints, stage_ready=stage_ready,
                    stability_tolerance_px=stability_tolerance_px, tip_recovery=tip_recovery)
                cell["scan_id"] = prepared.coarse_scan.id
                if not prepared.targets:
                    info = prepared.coarse_scan.preparation or {}
                    skip_cell(planned, index, cell, info.get("map_skip_reason") or "Original target not found in the new pre-scan",
                              info.get("frame_ids", (prepared.coarse_scan.id,)),
                              prepared.coarse_scan.id if info.get("adopted") else None)
                    continue
                _publish_stage(stage_ready, "prepared", prepared=prepared)
                cell["status"] = "manipulating"
                journal()
                result = self.run_iv_batch(prepared, config, operator_confirmed=True, progress=progress,
                    stage_ready=stage_ready, target_ready=target_ready, point_ready=point_ready,
                    live_points_ready=live_points_ready, record_ready=record_ready,
                    confirm_operation=confirm_operation, batch_id=batch_id, target_order_offset=index)
                records.extend(result.records)
                _finish_cell(cell, result)
                journal()
                if result.pause_reason:
                    self.state = ExperimentState.REVIEW_REQUIRED
                    return IVBatchResult(batch_id, tuple(records), grid_cells=tuple(cells))
            self.state = ExperimentState.DONE
            return IVBatchResult(batch_id, tuple(records), grid_cells=tuple(cells))
        except ExperimentCancelled as error:
            if cell is not None:
                cell.update(status="cancelled", error=str(error))
                if self._last_application_scan is not None:
                    cell.setdefault("attempt_scan_ids", self._last_application_scan.preparation["frame_ids"])
                journal()
            self.state = ExperimentState.CANCELLED
            return IVBatchResult(batch_id, tuple(records), cancelled=True, grid_cells=tuple(cells))
        except Exception as error:
            if cell is not None:
                cell.update(status="failed", error=str(error))
                if self._last_application_scan is not None:
                    cell["attempt_scan_ids"] = self._last_application_scan.preparation["frame_ids"]
                journal()
            self.state = ExperimentState.ERROR
            raise
        finally:
            self._position_sequence_running = False
            self.pending = self.prepared_iv_batch = None
            self._confirm_operation = None

    def _resolve_workpoints(self, workpoints):
        if workpoints is None:
            return None
        if not isinstance(workpoints, ManipulationWorkpoints):
            raise TypeError("workpoints must be ManipulationWorkpoints")
        if not workpoints.configured:
            return None
        self._check_stop()
        initial = self.nanonis_service.read_workpoint()
        if not initial["z_feedback"] or initial["z_status"] != 2:
            raise ValueError("Verify a stable setpoint with Z feedback On before manipulation")
        try:
            Workpoint(initial["bias_v"], initial["setpoint_a"])
        except ValueError as error:
            raise ValueError(f"Invalid initial readback {initial['bias_v']:g} V / "
                             f"{initial['setpoint_a'] * 1e12:g} pA · {error}") from error
        return workpoints.resolve(initial)

    def _use_workpoint(self, phase):
        if self._phase_workpoints is None:
            return None
        self._check_stop()
        try:
            return apply_imaging_workpoint(self.nanonis_service, getattr(self._phase_workpoints, phase),
                                           True, self._stop_requested, self._approve, phase)
        except CancelledError as error:
            raise ExperimentCancelled(str(error)) from error

    def _save_iv_preparation(self, record, **updates):
        workpoints = record.stage_workpoints or {}
        preparation = {**workpoints.get("iv_preparation", {}), **updates}
        record = replace(record, stage_workpoints={**workpoints, "iv_preparation": preparation})
        self.iv_sweeps.save(record)
        return record

    def _settle_before_iv(self, record, phase, progress):
        self._check_stop()
        self._check_points()
        label = {"after_move": "At bias site", "after_workpoint": "Pre-sweep setpoint applied",
                 "after_tip_lift": "Feedback off · Tip lift applied"}[phase]
        self._notify(progress, ExperimentStage.MOVEMENT, f"{label} · Waiting {self.IV_PREPARATION_SETTLE_S:g} s")
        waits = list(((record.stage_workpoints or {}).get("iv_preparation") or {}).get("waits", ()))
        wait = {"phase": phase, "requested_s": self.IV_PREPARATION_SETTLE_S,
                "started_at_utc": datetime.now(timezone.utc).isoformat()}
        waits.append(wait)
        record = self._save_iv_preparation(record, waits=waits)
        try:
            cancelled = self._stop_requested.wait(self.IV_PREPARATION_SETTLE_S)
            wait.update(completed=not cancelled, finished_at_utc=datetime.now(timezone.utc).isoformat())
            record = self._save_iv_preparation(record, waits=waits)
            self._check_stop()
            self._check_points()
            return record
        except BaseException as error:
            error.iv_record = record
            raise

    def _prepare_iv_height(self, record, workpoint):
        requested = self._phase_workpoints.tip_lift_m
        xy = (record.physical_x, record.physical_y)
        self._approve("prepare_iv_tip_lift", {"tip_lift_m": requested,
            "expected_xy": xy, "expected_state": workpoint["after"]})
        self._check_points()
        try:
            evidence = self.nanonis_service.prepare_iv_tip_lift(
                requested, expected_state=workpoint["after"], expected_xy=xy,
                operator_confirmed=True, cancel_event=self._stop_requested)
        except Exception as error:
            record = self._save_iv_preparation(record, tip_lift=getattr(error, "tip_lift_evidence", {
                "requested_m": requested, "error": str(error)}))
            if self._stop_requested.is_set():
                cancelled = ExperimentCancelled(str(error))
                cancelled.iv_record = record
                raise cancelled from error
            error.iv_record = record
            raise
        return self._save_iv_preparation(record, tip_lift=evidence)

    def _restore_iv_height(self, record):
        self._check_stop()
        evidence = record.stage_workpoints["iv_preparation"]["tip_lift"]
        xy = (record.physical_x, record.physical_y)
        self._approve("restore_iv_tip_lift", {"evidence": evidence, "expected_xy": xy})
        try:
            result = self.nanonis_service.restore_iv_tip_lift(
                evidence, expected_xy=xy, operator_confirmed=True, cancel_event=self._stop_requested)
        except Exception as error:
            record = self._save_iv_preparation(record, restore_error=str(error))
            if self._stop_requested.is_set():
                cancelled = ExperimentCancelled(str(error))
                cancelled.iv_record = record
                raise cancelled from error
            error.iv_record = record
            raise
        return self._save_iv_preparation(record, restoration=result)

    def _confirm_iv_height(self, record, progress):
        self._check_stop()
        self._check_points()
        self._notify(progress, ExperimentStage.MOVEMENT, "Settled · Checking Z after tip lift")
        evidence = record.stage_workpoints["iv_preparation"]["tip_lift"]
        try:
            settled = self.nanonis_service.read_settled_iv_tip_lift(
                evidence, expected_xy=(record.physical_x, record.physical_y),
                cancel_event=self._stop_requested)
        except Exception as error:
            record = self._save_iv_preparation(record, height_check_error=str(error),
                                               height_check=getattr(error, "height_check", None))
            if self._stop_requested.is_set():
                cancelled = ExperimentCancelled(str(error))
                cancelled.iv_record = record
                raise cancelled from error
            error.iv_record = record
            raise
        return self._save_iv_preparation(record, tip_lift={**evidence, "settled": settled})

    def _acquire_scan(self, config, role: ScanRole, workpoint=None, *,
                      grid_context=None, progress=None, frame_saved=None, review_post_frame=None,
                      reference=None, after_clean=False, stage_ready: StageReady | None = None) -> Scan:
        preparation = role in {ScanRole.INITIAL, ScanRole.APPLICATION}
        recovery_baseline = after_clean or role is ScanRole.PREPARATION
        action, stage = {ScanRole.INITIAL: ("overview_scan", ExperimentStage.WIDE_SCAN),
                         ScanRole.APPLICATION: ("wide_scan", ExperimentStage.WIDE_SCAN),
                         ScanRole.PREPARATION: ("tip_baseline_scan", ExperimentStage.RESCAN),
                         ScanRole.POST: ("rescan", ExperimentStage.RESCAN)}[role]
        workpoint = deepcopy(workpoint)
        frame_previews = {}
        if grid_context is None:
            grid_context = {"device_source": "nanonis"}
        if after_clean:
            action = "tip_baseline_scan"
        settings = self.scan_settings
        frame_duration_s = settings.overview_s if role is ScanRole.INITIAL else settings.local_s

        def before_frame(number):
            self._check_stop()
            if self.prepared_iv_batch is not None:
                self._check_points()
            payload = {"config": config, "role": role.value,
                       "frame_duration_s": frame_duration_s,
                       "scan_direction": self.scan_service.next_scan_direction,
                       "timeout_ms": self.nanonis_service.connection.scan_timeout_ms}
            payload.update(frame_number=number,
                           frame_count=settings.max_frames, stability_tolerance_px=settings.tolerance_px)
            if role is ScanRole.POST:
                payload["post_attempt"] = number
            self._approve(action, payload)
            if grid_context is not None:
                self._check_stop()
                state = self.nanonis_service.read_workpoint()
                if not state["z_feedback"] or state["z_status"] != 2:
                    raise ValueError("Feedback On unconfirmed. Scan not started.")
            if workpoint is not None:
                self._check_stop()
                readback = self.nanonis_service.read_workpoint()
                if (not Workpoint(**workpoint["requested"]).matches(readback)
                        or not readback["z_feedback"] or readback["z_status"] != 2):
                    raise ValueError("Setpoint changed after confirmation. Scan not started.")
                workpoint.update(scan_start_readback=readback,
                                 scan_start_readback_at_utc=datetime.now(timezone.utc).isoformat())
            detail = f"Pre-scan · Frame {number}" if preparation else f"Rescan · Frame {number}"
            self._notify(progress, stage, f"New baseline · Frame {number}" if recovery_baseline else detail)
            if stage_ready is not None:
                frame_previews[number] = {"frame_id": uuid4().hex, "frame_number": number,
                    "direction": payload["scan_direction"], "grid_context": grid_context}
                _publish_stage(stage_ready, "scan_start" if preparation else "post_start", **frame_previews[number], config=config)

        def on_preview(number, aligned_config, image):
            _publish_stage(stage_ready, "scan_preview" if preparation else "post_preview", **frame_previews[number], config=aligned_config,
                           image=image)

        def on_frame(number, scan):
            if frame_saved is not None:
                frame_saved(number, scan)
            if not preparation:
                if role is ScanRole.POST and stage_ready is not None:
                    _publish_stage(stage_ready, "post_captured", **frame_previews[number], scan=scan)
                return
            self._last_application_scan = scan
            if stage_ready is not None:
                _publish_stage(stage_ready, "scan_frame", **frame_previews[number], config=scan.config,
                               scan=scan)

        try:
            kwargs = {"operator_confirmed": True, "cancel_event": self._stop_requested,
                      **({"workpoint": workpoint} if workpoint is not None else {}),
                      **({"grid_context": deepcopy(grid_context)} if grid_context is not None else {})}
            return self.scan_service.acquire_stable(
                config, settings.tolerance_px, role=role, before_frame=before_frame,
                frame_duration_s=frame_duration_s, max_frames=settings.max_frames, tip_profile=settings.tip_profile,
                check_tip_problems=role is ScanRole.APPLICATION,
                streak_reference=reference,
                on_frame=on_frame, on_preview=on_preview if stage_ready else None,
                on_progress=lambda detail: self._notify(progress, stage, detail),
                review_post_frame=review_post_frame, **kwargs)
        except CancelledError as error:
            raise ExperimentCancelled(str(error)) from error

    def _validate_before_move(self, scan: Scan) -> dict:
        """Recheck the adopted frame before using its pixels to command motion."""
        stability = scan.stability or {}
        if (stability.get("adopted") is not True or stability.get("state") != "stable"
                or not stability.get("previous_scan_id")):
            raise ValueError("No stable pair for the pre-scan. Tip not moved.")
        saved = scan.workpoint or {}
        expected = saved.get("scan_start_readback", saved)
        if not expected.get("z_feedback"):
            raise ValueError("Feedback On unverified during acquisition. Tip not moved.")
        target = Workpoint(expected.get("bias_v"), expected.get("setpoint_a"))
        if not target.resolved:
            raise ValueError("Setpoint readback missing. Tip not moved.")
        parameters = self.nanonis_service.read_scan_parameters()
        if parameters["scanning"]:
            raise ValueError("Nanonis is scanning. Tip not moved.")
        x, y, width, height, angle = parameters["frame"]
        _, _, pixels_x, pixels_y = parameters["buffer"]
        config = scan.config
        if (not math.isclose(angle, 0, abs_tol=1e-4)
                or (pixels_x, pixels_y) != (config.pixels_x, config.pixels_y)
                or any(not math.isclose(actual, planned, rel_tol=1e-6, abs_tol=1e-12)
                       for actual, planned in zip((x, y, width, height),
                           (config.center_x, config.center_y, config.size_x, config.size_y), strict=True))):
            raise ValueError("Scan geometry or sampling changed. Tip not moved.")
        state = self.nanonis_service.read_workpoint()
        if not state["z_feedback"] or state["z_status"] != 2 or not target.matches(state):
            raise ValueError("Setpoint or feedback changed. Tip not moved.")
        return {"readback_at_utc": datetime.now(timezone.utc).isoformat(),
                "frame": parameters["frame"], "pixels": [pixels_x, pixels_y],
                "scanning": False, "workpoint": state}

    @staticmethod
    def _require_full_frame(config) -> None:
        if (config.pixels_x, config.pixels_y) != (MAP_PIXELS, MAP_PIXELS):
            raise ValueError("I–V requires acquired 512 × 512 scans. Older scans remain available for viewing and labeling.")
        if any(not math.isclose(size, GRID_SIDE_M, rel_tol=1e-6, abs_tol=1e-15)
               for size in (config.size_x, config.size_y)):
            raise ValueError("Use 7 × 7 nm for both pre-scans and review scans")

    def _check_points(self) -> None:
        if self.pose_model is not None and self.bias_points is None:
            return
        if self.bias_points is None or self._point_signature != self.bias_points.signature:
            raise ValueError("Bias site changed. Detect again and verify the plan.")

    def _approve(self, action: str, payload: dict) -> bool:
        self._check_stop()
        if self._confirm_operation is None:
            raise PermissionError(f"Instrument action {action} is not authorized")
        if self._confirm_operation(action, payload) is not True:
            raise ExperimentCancelled(f"{action} not authorized. Run canceled.")
        self._check_stop()
        return True

    def _prepare_native_iv(self, config: IVSweepConfig | NativeIVConfig) -> None:
        configure_full_settings = isinstance(config, NativeIVConfig)
        if configure_full_settings:
            self._approve("open_native_iv_module", {"config": config})
            self.nanonis_service.ensure_native_iv_module(operator_confirmed=True)
        snapshot = self.nanonis_service.capture_iv_diagnostics(operator_read_confirmed=True)
        configure = configure_full_settings
        if not configure_full_settings:
            # The legacy configuration may only change the limits and point count.
            proposed = deepcopy(snapshot)
            native = proposed.get("spectroscopy", {})
            if isinstance(native.get("props"), dict) and isinstance(native.get("limits"), dict):
                native["props"]["num_points"] = len(config.voltages)
                native["limits"].update(start_value=config.v_min, end_value=config.v_max)
            validate_native_settings(config, proposed)
            actual = snapshot["spectroscopy"]
            configure = (
                actual["props"]["num_points"] != len(config.voltages)
                or not math.isclose(actual["limits"]["start_value"], config.v_min,
                                    rel_tol=1e-6, abs_tol=1e-6)
                or not math.isclose(actual["limits"]["end_value"], config.v_max,
                                    rel_tol=1e-6, abs_tol=1e-6)
            )
        if configure:
            self._approve("configure_native_iv", {"snapshot": snapshot, "config": config})
            snapshot = self.nanonis_service.configure_native_iv(
                config, expected_snapshot=snapshot, operator_confirmed=True)
        validate_native_settings(config, snapshot)

    def _run_iv_sweep(
        self, record: IVSweepRecord, config: IVSweepConfig | NativeIVConfig, *,
        progress: Callable[[ExperimentProgress], None] | None,
        point_ready: Callable[[IVSweepRecord], None] | None,
        live_points_ready: LivePointsReady | None = None,
    ) -> IVSweepRecord:
        self._check_stop()
        self.state = ExperimentState.SWEEPING_IV
        snapshot = self.nanonis_service.capture_iv_diagnostics(operator_read_confirmed=True)
        validate_native_settings(config, snapshot)
        xy = snapshot["device"].get("tip_xy_m")
        if (not isinstance(xy, (tuple, list)) or len(xy) != 2
                or not all(isinstance(measured, (float, int)) and commanded is not None
                           and math.isclose(measured, commanded, rel_tol=0,
                                            abs_tol=NanonisService.TIP_XY_READBACK_TOLERANCE_M)
                           for measured, commanded in zip(xy, (record.physical_x, record.physical_y), strict=True))):
            raise ValueError("Tip XY differs from the planned site. Sweep not started.")
        tip_lift = ((record.stage_workpoints or {}).get("iv_preparation") or {}).get("tip_lift")
        use_tip_lift = self._phase_workpoints is not None and self._phase_workpoints.tip_lift_m is not None
        if use_tip_lift:
            settled = (tip_lift or {}).get("settled")
            if not settled:
                raise ValueError("Z stability after tip lift is unverified. Run not started.")
            state = snapshot["device"]
            reference_z = settled["readback"]["z_m"]
            tolerance = NanonisService.IV_FROZEN_Z_TOLERANCE_M
            record = self._save_iv_preparation(record, pre_start_height_check={
                "reference_z_m": reference_z, "actual_z_m": state["z_m"],
                "difference_m": state["z_m"] - reference_z, "tolerance_m": tolerance,
                "tip_lift_readback_m": state["tip_lift_m"],
                "z_feedback": state.get("z_feedback"), "z_status": state.get("z_status")})
            if state.get("z_status") != 1 or state.get("z_feedback") is not False:
                raise ValueError("Feedback did not stay Off. Run not started.")
            if not math.isclose(state["tip_lift_m"], self._phase_workpoints.tip_lift_m, rel_tol=1e-6, abs_tol=1e-15):
                raise ValueError("Tip lift readback changed. Run not started.")
            if not math.isclose(state["z_m"], reference_z, rel_tol=0, abs_tol=tolerance):
                raise ValueError(f"Z shifted {(state['z_m'] - reference_z) * 1e12:+.3f} pm before the sweep"
                                 f" (limit {tolerance * 1e12:g} pm). Run not started.")
            snapshot["frozen_z_reference_m"] = reference_z
        if self._phase_workpoints is not None and (
                not self._phase_workpoints.manipulation.matches(snapshot["device"])
                or snapshot["device"]["z_feedback"] is not (not use_tip_lift)):
            raise ValueError("Manipulation setpoint differs from the spectroscopy snapshot. Sweep not started.")
        self._approve("native_start", {"snapshot": snapshot, "config": config})
        self._check_points()
        # Persist an unresolved execution checkpoint before calling Start.
        # A process exit during acquisition must not look like "never started".
        record = replace(record, iv_status=IVSweepStatus.RUNNING, start_attempted=None)
        self.iv_sweeps.save(record)
        self._notify(progress, ExperimentStage.IV_SWEEP, "Acquiring native I–V")
        with _live_iv_stream(record, live_points_ready) as publish_point:
            result = IVSweepService(self.nanonis_service).run(
                config, operator_confirmed=True, operator_settings_reviewed=True,
                expected_snapshot=snapshot, cancel_event=self._stop_requested,
                live_point_ready=publish_point,
            )
        # A protective jump stop ends this target's sweep. Post-scan evidence
        # is still needed; a current jump alone does not establish a reaction.
        target_finished = result.completed or (
            result.cancelled and result.stop_reason in {"current_jump", "confirmed_jump"}
            and result.restored
            and result.candidate_voltage_v is not None
        )
        record = replace(
            record, points=result.points, initial_z_feedback=result.initial_z_feedback,
            live_points=result.live_points, iv_status=result.status,
            stop_reason=result.stop_reason, start_attempted=result.started,
            acquisition_method="native_bias_spectroscopy",
            diagnostic_path=result.diagnostic_path,
            native_parameters=result.native_parameters,
            native_settings=snapshot["spectroscopy"],
            stage_workpoints={
                **(record.stage_workpoints or {}),
                **({"current_jump_event": result.jump_evidence} if result.jump_evidence else {}),
            },
            bias_feedback_readback_match=result.restored,
            candidate_voltage_v=result.candidate_voltage_v, candidate_score=result.candidate_score,
            # COMPLETE requires the subsequent before/after image evidence.
            status=IVSweepStatus.RUNNING if target_finished else result.status,
            error=result.error,
        )
        self.iv_sweeps.save(record)
        if point_ready is not None:
            point_ready(record)
        if result.cancelled and not target_finished:
            message = "Sweep not started. Queue canceled."
            if result.started:
                message = ("I–V stopped by the operator." if result.stop_reason == "operator_cancel"
                           else "Native sweep ended early. Queue stopped.")
            raise ExperimentCancelled(result.error or message)
        if not target_finished:
            raise RuntimeError(result.error or "I–V failed. Check the instrument.")
        return record

    def _review_post_scans(self, before, target_bbox, record, workpoint, progress,
                           *, stage_ready: StageReady | None = None) -> IVSweepRecord:
        self._check_stop()
        if workpoint is None:
            # Freeze the existing settings even if the operator left the optional fields blank.
            readback = self.nanonis_service.read_workpoint()
            requested = Workpoint(readback["bias_v"], readback["setpoint_a"])
            workpoint = {"phase": "rescan", "requested": asdict(requested),
                         "before": readback, "after": readback}
        self._notify(progress, ExperimentStage.RESCAN,
                     f"Sweep complete · Rescanning in {self.POST_IV_SETTLE_S:g} s")
        wait_started = datetime.now(timezone.utc).isoformat()
        interrupted = self._stop_requested.wait(self.POST_IV_SETTLE_S)
        record = replace(record, stage_workpoints={**(record.stage_workpoints or {}),
            "rescan": workpoint, "rescan_wait": {
                "requested_s": self.POST_IV_SETTLE_S, "started_at_utc": wait_started,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "completed": not interrupted,
            }})
        self.iv_sweeps.save(record)
        recover = False
        recent = []

        def save_frame(number, scan):
            nonlocal record
            recent.append(scan)
            del recent[:-2]
            stability = scan.stability or {}
            attempt = {"scan_id": scan.id, "frame_number": number,
                       "state": stability.get("state"), "reason": stability.get("reason"),
                       "frame_quality": (scan.preparation or {}).get("frame_quality")}
            record = replace(record, after_scan_id=scan.id, comparison=None,
                stage_workpoints={**record.stage_workpoints, "rescan": scan.workpoint},
                post_scan_attempts=(*record.post_scan_attempts, attempt))
            self.iv_sweeps.save(record)

        def compare_post(number, scan):
            nonlocal record, recover
            self._check_stop()
            _publish_stage(stage_ready, "post_frame", before=before, after=scan, record=record, attempt=number)
            comparison = self._compare_scans(before, scan, target_bbox, record)
            quality = comparison.scan_quality or {}
            frame_quality = (scan.preparation or {}).get("frame_quality") or {}
            retry = bool(frame_quality) or quality.get("retry_post_scan") is True
            problem = (scan.stability or {}).get("tip_problem")
            recover = bool(problem and self._can_recover_tip())
            exhausted = retry and not problem and number == self.scan_settings.max_frames
            if frame_quality:
                reason = f"{frame_quality['reason']} · Frame excluded from comparison"
                quality = {**quality, "retry_post_scan": not problem and not exhausted}
                if recover:
                    reason = f"{TIP_PROBLEM_LABELS[problem]} · Acquire a new baseline after cleaning. Review this result."
                    quality["tip_recovery_required"] = True
                elif problem:
                    reason = quality["pause_reason"] = self._pause_reason(problem)
                comparison = replace(comparison, outcome=ImageChangeOutcome.UNCERTAIN, reason=reason,
                    target_change=ImageChangeOutcome.UNCERTAIN, outside_change=ImageChangeOutcome.UNCERTAIN,
                    target_reason=reason, outside_reason=reason, change_regions=(), scan_quality=quality)
            if exhausted:
                comparison = replace(comparison,
                    reason=f"{comparison.reason} · Rescan limit of {number} reached. Review required.",
                    scan_quality={**quality, "retry_post_scan": False, "post_scan_limit_reached": True})
            finished = not retry or exhausted or (problem is not None and not recover)
            attempt = {**record.post_scan_attempts[-1], "reason": comparison.reason,
                       "target_change": comparison.target_change, "outside_change": comparison.outside_change,
                       "target_reason": comparison.target_reason, "outside_reason": comparison.outside_reason,
                       "scan_quality": comparison.scan_quality}
            record = replace(record, comparison=comparison,
                status=IVSweepStatus.COMPLETE if finished else IVSweepStatus.RUNNING,
                post_scan_attempts=(*record.post_scan_attempts[:-1], attempt))
            self.iv_sweeps.save(record)
            _publish_stage(stage_ready, "comparison", before=before, after=scan, record=record, attempt=number)
            return finished or recover

        self._acquire_scan(before.config, ScanRole.POST, workpoint, progress=progress,
                           frame_saved=save_frame, review_post_frame=compare_post,
                           reference=before, stage_ready=stage_ready)
        if recover:
            recovery = self._recover_tip(tuple(recent), progress, phase="after_bias", iv_id=record.id,
                                         before_scan_id=before.id)
            self._check_stop()
            baseline = self._acquire_scan(before.config, ScanRole.PREPARATION, workpoint, progress=progress)
            baseline.preparation["tip_recovery"] = recovery
            self.scan_service.repository.update_preparation(baseline)
            record = replace(record, status=IVSweepStatus.COMPLETE, stage_workpoints={**record.stage_workpoints,
                "tip_recovery": {**recovery, "new_baseline_scan_id": baseline.id}})
            self.iv_sweeps.save(record)
        return record

    def _pause_reason(self, problem: str) -> str:
        reason = "Already cleaned once this cycle" if self._tip_recovery_used else "Automatic cleaning off"
        return f"{TIP_PROBLEM_LABELS[problem]} · {reason}"

    def _can_recover_tip(self) -> bool:
        return self._tip_recovery_plan is not None and not self._tip_recovery_used

    def _recover_tip(self, pair, progress, **trigger) -> dict:
        self._check_stop()
        if not self._can_recover_tip():
            raise RuntimeError("Bare gold cleaning disabled or already used this cycle")
        problem = pair[-1].stability["tip_problem"]
        self._tip_recovery_used = True
        self.pending = self.prepared_iv_batch = None
        self.state = ExperimentState.RESCANNING
        self._notify(progress, ExperimentStage.RESCAN, f"{TIP_PROBLEM_LABELS[problem]} · Checking bare gold site")
        try:
            return self.tip_recovery_service.recover(
                self._tip_recovery_plan, pair, self._gold_overview, protected=self._protected_fields,
                authorize=self._approve, cancel_event=self._stop_requested,
                trigger={**trigger, "reason_code": problem, "scan_ids": [s.id for s in pair],
                         "scan_quality": [s.preparation["frame_quality"] for s in pair]},
                progress=lambda detail: self._notify(progress, ExperimentStage.RESCAN, detail),
            )
        except CancelledError as error:
            cancelled = ExperimentCancelled(str(error))
            for name in ("tip_recovery_event_id", "tip_recovery_evidence"):
                if hasattr(error, name):
                    setattr(cancelled, name, getattr(error, name))
            raise cancelled from error

    def _compare_scans(
        self,
        before: Scan,
        after: Scan,
        target_bbox: BoundingBox,
        record: IVSweepRecord | None = None,
    ) -> ComparisonResult:
        def detect_after():
            if self.inference_service is None:
                return ()
            detections = self.inference_service.detect(after)
            if (self.comparison_service.find_target_after(target_bbox, detections) is None
                    and self._is_tight_local_target(after, target_bbox)):
                return self.inference_service.detect(
                    after, confidence_threshold=self.local_detection_fallback_threshold)
            return detections

        target_site = None
        if record is not None and record.selected_u is not None and record.selected_v is not None:
            target_site = PixelPoint(record.selected_u, record.selected_v)
        site_mask = None
        geometry = (record.bias_point_reference or {}) if record is not None else {}
        center = geometry.get("center_px")
        target_center = PixelPoint(*center) if center is not None else None
        if "arm_radius_nm" in geometry and not self.comparison_service.compares_molecules:
            site_mask = arm_mask(before.config, geometry)
        return self.comparison_service.compare(
            before,
            after,
            target_bbox,
            after_detections=detect_after,
            target_site=target_site,
            target_center=target_center,
            **({"target_mask": site_mask} if site_mask is not None else {}),
            current_jump_detected=(
                any(point.candidate for point in record.points)
                if record is not None and record.acquisition_method != "native_bias_spectroscopy"
                else None
            ),
            current_jump_voltage_v=(
                record.candidate_voltage_v if record is not None else None
            ),
        )

    @staticmethod
    def _is_tight_local_target(scan: Scan, target_bbox: BoundingBox) -> bool:
        return (
            target_bbox.width >= 0.80 * scan.config.pixels_x
            and target_bbox.height >= 0.80 * scan.config.pixels_y
        )

    def _save_failed_record(self, record: IVSweepRecord, error: str) -> None:
        checkpoint = self.iv_sweeps.get(record.id)
        if checkpoint is not None and checkpoint.status is IVSweepStatus.FAILED:
            return
        checkpoint = checkpoint or record
        self.iv_sweeps.save(
            replace(checkpoint, status=IVSweepStatus.FAILED, error=error)
        )

    @staticmethod
    def _notify(
        progress: Callable[[ExperimentProgress], None] | None,
        stage: ExperimentStage,
        detail: str = "",
    ) -> None:
        if progress is not None:
            progress(ExperimentProgress(stage, detail))
