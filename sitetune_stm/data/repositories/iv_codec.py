from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import ComparisonResult, ImageChangeOutcome, ResultOutcome
from sitetune_stm.domain.bias_spectroscopy import NativeIVConfig
from sitetune_stm.domain.iv_sweep import CandidateReview, IVPoint, IVSweepConfig, IVSweepRecord, IVSweepStatus
from sitetune_stm.domain.serialization import diagnostic_value


def _iv_sweep_values(record: IVSweepRecord, session_id: str | None) -> dict:
    return {
        "id": record.id,
        "batch_id": record.batch_id,
        "target_order": record.target_order,
        "target_index": record.target_index,
        "created_at": record.created_at.isoformat(),
        "coarse_scan_id": record.coarse_scan_id,
        "before_scan_id": record.before_scan_id,
        "after_scan_id": record.after_scan_id,
        "target_class_id": record.target_class_id,
        "target_class_name": record.target_class_name,
        "detection_confidence": record.detection_confidence,
        "classification_confidence": record.classification_confidence,
        "target_bbox_json": json.dumps(asdict(record.target_bbox)),
        "local_bbox_json": (
            None if record.local_target_bbox is None
            else json.dumps(asdict(record.local_target_bbox))
        ),
        "selected_u": record.selected_u,
        "selected_v": record.selected_v,
        "physical_x": record.physical_x,
        "physical_y": record.physical_y,
        "config_json": json.dumps(asdict(record.config) if record.config is not None else None),
        "points_json": json.dumps([_point_values(point) for point in record.points]),
        "candidate_voltage_v": record.candidate_voltage_v,
        "candidate_score": record.candidate_score,
        "candidate_review": record.candidate_review.value,
        "reviewed_voltage_v": record.reviewed_voltage_v,
        "status": record.status.value,
        "error": record.error,
        "ai_result": (
            record.comparison.outcome.value
            if record.comparison is not None else None
        ),
        "human_result": (
            record.human_result.value if record.human_result is not None else None
        ),
        "evidence_json": json.dumps(
            diagnostic_value({
                **_comparison_evidence_values(record.comparison),
                "measurement": {
                    "initial_z_feedback": record.initial_z_feedback,
                    "acquisition_method": record.acquisition_method,
                    "diagnostic_path": record.diagnostic_path,
                    "native_parameters": list(record.native_parameters),
                    "native_settings": record.native_settings,
                    "bias_feedback_readback_match": record.bias_feedback_readback_match,
                    "bias_point_reference": record.bias_point_reference,
                    "position_index": record.position_index,
                    "live_points": [_point_values(point) for point in record.live_points],
                    "iv_status": record.iv_status.value if record.iv_status is not None else None,
                    "stop_reason": record.stop_reason,
                    "start_attempted": record.start_attempted,
                    "tip_xy_readback_m": record.tip_xy_readback_m,
                    "stage_workpoints": record.stage_workpoints,
                    "grid_context": record.grid_context,
                    "fifth_scan_id": record.fifth_scan_id,
                    "sixth_scan_id": record.sixth_scan_id,
                    "post_scan_attempts": record.post_scan_attempts,
                    "reviewed_at": record.reviewed_at.isoformat() if record.reviewed_at is not None else None,
                },
            }), allow_nan=False,
        ),
        "session_id": session_id,
    }


def _iv_sweep_from_row(row) -> IVSweepRecord:
    def box_from_json(value):
        if not value:
            return None
        return BoundingBox(**json.loads(str(value)))

    points = tuple(_point_from_values(item) for item in json.loads(str(row["points_json"])))
    evidence = json.loads(str(row["evidence_json"]))
    if not isinstance(evidence, dict):
        raise ValueError("Stored comparison evidence must be a JSON object")
    measurement = evidence.pop("measurement", {})
    if not isinstance(measurement, dict):
        measurement = {}
    comparison = _comparison_from_storage(row["ai_result"], evidence)
    config_data = json.loads(str(row["config_json"]))
    # Records before the historical amplitude gate had no percentage.
    # Zero also represents the unused percentage in new adaptive records.
    config = None
    if config_data is not None:
        config_data.setdefault("jump_min_relative", 0.0)
        config_type = NativeIVConfig if "num_points" in config_data else IVSweepConfig
        config = config_type(**config_data)
    return IVSweepRecord(
        id=str(row["id"]),
        batch_id=str(row["batch_id"]),
        target_order=int(row["target_order"]),
        target_index=int(row["target_index"]),
        coarse_scan_id=str(row["coarse_scan_id"]),
        target_class_id=str(row["target_class_id"]),
        target_class_name=str(row["target_class_name"]),
        detection_confidence=float(row["detection_confidence"]),
        classification_confidence=float(row["classification_confidence"]),
        target_bbox=box_from_json(row["target_bbox_json"]),
        config=config,
        created_at=datetime.fromisoformat(str(row["created_at"])),
        before_scan_id=(str(row["before_scan_id"]) if row["before_scan_id"] else None),
        after_scan_id=(str(row["after_scan_id"]) if row["after_scan_id"] else None),
        local_target_bbox=box_from_json(row["local_bbox_json"]),
        selected_u=float(row["selected_u"]) if row["selected_u"] is not None else None,
        selected_v=float(row["selected_v"]) if row["selected_v"] is not None else None,
        physical_x=float(row["physical_x"]) if row["physical_x"] is not None else None,
        physical_y=float(row["physical_y"]) if row["physical_y"] is not None else None,
        points=points,
        candidate_voltage_v=(
            float(row["candidate_voltage_v"])
            if row["candidate_voltage_v"] is not None else None
        ),
        candidate_score=(
            float(row["candidate_score"]) if row["candidate_score"] is not None else None
        ),
        candidate_review=CandidateReview(str(row["candidate_review"])),
        reviewed_voltage_v=(
            float(row["reviewed_voltage_v"])
            if row["reviewed_voltage_v"] is not None else None
        ),
        status=IVSweepStatus(str(row["status"])),
        error=str(row["error"]) if row["error"] is not None else None,
        comparison=comparison,
        initial_z_feedback=measurement.get("initial_z_feedback"),
        acquisition_method=measurement.get("acquisition_method", "manual_step"),
        diagnostic_path=measurement.get("diagnostic_path"),
        native_parameters=tuple(measurement.get("native_parameters", ())),
        native_settings=measurement.get("native_settings"),
        bias_feedback_readback_match=bool(measurement.get("bias_feedback_readback_match", False)),
        bias_point_reference=measurement.get("bias_point_reference"),
        position_index=measurement.get("position_index"),
        live_points=tuple(_point_from_values(point) for point in measurement.get("live_points", ())),
        iv_status=measurement.get("iv_status"),
        stop_reason=measurement.get("stop_reason"),
        start_attempted=measurement.get("start_attempted"),
        tip_xy_readback_m=measurement.get("tip_xy_readback_m"),
        stage_workpoints=measurement.get("stage_workpoints"),
        grid_context=measurement.get("grid_context"),
        fifth_scan_id=measurement.get("fifth_scan_id"),
        sixth_scan_id=measurement.get("sixth_scan_id"),
        post_scan_attempts=tuple(measurement.get("post_scan_attempts", ())),
        reviewed_at=(datetime.fromisoformat(measurement["reviewed_at"])
                     if measurement.get("reviewed_at") is not None else None),
        human_result=(
            ResultOutcome(str(row["human_result"]))
            if row["human_result"] is not None else None
        ),
    )


def _point_values(point: IVPoint) -> dict:
    return {"voltage_v": point.voltage_v, "samples_a": list(point.samples_a),
            "confirmation_samples_a": list(point.confirmation_samples_a),
            "jump_score": point.jump_score, "candidate": point.candidate,
            "created_at": point.created_at.isoformat()}


def _point_from_values(value: dict) -> IVPoint:
    return IVPoint(
        voltage_v=float(value["voltage_v"]), samples_a=tuple(float(item) for item in value["samples_a"]),
        confirmation_samples_a=tuple(float(item) for item in value.get("confirmation_samples_a", ())),
        jump_score=float(value["jump_score"]) if value.get("jump_score") is not None else None,
        candidate=bool(value.get("candidate", False)),
        created_at=datetime.fromisoformat(value["created_at"]),
    )


def _comparison_evidence_values(
    comparison: ComparisonResult | None,
) -> dict:
    if comparison is None:
        return {}
    return {
        "target_detected": comparison.target_detected,
        "before_class": comparison.before_class,
        "before_confidence": comparison.before_confidence,
        "after_class": comparison.after_class,
        "after_confidence": comparison.after_confidence,
        "dino_similarity": comparison.dino_similarity,
        "current_jump_detected": comparison.current_jump_detected,
        "current_jump_voltage_v": comparison.current_jump_voltage_v,
        "reason": comparison.reason,
        "change_regions": [asdict(box) for box in comparison.change_regions],
        "alignment_dx_px": comparison.alignment_dx_px,
        "alignment_dy_px": comparison.alignment_dy_px,
        "alignment_confidence": comparison.alignment_confidence,
        "target_change_fraction": comparison.target_change_fraction,
        "other_change_fraction": comparison.other_change_fraction,
        "alignment_matrix": comparison.alignment_matrix,
        "registration_method": comparison.registration_method,
        "comparison_method": comparison.comparison_method,
        "difference_threshold": comparison.difference_threshold,
        "structure_threshold": comparison.structure_threshold,
        "scan_quality": comparison.scan_quality,
        "imaging_conditions": comparison.imaging_conditions,
        "target_change": comparison.target_change,
        "outside_change": comparison.outside_change,
        "target_reason": comparison.target_reason,
        "outside_reason": comparison.outside_reason,
    }


def _comparison_from_storage(outcome_value, evidence: dict) -> ComparisonResult | None:
    # Previous versions duplicated the outcome in the evidence payload. Prefer
    # the dedicated column only when both persisted values agree.
    legacy_outcome = evidence.pop("result", None)
    if outcome_value is not None and legacy_outcome is not None:
        if ImageChangeOutcome(str(outcome_value)) is not ImageChangeOutcome(str(legacy_outcome)):
            raise ValueError("Stored comparison outcomes do not match")
    stored_outcome = outcome_value if outcome_value is not None else legacy_outcome
    if stored_outcome is None:
        if evidence:
            raise ValueError("Stored comparison evidence is missing its outcome")
        return None
    if "target_detected" in evidence:
        target_detected = evidence["target_detected"]
        if (
            "target_present" in evidence
            and target_detected != evidence["target_present"]
        ):
            raise ValueError("Stored target detection evidence conflicts")
    else:
        target_detected = evidence.get("target_present")
    if not isinstance(target_detected, bool):
        raise ValueError("Stored comparison evidence is missing target detection")
    reason = evidence.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Stored comparison evidence is missing its reason")
    return ComparisonResult(
        target_detected=target_detected,
        before_class=evidence.get("before_class"),
        before_confidence=evidence.get("before_confidence"),
        after_class=evidence.get("after_class"),
        after_confidence=evidence.get("after_confidence"),
        dino_similarity=evidence.get("dino_similarity"),
        outcome=ImageChangeOutcome(str(stored_outcome)),
        reason=reason,
        current_jump_detected=evidence.get("current_jump_detected"),
        current_jump_voltage_v=evidence.get("current_jump_voltage_v"),
        change_regions=tuple(BoundingBox(**box) for box in evidence.get("change_regions", ())),
        alignment_dx_px=evidence.get("alignment_dx_px"),
        alignment_dy_px=evidence.get("alignment_dy_px"),
        alignment_confidence=evidence.get("alignment_confidence"),
        target_change_fraction=evidence.get("target_change_fraction"),
        other_change_fraction=evidence.get("other_change_fraction"),
        alignment_matrix=evidence.get("alignment_matrix"),
        registration_method=evidence.get("registration_method"),
        comparison_method=evidence.get("comparison_method"),
        difference_threshold=evidence.get("difference_threshold"),
        structure_threshold=evidence.get("structure_threshold"),
        scan_quality=evidence.get("scan_quality"),
        imaging_conditions=evidence.get("imaging_conditions"),
        target_change=evidence.get("target_change"),
        outside_change=evidence.get("outside_change"),
        target_reason=evidence.get("target_reason"),
        outside_reason=evidence.get("outside_reason"),
    )
