from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import math
from statistics import fmean, stdev
from typing import ClassVar
from uuid import uuid4

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.bias_spectroscopy import NativeIVConfig
from sitetune_stm.domain.experiment import ComparisonResult, ImageChangeOutcome, PixelPoint, ResultOutcome
from sitetune_stm.domain.molecule import Molecule
from sitetune_stm.domain.scan import Scan
from sitetune_stm.domain.values import (
    AMPERES_TO_PICOAMPERES,
    finite_float,
    integer_at_least,
)


class IVSweepStatus(str, Enum):
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


class CandidateReview(str, Enum):
    PENDING = "pending"
    INCLUDED = "included"
    EXCLUDED = "excluded"


@dataclass(frozen=True)
class IVSweepConfig:
    VOLTAGE_RANGE: ClassVar[tuple[float, float]] = (-100.0, 100.0)
    STEP_RANGE: ClassVar[tuple[float, float]] = (0.0001, 100.0)
    DWELL_RANGE_MS: ClassVar[tuple[float, float]] = (0.0, 60_000.0)
    SAMPLES_RANGE: ClassVar[tuple[int, int]] = (2, 1000)

    v_min: float = 0.5
    v_max: float = 3.0
    step: float = 0.1
    dwell_ms: float = 100.0
    samples_per_point: int = 5
    stop_on_jump: bool = True
    jump_min_relative: float = 0.0  # Historical metadata only, unused by the current detector.
    jump_min_start_relative: float = 0.10

    def __post_init__(self) -> None:
        for name in ("v_min", "v_max", "step", "dwell_ms"):
            object.__setattr__(self, name, finite_float(getattr(self, name), name))
        if not isinstance(self.stop_on_jump, bool):
            raise ValueError("stop_on_jump must be a boolean")
        relative = finite_float(self.jump_min_relative, "jump_min_relative")
        if not 0 <= relative <= 1:
            raise ValueError("Minimum jump must be between 0 and 100%")
        object.__setattr__(self, "jump_min_relative", relative)
        start_relative = finite_float(self.jump_min_start_relative, "jump_min_start_relative")
        if not 0 <= start_relative <= 1:
            raise ValueError("Stop threshold must be between 0 and 100%")
        object.__setattr__(self, "jump_min_start_relative", start_relative)
        voltage_min, voltage_max = self.VOLTAGE_RANGE
        if not voltage_min <= self.v_min <= voltage_max:
            raise ValueError("v_min must be within the supported voltage range")
        if not voltage_min <= self.v_max <= voltage_max:
            raise ValueError("v_max must be within the supported voltage range")
        if self.v_min >= self.v_max:
            raise ValueError("V_min must be less than V_max")
        step_min, step_max = self.STEP_RANGE
        if not step_min <= self.step <= step_max:
            raise ValueError(
                f"I–V step must be between {step_min:g} and {step_max:g} V"
            )
        dwell_min, dwell_max = self.DWELL_RANGE_MS
        if not dwell_min <= self.dwell_ms <= dwell_max:
            raise ValueError(
                f"Dwell time must be between {dwell_min:g} and {dwell_max:g} ms"
            )
        sample_min, sample_max = self.SAMPLES_RANGE
        object.__setattr__(
            self,
            "samples_per_point",
            integer_at_least(
                self.samples_per_point, "samples_per_point", sample_min
            ),
        )
        if self.samples_per_point > sample_max:
            raise ValueError(f"samples_per_point must be at most {sample_max}")
        intervals = (self.v_max - self.v_min) / self.step
        if not math.isclose(intervals, round(intervals), rel_tol=1e-7, abs_tol=1e-7):
            raise ValueError("The I–V range must be divisible by the selected step")
        if round(intervals) > 10000:
            raise ValueError("I–V sweep is limited to 10001 voltage points")

    @property
    def voltages(self) -> tuple[float, ...]:
        count = round((self.v_max - self.v_min) / self.step)
        return tuple(self.v_min + self.step * index for index in range(count + 1))


@dataclass(frozen=True)
class IVPoint:
    voltage_v: float
    samples_a: tuple[float, ...]
    confirmation_samples_a: tuple[float, ...] = ()
    mean_current_a: float = field(init=False)
    std_current_a: float = field(init=False)
    jump_score: float | None = None
    candidate: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def mean_current_pa(self) -> float:
        return self.mean_current_a * AMPERES_TO_PICOAMPERES

    def __post_init__(self) -> None:
        object.__setattr__(self, "voltage_v", finite_float(self.voltage_v, "Voltage"))
        samples = tuple(finite_float(value, "Current sample") for value in self.samples_a)
        confirmation_samples = tuple(
            finite_float(value, "Confirmation sample")
            for value in self.confirmation_samples_a
        )
        if len(samples) < 1:
            raise ValueError("Each I–V point requires at least one current sample")
        if confirmation_samples and len(confirmation_samples) < 2:
            raise ValueError("Jump confirmation requires at least two current samples")
        values = (*samples, *confirmation_samples)
        object.__setattr__(self, "samples_a", samples)
        object.__setattr__(self, "confirmation_samples_a", confirmation_samples)
        object.__setattr__(self, "mean_current_a", fmean(values))
        # A native integrated datum is one sample. Its spread is unavailable;
        # consumers must check sample count before presenting an uncertainty.
        object.__setattr__(self, "std_current_a", stdev(values) if len(values) > 1 else 0.0)
        if self.jump_score is not None:
            score = finite_float(self.jump_score, "Jump score")
            if score < 0:
                raise ValueError("Jump score must be non-negative and finite")
            object.__setattr__(self, "jump_score", score)
        if not isinstance(self.candidate, bool):
            raise ValueError("candidate must be a boolean")


@dataclass(frozen=True)
class IVSweepRecord:
    batch_id: str
    target_order: int
    coarse_scan_id: str
    target_index: int
    target_class_id: str
    target_class_name: str
    detection_confidence: float
    classification_confidence: float
    target_bbox: BoundingBox
    config: IVSweepConfig | NativeIVConfig | None
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    before_scan_id: str | None = None
    after_scan_id: str | None = None
    local_target_bbox: BoundingBox | None = None  # Legacy name: target box in the before frame.
    selected_u: float | None = None
    selected_v: float | None = None
    physical_x: float | None = None
    physical_y: float | None = None
    points: tuple[IVPoint, ...] = ()
    candidate_voltage_v: float | None = None
    candidate_score: float | None = None
    candidate_review: CandidateReview = CandidateReview.PENDING
    reviewed_voltage_v: float | None = None
    status: IVSweepStatus = IVSweepStatus.RUNNING
    error: str | None = None
    comparison: ComparisonResult | None = None
    human_result: ResultOutcome | None = None
    initial_z_feedback: bool | None = None
    acquisition_method: str = "manual_step"
    diagnostic_path: str | None = None
    native_parameters: tuple[float | None, ...] = ()
    native_settings: dict | None = None
    bias_feedback_readback_match: bool = False
    bias_point_reference: dict | None = None
    position_index: int | None = None
    live_points: tuple[IVPoint, ...] = ()
    iv_status: IVSweepStatus | None = None
    stop_reason: str | None = None
    start_attempted: bool | None = None
    tip_xy_readback_m: tuple[float, float] | None = None
    stage_workpoints: dict | None = None
    grid_context: dict | None = None
    fifth_scan_id: str | None = None
    sixth_scan_id: str | None = None
    post_scan_attempts: tuple[dict, ...] = ()
    reviewed_at: datetime | None = None

    @property
    def height_warning(self) -> str:
        # A stopped sweep can return to its initial *feedback-off* state.
        # Only the separate height restoration verifies that feedback is back on.
        preparation = (self.stage_workpoints or {}).get("iv_preparation") or {}
        if preparation.get("tip_lift") is not None and not preparation.get("restoration"):
            return "Z feedback and tip lift unverified. Check Nanonis before continuing."
        return ""

    @property
    def review_reasons(self) -> tuple[str, ...]:
        """Keep acquisition completion separate from evidence needing a person."""
        if self.status is IVSweepStatus.FAILED:
            return (self.error or "Measurement failed. Check the instrument and saved data.",)
        if self.status is not IVSweepStatus.COMPLETE:
            return ()
        comparison = self.comparison
        if comparison is None:
            return ("Missing before/after assessment",)
        reasons = []
        for label, state, reason in (
            ("Target", comparison.target_change, comparison.target_reason),
            ("Outside target", comparison.outside_change, comparison.outside_reason),
        ):
            if state is ImageChangeOutcome.UNCERTAIN:
                reasons.append(f"{label} uncertain" + (f" · {reason}" if reason else ""))
        if (comparison.target_change is None or comparison.outside_change is None
                ) and comparison.outcome is ImageChangeOutcome.UNCERTAIN and not reasons:
            reasons.append(comparison.reason or "Insufficient image evidence")
        if comparison.outside_change is ImageChangeOutcome.CHANGED:
            reasons.append("Other molecules changed" + (f" · {comparison.outside_reason}" if comparison.outside_reason else ""))
        elif comparison.outside_change is None and comparison.legacy_location in (
            ResultOutcome.OTHER_CHANGED, ResultOutcome.BOTH_CHANGED
        ):
            reasons.append("Other molecules changed")
        quality = comparison.scan_quality or {}
        if quality.get("before_requires_rescan") is True:
            reasons.append("Bad lines in the pre-scan cannot be recovered by rescanning")
        if quality.get("after_requires_rescan") is True:
            reasons.append("Bad lines persist after rescanning")
        if quality.get("retry_post_scan") is True and not reasons:
            reasons.append(comparison.reason or "Image or comparison error persists after rescanning")
        return tuple(dict.fromkeys(reasons))

    @property
    def needs_review(self) -> bool:
        reviewed = self.reviewed_at is not None or (
            self.status is IVSweepStatus.COMPLETE and self.human_result is not None
        )
        return bool(self.review_reasons) and not reviewed

    @property
    def review_status_label(self) -> str:
        if self.needs_review:
            return "Needs review"
        if self.reviewed_at is not None or self.human_result is not None:
            return "Reviewed"
        return "No review needed" if self.status is IVSweepStatus.COMPLETE else "Incomplete"

    def __post_init__(self) -> None:
        if self.reviewed_at is not None and (
            not isinstance(self.reviewed_at, datetime) or self.reviewed_at.tzinfo is None
            or self.reviewed_at.utcoffset() is None
        ):
            raise ValueError("reviewed_at must be a timezone-aware datetime")
        if self.position_index is not None:
            object.__setattr__(self, "position_index", integer_at_least(self.position_index, "position_index", 0))
        object.__setattr__(self, "live_points", tuple(self.live_points))
        if any(not isinstance(point, IVPoint) for point in self.live_points):
            raise ValueError("live_points must contain IVPoint records")
        if self.iv_status is not None:
            object.__setattr__(self, "iv_status", IVSweepStatus(self.iv_status))
        if self.start_attempted is not None and not isinstance(self.start_attempted, bool):
            raise ValueError("start_attempted must be a boolean or None")
        if self.tip_xy_readback_m is not None:
            if len(self.tip_xy_readback_m) != 2:
                raise ValueError("tip_xy_readback_m requires X and Y")
            object.__setattr__(self, "tip_xy_readback_m", tuple(
                finite_float(value, "tip readback") for value in self.tip_xy_readback_m))
        if self.initial_z_feedback is not None and not isinstance(self.initial_z_feedback, bool):
            raise ValueError("initial_z_feedback must be a boolean when recorded")
        for name in (
            "id", "batch_id", "coarse_scan_id", "target_class_id", "target_class_name"
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} is required")
        for name in ("before_scan_id", "after_scan_id", "fifth_scan_id", "sixth_scan_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when provided")
        attempts = tuple(self.post_scan_attempts)
        if any(not isinstance(attempt, dict) or not isinstance(attempt.get("scan_id"), str)
               or not attempt["scan_id"].strip() for attempt in attempts):
            raise ValueError("Post-scan attempts must reference completed scans")
        ids = [attempt["scan_id"] for attempt in attempts]
        if ids and (len(set(ids)) != len(ids) or ids[-1] != self.after_scan_id):
            raise ValueError("Post-scan attempts must end with the current after scan")
        object.__setattr__(self, "post_scan_attempts", attempts)
        object.__setattr__(
            self, "target_order", integer_at_least(self.target_order, "target_order", 0)
        )
        object.__setattr__(
            self, "target_index", integer_at_least(self.target_index, "target_index", 0)
        )
        for name in ("detection_confidence", "classification_confidence"):
            score = finite_float(getattr(self, name), name)
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
            object.__setattr__(self, name, score)
        if not isinstance(self.target_bbox, BoundingBox):
            raise ValueError("target_bbox must be a BoundingBox")
        if self.local_target_bbox is not None and not isinstance(
            self.local_target_bbox, BoundingBox
        ):
            raise ValueError("local_target_bbox must be a BoundingBox when provided")
        source_image_only = (self.config is None and self.acquisition_method == "ppt_replay"
                             and not self.points and not self.live_points)
        if not source_image_only and not isinstance(self.config, (IVSweepConfig, NativeIVConfig)):
            raise ValueError("config must be IVSweepConfig or NativeIVConfig")
        object.__setattr__(self, "points", tuple(self.points))
        if any(not isinstance(point, IVPoint) for point in self.points):
            raise ValueError("points must contain only IVPoint records")
        for name in ("selected_u", "selected_v", "physical_x", "physical_y"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, finite_float(value, name))
        if (self.selected_u is None) != (self.selected_v is None):
            raise ValueError("selected_u and selected_v must be provided together")
        if (self.physical_x is None) != (self.physical_y is None):
            raise ValueError("physical_x and physical_y must be provided together")
        for name in ("candidate_voltage_v", "reviewed_voltage_v"):
            value = getattr(self, name)
            if value is not None:
                voltage = finite_float(value, name)
                if self.config is None or not self.config.v_min <= voltage <= self.config.v_max:
                    raise ValueError(f"{name} must be within the configured I–V range")
                object.__setattr__(self, name, voltage)
        if self.candidate_score is not None:
            score = finite_float(self.candidate_score, "candidate_score")
            if score < 0:
                raise ValueError("candidate_score must be non-negative")
            object.__setattr__(self, "candidate_score", score)
        try:
            object.__setattr__(
                self, "candidate_review", CandidateReview(self.candidate_review)
            )
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid candidate review status") from error
        try:
            object.__setattr__(self, "status", IVSweepStatus(self.status))
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid I–V record status") from error
        if self.comparison is not None and not isinstance(
            self.comparison, ComparisonResult
        ):
            raise ValueError("comparison must be a ComparisonResult when provided")
        for name in ("human_result",):
            value = getattr(self, name)
            if value is not None:
                try:
                    object.__setattr__(self, name, ResultOutcome(value))
                except (TypeError, ValueError) as error:
                    raise ValueError("Invalid human result") from error
        if self.status is IVSweepStatus.COMPLETE and (
            not self.before_scan_id or not self.after_scan_id
        ):
            raise ValueError("A completed I–V record requires before and after scans")


@dataclass(frozen=True)
class PreparedIVTarget:
    index: int

    molecule: Molecule
    rejected_candidates: tuple[dict, ...] = ()
    map_placement: tuple[PixelPoint, dict] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "index", integer_at_least(self.index, "index", 0))
        if not isinstance(self.molecule, Molecule):
            raise ValueError("Prepared target must contain a Molecule")


@dataclass(frozen=True)
class PreparedIVBatch:
    coarse_scan: Scan
    target_class: str
    targets: tuple[PreparedIVTarget, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", tuple(self.targets))
        if not isinstance(self.coarse_scan, Scan):
            raise ValueError("A prepared batch requires its coarse scan")
        if not isinstance(self.target_class, str) or not self.target_class.strip():
            raise ValueError("Target class is required")
        if any(not isinstance(target, PreparedIVTarget) for target in self.targets):
            raise ValueError("targets must contain only PreparedIVTarget records")
        if len(self.targets) > 1:
            raise ValueError("Only one target may be manipulated per 7 × 7 nm field")
        indices = tuple(target.index for target in self.targets)
        if len(indices) != len(set(indices)):
            raise ValueError("Prepared target indexes must be unique")


@dataclass(frozen=True)
class IVBatchResult:
    batch_id: str
    records: tuple[IVSweepRecord, ...]
    cancelled: bool = False
    grid_cells: tuple[dict, ...] = ()

    @property
    def pause_reason(self) -> str:
        comparison = self.records[-1].comparison if self.records else None
        return (comparison.scan_quality or {}).get("pause_reason", "") if comparison else ""

    @property
    def review_required(self) -> bool:
        return any(record.needs_review for record in self.records)

    def __post_init__(self) -> None:
        if not isinstance(self.batch_id, str) or not self.batch_id.strip():
            raise ValueError("Batch result requires a batch_id")
        object.__setattr__(self, "records", tuple(self.records))
        if any(not isinstance(record, IVSweepRecord) for record in self.records):
            raise ValueError("records must contain only IVSweepRecord values")
        if not isinstance(self.cancelled, bool):
            raise ValueError("cancelled must be a boolean")
