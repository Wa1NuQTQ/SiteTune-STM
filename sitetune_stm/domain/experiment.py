from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import ClassVar

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.molecule import Molecule
from sitetune_stm.domain.scan import Scan
from sitetune_stm.domain.scan import ScanConfig
from sitetune_stm.domain.values import METRES_TO_NANOMETRES, finite_float

MOLECULE_CLASS_METHOD = "molecule-class-pair-v3"


@dataclass(frozen=True)
class ConfirmedScanConfig:
    """A ScanConfig snapshot explicitly confirmed by the operator."""

    config: ScanConfig
    confirmed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class ExperimentState(Enum):
    IDLE = "idle"
    PREPARING_IV = "preparing_iv"
    PREPARED = "prepared"
    SCANNING = "scanning"
    MOVING = "moving"
    SWEEPING_IV = "sweeping_iv"
    RESCANNING = "rescanning"
    REVIEW_REQUIRED = "review_required"
    DONE = "done"
    CANCELLED = "cancelled"
    ERROR = "error"


class ExperimentCancelled(Exception):
    """Cooperative stop requested by the operator between safe checkpoints."""


class ExperimentStage(Enum):
    WIDE_SCAN = "wide_scan"
    WIDE_RECOGNITION = "wide_recognition"
    POINT = "point"
    MOVEMENT = "movement"
    IV_SWEEP = "iv_sweep"
    RESCAN = "rescan"
    RESULT = "result"


@dataclass(frozen=True)
class ExperimentProgress:
    stage: ExperimentStage
    detail: str = ""


@dataclass(frozen=True)
class PixelPoint:
    u: float
    v: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "u", finite_float(self.u, "Pixel u"))
        object.__setattr__(self, "v", finite_float(self.v, "Pixel v"))


@dataclass(frozen=True)
class PhysicalPoint:
    x: float
    y: float

    NANOMETRES_PER_METRE: ClassVar[float] = METRES_TO_NANOMETRES

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", finite_float(self.x, "Physical x"))
        object.__setattr__(self, "y", finite_float(self.y, "Physical y"))

    @classmethod
    def from_nanometres(cls, x: float, y: float) -> PhysicalPoint:
        return cls(
            finite_float(x, "Physical x in nm") / cls.NANOMETRES_PER_METRE,
            finite_float(y, "Physical y in nm") / cls.NANOMETRES_PER_METRE,
        )

    @property
    def x_nm(self) -> float:
        return self.x * self.NANOMETRES_PER_METRE

    @property
    def y_nm(self) -> float:
        return self.y * self.NANOMETRES_PER_METRE


@dataclass(frozen=True)
class PendingTargetMeasurement:
    before_scan: Scan
    target: Molecule
    selected_point: PixelPoint
    physical_point: PhysicalPoint
    # Target box in the before frame. Legacy field name also reads old local scans.
    local_target_bbox: BoundingBox | None = None
    point_placement: dict | None = None


class ResultOutcome(str, Enum):
    """Operator review of image changes; retain legacy unlocalized results."""

    TARGET_CHANGED = "TargetChanged"
    OTHER_CHANGED = "OtherChanged"
    BOTH_CHANGED = "BothChanged"

    CHANGED = "Changed"
    UNCHANGED = "Unchanged"
    UNCERTAIN = "Uncertain"

    @property
    def label(self) -> str:
        return {
            self.TARGET_CHANGED: "Target only",
            self.OTHER_CHANGED: "Outside only",
            self.BOTH_CHANGED: "Target and surroundings",
            self.CHANGED: "Change without localization",
            self.UNCHANGED: "No change",
            self.UNCERTAIN: "Uncertain",
        }[self]

    @property
    def loss_label(self) -> str:
        return {
            self.TARGET_CHANGED: "Target loss only", self.OTHER_CHANGED: "Other loss only",
            self.BOTH_CHANGED: "Both lost", self.UNCHANGED: "No loss",
            self.CHANGED: "Unlocalized loss", self.UNCERTAIN: "Loss uncertain",
        }[self]


class ImageChangeOutcome(str, Enum):
    """Image evidence only; values preserve compatibility with stored records."""

    CHANGED = "Changed"
    UNCHANGED = "Unchanged"
    UNCERTAIN = "Uncertain"

    @property
    def label(self) -> str:
        return {
            self.CHANGED: "Appearance changed",
            self.UNCHANGED: "Appearance stable",
            self.UNCERTAIN: "Inconclusive image",
        }[self]


_MOLECULE_APPEARANCE = {
    "outside_common_field": "Outside shared field",
    "class_changed": "Class changed",
    "class_retained": "Same class",
    "preserved": "Appearance preserved",
    "partial_loss": "Partial loss",
    "whole_loss": "Complete loss",
    "morphology_changed": "Appearance changed · Loss unconfirmed",
    "possible_missed_detection": "Possible missed detection",
    "unresolved": "Insufficient evidence",
}


def molecule_pair_label(pair: dict) -> str:
    match = {"excluded": "Excluded", "matched": "Matched", "unmatched": "Unmatched", "ambiguous": "Ambiguous match"}
    return (f"{match.get(pair.get('match_state'), 'Match uncertain')} · "
            f"{_MOLECULE_APPEARANCE.get(pair.get('appearance'), 'Insufficient evidence')}")


def molecule_pair_description(pair: dict, target: int | None) -> str:
    before, after = pair["before"], pair.get("after")
    source = f"Before {before + 1}" + (" (target)" if before == target else "")
    if after is not None:
        source += f" → After {after + 1}"
    text, reason = molecule_pair_label(pair), pair.get("reason")
    before_category, after_category = pair.get("before_category"), pair.get("after_category")
    if (before_category is not None and after_category is not None
            and (before_category != after_category or pair.get("appearance") == "class_retained")):
        text += f" · Class {before_category} → {after_category}"
    return f"{source} · {text}" + (f" · {reason}" if reason and reason not in text else "")


@dataclass(frozen=True)
class ComparisonResult:
    """Evidence used to judge the target state after an I–V sweep.

    ``target_detected`` records the detector output, not proof of physical
    presence or disappearance. A missing detection therefore remains uncertain.
    """

    target_detected: bool
    before_class: str | None
    before_confidence: float | None
    after_class: str | None
    after_confidence: float | None
    dino_similarity: float | None
    outcome: ImageChangeOutcome
    reason: str
    current_jump_detected: bool | None = None
    current_jump_voltage_v: float | None = None
    change_regions: tuple[BoundingBox, ...] = ()
    alignment_dx_px: float | None = None
    alignment_dy_px: float | None = None
    alignment_confidence: float | None = None
    target_change_fraction: float | None = None
    other_change_fraction: float | None = None
    # Before -> after image coordinates, never a hardware motion transform.
    alignment_matrix: tuple[tuple[float, ...], ...] | None = None
    registration_method: str | None = None
    comparison_method: str | None = None
    difference_threshold: float | None = None
    structure_threshold: float | None = None
    scan_quality: dict | None = None
    imaging_conditions: dict | None = None
    target_change: ImageChangeOutcome | None = None
    outside_change: ImageChangeOutcome | None = None
    target_reason: str | None = None
    outside_reason: str | None = None

    @property
    def molecule_loss_mode(self) -> bool:
        return (self.comparison_method or "").startswith("molecule-loss-")

    @property
    def classification_mode(self) -> bool:
        return self.comparison_method in ("molecule-class-pair-v1", "molecule-class-pair-v2", MOLECULE_CLASS_METHOD)

    @property
    def molecule_mode(self) -> bool:
        return self.molecule_loss_mode or self.classification_mode

    @property
    def paired_molecule_mode(self) -> bool:
        return self.classification_mode or (self.comparison_method or "").startswith("molecule-loss-paired-")

    def review_label(self, outcome: ResultOutcome) -> str:
        if self.classification_mode:
            return {ResultOutcome.TARGET_CHANGED: "Target only", ResultOutcome.OTHER_CHANGED: "Others only",
                    ResultOutcome.BOTH_CHANGED: "Both", ResultOutcome.UNCHANGED: "Neither",
                    ResultOutcome.CHANGED: "Class change", ResultOutcome.UNCERTAIN: "Uncertain"}[outcome]
        return outcome.loss_label if self.paired_molecule_mode else outcome.label

    @property
    def molecule_pair_details(self) -> str:
        if not self.paired_molecule_mode:
            return ""
        report = (self.scan_quality or {}).get("molecules", {})
        lines = [molecule_pair_description(p, report.get("target_before")) for p in report.get("pairs", ())]
        if extra := report.get("unassigned_after"):
            lines.append("Unmatched after · " + ", ".join(str(i + 1) for i in extra))
        return "\n".join(lines)

    @property
    def legacy_location(self) -> ResultOutcome | None:
        """Only early archives encoded the affected region in localized prose."""
        if self.outcome is ImageChangeOutcome.CHANGED:
            for prefixes, location in (
                (("Target changed", "目标区域变化"), ResultOutcome.TARGET_CHANGED),
                (("Outside target changed", "目标外区域变化"), ResultOutcome.OTHER_CHANGED),
                (("Target and surroundings changed", "目标及周围区域变化"), ResultOutcome.BOTH_CHANGED),
            ):
                if self.reason.startswith(prefixes):
                    return location
        return None

    @property
    def regional_summary(self) -> str | None:
        if self.target_change is None or self.outside_change is None:
            return None
        if self.paired_molecule_mode:
            report = (self.scan_quality or {}).get("molecules", {})
            pairs = report.get("pairs", ())
            target = next((p for p in pairs if p["before"] == report.get("target_before")), None)
            if self.classification_mode:
                states = {ImageChangeOutcome.CHANGED: "Class changed", ImageChangeOutcome.UNCHANGED: "Class unchanged",
                          ImageChangeOutcome.UNCERTAIN: "Uncertain"}
                if "field_outcome" in report and target is None:
                    scope = {"molecule-class-pair-v2": "Fully visible molecules",
                             MOLECULE_CLASS_METHOD: "Comparable molecules"}.get(self.comparison_method, "Entire field")
                    return f"{scope} (no target)  —  {states[self.outcome]}"
                result = states[self.target_change]
                if (self.target_change is not ImageChangeOutcome.UNCERTAIN and target
                        and target.get("before_category") and target.get("after_category")):
                    result += f" ({target['before_category']} → {target['after_category']})"
                elif self.target_change is ImageChangeOutcome.UNCERTAIN and self.target_reason:
                    result += f" · {self.target_reason}"
                outside = states[self.outside_change]
                if self.outside_change is ImageChangeOutcome.UNCERTAIN and self.outside_reason:
                    outside += f" · {self.outside_reason}"
                label = {"molecule-class-pair-v2": "Other fully visible molecules",
                         MOLECULE_CLASS_METHOD: "Other comparable molecules"}.get(self.comparison_method, "Other molecules")
                return f"Target molecule  —  {result}\n{label}  —  {outside}"
            if target is None and "field_outcome" in report:
                counts = Counter(_MOLECULE_APPEARANCE.get(p.get("appearance"), "Insufficient evidence") for p in pairs)
                details = ", ".join(f"{label} {count}" for label, count in counts.items())
                return "Entire field (no target)  —  " + (details or self.reason)
            if target is not None:
                counts = Counter(_MOLECULE_APPEARANCE.get(p.get("appearance"), "Insufficient evidence")
                                 for p in pairs if p is not target)
                details = [f"{label} {count}" for label, count in counts.items()]
                if extra := report.get("unassigned_after"):
                    details.append(f"{len(extra)} unmatched after")
                conclusion = {ImageChangeOutcome.CHANGED: "Loss observed", ImageChangeOutcome.UNCHANGED: "No loss observed",
                              ImageChangeOutcome.UNCERTAIN: "Loss uncertain"}[self.outside_change]
                outside = ", ".join(details) or self.outside_reason
                label = molecule_pair_label(target)
                if target.get("appearance") in ("partial_loss", "morphology_changed"):
                    relation = (report.get("site_relation") or {}).get("relation")
                    side = {"selected_end": "Change at bias end", "other_end": "Change at opposite end",
                            "unassigned": "End uncertain"}.get(relation)
                    if side:
                        label += f" · {side}"
                return (f"Target molecule  —  {label}\nOther molecules  —  {conclusion}"
                        + (f" · {outside}" if outside else ""))
        labels = {ImageChangeOutcome.CHANGED: "Changed", ImageChangeOutcome.UNCHANGED: "No visible change",
                  ImageChangeOutcome.UNCERTAIN: "Uncertain"}
        provisional = (self.scan_quality or {}).get("provisional_changes", {})
        lines = []
        for name, key, state, reason in (("Target", "target", self.target_change, self.target_reason),
                                         ("Outside target", "outside", self.outside_change, self.outside_reason)):
            if self.molecule_loss_mode:
                region = "Target molecule" if key == "target" else "Other molecules"
                status = {ImageChangeOutcome.CHANGED: "Loss observed", ImageChangeOutcome.UNCHANGED: "No loss observed",
                          ImageChangeOutcome.UNCERTAIN: "Uncertain"}[state]
                lines.append(f"{region}  —  {status}" + (f" · {reason}" if reason else ""))
                continue
            label = labels[state]
            if state is ImageChangeOutcome.UNCERTAIN:
                estimate = provisional.get(key)
                if estimate == ImageChangeOutcome.CHANGED:
                    label = "Likely change · Review"
                elif estimate == ImageChangeOutcome.UNCHANGED:
                    label = "No visible change in valid area · Review"
            lines.append(f"{name}  —  {label}" + (f" · {reason}" if reason else ""))
        return "\n".join(lines)

    def __post_init__(self) -> None:
        for name in ("target_change", "outside_change"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, ImageChangeOutcome(value))
        if self.scan_quality is not None and not isinstance(self.scan_quality, dict):
            raise ValueError("scan_quality must be an evidence object")
        if self.imaging_conditions is not None and not isinstance(self.imaging_conditions, dict):
            raise ValueError("imaging_conditions must be an evidence object")
        object.__setattr__(self, "change_regions", tuple(self.change_regions))
        if any(not isinstance(box, BoundingBox) for box in self.change_regions):
            raise ValueError("change_regions must contain bounding boxes")
        for name in ("alignment_dx_px", "alignment_dy_px", "alignment_confidence",
                     "target_change_fraction", "other_change_fraction",
                     "difference_threshold", "structure_threshold"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, finite_float(value, name))
        if self.alignment_matrix is not None:
            matrix = tuple(tuple(finite_float(v, "alignment_matrix") for v in row)
                           for row in self.alignment_matrix)
            if len(matrix) != 2 or any(len(row) != 3 for row in matrix):
                raise ValueError("alignment_matrix must be 2 by 3")
            if abs(matrix[0][0]*matrix[1][1]-matrix[0][1]*matrix[1][0]) < 1e-8:
                raise ValueError("alignment_matrix must be invertible")
            object.__setattr__(self, "alignment_matrix", matrix)
        for name in ("registration_method", "comparison_method"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when provided")
        if not isinstance(self.target_detected, bool):
            raise ValueError("target_detected must be a boolean")
        for name in ("before_class", "after_class"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when provided")
        for name in ("before_confidence", "after_confidence"):
            value = getattr(self, name)
            if value is None:
                continue
            confidence = finite_float(value, name)
            if not 0.0 <= confidence <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
            object.__setattr__(self, name, confidence)
        if self.dino_similarity is not None:
            object.__setattr__(
                self,
                "dino_similarity",
                finite_float(self.dino_similarity, "dino_similarity"),
            )
        if self.current_jump_detected is not None and not isinstance(
            self.current_jump_detected, bool
        ):
            raise ValueError("current_jump_detected must be a boolean when provided")
        if self.current_jump_voltage_v is not None:
            object.__setattr__(
                self,
                "current_jump_voltage_v",
                finite_float(self.current_jump_voltage_v, "current_jump_voltage_v"),
            )
            if self.current_jump_detected is False:
                raise ValueError("A current-jump voltage requires a detected jump")
            object.__setattr__(self, "current_jump_detected", True)
        try:
            object.__setattr__(self, "outcome", ImageChangeOutcome(self.outcome))
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid comparison outcome") from error
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("Comparison reason is required")
        if not self.target_detected and any(
            value is not None
            for value in (
                self.after_class,
                self.after_confidence,
            )
        ):
            raise ValueError("Missing target cannot have after-scan evidence")
