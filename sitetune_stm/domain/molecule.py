from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.values import finite_float


UNKNOWN_CLASS_ID = "__unknown__"
UNKNOWN_CLASS_NAME = "Unknown"


def is_unknown_class(
    class_id: str, class_name: str, explicitly_unknown: bool = False
) -> bool:
    """Return the single canonical unknown-class interpretation."""
    return (
        explicitly_unknown
        or class_id == UNKNOWN_CLASS_ID
        or class_name == UNKNOWN_CLASS_NAME
    )


@dataclass(frozen=True)
class Detection:
    """Detector result normalized to SiteTune-STM image coordinates."""

    bbox: BoundingBox
    confidence: float
    class_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.bbox, BoundingBox):
            raise ValueError("Detection requires a valid bounding box")
        confidence = finite_float(self.confidence, "detection confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Detection confidence must be between 0 and 1")
        object.__setattr__(self, "confidence", confidence)


@dataclass(frozen=True)
class Classification:
    """Domain result of classifying one molecular image region."""

    class_id: str
    class_name: str
    confidence: float
    embedding: np.ndarray
    is_unknown: bool = False

    def __post_init__(self) -> None:
        for name in ("class_id", "class_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Classification {name} is required")
        confidence = finite_float(self.confidence, "classification confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Classification confidence must be between 0 and 1")
        object.__setattr__(self, "confidence", confidence)
        if not isinstance(self.is_unknown, bool):
            raise ValueError("Classification is_unknown must be a boolean")
        object.__setattr__(
            self,
            "is_unknown",
            is_unknown_class(self.class_id, self.class_name, self.is_unknown),
        )
        embedding = np.asarray(self.embedding, dtype=np.float32).reshape(-1)
        if not embedding.size or not np.isfinite(embedding).all():
            raise ValueError("Classification embedding must be non-empty and finite")
        object.__setattr__(self, "embedding", embedding)


@dataclass(frozen=True)
class Molecule:
    bbox: BoundingBox
    detection_confidence: float
    class_id: str
    class_name: str
    classification_confidence: float
    embedding: np.ndarray | None
    is_unknown: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.bbox, BoundingBox):
            raise ValueError("Molecule requires a valid bounding box")
        for name, value in (
            ("detection_confidence", self.detection_confidence),
            ("classification_confidence", self.classification_confidence),
        ):
            value = finite_float(value, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
            object.__setattr__(self, name, value)
        if not isinstance(self.class_id, str) or not self.class_id.strip():
            raise ValueError("Molecule class_id is required")
        if not isinstance(self.class_name, str) or not self.class_name.strip():
            raise ValueError("Molecule class_name is required")
        if not isinstance(self.is_unknown, bool):
            raise ValueError("Molecule is_unknown must be a boolean")
        object.__setattr__(
            self,
            "is_unknown",
            is_unknown_class(self.class_id, self.class_name, self.is_unknown),
        )
        if self.embedding is None:
            return  # A center/axis pose has no DINO descriptor.
        embedding = np.asarray(self.embedding, dtype=np.float32).reshape(-1)
        if not embedding.size or not np.isfinite(embedding).all():
            raise ValueError("Molecule embedding must be non-empty and finite")
        object.__setattr__(self, "embedding", embedding)
