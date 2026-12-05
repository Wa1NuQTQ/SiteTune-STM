from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4

from sitetune_stm.domain.values import finite_float


DEFAULT_CLASS_NAMES = tuple(str(index) for index in range(1, 11))


@dataclass(frozen=True)
class BoundingBox:
    x: float
    y: float
    width: float
    height: float

    def __post_init__(self) -> None:
        for name in ("x", "y", "width", "height"):
            object.__setattr__(self, name, finite_float(getattr(self, name), name))
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Bounding box dimensions must be positive")


@dataclass(frozen=True)
class AnnotationRegion:
    scan_id: str
    bbox: BoundingBox
    completed: bool = False
    id: str = field(default_factory=lambda: uuid4().hex)


def contains_box(region: BoundingBox, box: BoundingBox) -> bool:
    return (region.x <= box.x and region.y <= box.y
            and box.x + box.width <= region.x + region.width
            and box.y + box.height <= region.y + region.height)


def boxes_intersect(a: BoundingBox, b: BoundingBox) -> bool:
    return (min(a.x + a.width, b.x + b.width) > max(a.x, b.x)
            and min(a.y + a.height, b.y + b.height) > max(a.y, b.y))


@dataclass(frozen=True)
class MoleculeClass:
    name: str
    id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Molecule class name is required")
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Molecule class id is required")


@dataclass(frozen=True)
class Annotation:
    scan_id: str
    class_id: str
    bbox: BoundingBox
    source: str = "manual"
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        for name in ("scan_id", "class_id", "id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Annotation {name} is required")
        if not isinstance(self.bbox, BoundingBox):
            raise ValueError("Annotation bbox must be a BoundingBox")
        # Retain the old source tag so existing sessions remain readable.
        if not isinstance(self.source, str) or self.source not in {"manual", "sam3", "yolo"}:
            raise ValueError("Unsupported annotation source")
