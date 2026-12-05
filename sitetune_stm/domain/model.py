from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import uuid4

from sitetune_stm.domain.values import finite_float


class ModelState(Enum):
    NO_MODEL = "no_model"
    STALE = "stale"
    READY = "ready"
    TRAINING = "training"
    FAILED = "failed"


@dataclass(frozen=True)
class ModelRecord:
    annotation_fingerprint: str
    state: ModelState
    package_path: Path | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not isinstance(self.annotation_fingerprint, str) or not self.annotation_fingerprint.strip():
            raise ValueError("Model annotation fingerprint is required")
        if not isinstance(self.state, ModelState):
            raise ValueError("Model state must be a ModelState")
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Model id is required")
        if not isinstance(self.created_at, datetime):
            raise ValueError("Model created_at must be a datetime")
        if self.package_path is not None and not isinstance(self.package_path, Path):
            raise ValueError("Model package_path must be a Path")
        if not isinstance(self.metrics, dict):
            raise ValueError("Model metrics must be a dictionary")
        metrics = {}
        for name, value in self.metrics.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Model metric names must be non-empty strings")
            try:
                metrics[name] = finite_float(value, f"Model metric {name!r}")
            except ValueError as error:
                raise ValueError(
                    f"Model metric {name!r} must be finite numeric"
                ) from error
        object.__setattr__(self, "metrics", metrics)
