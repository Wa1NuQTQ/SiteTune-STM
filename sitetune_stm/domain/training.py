from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from sitetune_stm.domain.model import ModelRecord, ModelState
from sitetune_stm.domain.values import finite_float, integer_at_least


@dataclass(frozen=True)
class TrainingStatus:
    state: ModelState
    active_model: ModelRecord | None
    latest_attempt: ModelRecord | None

    def __post_init__(self) -> None:
        if not isinstance(self.state, ModelState):
            raise ValueError("Training status requires a valid model state")
        if self.active_model is not None and not isinstance(
            self.active_model, ModelRecord
        ):
            raise ValueError("Active model must be a model record")
        if self.active_model is not None and self.active_model.state is not ModelState.READY:
            raise ValueError("Only a ready model can be active")
        if self.latest_attempt is not None and not isinstance(
            self.latest_attempt, ModelRecord
        ):
            raise ValueError("Latest training attempt must be a model record")
        if (self.state is ModelState.READY) != (self.active_model is not None):
            raise ValueError("Ready status and active model must agree")
        if (self.state is ModelState.NO_MODEL) != (self.latest_attempt is None):
            raise ValueError("No-model status and latest attempt must agree")


@dataclass(frozen=True)
class TrainingConfig:
    YOLO_EPOCHS_RANGE: ClassVar[tuple[int, int]] = (1, 1000)
    YOLO_IMAGE_SIZE_RANGE: ClassVar[tuple[int, int]] = (64, 2048)
    YOLO_BATCH_SIZE_RANGE: ClassVar[tuple[int, int]] = (1, 256)
    DINO_EPOCHS_RANGE: ClassVar[tuple[int, int]] = (1, 2000)
    DINO_LEARNING_RATE_RANGE: ClassVar[tuple[float, float]] = (1e-6, 1.0)

    yolo_epochs: int = 200
    yolo_image_size: int = 640
    yolo_batch_size: int = 2
    dino_epochs: int = 200
    dino_learning_rate: float = 1e-3

    def __post_init__(self) -> None:
        for name, bounds in (
            ("yolo_epochs", self.YOLO_EPOCHS_RANGE),
            ("yolo_image_size", self.YOLO_IMAGE_SIZE_RANGE),
            ("yolo_batch_size", self.YOLO_BATCH_SIZE_RANGE),
            ("dino_epochs", self.DINO_EPOCHS_RANGE),
        ):
            value = integer_at_least(getattr(self, name), name, bounds[0])
            if value > bounds[1]:
                raise ValueError(f"{name} must be at most {bounds[1]}")
            object.__setattr__(self, name, value)

        learning_rate = finite_float(
            self.dino_learning_rate, "dino_learning_rate"
        )
        minimum, maximum = self.DINO_LEARNING_RATE_RANGE
        if not minimum <= learning_rate <= maximum:
            raise ValueError(
                f"dino_learning_rate must be between {minimum:g} and {maximum:g}"
            )
        object.__setattr__(self, "dino_learning_rate", learning_rate)
