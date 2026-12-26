"""Pixel-coordinate labels for whole-image molecule pose training."""

from dataclasses import dataclass, field
import math

from sitetune_stm.domain.scan import MAP_PIXELS


@dataclass(frozen=True)
class PoseMark:
    x: float
    y: float
    angle_deg: float
    # A manual click preserves the drawn extent; training uses the undirected angle.
    axis_tip: tuple[float, float] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        for key in ("x", "y", "angle_deg"):
            value = float(getattr(self, key))
            if not math.isfinite(value):
                raise ValueError("Invalid molecule label values.")
            object.__setattr__(self, key, value)
        if not (0 <= self.x < MAP_PIXELS and 0 <= self.y < MAP_PIXELS):
            raise ValueError("Keep the molecule center inside the cell.")
        object.__setattr__(self, "angle_deg", self.angle_deg % 180.0)
        if self.axis_tip is not None:
            if not isinstance(self.axis_tip, (list, tuple)) or len(self.axis_tip) != 2:
                raise ValueError("An axis endpoint needs two pixel coordinates.")
            tip_x, tip_y = map(float, self.axis_tip)
            if not (0 <= tip_x < MAP_PIXELS and 0 <= tip_y < MAP_PIXELS):
                raise ValueError("Keep the axis endpoint inside the cell.")
            object.__setattr__(self, "axis_tip", (tip_x, tip_y))


@dataclass(frozen=True)
class PosePrediction(PoseMark):
    score: float


@dataclass(frozen=True)
class PoseWindow:
    """Pixel bounds of an exhaustively annotated region, with exclusive bottom/right."""

    left: int
    top: int
    right: int
    bottom: int

    def __post_init__(self) -> None:
        values = self.left, self.top, self.right, self.bottom
        if (any(type(value) is not int for value in values)
                or not (0 <= self.left < self.right <= MAP_PIXELS
                        and 0 <= self.top < self.bottom <= MAP_PIXELS)):
            raise ValueError("Use a valid rectangular region inside the image.")

    def contains(self, x: float, y: float) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom
