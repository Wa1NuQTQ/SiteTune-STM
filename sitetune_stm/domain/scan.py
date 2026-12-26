from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Mapping
from uuid import uuid4

import numpy as np

from sitetune_stm.domain.values import (
    METRES_TO_NANOMETRES,
    finite_float,
    integer_at_least,
)


ANALYSIS_CHANNEL = "Z"
MAP_PIXELS = 512
MAX_SCAN_FRAMES = 5
TIP_PROFILES = ("relaxed", "strict")


@dataclass(frozen=True)
class ScanSettings:
    """Snapshot taken before starting an acquisition or a manipulation queue."""

    tolerance_px: float = 5.
    overview_s: float = 210.
    local_s: float = 105.
    max_frames: int = MAX_SCAN_FRAMES
    tip_profile: str = TIP_PROFILES[0]

    def __post_init__(self):
        if self.tip_profile not in TIP_PROFILES:
            raise ValueError("Select the relaxed or strict double-tip model")
        if finite_float(self.tolerance_px, "Drift limit") < 0:
            raise ValueError("Drift limit must be nonnegative")
        for value in (self.overview_s, self.local_s):
            if finite_float(value, "Frame duration") <= 0:
                raise ValueError("Frame duration must be positive")
        if integer_at_least(self.max_frames, "Frame count", 2) > MAX_SCAN_FRAMES:
            raise ValueError(f"Up to {MAX_SCAN_FRAMES} frames per batch")

    def validate_timeout(self, timeout_ms):
        if max(self.overview_s, self.local_s) * 1000 > timeout_ms:
            raise ValueError(f"Frame duration exceeds the {timeout_ms / 1000:g} s instrument timeout")


class ScanDirection(str, Enum):
    FORWARD = "forward"
    BACKWARD = "backward"


class ScanRole(str, Enum):
    INITIAL = "initial"
    APPLICATION = "application"
    PREPARATION = "preparation"
    # Historical local scans remain readable; new manipulation uses full frames.
    APPLICATION_LOCAL = "application_local"
    POST = "post"


@dataclass(frozen=True)
class ScanConfig:
    """Scan geometry in SI units; center and size values are metres."""

    NANOMETRES_PER_METRE: ClassVar[float] = METRES_TO_NANOMETRES

    center_x: float
    center_y: float
    size_x: float
    size_y: float
    pixels_x: int
    pixels_y: int
    channels: tuple[str, ...]
    direction: ScanDirection | str = ScanDirection.FORWARD

    def __post_init__(self) -> None:
        if isinstance(self.channels, str):
            raise ValueError("Scan channels must be a sequence of channel names")
        object.__setattr__(self, "channels", tuple(self.channels))
        for name in ("center_x", "center_y", "size_x", "size_y"):
            object.__setattr__(self, name, finite_float(getattr(self, name), name))
        if self.size_x <= 0 or self.size_y <= 0:
            raise ValueError("Scan sizes must be positive")
        object.__setattr__(self, "pixels_x", integer_at_least(self.pixels_x, "pixels_x", 1))
        object.__setattr__(self, "pixels_y", integer_at_least(self.pixels_y, "pixels_y", 1))
        if not self.channels:
            raise ValueError("At least one scan channel is required")
        if any(not isinstance(name, str) or not name.strip() for name in self.channels):
            raise ValueError("Scan channel names must be non-empty strings")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("Scan channel names must be unique")
        if not isinstance(self.direction, str):
            raise ValueError("Direction must be 'forward' or 'backward'")
        try:
            normalized = ScanDirection(self.direction.lower())
        except ValueError as error:
            raise ValueError("Direction must be 'forward' or 'backward'") from error
        object.__setattr__(self, "direction", normalized)

    @classmethod
    def from_nanometres(
        cls,
        center_x: float,
        center_y: float,
        size_x: float,
        size_y: float,
        pixels_x: int,
        pixels_y: int,
        channels: tuple[str, ...],
        direction: ScanDirection | str = ScanDirection.FORWARD,
    ) -> ScanConfig:
        return cls(
            finite_float(center_x, "center_x") / cls.NANOMETRES_PER_METRE,
            finite_float(center_y, "center_y") / cls.NANOMETRES_PER_METRE,
            finite_float(size_x, "size_x") / cls.NANOMETRES_PER_METRE,
            finite_float(size_y, "size_y") / cls.NANOMETRES_PER_METRE,
            pixels_x,
            pixels_y,
            channels,
            direction,
        )

    @property
    def center_x_nm(self) -> float:
        return self.center_x * self.NANOMETRES_PER_METRE

    @property
    def center_y_nm(self) -> float:
        return self.center_y * self.NANOMETRES_PER_METRE

    @property
    def size_x_nm(self) -> float:
        return self.size_x * self.NANOMETRES_PER_METRE

    @property
    def size_y_nm(self) -> float:
        return self.size_y * self.NANOMETRES_PER_METRE

    def to_dict(self) -> dict:
        value = asdict(self)
        value["channels"] = list(self.channels)
        return value

    @classmethod
    def from_dict(cls, value: Mapping) -> "ScanConfig":
        return cls(**value)


@dataclass
class Scan:
    config: ScanConfig
    channels: Mapping[str, np.ndarray]
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    zarr_path: Path | None = None
    workpoint: dict | None = None
    grid_context: dict | None = None
    stability: dict | None = None
    preparation: dict | None = None

    def __post_init__(self) -> None:
        expected_shape = (self.config.pixels_y, self.config.pixels_x)
        if not isinstance(self.channels, Mapping):
            raise ValueError("Scan channels must be a mapping of names to arrays")
        missing = set(self.config.channels) - set(self.channels)
        if missing:
            raise ValueError(f"Missing configured channels: {sorted(missing)}")
        normalized_channels = {}
        for name, data in self.channels.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Channel names must be non-empty strings")
            array = np.array(data, dtype=np.float32, copy=True, order="C")
            if array.ndim != 2:
                raise ValueError(f"Channel {name!r} must be a two-dimensional array")
            if array.shape != expected_shape:
                raise ValueError(
                    f"Channel {name!r} has shape {array.shape}, expected {expected_shape}"
                )
            array.setflags(write=False)
            normalized_channels[name] = array
        object.__setattr__(
            self, "channels", MappingProxyType(normalized_channels)
        )
