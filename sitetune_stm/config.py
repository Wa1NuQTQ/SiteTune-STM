from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sitetune_stm.domain.values import finite_float, integer_at_least


def application_root() -> Path:
    """Locate application assets and data independently of the working directory."""
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AppConfig:
    host: str = "127.0.0.1"
    port: int = 6504
    iv_live_port: int = 6502
    iv_stop_port: int = 6503
    # Default protocol build. Device version confirmation is recorded separately.
    nanonis_version: int = 13520
    # A real STM scan can take several minutes, especially at high resolution.
    # Keep this configurable instead of using the short interactive timeout.
    scan_timeout_ms: int = 600_000
    move_timeout_ms: int = 120_000
    data_dir: str = "data"
    yolo_checkpoint: str = "assets/models/yolo26n/yolo26n.pt"
    dino_model_dir: str = "assets/models/dinov3-convnext-tiny"
    unknown_threshold: float = 0.5
    target_match_distance: float = 64.0
    unchanged_similarity_threshold: float = 0.90
    changed_similarity_threshold: float = 0.70
    classification_confidence_threshold: float = 0.50
    local_detection_fallback_threshold: float = 0.03

    def __post_init__(self) -> None:
        for name, minimum in (
            ("port", 1),
            ("iv_live_port", 1),
            ("iv_stop_port", 1),
            ("nanonis_version", 1),
            ("scan_timeout_ms", 1),
            ("move_timeout_ms", 1),
        ):
            value = integer_at_least(getattr(self, name), name, minimum)
            if name in {"port", "iv_live_port", "iv_stop_port"} and value > 65535:
                raise ValueError(f"{name} must be between 1 and 65535")
            object.__setattr__(self, name, value)

        if len({self.port, self.iv_live_port, self.iv_stop_port}) != 3:
            raise ValueError("测量、实时读取和停止控制必须使用三个不同的 TCP 端口")

        for name in (
            "unknown_threshold",
            "target_match_distance",
            "unchanged_similarity_threshold",
            "changed_similarity_threshold",
            "classification_confidence_threshold",
            "local_detection_fallback_threshold",
        ):
            object.__setattr__(self, name, finite_float(getattr(self, name), name))

        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("host must be a non-empty string")
        object.__setattr__(self, "host", self.host.strip())
        for name in (
            "data_dir",
            "yolo_checkpoint",
            "dino_model_dir",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

        if not 0.0 <= self.unknown_threshold <= 1.0:
            raise ValueError("unknown_threshold must be between 0 and 1")
        if self.target_match_distance <= 0:
            raise ValueError("target_match_distance must be positive and finite")
        if not (
            0.0 <= self.changed_similarity_threshold
            < self.unchanged_similarity_threshold
            <= 1.0
        ):
            raise ValueError(
                "changed_similarity_threshold must be below unchanged_similarity_threshold"
            )
        if not 0.0 <= self.classification_confidence_threshold <= 1.0:
            raise ValueError("classification_confidence_threshold must be between 0 and 1")
        if not 0.0 <= self.local_detection_fallback_threshold < 1.0:
            raise ValueError("local_detection_fallback_threshold must be between 0 and 1")
