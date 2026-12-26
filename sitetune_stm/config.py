from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import tomllib

from sitetune_stm.domain.values import finite_float, integer_at_least


@dataclass(frozen=True)
class AppConfig:
    host: str = "127.0.0.1"
    port: int = 6504
    iv_live_port: int = 6502
    iv_stop_port: int = 6503
    connection_mode: str = "auto"
    # Default protocol build. Confirm the actual RT Engine build for each instrument.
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
        if not isinstance(self.connection_mode, str) or self.connection_mode not in {"auto", "simulator", "hardware"}:
            raise ValueError("connection_mode must be auto, simulator, or hardware")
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
            raise ValueError("Measurement, live monitoring and Stop require three distinct TCP ports")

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

    def require_supported_endpoint(self) -> None:
        if self.connection_mode == "simulator":
            raise ValueError("Simulator mode is unavailable with the current Nanonis controller.")

    @classmethod
    def load(cls, path: Path | str) -> "AppConfig":
        path = Path(path)
        if not path.is_file():
            return cls()
        value = tomllib.loads(path.read_text(encoding="utf-8"))
        unknown_sections = set(value) - {"connection", "paths", "models", "comparison"}
        if unknown_sections:
            raise ValueError("Unknown configuration sections: " + ", ".join(sorted(unknown_sections)))
        connection = _section(value, "connection")
        paths = _section(value, "paths")
        models = _section(value, "models")
        comparison = _section(value, "comparison")
        config = cls(
            host=connection.get("host", cls.host),
            connection_mode=connection.get("mode", cls.connection_mode),
            port=connection.get("port", cls.port),
            iv_live_port=connection.get("iv_live_port", cls.iv_live_port),
            iv_stop_port=connection.get("iv_stop_port", cls.iv_stop_port),
            nanonis_version=connection.get("version", cls.nanonis_version),
            scan_timeout_ms=connection.get("scan_timeout_ms", cls.scan_timeout_ms),
            move_timeout_ms=connection.get("move_timeout_ms", cls.move_timeout_ms),
            data_dir=paths.get("data", cls.data_dir),
            yolo_checkpoint=paths.get("yolo", cls.yolo_checkpoint),
            dino_model_dir=paths.get("dino", cls.dino_model_dir),
            unknown_threshold=models.get("unknown_threshold", cls.unknown_threshold),
            target_match_distance=comparison.get(
                "target_match_distance", cls.target_match_distance
            ),
            unchanged_similarity_threshold=comparison.get(
                "unchanged_similarity_threshold", cls.unchanged_similarity_threshold
            ),
            changed_similarity_threshold=comparison.get(
                "changed_similarity_threshold", cls.changed_similarity_threshold
            ),
            classification_confidence_threshold=comparison.get(
                "classification_confidence_threshold",
                cls.classification_confidence_threshold,
            ),
            local_detection_fallback_threshold=comparison.get(
                "local_detection_fallback_threshold",
                cls.local_detection_fallback_threshold,
            ),
        )
        root = path.resolve().parent
        return replace(
            config,
            data_dir=str(root / config.data_dir),
            yolo_checkpoint=str(root / config.yolo_checkpoint),
            dino_model_dir=str(root / config.dino_model_dir),
        )


def save_connection_version(path: Path, *, host: str, port: int, previous: int, build: int) -> None:
    """Update only the RT build in the active TOML, preserving its formatting."""
    build = integer_at_least(build, "RT Engine version", 1)
    path = path.resolve()
    original = path.read_bytes() if path.exists() else None
    source = original.decode("utf-8") if original is not None else ""
    expected = tomllib.loads(source)
    connection = dict(_section(expected, "connection"))
    configured_host = connection.get("host", AppConfig.host)
    configured_port = integer_at_least(connection.get("port", AppConfig.port), "Nanonis port", 1)
    if not isinstance(configured_host, str) or (configured_host.strip(), configured_port) != (host, port):
        raise ValueError("Configured and active endpoints differ. Check the launch options and restart.")
    stored_build = integer_at_least(connection.get("version", AppConfig.nanonis_version), "RT Engine version", 1)
    if stored_build == build:
        return
    if stored_build != previous:
        raise ValueError("The configured build changed. Restart and verify it again.")
    expected["connection"] = {**connection, "version": build}

    ending = "\r\n" if "\r\n" in source else "\n"
    version_assignment = r"""(?:\bversion|"version"|'version')[ \t]*=[ \t]*([+-]?[0-9a-fA-F_xob]+)"""
    edits = [
        (match.start(1), match.end(1), str(build))
        for match in re.finditer(version_assignment, source)
    ]
    if "version" not in connection:
        connection_key = r"""(?:connection|"connection"|'connection')"""
        table_header = rf"(?m)^[ \t]*\[[ \t]*{connection_key}[ \t]*\][ \t]*(?:#[^\r\n]*)?(?:\r?\n|$)"
        for match in re.finditer(table_header, source):
            prefix = "" if match[0].endswith("\n") else ending
            edits.append((match.end(), match.end(), f"{prefix}version = {build}{ending}"))
        inline_table = rf"(?m)^[ \t]*{connection_key}[ \t]*=[ \t]*\{{"
        for match in re.finditer(inline_table, source):
            separator = ", " if connection else ""
            edits.append((match.end(), match.end(), f" version = {build}{separator}"))
        edits.append((0, 0, f"connection.version = {build}{ending}"))
    # Candidate matches can also occur in comments or strings. Accept an edit
    # only if reparsing proves that it changed exactly the connection version.
    for start, end, value in edits:
        changed = source[:start] + value + source[end:]
        try:
            if tomllib.loads(changed) == expected:
                break
        except tomllib.TOMLDecodeError:
            continue
    else:
        raise ValueError("Cannot update only the RT Engine build. Check the configuration format.")

    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        staging = Path(file.name)
    try:
        staging.write_bytes(changed.encode("utf-8"))
        if (path.read_bytes() if path.exists() else None) != original:
            raise ValueError("The configuration changed. Restart and verify it again.")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def _section(config: dict[str, object], name: str) -> dict[str, object]:
    value = config.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"[{name}] must be a TOML table")
    allowed = {
        "connection": {"mode", "host", "port", "iv_live_port", "iv_stop_port", "version", "scan_timeout_ms", "move_timeout_ms"},
        # Accept retired model path keys when opening older configuration files.
        "paths": {"data", "sam3", "sam31", "yolo", "dino"},
        "models": {"unknown_threshold"},
        "comparison": {
            "target_match_distance", "unchanged_similarity_threshold",
            "changed_similarity_threshold", "classification_confidence_threshold",
            "local_detection_fallback_threshold",
        },
    }
    unknown = set(value) - allowed[name]
    if unknown:
        raise ValueError(f"Unknown [{name}] settings: " + ", ".join(sorted(unknown)))
    return value
