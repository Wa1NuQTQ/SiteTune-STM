"""Timestamped device evidence written locally, without opening a connection."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from sitetune_stm.domain.serialization import diagnostic_value


if TYPE_CHECKING:
    from sitetune_stm.device.controller import NanonisService


class DiagnosticLog:
    """Append one flushed JSON record per command or measurement stage."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = Lock()

    def record(self, phase: str, command: str, **fields) -> None:
        event = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
            "phase": phase,
            "command": command,
            **diagnostic_value(fields),
        }
        line = json.dumps(event, ensure_ascii=False, allow_nan=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(line + "\n")
                stream.flush()


def read_device_report(
    service: NanonisService, *, operator_read_confirmed: bool = False,
    actual_build: int | None = None, version_evidence: str | None = None,
    amplifier_evidence: str | None = None,
) -> dict:
    """Capture I–V state only after readiness and release evidence are supplied."""
    if operator_read_confirmed is not True:
        raise PermissionError("Confirm the instrument is ready for read-only diagnostics.")
    if actual_build is None or not isinstance(version_evidence, str) or not version_evidence.strip():
        raise PermissionError("Verify and record the RT Engine build in Nanonis About.")
    service.confirm_hardware_version(actual_build, version_evidence)
    if amplifier_evidence is not None:
        service.confirm_amplifier_gain(amplifier_evidence)
    try:
        service.connect()
        report = service.capture_iv_diagnostics(operator_read_confirmed=True)
        return dict(report, ok=bool(report.get("complete", False)))
    finally:
        service.disconnect()
