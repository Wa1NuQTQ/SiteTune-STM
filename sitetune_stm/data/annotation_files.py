"""Atomic JSON writes for session annotations and model pointers."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def grid_label_path(directory: Path, scan_id: str) -> Path:
    if not isinstance(scan_id, str) or not scan_id:
        raise ValueError("Missing scan ID.")
    return directory / (sha256(scan_id.encode()).hexdigest() + ".json")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        staging = Path(file.name)
    try:
        staging.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
