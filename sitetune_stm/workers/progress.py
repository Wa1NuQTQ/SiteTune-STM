from __future__ import annotations

import json
from pathlib import Path


def append_progress(path: Path | str | None, payload: dict) -> None:
    if path is None:
        return
    progress_path = Path(path)
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    with progress_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        stream.flush()
