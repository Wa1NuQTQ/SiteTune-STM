from __future__ import annotations

import sys


_WORKERS = {"train_all", "train_yolo", "train_dino", "train_points"}


def worker_command(name: str, *arguments: str) -> list[str]:
    """Build a training worker command."""
    if name not in _WORKERS:
        raise ValueError(f"Unknown SiteTune-STM worker: {name}")
    return [sys.executable, "-m", f"sitetune_stm.workers.{name}", *arguments]
