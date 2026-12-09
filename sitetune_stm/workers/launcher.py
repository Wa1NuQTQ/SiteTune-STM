from __future__ import annotations

import sys


def worker_command(name: str, *arguments: str) -> list[str]:
    """Build a worker command for source runs and frozen desktop builds."""
    if name not in {"train_all", "train_yolo", "train_dino", "train_points", "train_obb"}:
        raise ValueError(f"Unknown SiteTune-STM worker: {name}")
    if getattr(sys, "frozen", False):
        return [sys.executable, "--sitetune-stm-worker", name, *arguments]
    return [sys.executable, "-m", f"sitetune_stm.workers.{name}", *arguments]
