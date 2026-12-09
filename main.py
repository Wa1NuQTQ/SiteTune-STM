"""SiteTune-STM desktop entry point."""

from __future__ import annotations

import sys


if sys.version_info[:2] not in {(3, 11), (3, 12)}:
    raise SystemExit(
        "SiteTune-STM requires Python 3.11 or 3.12. Activate the project's "
        "environment before running `python main.py`."
    )


def _run_worker(arguments: list[str]) -> int:
    if not arguments:
        raise SystemExit("Missing SiteTune-STM worker name")
    worker, *worker_arguments = arguments
    if worker not in {"train_all", "train_yolo", "train_dino", "train_points", "train_obb"}:
        raise SystemExit(f"Unknown SiteTune-STM worker: {worker}")
    sys.argv = [f"sitetune_stm.workers.{worker}", *worker_arguments]
    if worker == "train_obb":
        from pathlib import Path
        from sitetune_stm.workers.train_obb import fit
        if len(worker_arguments) != 1:
            raise SystemExit("Expected an OBB training job directory")
        fit(Path(worker_arguments[0]))
        return 0
    if worker == "train_all":
        from sitetune_stm.workers.train_all import main as worker_main
    elif worker == "train_yolo":
        from sitetune_stm.workers.train_yolo import main as worker_main
    elif worker == "train_dino":
        from sitetune_stm.workers.train_dino import main as worker_main
    else:
        from sitetune_stm.workers.train_points import main as worker_main
    return int(worker_main())


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--sitetune-stm-worker":
        return _run_worker(sys.argv[2:])
    from sitetune_stm.__main__ import main as application_main

    return application_main()


if __name__ == "__main__":
    raise SystemExit(main())
