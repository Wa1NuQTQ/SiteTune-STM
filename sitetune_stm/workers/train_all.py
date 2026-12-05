from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from sitetune_stm.domain.training import TrainingConfig
from sitetune_stm.workers.launcher import worker_command


def main() -> int:
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(description="Train both SiteTune-STM models")
    parser.add_argument("--yolo-data", required=True)
    parser.add_argument("--yolo-weights", required=True)
    parser.add_argument("--dino-manifest", required=True)
    parser.add_argument("--dino-backbone", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--yolo-epochs", type=int, default=defaults.yolo_epochs)
    parser.add_argument(
        "--yolo-image-size", type=int, default=defaults.yolo_image_size
    )
    parser.add_argument(
        "--yolo-batch-size", type=int, default=defaults.yolo_batch_size
    )
    parser.add_argument("--dino-epochs", type=int, default=defaults.dino_epochs)
    parser.add_argument(
        "--dino-learning-rate", type=float, default=defaults.dino_learning_rate
    )
    parser.add_argument("--progress", required=True)
    parser.add_argument("--training-scans", type=int, default=0)
    parser.add_argument("--training-samples", type=int, default=0)
    arguments = parser.parse_args()
    training = TrainingConfig(
        yolo_epochs=arguments.yolo_epochs,
        yolo_image_size=arguments.yolo_image_size,
        yolo_batch_size=arguments.yolo_batch_size,
        dino_epochs=arguments.dino_epochs,
        dino_learning_rate=arguments.dino_learning_rate,
    )
    output = Path(arguments.output)
    commands = (
        worker_command(
            "train_yolo",
            "--data", arguments.yolo_data,
            "--weights", arguments.yolo_weights,
            "--output", str(output / "detector"),
            "--epochs", str(training.yolo_epochs),
            "--image-size", str(training.yolo_image_size),
            "--batch-size", str(training.yolo_batch_size),
            "--progress", arguments.progress,
            "--training-scans", str(arguments.training_scans),
            "--training-samples", str(arguments.training_samples),
        ),
        worker_command(
            "train_dino",
            "--manifest", arguments.dino_manifest,
            "--backbone", arguments.dino_backbone,
            "--output", str(output / "classifier"),
            "--epochs", str(training.dino_epochs),
            "--learning-rate", str(training.dino_learning_rate),
            "--progress", arguments.progress,
            "--training-scans", str(arguments.training_scans),
            "--training-samples", str(arguments.training_samples),
        ),
    )
    for command in commands:
        subprocess.run(command, check=True)
    # Lets a reopened GUI finalize a successful orphaned worker safely.
    temporary = output / "training_complete.tmp"
    temporary.write_text("complete\n", encoding="ascii")
    temporary.replace(output / "training_complete.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
