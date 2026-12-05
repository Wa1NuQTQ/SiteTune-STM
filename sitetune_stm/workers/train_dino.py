from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from sitetune_stm.ai.augmentation import (
    DINO_CENTER_JITTER_RATIO,
    DINO_SCALE_JITTER_MAX,
    DINO_SCALE_JITTER_MIN,
)
from sitetune_stm.ai.preprocessing import stm_to_rgb8
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL
from sitetune_stm.domain.training import TrainingConfig
from sitetune_stm.workers.progress import append_progress


def _load_scan_channel(sample: dict, cache: dict[str, np.ndarray]) -> np.ndarray:
    scan_path = sample.get("scan_path")
    if not scan_path:
        raise ValueError("DINO sample is missing its raw scan_path")
    scan_path = str(Path(scan_path).resolve())
    if scan_path in cache:
        return cache[scan_path]

    import zarr

    group = zarr.open_group(scan_path, mode="r")
    names = list(group.attrs["channel_names"])
    channel = str(sample.get("channel", ANALYSIS_CHANNEL))
    if channel not in names:
        raise KeyError(f"Channel {channel!r} is missing from {scan_path}")
    index = names.index(channel)
    image = np.asarray(
        group["channels"][f"channel_{index:03d}"], dtype=np.float32
    )
    cache[scan_path] = image
    return image


def _jittered_crop(image: np.ndarray, bbox: list[float], rng: np.random.Generator) -> np.ndarray:
    """Crop a small bbox jitter from the raw scan, before DINO preprocessing."""

    height, width = image.shape
    x, y, box_width, box_height = (float(value) for value in bbox)
    center_x = x + box_width / 2.0
    center_y = y + box_height / 2.0
    center_x += rng.uniform(-DINO_CENTER_JITTER_RATIO, DINO_CENTER_JITTER_RATIO) * box_width
    center_y += rng.uniform(-DINO_CENTER_JITTER_RATIO, DINO_CENTER_JITTER_RATIO) * box_height
    scale = rng.uniform(DINO_SCALE_JITTER_MIN, DINO_SCALE_JITTER_MAX)
    crop_width = max(1.0, box_width * scale)
    crop_height = max(1.0, box_height * scale)

    x0 = max(0, int(np.floor(center_x - crop_width / 2.0)))
    y0 = max(0, int(np.floor(center_y - crop_height / 2.0)))
    x1 = min(width, int(np.ceil(center_x + crop_width / 2.0)))
    y1 = min(height, int(np.ceil(center_y + crop_height / 2.0)))
    if x1 <= x0 or y1 <= y0:
        return image[0:1, 0:1]
    return image[y0:y1, x0:x1]


def _read_manifest(manifest: Path) -> tuple[dict[str, str], list[dict]]:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "classes" not in payload:
        raise ValueError("DINO manifest must contain classes and raw-scan samples")
    return {
        str(class_id): str(name)
        for class_id, name in payload["classes"].items()
    }, list(payload.get("samples", []))


def main() -> int:
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(description="Train the SiteTune-STM DINOv3 head")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=defaults.dino_epochs)
    parser.add_argument(
        "--learning-rate", type=float, default=defaults.dino_learning_rate
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--progress")
    parser.add_argument("--training-scans", type=int, default=0)
    parser.add_argument("--training-samples", type=int, default=0)
    arguments = parser.parse_args()
    training = TrainingConfig(
        dino_epochs=arguments.epochs,
        dino_learning_rate=arguments.learning_rate,
    )

    import torch
    from transformers import AutoImageProcessor, AutoModel

    manifest = Path(arguments.manifest)
    class_names, samples = _read_manifest(manifest)
    class_ids = sorted(class_names)
    class_index = {class_id: index for index, class_id in enumerate(class_ids)}
    if not samples:
        raise ValueError("No annotated crops were found")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(
        arguments.backbone, local_files_only=True
    )
    backbone = AutoModel.from_pretrained(
        arguments.backbone, local_files_only=True
    ).eval().to(device)
    scan_cache: dict[str, np.ndarray] = {}

    def load_crop(sample: dict, rng: np.random.Generator) -> np.ndarray:
        image = _load_scan_channel(sample, scan_cache)
        return _jittered_crop(image, list(sample["bbox"]), rng)

    # The backbone remains frozen, but jittered crops are regenerated and sent
    # through it every epoch. Precomputing one embedding would make augmentation
    # ineffective for a linear-head-only training run.
    head = None
    optimizer = None
    started = time.perf_counter()
    for epoch in range(training.dino_epochs):
        rng = np.random.default_rng(20260912 + epoch)
        embeddings = []
        labels = []
        for start in range(0, len(samples), arguments.batch_size):
            batch = samples[start : start + arguments.batch_size]
            images = [stm_to_rgb8(load_crop(sample, rng)) for sample in batch]
            inputs = processor(images=images, return_tensors="pt", input_data_format="channels_last")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.inference_mode():
                output = backbone(**inputs).pooler_output
            embeddings.append(output.detach())
            labels.extend(class_index[str(sample["class_id"])] for sample in batch)

        features = torch.cat(embeddings, dim=0)
        targets = torch.tensor(labels, device=device)
        if head is None:
            head = torch.nn.Linear(features.shape[1], len(class_ids), device=device)
            optimizer = torch.optim.AdamW(
                head.parameters(), lr=training.dino_learning_rate
            )
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(head(features), targets)
        loss.backward()
        optimizer.step()
        append_progress(
            arguments.progress,
            {
                "stage": "classifier",
                "epoch": epoch + 1,
                "epochs": training.dino_epochs,
                "loss": float(loss.detach().cpu()),
            },
        )

    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "classifier_head.pt"
    torch.save(
        {
            "weight": head.weight.detach().cpu(),
            "bias": head.bias.detach().cpu(),
            "class_ids": class_ids,
            "class_names": [class_names[class_id] for class_id in class_ids],
            "backbone_id": Path(arguments.backbone).resolve().name,
        },
        checkpoint,
    )
    metrics = {
        "training_loss": float(loss.detach().cpu()),
        "samples": len(samples),
        "epochs": training.dino_epochs,
        "training_scans": arguments.training_scans,
        "training_samples": arguments.training_samples,
        "augmentation": {
            "center_jitter_ratio": DINO_CENTER_JITTER_RATIO,
            "scale_range": [DINO_SCALE_JITTER_MIN, DINO_SCALE_JITTER_MAX],
            "disabled": ["rotation", "horizontal_flip", "vertical_flip", "noise", "blur"],
            "backbone_recomputed_after_each_jitter": True,
        },
        "training_time_seconds": time.perf_counter() - started,
    }
    metrics_text = json.dumps(metrics, indent=2)
    (output / "classifier_metrics.json").write_text(metrics_text, encoding="utf-8")
    (output / "training_metrics.json").write_text(metrics_text, encoding="utf-8")
    print(checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
