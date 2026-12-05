from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np

from sitetune_stm.ai.augmentation import YOLO_AUGMENTATION, yolo_scale_range
from sitetune_stm.domain.training import TrainingConfig
from sitetune_stm.workers.progress import append_progress


class _NoValidationLoader:
    """Placeholder required by Ultralytics' trainer setup; it never contains data."""

    def close(self) -> None:
        return None


class _NoValidationMetrics:
    keys = []


def no_validation_trainer(*args, **kwargs):
    """Ultralytics adapter that trains on ``data['train']`` only.

    Ultralytics 8.4 still asks a trainer to construct a validation loader even
    when ``val=False``.  Returning a placeholder and overriding the validation
    hooks keeps the installed trainer version from fabricating a train-as-val
    split or reporting validation metrics.
    """

    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.augment import BaseTransform
    from ultralytics.utils import colorstr
    from ultralytics.utils.torch_utils import unwrap_model

    class _RandomSubCrop(BaseTransform):
        """Crop proportionally and synchronise detection boxes."""

        def __init__(self) -> None:
            self.min_fraction = YOLO_AUGMENTATION["crop_min_fraction"]
            self.max_fraction = YOLO_AUGMENTATION["crop_max_fraction"]
            self.probability = YOLO_AUGMENTATION["crop_probability"]

        def __call__(self, labels):
            if random.random() >= self.probability:
                return labels
            image = labels["img"]
            height, width = image.shape[:2]
            for _ in range(8):
                # One fraction preserves shape and orientation for class labels.
                fraction = random.uniform(self.min_fraction, self.max_fraction)
                crop_width = max(
                    1,
                    min(
                        width,
                        round(width * fraction),
                    ),
                )
                crop_height = max(
                    1,
                    min(
                        height,
                        round(height * fraction),
                    ),
                )
                left = random.randint(0, width - crop_width)
                top = random.randint(0, height - crop_height)
                right, bottom = left + crop_width, top + crop_height

                instances = labels["instances"]
                instances.convert_bbox(format="xyxy")
                instances.denormalize(width, height)
                boxes = instances.bboxes.copy()
                if not len(boxes):
                    return labels
                original_area = np.maximum(
                    0.0, boxes[:, 2] - boxes[:, 0]
                ) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
                visible_width = np.maximum(
                    0.0, np.minimum(boxes[:, 2], right) - np.maximum(boxes[:, 0], left)
                )
                visible_height = np.maximum(
                    0.0, np.minimum(boxes[:, 3], bottom) - np.maximum(boxes[:, 1], top)
                )
                retained = visible_width * visible_height
                keep = (original_area > 0) & (retained / original_area >= 0.5)
                if not np.any(keep):
                    continue

                instances.add_padding(-left, -top)
                instances.clip(crop_width, crop_height)
                labels["instances"] = instances[keep]
                labels["cls"] = labels["cls"][keep]
                labels["img"] = image[top:bottom, left:right]
                return labels
            return labels

    class _Dataset(YOLODataset):
        def build_transforms(self, hyp=None):
            transforms = super().build_transforms(hyp)
            if self.augment and transforms.transforms:
                pre_transform = transforms.transforms[0]
                if hasattr(pre_transform, "insert"):
                    # Run crop before RandomPerspective so its box filtering
                    # and clipping are performed on the original coordinates.
                    pre_transform.insert(1, _RandomSubCrop())
            return transforms

    class _Trainer(DetectionTrainer):
        def get_dataset(self):
            # ``check_det_dataset`` in the installed Ultralytics release insists
            # on a ``val`` key.  Parse this deliberately train-only manifest
            # directly so no validation path is invented.
            from ultralytics.utils import YAML

            manifest = YAML.load(self.args.data)
            root = Path(manifest.get("path") or Path(self.args.data).parent)
            if not root.is_absolute():
                root = (Path(self.args.data).parent / root).resolve()
            train = Path(str(manifest["train"]))
            if not train.is_absolute():
                train = root / train
            names = manifest.get("names") or {0: "molecule"}
            if isinstance(names, list):
                names = {index: name for index, name in enumerate(names)}
            return {
                "path": root,
                "train": str(train.resolve()),
                "names": names,
                "nc": len(names),
                "channels": 3,
            }

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "val":
                return _NoValidationLoader()
            return super().get_dataloader(dataset_path, batch_size=batch_size, rank=rank, mode=mode)

        def build_dataset(self, img_path, mode="train", batch=None):
            # Same constructor as Ultralytics' build_yolo_dataset, but with our
            # dataset subclass so crop augmentation remains on-the-fly.
            stride = max(int(unwrap_model(self.model).stride.max()), 32)
            return _Dataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=mode == "train",
                hyp=self.args,
                rect=self.args.rect or mode == "val",
                cache=self.args.cache or None,
                single_cls=self.args.single_cls or False,
                stride=stride,
                pad=0.0 if mode == "train" else 0.5,
                prefix=colorstr(f"{mode}: "),
                task=self.args.task,
                classes=self.args.classes,
                data=self.data,
                fraction=self.args.fraction if mode == "train" else 1.0,
            )

        def get_validator(self):
            return type("NoValidationValidator", (), {"metrics": _NoValidationMetrics()})()

        def validate(self):
            return {}, None

        def final_eval(self):
            return None

    return _Trainer(*args, **kwargs)


def main() -> int:
    defaults = TrainingConfig()
    parser = argparse.ArgumentParser(description="Train the SiteTune-STM molecule detector")
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=defaults.yolo_epochs)
    parser.add_argument("--image-size", type=int, default=defaults.yolo_image_size)
    parser.add_argument("--batch-size", type=int, default=defaults.yolo_batch_size)
    parser.add_argument("--progress")
    parser.add_argument("--training-scans", type=int, default=0)
    parser.add_argument("--training-samples", type=int, default=0)
    arguments = parser.parse_args()
    training = TrainingConfig(
        yolo_epochs=arguments.epochs,
        yolo_image_size=arguments.image_size,
        yolo_batch_size=arguments.batch_size,
    )

    from ultralytics import YOLO

    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    model = YOLO(arguments.weights)

    def report_epoch(trainer) -> None:
        components = {
            str(name): float(value)
            for name, value in (getattr(trainer, "tloss", None) or {}).items()
        }
        append_progress(
            arguments.progress,
            {
                "stage": "detector",
                "epoch": int(trainer.epoch) + 1,
                "epochs": training.yolo_epochs,
                "loss": sum(components.values()),
                "components": components,
            },
        )

    model.add_callback("on_train_epoch_end", report_epoch)
    started = time.perf_counter()
    model.train(
        trainer=no_validation_trainer,
        data=arguments.data,
        epochs=training.yolo_epochs,
        imgsz=training.yolo_image_size,
        batch=training.yolo_batch_size,
        # Small annotated-region datasets may have only one batch per epoch.
        # Accumulating towards Ultralytics' default nominal batch of 64 would
        # leave a small GPU batch with very few optimizer updates.
        nbs=training.yolo_batch_size,
        project=str(output),
        name="run",
        exist_ok=True,
        workers=0,
        amp=False,
        verbose=False,
        val=False,
        plots=False,
        translate=YOLO_AUGMENTATION["translate"],
        degrees=YOLO_AUGMENTATION["degrees"],
        scale=YOLO_AUGMENTATION["scale"],
        multi_scale=YOLO_AUGMENTATION["multi_scale"],
        shear=YOLO_AUGMENTATION["shear"],
        perspective=YOLO_AUGMENTATION["perspective"],
        flipud=YOLO_AUGMENTATION["flipud"],
        fliplr=YOLO_AUGMENTATION["fliplr"],
        mosaic=YOLO_AUGMENTATION["mosaic"],
        mixup=YOLO_AUGMENTATION["mixup"],
        cutmix=YOLO_AUGMENTATION["cutmix"],
        hsv_h=YOLO_AUGMENTATION["hsv_h"],
        hsv_s=YOLO_AUGMENTATION["hsv_s"],
        hsv_v=YOLO_AUGMENTATION["hsv_v"],
        copy_paste=YOLO_AUGMENTATION["copy_paste"],
    )
    source = output / "run" / "weights" / "last.pt"
    if not source.is_file():
        source = output / "run" / "weights" / "best.pt"
    checkpoint = output / "detector.pt"
    shutil.copy2(source, checkpoint)
    metrics = {
        "epochs": training.yolo_epochs,
        "image_size": training.yolo_image_size,
        "batch_size": training.yolo_batch_size,
        "nominal_batch_size": training.yolo_batch_size,
        "training_scans": arguments.training_scans,
        "training_samples": arguments.training_samples,
        "augmentation": {
            "translate": YOLO_AUGMENTATION["translate"],
            "rotation_degrees": YOLO_AUGMENTATION["degrees"],
            "scale_range": list(yolo_scale_range()),
            "input_size_jitter": YOLO_AUGMENTATION["multi_scale"],
            "crop_range": [
                YOLO_AUGMENTATION["crop_min_fraction"],
                YOLO_AUGMENTATION["crop_max_fraction"],
            ],
            "fliplr_probability": YOLO_AUGMENTATION["fliplr"],
            "flipud_probability": YOLO_AUGMENTATION["flipud"],
            "disabled": ["mosaic", "mixup", "cutmix", "hsv", "perspective", "shear", "copy_paste"],
        },
        "training_time_seconds": time.perf_counter() - started,
    }
    metrics_text = json.dumps(metrics, indent=2, sort_keys=True)
    (output / "detector_metrics.json").write_text(metrics_text, encoding="utf-8")
    (output / "training_metrics.json").write_text(metrics_text, encoding="utf-8")
    print(checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
