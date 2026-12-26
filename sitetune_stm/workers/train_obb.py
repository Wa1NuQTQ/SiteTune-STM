"""Fine-tune YOLO oriented boxes in the dedicated child process."""

import json
import math
from pathlib import Path
import sys

from sitetune_stm.ai.molecule_obb import (
    _BATCH, _CATEGORY_FORMAT, _INPUT, _open_local_yolo, _training_schedule, _yolo_names,
    MoleculeOBBModel,
)
from sitetune_stm.data.molecule_rectangles import OBB_CHECKPOINT
from sitetune_stm.workers.progress import append_progress


def fit(root: Path):
    """Run in a dedicated process with offline Ultralytics settings and local artifacts."""
    import torch
    from ultralytics.models.yolo.obb import OBBTrainer
    from ultralytics.utils.torch_utils import strip_optimizer

    job = json.loads((root / "job.json").read_text(encoding="utf-8"))
    classes = job["classes"]
    names = _yolo_names(classes)
    epochs, total_updates = _training_schedule(job["views"], job["min_updates"])
    updates = 0
    progress = root / "progress.jsonl"
    weights = Path(job["weights"])
    base = _open_local_yolo(weights)
    if base.task != "obb":
        raise ValueError("Provide YOLO26n-OBB weights that support oriented boxes.")

    class LocalOBBFit(OBBTrainer):
        def get_dataset(self):
            # All scans are explicitly completed training samples. The local
            # loader needs neither the generic dataset downloader nor a val split.
            return {"train": str(root/"images"), "path": root, "names": names, "nc": len(names), "channels": 3}

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            if mode == "val":
                return None
            return super().get_dataloader(dataset_path, batch_size, rank, mode)

        def validate(self):
            return {}, None

        def final_eval(self):
            pass

        def optimizer_step(self):
            nonlocal updates
            loss = float(self.loss.detach()) / self.batch_size
            if not math.isfinite(loss):
                raise ValueError("Invalid YOLO training loss.")
            super().optimizer_step()
            updates += 1
            if updates == 1 or updates % 10 == 0 or updates == total_updates:
                append_progress(progress, {"step": updates, "steps": total_updates, "loss": loss,
                                           "epoch": self.epoch+1, "epochs": epochs})

    trainer = LocalOBBFit(overrides={
        "model": str(weights), "data": str(root/"images"), "project": str(root), "name": "fit",
        "device": 0 if torch.cuda.is_available() else "cpu", "workers": 0, "imgsz": _INPUT,
        "epochs": epochs, "batch": _BATCH, "nbs": _BATCH, "seed": 173, "amp": False,
        "optimizer": "AdamW", "lr0": .001, "weight_decay": .0005, "warmup_epochs": 2,
        "warmup_bias_lr": .001, "mosaic": 0., "close_mosaic": 0, "fliplr": 0., "degrees": 0.,
        "scale": .12, "translate": .05, "hsv_h": 0., "hsv_s": 0., "hsv_v": .1,
        "patience": 0, "val": False, "plots": False, "save": False, "verbose": False,
    })
    trainer.model = trainer.get_model(weights=base.model, cfg=base.model.yaml)
    trainer.train()
    if updates < job["min_updates"] or not trainer.last.is_file():
        raise RuntimeError("Training ended before completing the required updates or saving final weights.")
    meta = {"format": _CATEGORY_FORMAT, "classes": classes, "padding": job["padding"], "optimizer_updates": updates,
            "epochs": epochs, "training_views": job["views"], "input_pixels": _INPUT,
            "corral_full_frame": job.get("corral_full_frame", False)}
    result = root / OBB_CHECKPOINT
    if not strip_optimizer(trainer.last, str(result), updates={"sitetune_obb": meta}):
        raise ValueError("Cannot save the YOLO molecular model.")
    MoleculeOBBModel(result)  # Verify the exact model package before delivering it.


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
