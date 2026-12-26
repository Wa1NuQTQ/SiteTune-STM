from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time
import psutil
from uuid import uuid4

from PIL import Image

from sitetune_stm.ai.preprocessing import has_image_contrast, stm_to_rgb8

from sitetune_stm.data.repositories import AnnotationRepository, ModelRepository, ScanRepository
from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.model import ModelRecord, ModelState
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL
from sitetune_stm.domain.training import TrainingConfig, TrainingStatus
from sitetune_stm.domain.values import finite_float
from sitetune_stm.science.coordinates import bbox_pixel_bounds
from sitetune_stm.workers.launcher import worker_command
from sitetune_stm.services.model_package import (
    CLASSIFIER_CHECKPOINT,
    DETECTOR_CHECKPOINT,
    has_valid_model_manifest,
    is_nonempty_file,
    read_model_manifest,
    read_training_fingerprint,
    scan_image_digest,
    scan_source_ids,
    write_model_manifest,
)


_logger = logging.getLogger(__name__)
# Protect the short interval between recording an attempt and spawning its worker.
_active_training_packages: dict[Path, subprocess.Popen | None] = {}


def _training_process_options() -> dict[str, int | bool]:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


class TrainingService:
    _TRAINING_METRIC_KEYS = frozenset(
        {
            "epochs",
            "image_size",
            "batch_size",
            "training_scans",
            "training_samples",
            "training_time_seconds",
            "training_loss",
            "samples",
        }
    )

    def __init__(
        self,
        annotations: AnnotationRepository,
        models: ModelRepository,
        scans: ScanRepository,
        project_root: Path | str | None = None,
        *,
        yolo_checkpoint: Path | str = "assets/models/yolo26n/yolo26n.pt",
        dino_model_dir: Path | str = "assets/models/dinov3-convnext-tiny",
        region_training: bool = False,
    ) -> None:
        self.region_training = region_training
        self.annotations = annotations
        self.models = models
        self.scans = scans
        self.project_root = Path(
            project_root or Path(__file__).resolve().parents[2]
        ).resolve()
        self.yolo_checkpoint = self._resolve_asset(yolo_checkpoint)
        self.dino_model_dir = self._resolve_asset(dino_model_dir)

    def _resolve_asset(self, path: Path | str) -> Path:
        path = Path(path)
        return (path if path.is_absolute() else self.project_root / path).resolve()

    def _training_snapshot(self) -> list[dict]:
        if self.region_training:
            return self.annotations.training_regions_snapshot()
        grouped = {}
        for annotation in self.annotations.training_snapshot():
            scan_id = annotation['scan_id']
            grouped.setdefault(scan_id, {'id': scan_id, 'scan_id': scan_id,
                                         'full_scan': True, 'annotations': []})['annotations'].append(annotation)
        return list(grouped.values())

    def _snapshot_fingerprint(self, snapshot: list[dict]) -> str:
        if not self.region_training:
            snapshot = [a for r in snapshot for a in r['annotations']]
        return self._fingerprint_snapshot(snapshot)

    def build_yolo_dataset(
        self,
        root: Path | str,
        channel: str = ANALYSIS_CHANNEL,
        *,
        _snapshot: list[dict] | None = None,
    ) -> Path:
        root = Path(root)
        snapshot = (
            self._training_snapshot() if _snapshot is None else _snapshot
        )
        class_ids = sorted({str(a["class_id"]) for region in snapshot for a in region['annotations']})
        class_indices = {class_id: index for index, class_id in enumerate(class_ids)}
        image_dir = root / "images" / "train"
        label_dir = root / "labels" / "train"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        source_scan_ids: set[str] = set()
        source_images: dict[str, str] = {}
        for region in snapshot:
            scan = self.scans.get(region['scan_id'])
            if scan is None:
                raise LookupError(f"Training scan {region['scan_id']} is missing")
            if scan.id not in source_images:
                source_scan_ids.update(scan_source_ids(scan))
                source_images[scan.id] = scan_image_digest(scan, channel)
            box = (BoundingBox(0, 0, scan.config.pixels_x, scan.config.pixels_y) if region.get('full_scan')
                   else BoundingBox(region['x'], region['y'], region['width'], region['height']))
            bounds = bbox_pixel_bounds(box, scan.channels[channel].shape)
            if bounds is None:
                raise ValueError("Labeled region outside the image")
            x0, y0, x1, y1 = bounds
            image = scan.channels[channel][y0:y1, x0:x1]
            height, width = image.shape
            # Match inference normalization on the full scan, then crop pixels.
            rgb = stm_to_rgb8(scan.channels[channel])[y0:y1, x0:x1]
            labels = []
            for annotation in region['annotations']:
                x, y = float(annotation['x'])-x0, float(annotation['y'])-y0
                w, h = float(annotation['width']), float(annotation['height'])
                labels.append(f"{class_indices[str(annotation['class_id'])]} "
                              f"{(x+w/2)/width:.8f} {(y+h/2)/height:.8f} {w/width:.8f} {h/height:.8f}")
            (label_dir / f"{region['id']}.txt").write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
            Image.fromarray(rgb).save(image_dir / f"{region['id']}.png")
            written += 1

        if written == 0:
            raise ValueError("At least one annotated scan is required")

        (root / "training_sources.json").write_text(json.dumps({
            "scan_ids": sorted(source_scan_ids),
            "image_digests": sorted(set(source_images.values())),
        }), encoding="utf-8")
        dataset_yaml = root / "dataset.yaml"
        dataset_yaml.write_text(
            f"path: {root.resolve().as_posix()}\n"
            "train: images/train\n"
            "names:\n" + "".join(f"  {index}: {json.dumps(class_id)}\n" for index, class_id in enumerate(class_ids)),
            encoding="utf-8",
        )
        return dataset_yaml

    def build_dino_dataset(
        self,
        root: Path | str,
        channel: str = ANALYSIS_CHANNEL,
        *,
        _snapshot: list[dict] | None = None,
    ) -> Path:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        snapshot = (
            self._training_snapshot() if _snapshot is None else _snapshot
        )
        snapshot = [a for region in snapshot for a in region['annotations']]
        class_names = {
            str(item["class_id"]): str(item["class_name"]) for item in snapshot
        }
        samples: list[dict] = []
        annotations_by_scan: dict[str, list[dict]] = {}
        for annotation in snapshot:
            annotations_by_scan.setdefault(str(annotation["scan_id"]), []).append(
                annotation
            )

        for scan_id, scan_annotations in annotations_by_scan.items():
            scan = self.scans.get(scan_id)
            if scan is None:
                raise LookupError(
                    f"Annotated scan {scan_id} is missing from the selected session"
                )
            if scan.zarr_path is None:
                raise RuntimeError(
                    f"Scan {scan.id} is not persisted; DINO training requires its raw Zarr data"
                )
            image_shape = scan.channels[channel].shape
            for annotation in scan_annotations:
                bbox = BoundingBox(
                    float(annotation["x"]),
                    float(annotation["y"]),
                    float(annotation["width"]),
                    float(annotation["height"]),
                )
                bounds = bbox_pixel_bounds(bbox, image_shape)
                if bounds is None:
                    continue
                x0, y0, x1, y1 = bounds
                if not has_image_contrast(scan.channels[channel][y0:y1, x0:x1]):
                    raise ValueError(
                        f"No Z contrast in region {annotation['id']}. "
                        "Check scan settings and Z feedback. Rescan and relabel before training."
                    )
                samples.append(
                    {
                        "annotation_id": str(annotation["id"]),
                        "class_id": str(annotation["class_id"]),
                        "scan_path": str(scan.zarr_path.resolve()),
                        "channel": channel,
                        "bbox": [bbox.x, bbox.y, bbox.width, bbox.height],
                        "image_shape": list(image_shape),
                    }
                )
        if not samples:
            raise ValueError("At least one valid annotated crop is required")
        manifest = root / "classes.json"
        manifest.write_text(
            json.dumps(
                {"classes": class_names, "samples": samples},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return manifest

    def start_training(
        self,
        models_root: Path | str,
        config: TrainingConfig | None = None,
    ) -> tuple[subprocess.Popen, Path]:
        training = TrainingConfig() if config is None else config
        if not isinstance(training, TrainingConfig):
            raise TypeError("config must be a TrainingConfig")
        self._recover_interrupted_training()
        latest = self.models.latest()
        if latest is not None and latest.state is ModelState.TRAINING:
            raise RuntimeError("Wait for the active training job to finish")

        package = (Path(models_root) / uuid4().hex).resolve()
        snapshot = self._training_snapshot()
        if not snapshot or not any(r["annotations"] for r in snapshot):
            raise ValueError("Draw a region, label all targets and click Finish region.")
        fingerprint = self._snapshot_fingerprint(snapshot)
        package.parent.mkdir(parents=True, exist_ok=True)
        package.mkdir(exist_ok=False)
        training_recorded = False
        _active_training_packages[package] = None
        try:
            yolo_manifest = self.build_yolo_dataset(
                package / "yolo_dataset", _snapshot=snapshot
            )
            dino_manifest = self.build_dino_dataset(
                package / "dino_dataset", _snapshot=snapshot
            )
            (package / "training_fingerprint.txt").write_text(
                fingerprint, encoding="ascii"
            )
            summary = {
                "scans": len({str(item["scan_id"]) for item in snapshot}),
                "targets": sum(len(r["annotations"]) for r in snapshot),
                "classes": len({str(a["class_id"]) for r in snapshot for a in r["annotations"]}),
            }
            self.record_model(
                ModelState.TRAINING, package, annotation_fingerprint=fingerprint
            )
            training_recorded = True
            progress_path = package / "training_progress.jsonl"
            command = worker_command(
                "train_all",
                "--yolo-data",
                str(yolo_manifest.resolve()),
                "--yolo-weights",
                str(self.yolo_checkpoint),
                "--dino-manifest",
                str(dino_manifest.resolve()),
                "--dino-backbone",
                str(self.dino_model_dir),
                "--output",
                str(package.resolve()),
                "--yolo-epochs",
                str(training.yolo_epochs),
                "--yolo-image-size",
                str(training.yolo_image_size),
                "--yolo-batch-size",
                str(training.yolo_batch_size),
                "--dino-epochs",
                str(training.dino_epochs),
                "--dino-learning-rate",
                str(training.dino_learning_rate),
                "--progress",
                str(progress_path),
                "--training-scans",
                str(summary["scans"]),
                "--training-samples",
                str(summary["targets"]),
            )
            log_path = package / "training.log"
            with log_path.open("wb") as log_file:
                process = subprocess.Popen(
                    command,
                    cwd=self.project_root,
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    **_training_process_options(),
                )
                _active_training_packages[package] = process
        except Exception as error:
            _active_training_packages.pop(package, None)
            if training_recorded:
                self._append_training_log(
                    package,
                    f"Training launch failed: {type(error).__name__}: {error}\n",
                )
                self._record_training_failure(package, fingerprint, error)
            else:
                shutil.rmtree(package, ignore_errors=True)
            raise
        return process, package

    def run_training(
        self,
        models_root: Path | str,
        *,
        config: TrainingConfig | None = None,
        progress=None,
        poll_interval_seconds: float = 1.0,
    ) -> ModelRecord:
        """Own the subprocess lifecycle and persist exactly one final state."""
        poll_interval_seconds = finite_float(
            poll_interval_seconds, "Training progress interval"
        )
        if poll_interval_seconds <= 0:
            raise ValueError("Training progress interval must be positive and finite")

        process, package = self.start_training(models_root, config=config)
        try:
            offset = 0
            while process.poll() is None:
                offset = self._publish_training_progress(package, offset, progress)
                time.sleep(poll_interval_seconds)
            self._publish_training_progress(package, offset, progress)
            return self.finalize_training(process, package)
        except BaseException as error:
            stop_error = self._stop_process_after_monitor_failure(process)
            fingerprint = (
                read_training_fingerprint(package)
                or self.annotation_fingerprint()
            )
            failure = (
                RuntimeError(f"{error}; {stop_error}")
                if stop_error is not None
                else error
            )
            self._record_training_failure(package, fingerprint, failure)
            if stop_error is not None:
                raise failure from error
            raise
        finally:
            _active_training_packages.pop(package, None)

    def _record_training_failure(
        self, package: Path, fingerprint: str, error: BaseException
    ) -> None:
        try:
            self.record_model(
                ModelState.FAILED,
                package,
                annotation_fingerprint=fingerprint,
            )
        except Exception as save_error:
            raise RuntimeError(
                f"{error}; could not persist training failure: {save_error}"
            ) from error

    @staticmethod
    def _stop_process_after_monitor_failure(
        process: subprocess.Popen,
    ) -> str | None:
        process_id = getattr(process, "pid", None)
        if process_id is not None and os.name == "nt":
            try:
                result = subprocess.run(
                    ["taskkill.exe", "/PID", str(process_id), "/T", "/F"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as error:
                return f"training worker process tree could not be stopped: {error}"
            if result.returncode != 0:
                output = result.stdout or b""
                detail = (
                    output.decode("utf-8", errors="replace")
                    if isinstance(output, bytes)
                    else str(output)
                ).strip()
                return "training worker process tree could not be stopped" + (
                    f": {detail}" if detail else ""
                )
        elif process_id is not None:
            try:
                os.killpg(process_id, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError as error:
                return f"training worker process group could not be stopped: {error}"
        else:
            try:
                process.terminate()
            except OSError:
                # It may have exited between the last poll and the failure.
                pass

        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if process_id is not None and os.name != "nt":
                try:
                    os.killpg(process_id, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError as error:
                    return f"training worker process group could not be killed: {error}"
            else:
                try:
                    process.kill()
                except OSError as error:
                    return f"training worker could not be stopped: kill failed: {error}"
            try:
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired) as error:
                return f"training worker could not be stopped: {error}"
        except OSError as error:
            return f"training worker could not be reaped: {error}"
        return None

    @staticmethod
    def _publish_training_progress(package, offset, callback) -> int:
        try:
            entries, next_offset = TrainingService.read_training_progress(
                package, offset
            )
        except OSError:
            _logger.exception("Training progress file could not be read")
            return offset
        if entries and callback is not None:
            try:
                callback(entries)
            except Exception:
                _logger.exception("Training progress callback failed")
        return next_offset

    @staticmethod
    def read_training_progress(
        package: Path | str, offset: int = 0
    ) -> tuple[list[dict], int]:
        path = Path(package) / "training_progress.jsonl"
        if not path.is_file():
            return [], offset
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read()
        complete_end = data.rfind(b"\n")
        if complete_end < 0:
            return [], offset
        complete = data[: complete_end + 1]
        entries = []
        for line in complete.splitlines():
            try:
                payload = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                entries.append(payload)
        return entries, offset + len(complete)

    def finalize_training(self, process: subprocess.Popen, package: Path) -> ModelRecord:
        if process.poll() is None:
            raise RuntimeError("Training process is still running")
        result = self._finalize_training_result(process.returncode, package)
        _active_training_packages.pop(package.resolve(), None)
        return result

    def _finalize_training_result(self, returncode: int, package: Path) -> ModelRecord:
        fingerprint = read_training_fingerprint(package)
        reasons = []
        if returncode != 0:
            reasons.append(f"Worker exited with code {returncode}.")
            for relative in (DETECTOR_CHECKPOINT, CLASSIFIER_CHECKPOINT):
                if not is_nonempty_file(package / relative):
                    reasons.append(
                        f"Missing or empty inference checkpoint: {package / relative}"
                    )
        if fingerprint is None:
            reasons.append("Missing or invalid training fingerprint.")
        if returncode == 0 and fingerprint is not None:
            manifest_error = write_model_manifest(package, fingerprint)
            if manifest_error is not None:
                reasons.append(manifest_error)

        state = ModelState.READY if not reasons else ModelState.FAILED
        if reasons:
            self._append_training_log(package, "\n".join(reasons) + "\n")
        metrics = {}
        for name, path in (
            ("detection", package / "detector" / "detector_metrics.json"),
            ("classification", package / "classifier" / "classifier_metrics.json"),
        ):
            if path.is_file():
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, UnicodeError, json.JSONDecodeError):
                    continue
                if not isinstance(payload, dict):
                    continue
                metrics.update(
                    {
                        f"{name}.{key}": value
                        for key, value in payload.items()
                        if key in self._TRAINING_METRIC_KEYS
                        and isinstance(value, (int, float))
                    }
                )
        return self.record_model(
            state,
            package,
            metrics,
            annotation_fingerprint=fingerprint or self.annotation_fingerprint(),
        )

    def annotation_fingerprint(self) -> str:
        return self._snapshot_fingerprint(self._training_snapshot())

    @staticmethod
    def _fingerprint_snapshot(snapshot: list[dict]) -> str:
        payload = json.dumps(
            snapshot,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _append_training_log(package: Path, message: str) -> None:
        try:
            with (package / "training.log").open("ab") as stream:
                stream.write(message.encode("utf-8", errors="replace"))
        except OSError:
            _logger.exception("Could not write training diagnostics to %s", package)

    def _recover_interrupted_training(self) -> None:
        latest = self.models.latest()
        if latest is None or latest.state is not ModelState.TRAINING:
            return
        package = latest.package_path
        if package is not None:
            package = package.resolve()
            if package in _active_training_packages:
                return  # Its owner also owns finalization after process exit.
            # Also recognize workers left running after the GUI exits, including
            # legacy attempts which did not persist a process identifier.
            worker_args = {
                f"{package_name}.workers.{name}"
                for package_name in ("sitetune_stm", "restolo")
                for name in ("train_all", "train_yolo", "train_dino")
            } | {"--sitetune-stm-worker", "--restolo-worker"}
            for process in psutil.process_iter(["cmdline"]):
                try:
                    args = process.info["cmdline"] or []
                    if worker_args.isdisjoint(args):
                        continue
                    index = args.index("--output")
                    output = Path(args[index + 1]).resolve()
                    if output == package or package in output.parents:
                        return
                except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, IndexError):
                    continue
            if (package / "training_complete.txt").is_file():
                self._finalize_training_result(0, package)
                return
            self._append_training_log(package, "Training interrupted. Worker exited before saving complete results. Retrain to continue.\n")
        self.record_model(ModelState.FAILED, latest.package_path,
                          annotation_fingerprint=latest.annotation_fingerprint)

    def status(self) -> TrainingStatus:
        """Return one consistent snapshot of model availability and latest attempt."""
        self._recover_interrupted_training()
        records = self.models.list()
        if not records:
            return TrainingStatus(ModelState.NO_MODEL, None, None)
        current_fingerprint = self.annotation_fingerprint()
        for record in records:
            if (
                record.state is ModelState.READY
                and record.annotation_fingerprint == current_fingerprint
                and not self._classifier_backbone_mismatch(record.package_path)
                and has_valid_model_manifest(
                    record.package_path, current_fingerprint
                )
            ):
                return TrainingStatus(ModelState.READY, record, records[0])

        latest = records[0]
        if latest.state in {ModelState.TRAINING, ModelState.FAILED}:
            state = latest.state
        elif (
            latest.annotation_fingerprint != current_fingerprint
            or self._classifier_backbone_mismatch(latest.package_path)
        ):
            state = ModelState.STALE
        else:
            state = ModelState.FAILED
        return TrainingStatus(state, None, latest)

    def _classifier_backbone_mismatch(self, package: Path | None) -> bool:
        if package is None:
            return False
        manifest = read_model_manifest(package)
        # Invalid packages are handled by has_valid_model_manifest.
        # Historical classifiers without backbone metadata were trained on Tiny.
        return manifest is not None and manifest.get(
            "classifier_backbone", "dinov3-convnext-tiny"
        ) != self.dino_model_dir.name

    def evaluation_model(self) -> ModelRecord | None:
        """Previous ready weights may be previewed after labels or regions change.

        Formal experiment readiness still requires the exact current fingerprint.
        Legacy single-class packages cannot supply user-class predictions.
        """
        for record in self.models.list():
            if record.state is not ModelState.READY or record.package_path is None:
                continue
            manifest = read_model_manifest(record.package_path)
            if (manifest and manifest.get("detector_classes")
                    and has_valid_model_manifest(record.package_path, record.annotation_fingerprint)):
                return record
        return None

    def record_model(
        self,
        state: ModelState,
        package_path: Path | None = None,
        metrics: dict[str, float] | None = None,
        *,
        annotation_fingerprint: str | None = None,
    ) -> ModelRecord:
        return self.models.add(
            ModelRecord(
                annotation_fingerprint=(
                    annotation_fingerprint
                    if annotation_fingerprint is not None
                    else self.annotation_fingerprint()
                ),
                state=state,
                package_path=package_path,
                metrics=metrics or {},
            )
        )
