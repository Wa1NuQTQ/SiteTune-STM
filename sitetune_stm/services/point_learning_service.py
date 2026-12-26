"""Independent point-head training shared by experiment and image-only workflows."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import pickle
from pathlib import Path
import subprocess
import threading
import time
from uuid import uuid4
from typing import TYPE_CHECKING

import psutil
from zarr.errors import GroupNotFoundError

from sitetune_stm.ai.bias_point_model import BiasPointPredictor, sha256_file
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL
from sitetune_stm.domain.values import integer_at_least
from sitetune_stm.science.bias_point import MIN_POINT_SAMPLES, SUPPORTED_POINT_METHODS
from sitetune_stm.services.training_service import TrainingService, _training_process_options
from sitetune_stm.workers.launcher import worker_command
from sitetune_stm.runtime import application_root

if TYPE_CHECKING:
    from sitetune_stm.services.bias_point_service import BiasPointService
    from sitetune_stm.data.repositories.scans import ScanRepository


class PointLearningService:
    def __init__(self, points: BiasPointService, scans: ScanRepository | None, backbone_dir: Path) -> None:
        self.points = points
        self.scans = scans
        self.backbone_dir = backbone_dir.resolve()
        self._lock = threading.RLock()
        self._predictors: dict[str, BiasPointPredictor] = {}
        self._active: set[str] = set()

    @property
    def database(self):
        return self.points.annotations.database

    def fingerprint(self, class_id: str) -> str:
        return self._labels_fingerprint(self.training_labels(class_id))

    def training_labels(self, class_id: str | None = None) -> list[dict]:
        # Point supervision is confined to one explicitly clicked molecule.
        # Dense detection-region completion only controls detector negatives.
        return self.points.label_snapshot(class_id)

    @staticmethod
    def _labels_fingerprint(labels: list[dict]) -> str:
        # Contours are optional previews, never training labels. A SAM prompt
        # change must not change a manually clicked point's meaning.
        samples = [{k:p[k] for k in ("annotation_id","scan_id","class_id","u","v",
                    "box_x","box_y","box_width","box_height","zarr_path")} for p in labels]
        return hashlib.sha256(json.dumps(samples,sort_keys=True,allow_nan=False).encode()).hexdigest()

    def records(self, class_id: str | None = None) -> list[dict]:
        query, parameters = "SELECT * FROM bias_point_models WHERE session_id=?", (self.points._scope,)
        if class_id is not None:
            query += " AND class_id=?"
            parameters += (class_id,)
        with self.database.connect() as connection:
            rows = connection.execute(query+" ORDER BY created_at DESC, id DESC",parameters).fetchall()
        records = []
        for row in rows:
            package = self.database.model_package_path(
                Path(row["package_path"]), row["session_id"] or "unscoped", "points", row["class_id"]
            )
            records.append({**dict(row), "package_path": str(package), "details": json.loads(row["details_json"])})
        return records

    @staticmethod
    def _worker_alive(record: dict) -> bool:
        identity = record["details"].get("worker",{})
        try:
            process = psutil.Process(identity["pid"])
            return (abs(process.create_time()-identity["created"]) < .01
                    and process.is_running() and process.status() != psutil.STATUS_ZOMBIE
                    and process.cmdline() == identity["command"])
        except (KeyError,psutil.Error):
            return False

    @staticmethod
    def _validate_package(record: dict) -> dict:
        package = Path(record["package_path"])
        manifest = json.loads((package/"point_manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("method") not in SUPPORTED_POINT_METHODS or manifest.get("class_id") != record["class_id"]
                or manifest.get("fingerprint") != record["fingerprint"]
                or manifest.get("checkpoint_sha256") != sha256_file(package/"point_head.pt")):
            raise ValueError("Site model incomplete or inconsistent with the training data")
        return manifest

    def _update(self, record: dict, state: str, **details) -> dict:
        merged = {**record["details"],**details}
        with self.database.connect() as connection:
            connection.execute("UPDATE bias_point_models SET state=?,details_json=? WHERE id=?",
                               (state,json.dumps(merged,ensure_ascii=False,allow_nan=False),record["id"]))
        return {**record,"state":state,"details":merged}

    def _recover_record(self, record: dict) -> dict:
        if record["state"] != "training" or record["id"] in self._active or self._worker_alive(record):
            return record
        try:
            metadata = self._validate_package(record)
        except (OSError,ValueError,KeyError) as error:
            return self._update(record, "failed", error=f"Training process ended · {error}")
        return self._update(record, "ready", metadata=metadata)

    def status(self, class_id: str) -> dict:
        with self._lock:
            records = [self._recover_record(r) for r in self.records(class_id)]
            # A still-running older attempt must not be hidden by a newer row.
            record = next((r for r in records if r["state"] == "training"), records[0] if records else None)
            state = record["state"] if record else "missing"
            if state == "ready" and record["fingerprint"] != self.fingerprint(class_id):
                state = "stale"
            return {"state":state,"samples":len(self.training_labels(class_id)),
                    "labeled":len(self.points.label_snapshot(class_id)),"record":record}

    def active_training(self) -> dict | None:
        for record in self.records():
            if record["state"] == "training":
                record = self._recover_record(record)
                if record["state"] == "training":
                    return record
        return None

    def stop_recovered_training(self) -> None:
        record = self.active_training()
        if record is None:
            return
        if record["id"] in self._active:
            raise RuntimeError("Stop training from the active job")
        try:
            if self._worker_alive(record):
                process = psutil.Process(record["details"]["worker"]["pid"])
                children = process.children(recursive=True)
                for child in reversed(children):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                process.terminate()
                _, alive = psutil.wait_procs([process,*children],timeout=3)
                for child in alive:
                    child.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as error:
            raise RuntimeError(f"Cannot stop site training · {error}") from error
        self._update(record,"failed",error="Site training stopped")

    def train(self, class_id: str, *, epochs: int = 160,
              progress_callback=None, cancel_event: threading.Event | None = None) -> dict:
        """Own and monitor one worker; callers run this method outside the Qt thread."""
        process = None
        record = None
        epochs = integer_at_least(epochs,"Point epochs",1)
        if epochs > 2000:
            raise ValueError("Site training supports up to 2,000 epochs")
        with self._lock:
            if self.active_training() is not None:
                raise ValueError("Site training is already running")
            scope = self.points._scope
            samples = self.training_labels(class_id)
            if len(samples) < MIN_POINT_SAMPLES:
                raise ValueError(f"This class requires at least {MIN_POINT_SAMPLES} valid manual sites")
            if self.scans is None:
                raise ValueError("No raw scans configured for this workspace")
            fingerprint = self._labels_fingerprint(samples)
            run_id = uuid4().hex
            package = self.database.path.resolve().parent/"models"/(scope or "unscoped")/"points"/class_id/run_id
            package.mkdir(parents=True)
            exported = []
            for label in samples:
                try:
                    scan = self.scans.get(label["scan_id"])
                except (OSError, GroupNotFoundError) as error:
                    raise ValueError(f"Cannot read training scan {label['scan_id']} · {error}") from error
                if scan is None:
                    raise ValueError(f"Session lacks the scan for site example {label['scan_id']}")
                if scan.zarr_path is None or not scan.zarr_path.is_dir():
                    raise ValueError("Site training scan missing")
                exported.append({"annotation_id":label["annotation_id"],"scan_id":label["scan_id"],
                    "class_id":class_id,"scan_path":str(scan.zarr_path.resolve()),
                    "channel":ANALYSIS_CHANNEL,"bbox":[label[k] for k in ("box_x","box_y","box_width","box_height")],
                    "point":[label["u"],label["v"]]})
            manifest_path = package/"point_labels.json"
            manifest_path.write_text(json.dumps({"fingerprint":fingerprint,"samples":exported},
                                               ensure_ascii=False,allow_nan=False),encoding="utf-8")
            command = worker_command("train_points","--manifest",str(manifest_path),
                                     "--backbone",str(self.backbone_dir),"--output",str(package),"--epochs",str(epochs))
            if self.points._scope != scope or self.fingerprint(class_id) != fingerprint:
                raise ValueError("Labels or session changed. Retrain.")
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Site training stopped")
            try:
                with self.database.connect() as connection:
                    # Serialize the short launch/registration interval across
                    # service instances, including two windows of the app.
                    connection.execute("BEGIN IMMEDIATE")
                    if connection.execute(
                        "SELECT 1 FROM bias_point_models WHERE session_id=? AND state='training' LIMIT 1",
                        (scope,),
                    ).fetchone() is not None:
                        raise ValueError("Site training is already running")
                    with (package / "training.log").open("w", encoding="utf-8") as log:
                        process = subprocess.Popen(
                            command, cwd=application_root(), stdin=subprocess.DEVNULL,
                            stdout=log, stderr=subprocess.STDOUT, **_training_process_options(),
                        )
                    worker = psutil.Process(process.pid)
                    details = {"worker":{"pid":process.pid,"created":worker.create_time(),"command":worker.cmdline()}}
                    record = {"id":run_id,"session_id":scope,"class_id":class_id,"fingerprint":fingerprint,
                        "created_at":datetime.now(timezone.utc).isoformat(),"state":"training",
                        "package_path":str(package),"details":details}
                    connection.execute("INSERT INTO bias_point_models VALUES (?,?,?,?,?,?,?,?)",
                        (run_id,scope,class_id,record["created_at"],fingerprint,"training",str(package),json.dumps(details)))
                self._active.add(run_id)
            except BaseException:
                if process is not None:
                    TrainingService._stop_process_after_monitor_failure(process)
                raise
        offset = 0
        try:
            while process.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Site training stopped")
                offset = TrainingService._publish_training_progress(package,offset,progress_callback)
                time.sleep(.2)
            TrainingService._publish_training_progress(package,offset,progress_callback)
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Site training stopped")
            if process.returncode:
                log = (package/"training.log").read_text(encoding="utf-8",errors="replace")[-2000:]
                raise RuntimeError(f"Site training failed ({process.returncode}) · {log}")
            metadata = self._validate_package(record)
            self._update(record,"ready",metadata=metadata)
            return metadata
        except BaseException as error:
            cleanup_error = None
            if process.poll() is None:
                cleanup_error = TrainingService._stop_process_after_monitor_failure(process)
            self._update(record,"training" if process.poll() is None else "failed",
                         error=f"{error}; {cleanup_error}" if cleanup_error else str(error))
            raise
        finally:
            with self._lock:
                self._active.discard(record["id"])

    def validate_ready(self, class_id: str) -> dict:
        """Resolve readiness and checkpoint validity before scanning or moving."""
        state = self.status(class_id)
        if state["state"] != "ready":
            messages = {
                "missing": "Train a site model for this class first", "stale": "Site labels changed. Retrain.",
                "training": "Training site model", "failed": "Site training incomplete. Retrain.",
            }
            raise ValueError(messages.get(state["state"], "Site model unavailable"))
        record = state["record"]
        predictor = self._predictors.get(record["id"])
        if predictor is None:
            predictor = BiasPointPredictor(Path(record["package_path"]), self.backbone_dir)
            self._predictors[record["id"]] = predictor
        try:
            self._validate_package(record)
            predictor.validate_model()
        except (OSError, ValueError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
            raise ValueError(f"Site model unavailable. Retrain · {error}") from error
        return record

    def predict(self, class_id: str, image, bbox):
        record = self.validate_ready(class_id)
        predictor = self._predictors[record["id"]]
        result = predictor.predict(image, bbox)
        # A long GPU inference may outlive a label edit or a session switch.
        current = self.status(class_id)
        if (self.points._scope != record["session_id"] or self.fingerprint(class_id) != record["fingerprint"]
                or current["state"] != "ready" or current["record"]["id"] != record["id"]):
            raise ValueError("Site definition changed. Predict again.")
        return result
