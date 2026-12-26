"""Train YOLO26n-OBB on STM rectangles and project detections into scan coordinates."""

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from pickle import UnpicklingError
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import RLock

import cv2 as cv
import numpy as np

from sitetune_stm.ai.molecule_masks import MaskInstance, normalized_image
from sitetune_stm.data.molecule_masks import EllipseMark
from sitetune_stm.data.molecule_rectangles import (
    DBPE_MOLECULE_CLASSES, OBB_CHECKPOINT, MORPHOLOGIES, RectangleMark, training_selection,
)
from sitetune_stm.domain.annotation import DEFAULT_CLASS_NAMES
from sitetune_stm.domain.pose import PosePrediction
from sitetune_stm.domain.scan import MAP_PIXELS
from sitetune_stm.science.coordinates import box_center_axis
from sitetune_stm.science.leveling import subtract_plane
from sitetune_stm.workers.launcher import worker_command


MIN_UPDATES = 1000
_INPUT = 512
_BATCH = 4
_DUPLICATE_BOX_IOU = 0.80
_FORMAT = "sitetune-yolo26n-obb-v1"
_MORPHOLOGY_FORMAT = "sitetune-yolo26n-obb-v2"
_CATEGORY_FORMAT = "sitetune-yolo26n-obb-v3"
_IMPORT_LOCK = RLock()


def _check_stop(stop):
    if stop.is_set():
        raise InterruptedError("Training stopped.")


def _corners(mark, side):
    if not (0 <= mark.x < side and 0 <= mark.y < side):
        raise ValueError("Molecule center outside the image.")
    if isinstance(mark, RectangleMark):
        if mark.proposal_index is not None:
            # A detected edge molecule can extend beyond the image on either axis.
            # Keep its measured box; the dataset transform pads clipped molecules.
            if max(mark.half_length, mark.half_width) > math.sqrt(2) * side:
                raise ValueError("Predicted edge box exceeds the geometry limit.")
        elif any(value >= side for value in (*mark.axis_tip, *mark.edge_point)):
            raise ValueError("The axis endpoint or side is outside the image.")
        return np.asarray(mark.corners, dtype=np.float64)
    if isinstance(mark, EllipseMark) and max(mark.radius_x, mark.radius_y) <= math.sqrt(2)*side:
        return cv.boxPoints(((mark.x, mark.y), (2*mark.radius_x, 2*mark.radius_y), mark.angle_deg)).astype(np.float64)
    raise ValueError("Use three-point rectangles or legacy ellipses matching the scan size.")


def _image(z, padding, *, negative=False, inference=False):
    if np.ndim(z) != 2 or z.shape[0] != z.shape[1] or z.shape[0] < 16:
        raise ValueError("YOLO requires a square local Z scan.")
    view, valid = normalized_image(subtract_plane(z), allow_flat=negative, check_signal=inference)
    # A single affine transform preserves the original pixel coordinates, including
    # clipped molecules at the edge. Outside the scan is constant unknown background.
    scale = _INPUT / (z.shape[0] * (1 + 2*padding/_INPUT))
    offset = (_INPUT - 1 - (z.shape[0]-1)*scale) / 2
    transform = np.array([[scale, 0., offset], [0., scale, offset]])
    gray = np.uint8(np.rint(view * 255))
    image = cv.warpAffine(gray, transform, (_INPUT, _INPUT), borderValue=128)
    return image, valid, scale, offset


def _write_dataset(examples, root, stop, on_status, *, classes):
    if not examples or not any(marks for _, marks in examples):
        raise ValueError("Finish labeling a cell with at least one molecule.")
    polygons = []
    class_ids = {name: i for i, name in enumerate(classes)}
    padding = 2
    for z, marks in examples:
        _check_stop(stop)
        if np.ndim(z) != 2 or z.shape[0] != z.shape[1] or z.shape[0] < 16:
            raise ValueError("YOLO requires a square Z scan matching the labels.")
        side = z.shape[0]
        corners = np.array([_corners(m, side) for m in marks]).reshape(-1, 4, 2)
        if corners.size:
            overflow = max(0., -corners.min(), corners.max() - (side-1))
            padding = max(padding, math.ceil(overflow * _INPUT / side) + 2)
        polygons.append(corners)
    images, labels = root / "images", root / "labels"
    images.mkdir()
    labels.mkdir()
    for index, ((z, marks), corners) in enumerate(zip(examples, polygons, strict=True)):
        _check_stop(stop)
        on_status(f"Preparing YOLO images · {index + 1}/{len(examples)}")
        gray, valid, scale, offset = _image(z, padding, negative=not marks)
        for mark in marks:
            if not valid[min(round(mark.y), len(z)-1), min(round(mark.x), len(z)-1)]:
                raise ValueError(f"Invalid Z at a molecule center in cell {index+1}.")
        points = corners * scale + offset
        # A numbered class can encode orientation, so retain the acquired scan axes.
        rows = [f"{class_ids[mark.category]} " + " ".join(f"{v/_INPUT:.8f}" for v in quad.ravel())
                for mark, quad in zip(marks, points, strict=True)]
        name = f"grid-{index}"
        ok, png = cv.imencode(".png", gray)
        if not ok:
            raise OSError("Cannot write a YOLO training image.")
        (images / f"{name}.png").write_bytes(png.tobytes())
        (labels / f"{name}.txt").write_text("\n".join(rows), encoding="ascii")
    return padding


@dataclass(frozen=True, eq=False)
class RectangleObservation:
    corners: np.ndarray
    score: float
    morphology: str | None
    category: str | None = None


@dataclass(frozen=True, eq=False)
class OrientedBoxInstance(MaskInstance):
    corners: np.ndarray
    center: np.ndarray
    morphology: str | None = None
    category: str | None = None


@dataclass(frozen=True)
class OrientedBoxPose(PosePrediction):
    corners: tuple[tuple[float, float], ...]
    morphology: str | None = None
    category: str | None = None


def _open_local_yolo(path):
    # Ultralytics 8.4 checks Internet connectivity during its first import.
    # Scope its offline switch to loading the local package and checkpoint.
    with _IMPORT_LOCK:
        previous = os.environ.get("YOLO_OFFLINE")
        os.environ["YOLO_OFFLINE"] = "true"
        try:
            from ultralytics import YOLO
            return YOLO(str(path))
        finally:
            if previous is None:
                del os.environ["YOLO_OFFLINE"]
            else:
                os.environ["YOLO_OFFLINE"] = previous


def _local_predictor(*args, **kwargs):
    from ultralytics.models.yolo.obb import OBBPredictor
    from ultralytics.utils.callbacks import get_default_callbacks

    predictor = OBBPredictor(*args, **kwargs)
    # A different detector may have imported Ultralytics online earlier. Keep
    # this predictor's per-scan callbacks local in either case.
    predictor.callbacks = get_default_callbacks()
    return predictor


def _duplicate_box(first, second):
    # Use the rotated polygons: different molecules can meet at a node.
    intersection, _ = cv.intersectConvexConvex(first, second)
    union = cv.contourArea(first) + cv.contourArea(second) - intersection
    return intersection >= _DUPLICATE_BOX_IOU * union


def _yolo_names(classes):
    if not classes:
        return {0: "molecule"}
    return dict(enumerate(classes))


def _training_schedule(views, minimum_updates):
    batches_per_epoch = math.ceil(views / _BATCH)
    epochs = math.ceil(minimum_updates / batches_per_epoch)
    return epochs, epochs * batches_per_epoch


def _classes_match_format(model_format, classes):
    if not isinstance(classes, list) or any(not isinstance(name, str) or not name.strip() for name in classes):
        return False
    if len(set(classes)) != len(classes):
        return False
    if model_format == _CATEGORY_FORMAT:
        return bool(classes) and all(name in DEFAULT_CLASS_NAMES for name in classes)
    if model_format == _MORPHOLOGY_FORMAT:
        return classes == list(MORPHOLOGIES)
    return model_format == _FORMAT and not classes


class MoleculeOBBModel:
    geometry_kind = "oriented_box"

    def __init__(self, path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            self._model = _open_local_yolo(path.resolve())
        except (AttributeError, KeyError, TypeError, EOFError, RuntimeError, UnpicklingError) as error:
            raise ValueError("Cannot parse the YOLO oriented-box checkpoint.") from error
        meta = self._model.ckpt.get("sitetune_obb", {})
        model_format = meta.get("format")
        corral_full_frame = meta.get("corral_full_frame", False)
        self.supports_morphology = model_format == _MORPHOLOGY_FORMAT
        classes = meta.get("classes", [])
        if (not _classes_match_format(model_format, classes)
                or self._model.task != "obb" or self._model.names != _yolo_names(classes)
                or type(meta.get("padding")) is not int
                or not 0 <= meta["padding"] <= 2*_INPUT
                or type(corral_full_frame) is not bool):
            raise ValueError("This YOLO checkpoint is incompatible with SiteTune-STM.")
        self.categories = tuple(classes) if model_format == _CATEGORY_FORMAT else ()
        self.padding = meta["padding"]
        self.corral_full_frame = corral_full_frame
        self.model_id = sha256(path.read_bytes()).hexdigest()
        self._lock = RLock()
        self._recent = []

    def predict_rectangles(self, z):
        return [(obs.corners, obs.score) for obs in self.predict_observations(z)]

    def predict_observations(self, z):
        # The same immutable Scan is used for positioning and for both post-scan
        # comparisons. Never reuse results for writable buffers or array views.
        cacheable = isinstance(z, np.ndarray) and z.flags.owndata and not z.flags.writeable
        with self._lock:
            if cacheable:
                for image, observations in self._recent:
                    if image is z:
                        return list(observations)
            result = self._infer(z)
            if cacheable:
                for obs in result:
                    obs.corners.setflags(write=False)
                self._recent = [(z, tuple(result)), *self._recent[:1]]
            return result

    def _infer(self, z):
        gray, valid, scale, offset = _image(z, self.padding, inference=True)
        obb = self._model.predict(cv.cvtColor(gray, cv.COLOR_GRAY2BGR), imgsz=_INPUT, conf=.25,
                                  predictor=_local_predictor, verbose=False, save=False)[0].obb
        quads = (obb.xyxyxyxy.detach().cpu().numpy() - offset) / scale
        scores = obb.conf.detach().cpu().numpy()
        class_ids = obb.cls.detach().cpu().numpy()
        result = []
        for corners, score, class_id in zip(quads, scores, class_ids, strict=True):
            if not np.isfinite(corners).all() or not 0 <= score <= 1 or cv.contourArea(corners) <= 0:
                continue
            x, y = corners.mean(axis=0)
            if 0 <= x < len(z) and 0 <= y < len(z) and valid[min(round(y),len(z)-1), min(round(x),len(z)-1)]:
                morphology = MORPHOLOGIES[int(class_id)] if self.supports_morphology else None
                category = self.categories[int(class_id)] if self.categories else None
                result.append(RectangleObservation(corners, float(score), morphology, category))
        kept = []
        for obs in sorted(result, key=lambda item: -item.score):
            if not any(_duplicate_box(obs.corners, previous.corners) for previous in kept):
                kept.append(obs)
        return kept

    def predict_poses(self, z):
        # Archives include 256 px scans. predict_observations maps back to native pixels.
        if np.shape(z) not in ((256, 256), (MAP_PIXELS, MAP_PIXELS)):
            raise ValueError("Positioning requires a 256 × 256 or 512 × 512 local Z scan.")
        poses = []
        for obs in self.predict_observations(z):
            corners = obs.corners
            (x, y), (dx, dy) = box_center_axis(corners)
            vertices = tuple((float(u), float(v)) for u, v in corners)
            poses.append(OrientedBoxPose(float(x), float(y), math.degrees(math.atan2(dy, dx)),
                                         obs.score, vertices, obs.morphology, obs.category))
        return poses

    def predict_instances(self, z):
        instances = []
        for obs in self.predict_observations(z):
            corners = obs.corners
            support = np.zeros(z.shape, np.uint8)
            cv.fillConvexPoly(support, np.rint(corners*16).astype(np.int32), 1, shift=4)
            # Keep the geometric area; comparison measures the fraction with valid Z separately.
            mask = support.astype(bool)
            if mask.any():
                instances.append(OrientedBoxInstance(mask, obs.score, corners, corners.mean(axis=0),
                                                     obs.morphology, obs.category))
        return instances


def train_obb(examples, output, stop, on_status, *, weights, on_loss=None, min_updates=MIN_UPDATES,
              corral_full_frame=False, training_classes=DBPE_MOLECULE_CLASSES):
    _check_stop(stop)
    if type(min_updates) is not int or min_updates < 1:
        raise ValueError("YOLO training steps must be a positive integer.")
    weights = Path(weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Local YOLO26n-OBB weights missing · {weights}")
    examples = list(examples)
    grids = {i: marks for i, (_, marks) in enumerate(examples)}
    selected, classes = training_selection(grids, classes=training_classes)
    if not classes:
        raise ValueError("Finish a frame with at least one classified molecule.")
    on_status(f"{len(classes)} classes · Using {len(selected)}/{len(grids)} complete cells")
    examples = [(examples[i][0], marks) for i, marks in selected.items()]
    with TemporaryDirectory(prefix="sitetune-obb-") as tmp:
        root = Path(tmp)
        padding = _write_dataset(examples, root, stop, on_status, classes=classes)
        job = {"weights": str(weights), "min_updates": min_updates, "views": len(examples),
               "padding": padding, "classes": classes, "corral_full_frame": corral_full_frame}
        (root / "job.json").write_text(json.dumps(job), encoding="utf-8")
        cfg = root / "ultralytics"
        cfg.mkdir()
        env = dict(os.environ, YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(cfg),
                   PYTHONUTF8="1", PYTHONUNBUFFERED="1", WANDB_MODE="disabled", MPLCONFIGDIR=str(root/"mpl"))
        env["PYTHONPATH"] = os.pathsep.join((str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH", "")))
        command = worker_command("train_obb", str(root))
        _, total = _training_schedule(len(examples), min_updates)
        on_status(f"Starting YOLO26n-OBB · {total} updates")
        log = root / "training.log"
        progress = root / "progress.jsonl"
        progress.touch()
        with log.open("wb") as stream, progress.open(encoding="utf-8") as events:
            process = subprocess.Popen(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                while True:
                    _check_stop(stop)
                    code = process.poll()
                    while True:
                        position = events.tell()
                        line = events.readline()
                        if not line.endswith("\n"):
                            events.seek(position)
                            break
                        event = json.loads(line)
                        on_status(f"YOLO update {event['step']}/{event['steps']} · Epoch {event['epoch']}/{event['epochs']}"
                                  f" · Loss {event['loss']:.3f}")
                        if on_loss is not None:
                            on_loss(event["step"], event["loss"])
                    if code is not None:
                        break
                    stop.wait(.2)
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()
        if code:
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 4000))
                reason = stream.read().decode("utf-8", errors="replace").strip().splitlines()
            raise RuntimeError(f"YOLO training failed · {reason[-1] if reason else code}")
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as tmp_model:
            staging = Path(tmp_model.name)
        try:
            shutil.copyfile(root / OBB_CHECKPOINT, staging)
            _check_stop(stop)
            staging.replace(output)
        finally:
            staging.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    from sitetune_stm.workers.train_obb import fit

    fit(Path(sys.argv[1]))
