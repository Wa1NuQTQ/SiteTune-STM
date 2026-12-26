"""Annotation snapshots and versioned pose heads for one sample session."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID, uuid4

from sitetune_stm.data.annotation_files import write_json
from sitetune_stm.data.molecule_rectangles import RectangleStore
from sitetune_stm.domain.pose import PoseMark, PoseWindow


def _training_fingerprint(marks):
    # Drawing lengths do not enter the center/axis targets.
    training = {key: [{"x": mark.x, "y": mark.y, "angle_deg": mark.angle_deg} for mark in values]
                for key, values in marks.items()}
    return sha256(json.dumps(training, sort_keys=True, allow_nan=False).encode()).hexdigest()


class PoseStore:
    """Keep new center/axis labels separate from historical box annotations."""

    def __init__(self, session_models_root: Path):
        self.root = Path(session_models_root) / "pose"
        self.labels = self.root / "annotations.json"
        self.active = self.root / "current.json"
        self.rectangles = RectangleStore(session_models_root)

    def read_labels(self) -> tuple[dict[str, list[PoseMark]], set[str], PoseWindow | None, str]:
        try:
            data = self.labels.read_bytes()
        except FileNotFoundError:
            return {}, set(), None, ""
        try:
            payload = json.loads(data)
            window = None
            completed: set[str] = set()
            format_version = payload.get("format", 1)
            if payload.get("format") in (2, 3):
                if payload["format"] == 3:
                    ids = payload["completed"]
                    if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
                        raise ValueError("Invalid completed cell ID")
                    completed = set(ids)
                region = payload.get("window")
                window = PoseWindow(**region) if region is not None else None
                payload = payload["marks"]
            marks = {scan_id: [PoseMark(**mark) for mark in values] for scan_id, values in payload.items()}
            self._check_window(marks, window)
            if not completed.issubset(marks):
                raise ValueError("Completed cell has no labels")
        except (AttributeError, KeyError, TypeError, ValueError, UnicodeError) as error:
            raise ValueError("Invalid center and axis labels.") from error
        # A draft in a different grid must not invalidate a trained model.
        # Preserve the byte fingerprint used by published v1/v2 checkpoints.
        if format_version == 3:
            fingerprint = _training_fingerprint({key: marks[key] for key in completed})
        else:
            fingerprint = sha256(data).hexdigest()
        return marks, completed, window, fingerprint

    def training_snapshot(self) -> tuple[dict[str, list[PoseMark]], str]:
        marks, completed, _, fingerprint = self.read_labels()
        return {key: marks[key] for key in sorted(completed)}, fingerprint

    @staticmethod
    def _check_window(marks: dict[str, list[PoseMark]], window: PoseWindow | None) -> None:
        if window is not None and any(
            not window.contains(mark.x, mark.y) for values in marks.values() for mark in values
        ):
            raise ValueError("Center outside the confirmed region.")

    def save_grid(self, scan_id: str, marks: list[PoseMark], *, complete: bool) -> None:
        all_marks, completed, _, _ = self.read_labels()
        all_marks[scan_id] = list(marks)
        if complete:
            completed.add(scan_id)
        else:
            completed.discard(scan_id)
        payload = {"format": 3, "completed": sorted(completed),
                   "marks": {key: [asdict(mark) for mark in values] for key, values in all_marks.items()}}
        write_json(self.labels, payload)

    def fingerprint(self) -> str:
        return self.training_snapshot()[1]

    def new_checkpoint(self) -> Path:
        return self.root / "runs" / uuid4().hex / "pose.pt"

    def publish(self, checkpoint: Path, annotations_fingerprint: str) -> None:
        if self.fingerprint() != annotations_fingerprint:
            raise ValueError("Labels changed during training. Model not activated.")
        if (checkpoint != self.root / "runs" / checkpoint.parent.name / "pose.pt"
                or not checkpoint.is_file() or checkpoint.stat().st_size == 0
                or UUID(checkpoint.parent.name).hex != checkpoint.parent.name):
            raise ValueError("Positioning model incomplete.")
        write_json(self.active, {"run": checkpoint.parent.name, "annotations": annotations_fingerprint})

    @property
    def checkpoint(self) -> Path | None:
        if self.rectangles.active.is_file() or self.rectangles.completed_grids():
            return self.rectangles.checkpoint
        payload = self._read(self.active)
        if not isinstance(payload, dict) or payload.get("annotations") != self.fingerprint():
            return None
        try:
            run = UUID(payload["run"]).hex
        except (KeyError, AttributeError, ValueError, TypeError):
            return None
        path = self.root / "runs" / run / "pose.pt"
        return path if path.is_file() else None

    @staticmethod
    def _read(path: Path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (ValueError, UnicodeError) as error:
            raise ValueError(f"Cannot read {path.name}.") from error
