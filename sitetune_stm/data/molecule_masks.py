"""Legacy ellipse annotations and the session's boundary training samples and model."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from uuid import UUID, uuid4

from sitetune_stm.data.annotation_files import grid_label_path, write_json
from sitetune_stm.data.molecule_rectangles import RectangleStore


@dataclass(frozen=True)
class EllipseMark:
    """Center and semi-axes in image pixels. Positive angle turns from +u toward +v."""
    x: float
    y: float
    radius_x: float
    radius_y: float
    angle_deg: float

    def __post_init__(self):
        for name in ("x", "y", "radius_x", "radius_y", "angle_deg"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError("Ellipse coordinates and radii must be finite.")
            object.__setattr__(self, name, value)
        if min(self.x, self.y) < 0 or min(self.radius_x, self.radius_y) < 1:
            raise ValueError("Keep the center inside the image. Each radius must be at least one pixel.")
        object.__setattr__(self, "angle_deg", self.angle_deg % 180)


def _training_fingerprint(marks):
    training = {key: [asdict(mark) for mark in values] for key, values in marks.items()}
    return sha256(json.dumps(training, sort_keys=True).encode()).hexdigest()


class MaskStore:
    def __init__(self, session_models_root: Path):
        self.root = Path(session_models_root) / "molecule_masks"
        self.active = self.root / "current.json"
        self.rectangles = RectangleStore(session_models_root)

    def read_labels(self):
        marks = {}
        complete = set()
        for path in (self.root / "labels").glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                key = record["scan_id"]
                if (self._label_path(key) != path or type(record["complete"]) is not bool
                        or not isinstance(record["ellipses"], list)):
                    raise ValueError("Invalid cell ID or label format")
                marks[key] = [EllipseMark(**ellipse) for ellipse in record["ellipses"]]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Cannot read boundary labels for {path.name} · {exc}") from exc
            if record["complete"]:
                complete.add(key)
        fingerprint = _training_fingerprint({key: marks[key] for key in complete})
        return marks, complete, fingerprint

    def _label_path(self, scan_id):
        return grid_label_path(self.root / "labels", scan_id)

    def save_grid(self, scan_id, marks, *, complete):
        write_json(self._label_path(scan_id), {"scan_id": scan_id, "ellipses": [asdict(e) for e in marks],
                                               "complete": bool(complete)})

    def training_snapshot(self):
        marks, completed, fingerprint = self.read_labels()
        return {key: marks[key] for key in sorted(completed)}, fingerprint

    def new_checkpoint(self):
        return self.root / "runs" / uuid4().hex / "mask.pt"

    def publish(self, checkpoint, annotations_fingerprint):
        path = Path(checkpoint)
        if (not path.is_file() or path.stat().st_size == 0
                or path != self.root / "runs" / path.parent.name / "mask.pt"
                or UUID(path.parent.name).hex != path.parent.name):
            raise ValueError("Invalid boundary model path.")
        if self.training_snapshot()[1] != annotations_fingerprint:
            raise ValueError("Labels changed. Retrain the boundary model.")
        write_json(self.active, {"run": path.parent.name, "file": path.name, "annotations": annotations_fingerprint})

    @property
    def checkpoint(self):
        if self.rectangles.active.is_file() or self.rectangles.completed_grids():
            return self.rectangles.checkpoint
        try:
            active = json.loads(self.active.read_text(encoding="utf-8"))
            run = UUID(active["run"]).hex
            trained_on = active["annotations"]
            # Older sessions stored a random forest and only recorded its run ID.
            filename = active.get("file", "mask.yml.gz")
            if filename not in ("mask.pt", "mask.yml.gz"):
                raise ValueError("Unknown boundary model file")
        except FileNotFoundError:
            return None
        except (KeyError, ValueError, AttributeError, TypeError) as exc:
            raise ValueError("Invalid boundary model index.") from exc
        if trained_on != self.training_snapshot()[1]:
            return None
        path = self.root / "runs" / run / filename
        if not path.is_file():
            raise ValueError("Boundary weights missing.")
        return path
