"""Three manual clicks shared by pose and boundary training."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from uuid import UUID, uuid4

from sitetune_stm.data.annotation_files import grid_label_path, write_json
from sitetune_stm.domain.annotation import DEFAULT_CLASS_NAMES

# Stable YOLO class order in morphology-aware checkpoints.
MORPHOLOGIES = ("intact", "damaged")
DBPE_MOLECULE_CLASSES = ("1", "2")
OBB_CHECKPOINT = "molecule_obb.pt"


@dataclass(frozen=True)
class RectangleMark:
    x: float
    y: float
    axis_tip: tuple[float, float]
    edge_point: tuple[float, float]
    morphology: str | None = None
    proposal_index: int | None = None
    category: str | None = None

    def __post_init__(self):
        for name in ("axis_tip", "edge_point"):
            point = getattr(self, name)
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError("A label point needs two pixel coordinates.")
            object.__setattr__(self, name, tuple(map(float, point)))
        object.__setattr__(self, "x", float(self.x))
        object.__setattr__(self, "y", float(self.y))
        coords = self.x, self.y, *self.axis_tip, *self.edge_point
        if not all(math.isfinite(value) for value in coords) or min(self.x, self.y) < 0:
            raise ValueError("Use finite coordinates and a center inside the image.")
        if self.proposal_index is None and min(coords) < 0:
            raise ValueError("Click coordinates cannot be negative.")
        if self.morphology is not None and self.morphology not in MORPHOLOGIES:
            raise ValueError("Unknown morphology.")
        if self.category is not None and self.category not in DEFAULT_CLASS_NAMES:
            raise ValueError("Select a class from 1 to 10.")
        if self.proposal_index is not None and (type(self.proposal_index) is not int or self.proposal_index < 0):
            raise ValueError("Invalid prediction ID.")
        if self.half_length < 1 or self.half_width < 1:
            raise ValueError("Half-length and perpendicular half-width must each be at least one pixel.")
        if self.half_width > self.half_length and not math.isclose(self.half_width, self.half_length):
            raise ValueError("Width exceeds length. Click the side again.")

    @classmethod
    def from_points(cls, center, axis_tip, edge_point, *, morphology=None, category=None):
        return cls(*center, axis_tip, edge_point, morphology, category=category)

    @property
    def half_length(self):
        return math.hypot(self.axis_tip[0] - self.x, self.axis_tip[1] - self.y)

    @property
    def half_width(self):
        dx, dy = self.axis_tip[0] - self.x, self.axis_tip[1] - self.y
        return abs(dx * (self.edge_point[1] - self.y) - dy * (self.edge_point[0] - self.x)) / self.half_length

    @property
    def angle_deg(self):
        return math.degrees(math.atan2(self.axis_tip[1] - self.y, self.axis_tip[0] - self.x)) % 180

    @property
    def corners(self):
        dx, dy = self.axis_tip[0] - self.x, self.axis_tip[1] - self.y
        scale = self.half_width / self.half_length
        wx, wy = -dy * scale, dx * scale
        return tuple((self.x + a * dx + b * wx, self.y + a * dy + b * wy)
                     for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1)))


def training_selection(grids, *, classes=DEFAULT_CLASS_NAMES):
    """Keep fully classified frames, including backgrounds with no in-scope molecules."""
    selected = {key: [mark for mark in marks if mark.category in classes] for key, marks in grids.items()
                if all(getattr(mark, "category", None) in DEFAULT_CLASS_NAMES for mark in marks)}
    present = {mark.category for marks in selected.values() for mark in marks}
    return selected, tuple(name for name in classes if name in present)


class RectangleStore:
    def __init__(self, session_models_root: Path):
        self.root = Path(session_models_root) / "molecule_rectangles"
        self.active = self.root / "current.json"

    def read_labels(self) -> tuple[dict[str, list[RectangleMark]], set[str]]:
        marks = {}
        completed = set()
        for path in (self.root / "labels").glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                key = record["scan_id"]
                if (grid_label_path(path.parent, key) != path or type(record["complete"]) is not bool
                        or not isinstance(record["rectangles"], list)):
                    raise ValueError("Invalid cell ID or label format")
                marks[key] = [RectangleMark(**mark) for mark in record["rectangles"]]
                if record["complete"]:
                    completed.add(key)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Cannot read rectangle labels for {path.name} · {error}") from error
        return marks, completed

    def save_grid(self, scan_id: str, marks: list[RectangleMark], *, complete: bool) -> None:
        if not all(isinstance(mark, RectangleMark) for mark in marks) or type(complete) is not bool:
            raise ValueError("Invalid rectangle or completion state.")
        path = grid_label_path(self.root / "labels", scan_id)
        rectangles = [asdict(mark) for mark in marks]
        for record in rectangles:
            if record["morphology"] is None:
                del record["morphology"]
            if record["proposal_index"] is None:
                del record["proposal_index"]
            if record["category"] is None:
                del record["category"]
        write_json(path, {"scan_id": scan_id, "complete": complete, "rectangles": rectangles})

    def remove_grid(self, scan_id: str) -> None:
        grid_label_path(self.root / "labels", scan_id).unlink(missing_ok=True)

    @property
    def reference_checkpoint(self) -> Path | None:
        """External weights for visual preview only, independent of trained-model publication."""
        origin = self.root / "reference" / "origin.json"
        if not origin.exists():
            return None
        model = origin.with_name(OBB_CHECKPOINT)
        metadata = json.loads(origin.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or sha256(model.read_bytes()).hexdigest() != metadata.get("sha256"):
            raise ValueError("Reference model fingerprint mismatch.")
        return model

    def completed_grids(self):
        marks, completed = self.read_labels()
        return {key: marks[key] for key in sorted(completed)}

    def training_snapshot(self, *, classes=None):
        """A completed rectangle grid supersedes that grid's former ellipse targets."""
        from sitetune_stm.data.molecule_masks import MaskStore

        ellipses, completed, _ = MaskStore(self.root.parent).read_labels()
        training = {key: ellipses[key] for key in sorted(completed)}
        training.update(self.completed_grids())
        if classes is not None:
            training, _ = training_selection(training, classes=classes)
        geometry = {}
        typed = False
        for key, values in training.items():
            boxes = []
            for m in values:
                if isinstance(m, RectangleMark):
                    a, b = m.half_length, m.half_width
                else:
                    a, b = m.radius_x, m.radius_y
                angle = m.angle_deg if a >= b else (m.angle_deg + 90) % 180
                box = (m.x, m.y, max(a, b), min(a, b), angle)
                if isinstance(m, RectangleMark) and m.morphology is not None:
                    typed = True
                    box += (m.morphology,)
                if isinstance(m, RectangleMark) and m.category is not None:
                    # Keep category distinct from legacy morphology even for identical text.
                    box += ("category", m.category)
                boxes.append(box)
            geometry[key] = sorted(boxes)
        # Preserve the exact v1 fingerprint for geometry-only archives.
        snapshot = {"classes": MORPHOLOGIES, "grids": geometry} if typed else geometry
        if classes is not None:
            snapshot = {"training_classes": classes, "grids": geometry}
        fingerprint = sha256(json.dumps(snapshot, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return training, fingerprint

    def new_checkpoint(self):
        return self.root / "runs" / uuid4().hex / OBB_CHECKPOINT

    def publish(self, checkpoint: Path, fingerprint: str, *, classes=None):
        path = Path(checkpoint)
        if (path != self.root / "runs" / path.parent.name / OBB_CHECKPOINT
                or UUID(path.parent.name).hex != path.parent.name or not path.is_file() or not path.stat().st_size):
            raise ValueError("Invalid YOLO oriented-box weights.")
        if self.training_snapshot(classes=classes)[1] != fingerprint:
            raise ValueError("Completed labels changed. Retrain the model.")
        record = {"run": path.parent.name, "annotations": fingerprint}
        if classes is not None:
            record["training_classes"] = list(classes)
        write_json(self.active, record)

    def _imported_checkpoint_hash(self, record) -> str | None:
        origin = record.get("origin")
        if not isinstance(origin, dict) or origin.get("kind") != "iv_review_class1_copy":
            return None
        hashes = (origin.get("source_sha256"), origin.get("checkpoint_sha256"))
        if (self.root.parent.name != "corral"
                or origin.get("trained_on_corral_annotations") is not False
                or origin.get("source_categories") != ["1", "2"]
                or origin.get("retained_categories") != ["1"]
                or origin.get("removed_categories") != ["2"]
                or origin.get("method") != "prune_classification_outputs"
                or any(not isinstance(value, str) or len(value) != 64
                       or any(char not in "0123456789abcdef" for char in value) for value in hashes)):
            raise ValueError("Invalid source or fingerprint for the imported corral model.")
        return hashes[1]

    @property
    def checkpoint(self) -> Path | None:
        return self._checkpoint(require_current=True)

    @property
    def proposal_checkpoint(self) -> Path | None:
        """A previous model may propose editable labels but may not drive a new experiment."""
        return self._checkpoint(require_current=False)

    def _checkpoint(self, *, require_current: bool) -> Path | None:
        try:
            record = json.loads(self.active.read_text(encoding="utf-8"))
            run_id = UUID(record["run"]).hex
            fingerprint = record["annotations"]
            if run_id != record["run"] or not isinstance(fingerprint, str):
                raise ValueError("Invalid model index format.")
            classes = record.get("training_classes")
            if classes is not None and (not isinstance(classes, list) or not classes
                                        or any(name not in DEFAULT_CLASS_NAMES for name in classes)):
                raise ValueError("Invalid training classes.")
        except FileNotFoundError:
            return None
        except (ValueError, AttributeError, KeyError, TypeError) as exc:
            raise ValueError("Invalid YOLO oriented-box index.") from exc
        imported_hash = self._imported_checkpoint_hash(record)
        # An independent imported model was not trained on the local labels.
        # Keep their activation snapshot for audit, without making edits invalidate it.
        if require_current and imported_hash is None and fingerprint != self.training_snapshot(classes=classes)[1]:
            return None
        path = self.root / "runs" / run_id / OBB_CHECKPOINT
        if not path.is_file() or not path.stat().st_size:
            raise ValueError("Session YOLO weights missing.")
        if imported_hash is not None and sha256(path.read_bytes()).hexdigest() != imported_hash:
            raise ValueError("Imported corral weights changed after activation.")
        return path
