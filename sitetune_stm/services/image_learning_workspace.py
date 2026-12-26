from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import ImageOps
from PIL.Image import open as open_image

from sitetune_stm.config import AppConfig
from sitetune_stm.data.database import Database
from sitetune_stm.data.repositories import AnnotationRepository, ClassRepository, ModelRepository, ScanRepository, SessionRepository
from sitetune_stm.data.scan_store import ScanStore
from sitetune_stm.domain.scan import Scan, ScanConfig
from sitetune_stm.domain.session import ExperimentSession, SessionScope
from sitetune_stm.services.annotation_service import AnnotationService
from sitetune_stm.services.training_service import TrainingService


class ImageLearningWorkspace:
    """Persistent offline image tests, with no STM service or experiment database."""

    def __init__(self, path: Path, project_root: Path, config: AppConfig) -> None:
        self.path = path.resolve()
        database = self.database = Database(self.path / "image_tests.sqlite")
        sessions = SessionRepository(database)
        available = sessions.list()
        session = available[0] if available else sessions.add(ExperimentSession("Offline images"))
        scope = SessionScope()
        scope.select(session.id)
        self.scans = ScanRepository(database, ScanStore(self.path / "scans"), scope)
        annotations = AnnotationRepository(database, scope)
        models = ModelRepository(database, scope)
        self.annotations = AnnotationService(
            annotations, ClassRepository(database), region_training=True,
            scans=self.scans, dino_model_dir=project_root / config.dino_model_dir,
        )
        self.annotations.ensure_default_classes()
        self.training = TrainingService(
            annotations, models, self.scans, project_root=project_root,
            yolo_checkpoint=config.yolo_checkpoint, dino_model_dir=config.dino_model_dir,
            region_training=True,
        )
        with database.connect() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS image_imports (scan_id TEXT PRIMARY KEY REFERENCES scans(id) ON DELETE CASCADE, name TEXT NOT NULL)")

    def import_image(self, path: Path) -> Scan:
        if path.suffix.lower() == ".npy":
            pixels = np.load(path, allow_pickle=False)
        else:
            with open_image(path) as source:
                source = ImageOps.exif_transpose(source)
                if source.mode not in {"F", "I", "I;16", "I;16B", "L"}:
                    source = source.convert("L")
                pixels = np.asarray(source, dtype=np.float32)
        if (pixels.ndim != 2 or min(pixels.shape) < 1
                or not np.issubdtype(pixels.dtype, np.number) or not np.isrealobj(pixels)):
            raise ValueError("Use a 2D grayscale image or a numeric 2D NPY array")
        if not np.isfinite(pixels).all():
            raise ValueError("Remove NaN and infinite values before importing")
        height, width = pixels.shape
        # Offline image coordinates are pixels, not calibrated STM positions.
        scan = self.scans.add(Scan(ScanConfig(0, 0, 1, 1, width, height, ("Z",)), {"Z": pixels}))
        with self.database.connect() as connection:
            connection.execute("INSERT INTO image_imports VALUES (?, ?)", (scan.id, path.name))
        return scan

    def image_names(self) -> dict[str, str]:
        with self.database.connect() as connection:
            return dict(connection.execute("SELECT scan_id,name FROM image_imports").fetchall())
