from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sitetune_stm.ai.classifier import MoleculeClassifier
from sitetune_stm.config import AppConfig
from sitetune_stm.data.database import Database
from sitetune_stm.data.repositories import (
    AnnotationRepository, ClassRepository, IVSweepRepository, ModelRepository,
    ScanRepository, SessionRepository,
)
from sitetune_stm.data.scan_store import ScanStore
from sitetune_stm.services.annotation_service import AnnotationService
from sitetune_stm.services.comparison_service import ComparisonService
from sitetune_stm.services.experiment_service import ExperimentService
from sitetune_stm.services.history_service import HistoryService
from sitetune_stm.services.inference_service import InferenceService
from sitetune_stm.data.molecule_rectangles import OBB_CHECKPOINT
from sitetune_stm.services.model_package import (
    CLASSIFIER_CHECKPOINT, DETECTOR_CHECKPOINT, has_dino_backbone,
    load_molecule_geometry, supports_dbpe_comparison,
)
from sitetune_stm.device.controller import NanonisConnection, NanonisService
from sitetune_stm.services.scan_service import ScanService
from sitetune_stm.services.session_service import SessionService
from sitetune_stm.services.training_service import TrainingService


@dataclass(frozen=True)
class ApplicationServices:
    """Own service composition without creating Qt widgets or opening the STM."""

    root: Path
    config: AppConfig
    nanonis: NanonisService
    scans: ScanService
    annotations: AnnotationService
    training: TrainingService | None
    history: HistoryService
    sessions: SessionService
    iv_sweeps: IVSweepRepository

    def corral_store(self):
        from sitetune_stm.data.corral import CorralStore

        return CorralStore(self.sessions.sessions.database, self.sessions.current().id)

    def build_corral(self, checkpoint: Path | None = None):
        from sitetune_stm.data.molecule_rectangles import RectangleStore
        from sitetune_stm.science.corral import CorralGeometry
        from sitetune_stm.services.corral import CorralService

        model = None
        if checkpoint is not None:
            approved = RectangleStore(self.sessions.current_models_root() / "corral").checkpoint
            if approved is None or approved.resolve() != Path(checkpoint).resolve():
                raise ValueError("Select the active corral model for this session.")
            model = load_molecule_geometry(approved)
        return CorralService(self.scans, self.nanonis, CorralGeometry(model), self.corral_store())

    def build_experiment(self, package: Path) -> ExperimentService:
        config = self.config
        from sitetune_stm.data.molecule_masks import MaskStore

        pose = None
        classifier = None
        inference = None
        uses_obb = package.name == OBB_CHECKPOINT
        mask_checkpoint = package if uses_obb else MaskStore(self.sessions.current_models_root()).checkpoint
        molecule_masks = load_molecule_geometry(mask_checkpoint) if mask_checkpoint is not None else None
        if uses_obb:
            pose = molecule_masks
        elif package.is_file() and package.name == "pose.pt":
            from sitetune_stm.ai.pose import MoleculeModel

            dino = self.root / config.dino_model_dir
            pose = MoleculeModel(dino if has_dino_backbone(dino) else None)
            pose.load(package)
        else:
            dino = self.root / config.dino_model_dir
            if not has_dino_backbone(dino):
                raise ValueError("Legacy detectors require the original DINOv3 weights. Use the current oriented-box model.")
            classifier = MoleculeClassifier(
                dino,
                package / CLASSIFIER_CHECKPOINT,
                unknown_threshold=config.unknown_threshold,
            )
            inference = InferenceService.from_checkpoint(package / DETECTOR_CHECKPOINT, classifier)
        comparison_model = molecule_masks
        bundled_review = self.root / "assets" / OBB_CHECKPOINT
        comparison_source = ("Built-in DBPE model" if mask_checkpoint is not None
                             and mask_checkpoint.resolve() == bundled_review.resolve() else "Session model")
        if not supports_dbpe_comparison(comparison_model):
            try:
                comparison_model = load_molecule_geometry(bundled_review)
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                raise ValueError(f"Cannot load the two-class model required for I–V review · {error}") from error
            comparison_source = "Built-in DBPE model"
        if not supports_dbpe_comparison(comparison_model):
            raise ValueError("I–V review requires both class 1 (intact) and class 2 (debrominated appearance). Run not prepared.")
        return ExperimentService(
            scan_service=self.scans,
            inference_service=inference,
            pose_model=pose,
            nanonis_service=self.nanonis,
            comparison_service=ComparisonService(
                classifier,
                molecule_model=comparison_model,
                molecule_model_source=comparison_source,
                require_molecule_masks=True,
                target_match_distance=config.target_match_distance,
                unchanged_similarity_threshold=config.unchanged_similarity_threshold,
                changed_similarity_threshold=config.changed_similarity_threshold,
                classification_confidence_threshold=config.classification_confidence_threshold,
            ),
            iv_sweeps=self.iv_sweeps,
            local_detection_fallback_threshold=config.local_detection_fallback_threshold,
            bias_points=self.annotations.bias_points,
        )


def build_services(root: Path, config: AppConfig) -> ApplicationServices:
    nanonis = build_device_service(config)
    data_root = root / config.data_dir
    # Keep existing experiments attached to their original SQLite database.
    legacy_database = data_root / "restolo.db"
    database = Database(legacy_database if legacy_database.is_file() else data_root / "sitetune-stm.db")
    scans = ScanRepository(database, ScanStore(data_root / "scans"))
    annotations = AnnotationRepository(database)
    models = ModelRepository(database)
    iv_sweeps = IVSweepRepository(database)
    sessions = SessionService(
        SessionRepository(database), scans, annotations, models, iv_sweeps=iv_sweeps
    )
    sessions.open_or_create_default()
    from sitetune_stm.data.corral import CorralStore

    nanonis.corral_guard = lambda: CorralStore(database, sessions.current_id).assert_idle()
    dino = root / config.dino_model_dir
    yolo = root / config.yolo_checkpoint
    legacy_training = None
    if yolo.is_file() and has_dino_backbone(dino):
        legacy_training = TrainingService(
            annotations, models, scans, project_root=root,
            yolo_checkpoint=yolo, dino_model_dir=dino, region_training=True,
        )
    return ApplicationServices(
        root=root,
        config=config,
        nanonis=nanonis,
        scans=ScanService(nanonis, scans),
        annotations=AnnotationService(
            annotations, ClassRepository(database), region_training=True,
            scans=scans, dino_model_dir=dino,
        ),
        training=legacy_training,
        history=HistoryService(scans, iv_sweeps),
        sessions=sessions,
        iv_sweeps=iv_sweeps,
    )


def build_device_service(config: AppConfig) -> NanonisService:
    """Compose a disconnected device for both desktop and read-only diagnostics."""
    config.require_supported_endpoint()
    return NanonisService(
        NanonisConnection(
            host=config.host, port=config.port, version=config.nanonis_version,
            iv_live_port=config.iv_live_port, iv_stop_port=config.iv_stop_port,
            scan_timeout_ms=config.scan_timeout_ms,
            move_timeout_s=config.move_timeout_ms / 1000.0,
        ),
    )
