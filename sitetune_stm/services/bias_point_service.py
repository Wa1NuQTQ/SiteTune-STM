from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from sitetune_stm.data.repositories.annotations import AnnotationRepository
from sitetune_stm.data.repositories.scans import ScanRepository
from sitetune_stm.domain.annotation import Annotation, BoundingBox
from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.domain.scan import Scan, ScanConfig
from sitetune_stm.domain.values import finite_float
from sitetune_stm.science.bias_point import PointLocalizationError


class BiasPointService:
    """Shared geometric placement, manual examples and historical learned points."""

    def __init__(self, annotations: AnnotationRepository, *,
                 scans: ScanRepository | None = None, region_training: bool = False,
                 dino_model_dir: Path | str = "assets/models/dinov3-convnext-tiny") -> None:
        self.annotations = annotations
        self.region_training = region_training
        from sitetune_stm.services.point_learning_service import PointLearningService
        self.learning = PointLearningService(self, scans, Path(dino_model_dir))

    @property
    def _scope(self) -> str:
        return self.annotations.session_id or ""

    def list(self) -> list[dict]:
        with self.annotations.database.connect() as connection:
            rows = connection.execute(
                """SELECT p.* FROM bias_points p
                   JOIN annotations a ON a.id = p.annotation_id AND a.class_id = p.class_id
                   JOIN scans s ON s.id = a.scan_id
                   WHERE p.session_id = ? AND (? = '' OR s.session_id = ?)
                   ORDER BY p.class_id""", (self._scope, self._scope, self._scope),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_for_class(self, class_id: str) -> dict | None:
        return next((item for item in self.list() if item["class_id"] == class_id), None)

    def placement_settings(self) -> dict:
        with self.annotations.database.connect() as connection:
            row = connection.execute(
                "SELECT method,offset,unit FROM bias_point_settings WHERE session_id=?",
                (self._scope,),
            ).fetchone()
        return dict(row) if row is not None else {"method": "centroid_pca", "offset": .6, "unit": "nm"}

    def set_placement_settings(self, *, method: str, offset: float, unit: str) -> None:
        if method not in {"centroid_pca", "learned"}:
            raise ValueError("Unsupported site method")
        if unit not in {"nm", "px"}:
            raise ValueError("Use nm or px for offset")
        distance = finite_float(offset, "Offset")
        with self.annotations.database.connect() as connection:
            connection.execute(
                """INSERT INTO bias_point_settings(session_id,method,offset,unit) VALUES (?,?,?,?)
                   ON CONFLICT(session_id) DO UPDATE SET
                   method=excluded.method,offset=excluded.offset,unit=excluded.unit""",
                (self._scope, method, distance, unit),
            )

    def uses_geometry(self) -> bool:
        return self.placement_settings()["method"] == "centroid_pca"

    def calibrated_scan_config(self, scan: Scan) -> ScanConfig | None:
        # Imported PNG/NPY images use a placeholder 1 m field, never a calibration.
        with self.annotations.database.connect() as connection:
            imports = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='image_imports'"
            ).fetchone()
            if imports is not None and connection.execute(
                "SELECT 1 FROM image_imports WHERE scan_id=?", (scan.id,),
            ).fetchone() is not None:
                return None
        return scan.config

    @property
    def signature(self) -> str:
        settings = self.placement_settings()
        if settings["method"] == "centroid_pca":
            from sitetune_stm.science.centroid_point import CENTROID_POINT_METHOD
            definition = [self._scope, CENTROID_POINT_METHOD, settings]
            return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
        with self.annotations.database.connect() as connection:
            models = [dict(r) for r in connection.execute(
                "SELECT id, class_id, fingerprint, state FROM bias_point_models "
                "WHERE session_id = ? ORDER BY id", (self._scope,)).fetchall()]
        definition = [self._scope, settings, self.list(), self.label_snapshot(), models,
                      self.learning.training_labels()]
        return hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()

    def label_snapshot(self, class_id: str | None = None) -> list[dict]:
        query = """SELECT p.*, a.scan_id, s.zarr_path FROM bias_point_labels p
            JOIN annotations a ON a.id=p.annotation_id AND a.class_id=p.class_id
              AND a.x=p.box_x AND a.y=p.box_y AND a.width=p.box_width AND a.height=p.box_height
            JOIN scans s ON s.id=a.scan_id
            WHERE p.session_id=? AND (?='' OR s.session_id=?)"""
        parameters = (self._scope, self._scope, self._scope)
        if class_id is not None:
            query += " AND p.class_id=?"
            parameters += (class_id,)
        with self.annotations.database.connect() as connection:
            rows = connection.execute(query+" ORDER BY p.annotation_id", parameters).fetchall()
        return [dict(row) for row in rows]

    def get_label(self, annotation_id: str) -> dict | None:
        return next((p for p in self.label_snapshot() if p["annotation_id"] == annotation_id), None)

    def uses_learning(self, class_id: str) -> bool:
        with self.annotations.database.connect() as connection:
            return connection.execute("""SELECT 1 FROM bias_point_labels
                WHERE session_id=? AND class_id=? AND source='manual'
                UNION ALL SELECT 1 FROM bias_point_models WHERE session_id=? AND class_id=? LIMIT 1""",
                (self._scope, class_id, self._scope, class_id)).fetchone() is not None

    def has_definitions(self) -> bool:
        return self.uses_geometry() or bool(self.list() or self.label_snapshot() or self.learning.records())

    def require_ready(self, class_name: str) -> None:
        """Validate the class and the selected placement mode before scanning."""
        with self.annotations.database.connect() as connection:
            row = connection.execute("SELECT id FROM molecule_classes WHERE name=? OR id=?",
                                     (class_name,class_name)).fetchone()
        if row is None:
            raise ValueError("Select an existing class")
        class_id = str(row["id"])
        if self.uses_geometry():
            return
        if self.uses_learning(class_id):
            self.learning.validate_ready(class_id)
        else:
            self._require_legacy_reference(class_id)

    def set_label_for_annotation(self, annotation: Annotation, point: PixelPoint, *,
                                 image: np.ndarray) -> None:
        from sitetune_stm.science.bias_point import validate_point_image, validate_predicted_point
        saved = next((a for a in self.annotations.list_for_scan(annotation.scan_id) if a.id == annotation.id), None)
        if saved != annotation:
            raise ValueError("Target label changed. Select it again.")
        raw = validate_point_image(image, annotation.bbox)
        validate_predicted_point(point, annotation.bbox, raw.shape)
        box = annotation.bbox
        with self.annotations.database.connect() as connection:
            connection.execute("""INSERT INTO bias_point_labels
                (annotation_id,session_id,class_id,u,v,box_x,box_y,box_width,box_height,source,contour_json)
                VALUES (?,?,?,?,?,?,?,?,?,'manual',NULL) ON CONFLICT(annotation_id) DO UPDATE SET
                session_id=excluded.session_id,class_id=excluded.class_id,u=excluded.u,v=excluded.v,
                box_x=excluded.box_x,box_y=excluded.box_y,box_width=excluded.box_width,
                box_height=excluded.box_height,source='manual',contour_json=NULL""",
                (annotation.id,self._scope,annotation.class_id,point.u,point.v,
                 box.x,box.y,box.width,box.height))
            # Once new examples are collected, an old per-class ratio must
            # never silently take over when examples are edited or removed.
            connection.execute("DELETE FROM bias_points WHERE session_id=? AND class_id=?",
                               (self._scope,annotation.class_id))

    def clear_label(self, annotation_id: str) -> None:
        with self.annotations.database.connect() as connection:
            # Invalidate trained placement even after the last label is removed:
            # model history keeps the class in learned mode, preventing fallback.
            connection.execute("DELETE FROM bias_point_labels WHERE session_id=? AND annotation_id=?",
                               (self._scope, annotation_id))
            connection.execute("DELETE FROM bias_points WHERE session_id=? AND annotation_id=?",
                               (self._scope, annotation_id))

    def set_for_annotation(self, annotation: Annotation, point: PixelPoint) -> None:
        saved = next((item for item in self.annotations.list_for_scan(annotation.scan_id)
                      if item.id == annotation.id), None)
        if saved is None or saved != annotation:
            raise ValueError("Target label changed. Select it again.")
        box = annotation.bbox
        u, v = (point.u - box.x) / box.width, (point.v - box.y) / box.height
        if not 0 <= u <= 1 or not 0 <= v <= 1:
            raise ValueError("Click a bias site inside the box")
        with self.annotations.database.connect() as connection:
            connection.execute(
                """INSERT INTO bias_points(session_id, class_id, annotation_id, u_fraction, v_fraction, contour_json)
                   VALUES (?, ?, ?, ?, ?, NULL) ON CONFLICT(session_id, class_id) DO UPDATE SET
                   annotation_id=excluded.annotation_id, u_fraction=excluded.u_fraction,
                   v_fraction=excluded.v_fraction, contour_json=NULL""",
                (self._scope, annotation.class_id, annotation.id, u, v),
            )

    def clear(self, class_id: str) -> None:
        with self.annotations.database.connect() as connection:
            connection.execute("DELETE FROM bias_points WHERE session_id = ? AND class_id = ?",
                               (self._scope, class_id))

    def _require_legacy_reference(self, class_id: str) -> dict:
        reference = self.get_for_class(class_id)
        if reference is None:
            raise ValueError("Set a site for this class on the labeling page")
        if reference.get("contour_json") is not None:
            raise ValueError("Legacy contour localization. Relabel and train the site model.")
        return reference

    def resolve(self, class_id: str, bbox: BoundingBox, *, image: np.ndarray | None = None,
                scan_config: ScanConfig | None = None) -> PixelPoint:
        return self.resolve_with_evidence(class_id, bbox, image=image, scan_config=scan_config)[0]

    def resolve_with_evidence(self, class_id: str, bbox: BoundingBox, *,
                              image: np.ndarray | None = None,
                              scan_config: ScanConfig | None = None) -> tuple[PixelPoint, dict]:
        settings = self.placement_settings()
        if settings["method"] == "centroid_pca":
            return self.resolve_geometry_with_evidence(class_id, bbox, image=image, scan_config=scan_config)
        if self.uses_learning(class_id):
            if image is None:
                raise ValueError("Site prediction needs the current target image")
            result = self.learning.predict(class_id, image, bbox)
            return result.point, {"class_id": class_id, "basis": "learned_heatmap", **result.evidence}
        reference = self._require_legacy_reference(class_id)
        u, v = float(reference["u_fraction"]), float(reference["v_fraction"])
        if not 0 <= u <= 1 or not 0 <= v <= 1:
            raise ValueError("Invalid site definition. Set it again.")
        point = PixelPoint(bbox.x + u*bbox.width, bbox.y + v*bbox.height)
        if not (bbox.x <= point.u <= bbox.x+bbox.width and bbox.y <= point.v <= bbox.y+bbox.height):
            raise PointLocalizationError("Transferred site outside the target box. Reset the reference point.")
        if image is not None:
            pixels = np.asarray(image)
            if pixels.ndim != 2:
                raise ValueError("Site localization requires a 2D image")
            if not (0 <= point.u <= pixels.shape[1]-1 and 0 <= point.v <= pixels.shape[0]-1):
                raise PointLocalizationError("Bias site outside the image")
        evidence = {
            "class_id": class_id, "basis": "detection_bounds",
            "u_fraction": (point.u-bbox.x)/bbox.width,
            "v_fraction": (point.v-bbox.y)/bbox.height,
            "reference": {**reference, "contour": None},
        }
        return point, evidence

    def resolve_geometry_with_evidence(self, class_id: str, bbox: BoundingBox, *,
                                       image: np.ndarray | None = None,
                                       scan_config: ScanConfig | None = None) -> tuple[PixelPoint, dict]:
        """Preview the automatic geometry without rewriting historical settings."""
        from sitetune_stm.science.centroid_point import locate_centroid_pca
        settings = {**self.placement_settings(), "method": "centroid_pca"}
        if image is None:
            raise ValueError("Centroid localization needs the current target image")
        spacing = (1., 1.)
        if scan_config is not None:
            if np.shape(image) != (scan_config.pixels_y, scan_config.pixels_x):
                raise ValueError("Site image and scan dimensions differ")
            if min(scan_config.pixels_x, scan_config.pixels_y) < 2:
                raise PointLocalizationError("Insufficient scan sampling for localization")
            spacing = (scan_config.size_x_nm / (scan_config.pixels_x - 1),
                       scan_config.size_y_nm / (scan_config.pixels_y - 1))
        if settings["unit"] == "nm" and settings["offset"] != 0 and scan_config is None:
            raise PointLocalizationError("No calibrated scale. Use px or import a scan with physical dimensions.")
        point, evidence = locate_centroid_pca(
            image, bbox, offset=settings["offset"], spacing=spacing,
            offset_unit="physical" if settings["unit"] == "nm" else "px",
        )
        return point, {"class_id": class_id, "basis": "centroid_pca", **evidence,
                       "placement_settings": settings, "calibrated": scan_config is not None,
                       "spacing_unit": "nm" if scan_config is not None else "px",
                       "scan_config": scan_config.to_dict() if scan_config is not None else None}
