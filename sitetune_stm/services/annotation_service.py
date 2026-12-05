from __future__ import annotations

from pathlib import Path

from sitetune_stm.data.repositories import AnnotationRepository, ClassRepository, ScanRepository
from sitetune_stm.domain.annotation import DEFAULT_CLASS_NAMES, Annotation, AnnotationRegion, BoundingBox, MoleculeClass
from sitetune_stm.services.bias_point_service import BiasPointService


class AnnotationService:
    DEFAULT_CLASS_NAMES = DEFAULT_CLASS_NAMES

    def __init__(
        self,
        annotations: AnnotationRepository,
        classes: ClassRepository,
        *, region_training: bool = False,
        scans: ScanRepository | None = None,
        dino_model_dir: Path | str = "assets/models/dinov3-convnext-tiny",
    ) -> None:
        self.annotations = annotations
        self.classes = classes
        self.region_training = region_training
        self.bias_points = BiasPointService(annotations, scans=scans, dino_model_dir=dino_model_dir,
                                            region_training=region_training)

    def create_class(self, name: str) -> MoleculeClass:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Class name cannot be empty")
        if len(clean_name) > 32:
            raise ValueError("Class name cannot exceed 32 characters")
        if any(
            item.name.casefold() == clean_name.casefold()
            for item in self.classes.list()
        ):
            raise ValueError(f"Class already exists: {clean_name}")
        return self.classes.add(MoleculeClass(name=clean_name))

    def delete_class(self, class_id: str) -> None:
        classes = self.classes.list()
        if all(item.id != class_id for item in classes):
            raise KeyError(class_id)
        if len(classes) <= 1:
            raise ValueError("At least one class must remain")
        annotation_count = self.classes.annotation_count(class_id)
        if annotation_count:
            raise ValueError(
                f"Class is used by {annotation_count} annotation(s)"
            )
        self.classes.delete(class_id)

    def class_annotation_count(self, class_id: str) -> int:
        return self.classes.annotation_count(class_id)

    def list_classes(self) -> list[MoleculeClass]:
        return sorted(self.classes.list(), key=self._class_sort_key)

    def ensure_default_classes(self) -> list[MoleculeClass]:
        classes = self.classes.list()
        if classes:
            return sorted(classes, key=self._class_sort_key)
        existing: dict[str, MoleculeClass] = {}
        for name in self.DEFAULT_CLASS_NAMES:
            existing[name] = self.classes.add(MoleculeClass(name=name))
        return sorted(existing.values(), key=self._class_sort_key)

    @staticmethod
    def _class_sort_key(molecule_class: MoleculeClass) -> tuple[int, int | str]:
        name = molecule_class.name
        if name.isdecimal():
            return (0, int(name))
        return (1, name.casefold())

    def add_bbox(
        self,
        scan_id: str,
        class_id: str,
        bbox: BoundingBox,
        source: str = "manual",
    ) -> Annotation:
        return self.annotations.add(
            Annotation(scan_id=scan_id, class_id=class_id, bbox=bbox, source=source)
        )

    def delete_many(self, scan_id: str, annotation_ids: list[str]) -> list[Annotation]:
        saved = {item.id: item for item in self.list_for_scan(scan_id)}
        removed = [saved[key] for key in dict.fromkeys(annotation_ids)]
        self.annotations.delete_many([item.id for item in removed])
        return removed

    def restore_deleted(self, annotations: list[Annotation]) -> None:
        self.annotations.add_many(annotations)

    def change_classes(self, annotation_ids: list[str], class_id: str) -> None:
        self.annotations.change_classes(annotation_ids, class_id)

    def list_for_scan(self, scan_id: str) -> list[Annotation]:
        return self.annotations.list_for_scan(scan_id)

    def summary(self) -> dict[str, int]:
        return self.annotations.summary()

    def list_regions(self, scan_id: str) -> list[AnnotationRegion]:
        return self.annotations.list_regions(scan_id)

    def add_region(self, scan_id: str, bbox: BoundingBox) -> AnnotationRegion:
        return self.annotations.add_region(AnnotationRegion(scan_id, bbox))

    def complete_region(self, region_id: str) -> None:
        self.annotations.set_region_completed(region_id, True)

    def delete_region(self, region_id: str) -> None:
        self.annotations.delete_region(region_id)

    def training_summary(self) -> dict[str, int]:
        if not self.region_training:
            summary = self.summary()
            return {"regions": summary["scans"], "targets": summary["targets"]}
        regions = self.annotations.training_regions_snapshot()
        return {"regions": len(regions), "targets": sum(len(r['annotations']) for r in regions)}
