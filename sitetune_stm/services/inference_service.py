from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from sitetune_stm.ai.classifier import MoleculeClassifier
from sitetune_stm.ai.detector import MoleculeDetector
from sitetune_stm.domain.molecule import Detection, Molecule, UNKNOWN_CLASS_ID, UNKNOWN_CLASS_NAME
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, Scan
from sitetune_stm.science.coordinates import crop_bbox
from sitetune_stm.services.model_package import detector_class_names


class InferenceService:
    def __init__(
        self, detector: MoleculeDetector, classifier: MoleculeClassifier | None = None,
        *, class_names: dict[str, str] | None = None,
    ) -> None:
        self.detector = detector
        self.classifier = classifier
        self.class_names = dict(class_names or {})

    @classmethod
    def from_checkpoint(cls, checkpoint: Path, classifier: MoleculeClassifier | None = None) -> InferenceService:
        """Both offline preview and experiments use this model composition."""
        checkpoint = Path(checkpoint)
        return cls(MoleculeDetector(checkpoint), classifier,
                   class_names=detector_class_names(checkpoint.parent.parent))

    def predict_detections(
        self, image: np.ndarray, *, confidence_threshold: float | None = None,
        multi_scale: bool = True,
    ) -> list[Detection]:
        return self.detector.predict(image, confidence_threshold=confidence_threshold,
                                     class_agnostic=True, multi_scale=multi_scale)

    def detect(
        self,
        scan: Scan,
        channel: str = ANALYSIS_CHANNEL,
        *,
        confidence_threshold: float | None = None,
    ) -> list[Detection]:
        """Use the same confidence, class suppression and tiling as preview."""
        return self.predict_detections(
            scan.channels[channel], confidence_threshold=confidence_threshold
        )

    def recognize(
        self, scan: Scan, channel: str = ANALYSIS_CHANNEL
    ) -> list[Molecule]:
        image = scan.channels[channel]
        if self.classifier is None:
            raise RuntimeError("Live detection requires a feature model")
        molecules = []
        for detection in self.detect(scan, channel):
            molecule = self._recognize_detection(image, detection)
            if molecule is not None:
                molecules.append(molecule)
        return molecules

    def count_targets(self, scan: Scan, target_class: str, channel: str = ANALYSIS_CHANNEL) -> int:
        """The second-frame presence check needs no DINO embeddings with classed YOLO."""
        if not self.class_names:
            return sum(
                not molecule.is_unknown and target_class in {molecule.class_id, molecule.class_name}
                for molecule in self.recognize(scan, channel)
            )
        return sum(
            self._matches(detection, target_class)
            and crop_bbox(scan.channels[channel], detection.bbox) is not None
            for detection in self.detect(scan, channel)
        )

    def ranked_targets(
        self, scan: Scan, target_class: str, channel: str = ANALYSIS_CHANNEL,
        *, detections_ready: Callable[[tuple[dict, ...]], None] | None = None,
    ) -> Iterator[tuple[int, Molecule]]:
        """Yield same-class targets in rank order, embedding current-model crops on demand."""
        if self.classifier is None:
            raise RuntimeError("Live detection requires a feature model")
        if not self.class_names:
            molecules = self.recognize(scan, channel)
            if detections_ready is not None:
                detections_ready(tuple({
                    "index": i, "bbox": m.bbox, "class_id": m.class_id, "class_name": m.class_name,
                    "detection_confidence": m.detection_confidence,
                    "classification_confidence": m.classification_confidence,
                } for i, m in enumerate(molecules)))
            matching = [
                (index, molecule) for index, molecule in enumerate(molecules)
                if not molecule.is_unknown and target_class in {molecule.class_id, molecule.class_name}
            ]
            yield from sorted(
                matching,
                key=lambda item: (
                    -(item[1].detection_confidence * item[1].classification_confidence), item[0],
                ),
            )
            return
        # Current packages use YOLO confidence for both reported scores, so
        # ranking before DINO is equivalent to ranking their product afterwards.
        detections = self.detect(scan, channel)
        if detections_ready is not None:
            detections_ready(tuple({
                "index": i, "bbox": d.bbox, "class_id": d.class_id or UNKNOWN_CLASS_ID,
                "class_name": self.class_names.get(d.class_id, UNKNOWN_CLASS_NAME),
                "detection_confidence": d.confidence, "classification_confidence": d.confidence,
            } for i, d in enumerate(detections)))
        matching = [
            (index, detection) for index, detection in enumerate(detections)
            if self._matches(detection, target_class)
        ]
        matching.sort(key=lambda item: (-item[1].confidence, item[0]))
        for index, detection in matching:
            molecule = self._recognize_detection(scan.channels[channel], detection)
            if molecule is not None:
                yield index, molecule

    def _matches(self, detection: Detection, target_class: str) -> bool:
        class_id = detection.class_id or UNKNOWN_CLASS_ID
        name = self.class_names.get(class_id, UNKNOWN_CLASS_NAME)
        return (class_id != UNKNOWN_CLASS_ID and name != UNKNOWN_CLASS_NAME
                and target_class in {class_id, name})

    def _recognize_detection(self, image: np.ndarray, detection: Detection) -> Molecule | None:
        crop = crop_bbox(image, detection.bbox)
        if crop is None:
            return None
        if self.class_names:
            class_id = detection.class_id or UNKNOWN_CLASS_ID
            name = self.class_names.get(class_id, UNKNOWN_CLASS_NAME)
            confidence, embedding = detection.confidence, self.classifier.embed(crop)
            unknown = class_id not in self.class_names
        else:
            # Historical generic detectors still require actual DINO classification.
            result = self.classifier.predict(crop)
            class_id, name = result.class_id, result.class_name
            confidence, embedding, unknown = result.confidence, result.embedding, result.is_unknown
        return Molecule(
            bbox=detection.bbox, detection_confidence=detection.confidence,
            class_id=class_id, class_name=name, classification_confidence=confidence,
            embedding=embedding, is_unknown=unknown,
        )
