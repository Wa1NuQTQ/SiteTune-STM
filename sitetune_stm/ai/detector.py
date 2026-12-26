from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from sitetune_stm.ai.preprocessing import stm_to_rgb8
from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.molecule import Detection
from sitetune_stm.domain.values import finite_float


DEFAULT_DETECTION_CONFIDENCE = 0.5


class MoleculeDetector:
    """Lazy YOLO adapter; trained class IDs are stored in checkpoint names."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        *,
        confidence_threshold: float = DEFAULT_DETECTION_CONFIDENCE,
        device: str | None = None,
        model_factory: Callable[[Path], object] | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        confidence_threshold = finite_float(
            confidence_threshold, "confidence_threshold"
        )
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.confidence_threshold = confidence_threshold
        self.device = device
        self._model_factory = model_factory
        self._model: object | None = None

    def predict(
        self,
        image: np.ndarray,
        *,
        confidence_threshold: float | None = None,
        class_agnostic: bool = False,
        multi_scale: bool = True,
    ) -> list[Detection]:
        """Combine whole-image and overlapping tile predictions across scales."""
        threshold = (
            self.confidence_threshold
            if confidence_threshold is None
            else finite_float(confidence_threshold, "confidence_threshold")
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if image.ndim != 2 or not image.size:
            raise ValueError("Detection requires a nonempty 2D image")
        # Normalize once, matching training crops taken from a full scan.
        rgb = stm_to_rgb8(image)
        model = self._ensure_model()
        height, width = image.shape
        input_size = getattr(model, "overrides", {}).get("imgsz", 640)
        if not isinstance(input_size, int) or isinstance(input_size, bool) or not 64 <= input_size <= 2048:
            input_size = 640
        views = [(0, 0, width, height, input_size)]
        if multi_scale:
            # A smaller whole-image input also covers targets larger than those
            # in training. Tiles enlarge small targets without a huge GPU batch.
            views.append((0, 0, width, height, max(64, input_size // 2)))
            for fraction in (0.5, 0.25):
                tile_w = max(64, round(width * fraction))
                tile_h = max(64, round(height * fraction))
                if tile_w >= width or tile_h >= height:
                    continue
                for top in _tile_starts(height, tile_h):
                    for left in _tile_starts(width, tile_w):
                        views.append((left, top, tile_w, tile_h, input_size))
        detections = []
        for left, top, tile_w, tile_h, size in dict.fromkeys(views):
            local = self._predict_view(model, rgb[top:top+tile_h, left:left+tile_w],
                                       threshold, class_agnostic, size)
            for detection in local:
                box = detection.bbox
                # Ignore cut-off objects on internal tile edges; overlapping
                # views and the full image cover them with complete context.
                if ((left > 0 and box.x <= 2)
                        or (top > 0 and box.y <= 2)
                        or (left + tile_w < width and box.x + box.width >= tile_w - 2)
                        or (top + tile_h < height and box.y + box.height >= tile_h - 2)):
                    continue
                detections.append(Detection(
                    BoundingBox(box.x + left, box.y + top, box.width, box.height),
                    detection.confidence, detection.class_id,
                ))
        return _merge_detections(detections, class_agnostic)

    def _predict_view(self, model, rgb, threshold, class_agnostic, size):
        results = model.predict(
            source=rgb,
            conf=threshold,
            device=self.device,
            verbose=False,
            agnostic_nms=class_agnostic,
            imgsz=size,
            max_det=1000,
            # Dense scans can contain more than the end-to-end head's 300 slots.
            end2end=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None:
            raise ValueError("Select detection weights or a SiteTune-STM molecule_obb.pt checkpoint.")
        xyxy = _to_numpy(boxes.xyxy)
        confidence = _to_numpy(boxes.conf)
        class_indices = _to_numpy(boxes.cls)
        names = results[0].names
        detections: list[Detection] = []
        height, width = rgb.shape[:2]
        for coordinates, score, class_index in zip(xyxy, confidence, class_indices, strict=True):
            x0, y0, x1, y1 = (float(value) for value in coordinates)
            if (not np.isfinite([x0, y0, x1, y1, score, class_index]).all()
                    or score < threshold or x1 <= x0 or y1 <= y0):
                continue
            x0 = float(np.clip(x0, 0, width - 1))
            y0 = float(np.clip(y0, 0, height - 1))
            x1 = float(np.clip(x1, x0 + 1, width))
            y1 = float(np.clip(y1, y0 + 1, height))
            detections.append(
                Detection(BoundingBox(x0, y0, x1 - x0, y1 - y0), float(score), str(names[int(class_index)]))
            )
        return detections

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)
        if self._model_factory is not None:
            self._model = self._model_factory(self.checkpoint_path)
            return self._model

        from ultralytics import YOLO

        self._model = YOLO(str(self.checkpoint_path))
        return self._model


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def _tile_starts(length: int, tile: int) -> list[int]:
    step = max(1, round(tile * 0.75))
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _merge_detections(detections: list[Detection], class_agnostic: bool) -> list[Detection]:
    """Global NMS removes duplicate predictions from overlapping views."""
    if not detections:
        return []
    boxes = np.asarray([(d.bbox.x, d.bbox.y, d.bbox.x + d.bbox.width,
                         d.bbox.y + d.bbox.height) for d in detections])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    size = boxes[:, 2:] - boxes[:, :2]
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    order = np.argsort([-d.confidence for d in detections], kind="stable")
    keep = []
    while len(order):
        index = int(order[0])
        keep.append(detections[index])
        remaining = order[1:]
        intersection = np.maximum(0, np.minimum(boxes[index, 2:], boxes[remaining, 2:])
                                  - np.maximum(boxes[index, :2], boxes[remaining, :2])).prod(axis=1)
        iou = intersection / (areas[index] + areas[remaining] - intersection)
        # Across scales the same object can yield nested boxes with low IoU.
        # Only merge near-concentric containment, preserving close neighbours.
        concentric = (np.abs(centers[index] - centers[remaining])
                      <= 0.25 * np.minimum(size[index], size[remaining])).all(axis=1)
        contained = intersection / np.minimum(areas[index], areas[remaining]) > 0.8
        suppress = (iou > 0.45) | (contained & concentric)
        if not class_agnostic:
            suppress &= np.asarray([detections[int(j)].class_id == detections[index].class_id for j in remaining], dtype=bool)
        order = remaining[~suppress]
    return keep
