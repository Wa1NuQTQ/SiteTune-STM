from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sitetune_stm.domain.annotation import Annotation, AnnotationRegion, BoundingBox, boxes_intersect, contains_box
from sitetune_stm.domain.molecule import Detection


@dataclass(frozen=True)
class DetectionReview:
    regions: int
    matched: int
    unmatched_predictions: int
    unmatched_annotations: int


def review_detections(
    detections: Sequence[Detection],
    annotations: Sequence[Annotation],
    regions: Sequence[AnnotationRegion],
) -> DetectionReview | None:
    """Score full-frame predictions only where annotation coverage is confirmed."""
    complete = [
        region.bbox
        for region in regions
        if region.completed and not any(
            boxes_intersect(region.bbox, item.bbox)
            and (item.source != "manual" or not contains_box(region.bbox, item.bbox))
            for item in annotations
        )
    ]
    if not complete:
        return None
    ground_truth = [
        item for item in annotations
        if item.source == "manual" and any(contains_box(region, item.bbox) for region in complete)
    ]
    candidates = sorted(
        (item for item in detections if any(_center_inside(region, item.bbox) for region in complete)),
        key=lambda item: -item.confidence,
    )
    available = set(range(len(ground_truth)))
    matched = 0
    for prediction in candidates:
        best = max(
            ((_iou(prediction.bbox, truth.bbox), -index) for index, truth in enumerate(ground_truth)
             if index in available and prediction.class_id == truth.class_id),
            default=(0., 0),
        )
        if best[0] >= .5:
            matched += 1
            available.remove(-best[1])
    return DetectionReview(len(complete), matched, len(candidates) - matched, len(available))


def _center_inside(region: BoundingBox, box: BoundingBox) -> bool:
    x, y = box.x + box.width / 2, box.y + box.height / 2
    return region.x <= x < region.x + region.width and region.y <= y < region.y + region.height


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    width = max(0., min(a.x + a.width, b.x + b.width) - max(a.x, b.x))
    height = max(0., min(a.y + a.height, b.y + b.height) - max(a.y, b.y))
    intersection = width * height
    return intersection / (a.width * a.height + b.width * b.height - intersection)
