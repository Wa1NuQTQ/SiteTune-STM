"""Select a common physical view for corral training and inference."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import cv2 as cv
import numpy as np

from sitetune_stm.data.molecule_rectangles import RectangleMark
from sitetune_stm.science.corral import corral_windows


def training_views(
    examples: Iterable[tuple[np.ndarray, list[RectangleMark]]], *, cancel=None,
) -> tuple[list[tuple[np.ndarray, list[RectangleMark]]], bool]:
    """Return safe 7 nm crops, or all original 20 nm views if crops lose labels."""
    originals = list(examples)
    if not any(marks for _, marks in originals):
        raise ValueError("Finish labeling a corral cell containing molecules first.")

    windows_by_frame = [corral_windows(image.shape) for image, _ in originals]
    crops = []
    for (image, marks), windows in zip(originals, windows_by_frame, strict=True):
        height, width = image.shape
        corners = [np.asarray(mark.corners) for mark in marks]
        seen = set()
        for x, y, side in windows:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Training stopped")
            offset = np.array([x, y])
            margin = max(1, side // 8)
            left, top = (margin if x else 0), (margin if y else 0)
            right = side - (margin if x + side < width else 0)
            bottom = side - (margin if y + side < height else 0)
            interior = np.float32([(left, top), (right, top), (right, bottom), (left, bottom)])
            localized = []
            indices = []
            for index, (mark, box) in enumerate(zip(marks, corners, strict=True)):
                local = box - offset
                low, high = local.min(axis=0), local.max(axis=0)
                if np.all(low >= 0) and np.all(high <= side - 1):
                    # A side click can be outside the crop even if the fitted
                    # box fits. Use the equivalent midpoint of that long edge.
                    localized.append(replace(
                        mark, x=mark.x - x, y=mark.y - y,
                        axis_tip=tuple(local[[0, 3]].mean(axis=0)),
                        edge_point=tuple(local[:2].mean(axis=0)),
                    ))
                    indices.append(index)
                elif cv.intersectConvexConvex(local.astype(np.float32), interior)[0] != 0:
                    # A clipped molecule in the area used for inference cannot be background.
                    break
            else:
                crops.append((image[y:y + side, x:x + side], localized))
                seen.update(indices)
        if len(seen) != len(marks):
            # A dense assembly may intersect every crop boundary. An intact
            # annotated frame keeps the missing positives and their geometry.
            return originals, True
    return crops, False
