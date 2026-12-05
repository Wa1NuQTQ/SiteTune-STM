"""Build scale-matched training crops for the corral workflow."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import cv2 as cv
import numpy as np

from sitetune_stm.data.molecule_rectangles import RectangleMark
from sitetune_stm.science.corral import corral_windows


def training_crops(examples: Iterable[tuple[np.ndarray, list[RectangleMark]]], *, cancel=None):
    """Use the same 7 nm windows as inference, with labels in local pixels."""
    result = []
    for image, marks in examples:
        height, width = image.shape
        corners = [np.asarray(mark.corners, dtype=np.float32) for mark in marks]
        for x, y, side in corral_windows(image.shape):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("训练已停止")
            offset = np.float32([x, y])
            margin = max(1, side // 8)
            left, top = (margin if x else 0), (margin if y else 0)
            right = side - (margin if x + side < width else 0)
            bottom = side - (margin if y + side < height else 0)
            interior = np.float32([(left, top), (right, top), (right, bottom), (left, bottom)])
            localized = []
            for mark, box in zip(marks, corners, strict=True):
                local = box - offset
                low, high = local.min(axis=0), local.max(axis=0)
                if np.all(low >= 0) and np.all(high <= side - 1):
                    localized.append(replace(mark, x=mark.x - x, y=mark.y - y,
                                             axis_tip=(mark.axis_tip[0] - x, mark.axis_tip[1] - y),
                                             edge_point=(mark.edge_point[0] - x, mark.edge_point[1] - y)))
                elif cv.intersectConvexConvex(local, interior)[0] > 0:
                    # A clipped molecule in the area used for inference cannot be background.
                    break
            else:
                result.append((image[y:y + side, x:x + side], localized))
    if not any(marks for _, marks in result):
        raise ValueError("训练窗口没有完整标注的分子，请检查局部图和主轴长度")
    return result
