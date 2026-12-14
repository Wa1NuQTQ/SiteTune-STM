from __future__ import annotations

import math

import cv2
import numpy as np

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import PhysicalPoint, PixelPoint
from sitetune_stm.domain.scan import ScanConfig, ScanDirection


# Visibility is measured on the original floating-point box, before raster clipping.
MIN_VISIBLE_MOLECULE_FRACTION = .90
AXIS_END_INSET_FRACTION = .05


def box_center_axis(corners) -> tuple[np.ndarray, np.ndarray]:
    """Center and full long-edge vector of cyclic OBB corners in native image pixels."""
    quad = np.asarray(corners).reshape(4, 2)
    edges = np.roll(quad, -1, axis=0) - quad
    return quad.mean(axis=0), edges[np.argmax(np.linalg.norm(edges, axis=1))]


def scan_outline(image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape
    return np.float32([[-.5, -.5], [width - .5, -.5],
                       [width - .5, height - .5], [-.5, height - .5]])


def molecule_in_view(contour, field: np.ndarray) -> bool:
    """Allow a clipped corner while keeping the molecule's axial span observable."""
    points = np.asarray(contour, dtype=np.float32)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or len(field) < 3
            or not np.isfinite(points).all()):
        return False
    if len(points) != 4 or not cv2.isContourConvex(points):
        points = cv2.boxPoints(cv2.minAreaRect(points))
    area = cv2.contourArea(points)
    if area <= 0:
        return False
    visible, _ = cv2.intersectConvexConvex(points, field)
    if visible < MIN_VISIBLE_MOLECULE_FRACTION * area:
        return False
    following = np.roll(points, -1, axis=0)
    lengths = np.linalg.norm(following - points, axis=1)
    short_edge = int(np.argmin(lengths[:2] + lengths[2:]))
    tips = ((points + following) * .5)[short_edge::2]
    probes = tips + AXIS_END_INSET_FRACTION * (tips[::-1] - tips)
    return all(cv2.pointPolygonTest(field, tuple(point), False) >= 0 for point in probes)


def bbox_pixel_bounds(
    bbox: BoundingBox, image_shape: tuple[int, ...]
) -> tuple[int, int, int, int] | None:
    """Clip an image-edge box to pixel bounds using one shared rounding rule."""
    if not isinstance(bbox, BoundingBox):
        raise TypeError("bbox must be a BoundingBox")
    if len(image_shape) != 2:
        raise ValueError("Molecular image regions require a 2D image")
    height, width = image_shape
    if height < 1 or width < 1:
        raise ValueError("Image dimensions must be positive")
    x0 = max(0, math.floor(bbox.x))
    y0 = max(0, math.floor(bbox.y))
    x1 = min(width, math.ceil(bbox.x + bbox.width))
    y1 = min(height, math.ceil(bbox.y + bbox.height))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def crop_bbox(image: np.ndarray, bbox: BoundingBox) -> np.ndarray | None:
    """Return the clipped pixel ROI, or None when a box misses the image."""
    pixels = np.asarray(image)
    if pixels.ndim != 2:
        raise ValueError("Molecular image regions require a 2D image")
    bounds = bbox_pixel_bounds(bbox, pixels.shape)
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    return pixels[y0:y1, x0:x1]


def pixel_to_stm(point: PixelPoint, config: ScanConfig) -> PhysicalPoint:
    if not 0 <= point.u <= config.pixels_x - 1:
        raise ValueError("Pixel u lies outside the scan")
    if not 0 <= point.v <= config.pixels_y - 1:
        raise ValueError("Pixel v lies outside the scan")
    u = point.u
    if config.direction is ScanDirection.BACKWARD:
        u = config.pixels_x - 1 - u
    x = config.center_x - config.size_x / 2
    y = config.center_y + config.size_y / 2
    if config.pixels_x > 1:
        x += u * config.size_x / (config.pixels_x - 1)
    if config.pixels_y > 1:
        y -= point.v * config.size_y / (config.pixels_y - 1)
    return PhysicalPoint(x=x, y=y)


def stm_to_pixel(point: PhysicalPoint, config: ScanConfig) -> PixelPoint:
    """Inverse scan geometry without clipping a point into the image."""
    u = (point.x - (config.center_x - config.size_x / 2)) / config.size_x * max(config.pixels_x - 1, 0)
    v = ((config.center_y + config.size_y / 2) - point.y) / config.size_y * max(config.pixels_y - 1, 0)
    if config.direction is ScanDirection.BACKWARD:
        u = config.pixels_x - 1 - u
    return PixelPoint(u=u, v=v)
