from __future__ import annotations

import math

import numpy as np

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import PhysicalPoint, PixelPoint
from sitetune_stm.domain.scan import ScanConfig, ScanDirection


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
