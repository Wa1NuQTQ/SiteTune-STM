"""Area centroid and physical PCA axis of a local threshold foreground.

These are image geometry measurements, not a chemical-center assignment.
The PCA axis retains a 180-degree ambiguity; its sign is only an image convention.
"""
from __future__ import annotations

from dataclasses import asdict
import math

import cv2
import numpy as np

from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import PixelPoint
from sitetune_stm.domain.values import finite_float
from sitetune_stm.science.bias_point import PointLocalizationError, validate_point_image


CENTROID_POINT_METHOD = "threshold-centroid-pca-v1"
MIN_AXIS_ANISOTROPY = .25


def locate_centroid_pca(
    image: np.ndarray,
    bbox: BoundingBox,
    *,
    offset: float = 0.,
    spacing: tuple[float, float] = (1., 1.),
    offset_unit: str = "physical",
) -> tuple[PixelPoint, dict]:
    """Locate equal-weight foreground centroid, then offset along its PCA axis.

    ``spacing`` gives positive per-pixel distances in (u, v), in the same
    physical unit as ``offset``. With ``offset_unit='px'``, offset instead gives
    image-pixel distance along the physical PCA axis. Positive points toward
    image right, or down for an exactly vertical axis; it is not a molecular
    head/tail prediction. Zero offset does not require an identifiable axis.
    """
    if not isinstance(bbox, BoundingBox):
        raise TypeError("bbox must be a BoundingBox")
    raw = validate_point_image(image, bbox)
    offset = finite_float(offset, "PCA offset")
    if offset_unit not in {"physical", "px"}:
        raise ValueError("PCA offset unit must be 'physical' or 'px'")
    if len(spacing) != 2:
        raise ValueError("PCA spacing requires u and v distances")
    metric = np.array([finite_float(value, "PCA pixel spacing") for value in spacing])
    if np.any(metric <= 0):
        raise ValueError("PCA pixel spacing must be positive")

    foreground, origin, segmentation = _threshold_foreground(raw, bbox)
    local_v, local_u = np.nonzero(foreground)
    if local_u.size < 8:
        raise PointLocalizationError("Too few foreground pixels to position the tip")
    coordinates = np.column_stack((local_u + origin[0], local_v + origin[1])).astype(float)
    center = coordinates.mean(axis=0)
    # Every foreground pixel has equal area; intensity is deliberately not a weight.
    with np.errstate(over="ignore", invalid="ignore"):
        centered = (coordinates - center) * metric
        covariance = centered.T @ centered / (len(coordinates) - 1)
    if not np.isfinite(covariance).all():
        raise ValueError("PCA pixel spacing exceeds the supported numerical range")
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.)
    total = float(eigenvalues.sum())
    anisotropy = float((eigenvalues[-1] - eigenvalues[0]) / total) if total > 0 else 0.
    axis = eigenvectors[:, -1]
    # eigh eigenvector signs are arbitrary. Give signed offsets one deterministic
    # image convention, including a stable exactly vertical special case.
    if abs(axis[0]) <= 1e-12:
        axis = np.array([0., 1.])
    elif axis[0] < 0:
        axis = -axis
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        axis_pixel = axis / metric
    if not np.isfinite(axis_pixel).all():
        raise ValueError("PCA pixel spacing exceeds the supported numerical range")
    axis_pixel /= np.max(np.abs(axis_pixel))
    axis_pixel /= np.linalg.norm(axis_pixel)

    warnings = []
    if segmentation["boundary_touch_pixels"]:
        warnings.append("foreground_touches_detection_bounds")
    axis_reliable = anisotropy >= MIN_AXIS_ANISOTROPY
    if not axis_reliable:
        if offset != 0:
            raise PointLocalizationError("No clear PCA axis. Use zero offset for the centroid.")
        warnings.append("weak_principal_axis")
    direction_px = axis_pixel if offset_unit == "px" else axis / metric
    with np.errstate(over="ignore", invalid="ignore"):
        selected = center + offset * direction_px
    if not np.isfinite(selected).all():
        raise PointLocalizationError("Invalid site after PCA offset")
    point = PixelPoint(float(selected[0]), float(selected[1]))
    if not (bbox.x <= point.u <= bbox.x + bbox.width
            and bbox.y <= point.v <= bbox.y + bbox.height
            and 0 <= point.u <= raw.shape[1] - 1
            and 0 <= point.v <= raw.shape[0] - 1):
        raise PointLocalizationError("Offset exceeds the target or image. Reduce the distance.")

    local_point_u = round(point.u) - origin[0]
    local_point_v = round(point.v) - origin[1]
    point_on_foreground = bool(
        0 <= local_point_u < foreground.shape[1]
        and 0 <= local_point_v < foreground.shape[0]
        and foreground[local_point_v, local_point_u]
    )
    if not point_on_foreground:
        # A center ring can be dark. This observation is not a chemical veto,
        # and the measured centroid must never be snapped to a bright pixel.
        warnings.append("point_outside_threshold_foreground")
    evidence = {
        "method": CENTROID_POINT_METHOD,
        "center_px": center.tolist(),
        "point_px": [point.u, point.v],
        "axis_unit": axis.tolist(),
        "axis_pixel_unit": axis_pixel.tolist(),
        "axis_angle_deg": float(math.degrees(math.atan2(axis[1], axis[0]))),
        "axis_endpoints_px": _axis_endpoints(center, axis_pixel, bbox, raw.shape),
        "axis_reliable": axis_reliable,
        "anisotropy": anisotropy,
        "min_axis_anisotropy": MIN_AXIS_ANISOTROPY,
        "eigenvalues": eigenvalues.tolist(),
        "foreground_area_px": int(local_u.size),
        "bbox": asdict(bbox),
        "offset": offset,
        "offset_unit": offset_unit,
        "spacing": metric.tolist(),
        "point_on_threshold_foreground": point_on_foreground,
        "warnings": warnings,
        "axis_sign_convention": "positive_u_or_vertical_positive_v",
        **segmentation,
    }
    return point, evidence


def _threshold_foreground(image: np.ndarray, bbox: BoundingBox) -> tuple[np.ndarray, tuple[int, int], dict]:
    x0, y0 = math.floor(bbox.x), math.floor(bbox.y)
    x1, y1 = math.ceil(bbox.x + bbox.width), math.ceil(bbox.y + bbox.height)
    if min(x1 - x0, y1 - y0) < 5:
        raise PointLocalizationError("Target too small for thresholding")
    margin = max(3, round(.18 * max(bbox.width, bbox.height)))
    xa, ya = max(0, x0 - margin), max(0, y0 - margin)
    xb, yb = min(image.shape[1], x1 + margin), min(image.shape[0], y1 + margin)
    patch = image[ya:yb, xa:xb].astype(float)
    inside = np.zeros(patch.shape, dtype=bool)
    inside[y0 - ya:y1 - ya, x0 - xa:x1 - xa] = True
    low, high = np.percentile(image[y0:y1, x0:x1], (5, 95))
    if high <= low:
        raise PointLocalizationError("Insufficient contrast for a centroid")
    gray = np.clip((patch - low) / (high - low) * 255, 0, 255).round().astype(np.uint8)
    smooth = cv2.GaussianBlur(gray, (0, 0), .7)
    threshold, _ = cv2.threshold(smooth[inside].reshape(-1, 1), 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = float(np.clip(threshold, 20, 235))
    bright = ((smooth > threshold) & inside).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    yy, xx = np.indices(patch.shape)
    center_u, center_v = bbox.x + bbox.width / 2 - xa, bbox.y + bbox.height / 2 - ya
    central = (((xx - center_u) / (bbox.width * .3)) ** 2
               + ((yy - center_v) / (bbox.height * .3)) ** 2 <= 1)
    seed_area = (bright > 0) & central
    if not seed_area.any():
        raise PointLocalizationError("No foreground near the box center")
    distance = cv2.distanceTransform(bright, cv2.DIST_L2, 5)
    seed_v, seed_u = np.unravel_index(int(np.where(seed_area, distance, 0.).argmax()), distance.shape)
    _, labels, _, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    label = int(labels[seed_v, seed_u])
    if not label:
        raise PointLocalizationError("Foreground seed lost. No site selected.")
    foreground = cv2.morphologyEx((labels == label).astype(np.uint8), cv2.MORPH_CLOSE,
                                  np.ones((3, 3), dtype=np.uint8)) > 0
    foreground &= inside
    boundary = np.zeros(patch.shape, dtype=bool)
    boundary[y0 - ya:y1 - ya, x0 - xa] = True
    boundary[y0 - ya:y1 - ya, x1 - xa - 1] = True
    boundary[y0 - ya, x0 - xa:x1 - xa] = True
    boundary[y1 - ya - 1, x0 - xa:x1 - xa] = True
    return foreground, (xa, ya), {
        "threshold": threshold / 255,
        "seed_px": [int(seed_u + xa), int(seed_v + ya)],
        "boundary_touch_pixels": int(np.count_nonzero(boundary & foreground)),
    }


def _axis_endpoints(center, axis, bbox, shape) -> list[list[float]]:
    """Intersect the display axis with sampled image/box bounds, without moving it."""
    lower = np.array([max(0., bbox.x), max(0., bbox.y)])
    upper = np.array([min(shape[1] - 1., bbox.x + bbox.width),
                      min(shape[0] - 1., bbox.y + bbox.height)])
    start, end = -math.inf, math.inf
    for index in range(2):
        if abs(axis[index]) > 1e-12:
            a, b = (lower[index] - center[index]) / axis[index], (upper[index] - center[index]) / axis[index]
            start, end = max(start, min(a, b)), min(end, max(a, b))
    return [(center + start * axis).tolist(), (center + end * axis).tolist()]
