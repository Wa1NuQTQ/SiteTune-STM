"""Check for horizontal tearing on the native scan lines, independently of tip classification."""

import cv2
import numpy as np

from sitetune_stm.science.corral_registration import register_corral_translation
from sitetune_stm.science.leveling import subtract_plane


CORRAL_STREAK_METHOD = "reference-row-tearing-v2"


def _streak_edges(leveled):
    """Signed, abrupt changes between native scanlines, coherent along a segment."""
    height, width = leveled.shape
    lo, p05, p95, hi = np.percentile(leveled, (.5, 5, 95, 99.5))
    if p95 <= p05:
        return None
    z = ((np.clip(leveled, lo, hi)-p05)/(p95-p05)).astype(np.float32)
    step = np.diff(z, axis=0)
    length = max(11, round(.032*width) | 1)
    window = (length, 1)
    mean = cv2.blur(step, window)
    # A broad slope or a rounded pore wall can have a large first derivative.
    # Require an abrupt change in the derivative on this very row as well.
    sharp = cv2.blur(step - .5*(np.roll(step, 1, axis=0)+np.roll(step, -1, axis=0)), window)
    edges = np.zeros((height, width), np.int8)
    for sign in (-1, 1):
        support = cv2.blur((sign*step > .085).astype(np.float32), window)
        edges[:-1][(sign*mean > .14) & (sign*sharp > .09) & (support >= .60)] = sign
    edges[:3] = edges[-3:] = 0
    edges[:, :length] = edges[:, -length:] = 0
    return edges


def _streak_regions(edges):
    height, width = edges.shape
    # Nearby partial lines need not all start or end at the same molecule.
    kernel = np.ones((max(7, round(.047*height) | 1), max(7, round(.03*width) | 1)), np.uint8)
    joined = cv2.dilate((edges != 0).astype(np.uint8), kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    regions = []
    for i in range(1, count):
        left, top, box_w, box_h, _ = stats[i]
        if box_w < .10*width or box_h < .04*height:
            continue
        rect = np.s_[top:top+box_h, left:left+box_w]
        signs = np.where(labels[rect] == i, edges[rect], 0)
        y, x = np.nonzero(signs)
        x0, x1 = int(left+x.min()), int(left+x.max()+1)
        y0, y1 = int(top+y.min()), int(top+y.max()+1)
        if not (.10*width <= x1-x0 <= .75*width and .04*height <= y1-y0 <= .70*height):
            continue
        rows = np.unique(y)
        bands = 1+np.count_nonzero(np.diff(rows) > 2)
        if (len(rows) < 8 or bands < 3 or len(x) < 2*(x1-x0)
                or min(np.unique(y[signs[y, x] == sign]).size for sign in (-1, 1)) < 3):
            continue
        regions.append({"post_box_px": [x0, y0, x1, y1], "edge_pixels": len(x),
                        "affected_rows": len(rows), "separate_bands": int(bands)})
    return sorted(regions, key=lambda item: -item["edge_pixels"])


def _widespread_streaks(reference_edges, edges):
    """Compare native row tears across the field when no undamaged background remains."""
    height, width = edges.shape
    blocks = []
    y_edges, x_edges = np.linspace(0, height, 5, dtype=int), np.linspace(0, width, 5, dtype=int)
    for row in range(4):
        for col in range(4):
            region = np.s_[y_edges[row]:y_edges[row+1], x_edges[col]:x_edges[col+1]]
            current, prior = edges[region], reference_edges[region]
            y, x = np.nonzero(current)
            old_count = int(np.count_nonzero(prior))
            if (len(y) < max(.015*current.size, 4*old_count) or len(np.unique(y)) < 8
                    or min(np.unique(y[current[y, x] == sign]).size for sign in (-1, 1)) < 3):
                continue
            blocks.append({"row": row, "col": col, "edge_pixels": len(y),
                           "reference_edge_pixels": old_count, "affected_rows": len(np.unique(y))})
    if (len(blocks) < 8 or len({block["row"] for block in blocks}) < 3
            or len({block["col"] for block in blocks}) < 3
            or len({(block["row"]//2, block["col"]//2) for block in blocks}) < 3
            or np.count_nonzero(edges) < max(.015*edges.size, 4*np.count_nonzero(reference_edges))):
        return None
    return {"method": CORRAL_STREAK_METHOD, "confidence": "strong",
            "evidence_kind": "widespread_scanline_disturbance",
            "region_norm_xyxy": [0., 0., 1., 1.],
            "edge_pixels": int(np.count_nonzero(edges)),
            "reference_edge_pixels": int(np.count_nonzero(reference_edges)),
            "supporting_blocks": blocks,
            "thresholds": {"grid": [4, 4], "min_supporting_blocks": 8, "min_rows_and_columns": 3,
                           "min_quadrants": 3, "min_edge_fraction": .015,
                           "min_increase_factor": 4, "min_affected_rows_per_block": 8,
                           "min_rows_per_sign": 3}}


def corral_streak_evidence(reference_z, post_z):
    """Detect new localized or widespread horizontal tears, without inferring a tip geometry.

    Find row discontinuities on native, unresampled Z. Local tears use background
    registration. Widespread tears require new signed row edges throughout a
    fixed grid, independent of an alignment that damaged scans cannot establish.
    Output regions refer to the pre-contact field, strictly for review.
    """
    reference_z, post_z = np.asarray(reference_z), np.asarray(post_z)
    if (post_z.ndim != 2 or reference_z.shape != post_z.shape or min(post_z.shape) < 128
            or not np.isfinite(post_z).all() or not np.isfinite(reference_z).all()):
        return None
    post = subtract_plane(post_z)
    edges = _streak_edges(post)
    if edges is None:
        return None
    ref = subtract_plane(reference_z)
    reference_edges = _streak_edges(ref)
    if reference_edges is None:
        return None
    widespread = _widespread_streaks(reference_edges, edges)
    if widespread is not None:
        return widespread
    regions = _streak_regions(edges)
    if not regions:
        return None
    height, width = post.shape
    background = np.ones(post.shape, np.float32)
    margin = max(5, round(.03*min(post.shape)))
    for region in regions:
        x0, y0, x1, y1 = region["post_box_px"]
        background[max(0, y0-margin):y1+margin, max(0, x0-margin):x1+margin] = 0
    scale = min(1., 256/max(post.shape))
    size = (round(width*scale), round(height*scale))
    registration = register_corral_translation(
        cv2.resize(ref, size, interpolation=cv2.INTER_AREA),
        cv2.resize(post, size, interpolation=cv2.INTER_AREA),
        after_valid=cv2.resize(background, size, interpolation=cv2.INTER_AREA) >= .999,
    )
    if not registration["verified"]:
        return None
    shift = np.asarray(registration["shift_px"])*[width/size[0], height/size[1]]
    dx, dy = np.rint(shift).astype(int)
    for region in regions:
        x0, y0, x1, y1 = region["post_box_px"]
        if not (0 <= x0-dx < x1-dx <= width and 0 <= y0-dy < y1-dy <= height):
            continue
        prior = np.s_[y0-dy:y1-dy, x0-dx:x1-dx]
        ref_pixels = int(np.count_nonzero(reference_edges[prior]))
        if ref_pixels >= .20*region["edge_pixels"]:
            continue
        old, new = ref[prior], post[y0:y1, x0:x1]
        if min(old.std(), new.std()) == 0:
            continue
        correlation = float(np.corrcoef(old.ravel(), new.ravel())[0, 1])
        if not np.isfinite(correlation) or correlation >= .75:
            continue
        return {"method": CORRAL_STREAK_METHOD, "confidence": "strong", **region,
                "region_norm_xyxy": [(x0-dx)/float(width), (y0-dy)/float(height),
                                     (x1-dx)/float(width), (y1-dy)/float(height)],
                "reference_edge_pixels": ref_pixels, "region_correlation": correlation,
                "background_shift_px": shift.tolist(), "background_score": registration["score"],
                "registration_method": registration["method"]}
    return None
