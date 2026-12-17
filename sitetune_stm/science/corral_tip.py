"""Compare a verification scan with its pre-contact Z image for imaging faults."""
import math

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from sitetune_stm.science.corral_registration import register_corral_translation
from sitetune_stm.science.leveling import subtract_plane
from sitetune_stm.science.scan_stability import scanline_artifact_mask


CORRAL_REPLICA_METHOD = "reference-two-image-heldout-v3"
CORRAL_LOCAL_REPLICA_METHOD = "local-reference-two-image-heldout-v2"
CORRAL_STREAK_METHOD = "reference-row-tearing-v2"
REFERENCE_DETAIL_STD = .10
MAX_DETAIL_GAIN = 5.
CORRAL_TIP_REVIEW_PROFILE = "shared-spatial-support-v2"

# Both modes share the same conservative scan and rescan evidence limits.
# Autocorrelation measures repeated texture, not the amplitude of a second apex;
# reference fits separately measure the relative contribution of both copies.
CORRAL_SPATIAL_TIP_THRESHOLDS = {
    "min_correlation": .70,
    "min_prominence": .10,
    "min_directional_correlation": .30,
    "min_block_correlation": .40,
    "min_supporting_blocks": 3,
    "min_separated_correlation": .40,
    "min_separated_regions": 3,
}
CORRAL_REFERENCE_TIP_THRESHOLDS = {
    "min_test_r2": .80,
    "min_residual_reduction": .45,
    "min_secondary_weight_ratio": .40,
    "min_support_tiles": 6,
    "min_support_fraction": .40,
    "min_rows_and_columns": 3,
}


def corral_tip_evidence(evidence):
    """Filter single-frame and reference fits for both experimental modes.

    A single review-level hint never permits contact. A reference fit must
    show a substantial second image on held-out, spatially distributed blocks.
    Both experiment modes use the same criteria, including periodic surfaces.
    """
    if evidence is None:
        return None
    result = dict(evidence)
    original = evidence.get("confidence")
    if evidence.get("review_profile") == CORRAL_TIP_REVIEW_PROFILE:
        return result

    def number(value):
        return (isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_)) and math.isfinite(value))

    def above(value, minimum):
        return number(value) and value >= minimum

    def reference_blocks(measured):
        t = CORRAL_REFERENCE_TIP_THRESHOLDS
        return [block for block in measured.get("block_evidence") or () if isinstance(block, dict)
                and above(block.get("test_r2"), t["min_test_r2"])
                and above(block.get("residual_reduction"), t["min_residual_reduction"])
                and above(block.get("secondary_weight_ratio"), t["min_secondary_weight_ratio"])]

    def reference_failures(measured):
        t = CORRAL_REFERENCE_TIP_THRESHOLDS
        failures = []
        for name, threshold in (("median_test_r2", "min_test_r2"),
                                ("median_residual_reduction", "min_residual_reduction"),
                                ("median_secondary_weight_ratio", "min_secondary_weight_ratio")):
            if not above(measured.get(name), t[threshold]):
                failures.append(name)
        supported = reference_blocks(measured)
        total = measured.get("tested_tiles")
        if (len(supported) < t["min_support_tiles"] or not number(total) or total <= 0
                or len(supported) / total < t["min_support_fraction"]):
            failures.append("distributed_support_fraction")
        if any(len({b.get(axis) for b in supported if number(b.get(axis))}) < t["min_rows_and_columns"]
               for axis in ("row", "col")):
            failures.append("distributed_rows_and_columns")
        return failures

    method = evidence.get("method")
    failures = []
    if method == CORRAL_LOCAL_REPLICA_METHOD:
        thresholds = CORRAL_REFERENCE_TIP_THRESHOLDS
        windows = evidence.get("local_windows") or ()
        qualified = [dict(window, block_evidence=reference_blocks(window))
                     for window in windows if isinstance(window, dict) and not reference_failures(window)]
        if not qualified:
            failures.append("no_local_window_above_corral_thresholds")
        elif original == "strong":
            # Pair matching must use the same windows that justified strong
            # classification; preserve all rejected windows as diagnostics.
            result["local_windows"] = qualified
            result["reviewed_local_windows"] = list(windows)
            best = max(qualified, key=lambda window: (window["support_tiles"], window["median_test_r2"]))
            result["dx_px"], result["dy_px"] = best["dx_px"], best["dy_px"]
    elif method == CORRAL_REPLICA_METHOD:
        thresholds = CORRAL_REFERENCE_TIP_THRESHOLDS
        failures = reference_failures(evidence)
    else:
        thresholds = CORRAL_SPATIAL_TIP_THRESHOLDS
        for key, threshold in (("correlation", "min_correlation"), ("prominence", "min_prominence")):
            if not above(evidence.get(key), thresholds[threshold]):
                failures.append(key)
        directions = evidence.get("directional_correlation") or ()
        if len(directions) != 2 or not all(above(v, thresholds["min_directional_correlation"]) for v in directions):
            failures.append("directional_correlation")
        blocks = evidence.get("supporting_blocks") or ()
        if sum(isinstance(block, dict) and above(block.get("correlation"), thresholds["min_block_correlation"])
               for block in blocks) < thresholds["min_supporting_blocks"]:
            failures.append("supporting_blocks")
        separated = evidence.get("separated_correlations") or ()
        if sum(above(value, thresholds["min_separated_correlation"]) for value in separated) < thresholds["min_separated_regions"]:
            failures.append("separated_regions")
    result.update(review_profile=CORRAL_TIP_REVIEW_PROFILE, original_confidence=original,
                  review_thresholds=dict(thresholds))
    if method == CORRAL_REPLICA_METHOD and original == "strong" and above(evidence.get("tested_tiles"), 1):
        # A uniformly faint copy is evidence only when it explains almost all
        # of the residual across most of the field. Keep the usual spatial gate.
        weak = "median_secondary_weight_ratio"
        if (weak in failures and above(evidence.get("median_secondary_weight_ratio"), .20)
                and above(evidence.get("median_test_r2"), .95)
                and above(evidence.get("median_residual_reduction"), .80)):
            support = [item for item in evidence.get("block_evidence") or ()
                       if isinstance(item, dict) and above(item.get("test_r2"), .95) and above(item.get("residual_reduction"), .80)
                       and above(item.get("secondary_weight_ratio"), .20)]
            if (len(support) >= max(6, .75 * evidence["tested_tiles"])
                    and all(len({item[axis] for item in support if number(item.get(axis))}) >= 3
                            for axis in ("row", "col"))):
                failures = []
                result["distributed_weak_copy"] = True
        if failures and set(failures) <= {"distributed_support_fraction", "median_residual_reduction"}:
            strong_sites = [b for b in reference_blocks(evidence) if number(b.get("row")) and number(b.get("col"))]
            if (len(strong_sites) >= thresholds["min_support_tiles"]
                    and len(evidence["block_evidence"]) >= thresholds["min_support_fraction"] * evidence["tested_tiles"]
                    and len(evidence.get("supported_image_offsets_px") or ()) == 1):
                result["repeat_check_tiles"] = [[b["row"], b["col"]] for b in strong_sites]
    if original != "strong" or failures:
        result["confidence"] = "review"
        result["review_reason"] = ("below_corral_blocking_thresholds" if original == "strong"
                                   else "original_review_hint")
        if failures:
            result["review_threshold_failures"] = failures
    return result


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


def _details(z):
    finite = np.isfinite(z)
    if finite.mean() < .95:
        return None
    image = subtract_plane(z)
    image[~finite] = np.median(image[finite])
    valid = finite & ~scanline_artifact_mask(image, finite)
    if valid.mean() < .90:
        return None
    lo, hi = np.percentile(image[valid], (2, 98))
    if hi <= lo:
        return None
    image = np.clip((image-lo)/(hi-lo), -.2, 1.2).astype(np.float32)
    # Normalize the blur by measured coverage so bad lines do not produce ghost edges.
    weight = valid.astype(np.float32)
    def blur(sigma):
        return (cv2.GaussianBlur(image*weight, (0, 0), sigma) /
                np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma), 1.e-6))
    return blur(1.)-blur(9.), valid


def _proposals(ref, post, valid, training, anchor_pad, search_pad):
    def peaks(template, pad, cutoff, count):
        crop = np.s_[pad:-pad, pad:-pad]
        mask = (valid[crop] & training[crop]).astype(np.uint8)
        if mask.sum() < .35*mask.size:
            return []
        scores = cv2.matchTemplate(ref, template, cv2.TM_CCOEFF_NORMED, mask=mask)
        scores[~np.isfinite(scores)] = -1
        maxima = scores == cv2.dilate(scores, np.ones((9, 9), np.uint8))
        maxima[[0,-1], :] = False
        maxima[:, [0,-1]] = False
        locations = np.argwhere(maxima & (scores >= cutoff))
        return [tuple(yx-pad) for yx in sorted(locations, key=lambda yx: -scores[tuple(yx)])[:count]]

    main = peaks(post[anchor_pad:-anchor_pad, anchor_pad:-anchor_pad], anchor_pad, .35, 1)
    if not main:
        return []
    dy, dx = main[0]
    h, w = post.shape
    p = search_pad
    primary = ref[p+dy:h-p+dy, p+dx:w-p+dx]
    current = post[p:h-p, p:w-p]
    use = training[p:h-p, p:w-p] & valid[p:h-p, p:w-p]
    x, y = primary[use], current[use]
    if min(x.std(), y.std()) < .035:
        return []
    beta = np.sum((x-x.mean())*(y-y.mean())) / np.sum((x-x.mean())**2)
    residual = current - beta*primary
    return [(main[0], secondary) for secondary in peaks(residual, p, .33, 4)
            if np.linalg.norm(np.subtract(secondary, main[0])) >= 5]


def _refine_shifts(ref, post, valid, training, candidates, pad):
    """Fit both translations together. The stronger peak can lie between two copies."""
    if not candidates:
        return candidates
    first, second = candidates[0]
    start = np.ravel((first, second)).astype(float)
    radius = min(pad // 4, 20)
    border = int(np.max(np.abs(start))) + radius + 1
    region = np.s_[border:-border, border:-border]
    rows, cols = np.nonzero((training & valid)[region])
    if len(rows) < 128:
        return candidates
    # Fit only on the discovery half. The untouched blocks below must still
    # distinguish a replica from a single broadened or displaced image.
    step = math.ceil(len(rows) / 4096)
    coords = np.array([rows[::step], cols[::step]]) + border
    target = post[tuple(coords)].astype(float)

    def residual(shifts):
        a, b = (map_coordinates(ref, coords + shift[:, None], order=1, output=float)
                for shift in shifts.reshape(2, 2))
        design = np.column_stack((a, b, np.ones_like(a)))
        weights = np.linalg.lstsq(design, target, rcond=None)[0]
        return design @ weights - target

    fit = least_squares(residual, start, bounds=(start-radius, start+radius), max_nfev=12)
    main, replica = np.rint(fit.x.reshape(2, 2)).astype(int)
    side = min(ref.shape)
    if (np.max(np.abs(main)) >= side//6 - max(3, side//40)
            or np.max(np.abs(replica)) > pad or np.linalg.norm(main-replica) < 5):
        return candidates
    return [(tuple(main), tuple(replica))] + [(tuple(main), other) for _, other in candidates[1:]]


def _two_dimensional(z):
    gy, gx = np.gradient(z)
    gradients = np.stack((gy.ravel(), gx.ravel()))
    values = np.linalg.eigvalsh(gradients @ gradients.T)
    return values[0] >= .08*max(values[1], 1.e-6)


def _single_apex_blurs(ref, post, training, anchor):
    """Fit broadened single images on discovery pixels, without using validation blocks."""
    size = min(ref.shape)
    pad = size//6
    search = max(3, size//40)
    y, x = anchor
    h, w = ref.shape
    crop = np.s_[pad:-pad, pad:-pad]
    target = post[crop]
    mask = training[crop].astype(np.uint8)
    fits = []
    for angle in np.arange(0, 180, 22.5):
        direction = np.array([np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))])
        best = None
        for sigma in (2., 5., 10., 18.):
            radius = int(np.ceil(2.5*sigma))
            line = np.arange(-radius, radius+.25, .5)
            iy, ix = np.rint(line[:, None]*direction).astype(int).T + radius
            kernel = np.zeros((2*radius+1, 2*radius+1), np.float32)
            np.add.at(kernel, (iy, ix), np.exp(-.5*(line/sigma)**2))
            kernel /= kernel.sum()
            smooth = cv2.filter2D(ref, -1, kernel)
            window = smooth[pad+y-search:h-pad+y+search, pad+x-search:w-pad+x+search]
            scores = cv2.matchTemplate(window, target, cv2.TM_CCOEFF_NORMED, mask=mask)
            score = float(np.nanmax(scores))
            if best is None or score > best[0]:
                best = score, smooth
        fits.append(best)
    fits.sort(key=lambda pair: -pair[0])
    return [smooth for _, smooth in fits[:3]]


def _validate(ref, post, ref_valid, post_valid, candidates, tile, pad, blurs):
    # Each displacement proposal used only the other colour of the checkerboard.
    # Give the single-image alternative its best own local translation on each test block.
    h, w = post.shape
    records = [[] for _ in candidates]
    tested = np.zeros(len(candidates), dtype=int)
    for row in range(h//tile):
        for col in range(w//tile):
            if (row+col)%2 == 0:
                continue
            y, x = row*tile+3, col*tile+3
            side = tile-6
            region = np.s_[y:y+side, x:x+side]
            target = post[region]
            if not post_valid[region].all() or target.std() < .045 or not _two_dimensional(target):
                continue
            window = np.s_[max(0,y-pad):min(h,y+side+pad), max(0,x-pad):min(w,x+side+pad)]
            single = max(float(cv2.matchTemplate(image[window], target, cv2.TM_CCOEFF_NORMED).max())
                         for image in (ref, *blurs))
            yy, xx = np.indices(target.shape)
            # Interleave subpatches so the calibration sees both bright and dark
            # features; the other subpatches are used only for scoring.
            band = max(3, tile//8)
            train = (yy//band + xx//band)%2 == 0
            response = target[~train].astype(float)
            total = ((response-response.mean())**2).sum()
            for index, shifts in enumerate(candidates):
                crops = []
                for dy, dx in shifts:
                    ty, tx = y+dy, x+dx
                    rect = np.s_[ty:ty+side, tx:tx+side]
                    if min(ty, tx) < 0 or ty+side > h or tx+side > w or not ref_valid[rect].all():
                        break
                    crops.append(ref[rect])
                if len(crops) < 2:
                    continue
                tested[index] += 1
                if min(a.std() for a in crops) < .035:
                    continue
                matrix = np.stack([*crops, np.ones_like(target)], axis=-1)
                coefficients = np.linalg.lstsq(matrix[train], target[train], rcond=None)[0]
                if min(coefficients[:2]) < .15 or np.max(coefficients[:2]) > 2:
                    continue
                residual = response-matrix[~train] @ coefficients
                r2 = 1 - (residual@residual)/max(total, 1.e-8)
                # Use the same validation pixels for both single-shift alternatives.
                single2 = max(single**2, *(np.corrcoef(a[~train], response)[0,1]**2 for a in crops))
                improvement = (r2-single2)/max(1.e-8, 1-single2)
                # If a single (possibly blurred) image already fits closely,
                # a second copy must remove most of the remaining error.
                if single > .95 and improvement < .65:
                    continue
                if (r2 >= .60 and improvement >= .23 and _two_dimensional(crops[0])
                        and _two_dimensional(crops[1]) and abs(np.corrcoef(*[a.ravel() for a in crops])[0,1]) < .75):
                    ratio = float(min(coefficients[:2]) / max(coefficients[:2]))
                    records[index].append((row, col, float(r2), float(improvement), ratio))
    supported = []
    for shifts, blocks, total in zip(candidates, records, tested, strict=True):
        if len(blocks) < max(5, .25*total):
            continue
        rows, cols, r2, gain, ratios = np.asarray(blocks).T
        if len(set(rows)) < 3 or len(set(cols)) < 3:
            continue
        supported.append((float(np.median(r2)), shifts, blocks, int(total),
                          float(np.median(gain)), float(np.median(ratios))))
    # A lattice alias can score almost perfectly in a handful of patches. Give
    # every held-out tile one vote, weighted by the error the second copy removes.
    return sorted(supported, key=_spatial_gain, reverse=True)


def _spatial_gain(fit):
    return sum(block[3] for block in fit[2])


def _equivalent_offsets(supported, ref, ref_valid, validation, tile):
    """Retain near-equal alternatives only when the reference has the same features there."""
    score, (main, first), best_blocks, *_ = supported[0]
    best_sites = {(r, c) for r, c, *_ in best_blocks}
    offsets = []
    correlations = []
    h, w = ref.shape
    best_gain = _spatial_gain(supported[0])
    for alternative in supported:
        other_score, (_, second), blocks, *_ = alternative
        if score-other_score > .06 or _spatial_gain(alternative) < .5*best_gain:
            continue
        dy, dx = first
        sy, sx = second
        y, x = max(0,-dy,-sy), max(0,-dx,-sx)
        bottom, right = min(h,h-dy,h-sy), min(w,w-dx,w-sx)
        a = np.s_[y+dy:bottom+dy, x+dx:right+dx]
        b = np.s_[y+sy:bottom+sy, x+sx:right+sx]
        valid = validation[y:bottom, x:right] & ref_valid[a] & ref_valid[b]
        if valid.sum() < .05*h*w:
            return None
        common = best_sites.intersection((r, c) for r, c, *_ in blocks)
        if len(common) < 3 or min(len({site[i] for site in common}) for i in (0, 1)) < 2:
            return None
        # Test equivalence where BOTH models independently predicted the data,
        # additionally checking the entire common field for contradictory evidence.
        common_sites = np.zeros((h, w), bool)
        for row, col in common:
            common_sites[row*tile+3:(row+1)*tile-3, col*tile+3:(col+1)*tile-3] = True
        measured = valid & common_sites[y:bottom, x:right]
        correlation = float(np.corrcoef(ref[a][measured], ref[b][measured])[0,1])
        whole = float(np.corrcoef(ref[a][valid], ref[b][valid])[0,1])
        if not (correlation >= .95 and whole >= .80):
            return None
        offsets.append([int(main[1]-sx), int(main[0]-sy)])
        correlations.append(correlation)
    return offsets, correlations


def _corral_replica_in_field(reference_z, post_z, *, full_field=False):
    """Test one field against its pre-contact measurement using held-out blocks."""
    if reference_z.shape != post_z.shape or reference_z.ndim != 2 or min(post_z.shape) < 128:
        return None
    before, after = _details(reference_z), _details(post_z)
    if before is None or after is None:
        return None
    ref, ref_valid = before
    post, post_valid = after
    gain = 1.
    if full_field:
        # At high sampling density, a molecular feature can be much wider than
        # the detail filter. Calibrate both images from the same reference;
        # never amplify a faint post image or a small corner independently.
        spread = float(ref[ref_valid].std())
        if spread < REFERENCE_DETAIL_STD:
            gain = REFERENCE_DETAIL_STD / max(spread, REFERENCE_DETAIL_STD / MAX_DETAIL_GAIN)
            ref *= gain
            post *= gain
    size = min(ref.shape)
    tile, pad = size//8, round(.28*size)
    yy, xx = np.indices(ref.shape)
    training = (yy//tile+xx//tile)%2 == 0
    candidates = _proposals(ref, post, post_valid, training, size//9, pad)
    if not candidates:
        return None
    candidates = _refine_shifts(ref, post, post_valid, training, candidates, pad)
    blurs = _single_apex_blurs(ref, post, training & post_valid, candidates[0][0])
    supported = _validate(ref, post, ref_valid, post_valid, candidates, tile, pad, blurs)
    if not supported:
        return None
    aliases = _equivalent_offsets(supported, ref, ref_valid, ~training & post_valid, tile)
    if aliases is None:
        # Competing fits already explain these pixels. Cropping the same data
        # must not turn that conflict into permission for an automatic contact.
        return {"method": CORRAL_REPLICA_METHOD, "confidence": "review",
                "reason_code": "ambiguous_reference_offsets"}
    r2, shifts, blocks, total, reduction, ratio = supported[0]
    # x to the right, y down. Shifting the sampling location in the reference
    # has the opposite sign to a displacement of a copy in the resulting image.
    dy, dx = np.subtract(shifts[0], shifts[1])
    return {"method": CORRAL_REPLICA_METHOD, "confidence": "strong",
            "dx_px": int(dx), "dy_px": int(dy),
            "reference_detail_gain": gain,
            "tested_tiles": total, "support_tiles": len(blocks),
            "median_test_r2": r2, "median_residual_reduction": reduction,
            "median_secondary_weight_ratio": ratio,
            "block_evidence": [{"row": r, "col": c, "test_r2": score, "residual_reduction": reduction,
                                "secondary_weight_ratio": balance}
                               for r, c, score, reduction, balance in blocks],
            "supported_image_offsets_px": aliases[0], "alias_source_correlations": aliases[1]}


def consistent_replica_offsets(first, second):
    """The direction from the main image to its replica can reverse sign."""
    ax, ay = first
    bx, by = second
    error = min(math.hypot(ax-bx, ay-by), math.hypot(ax+bx, ay+by))
    return error <= max(1.5, .15 * min(math.hypot(ax, ay), math.hypot(bx, by)))


def corral_replica_evidence(reference_z, post_z):
    """Find double imaging relative to the pre-contact Z, across the field or locally."""
    if reference_z.ndim != 2 or reference_z.shape != post_z.shape:
        return None
    whole = _corral_replica_in_field(reference_z, post_z, full_field=True)
    if whole is not None:
        return whole if whole["confidence"] == "strong" else None
    # Undisturbed pores can dominate a whole-image correlation. These four fixed
    # windows give each corner a full test without searching arbitrary subregions.
    height, width = reference_z.shape
    h, w = 3*height//4, 3*width//4
    if min(h, w) < 128:
        return None
    windows = []
    for y in (0, height-h):
        for x in (0, width-w):
            crop = np.s_[y:y+h, x:x+w]
            measured = _corral_replica_in_field(reference_z[crop], post_z[crop])
            if measured is None:
                continue
            if measured["confidence"] != "strong":
                return None
            offset = measured["dx_px"], measured["dy_px"]
            # Do not let a lattice alias or contradictory local fits authorize recovery.
            if (any(not consistent_replica_offsets(offset, alternative)
                    for alternative in measured["supported_image_offsets_px"])
                    or any(not consistent_replica_offsets(offset, (item["dx_px"], item["dy_px"]))
                           for item in windows)):
                return None
            windows.append({"bounds_px": [x, y, x+w, y+h], **measured})
    if not windows:
        return None
    best = max(windows, key=lambda window: (window["support_tiles"], window["median_test_r2"]))
    return {"method": CORRAL_LOCAL_REPLICA_METHOD, "confidence": "strong",
            "dx_px": best["dx_px"], "dy_px": best["dy_px"], "local_windows": windows}
