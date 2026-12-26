"""Visible frame motion, independent of reaction/change classification and STM control."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

import cv2
import numpy as np

from sitetune_stm.domain.values import finite_float
from sitetune_stm.science.leveling import subtract_plane


STABILITY_METHOD = "overlap-ncc-block-motion-v5"
MAX_CORRELATION_SIDE = 512
MIN_CANDIDATE_OVERLAP_FRACTION = .25
MIN_OVERLAP_FRACTION = .5
MIN_BLOCK_CORRELATION = .6
ALIAS_MIN_CORRELATION_GAIN = .0005
ALIAS_MIN_RELATIVE_LOSS_GAIN = .10
NOISE_BASELINE_MULTIPLIER = 4.
NOISE_MAD_MULTIPLIER = 8.
NOISE_BAND_MIN_FRACTION = .05
MAX_BLOCK_ROUNDTRIP_ERROR_PX = 1.
MIN_DEFORMATION_SUPPORT = 3
SEVERE_SCANLINE_FRACTION = .10


@dataclass(frozen=True)
class ScanStability:
    state: str
    dx_px: float = 0.0
    dy_px: float = 0.0
    score: float = 0.0
    reason: str = ""
    tolerance_px: float = 5.0
    motion_px: float | None = None
    overlap_fraction: float = 0.0
    local_matches: tuple[dict, ...] = ()
    method: str = STABILITY_METHOD
    ambiguity_evidence: tuple[dict, ...] = ()
    reason_code: str = ""
    quality_issues: tuple[dict, ...] = ()
    global_state: str = "unmeasured"
    deformation_state: str = "unmeasured"
    deformation_px: float | None = None
    deformation_evidence: dict | None = None
    analysis_region_px: tuple[int, int, int, int] | None = None

    @property
    def stable(self) -> bool:
        return self.state == "stable"

    @property
    def displacement_px(self) -> float:
        """Apparent whole-frame translation, separate from local deformation."""
        return math.hypot(self.dx_px, self.dy_px)

    def to_dict(self) -> dict:
        return {**asdict(self), "displacement_px":self.displacement_px if self.motion_px is not None else None,
                "measured":self.motion_px is not None}


def _scanline_quality(values: np.ndarray, frame: str) -> dict | None:
    """Detect sustained noisy scan bands before matching suppresses line offsets.

    Require both fast-axis roughness and slow-axis discontinuity to rise well
    above this frame's baseline. Isolated scratches, smooth height steps and a
    uniformly fine texture are not sufficient evidence of a damaged band.
    This is a conservative image-quality veto, not a diagnosis of its cause.
    """
    contrast = float(np.percentile(values, 95)-np.percentile(values, 5))
    if contrast <= np.finfo(float).tiny:
        return None
    fast = np.quantile(np.abs(np.diff(values, n=2, axis=1)), .8, axis=1)[1:-1]/contrast
    slow = np.quantile(np.abs(np.diff(values, n=2, axis=0)), .8, axis=1)/contrast
    limits = []
    for profile, floor in ((fast, .02), (slow, .08)):
        baseline = float(np.median(profile))
        spread = 1.4826*float(np.median(np.abs(profile-baseline)))
        limits.append(max(floor, NOISE_BASELINE_MULTIPLIER*baseline,
                          baseline+NOISE_MAD_MULTIPLIER*spread))
    bad = (fast > limits[0]) & (slow > limits[1])
    window = max(5, round(.02*values.shape[0]))
    sustained = np.convolve(bad.astype(float), np.ones(window)/window, mode="same") >= .6
    bounds = np.flatnonzero(np.diff(np.r_[False, sustained, False])).reshape(-1, 2)
    # Endpoints are exclusive original-image rows, independent of scan direction.
    bands = [(int(start+1), int(end+1)) for start, end in bounds
             if end-start >= max(8, math.ceil(.04*values.shape[0]))]
    fraction = sum(end-start for start, end in bands)/values.shape[0]
    if fraction < NOISE_BAND_MIN_FRACTION:
        return None
    return {"frame": frame, "code": "scanline_noise_band", "row_ranges_px": bands,
            "affected_fraction": float(fraction), "bad_row_fraction": float(bad.mean()),
            "fast_curvature_limit": limits[0], "slow_curvature_limit": limits[1],
            "baseline_multiplier": NOISE_BASELINE_MULTIPLIER,
            "mad_multiplier": NOISE_MAD_MULTIPLIER,
            "min_band_fraction": NOISE_BAND_MIN_FRACTION}


def scanline_artifact_mask(leveled: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Mark anomalous fast-axis segments in an already levelled scan.

    A thin scar is a sustained excursion from both adjacent lines, with a
    return to similar heights across its slow-axis width. Smooth molecular
    edges and persistent height steps do not meet that profile. Strong noisy
    bands use the same independent quality check as scan stability.
    """
    height, width = leveled.shape
    invalid = np.zeros((height, width), np.uint8)
    measured = leveled if valid is None else leveled[valid]
    if measured.size == 0:
        return invalid.astype(bool)
    contrast = float(np.diff(np.percentile(measured, (5, 95)))[0])
    if contrast <= np.finfo(float).tiny:
        return invalid.astype(bool)
    curvature = np.abs(np.diff(leveled, n=2, axis=0))
    threshold = max(.05 * contrast, 8 * float(np.median(curvature)))
    abrupt_rows = (np.pad(curvature, ((1, 1), (0, 0))) > threshold).astype(np.uint8)
    run_length = max(12, math.ceil(.07 * width))
    for offset in range(1, min(5, max(2, height // 40 + 1))):
        upper, center, lower = leveled[:-2*offset], leveled[offset:-offset], leveled[2*offset:]
        excursion = np.maximum(center - np.maximum(upper, lower),
                               np.minimum(upper, lower) - center)
        sharp = cv2.dilate(abrupt_rows, np.ones((2 * offset - 1, 1), np.uint8))[offset:-offset]
        peaks = ((excursion > threshold) & (np.abs(upper - lower) < 2 * threshold) & (sharp > 0)).astype(np.uint8)
        if valid is not None:
            peaks &= valid[:-2*offset] & valid[offset:-offset] & valid[2*offset:]
        # Close small gaps within a line only. The horizontal opening rejects
        # points and small blobs, including typical molecular changes.
        joined = cv2.morphologyEx(peaks, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
        runs = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, run_length | 1), np.uint8),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0)
        invalid[offset:-offset] |= runs
    if valid is not None:
        invalid &= valid
    if invalid.any():
        # A set of distinct nearby scratches also degrades the short fragments
        # between their long runs. A single line, even if thick, has one start
        # per column and cannot grow into a cluster.
        spread = cv2.dilate(invalid, np.ones((1, max(7, round(width*.04)) | 1), np.uint8))
        starts = spread.copy()
        starts[1:] &= spread[:-1] == 0
        count = cv2.boxFilter(starts, cv2.CV_32F, (1, max(7, round(height*.032)) | 1),
                              normalize=False, borderType=cv2.BORDER_CONSTANT)
        clustered = cv2.dilate((count >= 3).astype(np.uint8), np.ones((5, 11), np.uint8))
        invalid |= clustered
    # Dense short disturbances may never meet the single-line run length.
    # Require excess curvature in both axes over a local patch to avoid
    # masking a smooth molecule edge or a uniform contrast change.
    fast = np.abs(np.diff(leveled, n=2, axis=1))
    fast_limit = max(.055 * contrast, 8 * float(np.median(fast)))
    slow_limit = max(.09 * contrast, 6 * float(np.median(curvature)))
    texture = (np.pad(fast > fast_limit, ((0, 0), (1, 1))) &
               np.pad(curvature > slow_limit, ((1, 1), (0, 0))))
    if valid is not None:
        texture &= cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    window = (max(9, round(width*.035) | 1), max(7, round(height*.023) | 1))
    dense = cv2.boxFilter(texture.astype(np.float32), -1, window) >= .20
    invalid |= cv2.dilate(dense.astype(np.uint8), np.ones((5, 9), np.uint8))
    band = _scanline_quality(leveled, "image")
    if band is not None:
        for start, end in band["row_ranges_px"]:
            invalid[start:end] = 1
    if valid is not None:
        invalid &= valid
    return invalid.astype(bool)


def _prepare(image: np.ndarray) -> np.ndarray | None:
    values = subtract_plane(image)
    center = float(np.median(values))
    scale = 1.4826*float(np.median(np.abs(values-center)))
    if scale <= 0:
        scale = float(values.std())
    if scale <= np.finfo(float).tiny:
        return None
    values = np.clip((values-center)/scale,-6,6).astype(np.float32)
    # Correct narrow scan-line offsets, preserving slow changes along Y.
    # Matching copies never change raw Z, row order or needle coordinates.
    row = np.median(values,axis=1).reshape(-1,1)
    values -= row-cv2.GaussianBlur(row,(1,0),5)
    values = cv2.GaussianBlur(values,(0,0),.8)
    values -= cv2.GaussianBlur(values,(0,0),max(3.,min(values.shape)/32))
    norm = float(values.std())
    return None if norm < 1e-5 else np.ascontiguousarray(values/norm)


def _rectangle_sums(image, y0, y1, x0, x1):
    integral = cv2.integral(image,sdepth=cv2.CV_64F)
    return (integral[y1[:,None],x1[None,:]]-integral[y0[:,None],x1[None,:]]
            -integral[y1[:,None],x0[None,:]]+integral[y0[:,None],x0[None,:]])


def _correlation_candidates(a, b, *, reference_valid=None, moving_valid=None, ncc_only=False):
    """Linear NCC normalized separately on each actual overlap, without wrap.

    Padding is not image evidence. Unlike a circular phase peak, a translation
    beyond half a frame cannot wrap to the opposite direction.
    """
    height,width = a.shape
    fft_shape = (cv2.getOptimalDFTSize(2*height-1),cv2.getOptimalDFTSize(2*width-1))
    dy,dx = np.arange(1-height,height),np.arange(1-width,width)
    indices = np.ix_(dy%fft_shape[0],dx%fft_shape[1])
    def transform(values):
        return np.fft.rfft2(values, s=fft_shape)
    def cross_sum(reference, moving):
        return np.fft.irfft2(moving*reference.conj(), s=fft_shape)[indices]
    ay0,ay1 = np.maximum(0,-dy),np.minimum(height,height-dy)
    ax0,ax1 = np.maximum(0,-dx),np.minimum(width,width-dx)
    by0,by1 = np.maximum(0,dy),np.minimum(height,height+dy)
    bx0,bx1 = np.maximum(0,dx),np.minimum(width,width+dx)
    geometric_count = (ay1-ay0)[:,None]*(ax1-ax0)[None,:]
    if reference_valid is None and moving_valid is None:
        cross = cross_sum(transform(a), transform(b))
        count = geometric_count
        sa = _rectangle_sums(a,ay0,ay1,ax0,ax1)
        sb = _rectangle_sums(b,by0,by1,bx0,bx1)
        saa = _rectangle_sums(a*a,ay0,ay1,ax0,ax1)
        sbb = _rectangle_sums(b*b,by0,by1,bx0,bx1)
    else:
        # Compute both means and variances on exactly the same measured
        # background at each shift. A mask edge must not look like a feature.
        am, bm = transform(reference_valid), transform(moving_valid)
        av, bv = transform(a*reference_valid), transform(b*moving_valid)
        cross = cross_sum(av, bv)
        count = np.maximum(1, np.rint(cross_sum(am, bm)))
        sa, sb = cross_sum(av, bm), cross_sum(am, bv)
        saa = cross_sum(transform(a*a*reference_valid), bm)
        sbb = cross_sum(am, transform(b*b*moving_valid))
    va = np.maximum(saa-sa*sa/count,0)
    vb = np.maximum(sbb-sb*sb/count,0)
    denominator = np.sqrt(va*vb)
    score = np.divide(cross-sa*sb/count,denominator,out=np.full_like(cross,-1.),where=denominator>1e-8)
    # A wider search diagnoses lost overlap instead of reporting an unrelated
    # small shift from a severely constrained search area.
    score[geometric_count < a.size*MIN_CANDIDATE_OVERLAP_FRACTION] = -1
    score[count < geometric_count*.4] = -1
    score[(ay1-ay0) < height*.3,:] = -1
    score[:,(ax1-ax0) < width*.3] = -1
    score = np.clip(score,-1,1).astype(np.float32)
    maxima = cv2.dilate(score,np.ones((7,7),np.uint8))
    ys,xs = np.nonzero((score >= maxima-1e-7) & (score > .35))
    order = sorted(zip(ys,xs),key=lambda p: (-float(score[p]),abs(int(dx[p[1]]))+abs(int(dy[p[0]]))))
    candidates = []
    for y,x in order:
        if any(math.hypot(dx[x]-p[0],dy[y]-p[1]) < 3 for p in candidates):
            continue
        candidates.append((float(dx[x])+_peak_offset(score[y],x),
                           float(dy[y])+_peak_offset(score[:,x],y),float(score[y,x])))
        if len(candidates) == 8:
            break
    if ncc_only:
        return candidates
    # Fractional interpolation can lower an integer NCC peak in dense lattices.
    # Keep independent phase/zero seeds, then rank only after subpixel matching.
    window = cv2.createHanningWindow((width,height),cv2.CV_32F)
    for taper in (None,window):
        (u,v),response = cv2.phaseCorrelate(a.copy(),b.copy(),taper)
        if response > .05 and np.isfinite((u,v,response)).all():
            candidates.append((float(u),float(v),float(response)))
    candidates.append((0.,0.,0.))
    return candidates


def _peak_offset(values, index):
    if index == 0 or index == len(values)-1:
        return 0.
    left,middle,right = map(float,values[index-1:index+2])
    curvature = left-2*middle+right
    return float(np.clip(.5*(left-right)/curvature,-.5,.5)) if curvature < -1e-8 else 0.


def _template_peak(search, template):
    if any(size < required for size, required in zip(search.shape, template.shape, strict=True)):
        return None
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(scores)
    # A boundary peak can hide a larger displacement outside the search.
    if score < MIN_BLOCK_CORRELATION or px in (0, scores.shape[1]-1) or py in (0, scores.shape[0]-1):
        return None
    return px+_peak_offset(scores[py], px), py+_peak_offset(scores[:, px], py), float(score)


def _verify_blocks(a, b, dx, dy):
    height,width = a.shape
    x0,x1 = max(0,math.ceil(-dx))+2,min(width,math.floor(width-dx))-2
    y0,y1 = max(0,math.ceil(-dy))+2,min(height,math.floor(height-dy))-2
    if min(x1-x0,y1-y0) < 30:
        return (),0
    patch_w,patch_h = min(128,(x1-x0)//4),min(128,(y1-y0)//4)
    radius = max(4,min(24,math.ceil(min(a.shape)*.035)))
    if min(x1-x0-patch_w-2*radius, y1-y0-patch_h-2*radius) <= 0:
        return (),0
    matches,textured = [],0
    # Leave room on both sides to avoid losing outward-moving edge patches.
    for cy in np.linspace(y0+radius+patch_h/2,y1-radius-patch_h/2,3):
        for cx in np.linspace(x0+radius+patch_w/2,x1-radius-patch_w/2,3):
            x,y = int(round(cx-patch_w/2)),int(round(cy-patch_h/2))
            template = a[y:y+patch_h,x:x+patch_w]
            if float(template.std()) < .08:
                continue
            textured += 1
            sx,sy = max(0,math.floor(x+dx)-radius),max(0,math.floor(y+dy)-radius)
            ex,ey = min(width,math.ceil(x+dx+patch_w)+radius),min(height,math.ceil(y+dy+patch_h)+radius)
            search = b[sy:ey,sx:ex]
            peak = _template_peak(search, template)
            if peak is None:
                continue
            px, py, score = peak
            u, v = sx+px-x, sy+py-y
            # Track back to the original patch. A high forward score alone
            # can accept a neighboring molecule in a repetitive assembly.
            matched = cv2.getRectSubPix(b, (patch_w, patch_h),
                                       (x+(patch_w-1)/2+u, y+(patch_h-1)/2+v))
            rx, ry = max(0, x-radius), max(0, y-radius)
            reverse = _template_peak(a[ry:min(height, y+patch_h+radius),
                                       rx:min(width, x+patch_w+radius)], matched)
            if reverse is None:
                continue
            back_x, back_y, reverse_score = reverse
            error = math.hypot(rx+back_x-x, ry+back_y-y)
            if error > MAX_BLOCK_ROUNDTRIP_ERROR_PX:
                continue
            matches.append({"x_px":float(cx),"y_px":float(cy),"dx_px":u,"dy_px":v,"score":score,
                            "reverse_score":reverse_score, "roundtrip_error_px":float(error)})
    return tuple(matches),textured


def _local_deformation(matches, translation, tolerance_px):
    """Residual motion after subtracting the same whole-frame translation.

    An isolated patch is not frame deformation. Require at least three
    neighboring patches with residual directions within 60 degrees; retain
    isolated differences as evidence instead of inflating the drift value.
    """
    centers = np.array([[p["x_px"], p["y_px"]] for p in matches])
    residuals = np.array([[p["dx_px"], p["dy_px"]] for p in matches])-translation
    lengths = np.linalg.norm(residuals, axis=1)
    magnitude = float(np.percentile(lengths, 90))
    if magnitude < 1e-4:
        magnitude = 0.
    high = set(np.flatnonzero(lengths > tolerance_px+1e-4).tolist())
    steps = np.array([np.median(np.diff(np.unique(centers[:, axis]))) for axis in (0, 1)])
    remaining = set(high)
    groups = []
    while remaining:
        group = [remaining.pop()]
        pending = list(group)
        while pending:
            index = pending.pop()
            neighbors = [other for other in remaining
                         if (np.sum(np.abs(centers[index]-centers[other])/steps) <= 1.1
                             and np.dot(residuals[index], residuals[other])
                                 >= .5*lengths[index]*lengths[other])]
            remaining.difference_update(neighbors)
            group.extend(neighbors)
            pending.extend(neighbors)
        groups.append(sorted(group))
    support = max(map(len, groups), default=0)
    exceeded = support >= MIN_DEFORMATION_SUPPORT
    state = "within_tolerance"
    if high:
        state = "exceeded" if exceeded else "isolated_difference"
    evidence = {"residual_definition":"block_translation_minus_global_translation", "percentile":90,
                "limit_px":float(tolerance_px), "high_blocks":len(high), "coherent_support":support,
                "min_coherent_support":MIN_DEFORMATION_SUPPORT, "groups":groups,
                "max_roundtrip_error_px":MAX_BLOCK_ROUNDTRIP_ERROR_PX}
    measured = tuple({**point, "residual_dx_px":float(residual[0]), "residual_dy_px":float(residual[1]),
                      "residual_px":float(length)} for point, residual, length in zip(matches, residuals, lengths, strict=True))
    return state, magnitude, evidence, measured


def _alignment_score(a, b, dx, dy):
    """Compare at fractional coordinates; integer peak scores favor aliasing."""
    height,width = a.shape
    aligned = cv2.warpAffine(b,np.float32(((1,0,dx),(0,1,dy))),(width,height),
                            flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
    x0,x1 = max(0,math.ceil(-dx))+4,min(width,math.floor(width-dx))-4
    y0,y1 = max(0,math.ceil(-dy))+4,min(height,math.floor(height-dy))-4
    x,y = a[y0:y1,x0:x1].ravel(),aligned[y0:y1,x0:x1].ravel()
    if x.size < 256 or min(float(x.std()),float(y.std())) < .05:
        return 0.
    return float(np.clip(np.corrcoef(x,y)[0,1],-1,1))


def _compare_aliases(a, b, first, second, *, reference_valid=None, moving_valid=None):
    """Compare competing shifts on identical pixels, without a small-motion prior.

    Whole-overlap scores have different spatial support and are not paired
    evidence. Require distributed improvement in correlation loss, with an
    absolute margin so interpolation roundoff cannot resolve a perfect lattice.
    """
    height, width = a.shape
    shifts = np.asarray([first, second], dtype=float)
    start = np.ceil(np.maximum(0, -shifts.min(axis=0))).astype(int) + 4
    end = np.floor(np.minimum([width, height], np.array([width, height])-shifts.max(axis=0))).astype(int) - 4
    evidence = {"first_shift_px": list(map(float, first)), "second_shift_px": list(map(float, second)),
                "common_bounds_px": [*map(int, start), *map(int, end)], "tile_correlations": [], "winner": None,
                "min_correlation_gain": ALIAS_MIN_CORRELATION_GAIN,
                "min_relative_loss_gain": ALIAS_MIN_RELATIVE_LOSS_GAIN}
    if min(end-start) < 32:
        return evidence
    matrices = [np.float32(((1, 0, dx), (0, 1, dy))) for dx, dy in shifts]
    aligned = [cv2.warpAffine(b, matrix, (width, height), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
               for matrix in matrices]
    common = None
    if reference_valid is not None:
        common = reference_valid.copy()
        # A cubic interpolation footprint spans up to four pixels per axis.
        support = cv2.erode(moving_valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        for matrix in matrices:
            common &= cv2.warpAffine(support, matrix, (width, height),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) >= 1
    for rows in np.array_split(np.arange(start[1], end[1]), 2):
        for columns in np.array_split(np.arange(start[0], end[0]), 2):
            region = np.ix_(rows, columns)
            pixels = common[region] if common is not None else slice(None)
            reference = a[region][pixels].ravel()
            values = [image[region][pixels].ravel() for image in aligned]
            if common is not None and reference.size < 64:
                continue
            if min(float(reference.std()), *(float(value.std()) for value in values)) < .05:
                continue
            correlations = [float(np.corrcoef(reference, value)[0, 1]) for value in values]
            if np.isfinite(correlations).all():
                evidence["tile_correlations"].append(correlations)
    if len(evidence["tile_correlations"]) < 4:
        return evidence
    losses = np.maximum(0, 1-np.asarray(evidence["tile_correlations"]))
    for winner in (0, 1):
        other = 1-winner
        improvement = losses[:, other]-losses[:, winner]
        strong = improvement > np.maximum(ALIAS_MIN_CORRELATION_GAIN, .05*losses[:, other])
        if (np.count_nonzero(strong) >= 3
                and float(np.mean(improvement)) > max(
                    ALIAS_MIN_CORRELATION_GAIN, ALIAS_MIN_RELATIVE_LOSS_GAIN*float(losses[:, other].mean()))):
            evidence["winner"] = winner
            break
    return evidence


def _measured_square(valid):
    """Largest common measured square, without filling missing image pixels."""
    best = (0, 0, 0)
    previous = np.zeros(valid.shape[1]+1, dtype=np.int32)
    for y, row in enumerate(valid):
        current = np.zeros_like(previous)
        for x in np.flatnonzero(row):
            current[x+1] = 1 + min(previous[x], previous[x+1], current[x])
            side = int(current[x+1])
            if side > best[2]:
                best = (int(x)+1-side, y+1-side, side)
        previous = current
    return best


def compare_scan_stability(previous: np.ndarray, current: np.ndarray,
                           tolerance_px: float = 5.0, *, check_scanline_quality: bool = True,
                           allow_nonfinite: bool = False) -> ScanStability:
    """Measure apparent motion between same-view, same-scale adjacent frames.

    Positive dx/dy means features move right/down from previous to current.
    The same displacement budget separately bounds whole-frame translation
    and spatially supported residual deformation after subtracting translation.
    It does not change matching quality or resolve genuine position ambiguity.
    Operator-managed surveys may disable the scanline gate and use a common
    finite subregion. analysis_region_px then identifies the measured square;
    overlap_fraction refers to that square, not to fabricated full-frame data.
    """
    tolerance_px = finite_float(tolerance_px,"Drift limit")
    if tolerance_px < 0:
        raise ValueError("Drift limit must be nonnegative")
    def uncertain(reason, **evidence):
        return ScanStability("uncertain",reason=reason,tolerance_px=tolerance_px,**evidence)
    a,b = np.asarray(previous),np.asarray(current)
    if a.ndim != 2 or a.shape != b.shape or min(a.shape) < 48:
        return uncertain("Use same-field images with matching dimensions of at least 48 × 48 pixels", reason_code="input_shape")
    if any(not np.issubdtype(v.dtype,np.number) or not np.isrealobj(v) for v in (a,b)):
        return uncertain("Nonfinite or nonreal image data", reason_code="invalid_pixels")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        if not allow_nonfinite:
            return uncertain("Nonfinite or nonreal image data", reason_code="invalid_pixels")
        x, y, side = _measured_square(np.isfinite(a) & np.isfinite(b))
        if side < 48:
            return uncertain("Too little measured overlap for 2D drift", reason_code="matching_failed")
        # Pixel spacing and axes are unchanged. Only this measured subregion
        # supplies motion/overlap evidence; the archived images keep every NaN.
        result = compare_scan_stability(a[y:y+side,x:x+side], b[y:y+side,x:x+side], tolerance_px,
                                       check_scanline_quality=check_scanline_quality)
        return replace(result, analysis_region_px=(x,y,x+side,y+side))
    quality_issues = tuple(issue for image, frame in ((a, "previous"), (b, "current"))
                           if check_scanline_quality and
                           (issue := _scanline_quality(subtract_plane(image), frame)) is not None)
    if quality_issues:
        details = []
        for issue in quality_issues:
            frame = "Previous frame" if issue["frame"] == "previous" else "Current frame"
            rows = ", ".join(f"{start+1}–{end}" for start, end in issue["row_ranges_px"])
            details.append(f"{frame} · Streaks or high-frequency noise near row {rows} (height {issue['affected_fraction']:.0%})")
        return ScanStability("quality_error", reason="Image quality issue · "+" · ".join(details)+" · Drift unverified",
                             tolerance_px=tolerance_px, reason_code="scanline_noise_band",
                             quality_issues=quality_issues)
    identical = np.array_equal(a,b)
    a,b = _prepare(a),_prepare(b)
    if a is None or b is None:
        return uncertain("No matchable structure", reason_code="low_texture")
    for image in (a,b):
        gy,gx = np.gradient(image)
        energy = np.array([[np.mean(gx*gx),np.mean(gx*gy)],[np.mean(gx*gy),np.mean(gy*gy)]])
        eigenvalues = np.linalg.eigvalsh(energy)
        if eigenvalues[0] < eigenvalues[1]*.003:
            return uncertain("One-dimensional stripes cannot resolve 2D motion", reason_code="one_dimensional_structure")
    ratio = min(1.,MAX_CORRELATION_SIDE/max(a.shape))
    small_shape = (max(1,round(a.shape[1]*ratio)),max(1,round(a.shape[0]*ratio)))
    ca,cb = (cv2.resize(image,small_shape,interpolation=cv2.INTER_AREA) for image in (a,b))
    scale_x,scale_y = a.shape[1]/ca.shape[1],a.shape[0]/ca.shape[0]
    candidates = _correlation_candidates(ca,cb)
    verified = []
    for dx,dy,score in candidates:
        dx,dy = dx*scale_x,dy*scale_y
        overlap = max(0,1-abs(dx)/a.shape[1])*max(0,1-abs(dy)/a.shape[0])
        # A correlation peak is only a proposal. Low-overlap proposals need
        # the same spatial/block verification before their overlap is evidence.
        if overlap < MIN_CANDIDATE_OVERLAP_FRACTION:
            continue
        matches,textured = _verify_blocks(a,b,dx,dy)
        if len(matches) < max(5,math.ceil(textured*.7)):
            continue
        all_matches = matches
        shifts = np.array([[p["dx_px"],p["dy_px"]] for p in matches])
        median = np.median(shifts,axis=0)
        if np.linalg.norm(median-[dx,dy]) > max(2.,min(a.shape)*.02):
            continue
        # A single changed molecule or bad scan line must not define frame
        # drift. Retain distributed, coherent local motion (including gradual
        # within-frame drift), rejecting isolated displacement outliers.
        residuals = np.linalg.norm(shifts-median,axis=1)
        center = float(np.median(residuals))
        spread = 1.4826*float(np.median(np.abs(residuals-center)))
        inliers = residuals <= max(1.,center+3*spread)
        matches = tuple(p for p,keep in zip(matches,inliers,strict=True) if keep)
        # A spatially distributed majority defines translation. Other
        # bidirectionally verified blocks still contribute to deformation.
        if len(matches) < max(5, math.floor(len(all_matches)/2)+1):
            continue
        median = np.median(shifts[inliers],axis=0)
        centers = np.array([[p["x_px"],p["y_px"]] for p in matches])
        if min(np.ptp(centers,axis=0)/np.array([a.shape[1]-abs(median[0]),a.shape[0]-abs(median[1])])) < .3:
            continue
        score = _alignment_score(a,b,*median)
        overlap = max(0,1-abs(median[0])/a.shape[1])*max(0,1-abs(median[1])/a.shape[0])
        if score >= .5:
            verified.append((median,matches,score,overlap,all_matches))
    if not verified:
        return uncertain("Too few reliable patch matches. Check field, scale and image quality.",
                         reason_code="matching_failed")
    verified.sort(key=lambda item:-item[2])
    top_score = verified[0][2]
    contenders = []
    for entry in verified:
        if top_score-entry[2] > max(.001, .08*(1-top_score)):
            continue
        if not any(np.linalg.norm(entry[0]-other[0]) <= 3 for other in contenders):
            contenders.append(entry)
    ambiguity_evidence = []
    if len(contenders) > 1:
        wins = [0]*len(contenders)
        for i, first in enumerate(contenders):
            for j in range(i+1, len(contenders)):
                evidence = _compare_aliases(a, b, first[0], contenders[j][0])
                ambiguity_evidence.append(evidence)
                if evidence["winner"] is not None:
                    wins[i if evidence["winner"] == 0 else j] += 1
        winners = [i for i, count in enumerate(wins) if count == len(contenders)-1]
        if len(winners) != 1:
            return uncertain("Periodic structure gives multiple plausible shifts",
                             score=top_score, overlap_fraction=verified[0][3],
                             ambiguity_evidence=tuple(ambiguity_evidence), reason_code="ambiguous_translation")
        selected = contenders[winners[0]]
    else:
        selected = verified[0]
    median,matches,score,overlap,all_matches = selected
    dx,dy = map(float,median)
    if overlap < MIN_OVERLAP_FRACTION:
        return uncertain(f"Verified overlap {overlap:.0%} is below 50%. Drift inconclusive.",
                         dx_px=dx, dy_px=dy, score=score, overlap_fraction=overlap, local_matches=matches,
                         ambiguity_evidence=tuple(ambiguity_evidence), reason_code="insufficient_overlap")
    motion = math.hypot(dx,dy)
    if identical or motion < 1e-4:
        motion = dx = dy = 0.
    global_centers = {(point["x_px"], point["y_px"]) for point in matches}
    all_matches = tuple({**point, "global_inlier":(point["x_px"], point["y_px"]) in global_centers}
                        for point in all_matches)
    if identical:
        all_matches = tuple({**point, "dx_px":0., "dy_px":0.} for point in all_matches)
    deformation_state, deformation, evidence, measured = _local_deformation(all_matches, [dx,dy], tolerance_px)
    drift = motion > tolerance_px+1e-6
    deformed = deformation_state == "exceeded"
    state, code = "stable", "within_tolerance"
    if drift:
        state, code = "drift", "motion_and_deformation_exceeded" if deformed else "motion_exceeded"
    elif deformed:
        state, code = "deformation", "deformation_exceeded"
    reason = "Drift exceeds limit" if drift else "Drift within limit"
    if deformed:
        reason += " · Local distortion exceeds limit"
    elif deformation_state == "isolated_difference":
        reason += " · Isolated local differences"
    else:
        reason += " · Local distortion within limit"
    return ScanStability(state,dx,dy,float(score),reason,tolerance_px,motion,overlap,measured,
        ambiguity_evidence=tuple(ambiguity_evidence),
        reason_code=code,
        global_state="exceeded" if drift else "within_tolerance", deformation_state=deformation_state,
        deformation_px=deformation, deformation_evidence=evidence)
