"""Plan removals on the 20 nm source image in its original pixel coordinates."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from sitetune_stm.domain.experiment import PhysicalPoint, PixelPoint
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, MAP_PIXELS, ScanConfig
from sitetune_stm.science.coordinates import box_center_axis, pixel_to_stm, stm_to_pixel
from sitetune_stm.science.corral_region import boundary_outline, locate_detected_region, region_center, region_occupants
from sitetune_stm.science.corral_vacancy import CorralVacancy, observed_ridge_at_pickup
from sitetune_stm.science.corral_scan_center import corral_frames_compatible
from sitetune_stm.science.scan_stability import compare_scan_stability
from sitetune_stm.science.survey import survey_assembly_mask


SOURCE_NM = 20.
MODEL_NM = 7.
# A candidate need not be fully covered. The finer scan supplies the molecule evidence.
MIN_ASSEMBLY_COVERAGE = .25
CELL_EDGE_TOLERANCE_NM = 1e-9


def corral_grid(overview):
    """Lay out complete 20 nm cells centred inside the overview."""
    config = overview.config
    columns = math.floor(config.size_x_nm / SOURCE_NM + 1e-8)
    rows = math.floor(config.size_y_nm / SOURCE_NM + 1e-8)
    cells = []
    for row in range(rows):
        cy = config.center_y_nm + (row - (rows-1)/2) * SOURCE_NM
        for column in range(columns):
            cx = config.center_x_nm + (column - (columns-1)/2) * SOURCE_NM
            cell = ScanConfig.from_nanometres(cx, cy, SOURCE_NM, SOURCE_NM, MAP_PIXELS, MAP_PIXELS, (ANALYSIS_CHANNEL,))
            cells.append((f"{row+1}-{column+1}", cell))
    return tuple(cells)


def _corral_axis_windows(extent_nm, pixels):
    """Window starts in local nanometres and the corresponding pixel-centre slices."""
    positions = np.linspace(0, extent_nm, pixels)
    last_start = max(0., extent_nm - SOURCE_NM)
    # Keep exact touching positions available even when 20 nm spans a fractional pixel count.
    touching = np.arange(0, last_start + CELL_EDGE_TOLERANCE_NM, SOURCE_NM)
    starts = np.unique(np.concatenate((positions[positions < last_start - CELL_EDGE_TOLERANCE_NM],
                                       touching[touching < last_start - CELL_EDGE_TOLERANCE_NM],
                                       [last_start])))
    lower = np.searchsorted(positions, starts - CELL_EDGE_TOLERANCE_NM)
    upper = np.searchsorted(positions, starts + SOURCE_NM - CELL_EDGE_TOLERANCE_NM)
    return starts, lower, upper


def corral_cells(overview):
    """Choose non-overlapping 20 nm windows, taking the most covered one first."""
    config = overview.config
    if min(config.size_x_nm, config.size_y_nm) < SOURCE_NM - CELL_EDGE_TOLERANCE_NM:
        return ()
    mask = survey_assembly_mask(overview, SOURCE_NM * 1e-9)
    if mask is None:
        return ()
    starts_x, x0, x1 = _corral_axis_windows(config.size_x_nm, config.pixels_x)
    starts_y, y0, y1 = _corral_axis_windows(config.size_y_nm, config.pixels_y)
    summed = cv2.integral(mask.astype(np.uint8))
    occupied = (summed[y1[:, None], x1] - summed[y0[:, None], x1]
                - summed[y1[:, None], x0] + summed[y0[:, None], x0])
    coverage = occupied / ((y1 - y0)[:, None] * (x1 - x0))

    first_x = config.center_x_nm - (config.size_x_nm - SOURCE_NM) / 2
    first_y = config.center_y_nm - (config.size_y_nm - SOURCE_NM) / 2
    cells = []
    while True:
        row, column = np.unravel_index(coverage.argmax(), coverage.shape)
        if coverage[row, column] < MIN_ASSEMBLY_COVERAGE:
            return tuple(cells)
        x, y = starts_x[column], starts_y[row]
        cell = ScanConfig.from_nanometres(first_x + x, first_y + y, SOURCE_NM, SOURCE_NM,
                                         MAP_PIXELS, MAP_PIXELS, (ANALYSIS_CHANNEL,))
        cells.append((f"A{len(cells) + 1}", cell))
        overlaps_x = np.abs(starts_x - x) < SOURCE_NM - CELL_EDGE_TOLERANCE_NM
        overlaps_y = np.abs(starts_y - y) < SOURCE_NM - CELL_EDGE_TOLERANCE_NM
        coverage[np.ix_(overlaps_y, overlaps_x)] = 0.


def corral_windows(image_shape):
    """Common 7 nm crops for YOLO training and inference on a 20 nm source."""
    height, width = image_shape
    if width != height or width < 48:
        raise ValueError("Corral detection requires a square Z image with equal pixel spacing.")
    tile = round((width-1)*MODEL_NM/SOURCE_NM) + 1
    count = math.ceil((width-tile)/(tile/2)) + 1
    starts = np.unique(np.rint(np.linspace(0, width-tile, count)).astype(int)).tolist()
    return tuple((x, y, tile) for y in starts for x in starts)


@dataclass(frozen=True)
class CorralMolecule:
    center: tuple[float, float]
    ends: tuple[tuple[float, float], tuple[float, float]]
    corners: tuple[tuple[float, float], ...]
    score: float

    @classmethod
    def from_box(cls, corners, score):
        quad = np.asarray(corners, dtype=float).reshape(4, 2)
        center, long_edge = box_center_axis(quad)
        return cls(tuple(center), (tuple(center - long_edge/2), tuple(center + long_edge/2)),
                   tuple(map(tuple, quad)), float(score))


def molecule_pickup_point(scan, molecule, end_index, offset_nm, *, neighbors=(), keep_polygon=()):
    """Project the distance towards the chosen end in calibrated nanometres."""
    if end_index not in (0, 1):
        raise ValueError("Select a valid molecular end.")
    end = PixelPoint(*molecule.ends[end_index])
    if offset_nm is None:
        pixel_to_stm(end, scan.config)
        return end
    distance = float(offset_nm)
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("Pickup offset must be finite and nonnegative.")
    center_xy = pixel_to_stm(PixelPoint(*molecule.center), scan.config)
    end_xy = pixel_to_stm(end, scan.config)
    dx, dy = end_xy.x-center_xy.x, end_xy.y-center_xy.y
    length = math.hypot(dx, dy)
    if not length:
        raise ValueError("Target axis too short.")
    scale = distance * 1e-9 / length
    point = stm_to_pixel(PhysicalPoint(center_xy.x + scale*dx, center_xy.y + scale*dy), scan.config)
    config = scan.config
    if not 0 <= point.u <= config.pixels_x-1 or not 0 <= point.v <= config.pixels_y-1:
        raise ValueError("Pickup site outside the assembly.")
    if len(keep_polygon) and cv2.pointPolygonTest(np.asarray(keep_polygon, np.float32), (point.u, point.v), False) >= 0:
        raise ValueError("Pickup site inside the protected outline.")
    for other in neighbors:
        if other == molecule:
            continue
        if cv2.pointPolygonTest(np.asarray(other.corners, np.float32), (point.u, point.v), False) > 0:
            raise ValueError("Pickup site overlaps a neighbor.")
    return point


def region_pickup(scan, obj, outline, offset_nm, *, neighbors=()):
    """Choose the inward axial offset and keep it on this rod and inside the ring."""
    polygon = np.asarray(outline, dtype=np.float32)
    if cv2.pointPolygonTest(polygon, tuple(obj.center), False) <= 0:
        raise ValueError("Boundary and exterior molecules are protected.")
    toward = region_center(outline) - obj.center
    axis = np.subtract(obj.ends[1], obj.ends[0])
    length = np.linalg.norm(axis)
    sides = np.linalg.norm(np.asarray(obj.corners) - np.roll(obj.corners, 1, axis=0), axis=1)
    if length <= 0 or sides.min() <= 0 or length < 1.2*sides.min():
        raise ValueError("Molecular axis uncertain.")
    projection = float(toward @ axis / length)
    # A subpixel tie has no resolved inward preference. Use the end farther
    # from neighboring rods. Otherwise never substitute the outward end.
    ends = (0, 1) if abs(projection) <= .5 else (int(projection > 0),)
    best = None
    for end in ends:
        point = molecule_pickup_point(scan, obj, end, offset_nm)
        xy = (float(point.u), float(point.v))
        if (cv2.pointPolygonTest(polygon, xy, False) <= 0 or
                cv2.pointPolygonTest(np.asarray(obj.corners, np.float32), xy, True) < -1e-4):
            continue
        clearance = min((-cv2.pointPolygonTest(np.asarray(other.corners, np.float32), xy, True)
                         for other in neighbors if other != obj), default=math.inf)
        if clearance > 0 and (best is None or clearance > best[0]):
            best = (clearance, end, point)
    if best is None:
        raise ValueError("Inward site outside the molecule or corral, or overlapping a neighbor.")
    return best[1], best[2]


def removal_candidates(molecules, keep_polygon):
    """Protect every molecule touching the keep region, including along a concave edge."""
    contour = np.asarray(keep_polygon, dtype=np.float32)
    if (contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 3
            or not np.isfinite(contour).all() or abs(cv2.contourArea(contour)) < 1):
        raise ValueError("Draw a closed outline with positive area inside the source scan.")
    # Each stencil is clipped to the molecule's small bounding box.
    removable = []
    for i, obj in enumerate(molecules):
        quad = np.asarray(obj.corners)
        origin = np.floor(quad.min(axis=0)).astype(int)
        width, height = (np.ceil(quad.max(axis=0)).astype(int) - origin + 1)
        box_mask = np.zeros((height, width), np.uint8)
        keep_mask = np.zeros_like(box_mask)
        cv2.fillConvexPoly(box_mask, np.rint((quad-origin)*16).astype(np.int32), 1, shift=4)
        cv2.fillPoly(keep_mask, [np.rint((contour-origin)*16).astype(np.int32)], 1, shift=4)
        if not np.any(keep_mask & box_mask):
            removable.append(i)
    return removable


class _TiledBoxes:
    """Run at the trained view size, keeping the central portion of each tile."""

    def __init__(self, model):
        self.model = model
        self._recent = []

    def inspect(self, image, *, with_coverage=False, category=None):
        from sitetune_stm.ai.molecule_masks import MoleculeImageQualityError

        for cached_image, cached_category, result, coverage in self._recent:
            if cached_image is image and cached_category == category:
                return (result, coverage) if with_coverage else result
        height, width = image.shape
        # A bare patch can lack contrast. Give overlaps to the nearest usable window.
        owner = np.full(image.shape, -1, np.int32)
        nearest = np.full(image.shape, np.inf, np.float32)
        windows = []
        views = corral_windows(image.shape)
        if getattr(self.model, "corral_full_frame", False):
            views = ((0, 0, width),)
        for x, y, tile in views:
            try:
                patch = image[y:y+tile, x:x+tile]
                if category is None:
                    boxes = self.model.predict_rectangles(patch)
                else:
                    boxes = [(obj.corners, obj.score) for obj in self.model.predict_observations(patch)
                             if obj.category == category]
            except MoleculeImageQualityError:
                continue
            margin = max(1, tile//8)
            x0, x1 = x + (margin if x else 0), x+tile - (margin if x+tile < width else 0)
            y0, y1 = y + (margin if y else 0), y+tile - (margin if y+tile < height else 0)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            distance = (xx-x-(tile-1)/2)**2 + (yy-y-(tile-1)/2)**2
            best = nearest[y0:y1,x0:x1]
            better = distance < best
            owner[y0:y1,x0:x1][better] = len(windows)
            best[better] = distance[better]
            windows.append((x,y,boxes))
        kept = []
        for index, (x, y, boxes) in enumerate(windows):
            for corners, score in boxes:
                quad = np.asarray(corners, dtype=np.float32) + np.float32([x,y])
                u,v = np.rint(quad.mean(axis=0)).astype(int)
                if 0 <= u < width and 0 <= v < height and owner[v,u] == index:
                    kept.append((quad, score))
        unique = []
        for quad, score in sorted(kept, key=lambda item: -item[1]):
            area = cv2.contourArea(quad)
            for previous, _ in unique:
                shared = cv2.intersectConvexConvex(quad, previous)[0]
                if shared >= .65 * (area + cv2.contourArea(previous) - shared):
                    break
            else:
                unique.append((quad, score))
        coverage = owner >= 0
        if not image.flags.writeable:
            self._recent = [(image, category, unique, coverage), *self._recent[:1]]
        return (unique, coverage) if with_coverage else unique


class CorralTargetUnresolved(ValueError):
    """A scan does not uniquely identify the planned molecule and its chosen end."""


def _matches_retained_bridge(observed, end, point, bridge, planned_direction):
    ridge = CorralMolecule.from_box(bridge["post_corners_px"], 0.)
    axis = np.subtract(ridge.ends[1], ridge.ends[0])
    length = np.linalg.norm(axis)
    axis /= length
    if axis @ planned_direction < 0:
        axis = -axis
    normal = np.array((-axis[1], axis[0]))
    width = 2 * np.max(np.abs((np.asarray(ridge.corners)-ridge.center) @ normal))
    tip_vector = np.subtract(observed.ends[end], observed.center)
    observed_length = 2 * np.linalg.norm(tip_vector)
    point_error = np.array((point.u, point.v)) - bridge["post_pickup_px"]
    end_error = np.asarray(observed.ends[end]) - (ridge.center + axis*length/2)
    return (.70*length <= observed_length <= 1.35*length
            and axis @ tip_vector >= math.cos(math.radians(20)) * observed_length/2
            and abs(axis @ end_error) <= .25*length and abs(normal @ end_error) <= .30*width
            and abs(axis @ point_error) <= .22*length and abs(normal @ point_error) <= .20*width
            and cv2.pointPolygonTest(np.asarray(ridge.corners, np.float32), (point.u, point.v), False) >= 0)


class CorralGeometry:
    def __init__(self, model):
        self.tiles = _TiledBoxes(model) if model is not None else None
        self._region_evidence = {}

    def region_evidence(self, scan_id):
        return self._region_evidence.get(scan_id, {})

    def _check(self, scan):
        if self.tiles is None:
            raise ValueError("Train an oriented-box model for this session.")
        cfg = scan.config
        if cfg.pixels_x != cfg.pixels_y or max(abs(cfg.size_x_nm-SOURCE_NM), abs(cfg.size_y_nm-SOURCE_NM)) > .01:
            raise ValueError("Planning requires an acquired square 20 × 20 nm scan.")

    def detect(self, scan, *, transpose=False):
        self._check(scan)
        image = scan.channels["Z"]
        height, width = image.shape
        boxes = self.tiles.inspect(image.T if transpose else image)
        if transpose:
            boxes = [(corners[:, ::-1], score) for corners, score in boxes]
        return [CorralMolecule.from_box(quad, score) for quad, score in boxes
                if np.all((quad > 0) & (quad < (width-1, height-1)))]

    def inspect_region(self, reference, latest, outline, *, tolerance_px=5., boundary_molecules):
        """Locate the original ring from at least 80% of its detected wall members."""
        self._check(reference)
        self._check(latest)
        original = np.asarray(boundary_outline(boundary_molecules))
        if np.shape(outline) != original.shape or not np.allclose(outline, original, rtol=0, atol=1e-4):
            raise ValueError("Clearing area does not match the boundary molecules.")
        image = latest.channels["Z"]
        boxes, coverage = self.tiles.inspect(image, with_coverage=True)
        limit = (image.shape[1]-1, image.shape[0]-1)
        molecules = tuple(CorralMolecule.from_box(quad, score) for quad, score in boxes)
        observed = [obj for obj in molecules if np.all(np.asarray(obj.center) >= 0)
                    and np.all(np.asarray(obj.center) <= limit)
                    and coverage[round(obj.center[1]), round(obj.center[0])]
                    and np.isfinite(image[round(obj.center[1]), round(obj.center[0])])]
        evidence = {}
        try:
            mapped, wall = locate_detected_region(reference, latest, original, boundary_molecules, observed,
                                                  evidence=evidence)
        finally:
            self._region_evidence = {latest.id: evidence}
        # Missing wall detections retain their original protected location.
        # Do not close a new polygon across a missing 20% of the boundary.
        shift = mapped[0]-original[0]
        protected = [np.asarray(old.corners, np.float32)+shift.astype(np.float32) for old in boundary_molecules]
        inside = []
        for obj in region_occupants(observed, mapped, boundary_molecules=wall):
            if any(cv2.pointPolygonTest(quad, obj.center, False) >= 0 for quad in protected):
                continue
            quad = np.asarray(obj.corners)
            if not np.all((quad >= 0) & (quad <= limit)):
                continue
            roi = np.zeros(image.shape, np.uint8)
            cv2.fillPoly(roi, [np.rint(quad).astype(np.int32)], 1)
            if coverage[roi.astype(bool)].all() and np.isfinite(image[roi.astype(bool)]).all():
                inside.append(obj)
        inside = tuple(inside)
        evidence["occupants"] = len(inside)
        # Completion is stricter than locating an occupied fence: every wall
        # member and the whole interior must be observed on this same frame.
        roi = np.zeros(image.shape, np.uint8)
        cv2.fillPoly(roi, [np.rint(mapped).astype(np.int32)], 1)
        interior = roi.astype(bool)
        interior_complete = bool(np.all((mapped >= 0) & (mapped <= limit))
                                 and interior.any() and coverage[interior].all()
                                 and np.isfinite(image[interior]).all())
        other_inside = region_occupants(molecules, mapped, boundary_molecules=wall)
        boundary_complete = len(wall) == len(boundary_molecules)
        evidence["completion"] = {"boundary_complete": boundary_complete,
            "interior_complete": interior_complete, "inside_count": len(other_inside),
            "confirmed": boundary_complete and interior_complete and not other_inside}
        return tuple(map(tuple, mapped)), tuple(molecules), inside

    def locate(self, reference, current, molecule, end_index, *, keep_polygon=(), tolerance_px=5., offset_nm=None):
        matched, end, _ = self.locate_with_evidence(
            reference, current, molecule, end_index, keep_polygon=keep_polygon,
            tolerance_px=tolerance_px, offset_nm=offset_nm)
        return matched, end

    def locate_with_evidence(self, reference, current, molecule, end_index, *,
                             keep_polygon=(), tolerance_px=5., offset_nm=None,
                             post_clean_targets=(), retained_bridge=None, registration_evidence=None):
        """Return the observed molecule, selected end and reference-to-current pixel shift."""
        self._check(reference)
        self._check(current)
        if not corral_frames_compatible(reference, current) or end_index not in (0, 1):
            raise ValueError("Field or selected end differs from the plan.")
        displacement = np.zeros(2)
        if reference.id != current.id:
            result = compare_scan_stability(reference.channels["Z"], current.channels["Z"], tolerance_px)
            if not result.stable:
                if not post_clean_targets or result.reason_code not in {"motion_exceeded", "ambiguous_translation"}:
                    raise ValueError(f"Unstable relative to the source scan. Rescan the overview. {result.reason}")
                # The rescan was stable at acquisition. Reacquire a molecule on it only if
                # unchanged background uniquely identifies the plan-to-frame shift. Masking
                # the removal sites can resolve aliases introduced by those local changes;
                # the shortest candidate alone cannot identify a lattice position.
                background = CorralVacancy(reference, current, tolerance_px=tolerance_px)
                background.register(post_clean_targets)
                if background.reason:
                    raise ValueError(f"Cannot verify molecule position after cleaning. {background.reason}")
                shift = background.registration["shift_px"]
                if (result.reason_code == "motion_exceeded"
                        and math.dist(shift, (result.dx_px, result.dy_px)) > min(2., background.registration["uncertainty_px"])):
                    raise ValueError("Translations disagree after cleaning. Rescan the overview.")
                displacement = np.asarray(shift, dtype=float)
                if registration_evidence is not None:
                    registration_evidence.update(global_matching=result.to_dict(),
                                                 registration=background.registration)
            else:
                displacement = np.array((result.dx_px, result.dy_px))
        center = np.asarray(molecule.center) + displacement
        desired_end = np.asarray(molecule.ends[end_index]) + displacement
        length = np.linalg.norm(desired_end-center)
        if length < 1:
            raise ValueError("Target axis too short.")
        def matches_in(objects):
            matches = []
            for obj in objects:
                delta = np.linalg.norm(np.asarray(obj.center)-center)
                if delta > .45 * length:
                    continue
                distances = np.linalg.norm(np.asarray(obj.ends)-desired_end, axis=1)
                chosen = int(np.argmin(distances))
                sides = np.linalg.norm(np.roll(obj.corners, -1, axis=0) - np.asarray(obj.corners), axis=1)
                if distances[chosen] <= .55*length and sides.max() >= 1.2*sides.min():
                    matches.append((obj, chosen))
            return matches

        neighbors = self.detect(current)
        matches = matches_in(neighbors)
        if (retained_bridge is not None and not matches
                and not any(math.dist(obj.center, center) <= .45*length for obj in neighbors)):
            # The additional view is for geometry only. Its boxes were mapped back to
            # the acquired scan before matching the original plan and the measured ridge.
            alternate = self.detect(current, transpose=True)
            matches = matches_in(alternate)
            neighbors = [*neighbors, *alternate]
        if len(matches) != 1:
            raise CorralTargetUnresolved("Cannot uniquely identify the planned molecule and its end.")
        obj, end = matches[0]
        if retained_bridge is not None:
            point = molecule_pickup_point(current, obj, end, offset_nm, neighbors=neighbors)
            if offset_nm is None and any(
                    other is not obj and cv2.pointPolygonTest(np.asarray(other.corners, np.float32),
                                                              (point.u, point.v), False) > 0 for other in neighbors):
                raise CorralTargetUnresolved("Selected end overlaps a neighbor in the rescan.")
            if not _matches_retained_bridge(obj, end, point, retained_bridge, desired_end-center):
                raise CorralTargetUnresolved("The box, selected end or site does not match the measured ridge.")
            if not observed_ridge_at_pickup(current, point, retained_bridge["post_corners_px"]):
                raise CorralTargetUnresolved("Insufficient height evidence at the relocated site.")
        if len(keep_polygon):
            polygon = np.asarray(keep_polygon, dtype=np.float32) + displacement.astype(np.float32)
            point = molecule_pickup_point(current, obj, end, offset_nm)
            if not removal_candidates([obj], polygon) or cv2.pointPolygonTest(polygon, (point.u, point.v), False) >= 0:
                raise ValueError("Relocated molecule or site enters the protected outline.")
        return obj, end, (float(displacement[0]), float(displacement[1]))

    def compare(self, before, after, molecule, *, pickup=None, tolerance_px=5., track_present=False,
                occupancy_outline=None, registration=None):
        analysis = CorralVacancy(before, after, tolerance_px=tolerance_px,
                                 detect=self.detect if self.tiles is not None else None, registration=registration)
        return analysis.check(molecule, point=pickup, track_present=track_present,
                              occupancy_outline=occupancy_outline)

    def verify_pattern(self, reference, latest, targets, *, tolerance_px=5.):
        """Recheck all intended vacancies and protected molecules on the same final scan."""
        analysis = CorralVacancy(reference, latest, tolerance_px=tolerance_px, detect=self.detect)
        analysis.register(targets)
        protected = [(i, obj) for i, obj in enumerate(analysis.molecules(0))
                     if all(math.dist(obj.center, target.center) > 1 for target in targets)]
        evidence = {"method": analysis.METHOD, "registration": analysis.registration,
                    "planned_count": len(targets), "protected_count": len(protected)}
        if analysis.reason:
            return dict(evidence, decision="uncertain", reason=analysis.reason,
                        vacancies=[], retained_count=0)
        vacancies = []
        rotations = []
        for target in targets:
            check = analysis.check(target)
            if check["decision"] == "removed":
                vacancies.append(target.center)
                rotations.extend(check.get("neighbor_rotations", ()))
        # A uniquely matched rotated neighbor is visible at its measured new orientation.
        # For all other protected molecules keep checking the original axial profile.
        matched_neighbors = {rotation["before_index"] for rotation in rotations}
        states = ["present" if i in matched_neighbors else analysis.check(obj)["decision"]
                  for i, obj in protected]
        retained = states.count("present")
        evidence.update(vacancies=vacancies, retained_count=retained, neighbor_rotations=rotations)
        all_vacant = bool(targets) and len(vacancies) == len(targets)
        if all_vacant and retained == len(protected):
            return dict(evidence, decision="matched", reason="All planned vacancies and protected molecules verified.")
        if "removed" in states:
            return dict(evidence, decision="changed", reason="A protected molecule is missing at its original site.")
        if all_vacant:
            return dict(evidence, decision="uncertain", reason="Removal confirmed. Protected molecules need verification.")
        return dict(evidence, decision="uncertain", reason="Some planned vacancies remain unconfirmed.")
