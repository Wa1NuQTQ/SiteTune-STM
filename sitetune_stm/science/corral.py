"""Plan removals on the 20 nm source image in its original pixel coordinates."""
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from sitetune_stm.domain.experiment import PhysicalPoint, PixelPoint
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, MAP_PIXELS, ScanConfig
from sitetune_stm.science.coordinates import pixel_to_stm, stm_to_pixel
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
        raise ValueError("围栏识别需要等距采样的方形 Z 图。")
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
        edges = np.roll(quad, -1, axis=0) - quad
        long_edge = edges[np.argmax(np.linalg.norm(edges, axis=1))]
        center = quad.mean(axis=0)
        return cls(tuple(center), (tuple(center - long_edge/2), tuple(center + long_edge/2)),
                   tuple(map(tuple, quad)), float(score))


def molecule_pickup_point(scan, molecule, end_index, offset_nm, *, neighbors=(), keep_polygon=()):
    """Project the distance towards the chosen end in calibrated nanometres."""
    if end_index not in (0, 1):
        raise ValueError("请选择有效分子末端。")
    end = PixelPoint(*molecule.ends[end_index])
    if offset_nm is None:
        pixel_to_stm(end, scan.config)
        return end
    distance = float(offset_nm)
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("提取偏移必须是非负的有限距离。")
    center_xy = pixel_to_stm(PixelPoint(*molecule.center), scan.config)
    end_xy = pixel_to_stm(end, scan.config)
    dx, dy = end_xy.x-center_xy.x, end_xy.y-center_xy.y
    length = math.hypot(dx, dy)
    if not length:
        raise ValueError("目标长轴长度不足。")
    scale = distance * 1e-9 / length
    point = stm_to_pixel(PhysicalPoint(center_xy.x + scale*dx, center_xy.y + scale*dy), scan.config)
    config = scan.config
    if not 0 <= point.u <= config.pixels_x-1 or not 0 <= point.v <= config.pixels_y-1:
        raise ValueError("偏移后的提取点超出组装区。")
    if len(keep_polygon) and cv2.pointPolygonTest(np.asarray(keep_polygon, np.float32), (point.u, point.v), False) >= 0:
        raise ValueError("偏移后的提取点位于保留轮廓内。")
    for other in neighbors:
        if other == molecule:
            continue
        if cv2.pointPolygonTest(np.asarray(other.corners, np.float32), (point.u, point.v), False) > 0:
            raise ValueError("偏移后的提取点落在邻近分子上。")
    return point


def removal_candidates(molecules, keep_polygon):
    """Protect every molecule touching the keep region, including along a concave edge."""
    contour = np.asarray(keep_polygon, dtype=np.float32)
    if (contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 3
            or not np.isfinite(contour).all() or abs(cv2.contourArea(contour)) < 1):
        raise ValueError("请在原图区画一个有面积的保留轮廓。")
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
    """Run the 7 nm model at its calibrated scale and keep each tile's central portion."""
    geometry_kind = "oriented_box"

    def __init__(self, model):
        self.model = model
        self.model_id = model.model_id
        self._recent = []

    def inspect(self, image):
        from sitetune_stm.ai.molecule_masks import MoleculeImageQualityError

        for cached_image, result in self._recent:
            if cached_image is image:
                return result
        height, width = image.shape
        # A bare patch can lack contrast. Give overlaps to the nearest usable window
        # and mark uncovered pixels unknown for the before/after comparison.
        owner = np.full(image.shape, -1, np.int32)
        nearest = np.full(image.shape, np.inf, np.float32)
        windows = []
        for x, y, tile in corral_windows(image.shape):
            try:
                boxes = self.model.predict_rectangles(image[y:y+tile, x:x+tile])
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
        result = unique, owner >= 0
        if not image.flags.writeable:
            self._recent = [(image,result), *self._recent[:1]]
        return result

    def predict_instances(self, image):
        from sitetune_stm.ai.molecule_obb import OrientedBoxInstance

        for quad, score in self.inspect(image)[0]:
            pixels = np.zeros(image.shape, dtype=np.uint8)
            cv2.fillConvexPoly(pixels, np.rint(quad*16).astype(np.int32), 1, shift=4)
            if pixels.any():
                yield OrientedBoxInstance(pixels.astype(bool), score, quad, quad.mean(axis=0))


class CorralGeometry:
    def __init__(self, model):
        self.tiles = _TiledBoxes(model) if model is not None else None

    def _check(self, scan):
        if self.tiles is None:
            raise ValueError("请在本会话训练分子旋转框模型。")
        cfg = scan.config
        if cfg.pixels_x != cfg.pixels_y or max(abs(cfg.size_x_nm-SOURCE_NM), abs(cfg.size_y_nm-SOURCE_NM)) > .01:
            raise ValueError("围栏规划需要 20 × 20 nm 的方形实扫图。")

    def detect(self, scan):
        self._check(scan)
        image = scan.channels["Z"]
        height, width = image.shape
        return [CorralMolecule.from_box(quad, score) for quad, score in self.tiles.inspect(image)[0]
                if np.all((quad > 0) & (quad < (width-1, height-1)))]

    def locate(self, reference, current, molecule, end_index, *, keep_polygon=(), tolerance_px=5., offset_nm=None):
        self._check(reference)
        self._check(current)
        if reference.config != current.config or end_index not in (0, 1):
            raise ValueError("目标视野或选定末端与计划不一致。")
        displacement = np.zeros(2)
        if reference.id != current.id:
            result = compare_scan_stability(reference.channels["Z"], current.channels["Z"], tolerance_px)
            if not result.stable:
                raise ValueError(f"相对原组装图位置不稳定，请重扫围栏概览。{result.reason}")
            displacement = np.array((result.dx_px, result.dy_px))
        center = np.asarray(molecule.center) + displacement
        desired_end = np.asarray(molecule.ends[end_index]) + displacement
        length = np.linalg.norm(desired_end-center)
        if length < 1:
            raise ValueError("目标长轴长度不足。")
        matches = []
        for obj in self.detect(current):
            delta = np.linalg.norm(np.asarray(obj.center)-center)
            if delta > .45 * length:
                continue
            distances = np.linalg.norm(np.asarray(obj.ends)-desired_end, axis=1)
            chosen = int(np.argmin(distances))
            # Refuse a changed axis or near-square box with ambiguous ends.
            sides = np.linalg.norm(np.roll(obj.corners, -1, axis=0) - np.asarray(obj.corners), axis=1)
            if distances[chosen] <= .55*length and sides.max() >= 1.2*sides.min():
                matches.append((obj, chosen))
        if len(matches) != 1:
            raise ValueError("无法唯一找回计划中的分子及其末端。")
        if len(keep_polygon):
            obj, end = matches[0]
            polygon = np.asarray(keep_polygon, dtype=np.float32) + displacement.astype(np.float32)
            point = molecule_pickup_point(current, obj, end, offset_nm)
            if not removal_candidates([obj], polygon) or cv2.pointPolygonTest(polygon, (point.u, point.v), False) >= 0:
                raise ValueError("重新定位的分子或提取点已进入保留轮廓。")
        return matches[0]

    def _compare_field(self, before, after, target_center=None):
        from sitetune_stm.services.comparison_service import ComparisonService

        self._check(before)
        self._check(after)
        if before.config != after.config:
            raise ValueError("围栏前后图的物理视野或采样不一致。")
        comparison = ComparisonService(None, molecule_model=self.tiles, molecular_field_nm=SOURCE_NM,
                                       check_assembly_shaft=True)
        coverage = tuple(self.tiles.inspect(scan.channels["Z"])[1] for scan in (before, after))
        masks = None if all(mask.all() for mask in coverage) else coverage
        return comparison.compare(before, after, None, target_center=target_center, valid_masks=masks)

    def compare(self, before, after, molecule):
        result = self._compare_field(before, after, PixelPoint(*molecule.center))
        quality = dict(result.scan_quality or {})
        decision, reason = _removal_decision(quality, molecule, result.reason)
        quality["corral_verification"] = {"decision": decision, "reason": reason, "method": "assembly-vacancy-v2"}
        return replace(result, scan_quality=quality)

    def verify_pattern(self, reference, latest, targets, outline):
        """Recheck all intended vacancies and protected molecules on the same final scan."""
        comparison = self._compare_field(reference, latest)
        report = (comparison.scan_quality or {}).get("molecules", {})
        pairs = {p["before"]: p for p in report.get("pairs", [])}
        boxes = [CorralMolecule.from_box(p["contour"], p["score"]) for p in report.get("before", ())]
        planned = []
        for target in targets:
            center = target["molecule"]["center"]
            # Both predictions refer to the exact same original source scan.
            match = [i for i, box in enumerate(boxes) if math.dist(box.center, center) <= 1.]
            if len(match) != 1 or match[0] in planned or match[0] not in pairs:
                return {"decision":"uncertain", "reason":"无法将所有计划分子对应到原始组装图。"}
            planned.append(match[0])
        keep_region = set(range(len(boxes))) - set(removal_candidates(boxes, outline)) if outline else set()
        if not planned or not pairs or (outline and not keep_region):
            return {"decision":"uncertain", "reason":"缺少可核对的保留分子或计划空位。"}
        shape = np.array(reference.channels["Z"].shape[::-1])
        complete = {i for i, box in enumerate(boxes)
                    if np.all((np.asarray(box.corners) > 0) & (np.asarray(box.corners) < shape-1))}
        # Unticked, fully visible molecules outside the outline were also left in place by design.
        protected = sorted((keep_region | complete) - set(planned))
        retained = [i for i in protected if i in pairs and pairs[i]["status"] == "present"
                    and pairs[i]["match_state"] == "matched" and pairs[i].get("movement_px") is not None
                    and pairs[i]["movement_px"] <= .5*math.dist(boxes[i].center, boxes[i].ends[0])]
        vacant = [i for i in planned if pairs[i]["status"] == "missing" and pairs[i]["match_state"] == "unmatched"]
        evidence = {"vacancies": [boxes[i].center for i in vacant], "protected_count": len(protected),
                    "retained_count": len(retained), "planned_count": len(planned)}
        if len(retained) == len(protected) and len(vacant) == len(planned) and not report.get("unassigned_after"):
            return dict(evidence, decision="matched", reason="最终复扫确认全部计划空位及保留分子。")
        if any(pairs.get(i, {}).get("status") in {"partial","missing"} for i in protected):
            return dict(evidence, decision="changed", reason="计划保留的分子发生缺失。")
        if len(vacant) == len(planned) and not report.get("unassigned_after"):
            return dict(evidence, decision="uncertain", reason="目标已确认移除，保留分子仍待核对。")
        return dict(evidence, decision="uncertain", reason="最终图尚未同时确认全部空位及保留分子。")


def _removal_decision(quality, molecule, reason):
    report = quality.get("molecules", {})
    target = report.get("target_before")
    pairs = report.get("pairs", ())
    item = next((p for p in pairs if p["before"] == target), None)
    if item is None:
        return "uncertain", reason
    center = np.array(molecule.center)
    half_length = np.linalg.norm(center-molecule.ends[0])
    neighbors = []
    for other in pairs:
        if other is item:
            continue
        nearby = np.linalg.norm(np.array(other["before_center"])-center) <= 4*half_length
        if other["status"] in {"partial","missing"} or other.get("possible_relocation"):
            return "paused", "目标外分子发生缺失或疑似移位。"
        if (other.get("movement_px") or 0) > half_length/2:
            return "paused", "目标外分子的位置发生明显改变。"
        if nearby:
            neighbors.append(other)
    if item.get("possible_relocation") or item["status"] == "partial" or (item.get("movement_px") or 0) > half_length/2:
        return "paused", "目标只缺少一部分或可能移到邻位。"
    if report.get("unassigned_after"):
        return "uncertain", "后图有未配对的新分子，无法排除移位。"
    stable_neighbors = sum(p["status"] == "present" and p["match_state"] == "matched" for p in neighbors)
    if not neighbors or stable_neighbors < min(2, len(neighbors)):
        return "uncertain", "目标附近缺少可核对的稳定邻居。"
    if item["status"] == "missing" and item["match_state"] == "unmatched":
        return "removed", "确认目标原位空缺，已核对邻近分子。"
    if item["status"] == "present" and item["match_state"] == "matched":
        return "present", "目标仍在原位，邻近分子保留。"
    return "uncertain", item.get("reason", reason)
