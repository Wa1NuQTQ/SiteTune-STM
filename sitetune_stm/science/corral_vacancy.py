"""Check whether a molecular bridge has dropped in a same-site Z profile."""

import math

import cv2
import numpy as np

from sitetune_stm.domain.scan import ANALYSIS_CHANNEL
from sitetune_stm.domain.workpoint import compare_imaging_workpoints
from sitetune_stm.science.leveling import subtract_plane
from sitetune_stm.science.scan_stability import scanline_artifact_mask


def _frame(scan):
    raw = scan.channels.get(ANALYSIS_CHANNEL)
    if raw is None or min(raw.shape) < 16:
        return None
    finite = np.isfinite(raw)
    if finite.mean() < .80:
        return None
    image = subtract_plane(raw)
    image[~finite] = np.median(image[finite])
    valid = finite & ~scanline_artifact_mask(image, finite)
    if valid.mean() < .80:
        return None
    low, high = np.percentile(image[valid], (1, 99))
    if high <= low:
        return None
    span = float(high-low)
    image = ((image-low)/span).astype(np.float32)
    return cv2.GaussianBlur(image, (0, 0), .8), valid, span


def _longest_run(mask):
    starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
    ends = np.flatnonzero(mask & ~np.r_[mask[1:], False])
    return int(np.max(ends-starts+1, initial=0))


class CorralVacancy:
    """Compare a narrow height profile along the original molecular axis."""

    METHOD = "axial-z-vacancy-v1"

    def __init__(self, before, after, tolerance_px=5.):
        self.reason = ""
        self.tolerance_px = float(tolerance_px)
        workpoint = compare_imaging_workpoints(before.workpoint, after.workpoint)
        self.workpoint_status = workpoint["status"]
        if before.config != after.config:
            self.reason = "前后图的视野或采样不一致"
            return
        if self.workpoint_status in {"mismatch", "feedback_inactive"}:
            self.reason = "前后图的成像工作点或反馈状态不一致"
            return
        if not math.isfinite(self.tolerance_px) or self.tolerance_px < 0:
            raise ValueError("空位检查的允许位移必须是非负有限值")
        first, second = _frame(before), _frame(after)
        if first is None or second is None:
            self.reason = "有效 Z 图或高度对比度不足"
            return
        self.before, self.before_valid, self.before_span = first
        self.after, self.after_valid, self.after_span = second
        cfg = before.config
        self.pixel_nm = np.array([cfg.size_x_nm/(cfg.pixels_x-1), cfg.size_y_nm/(cfg.pixels_y-1)])

    def _result(self, decision, reason, **evidence):
        return {"decision": decision, "reason": reason, "method": self.METHOD,
                "workpoint_status": self.workpoint_status, **evidence}

    def check(self, molecule, point=None):
        if self.reason:
            return self._result("uncertain", self.reason)
        center = np.asarray(molecule.center, dtype=float)
        ends = np.asarray(molecule.ends, dtype=float)
        corners = np.asarray(molecule.corners, dtype=float)
        pickup = center if point is None else np.array((point.u, point.v), dtype=float)
        if not all(np.isfinite(p).all() for p in (center, ends, corners, pickup)):
            return self._result("uncertain", "目标坐标无效")
        axis = ends[1] - ends[0]
        half_length = float(np.linalg.norm(axis)/2)
        if half_length < 4:
            return self._result("uncertain", "目标中段太短")
        axis /= 2 * half_length
        normal = np.array((-axis[1], axis[0]))
        half_width = float(np.max(np.abs((corners-center) @ normal)))
        if half_width < 2:
            return self._result("uncertain", "目标中段太窄")
        # The profile follows the picked axis through the actual probe position.
        # Shared ends lie out of the measured middle, even for an end pickup.
        axial_offset = float((pickup-center) @ axis)
        cross_offset = float((pickup-center) @ normal)
        if abs(cross_offset) > half_width:
            return self._result("uncertain", "实际落点偏离目标长轴")
        center = center + cross_offset*normal
        # Bound tolerance by geometry. A search spanning the next molecule
        # cannot establish whether the selected bridge is still present.
        if self.tolerance_px > .4 * half_length:
            return self._result("uncertain", "允许位移相对分子长度过大，无法核对原位")
        margin = math.ceil(self.tolerance_px)
        radius = math.ceil(max(1.7*half_length, 2.4*half_width) + margin)
        cx, cy = center
        height, width = self.before.shape
        x0, x1 = max(0, math.floor(cx)-radius), min(width, math.ceil(cx)+radius+1)
        y0, y1 = max(0, math.floor(cy)-radius), min(height, math.ceil(cy)+radius+1)
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            return self._result("uncertain", "目标超出复扫视野")
        yy, xx = np.ogrid[y0:y1, x0:x1]
        u = ((xx-cx)*axis[0] + (yy-cy)*axis[1])/half_length
        v = ((xx-cx)*normal[0] + (yy-cy)*normal[1])/half_width
        crop = np.s_[y0:y1, x0:x1]
        sides = (np.abs(u) <= .60) & (np.abs(v) >= 1.15) & (np.abs(v) <= 2.15)
        before, after = self.before[crop], self.after[crop]
        first_valid, second_valid = self.before_valid[crop], self.after_valid[crop]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*margin+1, 2*margin+1))
        valid = first_valid & second_valid
        safe = cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        if min(np.count_nonzero(sides & valid & (v > 0)), np.count_nonzero(sides & valid & (v < 0))) < 8:
            return self._result("uncertain", "目标中段或附近背景有无效像素或坏扫线")

        # Compare bridge height against the two flanking pores, independently
        # in each frame so a uniform height offset does not look like loss.
        background_before = float(np.percentile(before[sides & valid], 30))
        background_after = float(np.percentile(after[sides & valid], 30))
        old = before - background_before
        new = (after - background_after) * (self.after_span/self.before_span)
        upper_after = cv2.dilate(new, kernel)

        scale_nm = float(np.linalg.norm(axis*self.pixel_nm))
        end_check_radius = max(1., .15 / scale_nm)
        pickup_near_molecule = abs(axial_offset) <= half_length + end_check_radius
        middle_radius = .58 * half_length
        start, end = -middle_radius, middle_radius
        if pickup_near_molecule:
            start = min(start, axial_offset-end_check_radius)
            end = max(end, axial_offset+end_check_radius)
        along = np.linspace(start, end, max(9, round(end-start)+1))
        middle = np.abs(along) <= middle_radius
        pickup_near = np.abs(along-axial_offset) <= end_check_radius
        across = np.linspace(-.40*half_width, .40*half_width, max(3, round(.8*half_width)+1))
        coords = along[None, :, None]*axis + across[:, None, None]*normal + center - (x0, y0)
        mx, my = coords.astype(np.float32).transpose(2, 0, 1)

        def sample(image):
            return cv2.remap(image, mx, my, cv2.INTER_LINEAR)

        measured = (sample(safe.astype(np.float32)) >= .999).all(axis=0)
        if measured[middle].mean() < .85:
            return self._result("uncertain", "目标中段的有效剖面不足")
        previous = np.median(sample(old), axis=0)
        current = np.median(sample(new), axis=0)
        upper = np.median(sample(upper_after), axis=0)
        contrast = float(np.percentile(previous[middle & measured], 75))
        if contrast < .15:
            return self._result("uncertain", "提取前目标中段高出背景不明显")
        bright = middle & measured & (previous >= .60*contrast)
        kept = bright & (upper >= .65*previous)
        dropped = bright & (upper <= .38*contrast) & (previous - upper >= .45*contrast)
        run = _longest_run(dropped)
        step_nm = float(along[1]-along[0]) * scale_nm
        evidence = {
            "target_center_px": center.tolist(), "pickup_px": pickup.tolist(),
            "drift_margin_px": margin, "retained_fraction": float(kept.sum()/bright.sum()),
            "drop_length_nm": run * step_nm,
            "distance_nm": ((along-axial_offset)*scale_nm).tolist(),
            "relative_z_before": [float(z*self.before_span) if valid else None for z, valid in zip(previous, measured)],
            "relative_z_after": [float(z*self.before_span) if valid else None for z, valid in zip(current, measured)],
        }
        if kept.sum() >= .85*bright.sum():
            if point is not None:
                lost_end = measured & pickup_near & (previous-current >= .45*contrast)
                if (not pickup_near_molecule or not pickup_near.any() or measured[pickup_near].mean() < .85
                        or _longest_run(lost_end)*step_nm >= .10):
                    return self._result("uncertain", "分子中段仍在，但实际落点附近需要复核", **evidence)
            return self._result("present", "目标原位的分子中段仍然可见", **evidence)
        if run < .65*middle.sum():
            return self._result("uncertain", "中段没有足够长的连续降高", **evidence)

        # Resolved new height near the former bridge can be redeposited or
        # displaced material. Do not equate an empty original site with removal.
        nearby = (np.abs(u) <= 1.55) & (np.abs(v) <= 2.15) & safe
        gain = nearby & (new - cv2.dilate(old, kernel) >= max(.35*contrast, .12))
        _, _, stats, _ = cv2.connectedComponentsWithStats(gain.astype(np.uint8), connectivity=8)
        gain_area = int(np.max(stats[1:, cv2.CC_STAT_AREA], initial=0))
        evidence["nearby_gain_px"] = gain_area
        if gain_area >= max(6, .18 * int(middle.sum())*len(across)):
            return self._result("paused", "目标原位变暗，但附近出现新的亮结构", **evidence)
        return self._result("removed", "沿分子朝向的高度连续降到邻近背景，确认原位空缺", **evidence)
