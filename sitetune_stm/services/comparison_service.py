from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from sitetune_stm.ai.preprocessing import has_image_contrast
from sitetune_stm.services.model_package import supports_dbpe_comparison
from sitetune_stm.domain.annotation import BoundingBox
from sitetune_stm.domain.experiment import MOLECULE_CLASS_METHOD, ComparisonResult, ImageChangeOutcome, PixelPoint
from sitetune_stm.domain.molecule import Classification, Detection
from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, Scan
from sitetune_stm.domain.values import finite_float
from sitetune_stm.domain.workpoint import compare_imaging_workpoints
from sitetune_stm.science.coordinates import crop_bbox, bbox_pixel_bounds
from sitetune_stm.science.change_regions import (
    _artifact_regions, _change_components, _corroborated_regions, _recheck_outside_coverage,
    _scanline_residual, _site_attribution, _target_region_boxes,
)
from sitetune_stm.science.leveling import subtract_plane
from sitetune_stm.science import molecule_change
from sitetune_stm.science.registration import RegistrationRejected, align_frames, scan_band_disagreement, transform_box
from sitetune_stm.science.image_change import (
    ARM_COMPARISON_METHOD, COMPARISON_METHOD, DIFFERENCE_THRESHOLD, STRUCTURE_THRESHOLD,
    background_tone_check, site_contrast_change, structural_difference,
)
from sitetune_stm.science.scan_stability import SEVERE_SCANLINE_FRACTION, scanline_artifact_mask
from sitetune_stm.science.target_appearance import review_target_appearance, target_shape_agreement
from sitetune_stm.services.frame_quality import review_frame_quality


MIN_TARGET_COVERAGE = .70
MIN_OUTSIDE_COVERAGE = .70
MIN_PARTIAL_TARGET_COVERAGE = .50
MIN_PARTIAL_TARGET_CHANGE = .10
MIN_LOCALIZED_TARGET_COVERAGE = .40
MIN_BAND_TARGET_COVERAGE = .35
MIN_LOCALIZED_TARGET_CHANGE = .17
MAX_SEVERE_SCAN_BACKGROUND_NOISE = .09
MIN_PROVISIONAL_TARGET_COVERAGE = .35
MIN_PROVISIONAL_OUTSIDE_COVERAGE = .60
MAX_PROVISIONAL_OUTSIDE_CHANGE = .01


class ClassifierAdapter(Protocol):
    def predict(self, crop: np.ndarray) -> Classification: ...


class ComparisonService:
    """Compare registered image evidence; chemical interpretation stays manual."""

    @property
    def compares_molecules(self) -> bool:
        return self.require_molecule_masks or self.molecule_model is not None

    @property
    def supports_class_comparison(self) -> bool:
        return supports_dbpe_comparison(self.molecule_model)

    def __init__(self, classifier: ClassifierAdapter | None, *, target_match_distance: float = 64.0,
                 unchanged_similarity_threshold: float = .90, changed_similarity_threshold: float = .70,
                 classification_confidence_threshold: float = .50,
                molecule_model=None, molecule_model_source: str | None = None,
                require_molecule_masks: bool = False, molecular_field_nm: float = 7.) -> None:
        self.classifier = classifier
        self.molecule_model = molecule_model
        self.molecule_model_source = molecule_model_source
        self.molecular_field_nm = finite_float(molecular_field_nm, "Comparison field")
        self.require_molecule_masks = require_molecule_masks
        self.target_match_distance = finite_float(target_match_distance, "target_match_distance")
        self.unchanged_similarity_threshold = finite_float(unchanged_similarity_threshold, "unchanged_similarity_threshold")
        self.changed_similarity_threshold = finite_float(changed_similarity_threshold, "changed_similarity_threshold")
        self.classification_confidence_threshold = finite_float(classification_confidence_threshold, "classification_confidence_threshold")
        if self.target_match_distance <= 0:
            raise ValueError("target_match_distance must be positive")
        if not 0 <= self.changed_similarity_threshold < self.unchanged_similarity_threshold <= 1:
            raise ValueError("changed_similarity_threshold must be below unchanged_similarity_threshold")
        if not 0 <= self.classification_confidence_threshold <= 1:
            raise ValueError("classification_confidence_threshold must be between 0 and 1")
        if classifier is not None and not callable(getattr(classifier, "predict", None)):
            raise ValueError("Invalid DINO classifier")

    def compare(self, before: Scan, after: Scan, target: BoundingBox | None, *,
                after_detections: Sequence[Detection] | Callable[[], Sequence[Detection]] = (),
                channel: str = ANALYSIS_CHANNEL,
                current_jump_detected: bool | None = None,
                current_jump_voltage_v: float | None = None,
                valid_masks: tuple[np.ndarray, np.ndarray] | None = None,
                target_site: PixelPoint | None = None,
                target_mask: np.ndarray | None = None,
                target_center: PixelPoint | None = None) -> ComparisonResult:
        reference, moving = (np.asarray(scan.channels[channel], dtype=np.float32) for scan in (before, after))
        molecular = self.compares_molecules
        evidence = dict(target_detected=False, before_class=None, before_confidence=None,
                        after_class=None, after_confidence=None, dino_similarity=None,
                        comparison_method=(MOLECULE_CLASS_METHOD if molecular else
                                           ARM_COMPARISON_METHOD if target_mask is not None else COMPARISON_METHOD),
                        difference_threshold=None if molecular else DIFFERENCE_THRESHOLD,
                        structure_threshold=None if molecular else STRUCTURE_THRESHOLD,
                        current_jump_detected=current_jump_detected,
                        current_jump_voltage_v=current_jump_voltage_v)
        if molecular:
            evidence["scan_quality"] = {"comparison_model": {
                "source": self.molecule_model_source,
                "categories": list(getattr(self.molecule_model, "categories", ())),
                "model_id": str(getattr(self.molecule_model, "model_id", "") or "") or None,
                "inference_started": False,
            }}
        conditions = compare_imaging_workpoints(before.workpoint, after.workpoint)
        evidence["imaging_conditions"] = conditions
        epochs = tuple((scan.workpoint or {}).get("tip_epoch") or "" for scan in (before, after))
        if epochs[0] != epochs[1]:
            evidence.setdefault("scan_quality", {}).update(reason_code="tip_intervention", retry_post_scan=False)
            return _uncertain(evidence, "Tip treatment between scans. Review and acquire a new baseline.")
        workpoint_reason = _imaging_workpoint_issue(before.workpoint, after.workpoint, conditions)
        if workpoint_reason:
            return _uncertain(evidence, workpoint_reason)
        if reference.ndim != 2 or moving.ndim != 2 or min(*reference.shape, *moving.shape) < 32:
            return _uncertain(evidence, "Image too small or not two-dimensional")
        if reference.shape != moving.shape:
            return _uncertain(evidence, f"Different dimensions ({reference.shape[1]} × {reference.shape[0]} vs. "
                             f"{moving.shape[1]} × {moving.shape[0]}). Overlap unverified.")
        if not np.isfinite(reference).all():
            return _uncertain(evidence, "Invalid pixels in the before scan")
        if not np.isfinite(moving).all():
            return _uncertain(evidence, "Invalid pixels in the after scan", retry_post=True if molecular else None)
        if not molecular and target is None:
            return _uncertain(evidence, "No target box")
        if not molecular and (target.x < 0 or target.y < 0 or target.x + target.width > reference.shape[1]
                              or target.y + target.height > reference.shape[0]):
            return _uncertain(evidence, "Target box outside image")
        frames = _prepare_frames(before, after, reference, moving, channel, valid_masks, evidence)
        if isinstance(frames, ComparisonResult):
            return frames
        if molecular:
            return self._compare_molecules(before, after, frames, target, target_center, evidence)
        return self._compare_regions(before, after, frames, target, target_mask, target_site, channel,
                                     after_detections, evidence)

    def _compare_molecules(self, before, after, frames, target, target_center, evidence):
        """Register the two fields to identify corresponding molecules, then compare their classes."""
        reference, moving = frames.raw
        if any(frames.rescan) or any(frames.severe):
            return _uncertain(evidence, "Image artifact requires a rescan", retry_post=frames.can_retry_after)
        if self.molecule_model is None:
            evidence.setdefault("scan_quality", {}).update(reason_code="missing_molecule_model", retry_post_scan=False)
            return _uncertain(evidence, "No molecular comparison model for this session")
        if not self.supports_class_comparison:
            evidence.setdefault("scan_quality", {}).update(reason_code="missing_molecule_classes", retry_post_scan=False)
            return _uncertain(evidence, "Model must detect both class 1 and class 2")
        sizes = [(s.config.size_x_nm, s.config.size_y_nm) for s in (before, after)]
        side_nm = self.molecular_field_nm
        if any(abs(side-side_nm) > .10001 for size in sizes for side in size):
            return _uncertain(evidence, f"Comparison needs {side_nm:g} × {side_nm:g} nm scans")
        if not np.allclose(*sizes, rtol=1e-4, atol=.002):
            return _uncertain(evidence, "Different physical fields. Cannot compare at a common scale.")
        for cfg in (before.config, after.config):
            pitch_ratio = (cfg.size_x_nm/(cfg.pixels_x-1)) / (cfg.size_y_nm/(cfg.pixels_y-1))
            if not .98 <= pitch_ratio <= 1.02:
                return _uncertain(evidence, "Matching requires equal sampling intervals")
        field_only = target is None and target_center is None
        if target_center is None and not field_only:
            return _uncertain(evidence, "Pre-scan target center missing")
        model_id = evidence["scan_quality"]["comparison_model"]["model_id"]
        report = {"before": [], "after": [], "target_before": None, "target_after": None,
                  "model_id": model_id, "pairs": []}
        if getattr(self.molecule_model, "geometry_kind", None) == "oriented_box":
            report["geometry"] = "oriented_box"
        quality = evidence.setdefault("scan_quality", {})
        quality["molecules"] = report
        frame = "before"
        try:
            from sitetune_stm.ai.molecule_masks import MoleculeImageQualityError
        except ImportError as error:
            quality.update(reason_code="molecule_inference", retry_post_scan=False)
            return _uncertain(evidence, f"Cannot load detector · {error}")
        try:
            quality["comparison_model"]["inference_started"] = True
            old_instances = molecule_change.predict_instances(self.molecule_model, reference)
            report["before"] = [obj.evidence() for obj in old_instances]
            instance_index = molecule_change.target_instance(old_instances, target_center)
            report["target_before"] = instance_index
            if instance_index is None and not field_only:
                quality.update(reason_code="molecule_target", retry_post_scan=False)
                return _uncertain(evidence, "No unique molecule at the selected center")
            frame = "after"
            new_instances = molecule_change.predict_instances(self.molecule_model, moving)
            report["after"] = [obj.evidence() for obj in new_instances]
        except MoleculeImageQualityError as error:
            quality.update(reason_code=f"molecule_image_{frame}", retry_post_scan=frame == "after")
            return _uncertain(evidence, f"{'After' if frame == 'after' else 'Before'} detection unreliable · {error}")
        except (OSError, RuntimeError, ImportError, TypeError, ValueError, cv2.error) as error:
            quality.update(reason_code="molecule_inference", retry_post_scan=False)
            return _uncertain(evidence, f"Detection failed · {error}")
        if field_only:
            mask = np.zeros(reference.shape, np.uint8)
            target_rows = (0, mask.shape[0])
        else:
            mask = old_instances[instance_index].mask.astype(np.uint8)
            _, top, _, height = cv2.boundingRect(mask)
            target_rows = (top, top + height)
        aligned = frames.align(mask, target_rows, evidence, require_full_target=False)
        if isinstance(aligned, ComparisonResult):
            return aligned
        pair, valid, _ = aligned
        cfg = before.config
        pixel_size_nm = (cfg.size_x_nm / (cfg.pixels_x - 1), cfg.size_y_nm / (cfg.pixels_y - 1))
        return molecule_change.compare_molecules(
            old_instances, new_instances, instance_index, pair, valid, evidence,
            before_valid=frames.valid[0], after_valid=frames.valid[1], pixel_size_nm=pixel_size_nm)

    def _compare_regions(self, before, after, frames, target, target_mask, target_site, channel,
                         after_detections, evidence):
        """Replay box and arm comparisons using the original regional decision rules."""
        shape = frames.raw[0].shape
        mask = np.zeros(shape, np.uint8)
        bounds = bbox_pixel_bounds(target, shape)
        if bounds is None:
            return _uncertain(evidence, "Empty target area")
        x0, y0, x1, y1 = bounds
        mask[y0:y1, x0:x1] = 1
        if target_mask is not None:
            arm = np.asarray(target_mask)
            if arm.shape != mask.shape or arm.dtype != np.bool_ or not arm.any() or (arm & (mask == 0)).any():
                return _uncertain(evidence, "Target arm and scan pixel dimensions differ")
            mask = arm.astype(np.uint8)
        target_pixels = mask > 0
        target_area = int(mask.sum())
        minimum_area = max(16, round(target_area*.03))
        aligned = frames.align(mask, (y0, y1), evidence)
        if isinstance(aligned, ComparisonResult):
            return aligned
        pair, valid, band = aligned
        a, corrected = pair.before, pair.after
        bg = pair.background if band is None else pair.background & valid
        aligned_valid = pair.frame_support if band is None else tuple(s & valid for s in pair.frame_support)
        masked = pair.masked or band is not None
        visible_outside = pair.visible_outside
        noise, warp = pair.background_noise, pair.warp
        before_requires_rescan, after_requires_rescan = frames.rescan
        severe_before, severe_after = frames.severe
        bad_lines = frames.bad_lines
        scanlines_masked = any(lines.any() for lines in bad_lines)
        quality = evidence["scan_quality"]
        delta = corrected - a
        structural, structural_valid = structural_difference(a, corrected, valid if masked else None)
        structural_valid &= valid
        target_support = int(np.count_nonzero(structural_valid & target_pixels))
        outside_support = int(np.count_nonzero(structural_valid & ~target_pixels))
        target_coverage = target_support/target_area
        outside_coverage = outside_support/max(1, visible_outside)
        quality.update(target_comparison_coverage=target_coverage, outside_comparison_coverage=outside_coverage)
        absolute_delta = np.abs(delta)
        # Weak structural support can join pieces of the same change at the
        # target boundary. It never counts as an additional changed area.
        radius = max(2, round(min(x1-x0, y1-y0)*.10))
        merge_radius = max(1, round(min(x1-x0, y1-y0)*.06))
        guard = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                          (2*radius+1, 2*radius+1))) > 0

        def component_inputs(shape, measured):
            difference = np.where(shape > STRUCTURE_THRESHOLD, absolute_delta, 0)
            changed = ((difference > DIFFERENCE_THRESHOLD) & measured).astype(np.uint8)
            changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            weak = (shape > .7*STRUCTURE_THRESHOLD) & (absolute_delta > .7*DIFFERENCE_THRESHOLD)
            _, weak_labels = cv2.connectedComponents((weak & measured & guard).astype(np.uint8))
            return changed, difference, weak_labels

        changed, difference, weak_labels = component_inputs(structural, structural_valid)
        scars = ()
        if scanlines_masked:
            mapped_scars = cv2.warpAffine(bad_lines[1].astype(np.uint8), warp, (a.shape[1], a.shape[0]),
                                         flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            scars = (bad_lines[0], mapped_scars)
        def components(pixels, delta_image, links, **options):
            return _change_components(pixels, delta_image, target_pixels, minimum_area, guard=guard,
                                      weak_labels=links, merge_radius=merge_radius, scars=scars, **options)

        target_regions, outside_regions, strong, boundary, scanline_candidates = components(
            changed, difference, weak_labels)
        if strong.sum() > structural_valid.sum()*.45:
            return _uncertain(evidence, "Widespread differences. Structural and imaging changes cannot be separated.", retry_post=frames.can_retry_after)
        contrast_sensitive = []
        outside_check = None
        if outside_regions:
            clean_background = bg & (cv2.dilate(strong.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
            tone = background_tone_check(a, corrected, clean_background)
            if tone is not None:
                adjusted, tone_evidence = tone
                second_shape, second_valid = structural_difference(a, adjusted, valid if masked else None)
                second_support = second_valid & valid & (second_shape > STRUCTURE_THRESHOLD)
                outside_check = np.where(second_support, np.abs(adjusted-a), 0)
                target_regions, outside_regions, strong, boundary, scanline_candidates = components(
                    changed, difference, weak_labels, outside_check=outside_check, contrast_sensitive=contrast_sensitive)
                quality["background_tone_check"] = {
                    **tone_evidence, "contrast_sensitive_regions_px": contrast_sensitive}
        # Looser window support is only a second check for positive evidence.
        # Both passes still use the same measured-pixel mask.
        target_pixels_changed = int(np.count_nonzero(strong & target_pixels))
        partial_positive = False
        if masked and target_coverage < MIN_TARGET_COVERAGE:
            partial_shape, partial_valid = structural_difference(a, corrected, valid, minimum_window_support=.85)
            partial_support = int(np.count_nonzero(partial_valid & target_pixels))
            minimum_coverage = MIN_BAND_TARGET_COVERAGE if band is not None else MIN_LOCALIZED_TARGET_COVERAGE
            if partial_support >= target_area*minimum_coverage:
                partial_changed, partial_diff, partial_links = component_inputs(partial_shape, partial_valid)
                partial_regions, _, partial_strong, _, _ = components(
                    partial_changed, partial_diff, partial_links)
                partial_pixels = int(np.count_nonzero(partial_strong & target_pixels))
                compact = (
                    len(partial_regions) == 1 and not (outside_regions or boundary or scanline_candidates)
                    and partial_regions[0].width*partial_regions[0].height <= target_area*1.25
                )
                regular_support = (partial_support >= target_area*MIN_PARTIAL_TARGET_COVERAGE
                                   and partial_pixels >= target_area*MIN_PARTIAL_TARGET_CHANGE)
                localized_support = compact and partial_pixels >= target_area*MIN_LOCALIZED_TARGET_CHANGE
                clean_band_support = (band is not None and compact
                                      and partial_pixels >= max(.06*target_area, .17*partial_support))
                if (partial_regions and (regular_support or localized_support or clean_band_support)
                        and partial_strong.sum() <= partial_valid.sum()*.45):
                    target_regions = partial_regions
                    target_support = partial_support
                    target_pixels_changed = partial_pixels
                    partial_positive = True
                    quality["partial_target_evidence"] = {
                        "coverage": partial_support/target_area, "changed_fraction": partial_pixels/target_area,
                        "minimum_window_support": .85,
                    }
        target_changed, other_changed = bool(target_regions), bool(outside_regions)
        target_delta = absolute_delta[structural_valid & target_pixels]
        strong_target_delta = target_support >= minimum_area and np.percentile(target_delta, 90) > DIFFERENCE_THRESHOLD
        target_reason = "Too few valid target pixels" if target_coverage < MIN_TARGET_COVERAGE and not partial_positive else None
        outside_reason = "Too few valid pixels outside target" if not other_changed and outside_coverage < MIN_OUTSIDE_COVERAGE else None
        if boundary:
            quality["boundary_regions_px"] = boundary
        if scanline_candidates:
            quality["scanline_adjacent_regions_px"] = scanline_candidates
        if scanline_candidates and not other_changed:
            outside_reason = "Outside candidate overlaps several bad lines"
        elif boundary and not other_changed:
            outside_reason = "Uncertain boundary attribution"
        elif contrast_sensitive and not other_changed:
            outside_reason = "Outside difference depends on background normalization"
        outside_band = None
        if band is None and other_changed and not (target_changed or strong_target_delta):
            outside_band = scan_band_disagreement(a, corrected, bg, (0, a.shape[0]))
            if outside_band is not None:
                quality.update(reason_code="scan_band_alignment", band_alignment=outside_band)
                outside_reason = "Lateral band shift outside target"
        changed_other_pixels = int(np.count_nonzero(strong & ~target_pixels))
        evidence.update(target_change_fraction=target_pixels_changed/max(1, target_support),
                        other_change_fraction=changed_other_pixels/max(1, outside_support))
        similarity = self._record_target_match(
            frames, target, after_detections, warp, not masked or np.all(valid[target_pixels]), evidence,
        )
        if target_reason is None and (target_changed or strong_target_delta):
            target_reason = review_target_appearance(a, corrected, bounds, *aligned_valid)
            if target_reason is None and strong_target_delta and not target_changed:
                shape = target_shape_agreement(a, corrected, structural_valid, bounds,
                                               residual_limit=DIFFERENCE_THRESHOLD)
                if shape is not None:
                    quality["target_shape_agreement"] = shape
                if shape is None or not shape["agrees"]:
                    target_reason = "Target brightness changed without sufficient structural evidence"
                    if outside_check is not None and other_changed:
                        core = cv2.distanceTransform(mask, cv2.DIST_L2, 5) >= .12*min(x1-x0, y1-y0)
                        supported = (changed > 0) & core
                        agreed = supported & (outside_check > DIFFERENCE_THRESHOLD)
                        if supported.sum() >= .60*core.sum() and agreed.sum() >= .25*core.sum():
                            # An extensive change may be grouped as outside even
                            # though both tone fits confirm the target core.
                            target_changed = True
                            target_reason = None
                            target_regions = _target_region_boxes(
                                (changed > 0) & target_pixels & (outside_check > DIFFERENCE_THRESHOLD), merge_radius)
                            quality["target_core_support"] = {
                                "primary_fraction": float(supported.sum()/core.sum()),
                                "both_fits_fraction": float(agreed.sum()/core.sum()),
                            }
        separated_by_tone = False
        if (outside_reason == "Outside difference depends on background normalization" and outside_check is not None
                and target_changed and target_reason is None):
            agreed = np.minimum(difference, outside_check)
            corroborated = cv2.morphologyEx(((agreed > DIFFERENCE_THRESHOLD) & structural_valid).astype(np.uint8),
                                            cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            corroborated_target, corroborated_outside = _corroborated_regions(
                corroborated, target_pixels, guard, minimum_area, min(x1-x0, y1-y0), scars)
            if corroborated_outside:
                target_regions = corroborated_target
                outside_regions = corroborated_outside
                other_changed = separated_by_tone = True
                outside_reason = None
                quality["tone_separated_regions"] = len(corroborated_outside)
            elif (outside_coverage >= MIN_OUTSIDE_COVERAGE
                  and all(_scanline_residual(box, min(x1-x0, y1-y0), scars) for box in contrast_sensitive)):
                outside_reason = None
                quality["tone_scanline_residuals_px"] = contrast_sensitive
        if target_reason is None and not target_changed and similarity is not None and similarity < self.changed_similarity_threshold:
            target_reason = "Image and model features disagree"
        if target_reason is None and outside_reason is None and target_changed and other_changed and not separated_by_tone:
            merged_target, independent, _, _, _ = components(
                changed, difference, weak_labels, outside_check=outside_check,
                contrast_sensitive=[], merge_linked_fragments=True)
            if len(independent) < len(outside_regions):
                quality["linked_fragment_merge"] = len(outside_regions)-len(independent)
                outside_regions = independent
                other_changed = bool(independent)
                # Partial target evidence may add fragments absent in the
                # stricter whole-image pass.
                if not partial_positive:
                    target_regions = merged_target
                if not other_changed and outside_coverage < MIN_OUTSIDE_COVERAGE:
                    outside_reason = "Too few valid pixels outside target"

        if (partial_positive and frames.after_scanline_fraction >= .02 and outside_regions
                and all(b.width >= 4*b.height and b.height <= .12*min(x1-x0, y1-y0)
                        for b in outside_regions)):
            target_reason = target_reason or "Review target evidence near streaks"
            outside_reason = outside_reason or "Outside difference follows scan lines"
            quality["reason_code"] = "scanline_like_change"

        if (target_mask is None and target_site is not None and target_changed and not other_changed
                and target_reason is None and outside_reason is None and len(target_regions) == 1
                and x0 <= target_site.u < x1 and y0 <= target_site.v < y1):
            measured = partial_valid if partial_positive else structural_valid
            accepted = partial_strong if partial_positive else strong
            # A contiguous event extending beyond the box keeps its geometric
            # assignment. Only consider the point for a separate sub-site
            # within the drawn molecule, and never veto a distant event.
            if np.count_nonzero(accepted & target_pixels)*2 >= np.count_nonzero(accepted):
                attribution = _site_attribution(target_site, min(target.width, target.height),
                                                measured, accepted, absolute_delta)
                if attribution is not None:
                    quality["site_attribution"] = attribution
                    if attribution["decision"] == "outside":
                        outside_regions, target_regions = target_regions, []
                        target_changed, other_changed = False, True

        if (outside_reason == "Too few valid pixels outside target"
                and not (outside_regions or boundary or scanline_candidates or contrast_sensitive)):
            recovered, coverage_evidence = _recheck_outside_coverage(
                a, corrected, valid, target_pixels, visible_outside, component_inputs,
                minimum_area, guard, merge_radius, scars)
            quality["outside_recheck"] = coverage_evidence
            if recovered:
                outside_reason = None

        if band is not None and partial_positive and outside_reason and (boundary or contrast_sensitive):
            target_reason = target_reason or "Boundary change remains ambiguous after excluding shifted bands"

        if severe_before or severe_after:
            # Retain independently visible positive evidence. Damage to the
            # before frame cannot be repaired by repeating the after scan.
            if severe_before or not other_changed or noise > MAX_SEVERE_SCAN_BACKGROUND_NOISE:
                outside_reason = outside_reason or "Severe streaking. Review areas outside the target."
            if not target_changed:
                target_reason = target_reason or "Severe streaking. Insufficient target evidence."

        # A compact tip site may sit inside a larger connected change classified
        # as outside. Resolve this specific ambiguity on the measured site itself.
        if (target_reason == "Target brightness changed without sufficient structural evidence"
                and target_mask is not None and target_site is not None and channel == ANALYSIS_CHANNEL
                and not (band or outside_band or severe_before or severe_after or before_requires_rescan or after_requires_rescan)
                and (before.config.size_x, before.config.size_y) == (after.config.size_x, after.config.size_y)
                and all((s.grid_context or {}).get("height_calibration") != "display_grayscale" for s in (before, after))):
            spacing = (before.config.size_x_nm / (a.shape[1]-1), before.config.size_y_nm / (a.shape[0]-1))
            local = site_contrast_change(delta, valid, bg, target_pixels, target_site, spacing)
            if local is not None:
                quality["site_contrast"] = local
                if local["changed"]:
                    target_changed, target_reason = True, None
                    if not target_regions:
                        target_regions = [BoundingBox(*local["support_box_px"])]
                elif local["quiet_arm"]:
                    target_changed, target_reason = False, None

        evidence["change_regions"] = tuple(target_regions + outside_regions)

        def regional_state(changed, reason):
            if reason:
                return ImageChangeOutcome.UNCERTAIN
            return ImageChangeOutcome.CHANGED if changed else ImageChangeOutcome.UNCHANGED

        target_change = regional_state(target_changed, target_reason)
        outside_change = regional_state(other_changed, outside_reason)
        if target_reason or outside_reason:
            # A provisional label describes the observed evidence. It does not
            # replace the validated outcome or prevent a requested rescan.
            provisional = {}
            measured = structural_valid
            if (target_changed and target_reason == "Too few valid target pixels"
                    and not (band is not None and (boundary or contrast_sensitive))
                    and np.count_nonzero(measured & target_pixels) >= target_area*MIN_PROVISIONAL_TARGET_COVERAGE
                    and np.count_nonzero(strong & measured & target_pixels) >= target_area*MIN_PARTIAL_TARGET_CHANGE):
                provisional["target"] = ImageChangeOutcome.CHANGED.value
            if (outside_reason == "Too few valid pixels outside target"
                    and not (outside_regions or boundary or scanline_candidates or contrast_sensitive)
                    and np.count_nonzero(measured & ~target_pixels)
                    >= max(1, visible_outside)*MIN_PROVISIONAL_OUTSIDE_COVERAGE
                    and evidence["other_change_fraction"] <= MAX_PROVISIONAL_OUTSIDE_CHANGE):
                provisional["outside"] = ImageChangeOutcome.UNCHANGED.value
            if provisional:
                quality["provisional_changes"] = provisional
            quality["retry_post_scan"] = frames.can_retry_after
            outcome = ImageChangeOutcome.UNCERTAIN
            reason = " · ".join(dict.fromkeys(item for item in (target_reason, outside_reason) if item))
        elif target_changed or other_changed:
            reason = {(True, False): "Target changed", (False, True): "Outside target changed",
                      (True, True): "Target and surroundings changed"}[target_changed, other_changed]
            outcome = ImageChangeOutcome.CHANGED
        else:
            reason = "No visible change"
            outcome = ImageChangeOutcome.UNCHANGED
        if self.classifier is None:
            reason += " (image comparison)"
        if contrast_sensitive:
            reason += " · Inconsistent evidence outside target"
        if pair.focus_matched:
            reason += " · Background sharpness matched. Review subtle changes."
        if not evidence["target_detected"]:
            reason += " · Target undetected. Original site compared."
        if scanlines_masked:
            reason += " · Bad lines excluded"
        elif masked:
            reason += " · Valid pixels only"
        return ComparisonResult(**evidence, outcome=outcome, reason=reason,
                                target_change=target_change, outside_change=outside_change,
                                target_reason=target_reason, outside_reason=outside_reason)

    def _record_target_match(self, frames, target, after_detections, warp, target_valid, evidence):
        """Record a detected match and compare embeddings on aligned raw pixels when usable."""
        if callable(after_detections):
            after_detections = () if frames.rescan[1] else after_detections()
        matched = self.find_target_after(transform_box(target, warp), after_detections)
        evidence["target_detected"] = matched is not None
        if self.classifier is None or any(frames.rescan) or not target_valid:
            return None
        reference, moving = frames.raw
        before = self.classifier.predict(crop_bbox(reference, target))
        aligned = cv2.warpAffine(moving, warp, reference.shape[::-1],
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        after = self.classifier.predict(crop_bbox(aligned, target))
        similarity = _cosine_similarity(before.embedding, after.embedding)
        evidence.update(before_class=before.class_name, before_confidence=before.confidence,
                        dino_similarity=similarity)
        if matched is not None:
            evidence.update(after_class=after.class_name, after_confidence=after.confidence)
        return similarity

    def find_target_after(self, target: BoundingBox, detections: Sequence[Detection]) -> Detection | None:
        if not detections:
            return None
        u, v = target.x+target.width/2, target.y+target.height/2
        def distance(item):
            return float(np.hypot(item.bbox.x+item.bbox.width/2-u, item.bbox.y+item.bbox.height/2-v))
        matched = min(detections, key=distance)
        limit = min(self.target_match_distance, max(2., min(target.width, target.height)*.75))
        return matched if distance(matched) <= limit else None


def _uncertain(evidence, reason, *, retry_post=None):
    if retry_post is not None:
        evidence.setdefault("scan_quality", {})["retry_post_scan"] = retry_post
    return ComparisonResult(
        **evidence, outcome=ImageChangeOutcome.UNCERTAIN, reason=reason,
        target_change=ImageChangeOutcome.UNCERTAIN, outside_change=ImageChangeOutcome.UNCERTAIN,
        target_reason=reason, outside_reason=reason,
    )


@dataclass(frozen=True)
class _PreparedFrames:
    raw: tuple[np.ndarray, np.ndarray]
    leveled: tuple[np.ndarray, np.ndarray]
    valid: tuple[np.ndarray, np.ndarray]
    bad_lines: tuple[np.ndarray, np.ndarray]
    rescan: tuple[bool, bool]
    severe: tuple[bool, bool]
    after_scanline_fraction: float

    @property
    def can_retry_after(self):
        return not (self.rescan[0] or self.severe[0])

    def align(self, mask, target_rows, evidence, *, require_full_target=True):
        """Register on background, then exclude mismatched scan bands from comparison."""
        background = cv2.dilate(mask, np.ones((17, 17), np.uint8)) == 0
        try:
            # Class comparison checks each matched molecule's visible support after registration.
            required = mask > 0 if require_full_target else np.zeros(mask.shape, bool)
            pair = align_frames(*self.raw, self.leveled, self.valid, required, background)
        except RegistrationRejected as error:
            evidence.update(error.evidence)
            return _uncertain(evidence, str(error), retry_post=self.can_retry_after)
        evidence.update(pair.evidence)
        quality = evidence.setdefault("scan_quality", {})
        valid = pair.valid
        band = scan_band_disagreement(pair.before, pair.after, pair.background, target_rows)
        if band is not None:
            valid = valid.copy()
            excluded = [[max(0, start - 3), min(valid.shape[0], end + 3)]
                        for start, end in band["row_ranges_px"]]
            for start, end in excluded:
                valid[start:end] = False
            quality.update(reason_code="scan_band_alignment", retry_post_scan=self.can_retry_after,
                           band_alignment={**band, "excluded_rows_px": excluded})
        # Keep the original frame support for checking molecules at the image edge.
        return pair, valid, band


def _prepare_frames(before, after, reference, moving, channel, valid_masks, evidence):
    """Inspect the native scan axes before alignment can distort scan-line artifacts."""
    source_valid = (np.ones(reference.shape, bool), np.ones(reference.shape, bool))
    if valid_masks is not None:
        if len(valid_masks) != 2:
            raise ValueError("Provide separate validity masks for both scans")
        source_valid = tuple(np.asarray(value) for value in valid_masks)
        if any(value.shape != reference.shape or value.dtype != np.bool_ for value in source_valid):
            raise ValueError("Use boolean masks matching the images")
    inspections = [
        review_frame_quality(scan, image, channel, valid if valid_masks is not None else None)
        for scan, image, valid in zip((before, after), (reference, moving), source_valid, strict=True)
    ]
    frame_quality = [inspection["frame_quality"] or {} for inspection in inspections]
    before_rescan, after_rescan = (quality.get("scanline_rescan") for quality in frame_quality)
    before_requires_rescan = before_rescan is not None
    after_requires_rescan = after_rescan is not None
    if before_requires_rescan or after_requires_rescan:
        evidence.setdefault("scan_quality", {}).update({
            "reason_code": "pre_scanline_detected" if before_requires_rescan else "post_scanline_detected",
            "before_scanline_rescan": before_rescan,
            "after_scanline_rescan": after_rescan,
            "before_requires_rescan": before_requires_rescan,
            "after_requires_rescan": after_requires_rescan,
            "retry_post_scan": after_requires_rescan and not before_requires_rescan,
        })
    for name, inspection in zip(("before", "after"), inspections, strict=True):
        if "double_tip" in inspection:
            evidence.setdefault("scan_quality", {})[f"{name}_double_tip"] = inspection["double_tip"]
    for index, quality in enumerate(frame_quality):
        if quality.get("reason_code") in {"multi_tip", "invalid_tip_input"}:
            evidence.setdefault("scan_quality", {}).update(
                reason_code=quality["reason_code"], before_multi_tip=frame_quality[0].get("multi_tip"),
                after_multi_tip=frame_quality[1].get("multi_tip"))
            label = "Before scan" if index == 0 else "Rescan"
            return _uncertain(evidence, f"{label} · {quality['reason']}",
                              retry_post=index == 1 and not before_requires_rescan)
    # The scan gate already rejected a streak relative to the pre-action frame.
    # Do not let a model prediction on that image appear in the experiment history.
    for index, quality in enumerate(frame_quality):
        if quality.get("corral_streaks"):
            evidence.setdefault("scan_quality", {}).update(
                reason_code="reference_streaks", streaks=quality["corral_streaks"])
            return _uncertain(evidence, quality["reason"], retry_post=index == 1)
    if not has_image_contrast(reference):
        return _uncertain(evidence, "No contrast in before scan")
    if not has_image_contrast(moving):
        return _uncertain(evidence, "No contrast in after scan", retry_post=not before_requires_rescan)
    # This leveling pass is for detecting line artifacts on native axes.
    # When masking is needed, refit the plane using measured pixels only.
    leveled = tuple(subtract_plane(image) for image in (reference, moving))
    bad_lines = tuple(scanline_artifact_mask(image, valid)
                      for image, valid in zip(leveled, source_valid, strict=True))
    scanlines_masked = any(lines.any() for lines in bad_lines)
    before_fraction, after_fraction = (float(lines.sum()/max(1, valid.sum()))
                                       for lines, valid in zip(bad_lines, source_valid, strict=True))
    severe_before = before_fraction >= SEVERE_SCANLINE_FRACTION
    severe_after = after_fraction >= SEVERE_SCANLINE_FRACTION
    if scanlines_masked:
        quality = evidence.setdefault("scan_quality", {})
        quality.update({
            "retry_post_scan": (after_requires_rescan or severe_after)
                               and not (before_requires_rescan or severe_before),
            "before_regions_px": _artifact_regions(bad_lines[0]),
            "after_regions_px": _artifact_regions(bad_lines[1]),
            "before_scanline_fraction": before_fraction,
            "after_scanline_fraction": after_fraction,
            "severe_post_scan_fraction": SEVERE_SCANLINE_FRACTION,
        })
        quality.setdefault("reason_code", "scanline_masked")
        if severe_before:
            evidence["scan_quality"]["reason_code"] = "pre_scanline_severe"
        elif severe_after:
            evidence["scan_quality"]["reason_code"] = "post_scanline_severe"

    # The exclusion is independent of the target position. The same
    # measured-pixel mask is used for target and background comparisons.
    source_valid = tuple(valid & ~lines for valid, lines in zip(source_valid, bad_lines, strict=True))
    return _PreparedFrames((reference, moving), leveled, source_valid, bad_lines,
                           (before_requires_rescan, after_requires_rescan),
                           (severe_before, severe_after), after_fraction)


def _imaging_workpoint_issue(before: dict | None, after: dict | None, conditions: dict) -> str | None:
    # A completed frame may still be rejected if its workpoint changed within acquisition.
    for name, label, metadata in (("before", "Before", before), ("after", "Rescan", after)):
        if not isinstance(metadata, dict) or not any(
                key in metadata for key in ("scan_end_readback", "scan_end_readback_error")):
            continue
        end = metadata.get("scan_end_readback")
        error = metadata.get("scan_end_readback_error")
        checked = compare_imaging_workpoints(metadata, end)
        start = metadata.get("scan_start_readback", metadata.get("after", metadata))
        start_status = start.get("z_status") if isinstance(start, dict) else None
        end_status = end.get("z_status") if isinstance(end, dict) else None
        checked.update(start_z_status=start_status, end_z_status=end_status, readback_error=error)
        conditions.setdefault("within_scan", {})[name] = checked
        if error or checked["status"] == "unrecorded" or start_status is None or end_status is None:
            return f"{label} end readback incomplete. Setpoints unverified."
        if checked["status"] != "matched" or start_status != 2 or end_status != 2:
            return f"{label} setpoints or feedback changed during acquisition"

    # A setpoint change between complete frames provides context for review.
    labels = {"bias_v": "Bias", "z_feedback": "Z feedback"}
    blocking = [labels[key] for key in conditions["differences"] if key in labels]
    if blocking:
        return f"Different {', '.join(blocking)} readbacks"
    if any(conditions[key].get("z_feedback") is False for key in ("before", "after")):
        return "Z feedback was off in at least one scan"
    if "setpoint_a" in conditions["differences"]:
        conditions["setpoint_difference_recorded_only"] = True
    return None


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float | None:
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if left.size == 0 or left.size != right.size:
        return None
    denominator = np.linalg.norm(left)*np.linalg.norm(right)
    if denominator <= np.finfo(np.float64).eps:
        return None
    return float(np.clip(np.dot(left, right)/denominator, 0., 1.))
