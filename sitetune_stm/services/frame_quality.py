"""Shared scan checks and model evidence used by acquisition and offline review."""
from __future__ import annotations

import math

import numpy as np

from sitetune_stm.domain.scan import ANALYSIS_CHANNEL, TIP_PROFILES, Scan, ScanConfig
from sitetune_stm.ai.double_tip import DOUBLE_TIP_METHOD, MIN_ANALYSIS_SIDE, bundled_double_tip, is_double_tip_field
from sitetune_stm.ai.preprocessing import has_image_contrast
from sitetune_stm.science.corral_tip import corral_streak_evidence
from sitetune_stm.science.scan_stability import compare_scan_stability
from sitetune_stm.science.scanline_artifacts import scanline_rescan_evidence
from sitetune_stm.science.survey import coarse_survey

TIP_PROBLEM_LABELS = {"multi_tip": "Two consecutive double-tip detections. Check the tip"}


def validate_tip_scan_resolution(config: ScanConfig, tip_profile: str = TIP_PROFILES[0]) -> None:
    if not is_double_tip_field(config.size_x, config.size_y):
        return
    if min(config.pixels_y, config.pixels_x) < MIN_ANALYSIS_SIDE:
        raise ValueError(f"Tip checks need at least {MIN_ANALYSIS_SIDE} pixels on each axis. Increase the scan resolution.")
    bundled_double_tip(tip_profile)  # Fail before any scan when the installed weights are missing or invalid.


def inspect_frame_quality(image, config: ScanConfig, valid=None, *, coarse=False, tip_profile=TIP_PROFILES[0]) -> dict:
    """Check scan lines in every field and double tips only at the model's training scale."""
    check_tip = is_double_tip_field(config.size_x, config.size_y)
    result = {"tip_check_method": DOUBLE_TIP_METHOD if check_tip else None, "frame_quality": None,
              "tip_quality_profile": tip_profile if check_tip else None, "image_quality_source": "automatic"}
    if not has_image_contrast(image):
        result["frame_quality"] = {"state": "quality_error", "reason_code": "no_contrast",
                                   "reason": "Insufficient Z contrast"}
        return result

    if check_tip:
        if valid is not None and not np.all(valid):
            result["frame_quality"] = {"state": "quality_error", "reason_code": "invalid_tip_input",
                                       "reason": "Incomplete 20 nm frame. Acquire a full Z image."}
            return result
        model = bundled_double_tip(tip_profile)
        try:
            score = model.score(image)
        except ValueError as exc:
            result["frame_quality"] = {"state": "quality_error", "reason_code": "invalid_tip_input",
                                       "reason": f"Tip assessment failed · {exc}"}
            return result
        prediction = {"model_sha256": model.sha256, "score": score, "cutoff": model.cutoff,
                      "suspected": score > model.cutoff}
        result["double_tip"] = prediction

        if prediction["suspected"]:
            reason = f"Double tip suspected (score {score:.3f}, cutoff {model.cutoff:g})"
            result["frame_quality"] = {"state": "quality_error", "reason_code": "multi_tip",
                                       "reason": reason, "multi_tip": prediction}

    scanlines = scanline_rescan_evidence(image, valid, check_dense_texture=not coarse)
    if scanlines is not None:
        quality = result["frame_quality"]
        if quality is None:
            quality = {"state": "quality_error", "reason_code": "scanline_rescan", "reason": "Bad scan lines detected"}
        else:
            quality["reason"] += " · Bad scan lines also detected"
        quality["scanline_rescan"] = scanlines
        result["frame_quality"] = quality
    return result


def _same_field(a: ScanConfig, b: ScanConfig) -> bool:
    return ((a.pixels_x, a.pixels_y, a.channels, a.direction) == (b.pixels_x, b.pixels_y, b.channels, b.direction)
            and all(math.isclose(getattr(a, key), getattr(b, key), rel_tol=1e-6, abs_tol=1e-12)
                    for key in ("center_x", "center_y", "size_x", "size_y")))


def _current_prediction(data: dict) -> bool:
    """Never use a stale score or inconsistent decision to authorize tip cleaning."""
    profile = data.get("tip_quality_profile")
    if profile not in TIP_PROFILES or data.get("tip_check_method") != DOUBLE_TIP_METHOD:
        return False
    prediction = data.get("double_tip")
    if not isinstance(prediction, dict) or type(score := prediction.get("score")) not in (int, float):
        return False
    model = bundled_double_tip(profile)
    if (prediction.get("model_sha256") != model.sha256 or prediction.get("cutoff") != model.cutoff
            or not 0 <= score <= 1 or prediction.get("suspected") is not (score > model.cutoff)):
        return False
    quality = data.get("frame_quality") or {}
    if prediction["suspected"]:
        return quality.get("reason_code") == "multi_tip" and quality.get("multi_tip") == prediction
    return quality.get("reason_code") != "multi_tip"


def persistent_tip_problem(first: Scan, second: Scan) -> str | None:
    """Two model positives must come from different raw frames in the same scan sequence."""
    if not all(is_double_tip_field(s.config.size_x, s.config.size_y) for s in (first, second)):
        return None
    p, q = first.preparation or {}, second.preparation or {}
    if (first.id == second.id or not _same_field(first.config, second.config)
            or not p.get("sequence_id") or p["sequence_id"] != q.get("sequence_id")
            or type(p.get("frame_number")) is not int or type(q.get("frame_number")) is not int
            or p["frame_number"] < 1 or q["frame_number"] != p["frame_number"] + 1):
        return None
    if p.get("tip_quality_profile") != q.get("tip_quality_profile"):
        return None
    for scan, data in ((first, p), (second, q)):
        if ((scan.stability or {}).get("cancelled") or not _current_prediction(data)
                or not data["double_tip"]["suspected"] or not np.isfinite(scan.channels[ANALYSIS_CHANNEL]).all()):
            return None
    if np.array_equal(first.channels[ANALYSIS_CHANNEL], second.channels[ANALYSIS_CHANNEL]):
        return None
    return "multi_tip"


def review_frame_quality(scan: Scan, image, channel: str, valid=None) -> dict:
    """Reuse only compatible evidence. Reassess unversioned archives in memory."""
    meta = scan.preparation or {}
    cached = channel == ANALYSIS_CHANNEL and valid is None and "frame_quality" in meta
    profile = meta.get("tip_quality_profile")
    if profile not in TIP_PROFILES:
        profile = TIP_PROFILES[0]
    if cached and is_double_tip_field(scan.config.size_x, scan.config.size_y):
        cached = _current_prediction(meta)
    elif cached:
        cached = "tip_check_method" in meta and meta["tip_check_method"] is None
    if cached:
        return meta
    return inspect_frame_quality(image, scan.config, valid, tip_profile=profile)


def acquisition_quality(scan: Scan, *, overview: bool, tip_profile: str, streak_reference: Scan | None) -> dict:
    """Assess one completed acquisition without modifying the saved Z channel."""
    image = scan.channels[ANALYSIS_CHANNEL]
    valid = np.isfinite(image)
    if valid.all():
        valid = None
    elif overview and valid.any():
        image = np.where(valid, image, np.median(image[valid]))
    else:
        return {"frame_quality": {"state": "quality_error", "reason_code": "invalid_pixels",
                                  "reason": "Invalid Z pixels"}}

    config = scan.config
    coarse = overview and coarse_survey(config.size_x / (config.pixels_x - 1), config.size_y / (config.pixels_y - 1))
    result = inspect_frame_quality(image, config, valid, coarse=coarse, tip_profile=tip_profile)
    quality = result["frame_quality"]
    if streak_reference is None or (quality and quality["reason_code"] not in {"multi_tip", "scanline_rescan"}):
        return result

    streaks = corral_streak_evidence(streak_reference.channels[ANALYSIS_CHANNEL], image)
    if streaks is not None:
        streaks["reference_scan_id"] = streak_reference.id
        widespread = streaks.get("evidence_kind") == "widespread_scanline_disturbance"
        label = "widespread band discontinuity" if widespread else "local horizontal streaks"
        reason = f"Before/after check detected {label}"
        if quality:
            reason = f"{quality['reason']} · {reason}"
        else:
            quality = {"state": "quality_error", "reason_code": "corral_streaks"}
        result["frame_quality"] = {**quality, "reason": reason, "corral_streaks": streaks}
    return result


def frame_evidence(scan: Scan, previous: Scan | None, *, kind: str, tolerance_px: float, overview: bool) -> dict:
    """Evaluate an acquisition against its direct predecessor, before any site-specific review."""
    if previous is not None and not _same_field(previous.config, scan.config):
        raise ValueError("Field or sampling changed. Adjacent frames cannot be compared.")
    quality = scan.preparation["frame_quality"]
    if quality is not None:
        if previous is None:
            return quality
        replica = quality.get("reason_code") == "multi_tip"
        streaks = quality.get("corral_streaks")
        if (replica or streaks) and np.array_equal(previous.channels[ANALYSIS_CHANNEL], scan.channels[ANALYSIS_CHANNEL]):
            evidence = {**quality, "reason": "Identical faulty Z frames. Waiting for an independent rescan."}
            if replica:
                evidence["duplicate_replica_frame_id"] = previous.id
            if streaks:
                evidence["duplicate_streak_frame_id"] = previous.id
            return evidence
        problem = persistent_tip_problem(previous, scan)
        if problem:
            return {**quality, "tip_problem": problem, "reason": TIP_PROBLEM_LABELS[problem],
                    "confirmation_frame_ids": [previous.id, scan.id]}
        return quality
    if kind == "post_scan":
        return {"state": "captured", "reason": "Rescan passed acquisition checks"}
    if kind == "corral_post_review":
        return {"state": "reviewable", "reason": "Frame eligible for corral review",
                "method": "corral-single-frame-review-v1", "review_confidence": "clear"}
    if previous is None:
        return {"state": "reference", "reason": "Reference acquired · Waiting for the next frame"}
    if previous.preparation["frame_quality"] is not None:
        return {"state": "reference", "previous_scan_id": previous.id,
                "reason": "Previous frame rejected. Waiting for a second clear frame."}

    result = compare_scan_stability(previous.channels[ANALYSIS_CHANNEL], scan.channels[ANALYSIS_CHANNEL],
                                    tolerance_px, check_scanline_quality=False, allow_nonfinite=overview)
    config = scan.config
    measured = result.motion_px is not None
    return {**result.to_dict(), "previous_scan_id": previous.id,
            "dx_nm": result.dx_px * config.size_x_nm / (config.pixels_x - 1) if measured else None,
            "dy_nm": result.dy_px * config.size_y_nm / (config.pixels_y - 1) if measured else None}
