"""Video and tracking quality scoring with gating for downstream analysis."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.models.schemas import QualityAssessment, MovementType

logger = logging.getLogger(__name__)


def _read_brightness_and_motion(video_path: Path, max_frames: int = 45) -> tuple[float, float]:
    cap = cv2.VideoCapture(str(video_path))
    prev_gray: np.ndarray | None = None
    brightness_vals: list[float] = []
    motion_vals: list[float] = []
    n = 0
    while n < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness_vals.append(float(np.mean(gray)))
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            motion_vals.append(float(np.mean(diff)))
        prev_gray = gray
        n += 1
    cap.release()
    bright_score = 1.0 - min(1.0, abs(np.mean(brightness_vals) - 128) / 128) if brightness_vals else 0.0
    motion_score = 1.0 - min(1.0, (np.mean(motion_vals) if motion_vals else 0) / 25.0)
    return bright_score, motion_score


def _framing_score_from_landmarks(landmarks_json: Path) -> tuple[float, list[str]]:
    data = json.loads(landmarks_json.read_text(encoding="utf-8"))
    frames = data.get("frames") or []
    w = float(data.get("video_width") or 1)
    h = float(data.get("video_height") or 1)
    margin_violations = 0
    total = 0
    for f in frames:
        lms = f.get("landmarks")
        if not lms:
            continue
        total += 1
        xs = [lm["x_norm"] for lm in lms]
        ys = [lm["y_norm"] for lm in lms]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        if xmin < 0.02 or xmax > 0.98 or ymin < 0.02 or ymax > 0.98:
            margin_violations += 1
    if total == 0:
        return 0.0, ["body_not_fully_in_frame"]
    frac = margin_violations / total
    score = max(0.0, 1.0 - frac * 2)
    warns = []
    if frac > 0.3:
        warns.append("body_not_fully_in_frame")
    return score, warns


def assess_quality(
    video_path: Path,
    landmarks_json: Path,
    movement_type: str,
) -> QualityAssessment:
    bright_score, camera_motion_score = _read_brightness_and_motion(video_path)
    framing_score, framing_flags = _framing_score_from_landmarks(landmarks_json)

    data = json.loads(landmarks_json.read_text(encoding="utf-8"))
    frames = data.get("frames") or []
    total = len(frames) or 1
    with_pose = sum(1 for f in frames if f.get("landmarks"))
    visibility_score = with_pose / total

    confs: list[float] = []
    for f in frames:
        for lm in f.get("landmarks") or []:
            v = lm.get("visibility")
            if v is not None:
                confs.append(float(v))
    landmark_confidence_score = float(np.mean(confs)) if confs else 0.0

    # Camera stability: inverse of frame-to-frame nose jitter
    nose_x: list[float] = []
    for f in frames:
        for lm in f.get("landmarks") or []:
            if lm.get("name") == "nose":
                nose_x.append(float(lm["x_px"]))
    if len(nose_x) > 3:
        jitter = float(np.std(np.diff(nose_x)))
        camera_stability_score = max(0.0, 1.0 - min(1.0, jitter / 30.0))
    else:
        camera_stability_score = 0.5

    # View suitability heuristic: lateral motion vs vertical spread for gait
    view_score = 0.7
    warns: list[str] = list(framing_flags)
    failure_flags: list[str] = []

    if bright_score < 0.35:
        warns.append("poor_lighting")
        failure_flags.append("poor_lighting")
    if visibility_score < 0.5:
        warns.append("low_pose_visibility_or_occlusion")
        failure_flags.append("occlusion_or_tracking_loss")
    if camera_stability_score < 0.35:
        warns.append("shaky_video")
        failure_flags.append("shaky_video")
    if framing_score < 0.4:
        warns.append("framing_issues")
    if with_pose < 10:
        warns.append("too_few_usable_frames")
        failure_flags.append("too_few_usable_frames")

    try:
        mt = MovementType(movement_type)
    except ValueError:
        mt = MovementType.other

    if mt == MovementType.walking_gait:
        # Prefer some lateral movement in hips for sagittal vs frontal confusion signal (very rough)
        hip_dx: list[float] = []
        for f in frames:
            lh = next((lm for lm in f.get("landmarks") or [] if lm.get("name") == "left_hip"), None)
            rh = next((lm for lm in f.get("landmarks") or [] if lm.get("name") == "right_hip"), None)
            if lh and rh:
                hip_dx.append(abs(float(lh["x_px"]) - float(rh["x_px"])))
        if hip_dx and float(np.std(hip_dx)) < 2.0 and visibility_score < 0.85:
            warns.append("possible_view_mismatch_for_gait")
            view_score -= 0.15

    view_suitability_score = max(0.0, min(1.0, view_score))

    overall = float(
        np.mean(
            [
                framing_score,
                visibility_score,
                landmark_confidence_score,
                camera_stability_score,
                view_suitability_score,
                bright_score * 0.8 + camera_motion_score * 0.2,
            ]
        )
    )
    whether = overall >= 0.35 and with_pose >= 8 and visibility_score >= 0.35

    return QualityAssessment(
        overall_quality_score=round(overall, 4),
        framing_score=round(framing_score, 4),
        visibility_score=round(visibility_score, 4),
        landmark_confidence_score=round(landmark_confidence_score, 4),
        camera_stability_score=round(camera_stability_score, 4),
        view_suitability_score=round(view_suitability_score, 4),
        warnings=sorted(set(warns)),
        whether_analysis_should_proceed=whether,
        failure_flags=sorted(set(failure_flags)),
    )
