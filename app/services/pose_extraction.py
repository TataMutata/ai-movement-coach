"""MediaPipe Pose (classic ``solutions`` API) — per-frame landmarks and skeleton overlay.

We pin ``mediapipe==0.10.13`` because newer wheels drop ``mediapipe.solutions`` and the Tasks
Pose Landmarker can fail on macOS with ``kGpuService`` / NSOpenGL errors. The classic API runs
on CPU with bundled TFLite models (downloaded once by MediaPipe).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from app.services.video_processing import reencode_to_h264, write_preview_frame

logger = logging.getLogger(__name__)

KEY_LANDMARK_NAMES: tuple[str, ...] = (
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)


def _landmark_enum_map() -> dict[int, str]:
    pl = mp.solutions.pose.PoseLandmark
    return {int(v): v.name.lower() for v in pl}


def _serialize_landmarks(
    results: Any, width: int, height: int
) -> list[dict[str, Any]] | None:
    if not results.pose_landmarks:
        return None
    out: list[dict[str, Any]] = []
    name_by_idx = _landmark_enum_map()
    for idx, lm in enumerate(results.pose_landmarks.landmark):
        name = name_by_idx.get(idx, f"lm_{idx}")
        out.append(
            {
                "id": idx,
                "name": name,
                "x_norm": lm.x,
                "y_norm": lm.y,
                "z_norm": lm.z,
                "visibility": lm.visibility,
                "x_px": lm.x * width,
                "y_px": lm.y * height,
            }
        )
    return out


@dataclass
class PoseExtractionResult:
    json_path: Path
    frame_count: int
    frames_with_pose: int
    preview_path: Path | None
    annotated_video_path: Path | None
    frames_meta: dict[str, Any]
    degraded: bool = False
    degraded_reason: str | None = None


def _mediapipe_gl_error(exc: BaseException) -> bool:
    msg = str(exc)
    return any(
        s in msg
        for s in (
            "kGpuService",
            "NSOpenGL",
            "OpenGL",
            "PixelFormat",
            "GL service",
        )
    )


def _extract_without_pose_model(
    video_path: Path,
    out_json: Path,
    outputs_dir: Path,
    session_id: int,
    max_frames_store: int,
    write_annotated_video: bool,
    max_annotated_frames: int,
    reason: str,
) -> PoseExtractionResult:
    """
    When MediaPipe cannot start (no GL/GPU context), still emit frame-aligned JSON
    so upload → DB → metrics → quality → LLM flow remains testable.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Cannot open video for placeholder extraction")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    step = 1
    if total_frames > max_frames_store:
        step = max(1, int(np.ceil(total_frames / max_frames_store)))

    frames: list[dict[str, Any]] = []
    preview_path: Path | None = None
    annotated_path: Path | None = None
    writer: cv2.VideoWriter | None = None
    annotated_count = 0

    if write_annotated_video:
        annotated_path = outputs_dir / f"session_{session_id}_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(annotated_path), fourcc, min(fps, 30.0), (width, height)
        )

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            frames.append(
                {
                    "frame_index": frame_idx,
                    "t_sec": round(frame_idx / max(fps, 1e-6), 4),
                    "landmarks": None,
                }
            )

            if preview_path is None and frame_idx > 5:
                preview_path = outputs_dir / f"session_{session_id}_preview.jpg"
                write_preview_frame(frame, preview_path)

            if writer is not None and annotated_count < max_annotated_frames:
                writer.write(frame)
                annotated_count += 1

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if annotated_path is not None and annotated_count > 0 and annotated_path.is_file():
        reencode_to_h264(annotated_path)

    name_by_idx = {i: _landmark_enum_map().get(i, f"lm_{i}") for i in range(33)}
    payload = {
        "session_id": session_id,
        "video_width": width,
        "video_height": height,
        "fps": float(fps),
        "subsampling_step": step,
        "landmark_names_reference": list(name_by_idx.values()),
        "key_landmarks": list(KEY_LANDMARK_NAMES),
        "frames": frames,
        "pose_backend": "placeholder_no_mediapipe_graph",
        "pose_backend_note": reason,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=0), encoding="utf-8")

    return PoseExtractionResult(
        json_path=out_json,
        frame_count=len(frames),
        frames_with_pose=0,
        preview_path=preview_path,
        annotated_video_path=annotated_path if annotated_count > 0 else None,
        frames_meta={"subsampling_step": step, "total_frames_read": frame_idx, "fps": float(fps)},
        degraded=True,
        degraded_reason=reason,
    )


def extract_pose_from_video(
    video_path: Path,
    out_json: Path,
    outputs_dir: Path,
    session_id: int,
    max_frames_store: int = 400,
    write_annotated_video: bool = True,
    max_annotated_frames: int = 120,
) -> PoseExtractionResult:
    name_by_idx = _landmark_enum_map()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Cannot open video for pose extraction")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()

    step = 1
    if total_frames > max_frames_store:
        step = max(1, int(np.ceil(total_frames / max_frames_store)))
        logger.info("Subsampling pose: step=%s (total_frames=%s)", step, total_frames)

    try:
        pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3,
        )
    except RuntimeError as e:
        if _mediapipe_gl_error(e):
            logger.warning("MediaPipe Pose init failed (GL/GPU): %s", e)
            return _extract_without_pose_model(
                video_path,
                out_json,
                outputs_dir,
                session_id,
                max_frames_store,
                write_annotated_video,
                max_annotated_frames,
                str(e),
            )
        raise

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        pose.close()
        raise ValueError("Cannot open video for pose extraction")

    frames: list[dict[str, Any]] = []
    frames_with_pose = 0
    preview_path: Path | None = None
    annotated_path: Path | None = None
    writer: cv2.VideoWriter | None = None
    annotated_count = 0

    if write_annotated_video:
        annotated_path = outputs_dir / f"session_{session_id}_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(annotated_path), fourcc, min(fps, 30.0), (width, height)
        )

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                results = pose.process(rgb)
            except RuntimeError as e:
                if _mediapipe_gl_error(e):
                    pose.close()
                    cap.release()
                    if writer is not None:
                        writer.release()
                    logger.warning("MediaPipe failed mid-video (GL/GPU): %s", e)
                    return _extract_without_pose_model(
                        video_path,
                        out_json,
                        outputs_dir,
                        session_id,
                        max_frames_store,
                        write_annotated_video,
                        max_annotated_frames,
                        str(e),
                    )
                raise
            lm_list = _serialize_landmarks(results, width, height)
            if lm_list:
                frames_with_pose += 1
            frames.append(
                {
                    "frame_index": frame_idx,
                    "t_sec": round(frame_idx / max(fps, 1e-6), 4),
                    "landmarks": lm_list,
                }
            )

            if preview_path is None and lm_list and frame_idx > 5:
                preview_path = outputs_dir / f"session_{session_id}_preview.jpg"
                ann = frame.copy()
                if results.pose_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        ann,
                        results.pose_landmarks,
                        mp.solutions.pose.POSE_CONNECTIONS,
                    )
                write_preview_frame(ann, preview_path)

            if writer is not None and annotated_count < max_annotated_frames:
                ann = frame.copy()
                if results.pose_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        ann,
                        results.pose_landmarks,
                        mp.solutions.pose.POSE_CONNECTIONS,
                    )
                writer.write(ann)
                annotated_count += 1

            frame_idx += 1
    finally:
        cap.release()
        pose.close()
        if writer is not None:
            writer.release()

    if annotated_path is not None and annotated_count > 0 and annotated_path.is_file():
        reencode_to_h264(annotated_path)

    payload = {
        "session_id": session_id,
        "video_width": width,
        "video_height": height,
        "fps": float(fps),
        "subsampling_step": step,
        "landmark_names_reference": list(name_by_idx.values()),
        "key_landmarks": list(KEY_LANDMARK_NAMES),
        "frames": frames,
        "pose_backend": "mediapipe_solutions",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=0), encoding="utf-8")

    return PoseExtractionResult(
        json_path=out_json,
        frame_count=len(frames),
        frames_with_pose=frames_with_pose,
        preview_path=preview_path,
        annotated_video_path=annotated_path if annotated_count > 0 else None,
        frames_meta={
            "subsampling_step": step,
            "total_frames_read": frame_idx,
            "fps": float(fps),
        },
    )
