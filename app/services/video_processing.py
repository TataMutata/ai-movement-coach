"""Video loading, metadata extraction, and optional annotated frame/video output."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2

logger = logging.getLogger(__name__)


def reencode_to_h264(input_path: Path | str) -> None:
    """
    Re-encode an MP4 (e.g. OpenCV mp4v) to H.264 + AAC for in-browser playback.

    Requires ``ffmpeg`` on PATH. On macOS: ``brew install ffmpeg``.
    """
    path = Path(input_path)
    if not path.is_file():
        logger.warning("Skipping H.264 re-encode; file not found: %s", path)
        return
    temp_path = path.with_name(f"{path.stem}_temp{path.suffix}")
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(path),
                "-vcodec",
                "libx264",
                "-acodec",
                "aac",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temp_path),
            ],
            check=True,
            capture_output=True,
        )
    except FileNotFoundError:
        logger.warning(
            "ffmpeg not found on PATH; annotated video may not play in Chrome. "
            "Install: brew install ffmpeg (macOS) or use your OS package manager."
        )
        return
    except subprocess.CalledProcessError as e:
        err = (
            e.stderr.decode("utf-8", errors="replace")
            if e.stderr
            else str(e)
        )
        logger.error("ffmpeg re-encode failed for %s: %s", path, err)
        if temp_path.is_file():
            temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            "Annotated video re-encode failed; install ffmpeg and check logs."
        ) from e
    os.replace(temp_path, path)


def ensure_video_readable(path: Path) -> tuple[bool, str | None]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False, "Could not open video file."
    ret, _ = cap.read()
    cap.release()
    if not ret:
        return False, "Could not read first frame."
    return True, None


def get_video_metadata(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Invalid video path")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frame_count / fps if fps > 0 else 0.0
    cap.release()
    return {
        "fps": float(fps),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": float(duration),
    }


def write_preview_frame(
    frame_bgr: Any,
    out_path: Path,
    max_side: int = 720,
) -> None:
    """Resize and save a single BGR frame as JPEG."""
    h, w = frame_bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        small = cv2.resize(
            frame_bgr,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = frame_bgr
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), small)
