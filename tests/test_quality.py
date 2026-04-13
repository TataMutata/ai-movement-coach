"""Quality gating tests."""

import json
from pathlib import Path
from unittest.mock import patch

from app.services.quality_assessment import assess_quality


def _write_lm(path: Path, frames: list):
    path.write_text(
        json.dumps(
            {
                "fps": 30.0,
                "video_width": 640,
                "video_height": 480,
                "frames": frames,
            }
        ),
        encoding="utf-8",
    )


def test_quality_flags_low_visibility(tmp_path: Path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"dummy")
    lm = tmp_path / "lm.json"
    frames = []
    for i in range(20):
        frames.append({"frame_index": i, "t_sec": i / 30.0, "landmarks": None})
    _write_lm(lm, frames)

    with patch("app.services.quality_assessment._read_brightness_and_motion", return_value=(0.9, 0.9)):
        q = assess_quality(video, lm, "walking_gait")
    assert q.visibility_score < 0.5
    assert "low_pose_visibility_or_occlusion" in " ".join(q.warnings)


def test_quality_framing_warning(tmp_path: Path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"dummy")
    lm = tmp_path / "lm.json"
    frames = []
    for i in range(40):
        # Landmarks pushed to border -> framing issues
        frames.append(
            {
                "frame_index": i,
                "landmarks": [
                    {"name": "nose", "x_norm": 0.99, "y_norm": 0.99, "x_px": 630, "y_px": 470, "visibility": 0.9},
                    {"name": "left_hip", "x_norm": 0.01, "y_norm": 0.99, "x_px": 10, "y_px": 470, "visibility": 0.9},
                    {"name": "right_hip", "x_norm": 0.99, "y_norm": 0.99, "x_px": 630, "y_px": 470, "visibility": 0.9},
                ],
            }
        )
    _write_lm(lm, frames)
    with patch("app.services.quality_assessment._read_brightness_and_motion", return_value=(0.9, 0.9)):
        q = assess_quality(video, lm, "standing_posture")
    assert any("frame" in w or "framing" in w for w in q.warnings)
