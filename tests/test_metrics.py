"""Metric calculation tests using synthetic landmark payloads."""

import json
from pathlib import Path

import pytest

from app.services import feature_engineering as fe


def _minimal_frames(n: int = 30) -> list[dict]:
    frames = []
    for i in range(n):
        y = 100 + 10 * (i % 5)
        frames.append(
            {
                "frame_index": i,
                "t_sec": i / 30.0,
                "landmarks": [
                    {"name": "nose", "x_px": 320, "y_px": 80, "visibility": 0.9},
                    {"name": "left_shoulder", "x_px": 300, "y_px": 120, "visibility": 0.9},
                    {"name": "right_shoulder", "x_px": 340, "y_px": 120, "visibility": 0.9},
                    {"name": "left_hip", "x_px": 305, "y_px": 200 + i * 0.1, "visibility": 0.85},
                    {"name": "right_hip", "x_px": 335, "y_px": 200 + i * 0.1, "visibility": 0.85},
                    {"name": "left_knee", "x_px": 310, "y_px": 280, "visibility": 0.8},
                    {"name": "right_knee", "x_px": 330, "y_px": 280, "visibility": 0.8},
                    {"name": "left_ankle", "x_px": 312, "y_px": 360 + (i % 3), "visibility": 0.75},
                    {"name": "right_ankle", "x_px": 328, "y_px": 360 + (i % 4), "visibility": 0.75},
                    {"name": "left_heel", "x_px": 312, "y_px": 370, "visibility": 0.7},
                    {"name": "right_heel", "x_px": 328, "y_px": 370, "visibility": 0.7},
                    {"name": "left_foot_index", "x_px": 314, "y_px": 375, "visibility": 0.7},
                    {"name": "right_foot_index", "x_px": 326, "y_px": 375, "visibility": 0.7},
                ],
            }
        )
    return frames


def test_general_metrics(tmp_path: Path):
    p = tmp_path / "lm.json"
    payload = {"fps": 30.0, "video_width": 640, "video_height": 480, "frames": _minimal_frames(40)}
    p.write_text(json.dumps(payload), encoding="utf-8")
    g = fe.compute_general_metrics(fe.load_frames(p))
    assert "visible_frame_fraction" in g
    assert g["visible_frame_fraction"].value == 1.0


def test_walking_gait_metrics(tmp_path: Path):
    p = tmp_path / "lm.json"
    payload = {"fps": 30.0, "video_width": 640, "video_height": 480, "frames": _minimal_frames(50)}
    p.write_text(json.dumps(payload), encoding="utf-8")
    out = fe.compute_metrics_for_movement(p, "walking_gait")
    assert "gait_cadence_proxy_steps_per_min" in out["specific"]


def test_standing_posture_metrics(tmp_path: Path):
    p = tmp_path / "lm.json"
    payload = {"fps": 30.0, "video_width": 640, "video_height": 480, "frames": _minimal_frames(20)}
    p.write_text(json.dumps(payload), encoding="utf-8")
    out = fe.compute_metrics_for_movement(p, "standing_posture")
    assert "posture_trunk_lean_proxy_deg" in out["specific"]
