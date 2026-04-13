"""Compare sessions for the same user and movement type."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import models as m


KEY_METRIC_NAMES = [
    "gait_left_right_cadence_symmetry_proxy",
    "gait_trunk_lean_proxy_deg",
    "gait_pelvis_vertical_asymmetry_proxy_px",
    "squat_depth_proxy_px",
    "squat_trunk_inclination_proxy_deg",
    "balance_sway_proxy_px",
    "posture_trunk_lean_proxy_deg",
    "posture_pelvic_tilt_proxy_px",
    "visible_frame_fraction",
    "motion_smoothness_proxy",
]


def _extract_scalar_metrics(metrics_blob: dict[str, Any] | None) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    if not metrics_blob:
        return out
    for section in ("general", "specific"):
        block = metrics_blob.get(section) or {}
        for k, v in block.items():
            if isinstance(v, dict) and "value" in v:
                try:
                    val = v["value"]
                    if isinstance(val, (int, float)):
                        out[k] = float(val)
                    else:
                        out[k] = None
                except Exception:  # noqa: BLE001
                    out[k] = None
    return out


def compare_sessions(
    db: Session,
    user_id: int,
    movement_type: str,
) -> dict[str, Any]:
    stmt = (
        select(m.MovementSession)
        .where(
            m.MovementSession.user_id == user_id,
            m.MovementSession.movement_type == movement_type,
            m.MovementSession.processing_status == "ready",
        )
        .order_by(m.MovementSession.created_at.asc())
    )
    sessions = list(db.scalars(stmt))
    series: list[dict[str, Any]] = []
    for s in sessions:
        cm = db.scalar(
            select(m.ComputedMetrics).where(m.ComputedMetrics.session_id == s.id)
        )
        blob = cm.metrics_json if cm else None
        scalars = _extract_scalar_metrics(blob)
        q = s.quality_summary or {}
        series.append(
            {
                "session_id": s.id,
                "created_at": s.created_at.isoformat(),
                "overall_quality_score": q.get("overall_quality_score"),
                "metrics": scalars,
                "warnings": q.get("warnings") or [],
            }
        )

    deltas: list[str] = []
    if len(series) >= 2:
        first = series[0]["metrics"]
        last = series[-1]["metrics"]
        for name in KEY_METRIC_NAMES:
            if name in first and name in last and first[name] is not None and last[name] is not None:
                try:
                    d = float(last[name]) - float(first[name])  # type: ignore
                    deltas.append(f"{name}: change from first to latest ≈ {d:.4f} (unit per metric table)")
                except Exception:  # noqa: BLE001
                    continue

    narrative = (
        f"Found {len(series)} analyzed session(s) for movement '{movement_type}'. "
        "Comparisons are limited when camera angle, distance, or clothing change between sessions."
    )

    return {
        "user_id": user_id,
        "movement_type": movement_type,
        "series": series,
        "delta_summary_lines": deltas,
        "narrative": narrative,
    }


def format_prior_comparison_for_llm(comp: dict[str, Any]) -> str:
    return json.dumps(comp, indent=0)[:12000]
