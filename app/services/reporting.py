"""Progress reporting and trend narration for charts (server-side)."""

from __future__ import annotations

from typing import Any

from app.services.session_compare import compare_sessions
from sqlalchemy.orm import Session


def build_progress_report(db: Session, user_id: int, movement_type: str | None) -> dict[str, Any]:
    from app.db import models as m
    from sqlalchemy import select

    if movement_type:
        comp = compare_sessions(db, user_id, movement_type)
        caveats = _caveats_from_series(comp.get("series") or [])
        return {
            "user_id": user_id,
            "movement_type": movement_type,
            "narrative": comp.get("narrative", ""),
            "series": comp.get("series") or [],
            "caveats": caveats,
            "comparison": comp,
        }

    stmt = select(m.MovementSession.movement_type).where(
        m.MovementSession.user_id == user_id,
        m.MovementSession.processing_status == "ready",
    )
    types = list({t for t in db.scalars(stmt)})
    reports = []
    for mt in types:
        comp = compare_sessions(db, user_id, mt)
        reports.append(
            {
                "movement_type": mt,
                "session_count": len(comp.get("series") or []),
                "narrative": comp.get("narrative"),
            }
        )
    return {
        "user_id": user_id,
        "movement_type": None,
        "narrative": "Overview of all movement types with at least one completed session.",
        "per_movement": reports,
        "caveats": [
            "Trends assume similar capture conditions; inconsistent views weaken comparisons.",
        ],
    }


def _caveats_from_series(series: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    warns = [set(s.get("warnings") or []) for s in series]
    if any("shaky_video" in w for w in warns):
        out.append("Some sessions had shaky video; metric noise may dominate small changes.")
    if any("possible_view_mismatch_for_gait" in w for w in warns):
        out.append("Possible camera-view inconsistency reduces gait comparability.")
    if len(series) < 2:
        out.append("Need at least two sessions for meaningful trend visualization.")
    return out

