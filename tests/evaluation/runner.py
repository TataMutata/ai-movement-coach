#!/usr/bin/env python3
"""
Offline evaluation harness: load mocked metric payloads and ensure they parse.

Real video cases are environment-specific; use short clips locally and compare
`computed_metrics` JSON against these shapes for regression spotting.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.models.schemas import CoachModeReport, ResearchModeReport  # noqa: E402


def main() -> int:
    fixtures = Path(__file__).parent / "fixtures"
    for name in ("metrics_walking_high.json", "metrics_squat_front.json", "metrics_posture.json"):
        p = fixtures / name
        if not p.exists():
            print("skip missing", p)
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        assert "general" in data and "specific" in data
        print("ok", name, "keys", len(data["general"]), len(data["specific"]))

    # Schema smoke tests
    CoachModeReport.model_validate(
        {
            "summary": "s",
            "likely_movement_observations": [],
            "top_coaching_cues": ["a", "b", "c"],
            "what_to_monitor_next_session": [],
            "uncertainty_notes": [],
            "when_to_seek_professional_help_general": [],
        }
    )
    ResearchModeReport.model_validate(
        {
            "session_summary": "s",
            "metric_interpretation": [],
            "left_right_asymmetry_notes": [],
            "quality_limitations": [],
            "comparison_to_prior_sessions": [],
            "suggested_next_data_to_collect": [],
        }
    )
    print("evaluation runner: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
