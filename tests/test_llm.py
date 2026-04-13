"""LLM prompt assembly and JSON validation (no live API calls)."""

from app.models.schemas import AppMode, CoachModeReport, ResearchModeReport
from app.services.llm_feedback import (
    assemble_system_prompt,
    assemble_user_payload,
    guard_coach_report,
    validate_llm_json,
)


def test_prompts_contain_safety_language():
    s = assemble_system_prompt(AppMode.coach)
    assert "Never diagnose" in s or "never diagnose" in s.lower()
    u = assemble_user_payload(
        "squat",
        AppMode.coach,
        metrics={"general": {}},
        quality={"overall_quality_score": 0.5},
        user_notes=None,
        prior_comparison=None,
        followup_answers=None,
    )
    assert "squat" in u.lower()


def test_schema_validation_coach():
    raw = {
        "summary": "Test",
        "likely_movement_observations": ["a"],
        "top_coaching_cues": ["b", "c", "d"],
        "what_to_monitor_next_session": [],
        "uncertainty_notes": [],
        "when_to_seek_professional_help_general": ["persistent pain"],
    }
    v = validate_llm_json("coach", raw)
    assert v["summary"] == "Test"


def test_guardrail_strips_risky_language():
    rep = CoachModeReport(
        summary="We diagnose injury from this video.",
        likely_movement_observations=[],
        top_coaching_cues=[],
        what_to_monitor_next_session=[],
        uncertainty_notes=[],
        when_to_seek_professional_help_general=[],
    )
    g = guard_coach_report(rep)
    assert "diagnos" not in g.summary.lower() or "[removed" in g.summary
