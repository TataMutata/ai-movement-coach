"""LLM feedback via OpenAI Responses API (with chat fallback) and guardrails."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from openai import OpenAI
from pydantic import ValidationError

from app.core.config import get_settings
from app.models.schemas import AppMode, CoachModeReport, ResearchModeReport

logger = logging.getLogger(__name__)

FORBIDDEN_PATTERNS = [
    r"\bdiagnos(e|is|ed|ing)\b",
    r"\bMRI\b",
    r"\btorn\b",
    r"\bfracture\b",
    r"\barthritis\b",
    r"\bguaranteed\b",
    r"\bdefinitely have\b",
    r"\byou have a condition\b",
    r"\bmedical treatment\b",
    r"\bwill heal\b",
]

SOFT_REPLACEMENTS = [
    (r"\bcertainly\b", "possibly"),
    (r"\bprove(s|d)?\b", "may suggest"),
]


def assemble_system_prompt(mode: AppMode) -> str:
    base = """You are a movement coaching assistant. You MUST:
- Use cautious language: "may," "appears," "from this camera angle," "limited by video quality."
- Never diagnose injury, disease, or medical conditions.
- Never claim certainty from a single short phone video.
- Only interpret metrics explicitly provided; do not invent hidden biomechanics.
- Encourage professional evaluation for concerning symptoms without naming diseases.
- Output valid JSON only matching the requested schema, no markdown fences.
"""
    if mode == AppMode.coach:
        base += """Schema (Coach Mode):
{
  "summary": string,
  "likely_movement_observations": string[],
  "top_coaching_cues": string[] (3-5 items),
  "what_to_monitor_next_session": string[],
  "uncertainty_notes": string[],
  "when_to_seek_professional_help_general": string[] (general education, not diagnosis)
}
"""
    else:
        base += """Schema (Research Mode):
{
  "session_summary": string,
  "metric_interpretation": string[],
  "left_right_asymmetry_notes": string[],
  "quality_limitations": string[],
  "comparison_to_prior_sessions": string[],
  "suggested_next_data_to_collect": string[]
}
"""
    return base


def assemble_user_payload(
    movement_type: str,
    mode: AppMode,
    metrics: dict[str, Any],
    quality: dict[str, Any],
    user_notes: str | None,
    prior_comparison: str | None,
    followup_answers: dict[str, str] | None,
) -> str:
    parts = [
        f"Movement type: {movement_type}",
        f"Mode: {mode.value}",
        "Computed metrics (JSON): " + json.dumps(metrics, ensure_ascii=False),
        "Quality assessment (JSON): " + json.dumps(quality, ensure_ascii=False),
    ]
    if user_notes:
        parts.append("User notes: " + user_notes)
    if followup_answers:
        parts.append("Follow-up answers (JSON): " + json.dumps(followup_answers, ensure_ascii=False))
    if prior_comparison:
        parts.append("Prior session comparison summary:\n" + prior_comparison)
    parts.append(
        "Remember: acknowledge limitations from camera angle, 2D projection, and tracking noise."
    )
    return "\n\n".join(parts)


def _guard_text(text: str) -> str:
    out = text
    for pat, repl in SOFT_REPLACEMENTS:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    for pat in FORBIDDEN_PATTERNS:
        if re.search(pat, out, flags=re.IGNORECASE):
            out = re.sub(pat, "[removed-unsafe-language]", out, flags=re.IGNORECASE)
    return out


def guard_coach_report(obj: CoachModeReport) -> CoachModeReport:
    data = obj.model_dump()
    for k, v in data.items():
        if isinstance(v, str):
            data[k] = _guard_text(v)
        elif isinstance(v, list):
            data[k] = [_guard_text(s) if isinstance(s, str) else s for s in v]
    return CoachModeReport.model_validate(data)


def guard_research_report(obj: ResearchModeReport) -> ResearchModeReport:
    data = obj.model_dump()
    for k, v in data.items():
        if isinstance(v, str):
            data[k] = _guard_text(v)
        elif isinstance(v, list):
            data[k] = [_guard_text(s) if isinstance(s, str) else s for s in v]
    return ResearchModeReport.model_validate(data)


def generate_feedback(
    movement_type: str,
    mode: AppMode,
    metrics: dict[str, Any],
    quality: dict[str, Any],
    user_notes: str | None = None,
    prior_comparison: str | None = None,
    followup_answers: dict[str, str] | None = None,
) -> tuple[dict[str, Any], str]:
    settings = get_settings()
    if not settings.openai_api_key:
        logger.warning("OPENAI_API_KEY missing; returning placeholder report.")
        return _placeholder_report(mode), "placeholder"

    client = OpenAI(api_key=settings.openai_api_key)
    system = assemble_system_prompt(mode)
    user = assemble_user_payload(
        movement_type, mode, metrics, quality, user_notes, prior_comparison, followup_answers
    )

    raw_text = _call_openai(client, settings.openai_model, system, user)

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        # attempt to extract JSON object
        m = re.search(r"\{[\s\S]*\}", raw_text)
        if not m:
            raise ValueError("LLM did not return JSON")
        parsed = json.loads(m.group(0))

    if mode == AppMode.coach:
        model = guard_coach_report(CoachModeReport.model_validate(parsed))
        return model.model_dump(), raw_text
    model = guard_research_report(ResearchModeReport.model_validate(parsed))
    return model.model_dump(), raw_text


def _call_openai(client: OpenAI, model: str, system: str, user: str) -> str:
    """Prefer Responses API; fall back to Chat Completions."""
    try:
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        # Unified output_text helper in SDK
        text = getattr(resp, "output_text", None)
        if text:
            return text
        # Some SDK versions nest output
        out = getattr(resp, "output", None)
        if out and len(out) > 0:
            parts = out[0].content if hasattr(out[0], "content") else None  # type: ignore
            if parts:
                return parts[0].text  # type: ignore
    except Exception as e:  # noqa: BLE001
        logger.info("Responses API path failed (%s); using chat completions.", e)

    resp2 = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object"},
    )
    return resp2.choices[0].message.content or "{}"


def _placeholder_report(mode: AppMode) -> dict[str, Any]:
    if mode == AppMode.coach:
        return CoachModeReport(
            summary="Automated coaching feedback is unavailable because no LLM API key is configured.",
            likely_movement_observations=[
                "The system could not generate AI commentary; metrics are still listed for your review."
            ],
            top_coaching_cues=[
                "Re-record with full body in frame, stable camera, and good lighting.",
                "Capture a consistent view across sessions for better comparisons.",
            ],
            what_to_monitor_next_session=["Whether tracking warnings decrease across uploads."],
            uncertainty_notes=["Without an LLM, no narrative interpretation is provided."],
            when_to_seek_professional_help_general=[
                "Seek qualified in-person help for pain, numbness, instability, or falls."
            ],
        ).model_dump()
    return ResearchModeReport(
        session_summary="Research-mode narrative is unavailable without LLM configuration.",
        metric_interpretation=["Review numeric metrics and quality warnings in the UI."],
        left_right_asymmetry_notes=["Asymmetry proxies are camera- and noise-sensitive."],
        quality_limitations=["See quality section for framing and tracking caveats."],
        comparison_to_prior_sessions=["Add an API key to enable automated longitudinal commentary."],
        suggested_next_data_to_collect=[
            "Consistent camera distance",
            "Same movement type and view",
            "Notes on footwear and supports",
        ],
    ).model_dump()


def validate_llm_json(mode: Literal["coach", "research"], data: dict[str, Any]) -> dict[str, Any]:
    try:
        if mode == "coach":
            return guard_coach_report(CoachModeReport.model_validate(data)).model_dump()
        return guard_research_report(ResearchModeReport.model_validate(data)).model_dump()
    except ValidationError as e:
        raise ValueError(str(e)) from e
