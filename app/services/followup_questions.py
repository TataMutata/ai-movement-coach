"""Generate contextual follow-up questions before final LLM feedback."""

from __future__ import annotations

from typing import Any

from app.models.schemas import FollowUpQuestion, MovementType


def build_followup_questions(
    movement_type: str,
    quality: dict[str, Any],
) -> list[FollowUpQuestion]:
    """Return relevant follow-ups when quality is weak or context is ambiguous."""
    flags = set(quality.get("failure_flags") or [])
    warns = set(quality.get("warnings") or [])
    combined = flags | warns
    proceed = bool(quality.get("whether_analysis_should_proceed", True))
    overall = float(quality.get("overall_quality_score") or 0.0)

    qs: list[FollowUpQuestion] = []

    def q(qid: str, text: str) -> None:
        qs.append(FollowUpQuestion(id=qid, text=text))

    weak = (not proceed) or overall < 0.55 or bool(combined)

    if not proceed or any(
        x in combined for x in ("poor_lighting", "framing_issues", "shaky_video", "too_few_usable_frames")
    ):
        q(
            "redo_video",
            "Would you be able to re-record with more stable framing, brighter lighting, and your full body visible?",
        )

    try:
        mt = MovementType(movement_type)
    except ValueError:
        mt = MovementType.other

    if weak:
        q("pain", "Were you experiencing any pain or discomfort during this recording?")
        q("devices", "Were you using any brace, lift, orthotic, or support during this recording?")

    if weak or mt == MovementType.walking_gait:
        if mt == MovementType.walking_gait:
            q("pace", "Was this your typical everyday walking pace?")
            q("side_concern", "Do you notice any side feeling weaker or less stable than the other?")
    elif mt == MovementType.squat:
        q("effort", "Was this closer to a warm-up effort or a heavier training effort?")
        q("depth_intent", "Were you aiming for full depth or a partial range on purpose?")
    elif mt == MovementType.lunge:
        q("lead_leg", "Which leg was leading in the video (if applicable)?")
    elif mt == MovementType.single_leg_balance:
        q("support", "Did you use any fingertip support or touch a wall briefly?")
    elif mt == MovementType.standing_posture:
        q("fatigue", "Had you been standing for a long time before recording?")

    if "possible_view_mismatch_for_gait" in combined:
        q("camera_angle", "What camera angle did you use (side/sagittal vs front vs diagonal)?")

    return qs[:7]
