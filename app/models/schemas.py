"""Pydantic schemas for API requests/responses and structured LLM outputs."""

from __future__ import annotations

import datetime as dt
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class MovementType(str, Enum):
    walking_gait = "walking_gait"
    squat = "squat"
    lunge = "lunge"
    single_leg_balance = "single_leg_balance"
    standing_posture = "standing_posture"
    other = "other"


class AppMode(str, Enum):
    coach = "coach"
    research = "research"


# --- Metric item (stored in metrics_json) ---


class MetricValue(BaseModel):
    name: str
    value: float | str | None
    unit: str = Field(description="Unit or 'unitless' / 'score' / 'normalized'")
    description: str
    limitations: str
    confidence: float | None = Field(None, ge=0.0, le=1.0)


# --- Quality ---


class QualityAssessment(BaseModel):
    overall_quality_score: float = Field(ge=0.0, le=1.0)
    framing_score: float = Field(ge=0.0, le=1.0)
    visibility_score: float = Field(ge=0.0, le=1.0)
    landmark_confidence_score: float = Field(ge=0.0, le=1.0)
    camera_stability_score: float = Field(ge=0.0, le=1.0)
    view_suitability_score: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)
    whether_analysis_should_proceed: bool
    failure_flags: list[str] = Field(default_factory=list)


# --- Follow-up ---


class FollowUpQuestion(BaseModel):
    id: str
    text: str
    input_type: str = "text"  # text | yes_no


# --- LLM structured outputs ---


class CoachModeReport(BaseModel):
    summary: str
    likely_movement_observations: list[str] = Field(default_factory=list)
    top_coaching_cues: list[str] = Field(default_factory=list)
    what_to_monitor_next_session: list[str] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    when_to_seek_professional_help_general: list[str] = Field(default_factory=list)


class ResearchModeReport(BaseModel):
    session_summary: str
    metric_interpretation: list[str] = Field(default_factory=list)
    left_right_asymmetry_notes: list[str] = Field(default_factory=list)
    quality_limitations: list[str] = Field(default_factory=list)
    comparison_to_prior_sessions: list[str] = Field(default_factory=list)
    suggested_next_data_to_collect: list[str] = Field(default_factory=list)


# --- API ---


class UserCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=255)
    email: str | None = None


class UserOut(BaseModel):
    id: int
    display_name: str
    email: str | None
    created_at: dt.datetime

    model_config = {"from_attributes": True}


class SessionCreate(BaseModel):
    user_id: int
    movement_type: MovementType
    mode: AppMode
    notes: str | None = None


class ProcessRequest(BaseModel):
    mode: AppMode | None = None


class FollowUpSubmit(BaseModel):
    answers: dict[str, str]


class SessionDetail(BaseModel):
    id: int
    user_id: int
    movement_type: str
    mode: str | None
    processing_status: str
    video_path: str | None
    video_metadata: dict[str, Any] | None
    quality_summary: dict[str, Any] | None
    follow_up_questions: list[dict[str, Any]] | None
    metrics: dict[str, Any] | None
    landmarks_path: str | None
    preview_image_path: str | None
    annotated_video_path: str | None
    llm_report: dict[str, Any] | None
    error_message: str | None
    created_at: dt.datetime

    model_config = {"from_attributes": True}


class CompareSeriesPoint(BaseModel):
    session_id: int
    created_at: dt.datetime
    movement_type: str
    overall_quality_score: float | None
    metrics_snapshot: dict[str, float | None]


class ProgressReportOut(BaseModel):
    user_id: int
    movement_type: str | None
    narrative: str
    series: list[CompareSeriesPoint]
    caveats: list[str]
