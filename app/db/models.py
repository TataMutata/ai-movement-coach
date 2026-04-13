"""SQLAlchemy ORM models matching the MVP schema."""

from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    email: Mapped[str | None] = mapped_column(String(255), nullable=True, unique=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC)
    )

    sessions: Mapped[list["MovementSession"]] = relationship(back_populates="user")


class MovementSession(Base):
    """A single upload + analysis session."""

    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    movement_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    processing_status: Mapped[str] = mapped_column(
        String(32), default="pending"
    )  # pending, processing, needs_followup, pending_report, ready, failed
    mode: Mapped[str | None] = mapped_column(String(16), nullable=True)  # coach | research

    video_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    video_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    quality_summary: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    follow_up_questions: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), index=True
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: dt.datetime.now(dt.UTC),
        onupdate=lambda: dt.datetime.now(dt.UTC),
    )

    user: Mapped["User"] = relationship(back_populates="sessions")
    uploaded_video: Mapped["UploadedVideo | None"] = relationship(
        back_populates="session", uselist=False
    )
    landmarks: Mapped["ExtractedLandmarks | None"] = relationship(
        back_populates="session", uselist=False
    )
    computed_metrics: Mapped["ComputedMetrics | None"] = relationship(
        back_populates="session", uselist=False
    )
    follow_up_answers: Mapped[list["FollowUpAnswer"]] = relationship(back_populates="session")
    llm_reports: Mapped[list["LlmReport"]] = relationship(back_populates="session")
    intervention_notes: Mapped[list["InterventionNote"]] = relationship(back_populates="session")


class UploadedVideo(Base):
    __tablename__ = "uploaded_videos"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("sessions.id"), nullable=False, unique=True, index=True
    )
    storage_path: Mapped[str] = mapped_column(Text, nullable=False)
    original_filename: Mapped[str | None] = mapped_column(String(512), nullable=True)
    file_size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    mime_type: Mapped[str | None] = mapped_column(String(128), nullable=True)

    session: Mapped["MovementSession"] = relationship(back_populates="uploaded_video")


class ExtractedLandmarks(Base):
    """References frame-by-frame pose data (stored as JSON file on disk)."""

    __tablename__ = "extracted_landmarks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("sessions.id"), nullable=False, unique=True, index=True
    )
    json_path: Mapped[str] = mapped_column(Text, nullable=False)
    frame_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    frames_with_pose: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sample_preview_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    annotated_video_path: Mapped[str | None] = mapped_column(Text, nullable=True)

    session: Mapped["MovementSession"] = relationship(back_populates="landmarks")


class ComputedMetrics(Base):
    __tablename__ = "computed_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("sessions.id"), nullable=False, unique=True, index=True
    )
    metrics_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)

    session: Mapped["MovementSession"] = relationship(back_populates="computed_metrics")


class FollowUpAnswer(Base):
    """Stores one Q&A round; questions may be regenerated."""

    __tablename__ = "follow_up_answers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id"), nullable=False, index=True)
    questions_snapshot: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    answers: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC)
    )

    session: Mapped["MovementSession"] = relationship(back_populates="follow_up_answers")


class LlmReport(Base):
    __tablename__ = "llm_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id"), nullable=False, index=True)
    mode: Mapped[str] = mapped_column(String(16), nullable=False)
    report_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    raw_model_response: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC)
    )

    session: Mapped["MovementSession"] = relationship(back_populates="llm_reports")


class InterventionNote(Base):
    """User or clinician-style notes (lifts, orthotics, pain side, etc.)."""

    __tablename__ = "intervention_notes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id"), nullable=False, index=True)
    note_text: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC)
    )

    session: Mapped["MovementSession"] = relationship(back_populates="intervention_notes")
