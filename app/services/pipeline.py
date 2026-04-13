"""End-to-end processing pipeline for a session."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db import models as m
from app.models.schemas import AppMode
from app.services import feature_engineering, quality_assessment
from app.services.followup_questions import build_followup_questions
from app.services.llm_feedback import generate_feedback
from app.services.pose_extraction import extract_pose_from_video
from app.services.session_compare import compare_sessions, format_prior_comparison_for_llm

logger = logging.getLogger(__name__)


def run_pose_and_metrics(db: Session, session_id: int) -> m.MovementSession:
    """Extract pose, compute metrics, assess quality; set status for follow-up or report generation."""
    settings = get_settings()
    sess = db.get(m.MovementSession, session_id)
    if not sess:
        raise ValueError("Session not found")
    uv = db.scalar(select(m.UploadedVideo).where(m.UploadedVideo.session_id == session_id))
    if not uv:
        raise ValueError("Uploaded video missing")

    video_path = Path(uv.storage_path)
    out_dir = settings.outputs_dir / f"session_{session_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    landmarks_path = out_dir / "landmarks.json"

    sess.processing_status = "processing"
    db.commit()

    try:
        pose_res = extract_pose_from_video(
            video_path,
            landmarks_path,
            settings.outputs_dir,
            session_id,
        )
        existing_lm = db.scalar(
            select(m.ExtractedLandmarks).where(m.ExtractedLandmarks.session_id == session_id)
        )
        lm_row = existing_lm or m.ExtractedLandmarks(session_id=session_id)
        lm_row.json_path = str(pose_res.json_path)
        lm_row.frame_count = pose_res.frame_count
        lm_row.frames_with_pose = pose_res.frames_with_pose
        lm_row.sample_preview_path = str(pose_res.preview_path) if pose_res.preview_path else None
        lm_row.annotated_video_path = (
            str(pose_res.annotated_video_path) if pose_res.annotated_video_path else None
        )
        db.add(lm_row)

        metrics = feature_engineering.compute_metrics_for_movement(
            pose_res.json_path,
            sess.movement_type,
        )
        existing_cm = db.scalar(
            select(m.ComputedMetrics).where(m.ComputedMetrics.session_id == session_id)
        )
        cm_row = existing_cm or m.ComputedMetrics(session_id=session_id)
        cm_row.metrics_json = metrics
        db.add(cm_row)

        qa = quality_assessment.assess_quality(video_path, pose_res.json_path, sess.movement_type)
        quality_dict = qa.model_dump()
        if getattr(pose_res, "degraded", False) and pose_res.degraded_reason:
            w = list(quality_dict.get("warnings") or [])
            w.append("pose_extraction_degraded_mediapipe_unavailable")
            quality_dict["warnings"] = sorted(set(w))
            quality_dict["pose_extraction_degraded_reason"] = pose_res.degraded_reason[:500]
        followups = build_followup_questions(sess.movement_type, quality_dict)

        sess.quality_summary = quality_dict
        sess.follow_up_questions = [q.model_dump() for q in followups]

        if followups:
            sess.processing_status = "needs_followup"
        else:
            sess.processing_status = "pending_report"

        db.commit()
        db.refresh(sess)
        return sess
    except Exception as e:  # noqa: BLE001
        logger.exception("Processing failed")
        sess.processing_status = "failed"
        sess.error_message = str(e)
        db.commit()
        db.refresh(sess)
        return sess


def finalize_with_llm(
    db: Session,
    session_id: int,
    mode: AppMode,
    followup_answers: dict[str, str] | None = None,
) -> m.LlmReport:
    """Generate LLM report and persist."""
    sess = db.get(m.MovementSession, session_id)
    if not sess:
        raise ValueError("Session not found")
    cm = db.scalar(select(m.ComputedMetrics).where(m.ComputedMetrics.session_id == session_id))
    if not cm:
        raise ValueError("Computed metrics missing; run processing first")

    prior = None
    try:
        comp = compare_sessions(db, sess.user_id, sess.movement_type)
        if len(comp.get("series") or []) > 1:
            prior = format_prior_comparison_for_llm(comp)
    except Exception as e:  # noqa: BLE001
        logger.warning("Comparison failed: %s", e)

    notes = None
    note_rows = db.scalars(
        select(m.InterventionNote).where(m.InterventionNote.session_id == session_id)
    ).all()
    if note_rows:
        notes = " ".join(n.note_text for n in note_rows)

    report_json, raw = generate_feedback(
        sess.movement_type,
        mode,
        cm.metrics_json,
        sess.quality_summary or {},
        user_notes=notes,
        prior_comparison=prior,
        followup_answers=followup_answers,
    )

    lr = m.LlmReport(
        session_id=session_id,
        mode=mode.value,
        report_json=report_json,
        raw_model_response=raw[:200000],
    )
    db.add(lr)
    sess.mode = mode.value
    sess.processing_status = "ready"
    db.commit()
    db.refresh(lr)
    return lr

