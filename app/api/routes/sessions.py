"""Upload, process, follow-up, and session retrieval."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.database import get_db
from app.db import models as m
from app.models.schemas import AppMode, FollowUpSubmit, SessionDetail
from app.services.pipeline import finalize_with_llm, run_pose_and_metrics

logger = logging.getLogger(__name__)

router = APIRouter(tags=["sessions"])


class GenerateReportBody(BaseModel):
    mode: AppMode = Field(description="Coach or research mode for LLM output")


def _public_media_url(abs_path: str | None) -> str | None:
    if not abs_path:
        return None
    return "/media/" + Path(abs_path).name


def _public_outputs_url(abs_path: str | None) -> str | None:
    """Map disk path under ``outputs_dir`` to URL path ``/outputs/...`` for StaticFiles."""
    if not abs_path:
        return None
    settings = get_settings()
    try:
        p = Path(abs_path).resolve()
        root = settings.outputs_dir.resolve()
        rel = p.relative_to(root)
    except (ValueError, OSError):
        return "/outputs/" + Path(abs_path).name
    return "/outputs/" + rel.as_posix()


def _session_to_detail(sess: m.MovementSession, db: Session) -> SessionDetail:
    lm = db.scalar(select(m.ExtractedLandmarks).where(m.ExtractedLandmarks.session_id == sess.id))
    cm = db.scalar(select(m.ComputedMetrics).where(m.ComputedMetrics.session_id == sess.id))
    last_report = db.scalar(
        select(m.LlmReport)
        .where(m.LlmReport.session_id == sess.id)
        .order_by(m.LlmReport.created_at.desc())
    )
    return SessionDetail(
        id=sess.id,
        user_id=sess.user_id,
        movement_type=sess.movement_type,
        mode=sess.mode,
        processing_status=sess.processing_status,
        video_path=_public_media_url(sess.video_path),
        video_metadata=sess.video_metadata,
        quality_summary=sess.quality_summary,
        follow_up_questions=sess.follow_up_questions,
        metrics=cm.metrics_json if cm else None,
        landmarks_path=lm.json_path if lm else None,
        preview_image_path=_public_outputs_url(lm.sample_preview_path) if lm else None,
        annotated_video_path=_public_outputs_url(lm.annotated_video_path) if lm else None,
        llm_report=last_report.report_json if last_report else None,
        error_message=sess.error_message,
        created_at=sess.created_at,
    )


@router.post("/upload", response_model=SessionDetail)
async def upload_session(
    user_id: int = Form(...),
    movement_type: str = Form(...),
    mode: str = Form("coach"),
    notes: str | None = Form(None),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> SessionDetail:
    settings = get_settings()
    settings.media_dir.mkdir(parents=True, exist_ok=True)

    if not file.filename:
        raise HTTPException(400, "Missing filename")
    ext = Path(file.filename).suffix.lower()
    if ext not in settings.allowed_video_extensions:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    content = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(400, f"File too large (max {settings.max_upload_mb} MB)")

    sess = m.MovementSession(
        user_id=user_id,
        movement_type=movement_type,
        mode=mode,
        processing_status="pending",
        video_metadata={},
    )
    db.add(sess)
    db.commit()
    db.refresh(sess)

    dest = settings.media_dir / f"session_{sess.id}{ext}"
    dest.write_bytes(content)

    cap = cv2.VideoCapture(str(dest))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        dur = fc / fps if fps else 0.0
        meta = {"fps": float(fps), "frame_count": fc, "width": w, "height": h, "duration_sec": float(dur)}
    finally:
        cap.release()

    sess.video_path = str(dest)
    sess.video_metadata = meta
    uv = m.UploadedVideo(
        session_id=sess.id,
        storage_path=str(dest),
        original_filename=file.filename,
        file_size_bytes=len(content),
        duration_sec=meta.get("duration_sec"),
        width=meta.get("width"),
        height=meta.get("height"),
        fps=meta.get("fps"),
        mime_type=file.content_type,
    )
    db.add(uv)
    if notes:
        db.add(m.InterventionNote(session_id=sess.id, note_text=notes, category="user_upload"))
    db.commit()
    db.refresh(sess)
    return _session_to_detail(sess, db)


def _process_job(session_id: int) -> None:
    from app.db.database import SessionLocal

    db = SessionLocal()
    try:
        run_pose_and_metrics(db, session_id)
    except Exception:  # noqa: BLE001
        logger.exception("Background process failed for session %s", session_id)
    finally:
        db.close()


@router.post("/process/{session_id}", response_model=SessionDetail)
def process_session(
    session_id: int,
    background_tasks: BackgroundTasks,
    sync: bool = True,
    db: Session = Depends(get_db),
) -> SessionDetail:
    """Run pose + metrics. Default ``sync=True`` for local MVP; set ``sync=false`` for background."""
    sess = db.get(m.MovementSession, session_id)
    if not sess:
        raise HTTPException(404, "Session not found")
    if sync:
        run_pose_and_metrics(db, session_id)
        db.refresh(sess)
        return _session_to_detail(sess, db)
    background_tasks.add_task(_process_job, session_id)
    sess.processing_status = "processing"
    db.commit()
    db.refresh(sess)
    return _session_to_detail(sess, db)


def fetch_session_detail(session_id: int, db: Session) -> SessionDetail | None:
    """Load session detail for API or server-rendered pages."""
    sess = db.get(m.MovementSession, session_id)
    if not sess:
        return None
    return _session_to_detail(sess, db)


@router.get("/session/{session_id}", response_model=SessionDetail)
def get_session(session_id: int, db: Session = Depends(get_db)) -> SessionDetail:
    detail = fetch_session_detail(session_id, db)
    if not detail:
        raise HTTPException(404, "Session not found")
    return detail


@router.post("/session/{session_id}/followup", response_model=SessionDetail)
def submit_followup(
    session_id: int,
    body: FollowUpSubmit,
    db: Session = Depends(get_db),
) -> SessionDetail:
    sess = db.get(m.MovementSession, session_id)
    if not sess:
        raise HTTPException(404, "Session not found")
    fa = m.FollowUpAnswer(
        session_id=session_id,
        questions_snapshot=sess.follow_up_questions or [],
        answers=body.answers,
    )
    db.add(fa)
    sess.processing_status = "pending_report"
    db.commit()
    db.refresh(sess)
    return _session_to_detail(sess, db)


@router.post("/session/{session_id}/generate", response_model=SessionDetail)
def generate_report_endpoint(
    session_id: int,
    body: GenerateReportBody,
    db: Session = Depends(get_db),
) -> SessionDetail:
    sess = db.get(m.MovementSession, session_id)
    if not sess:
        raise HTTPException(404, "Session not found")
    cm = db.scalar(select(m.ComputedMetrics).where(m.ComputedMetrics.session_id == session_id))
    if not cm:
        raise HTTPException(
            400,
            "Computed metrics missing. Processing may have failed — check session error_message and re-run POST /process/{id}?sync=true.",
        )
    last_answers = db.scalar(
        select(m.FollowUpAnswer)
        .where(m.FollowUpAnswer.session_id == session_id)
        .order_by(m.FollowUpAnswer.created_at.desc())
    )
    answers = last_answers.answers if last_answers else None
    try:
        finalize_with_llm(db, session_id, body.mode, followup_answers=answers)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    db.refresh(sess)
    return _session_to_detail(sess, db)


@router.delete("/session/{session_id}")
def delete_session(session_id: int, db: Session = Depends(get_db)) -> dict:
    sess = db.get(m.MovementSession, session_id)
    if not sess:
        raise HTTPException(404, "Session not found")
    db.delete(sess)
    db.commit()
    return {"ok": True}
