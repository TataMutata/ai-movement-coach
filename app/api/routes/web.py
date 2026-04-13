"""Server-rendered HTML pages (Jinja2). API JSON routes stay under existing paths."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from starlette.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.routes.sessions import fetch_session_detail
from app.core.config import get_settings
from app.db.database import get_db
from app.db import models as m
from app.services.session_compare import compare_sessions

settings = get_settings()
templates = Jinja2Templates(directory=str(settings.base_dir / "app" / "templates"))

router = APIRouter(tags=["web"], include_in_schema=False)


def _list_sessions_for_user(db: Session, user_id: int) -> list[dict]:
    rows = db.scalars(
        select(m.MovementSession)
        .where(m.MovementSession.user_id == user_id)
        .order_by(m.MovementSession.created_at.desc())
    ).all()
    out: list[dict] = []
    for s in rows:
        q = s.quality_summary or {}
        out.append(
            {
                "id": s.id,
                "movement_type": s.movement_type,
                "processing_status": s.processing_status,
                "created_at": s.created_at.isoformat(),
                "overall_quality_score": q.get("overall_quality_score"),
            }
        )
    return out


@router.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"active": "home"},
    )


@router.get("/upload", response_class=HTMLResponse)
def upload_page(request: Request, user_id: int = 1) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="upload.html",
        context={"active": "upload", "default_user_id": user_id},
    )


@router.get("/results/{session_id}", response_class=HTMLResponse)
def session_results_page(
    request: Request,
    session_id: int,
    db: Session = Depends(get_db),
) -> HTMLResponse:
    detail = fetch_session_detail(session_id, db)
    if not detail:
        return templates.TemplateResponse(
            request=request,
            name="session.html",
            context={
                "active": "upload",
                "session": None,
                "quality": None,
                "followups": [],
                "show_followup": False,
            },
        )
    data = detail.model_dump(mode="json")
    quality = data.get("quality_summary") or {}
    followups = data.get("follow_up_questions") or []
    show = data.get("processing_status") == "needs_followup" and bool(followups)
    return templates.TemplateResponse(
        request=request,
        name="session.html",
        context={
            "active": "upload",
            "session": data,
            "quality": quality,
            "followups": followups,
            "show_followup": show,
        },
    )


@router.get("/progress", response_class=HTMLResponse)
def progress_page(
    request: Request,
    user_id: int = 1,
    db: Session = Depends(get_db),
) -> HTMLResponse:
    user = db.get(m.User, user_id)
    if not user:
        return templates.TemplateResponse(
            request=request,
            name="progress.html",
            context={
                "active": "progress",
                "user_id": user_id,
                "user_exists": False,
                "sessions": [],
                "compare": None,
            },
        )
    sessions = _list_sessions_for_user(db, user_id)
    compare = None
    if sessions:
        types = [s["movement_type"] for s in sessions]
        movement = "walking_gait" if "walking_gait" in types else types[0]
        compare = compare_sessions(db, user_id, movement)
    return templates.TemplateResponse(
        request=request,
        name="progress.html",
        context={
            "active": "progress",
            "user_id": user_id,
            "user_exists": True,
            "sessions": sessions,
            "compare": compare,
        },
    )
