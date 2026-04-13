"""Session comparison and progress endpoints."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db import models as m
from app.services.reporting import build_progress_report
from app.services.session_compare import compare_sessions

router = APIRouter(tags=["compare"])


@router.get("/compare/{user_id}/{movement_type}")
def compare(user_id: int, movement_type: str, db: Session = Depends(get_db)) -> dict:
    u = db.get(m.User, user_id)
    if not u:
        raise HTTPException(404, "User not found")
    return compare_sessions(db, user_id, movement_type)


@router.get("/report/{user_id}")
def progress_report(
    user_id: int,
    movement_type: str | None = None,
    db: Session = Depends(get_db),
) -> dict:
    u = db.get(m.User, user_id)
    if not u:
        raise HTTPException(404, "User not found")
    return build_progress_report(db, user_id, movement_type)
