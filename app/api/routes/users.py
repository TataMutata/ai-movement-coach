"""User profile endpoints."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db import models as m
from app.models.schemas import UserCreate, UserOut

router = APIRouter(prefix="/users", tags=["users"])


@router.post("", response_model=UserOut)
def create_user(payload: UserCreate, db: Session = Depends(get_db)) -> UserOut:
    u = m.User(display_name=payload.display_name, email=payload.email)
    db.add(u)
    db.commit()
    db.refresh(u)
    return UserOut.model_validate(u)


@router.get("/{user_id}", response_model=UserOut)
def get_user(user_id: int, db: Session = Depends(get_db)) -> UserOut:
    u = db.get(m.User, user_id)
    if not u:
        raise HTTPException(status_code=404, detail="User not found")
    return UserOut.model_validate(u)


@router.get("/{user_id}/sessions")
def list_sessions(user_id: int, db: Session = Depends(get_db)) -> list[dict]:
    u = db.get(m.User, user_id)
    if not u:
        raise HTTPException(404, "User not found")
    rows = db.scalars(
        select(m.MovementSession)
        .where(m.MovementSession.user_id == user_id)
        .order_by(m.MovementSession.created_at.desc())
    ).all()
    out = []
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
