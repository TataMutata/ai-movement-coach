"""AI Movement Coach — FastAPI application entrypoint."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import compare, sessions, users, web
from app.core.config import get_settings
from app.db.database import init_db

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
settings = get_settings()

# Static mount for /outputs — must match the on-disk `outputs/` folder (run uvicorn from project root).
OUTPUTS_STATIC_DIR = os.path.abspath("outputs")


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.media_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs(OUTPUTS_STATIC_DIR, exist_ok=True)
    settings.outputs_dir.mkdir(parents=True, exist_ok=True)
    if Path(OUTPUTS_STATIC_DIR).resolve() != Path(settings.outputs_dir).resolve():
        logger.warning(
            "CWD outputs %s != settings.outputs_dir %s — run uvicorn from project root "
            "so /outputs matches files written by the pipeline.",
            OUTPUTS_STATIC_DIR,
            settings.outputs_dir,
        )
    init_db()
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(users.router)
app.include_router(sessions.router)
app.include_router(compare.router)
app.include_router(web.router)

app.mount(
    "/static",
    StaticFiles(directory=str(settings.base_dir / "app" / "static")),
    name="static",
)
app.mount(
    "/media",
    StaticFiles(directory=str(settings.media_dir)),
    name="media_files",
)
# Annotated video / previews: same `outputs/` folder as cwd-relative path (e.g. outputs/session_12_annotated.mp4)
app.mount(
    "/outputs",
    StaticFiles(directory=OUTPUTS_STATIC_DIR),
    name="outputs",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "app": settings.app_name}