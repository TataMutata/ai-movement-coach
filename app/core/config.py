"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Movement Coach"
    app_env: str = "development"
    debug: bool = False

    # Paths (resolved relative to project root)
    base_dir: Path = Path(__file__).resolve().parent.parent.parent
    database_url: str = "sqlite:///./movement_coach.db"
    media_dir: Path | None = None
    outputs_dir: Path | None = None

    # Upload limits
    max_upload_mb: int = 100
    allowed_video_extensions: tuple[str, ...] = (".mp4", ".mov", ".webm", ".avi", ".mkv")

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    def model_post_init(self, __context: object) -> None:
        if self.media_dir is None:
            object.__setattr__(self, "media_dir", self.base_dir / "media")
        if self.outputs_dir is None:
            object.__setattr__(self, "outputs_dir", self.base_dir / "outputs")

    @property
    def sqlite_connect_args(self) -> dict:
        if self.database_url.startswith("sqlite"):
            return {"check_same_thread": False}
        return {}


@lru_cache
def get_settings() -> Settings:
    return Settings()
