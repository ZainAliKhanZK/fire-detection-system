"""Application settings loaded from environment variables and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load a local .env file if present (existing environment variables win).
load_dotenv(PROJECT_ROOT / ".env")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value is not None else default


def _env_int(name: str, default: int, minimum: int | None = None) -> int:
    raw = os.getenv(name)
    try:
        value = int(raw) if raw not in (None, "") else default
    except ValueError:
        value = default
    if minimum is not None:
        value = max(minimum, value)
    return value


def _env_float(name: str, default: float, minimum: float | None = None, maximum: float | None = None) -> float:
    raw = os.getenv(name)
    try:
        value = float(raw) if raw not in (None, "") else default
    except ValueError:
        value = default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


@dataclass(frozen=True)
class Settings:
    """All configurable values for the camera + Telegram application."""

    model_path: Path
    person_model_path: Path
    database_path: Path
    stove_zone_path: Path
    snapshot_dir: Path
    confidence_threshold: float
    person_confidence_threshold: float
    iou_threshold: float
    image_size: int
    person_image_size: int
    sample_every: int
    display_fps: float
    picture_interval: float
    torch_num_threads: int
    person_margin_px: float
    vote_window: int
    vote_min_hits: int
    grow_ratio: float
    flicker_min: float
    no_person_seconds: float
    webcam_index: int
    default_camera_source: str
    mobile_stream_url: str
    event_log_cooldown: float
    history_limit: int
    jpeg_quality: int
    camera_offline_seconds: float
    telegram_bot_token: str
    telegram_chat_id: str
    telegram_api_base: str
    telegram_cooldown_seconds: float
    critical_repeat_seconds: float
    telegram_retry_seconds: float
    telegram_poll_interval: float
    telegram_timeout: float


def get_settings() -> Settings:
    """Build settings from the current environment (safe to call repeatedly)."""
    source = _env_str("DEFAULT_CAMERA_SOURCE", "webcam").lower()
    if source not in {"webcam", "mobile", "recorded_video", "picture"}:
        source = "webcam"

    vote_window = _env_int("VOTE_WINDOW", 5, 1)
    vote_min_hits = min(_env_int("VOTE_MIN_HITS", 3, 1), vote_window)

    return Settings(
        model_path=_resolve_path(_env_str("MODEL_PATH", "models/fire_smoke_yolov8n.pt")),
        person_model_path=_resolve_path(_env_str("PERSON_MODEL_PATH", "models/yolov8n.pt")),
        database_path=_resolve_path(_env_str("DATABASE_PATH", "data/detection_history.db")),
        stove_zone_path=_resolve_path(_env_str("STOVE_ZONE_PATH", "data/stove_zone.json")),
        snapshot_dir=_resolve_path(_env_str("SNAPSHOT_DIR", "data/snapshots")),
        confidence_threshold=_env_float("CONFIDENCE_THRESHOLD", 0.35, 0.01, 0.99),
        person_confidence_threshold=_env_float("PERSON_CONFIDENCE_THRESHOLD", 0.40, 0.01, 0.99),
        iou_threshold=_env_float("IOU_THRESHOLD", 0.45, 0.05, 0.95),
        image_size=_env_int("IMAGE_SIZE", 416, 160),
        person_image_size=_env_int("PERSON_IMAGE_SIZE", 320, 160),
        sample_every=_env_int("SAMPLE_EVERY", 5, 1),
        display_fps=_env_float("DISPLAY_FPS", 8.0, 0.5, 30.0),
        picture_interval=_env_float("PICTURE_INTERVAL", 5.0, 0.5, 3600.0),
        torch_num_threads=_env_int("TORCH_NUM_THREADS", 0, 0),
        person_margin_px=_env_float("PERSON_MARGIN_PX", 60.0, 0.0),
        vote_window=vote_window,
        vote_min_hits=vote_min_hits,
        grow_ratio=_env_float("GROW_RATIO", 1.3, 1.01),
        flicker_min=_env_float("FLICKER_MIN", 0.05, 0.0),
        no_person_seconds=_env_float("NO_PERSON_SECONDS", 180.0, 0.0),
        webcam_index=_env_int("WEBCAM_INDEX", 0, 0),
        default_camera_source=source,
        mobile_stream_url=_env_str("MOBILE_STREAM_URL", ""),
        event_log_cooldown=_env_float("EVENT_LOG_COOLDOWN_SECONDS", 5.0, 0.0, 3600.0),
        history_limit=_env_int("HISTORY_LIMIT", 100, 1),
        jpeg_quality=_env_int("JPEG_QUALITY", 85, 1),
        camera_offline_seconds=_env_float("CAMERA_OFFLINE_SECONDS", 10.0, 1.0),
        telegram_bot_token=_env_str("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=_env_str("TELEGRAM_CHAT_ID", ""),
        telegram_api_base=_env_str("TELEGRAM_API_BASE", "https://api.telegram.org"),
        telegram_cooldown_seconds=_env_float("TELEGRAM_COOLDOWN_SECONDS", 60.0, 0.0),
        critical_repeat_seconds=_env_float("CRITICAL_REPEAT_SECONDS", 30.0, 1.0),
        telegram_retry_seconds=_env_float("TELEGRAM_RETRY_SECONDS", 10.0, 1.0),
        telegram_poll_interval=_env_float("TELEGRAM_POLL_INTERVAL", 1.0, 0.2),
        telegram_timeout=_env_float("TELEGRAM_TIMEOUT", 10.0, 1.0),
    )
