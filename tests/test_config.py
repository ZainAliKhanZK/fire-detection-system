"""Tests for environment-driven settings."""

from __future__ import annotations

from src.config import get_settings

ENV_KEYS = (
    "DEFAULT_CAMERA_SOURCE",
    "WEBCAM_INDEX",
    "MOBILE_STREAM_URL",
    "MODEL_PATH",
    "PERSON_MODEL_PATH",
    "CONFIDENCE_THRESHOLD",
    "PERSON_CONFIDENCE_THRESHOLD",
    "IOU_THRESHOLD",
    "IMAGE_SIZE",
    "PERSON_IMAGE_SIZE",
    "SAMPLE_EVERY",
    "DISPLAY_FPS",
    "PICTURE_INTERVAL",
    "TORCH_NUM_THREADS",
    "VOTE_WINDOW",
    "VOTE_MIN_HITS",
    "GROW_RATIO",
    "FLICKER_MIN",
    "PERSON_MARGIN_PX",
    "NO_PERSON_SECONDS",
    "CAMERA_OFFLINE_SECONDS",
    "STOVE_ZONE_PATH",
    "SNAPSHOT_DIR",
    "DATABASE_PATH",
    "EVENT_LOG_COOLDOWN_SECONDS",
    "HISTORY_LIMIT",
    "JPEG_QUALITY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "TELEGRAM_API_BASE",
    "TELEGRAM_COOLDOWN_SECONDS",
    "CRITICAL_REPEAT_SECONDS",
    "TELEGRAM_RETRY_SECONDS",
    "TELEGRAM_POLL_INTERVAL",
    "TELEGRAM_TIMEOUT",
)


def _clear_settings_env(monkeypatch) -> None:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_default_settings_match_report_defaults(monkeypatch):
    _clear_settings_env(monkeypatch)
    settings = get_settings()

    assert settings.model_path.name == "fire_smoke_yolov8n.pt"
    assert settings.person_model_path.name == "yolov8n.pt"
    assert settings.database_path.as_posix().endswith("data/detection_history.db")
    assert settings.stove_zone_path.as_posix().endswith("data/stove_zone.json")
    assert settings.confidence_threshold == 0.35
    assert settings.person_confidence_threshold == 0.40
    # CPU-friendly defaults: live feed is decoupled; models use smaller inputs.
    assert settings.image_size == 416
    assert settings.person_image_size == 320
    assert settings.sample_every == 5
    assert settings.vote_window == 5 and settings.vote_min_hits == 3
    assert settings.grow_ratio == 1.3
    assert settings.no_person_seconds == 180.0
    assert settings.camera_offline_seconds == 10.0
    assert settings.telegram_bot_token == ""
    assert settings.telegram_chat_id == ""
    assert settings.telegram_api_base == "https://api.telegram.org"
    assert settings.telegram_cooldown_seconds == 60.0
    assert settings.critical_repeat_seconds == 30.0


def test_env_overrides_and_path_resolution(monkeypatch, tmp_path):
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "custom.db"))
    monkeypatch.setenv("STOVE_ZONE_PATH", "custom/zone.json")
    monkeypatch.setenv("SNAPSHOT_DIR", str(tmp_path / "snaps"))
    monkeypatch.setenv("DEFAULT_CAMERA_SOURCE", "MOBILE")
    monkeypatch.setenv("SAMPLE_EVERY", "3")
    monkeypatch.setenv("IMAGE_SIZE", "640")
    monkeypatch.setenv("PERSON_IMAGE_SIZE", "256")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "  token-123  ")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", " 999 ")
    monkeypatch.setenv("TELEGRAM_API_BASE", "http://127.0.0.1:9000")

    settings = get_settings()

    assert settings.database_path == tmp_path / "custom.db"
    assert settings.snapshot_dir == tmp_path / "snaps"
    assert settings.stove_zone_path.is_absolute()
    assert settings.stove_zone_path.as_posix().endswith("/custom/zone.json")
    assert settings.default_camera_source == "mobile"
    assert settings.sample_every == 3
    assert settings.image_size == 640
    assert settings.person_image_size == 256
    assert settings.telegram_bot_token == "token-123"
    assert settings.telegram_chat_id == "999"
    assert settings.telegram_api_base == "http://127.0.0.1:9000"


def test_invalid_and_out_of_range_values_are_safely_clamped(monkeypatch):
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "5")
    monkeypatch.setenv("PERSON_CONFIDENCE_THRESHOLD", "-1")
    monkeypatch.setenv("VOTE_WINDOW", "4")
    monkeypatch.setenv("VOTE_MIN_HITS", "99")
    monkeypatch.setenv("SAMPLE_EVERY", "0")
    monkeypatch.setenv("GROW_RATIO", "0.5")
    monkeypatch.setenv("DEFAULT_CAMERA_SOURCE", "satellite")
    monkeypatch.setenv("WEBCAM_INDEX", "not-a-number")
    monkeypatch.setenv("TELEGRAM_RETRY_SECONDS", "0")

    settings = get_settings()

    assert settings.confidence_threshold == 0.99
    assert settings.person_confidence_threshold == 0.01
    assert settings.vote_window == 4
    assert settings.vote_min_hits == 4  # cannot exceed the window
    assert settings.sample_every == 1
    assert settings.grow_ratio == 1.01
    assert settings.default_camera_source == "webcam"
    assert settings.webcam_index == 0
    assert settings.telegram_retry_seconds == 1.0
