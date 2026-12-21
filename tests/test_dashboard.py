"""Smoke tests that the Streamlit dashboard renders without a physical camera."""

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from src.database import DetectionDatabase
from src.detection import Detection
from src.reasoning import ReasoningEngine
from src.stream import StreamSnapshot
from src.utils import annotate_frame, encode_frame_jpeg
from src.zone import StoveZone, load_zone

APP_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def _run_app(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "ui_test.db"))
    monkeypatch.setenv("STOVE_ZONE_PATH", str(tmp_path / "stove_zone.json"))
    monkeypatch.setenv("SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    return AppTest.from_file(str(APP_PATH), default_timeout=20).run()


def test_dashboard_renders_when_idle(tmp_path, monkeypatch):
    at = _run_app(tmp_path, monkeypatch)

    assert not at.exception, [str(e) for e in at.exception]
    assert any("Fire & Smoke Detection" in title.value for title in at.title)
    assert any("System idle" in block.value for block in at.markdown)

    button_labels = [button.label for button in at.button]
    assert any("Start camera" in label for label in button_labels)
    assert any("Stop camera" in label for label in button_labels)

    # Stop is disabled while nothing is running; start is enabled.
    start_button = next(b for b in at.button if "Start camera" in b.label)
    stop_button = next(b for b in at.button if "Stop camera" in b.label)
    assert start_button.disabled is False
    assert stop_button.disabled is True

    # Camera-only build: zone controls and the Telegram "not configured" hint.
    assert any("Save zone" in label for label in button_labels)
    assert any("Clear zone" in label for label in button_labels)
    assert any(w.value.startswith("No stove zone set") for w in at.warning)
    assert any("Not configured" in block.value for block in at.markdown)


def test_dashboard_displays_logged_events_and_history(tmp_path, monkeypatch):
    db_path = tmp_path / "ui_test.db"
    db = DetectionDatabase(db_path)
    db.log_detection(
        "fire", 0.91, "Laptop Webcam", "Danger", timestamp="2026-01-01 12:00:00"
    )
    db.log_event(
        timestamp="2026-01-01 12:00:00",
        level="Danger",
        event_type="UnexpectedFire",
        zone="outside stove zone",
        detection_type="fire",
        confidence=0.91,
        reasons="Fire outside the stove zone (D1).",
        rules_fired="O2, E1, C2, D1",
        facts={"fire:outside": "Supported"},
        actions="T2 SaveSnapshot, SendTelegram, LogEvent",
        camera_source="Laptop Webcam",
        telegram_status="sent",
    )

    at = _run_app(tmp_path, monkeypatch)

    assert not at.exception, [str(e) for e in at.exception]
    frames = [frame.value for frame in at.dataframe]
    assert any("Rules fired" in df.columns and df.iloc[0]["Level"] == "Danger" for df in frames)
    assert any("Detection" in df.columns and df.iloc[0]["Detection"] == "Fire" for df in frames)
    assert any("1 logged accepted detection" in caption.value for caption in at.caption)
    # Metrics are rendered in the main container.
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["Total Detections"] == "1"


def test_dashboard_zone_inputs_save_normalised_zone(tmp_path, monkeypatch):
    at = _run_app(tmp_path, monkeypatch)

    inputs = {widget.key: widget for widget in at.number_input}
    inputs["zone_x1"].set_value(10.0)
    inputs["zone_y1"].set_value(20.0)
    inputs["zone_x2"].set_value(60.0)
    inputs["zone_y2"].set_value(90.0)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]

    next(b for b in at.button if "Save zone" in b.label).click()
    at.run()

    assert not at.exception, [str(e) for e in at.exception]
    zone_path = tmp_path / "stove_zone.json"
    assert zone_path.exists()
    assert load_zone(zone_path) == StoveZone(0.1, 0.2, 0.6, 0.9)
    assert not any(w.value.startswith("No stove zone set") for w in at.warning)


class _FakeLiveService:
    """Minimal stand-in for a running DetectionService (live UI branch)."""

    is_running = True

    def __init__(self, snapshot: StreamSnapshot):
        self.snapshot = snapshot

    def get_snapshot(self) -> StreamSnapshot:
        return self.snapshot

    def get_alert_status(self) -> dict:
        return {
            "configured": True,
            "enabled": True,
            "online": True,
            "pending_jobs": 0,
            "critical_repeating": False,
            "last_error": "",
        }

    def stop(self) -> None:
        pass


def _live_danger_snapshot() -> StreamSnapshot:
    engine = ReasoningEngine(zone=None)
    fire = None
    result = None
    for index in range(5):
        half = 28 if index % 2 == 0 else 38
        fire = Detection("fire", 0.9, (60 - half, 60 - half, 60 + half, 60 + half))
        result = engine.update(
            [fire], [], None, (120, 160, 3), now=float(index)
        )
    assert result is not None and result.level.value == "Danger"
    frame = np.full((120, 160, 3), 30, dtype=np.uint8)
    annotated = annotate_frame(frame, [fire], result.level, 8.0)
    return StreamSnapshot(
        running=True,
        camera_connected=True,
        camera_message="Connected",
        camera_label="Fake Camera",
        frame_jpeg=encode_frame_jpeg(annotated),
        detections=[fire],
        status=result,
        fps=15.0,
        inference_fps=7.0,
        frames_processed=30,
        ai_frames_processed=14,
        samples_processed=5,
        sample_every=1,
        updated_at="2026-01-01 12:00:00",
    )


def test_dashboard_renders_live_status_and_facts(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "ui_test.db"))
    monkeypatch.setenv("STOVE_ZONE_PATH", str(tmp_path / "stove_zone.json"))
    monkeypatch.setenv("SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "TESTTOKEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")

    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.session_state["service"] = _FakeLiveService(_live_danger_snapshot())
    at.run()

    assert not at.exception, [str(e) for e in at.exception]
    metrics = {metric.label: metric.value for metric in at.metric}
    assert metrics["System Status"] == "Danger"
    assert metrics["Fire"] == "Detected"
    assert metrics["Smoke"] == "Not detected"
    assert metrics["Peak Confidence"] == "90%"

    markdown = "\n".join(block.value for block in at.markdown)
    assert "Why this status" in markdown
    assert "D1" in markdown
    assert "Person near stove zone" in markdown
    assert "Live feed FPS:** 15.0" in markdown
    assert "AI inference FPS:** 7.0" in markdown
    assert "AI frames processed:** 14" in markdown

    # Sidebar controls are locked while the camera is running.
    start_button = next(b for b in at.button if "Start camera" in b.label)
    stop_button = next(b for b in at.button if "Stop camera" in b.label)
    assert start_button.disabled is True
    assert stop_button.disabled is False
    assert any("Configured" in block.value for block in at.markdown)
    assert any("Enabled" in block.value and "polling: yes" in block.value for block in at.markdown)

    facts_frames = [frame.value for frame in at.dataframe]
    assert any("Fact" in df.columns and "State" in df.columns for df in facts_frames)
