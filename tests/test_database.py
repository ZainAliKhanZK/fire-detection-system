"""Tests for the SQLite detection history and alert-event store."""

import pytest

from src.database import DetectionDatabase


def test_log_and_read_history(tmp_path):
    db = DetectionDatabase(tmp_path / "history.db")
    assert db.count_detections() == 0
    assert db.get_history() == []

    first_id = db.log_detection(
        "fire", 0.91, "Laptop Webcam", "Danger", timestamp="2026-01-01 10:00:00"
    )
    second_id = db.log_detection(
        "smoke", 0.55, "Mobile Phone Camera", "Warning", timestamp="2026-01-01 10:00:05"
    )
    assert second_id > first_id
    assert db.count_detections() == 2
    assert db.count_by_type() == {"fire": 1, "smoke": 1}

    history = db.get_history(limit=10)
    assert len(history) == 2
    # Newest first
    assert history[0]["detection_type"] == "smoke"
    assert history[0]["confidence"] == pytest.approx(0.55)
    assert history[0]["camera_source"] == "Mobile Phone Camera"
    assert history[0]["status"] == "Warning"
    assert history[1]["detection_type"] == "fire"
    assert history[1]["timestamp"] == "2026-01-01 10:00:00"


def test_history_limit_and_clear(tmp_path):
    db = DetectionDatabase(tmp_path / "history.db")
    for i in range(5):
        db.log_detection("fire", 0.5 + i / 100, "Laptop Webcam", "Danger")

    assert len(db.get_history(limit=3)) == 3
    assert db.count_detections() == 5

    db.clear_history()
    assert db.count_detections() == 0
    assert db.get_history() == []


def test_invalid_detection_type_is_rejected(tmp_path):
    db = DetectionDatabase(tmp_path / "history.db")
    with pytest.raises(ValueError):
        db.log_detection("water", 0.9, "Laptop Webcam", "Normal")


# ------------------------------------------------------------------ events
def _event(db, **overrides):
    values = dict(
        timestamp="2026-01-01 12:00:00",
        level="Danger",
        event_type="UnexpectedFire",
        zone="outside stove zone",
        detection_type="fire",
        confidence=0.87,
        reasons="Fire outside the stove zone (D1).",
        rules_fired="O2, E1, C2, D1",
        facts={"fire:outside": "Supported", "grow_ratio": 1.3},
        actions="T2 SaveSnapshot",
        camera_source="Laptop Webcam",
    )
    values.update(overrides)
    return db.log_event(**values)


def test_events_are_stored_newest_first_with_defaults_and_json_facts(tmp_path):
    db = DetectionDatabase(tmp_path / "history.db")
    assert db.count_events() == 0 and db.get_events() == []

    first = _event(db, timestamp="2026-01-01 12:00:00")
    second = _event(db, level="Normal", timestamp="2026-01-01 12:00:05", rules_fired="")
    assert second > first
    assert db.count_events() == 2

    events = db.get_events(limit=10)
    assert [e["id"] for e in events] == [second, first]
    assert len(db.get_events(limit=1)) == 1

    stored = db.get_event(first)
    assert stored["level"] == "Danger"
    assert stored["rules_fired"] == "O2, E1, C2, D1"
    assert stored["snapshot_path"] == "" and stored["reply"] == ""
    assert stored["telegram_message_id"] is None
    import json

    assert json.loads(stored["facts"])["fire:outside"] == "Supported"


def test_event_update_helpers(tmp_path):
    db = DetectionDatabase(tmp_path / "history.db")
    event_id = _event(db)

    db.update_event_snapshot(event_id, "data/snapshots/alert_1.jpg")
    db.update_event_telegram(event_id, "retrying")
    assert db.get_event(event_id)["telegram_status"] == "retrying"
    assert db.get_event(event_id)["telegram_message_id"] is None

    db.update_event_telegram(event_id, "sent", 42)
    db.update_event_actions(event_id, "T2; sent")
    stored = db.get_event(event_id)
    assert stored["telegram_status"] == "sent"
    assert stored["telegram_message_id"] == 42
    assert stored["snapshot_path"] == "data/snapshots/alert_1.jpg"
    assert stored["actions"] == "T2; sent"

    assert db.get_event(99999) is None


def test_record_event_reply_validates_and_reports_missing_event(tmp_path):
    db = DetectionDatabase(tmp_path / "history.db")
    event_id = _event(db)

    assert db.record_event_reply(event_id, "Confirm", "2026-01-01 12:01:00") is True
    stored = db.get_event(event_id)
    assert stored["reply"] == "Confirm"
    assert stored["replied_at"] == "2026-01-01 12:01:00"

    assert db.record_event_reply(99999, "False alarm") is False
    with pytest.raises(ValueError):
        db.record_event_reply(event_id, "Maybe")

    db.clear_events()
    assert db.count_events() == 0
