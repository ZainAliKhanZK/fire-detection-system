"""Tests for the action/alert rules T1-T8 using a fake Telegram client."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from src.alerts import (
    AlertConfig,
    AlertManager,
    build_alert_caption,
    parse_callback_data,
)
from src.database import DetectionDatabase
from src.detection import Detection
from src.reasoning import ReasoningEngine, RuleConfig
from src.status import SystemStatus
from src.telegram_bot import TelegramError
from src.zone import StoveZone

WIDTH, HEIGHT = 640, 480
FRAME_SHAPE = (HEIGHT, WIDTH, 3)
FRAME = np.full((120, 160, 3), 40, dtype=np.uint8)
ZONE = StoveZone(0.25, 0.25, 0.75, 0.75)
INSIDE = (320, 240)


# ----------------------------------------------------------- result factories
def _fire(center, half):
    x, y = center
    return Detection("fire", 0.9, (x - half, y - half, x + half, y + half))


def _smoke():
    return Detection("smoke", 0.75, (10, 10, 40, 40))


def _normal_result():
    engine = ReasoningEngine(zone=None)
    result = None
    for index in range(3):
        result = engine.update([], [], None, FRAME_SHAPE, now=index)
    assert result.alert_level is None and result.level is SystemStatus.NORMAL
    return result


def _warning_smoke_result():
    engine = ReasoningEngine(zone=None)
    result = None
    for index in range(3):
        result = engine.update([], [_smoke()], None, FRAME_SHAPE, now=index)
    assert result.alert_level is SystemStatus.WARNING
    return result


def _danger_outside_result():
    engine = ReasoningEngine(zone=None)
    result = None
    for index in range(5):
        half = 28 if index % 2 == 0 else 38
        result = engine.update(
            [_fire((60, 60), half)], [], None, FRAME_SHAPE, now=index
        )
    assert result.alert_level is SystemStatus.DANGER
    return result


def _critical_result():
    engine = ReasoningEngine(zone=None)
    result = None
    for index in range(5):
        half = 28 if index % 2 == 0 else 38
        result = engine.update(
            [_fire((60, 60), half)], [_smoke()], None, FRAME_SHAPE, now=index
        )
    assert result.alert_level is SystemStatus.CRITICAL
    return result


def _stove_warning_then_growing_danger():
    engine = ReasoningEngine(
        config=RuleConfig(no_person_seconds=0.0), zone=ZONE
    )
    warning = None
    for index in range(3):
        half = 28 if index % 2 == 0 else 38
        warning = engine.update(
            [_fire(INSIDE, half)], [], [], FRAME_SHAPE, now=float(index)
        )
    assert warning.alert_level is SystemStatus.WARNING
    assert warning.primary_zone == "stove"

    danger = None
    for index, half in enumerate([20, 28, 36, 44, 52]):
        danger = engine.update(
            [_fire(INSIDE, half)], [], [], FRAME_SHAPE, now=10.0 + index
        )
    assert danger.alert_level is SystemStatus.DANGER
    assert danger.primary_zone == "stove"
    return warning, danger


# --------------------------------------------------------------- fake client
class FakeTelegramClient:
    def __init__(self, chat_id: str = "12345") -> None:
        self.chat_id = chat_id
        self.is_configured = True
        self._lock = threading.RLock()
        self._next_message_id = 100
        self.photo_calls: list[dict] = []
        self.message_calls: list[dict] = []
        self.answered: list[tuple[str, str]] = []
        self.edits: list[tuple[str, int]] = []
        self.updates: list[dict] = []
        self.fail_next_photos = 0

    def send_photo(self, photo_path, caption, reply_markup=None):
        with self._lock:
            if self.fail_next_photos > 0:
                self.fail_next_photos -= 1
                raise TelegramError("simulated Telegram outage")
            self._next_message_id += 1
            self.photo_calls.append(
                {
                    "photo_path": str(photo_path),
                    "caption": caption,
                    "reply_markup": reply_markup,
                    "message_id": self._next_message_id,
                }
            )
            return {"message_id": self._next_message_id}

    def send_message(self, text, reply_markup=None):
        with self._lock:
            self._next_message_id += 1
            self.message_calls.append(
                {
                    "text": text,
                    "reply_markup": reply_markup,
                    "message_id": self._next_message_id,
                }
            )
            return {"message_id": self._next_message_id}

    def get_updates(self, offset=None, timeout=0):
        with self._lock:
            if offset is None:
                return list(self.updates)
            return [u for u in self.updates if u["update_id"] >= offset]

    def answer_callback_query(self, callback_query_id, text=""):
        with self._lock:
            self.answered.append((callback_query_id, text))

    def edit_message_reply_markup(self, chat_id, message_id):
        with self._lock:
            self.edits.append((str(chat_id), int(message_id)))

    def add_update(self, update: dict) -> None:
        with self._lock:
            self.updates.append(update)

    def photo_count(self) -> int:
        with self._lock:
            return len(self.photo_calls)

    def message_count(self) -> int:
        with self._lock:
            return len(self.message_calls)


def _wait_for(predicate, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


# --------------------------------------------------------------------- tests
def test_alert_config_validates_timing_values():
    with pytest.raises(ValueError):
        AlertConfig(cooldown_seconds=-1.0)
    with pytest.raises(ValueError):
        AlertConfig(critical_repeat_seconds=0.0)
    with pytest.raises(ValueError):
        AlertConfig(retry_seconds=0.0)
    with pytest.raises(ValueError):
        AlertConfig(poll_interval=0.0)
    assert AlertConfig().cooldown_seconds == 60.0


def test_parse_callback_data_and_caption():
    assert parse_callback_data("c:12:ok") == (12, "Confirm")
    assert parse_callback_data("c:12:fa") == (12, "False alarm")
    assert parse_callback_data("c:12:maybe") is None
    assert parse_callback_data("x:12:ok") is None
    assert parse_callback_data("c:abc:ok") is None
    assert parse_callback_data(None) is None

    result = _critical_result()
    caption = build_alert_caption(result, "2026-01-01 12:00:00")
    assert caption.startswith("CRITICAL")
    assert "2026-01-01 12:00:00" in caption
    assert "Zone: outside stove zone" in caption
    assert "Reason:" in caption
    assert "K1" in caption


def test_normal_result_logs_only_t1_and_sends_nothing(tmp_path):
    db = DetectionDatabase(tmp_path / "test.db")
    fake = FakeTelegramClient()
    manager = AlertManager(
        fake, db, AlertConfig(), snapshot_dir=tmp_path / "snapshots"
    )
    try:
        event_id = manager.process(
            _normal_result(),
            FRAME,
            "Test Camera",
            timestamp="2026-01-01 12:00:00",
        )
        assert event_id is not None
        event = db.get_event(event_id)
        assert event["level"] == "Normal"
        assert event["telegram_status"] == "not_required"
        assert "T1" in event["actions"]
        assert event["snapshot_path"] == ""
        time.sleep(0.1)
        assert fake.photo_count() == 0
        assert fake.message_count() == 0
    finally:
        manager.stop()


def test_alert_saves_snapshot_and_sends_telegram_photo_with_buttons_t2(tmp_path):
    db = DetectionDatabase(tmp_path / "test.db")
    fake = FakeTelegramClient()
    snapshots = tmp_path / "snapshots"
    manager = AlertManager(
        fake, db, AlertConfig(), snapshot_dir=snapshots
    )
    try:
        event_id = manager.process(
            _warning_smoke_result(),
            FRAME,
            "Test Camera",
            timestamp="2026-01-01 12:00:00",
        )
        assert event_id is not None
        assert _wait_for(lambda: fake.photo_count() == 1)
        assert _wait_for(lambda: db.get_event(event_id)["telegram_status"] == "sent")

        call = fake.photo_calls[0]
        assert "WARNING" in call["caption"]
        assert "Zone: camera view (smoke)" in call["caption"]
        assert "W2" in call["caption"]
        buttons = call["reply_markup"]["inline_keyboard"][0]
        assert [b["text"] for b in buttons] == ["✅ Confirm", "🚨 False alarm"]
        assert [b["callback_data"] for b in buttons] == [
            f"c:{event_id}:ok",
            f"c:{event_id}:fa",
        ]

        event = db.get_event(event_id)
        assert event["level"] == "Warning"
        assert event["telegram_status"] == "sent"
        assert event["telegram_message_id"] == call["message_id"]
        assert "T2" in event["actions"]
        assert event["snapshot_path"]
        assert event["snapshot_path"].endswith(".jpg")
        from pathlib import Path

        assert Path(event["snapshot_path"]).exists()
        assert Path(event["snapshot_path"]).parent == snapshots
    finally:
        manager.stop()


def test_disabled_telegram_still_logs_and_saves_snapshot(tmp_path):
    db = DetectionDatabase(tmp_path / "test.db")
    manager = AlertManager(
        None, db, AlertConfig(), snapshot_dir=tmp_path / "snapshots"
    )
    event_id = manager.process(
        _danger_outside_result(),
        FRAME,
        "Test Camera",
        timestamp="2026-01-01 12:00:00",
    )
    event = db.get_event(event_id)
    assert event["level"] == "Danger"
    assert event["telegram_status"] == "disabled"
    assert "Telegram not configured" in event["actions"]
    assert event["snapshot_path"]
    assert manager.get_status()["enabled"] is False
    assert manager.get_status()["online"] is False


def test_cooldown_suppresses_repeat_until_elapsed_t5(tmp_path):
    db = DetectionDatabase(tmp_path / "test.db")
    fake = FakeTelegramClient()
    manager = AlertManager(
        fake,
        db,
        AlertConfig(
            cooldown_seconds=0.35,
            critical_repeat_seconds=1.0,
            retry_seconds=5.0,
            poll_interval=0.02,
        ),
        snapshot_dir=tmp_path / "snapshots",
    )
    warning = _warning_smoke_result()
    normal = _normal_result()
    try:
        first_id = manager.process(warning, FRAME, "Test Camera", timestamp="2026-01-01 12:00:00")
        assert _wait_for(lambda: fake.photo_count() == 1)

        normal_id = manager.process(normal, FRAME, "Test Camera", timestamp="2026-01-01 12:00:01")
        assert db.get_event(normal_id)["telegram_status"] == "not_required"

        # Same level and zone back within the cooldown: logged but suppressed.
        suppressed_id = manager.process(warning, FRAME, "Test Camera", timestamp="2026-01-01 12:00:02")
        suppressed_event = db.get_event(suppressed_id)
        assert suppressed_event["telegram_status"] == "suppressed"
        assert "T5" in suppressed_event["actions"]
        time.sleep(0.15)
        assert fake.photo_count() == 1

        # After the cooldown has passed, a new episode in the zone is sent.
        time.sleep(0.3)
        manager.process(normal, FRAME, "Test Camera", timestamp="2026-01-01 12:00:03")
        sent_again_id = manager.process(
            warning, FRAME, "Test Camera", timestamp="2026-01-01 12:00:04"
        )
        assert _wait_for(lambda: fake.photo_count() == 2)
        assert _wait_for(lambda: db.get_event(sent_again_id)["telegram_status"] == "sent")
        assert db.get_event(sent_again_id)["telegram_status"] == "sent"
        assert first_id != suppressed_id != sent_again_id
    finally:
        manager.stop()


def test_level_raised_within_cooldown_is_not_suppressed_t5(tmp_path):
    db = DetectionDatabase(tmp_path / "test.db")
    fake = FakeTelegramClient()
    manager = AlertManager(
        fake,
        db,
        AlertConfig(
            cooldown_seconds=60.0,
            critical_repeat_seconds=30.0,
            retry_seconds=5.0,
            poll_interval=0.02,
        ),
        snapshot_dir=tmp_path / "snapshots",
    )
    warning, danger = _stove_warning_then_growing_danger()
    try:
        manager.process(warning, FRAME, "Test Camera", timestamp="2026-01-01 12:00:00")
        assert _wait_for(lambda: fake.photo_count() == 1)

        danger_id = manager.process(
            danger, FRAME, "Test Camera", timestamp="2026-01-01 12:00:01"
        )
        assert _wait_for(lambda: fake.photo_count() == 2)
        assert _wait_for(lambda: db.get_event(danger_id)["telegram_status"] == "sent")
        event = db.get_event(danger_id)
        assert event["level"] == "Danger"
        assert event["telegram_status"] == "sent"
        assert "D2" in event["rules_fired"]
        assert "WARNING" in fake.photo_calls[0]["caption"]
        assert "DANGER" in fake.photo_calls[1]["caption"]
    finally:
        manager.stop()


def test_failed_telegram_send_is_retried_t6(tmp_path):
    db = DetectionDatabase(tmp_path / "test.db")
    fake = FakeTelegramClient()
    fake.fail_next_photos = 1
    manager = AlertManager(
        fake,
        db,
        AlertConfig(
            cooldown_seconds=60.0,
            critical_repeat_seconds=30.0,
            retry_seconds=0.05,
            poll_interval=0.02,
        ),
        snapshot_dir=tmp_path / "snapshots",
    )
    try:
        event_id = manager.process(
            _danger_outside_result(),
            FRAME,
            "Test Camera",
            timestamp="2026-01-01 12:00:00",
        )
        assert _wait_for(lambda: fake.photo_count() == 1)
        assert _wait_for(lambda: db.get_event(event_id)["telegram_status"] == "sent")

        event = db.get_event(event_id)
        assert event["telegram_status"] == "sent"
        assert event["telegram_message_id"] == fake.photo_calls[0]["message_id"]
        status = manager.get_status()
        assert status["pending_jobs"] == 0
        assert status["last_error"] == ""
    finally:
        manager.stop()


def test_failed_send_is_marked_retrying_before_success_t6(tmp_path):
    db = DetectionDatabase(tmp_path / "test.db")
    fake = FakeTelegramClient()
    fake.fail_next_photos = 1
    manager = AlertManager(
        fake,
        db,
        AlertConfig(
            cooldown_seconds=60.0,
            critical_repeat_seconds=30.0,
            retry_seconds=0.2,
            poll_interval=0.02,
        ),
        snapshot_dir=tmp_path / "snapshots",
    )
    try:
        event_id = manager.process(
            _danger_outside_result(),
            FRAME,
            "Test Camera",
            timestamp="2026-01-01 12:00:00",
        )
        assert _wait_for(
            lambda: db.get_event(event_id)["telegram_status"] == "retrying"
        )
        assert fake.photo_count() == 0
        assert _wait_for(lambda: fake.photo_count() == 1)
        assert _wait_for(lambda: db.get_event(event_id)["telegram_status"] == "sent")
    finally:
        manager.stop()


def test_critical_repeats_until_user_confirms_t4_t7(tmp_path):
    db = DetectionDatabase(tmp_path / "test.db")
    fake = FakeTelegramClient()
    manager = AlertManager(
        fake,
        db,
        AlertConfig(
            cooldown_seconds=60.0,
            critical_repeat_seconds=0.06,
            retry_seconds=0.05,
            poll_interval=0.02,
        ),
        snapshot_dir=tmp_path / "snapshots",
    )
    try:
        event_id = manager.process(
            _critical_result(),
            FRAME,
            "Test Camera",
            timestamp="2026-01-01 12:00:00",
        )
        assert event_id is not None
        assert _wait_for(lambda: fake.photo_count() >= 2)
        assert _wait_for(lambda: db.get_event(event_id)["telegram_status"] == "sent")
        assert fake.photo_calls[0]["caption"].startswith("CRITICAL")
        assert fake.photo_calls[1]["caption"].startswith("REMINDER - CRITICAL")
        assert manager.get_status()["critical_repeating"] is True
        assert db.get_event(event_id)["telegram_status"] == "sent"

        first_message_id = fake.photo_calls[0]["message_id"]
        fake.add_update(
            {
                "update_id": 50,
                "callback_query": {
                    "id": "cb-1",
                    "data": f"c:{event_id}:fa",
                    "message": {
                        "message_id": first_message_id,
                        "chat": {"id": "12345"},
                    },
                },
            }
        )
        assert _wait_for(lambda: db.get_event(event_id)["reply"] == "False alarm")
        assert db.get_event(event_id)["replied_at"]
        assert _wait_for(lambda: not manager.get_status()["critical_repeating"])

        count_after_reply = fake.photo_count()
        time.sleep(0.25)
        assert fake.photo_count() == count_after_reply  # repeats stopped
        assert fake.answered == [("cb-1", "Recorded: False alarm")]
        assert fake.edits == [("12345", first_message_id)]
    finally:
        manager.stop()


def test_callback_from_wrong_chat_is_rejected(tmp_path):
    db = DetectionDatabase(tmp_path / "test.db")
    fake = FakeTelegramClient(chat_id="12345")
    event_id = db.log_event(
        timestamp="2026-01-01 12:00:00",
        level="Critical",
        event_type="UnexpectedFire, SmokeEvent",
        rules_fired="K1",
    )
    manager = AlertManager(fake, db, AlertConfig())
    manager._handle_update(
        {
            "update_id": 1,
            "callback_query": {
                "id": "cb-2",
                "data": f"c:{event_id}:ok",
                "message": {"message_id": 1, "chat": {"id": "99999"}},
            },
        }
    )
    assert db.get_event(event_id)["reply"] == ""
    assert fake.answered == [("cb-2", "Not authorised")]


def test_camera_offline_notice_sent_once_per_episode_t8(tmp_path):
    db = DetectionDatabase(tmp_path / "test.db")
    fake = FakeTelegramClient()
    manager = AlertManager(
        fake,
        db,
        AlertConfig(
            cooldown_seconds=60.0,
            critical_repeat_seconds=30.0,
            retry_seconds=5.0,
            poll_interval=0.02,
        ),
        snapshot_dir=tmp_path / "snapshots",
    )
    try:
        first_id = manager.notify_camera_offline(
            "Laptop Webcam",
            timestamp="2026-01-01 12:00:00",
            offline_seconds=10.0,
        )
        assert first_id is not None
        assert _wait_for(lambda: fake.message_count() == 1)
        second_id = manager.notify_camera_offline(
            "Laptop Webcam", timestamp="2026-01-01 12:00:05", offline_seconds=15.0
        )
        assert second_id is None
        time.sleep(0.1)
        assert fake.message_count() == 1

        text = fake.message_calls[0]["text"]
        assert "CAMERA OFFLINE" in text
        assert "10 seconds" in text
        event = db.get_event(first_id)
        assert event["level"] == "Notice"
        assert event["event_type"] == "CameraOfflineNotice"
        assert event["rules_fired"] == "R11"
        assert event["telegram_status"] == "sent"

        manager.notify_camera_online()
        third_id = manager.notify_camera_offline(
            "Laptop Webcam",
            timestamp="2026-01-01 12:10:00",
            offline_seconds=10.0,
        )
        assert third_id is not None and third_id != first_id
        assert _wait_for(lambda: fake.message_count() == 2)
    finally:
        manager.stop()
