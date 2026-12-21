"""End-to-end tests of the background detection service using synthetic video."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.alerts import AlertManager
from src.database import DetectionDatabase
from src.detection import Detection
from src.status import SystemStatus
from src.stream import DetectionService
from src.zone import StoveZone

# Synthetic video is 160x120. This zone is pixels x 40-120, y 30-90.
ZONE = StoveZone(0.25, 0.25, 0.75, 0.75)
OUTSIDE_CENTER = (15, 15)
INSIDE_CENTER = (80, 60)


class FakeFireDetector:
    """Stub fire detector with a flickering box (no YOLO weights needed)."""

    def __init__(self, center=OUTSIDE_CENTER, confidence=0.9, delay=0.0):
        self.center = center
        self.confidence = confidence
        self.delay = delay
        self.calls = 0

    def predict(self, frame, conf=None):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        # Box size cycles through 3 values so consecutive sampled frames
        # (every 2 calls) flicker without any 5-sample window growing > 1.3x.
        half = (8, 10, 7)[(self.calls // 2) % 3]
        x, y = self.center
        return [
            Detection(
                "fire",
                self.confidence,
                (x - half, y - half, x + half, y + half),
            )
        ]


class FakePersonDetector:
    def __init__(self, box=None):
        self.box = box

    def predict(self, frame, conf=None):
        if self.box is None:
            return []
        return [Detection("person", 0.95, self.box)]


def _make_test_video(
    path: Path, frames: int = 150, fps: float = 10.0
) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (160, 120)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV could not create an MJPG test video on this machine")
    for _ in range(frames):
        frame = np.full((120, 160, 3), 30, dtype=np.uint8)
        cv2.rectangle(frame, (20, 20), (80, 80), (0, 0, 255), -1)
        writer.write(frame)
    writer.release()


def _wait_for(predicate, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_service_accepts_flickering_fire_outside_zone_and_logs_events(tmp_path):
    video_path = tmp_path / "sample.avi"
    _make_test_video(video_path)

    database = DetectionDatabase(tmp_path / "history.db")
    manager = AlertManager(
        None, database, snapshot_dir=tmp_path / "snapshots"
    )
    service = DetectionService(
        source=video_path,
        camera_label="Test Video",
        detector=FakeFireDetector(OUTSIDE_CENTER, delay=0.005),
        person_detector=FakePersonDetector(),
        zone=ZONE,
        database=database,
        alert_manager=manager,
        log_cooldown=60.0,
        jpeg_quality=80,
        sample_every=2,
    )

    try:
        service.start()
        assert _wait_for(
            lambda: service.get_snapshot().status is not None
            and service.get_snapshot().status.level is SystemStatus.DANGER
        )

        snapshot = service.get_snapshot()
        status = snapshot.status
        assert status is not None
        assert status.alert_level is SystemStatus.DANGER
        assert status.fire_detected is True
        assert status.smoke_detected is False
        for rule_id in ("O2", "E1", "C2", "D1"):
            assert rule_id in status.rules_fired
        assert status.facts["person_near"] == "Negated"
        assert snapshot.frame_jpeg is not None
        assert snapshot.frame_jpeg[:2] == b"\xff\xd8"
        assert snapshot.camera_connected is True
        assert snapshot.samples_processed >= 3

        assert _wait_for(lambda: database.count_detections() >= 1)
        history = database.get_history(limit=10)
        assert history[0]["detection_type"] == "fire"
        assert history[0]["confidence"] == pytest.approx(0.90)
        assert history[0]["camera_source"] == "Test Video"
        assert history[0]["status"] == "Danger"

        def danger_event():
            return next(
                (
                    event
                    for event in database.get_events(limit=20)
                    if event["level"] == "Danger"
                    and "D1" in event["rules_fired"]
                    and event["snapshot_path"]
                ),
                None,
            )

        assert _wait_for(lambda: danger_event() is not None)
        event = danger_event()
        assert event is not None
        assert "T2" in event["actions"]
        assert Path(event["snapshot_path"]).exists()
        assert "D1" in database.get_event(event["id"])["rules_fired"]
    finally:
        service.stop()

    assert not service.is_running


def test_live_feed_stays_smooth_while_detector_is_slow(tmp_path):
    """Capture must not be blocked by slow CPU inference or display encoding.

    The 30 fps synthetic video is paced to real time. Even with a 250 ms
    detector the capture counter advances at video rate, while the annotated
    JPEG published for the browser is throttled to ``display_fps``.
    """
    video_path = tmp_path / "smooth_feed.avi"
    _make_test_video(video_path, frames=90, fps=30.0)

    database = DetectionDatabase(tmp_path / "history.db")
    service = DetectionService(
        source=video_path,
        camera_label="Smooth Feed",
        detector=FakeFireDetector(delay=0.25),
        database=database,
        log_cooldown=60.0,
        sample_every=5,
        display_fps=20.0,
    )
    try:
        service.start()
        assert _wait_for(
            lambda: service.get_snapshot().frames_processed >= 12, timeout=5.0
        )
        snapshot = service.get_snapshot()
        assert snapshot.camera_connected is True
        assert snapshot.frame_jpeg is not None
        # Display output keeps up with its 20 fps throttle even though the
        # 250 ms detector can only manage a few AI fps, and the capture loop
        # stays far ahead of the AI loop.
        assert snapshot.fps >= 10.0
        assert snapshot.inference_fps < snapshot.fps
        assert snapshot.ai_frames_processed < snapshot.frames_processed
    finally:
        service.stop()

    assert not service.is_running


def test_display_output_is_throttled(tmp_path):
    """The browser feed must be capped at display_fps, not camera rate.

    Encoding a JPEG for every camera frame floods Streamlit's media
    pipeline (the laggy/disappearing video bug), so only every
    1/display_fps-th frame is annotated and published.
    """
    video_path = tmp_path / "throttle.avi"
    _make_test_video(video_path, frames=150, fps=30.0)

    database = DetectionDatabase(tmp_path / "history.db")
    service = DetectionService(
        source=video_path,
        camera_label="Throttled",
        detector=FakeFireDetector(delay=0.0),
        database=database,
        log_cooldown=60.0,
        sample_every=5,
        display_fps=5.0,
    )
    try:
        service.start()
        # Let the 30 fps video run well past the 5 fps display interval.
        assert _wait_for(
            lambda: service.get_snapshot().frames_processed >= 45, timeout=6.0
        )
        snapshot = service.get_snapshot()
        # Capture reads at ~30 fps, display publishes at ~5 fps.
        assert snapshot.fps <= 6.5
        assert snapshot.frame_jpeg is not None
    finally:
        service.stop()

    assert not service.is_running


def test_picture_capture_mode_grabs_one_frame_per_interval(tmp_path):
    """Picture mode captures ~1 frame per interval, not continuous video."""
    video_path = tmp_path / "picture.avi"
    _make_test_video(video_path, frames=150, fps=30.0)

    database = DetectionDatabase(tmp_path / "history.db")
    service = DetectionService(
        source=video_path,
        camera_label="Picture mode",
        detector=FakeFireDetector(delay=0.0),
        database=database,
        log_cooldown=60.0,
        sample_every=1,
        picture_capture_interval=1.0,
    )
    try:
        service.start()
        first = service.get_snapshot().frames_processed
        time.sleep(2.5)
        snapshot = service.get_snapshot()
        captured = snapshot.frames_processed - first
        # ~2-3 captures in 2.5 s with a 1 s interval — never the ~75 frames
        # a continuous 30 fps read would have produced.
        assert 1 <= captured <= 4, f"picture mode captured {captured} frames in 2.5 s"
        assert snapshot.frame_jpeg is not None
        assert snapshot.camera_connected is True
    finally:
        service.stop()

    assert not service.is_running


def test_service_with_attended_stove_flame_reports_normal_n1(tmp_path):
    video_path = tmp_path / "stove.avi"
    _make_test_video(video_path)

    database = DetectionDatabase(tmp_path / "history.db")
    service = DetectionService(
        source=video_path,
        camera_label="Stove Video",
        detector=FakeFireDetector(INSIDE_CENTER, delay=0.005),
        person_detector=FakePersonDetector(box=(30, 20, 80, 100)),
        zone=ZONE,
        database=database,
        log_cooldown=60.0,
        sample_every=2,
    )
    try:
        service.start()
        assert _wait_for(
            lambda: service.get_snapshot().status is not None
            and service.get_snapshot().status.alert_level is SystemStatus.NORMAL
            and "N1" in service.get_snapshot().status.rules_fired
        )
        snapshot = service.get_snapshot()
        assert snapshot.status is not None
        assert snapshot.status.level is SystemStatus.NORMAL
        assert snapshot.status.zones == ("stove",)
        assert snapshot.status.facts["person_near"] == "Supported"

        assert _wait_for(lambda: database.count_detections() >= 1)
        history = database.get_history(limit=5)
        assert history[0]["detection_type"] == "fire"
        assert history[0]["status"] == "Normal"
    finally:
        service.stop()


def test_service_reports_disconnected_for_unreachable_source(tmp_path):
    database = DetectionDatabase(tmp_path / "history.db")
    service = DetectionService(
        source=tmp_path / "missing_video.avi",
        camera_label="Missing Video",
        detector=FakeFireDetector(),
        database=database,
        log_cooldown=60.0,
        camera_offline_seconds=60.0,
    )
    try:
        service.start()
        assert _wait_for(
            lambda: service.get_snapshot().camera_message == "Disconnected"
        )
        snapshot = service.get_snapshot()
        assert snapshot.camera_connected is False
        assert snapshot.last_error
        assert snapshot.status is None
    finally:
        service.stop()
    assert not service.is_running


# ------------------------------------------------------------------ Telegram
class FakeTelegramClient:
    """Minimal in-memory Telegram client for the stream -> alert integration."""

    def __init__(self, chat_id: str = "12345"):
        self.chat_id = chat_id
        self.is_configured = True
        self._next_id = 500
        self.photos: list[dict] = []

    def send_photo(self, photo_path, caption, reply_markup=None):
        self._next_id += 1
        self.photos.append(
            {
                "photo_path": str(photo_path),
                "caption": caption,
                "reply_markup": reply_markup,
                "message_id": self._next_id,
            }
        )
        return {"message_id": self._next_id}

    def send_message(self, text, reply_markup=None):
        self._next_id += 1
        return {"message_id": self._next_id}

    def get_updates(self, offset=None, timeout=0):
        return []

    def answer_callback_query(self, callback_query_id, text=""):
        pass

    def edit_message_reply_markup(self, chat_id, message_id):
        pass


def test_service_sends_telegram_alert_for_danger_end_to_end(tmp_path):
    video_path = tmp_path / "alert.avi"
    _make_test_video(video_path)

    database = DetectionDatabase(tmp_path / "history.db")
    fake = FakeTelegramClient()
    manager = AlertManager(
        fake, database, snapshot_dir=tmp_path / "snapshots"
    )
    service = DetectionService(
        source=video_path,
        camera_label="Alert Video",
        detector=FakeFireDetector(OUTSIDE_CENTER, delay=0.005),
        person_detector=FakePersonDetector(),
        zone=ZONE,
        database=database,
        alert_manager=manager,
        log_cooldown=60.0,
        sample_every=2,
    )
    try:
        service.start()
        assert _wait_for(lambda: len(fake.photos) >= 1)

        def sent_event():
            return next(
                (
                    event
                    for event in database.get_events(limit=20)
                    if event["telegram_status"] == "sent"
                    and event["level"] == "Danger"
                ),
                None,
            )

        assert _wait_for(lambda: sent_event() is not None)
        event = sent_event()
        assert event is not None
        photo = fake.photos[0]
        assert photo["caption"].startswith("DANGER")
        assert "outside stove zone" in photo["caption"]
        assert "D1" in photo["caption"]
        assert Path(photo["photo_path"]).exists()
        buttons = photo["reply_markup"]["inline_keyboard"][0]
        assert [b["text"] for b in buttons] == ["✅ Confirm", "🚨 False alarm"]

        assert event["telegram_status"] == "sent"
        assert event["telegram_message_id"] == photo["message_id"]
        alert_status = service.get_alert_status()
        assert alert_status["enabled"] is True
        assert alert_status["online"] is True
    finally:
        service.stop()

    assert not service.is_running
    assert service.get_alert_status()["online"] is False


def test_service_logs_camera_offline_notice_once_t8(tmp_path):
    database = DetectionDatabase(tmp_path / "history.db")
    manager = AlertManager(None, database)
    service = DetectionService(
        source=tmp_path / "missing_video.avi",
        camera_label="Missing Video",
        detector=FakeFireDetector(),
        database=database,
        alert_manager=manager,
        camera_offline_seconds=0.0,
    )
    try:
        service.start()
        assert _wait_for(lambda: database.count_events() >= 1)
        events = database.get_events(limit=10)
        notices = [e for e in events if e["event_type"] == "CameraOfflineNotice"]
        assert len(notices) == 1
        assert notices[0]["level"] == "Notice"
        assert notices[0]["rules_fired"] == "R11"
        assert "T8" in notices[0]["actions"]
        time.sleep(0.2)
        assert len(
            [
                e
                for e in database.get_events(limit=10)
                if e["event_type"] == "CameraOfflineNotice"
            ]
        ) == 1
    finally:
        service.stop()
