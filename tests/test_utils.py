"""Tests for annotation, JPEG encoding, timestamps and FPS helpers."""

import numpy as np

from src.detection import Detection
from src.status import SystemStatus
from src.utils import FpsCounter, annotate_frame, encode_frame_jpeg, format_timestamp
from src.zone import StoveZone


def test_annotate_frame_draws_boxes_without_mutating_input():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = [
        Detection("fire", 0.87, (10, 20, 100, 150)),
        Detection("smoke", 0.40, (120, 30, 200, 90)),
    ]

    annotated = annotate_frame(frame, detections, SystemStatus.DANGER, fps=12.5)

    assert annotated.shape == frame.shape
    assert annotated.dtype == frame.dtype
    assert np.any(annotated != 0)
    assert frame.sum() == 0  # original frame was not modified


def test_annotate_frame_draws_stove_zone_and_person():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    zone = StoveZone(0.2, 0.2, 0.8, 0.8)
    people = [Detection("person", 0.9, (100, 40, 160, 200))]

    annotated = annotate_frame(
        frame, people, SystemStatus.NORMAL, fps=8.0, zone=zone
    )

    assert annotated.shape == frame.shape
    assert frame.sum() == 0
    assert np.any(annotated != 0)
    # Zone outline pixel at the top-left zone corner should be drawn.
    assert annotated[48, 64].sum() > 0


def test_encode_frame_jpeg_returns_jpeg_bytes():
    frame = np.full((120, 160, 3), 80, dtype=np.uint8)
    data = encode_frame_jpeg(frame, quality=80)
    assert isinstance(data, (bytes, bytearray))
    assert bytes(data[:2]) == b"\xff\xd8"  # JPEG magic number


def test_fps_counter_starts_at_zero_and_measures_progress():
    counter = FpsCounter(window=5)
    assert counter.tick() == 0.0
    second = counter.tick()
    assert second >= 0.0


def test_format_timestamp_shape():
    stamp = format_timestamp()
    assert len(stamp) == 19
    assert stamp[4] == "-" and stamp[7] == "-" and stamp[10] == " "
