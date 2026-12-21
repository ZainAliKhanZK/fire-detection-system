"""Tests for the normalised stove-zone rectangle (geometry and persistence)."""

import pytest

from src.zone import StoveZone, ZoneError, clear_zone, load_zone, save_zone

FRAME_SHAPE = (480, 640, 3)


def test_zone_pixel_rect_and_contains_point():
    zone = StoveZone(0.25, 0.25, 0.75, 0.75)
    assert zone.pixel_rect(FRAME_SHAPE) == (160, 120, 480, 360)
    assert zone.contains_point(160, 120, FRAME_SHAPE) is True
    assert zone.contains_point(480, 360, FRAME_SHAPE) is True
    assert zone.contains_point(159, 120, FRAME_SHAPE) is False
    assert zone.contains_point(481, 360, FRAME_SHAPE) is False


def test_zone_contains_box_center_and_near_box_margin():
    zone = StoveZone(0.25, 0.25, 0.75, 0.75)
    assert zone.contains_box_center((260, 180, 380, 300), FRAME_SHAPE) is True
    assert zone.contains_box_center((0, 0, 100, 100), FRAME_SHAPE) is False

    just_left = (80, 180, 110, 300)  # 50 px from the left zone edge (x=160)
    assert zone.near_box(just_left, FRAME_SHAPE, margin_px=0) is False
    assert zone.near_box(just_left, FRAME_SHAPE, margin_px=60) is True

    far_left = (10, 10, 60, 80)
    assert zone.near_box(far_left, FRAME_SHAPE, margin_px=60) is False


def test_zone_rejects_invalid_coordinates():
    with pytest.raises(ZoneError):
        StoveZone(0.5, 0.2, 0.4, 0.8)  # x1 >= x2
    with pytest.raises(ZoneError):
        StoveZone(0.2, 0.6, 0.4, 0.5)  # y1 >= y2
    with pytest.raises(ZoneError):
        StoveZone(-0.1, 0.2, 0.4, 0.8)
    with pytest.raises(ZoneError):
        StoveZone(0.2, 0.2, 1.1, 0.8)


def test_zone_round_trip_save_load_clear(tmp_path):
    path = tmp_path / "stove_zone.json"
    assert load_zone(path) is None

    zone = StoveZone(0.1, 0.2, 0.6, 0.9)
    saved = save_zone(path, zone)
    assert saved == path and path.exists()
    assert load_zone(path) == zone

    clear_zone(path)
    assert load_zone(path) is None
    clear_zone(path)  # clearing twice is harmless


def test_corrupt_zone_file_raises_zone_error(tmp_path):
    path = tmp_path / "stove_zone.json"
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ZoneError):
        load_zone(path)
    path.write_text('{"x1": 0.5, "y1": 0.2, "x2": 0.4, "y2": 0.8}', encoding="utf-8")
    with pytest.raises(ZoneError):
        load_zone(path)
