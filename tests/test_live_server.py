"""Tests for the built-in /frame live view server."""

from __future__ import annotations

import urllib.error
import urllib.request

import pytest

from src.live_server import LiveViewServer


def test_frame_endpoint_returns_latest_frame_then_503():
    frames: list[bytes] = []

    def get_frame():
        return frames[-1] if frames else None

    server = LiveViewServer(get_frame)
    port = server.start()
    try:
        url = f"http://127.0.0.1:{port}/frame"
        # Before any frame exists the endpoint must answer 503.
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(url, timeout=2)
        assert exc_info.value.code == 503

        # Once a frame is published, it is served as image/jpeg.
        frames.append(b"jpeg-bytes-1")
        with urllib.request.urlopen(url, timeout=2) as resp:
            assert resp.status == 200
            assert resp.headers["Content-Type"] == "image/jpeg"
            assert resp.read() == b"jpeg-bytes-1"

        # A later frame replaces the earlier one (same stable URL).
        frames.append(b"jpeg-bytes-2")
        with urllib.request.urlopen(url, timeout=2) as resp:
            assert resp.read() == b"jpeg-bytes-2"

        # The /frame.jpg alias works too.
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/frame.jpg", timeout=2) as resp:
            assert resp.read() == b"jpeg-bytes-2"

        # Unknown paths are 404.
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/nope", timeout=2)
        assert exc_info.value.code == 404
    finally:
        server.stop()


def test_player_page_is_served():
    server = LiveViewServer(lambda: None)
    port = server.start()
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/player", timeout=2
        ) as resp:
            assert resp.status == 200
            assert "text/html" in resp.headers["Content-Type"]
            body = resp.read().decode()
        assert "live-frame" in body
        assert "/frame" in body
    finally:
        server.stop()


def test_live_view_server_stop_is_idempotent():
    server = LiveViewServer(lambda: None)
    port = server.start()
    assert port > 0
    assert server.running
    server.stop()
    assert not server.running
    assert server.port == 0
    # Calling stop again must not raise.
    server.stop()
