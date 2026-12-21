"""Integration test: the dashboard's live view /frame endpoint serves the
service's latest frame_jpeg (no Streamlit media manager involved)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from streamlit.testing.v1 import AppTest

import test_dashboard
from test_dashboard import _FakeLiveService, _live_danger_snapshot

APP_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_dashboard_live_frame_endpoint_serves_service_frame(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "ui_test.db"))
    monkeypatch.setenv("STOVE_ZONE_PATH", str(tmp_path / "stove_zone.json"))
    monkeypatch.setenv("SNAPSHOT_DIR", str(tmp_path / "snapshots"))
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    fake_service = _FakeLiveService(_live_danger_snapshot())
    at.session_state["service"] = fake_service
    at.session_state["live_frame_cell"] = {"service": fake_service}
    at.run()

    assert not at.exception, [str(e) for e in at.exception]

    port = at.session_state.get("live_view_port")
    assert port, "live view server was not started"

    url = f"http://127.0.0.1:{port}/frame"
    with urllib.request.urlopen(url, timeout=2) as resp:
        assert resp.status == 200
        assert resp.headers["Content-Type"] == "image/jpeg"
        data = resp.read()

    expected = fake_service.snapshot.frame_jpeg
    assert data == expected, "served frame differs from the service snapshot frame"
