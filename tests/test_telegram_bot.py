"""Tests for the small Telegram Bot API client against a local HTTP stub."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pytest

from src.telegram_bot import TelegramClient, TelegramError


class _StubServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls: list[dict] = []
        self.responses: dict[str, tuple[int, dict]] = {}


class _TelegramHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802 - stdlib naming
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        parsed = urlparse(self.path)
        parts = parsed.path.strip("/").split("/")
        method = parts[1] if len(parts) > 1 else ""
        self.server.calls.append(
            {
                "method": method,
                "path": parsed.path,
                "content_type": self.headers.get("Content-Type", ""),
                "body": body,
                "query": parse_qs(parsed.query),
            }
        )
        status, payload = self.server.responses.get(
            method, (200, {"ok": True, "result": {"message_id": 7}})
        )
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        pass


@pytest.fixture()
def telegram_stub():
    server = _StubServer(("127.0.0.1", 0), _TelegramHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield server, base_url
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _jpeg(path):
    frame = np.full((64, 64, 3), 120, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", frame)
    assert ok
    path.write_bytes(buffer.tobytes())
    return path


def test_is_configured_requires_token_and_chat_id():
    assert TelegramClient("", "").is_configured is False
    assert TelegramClient("token", "").is_configured is False
    assert TelegramClient("", "123").is_configured is False
    assert TelegramClient("token", "123").is_configured is True


def test_send_photo_uploads_multipart_with_caption_and_buttons(telegram_stub, tmp_path):
    server, base_url = telegram_stub
    client = TelegramClient("TESTTOKEN", "12345", base_url=base_url)
    photo = _jpeg(tmp_path / "snap.jpg")
    markup = {"inline_keyboard": [[{"text": "Confirm", "callback_data": "c:1:ok"}]]}

    result = client.send_photo(photo, "DANGER 12:00:00", reply_markup=markup)

    assert result == {"message_id": 7}
    (call,) = server.calls
    assert call["method"] == "sendPhoto"
    assert call["path"] == "/botTESTTOKEN/sendPhoto"
    assert call["content_type"].startswith("multipart/form-data")
    assert b"DANGER 12:00:00" in call["body"]
    assert b"inline_keyboard" in call["body"]
    assert b"snap.jpg" in call["body"]


def test_send_message_and_callback_helpers(telegram_stub):
    server, base_url = telegram_stub
    client = TelegramClient("TESTTOKEN", "12345", base_url=base_url)

    client.send_message("hello")
    client.answer_callback_query("cb-1", "Recorded: Confirm")
    client.edit_message_reply_markup("12345", 7)

    assert [c["method"] for c in server.calls] == [
        "sendMessage",
        "answerCallbackQuery",
        "editMessageReplyMarkup",
    ]
    message_form = parse_qs(server.calls[0]["body"].decode())
    assert message_form["chat_id"] == ["12345"]
    assert message_form["text"] == ["hello"]
    callback_form = parse_qs(server.calls[1]["body"].decode())
    assert callback_form["callback_query_id"] == ["cb-1"]
    edit_form = parse_qs(server.calls[2]["body"].decode())
    assert edit_form["chat_id"] == ["12345"]
    assert edit_form["message_id"] == ["7"]
    assert json.loads(edit_form["reply_markup"][0]) == {"inline_keyboard": []}


def test_get_updates_passes_offset_and_allowed_updates(telegram_stub):
    server, base_url = telegram_stub
    server.responses["getUpdates"] = (
        200,
        {"ok": True, "result": [{"update_id": 11, "callback_query": {"id": "q"}}]},
    )
    client = TelegramClient("TESTTOKEN", "12345", base_url=base_url)

    updates = client.get_updates(offset=11, timeout=0)

    assert updates == [{"update_id": 11, "callback_query": {"id": "q"}}]
    (call,) = server.calls
    assert call["method"] == "getUpdates"
    assert call["query"]["offset"] == ["11"]
    assert json.loads(call["query"]["allowed_updates"][0]) == ["callback_query"]


def test_api_error_payload_raises_telegram_error(telegram_stub):
    server, base_url = telegram_stub
    server.responses["sendMessage"] = (
        400,
        {"ok": False, "description": "Bad Request: chat not found"},
    )
    client = TelegramClient("TESTTOKEN", "12345", base_url=base_url)

    with pytest.raises(TelegramError, match="chat not found"):
        client.send_message("hello")


def test_missing_photo_file_raises_telegram_error(telegram_stub, tmp_path):
    server, base_url = telegram_stub
    client = TelegramClient("TESTTOKEN", "12345", base_url=base_url)

    with pytest.raises(TelegramError, match="Could not read snapshot"):
        client.send_photo(tmp_path / "missing.jpg", "caption")
    assert server.calls == []
