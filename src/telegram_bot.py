"""Minimal Telegram Bot API client for alert photos, notices and replies.

Only the handful of Bot API methods needed by the project are implemented:
``sendPhoto``, ``sendMessage``, ``getUpdates``, ``answerCallbackQuery`` and
``editMessageReplyMarkup``. Using the HTTP API directly keeps the dependency
small (``requests``) while supporting photo captions plus the Report's
``Confirm`` / ``False alarm`` inline buttons.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

DEFAULT_API_BASE = "https://api.telegram.org"


class TelegramError(RuntimeError):
    """Raised when a Telegram Bot API call fails (network or API error)."""


class TelegramClient:
    """Small synchronous client for one bot and one destination chat."""

    def __init__(
        self,
        token: str,
        chat_id: str = "",
        base_url: str = DEFAULT_API_BASE,
        timeout: float = 10.0,
        session: requests.Session | None = None,
    ) -> None:
        self.token = (token or "").strip()
        self.chat_id = str(chat_id or "").strip()
        self.base_url = (base_url or DEFAULT_API_BASE).rstrip("/")
        self.timeout = float(timeout)
        self._http = session or requests.Session()

    @property
    def is_configured(self) -> bool:
        return bool(self.token and self.chat_id)

    def _url(self, method: str) -> str:
        return f"{self.base_url}/bot{self.token}/{method}"

    def _request(
        self,
        method: str,
        *,
        data: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> Any:
        try:
            response = self._http.post(
                self._url(method),
                data=data,
                params=params,
                files=files,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise TelegramError(f"Telegram network error: {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise TelegramError(
                f"Telegram returned non-JSON response (HTTP {response.status_code})"
            ) from exc

        if not isinstance(payload, dict) or not payload.get("ok"):
            description = (
                payload.get("description")
                if isinstance(payload, dict)
                else None
            ) or f"HTTP {response.status_code}"
            raise TelegramError(f"Telegram API error: {description}")
        return payload.get("result")

    def send_photo(
        self,
        photo_path: Path | str,
        caption: str,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        path = Path(photo_path)
        data: dict[str, Any] = {
            "chat_id": self.chat_id,
            "caption": caption[:1024],
        }
        if reply_markup is not None:
            data["reply_markup"] = json.dumps(reply_markup)
        try:
            with path.open("rb") as handle:
                files = {"photo": (path.name, handle, "image/jpeg")}
                result = self._request("sendPhoto", data=data, files=files)
        except OSError as exc:
            raise TelegramError(f"Could not read snapshot {path}: {exc}") from exc
        return result if isinstance(result, dict) else {"result": result}

    def send_message(
        self,
        text: str,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "chat_id": self.chat_id,
            "text": text[:4096],
        }
        if reply_markup is not None:
            data["reply_markup"] = json.dumps(reply_markup)
        result = self._request("sendMessage", data=data)
        return result if isinstance(result, dict) else {"result": result}

    def get_updates(self, offset: int | None = None, timeout: int = 0) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "timeout": int(timeout),
            "allowed_updates": json.dumps(["callback_query"]),
        }
        if offset is not None:
            params["offset"] = int(offset)
        result = self._request("getUpdates", params=params)
        if not isinstance(result, list):
            return []
        return [item for item in result if isinstance(item, dict)]

    def answer_callback_query(self, callback_query_id: str, text: str = "") -> None:
        data: dict[str, Any] = {"callback_query_id": callback_query_id}
        if text:
            data["text"] = text[:200]
        self._request("answerCallbackQuery", data=data)

    def edit_message_reply_markup(self, chat_id: str, message_id: int) -> None:
        """Remove inline buttons from a message after the user replied."""
        self._request(
            "editMessageReplyMarkup",
            data={
                "chat_id": str(chat_id),
                "message_id": int(message_id),
                "reply_markup": json.dumps({"inline_keyboard": []}),
            },
        )
