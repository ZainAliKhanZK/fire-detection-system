"""Alert/action layer implementing the report's T-rules (camera + Telegram).

Action rules
------------
T1  Normal / no alert level: log only, no Telegram message.
T2  Warning / Danger / Critical: save a snapshot, send a Telegram photo + text
    and log the event.
T4  Critical repeats until the user presses Confirm or False alarm.
T5  The same alert for the same zone is suppressed inside the cooldown unless
    the level rises. Critical is exempt from suppression (T4 handles it).
T6  A failed Telegram call is kept and retried later.
T7  A Confirm / False alarm button press is stored on the matching event and
    stops Critical repeats.
T8  A camera-offline notice is sent once per offline episode.
    (Sensor-offline notice is not applicable because there is no sensor unit.)
T3  Local siren is not part of this build.

Network calls run in a daemon thread so camera inference is never blocked by
Telegram. The manager also polls ``getUpdates`` for inline-button replies.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.database import DetectionDatabase
from src.reasoning import ReasoningResult
from src.status import STATUS_RANK, SystemStatus
from src.telegram_bot import TelegramClient, TelegramError
from src.utils import encode_frame_jpeg, format_timestamp

ALERT_LEVELS = {SystemStatus.WARNING, SystemStatus.DANGER, SystemStatus.CRITICAL}


@dataclass(frozen=True)
class AlertConfig:
    """Timing settings for Telegram rules T4-T6 and T8."""

    cooldown_seconds: float = 60.0
    critical_repeat_seconds: float = 30.0
    retry_seconds: float = 10.0
    poll_interval: float = 1.0
    snapshot_quality: int = 85
    camera_offline_seconds: float = 10.0

    def __post_init__(self) -> None:
        if float(self.cooldown_seconds) < 0.0:
            raise ValueError("cooldown_seconds cannot be negative")
        if float(self.critical_repeat_seconds) <= 0.0:
            raise ValueError("critical_repeat_seconds must be positive")
        if float(self.retry_seconds) <= 0.0:
            raise ValueError("retry_seconds must be positive")
        if float(self.poll_interval) <= 0.0:
            raise ValueError("poll_interval must be positive")


@dataclass
class AlertJob:
    """One pending Telegram send (initial alert or offline notice)."""

    event_id: int
    kind: str  # "alert" | "notice"
    photo_path: Path | None
    caption: str
    text: str
    reply_markup: dict[str, Any] | None
    alert_level: SystemStatus | None
    attempts: int = 0
    next_attempt: float = 0.0


@dataclass
class _CriticalState:
    event_id: int
    photo_path: Path | None
    caption: str
    reply_markup: dict[str, Any]
    next_due: float | None = None


def _reply_markup(event_id: int) -> dict[str, Any]:
    # callback_data is kept tiny (``c:<id>:ok`` / ``c:<id>:fa``).
    return {
        "inline_keyboard": [
            [
                {"text": "✅ Confirm", "callback_data": f"c:{int(event_id)}:ok"},
                {"text": "🚨 False alarm", "callback_data": f"c:{int(event_id)}:fa"},
            ]
        ]
    }


def parse_callback_data(data: Any) -> tuple[int, str] | None:
    """Parse ``c:<event_id>:ok|fa`` into ``(event_id, reply)``."""
    if not isinstance(data, str):
        return None
    parts = data.split(":")
    if len(parts) != 3 or parts[0] != "c":
        return None
    try:
        event_id = int(parts[1])
    except ValueError:
        return None
    reply = {"ok": "Confirm", "fa": "False alarm"}.get(parts[2])
    if reply is None:
        return None
    return event_id, reply


def build_alert_caption(result: ReasoningResult, timestamp: str) -> str:
    level = result.alert_level.value.upper() if result.alert_level else "NOTICE"
    reasons = "; ".join(result.reasons)
    lines = [
        f"{level}  {timestamp}",
        f"Zone: {result.zone_label}",
        f"Reason: {reasons}",
    ]
    if result.rules_fired:
        lines.append("Rules: " + ", ".join(result.rules_fired))
    return "\n".join(lines)[:1024]


class AlertManager:
    """Logs alert events and delivers Telegram alerts/replies asynchronously."""

    def __init__(
        self,
        client: TelegramClient | None,
        database: DetectionDatabase,
        config: AlertConfig | None = None,
        snapshot_dir: Path | str | None = None,
    ) -> None:
        self.client = client
        self.database = database
        self.config = config or AlertConfig()
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir is not None else None

        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._jobs: list[AlertJob] = []
        self._critical: _CriticalState | None = None
        self._acknowledged: set[int] = set()
        self._last_sent_by_zone: dict[str, tuple[float, SystemStatus]] = {}
        self._last_signature: tuple[Any, ...] | None = None
        self._offline_active = False
        self._update_offset: int | None = None
        self._last_error = ""

    # ------------------------------------------------------------------ status
    @property
    def enabled(self) -> bool:
        return bool(
            self.client is not None
            and getattr(self.client, "is_configured", True)
        )

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "configured": self.client is not None,
                "enabled": self.enabled,
                "online": bool(self._thread is not None and self._thread.is_alive()),
                "pending_jobs": len(self._jobs),
                "critical_repeating": self._critical is not None,
                "last_error": self._last_error,
            }

    # --------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="fire-smoke-alert-manager",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._wake.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            self._thread = None

    # ------------------------------------------------------------ alert process
    def process(
        self,
        result: ReasoningResult,
        frame,
        camera_source: str,
        timestamp: str | None = None,
    ) -> int | None:
        """Evaluate T1/T2/T5 for one decision window.

        Returns the new event id when the decision state changed (and was
        logged), otherwise ``None``. Critical repeats are handled by the worker
        thread rather than creating a new event each cycle.
        """
        if self.enabled:
            self.start()

        stamp = timestamp or format_timestamp()
        signature = (
            result.alert_level.value if result.alert_level is not None else "None",
            result.event_types,
            result.rules_fired,
            result.primary_zone,
        )

        with self._lock:
            # The Critical condition has ended: stop T4 reminders for that
            # event. A new Critical episode creates a fresh event later.
            if result.alert_level is not SystemStatus.CRITICAL:
                self._critical = None

            if signature == self._last_signature:
                return None
            self._last_signature = signature

            now = time.monotonic()
            is_alert = result.alert_level in ALERT_LEVELS
            should_send = False
            enabled = self.enabled

            if is_alert:
                if result.alert_level is SystemStatus.CRITICAL:
                    # T5 excludes Critical; T4 repeats it until user reply.
                    should_send = True
                else:
                    prior = self._last_sent_by_zone.get(result.primary_zone)
                    if prior is None:
                        should_send = True
                    else:
                        prior_time, prior_level = prior
                        raised = (
                            STATUS_RANK[result.alert_level]
                            > STATUS_RANK[prior_level]
                        )
                        elapsed = now - prior_time
                        should_send = bool(
                            raised or elapsed >= self.config.cooldown_seconds
                        )
                if should_send and result.alert_level is not None:
                    self._last_sent_by_zone[result.primary_zone] = (
                        now,
                        result.alert_level,
                    )

            if not is_alert:
                telegram_status = "not_required"
                actions = "T1 LogOnly"
            elif should_send:
                telegram_status = "pending" if enabled else "disabled"
                actions = (
                    "T2 SaveSnapshot, SendTelegram, LogEvent"
                    if enabled
                    else "T2 SaveSnapshot, LogEvent; Telegram not configured"
                )
            else:
                telegram_status = "suppressed"
                actions = "T5 SuppressRepeat (cooldown; level not raised)"

            level_text = (
                result.alert_level.value
                if result.alert_level is not None
                else "Normal"
            )
            event_id = self.database.log_event(
                timestamp=stamp,
                level=level_text,
                event_type=", ".join(result.event_types),
                zone=result.zone_label,
                detection_type=result.detection_type,
                confidence=result.max_confidence,
                reasons=" | ".join(result.reasons),
                rules_fired=", ".join(result.rules_fired),
                facts=result.facts,
                actions=actions,
                camera_source=camera_source,
                telegram_status=telegram_status,
            )

            if not is_alert:
                return event_id

            snapshot_path = ""
            if frame is not None:
                snapshot_path = self._save_snapshot(event_id, frame, stamp)
                if snapshot_path:
                    self.database.update_event_snapshot(event_id, snapshot_path)

            if not should_send or not enabled:
                return event_id

            caption = build_alert_caption(result, stamp)
            markup = _reply_markup(event_id)
            photo_path = Path(snapshot_path) if snapshot_path else None
            job = AlertJob(
                event_id=event_id,
                kind="alert",
                photo_path=photo_path,
                caption=caption,
                text=caption,
                reply_markup=markup,
                alert_level=result.alert_level,
                next_attempt=time.monotonic(),
            )
            self._jobs.append(job)
            if result.alert_level is SystemStatus.CRITICAL:
                self._critical = _CriticalState(
                    event_id=event_id,
                    photo_path=photo_path,
                    caption=caption,
                    reply_markup=markup,
                    next_due=None,  # T4 starts after the first send succeeds
                )
            else:
                self._critical = None
            self._wake.set()
            return event_id

    # ------------------------------------------------------- T8 offline notice
    def notify_camera_offline(
        self,
        camera_source: str,
        timestamp: str | None = None,
        offline_seconds: float | None = None,
    ) -> int | None:
        """Send T8 camera-offline notice once per offline episode."""
        if self.enabled:
            self.start()
        stamp = timestamp or format_timestamp()
        with self._lock:
            if self._offline_active:
                return None
            self._offline_active = True
            self._last_signature = None  # log the first decision after reconnect
            elapsed = (
                self.config.camera_offline_seconds
                if offline_seconds is None
                else float(offline_seconds)
            )
            reason = (
                f"Camera offline: no frames received for about {elapsed:.0f} seconds "
                "(R11). Check the webcam or phone stream and Wi-Fi."
            )
            enabled = self.enabled
            telegram_status = "pending" if enabled else "disabled"
            actions = (
                "T8 SendNoticeOnce; Telegram queued"
                if enabled
                else "T8 SendNoticeOnce; Telegram not configured"
            )
            event_id = self.database.log_event(
                timestamp=stamp,
                level="Notice",
                event_type="CameraOfflineNotice",
                zone="",
                detection_type="",
                confidence=0.0,
                reasons=reason,
                rules_fired="R11",
                facts={"camera_offline": "Supported"},
                actions=actions,
                camera_source=camera_source,
                telegram_status=telegram_status,
            )
            if enabled:
                text = (
                    f"⚠️ CAMERA OFFLINE  {stamp}\n"
                    f"Camera: {camera_source}\n"
                    f"{reason}"
                )
                self._jobs.append(
                    AlertJob(
                        event_id=event_id,
                        kind="notice",
                        photo_path=None,
                        caption="",
                        text=text,
                        reply_markup=None,
                        alert_level=None,
                        next_attempt=time.monotonic(),
                    )
                )
                self._wake.set()
            return event_id

    def notify_camera_online(self) -> None:
        """Re-arm T8 so a later offline episode gets one new notice."""
        with self._lock:
            self._offline_active = False
            self._last_signature = None

    # -------------------------------------------------------------- snapshots
    def _save_snapshot(self, event_id: int, frame, timestamp: str) -> str:
        if self.snapshot_dir is None:
            return ""
        try:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            safe_stamp = (
                timestamp.replace("-", "")
                .replace(":", "")
                .replace(" ", "_")
            )
            path = self.snapshot_dir / f"alert_{event_id}_{safe_stamp}.jpg"
            path.write_bytes(
                encode_frame_jpeg(frame, quality=self.config.snapshot_quality)
            )
            return str(path)
        except Exception as exc:
            with self._lock:
                self._last_error = f"Could not save snapshot: {exc}"
            return ""

    # ---------------------------------------------------------- background loop
    def _run(self) -> None:
        while not self._stop.is_set():
            # --- T7: poll inline-button replies --------------------------------
            try:
                updates = self.client.get_updates(  # type: ignore[union-attr]
                    offset=self._update_offset, timeout=0
                )
            except TelegramError as exc:
                with self._lock:
                    self._last_error = str(exc)
                updates = []
            except Exception as exc:  # keep the worker alive on unexpected HTTP errors
                with self._lock:
                    self._last_error = f"Telegram update error: {exc}"
                updates = []

            for update in updates:
                update_id = update.get("update_id")
                if isinstance(update_id, int):
                    self._update_offset = update_id + 1
                self._handle_update(update)

            # --- pick one due send / Critical repeat -------------------------
            job: AlertJob | None = None
            critical: _CriticalState | None = None
            now = time.monotonic()
            with self._lock:
                due_jobs = [j for j in self._jobs if j.next_attempt <= now]
                if due_jobs:
                    due_jobs.sort(key=lambda j: j.next_attempt)
                    job = due_jobs[0]
                elif (
                    self._critical is not None
                    and self._critical.next_due is not None
                    and self._critical.next_due <= now
                ):
                    critical = self._critical

            if job is not None:
                self._send_job(job)
                continue
            if critical is not None:
                self._send_critical_repeat(critical)

            # --- sleep until the next due time or polling interval -----------
            with self._lock:
                now = time.monotonic()
                waits = [self.config.poll_interval]
                for pending in self._jobs:
                    waits.append(max(0.0, pending.next_attempt - now))
                if (
                    self._critical is not None
                    and self._critical.next_due is not None
                ):
                    waits.append(max(0.0, self._critical.next_due - now))
                wait_for = min(waits)
            self._wake.wait(timeout=wait_for)
            self._wake.clear()

    def _send_job(self, job: AlertJob) -> None:
        with self._lock:
            if not any(pending is job for pending in self._jobs):
                return
        try:
            if job.photo_path is not None:
                response = self.client.send_photo(  # type: ignore[union-attr]
                    job.photo_path, job.caption, reply_markup=job.reply_markup
                )
            else:
                response = self.client.send_message(  # type: ignore[union-attr]
                    job.text, reply_markup=job.reply_markup
                )
        except Exception as exc:  # T6: keep it for a later retry
            with self._lock:
                job.attempts += 1
                job.next_attempt = time.monotonic() + self.config.retry_seconds
                self._last_error = f"Telegram send failed (will retry): {exc}"
                try:
                    self.database.update_event_telegram(job.event_id, "retrying")
                except Exception:
                    pass
                self._wake.set()
            return

        with self._lock:
            self._jobs = [pending for pending in self._jobs if pending is not job]
            self._last_error = ""
            message_id = (
                response.get("message_id") if isinstance(response, dict) else None
            )
            try:
                self.database.update_event_telegram(
                    job.event_id,
                    "sent",
                    message_id if isinstance(message_id, int) else None,
                )
            except Exception as exc:
                self._last_error = f"Could not update event log: {exc}"
            if (
                job.kind == "alert"
                and job.alert_level is SystemStatus.CRITICAL
                and self._critical is not None
                and self._critical.event_id == job.event_id
                and job.event_id not in self._acknowledged
            ):
                self._critical.next_due = (
                    time.monotonic() + self.config.critical_repeat_seconds
                )

    def _send_critical_repeat(self, critical: _CriticalState) -> None:
        with self._lock:
            if self._critical is not critical:
                return
            if critical.event_id in self._acknowledged:
                self._critical = None
                return
        try:
            caption = ("REMINDER - " + critical.caption)[:1024]
            if critical.photo_path is not None:
                self.client.send_photo(  # type: ignore[union-attr]
                    critical.photo_path,
                    caption,
                    reply_markup=critical.reply_markup,
                )
            else:
                self.client.send_message(  # type: ignore[union-attr]
                    caption, reply_markup=critical.reply_markup
                )
        except Exception as exc:  # T6 retry the repeat later
            with self._lock:
                if self._critical is critical:
                    critical.next_due = (
                        time.monotonic() + self.config.retry_seconds
                    )
                self._last_error = f"Telegram repeat failed (will retry): {exc}"
            return

        with self._lock:
            if self._critical is critical:
                if critical.event_id in self._acknowledged:
                    self._critical = None
                else:
                    critical.next_due = (
                        time.monotonic() + self.config.critical_repeat_seconds
                    )

    # ------------------------------------------------------------- T7 replies
    def _handle_update(self, update: dict[str, Any]) -> None:
        callback = update.get("callback_query")
        if not isinstance(callback, dict):
            return
        callback_id = str(callback.get("id") or "")
        message = callback.get("message") if isinstance(callback.get("message"), dict) else {}
        chat = message.get("chat") if isinstance(message.get("chat"), dict) else {}
        chat_id = str(chat.get("id") or "")
        expected_chat = str(getattr(self.client, "chat_id", "") or "")

        if expected_chat and chat_id and chat_id != expected_chat:
            self._safe_answer(callback_id, "Not authorised")
            return

        parsed = parse_callback_data(callback.get("data"))
        if parsed is None:
            self._safe_answer(callback_id, "Unrecognised response")
            return
        event_id, reply = parsed

        try:
            stored = self.database.record_event_reply(event_id, reply)
        except Exception as exc:
            with self._lock:
                self._last_error = f"Could not store reply: {exc}"
            stored = False

        if not stored:
            self._safe_answer(callback_id, "Event not found")
            return

        with self._lock:
            self._acknowledged.add(event_id)
            if self._critical is not None and self._critical.event_id == event_id:
                self._critical = None

        self._safe_answer(callback_id, f"Recorded: {reply}")
        message_id = message.get("message_id")
        target_chat = chat_id or expected_chat
        edit = getattr(self.client, "edit_message_reply_markup", None)
        if callable(edit) and target_chat and isinstance(message_id, int):
            try:
                edit(target_chat, message_id)
            except Exception:
                pass

    def _safe_answer(self, callback_id: str, text: str) -> None:
        if not callback_id:
            return
        try:
            self.client.answer_callback_query(callback_id, text)  # type: ignore[union-attr]
        except Exception as exc:
            with self._lock:
                self._last_error = f"Could not answer callback: {exc}"
