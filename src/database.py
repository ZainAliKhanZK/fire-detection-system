"""SQLite storage for detection history and alert events / rule traces."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT    NOT NULL,
    detection_type  TEXT    NOT NULL CHECK (detection_type IN ('fire', 'smoke')),
    confidence      REAL    NOT NULL,
    camera_source   TEXT    NOT NULL,
    status          TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_detections_timestamp
    ON detections (timestamp DESC);
"""

EVENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp            TEXT    NOT NULL,
    level                TEXT    NOT NULL,
    event_type           TEXT    NOT NULL DEFAULT '',
    zone                 TEXT    NOT NULL DEFAULT '',
    detection_type       TEXT    NOT NULL DEFAULT '',
    confidence           REAL    NOT NULL DEFAULT 0.0,
    reasons              TEXT    NOT NULL DEFAULT '',
    rules_fired          TEXT    NOT NULL DEFAULT '',
    facts                TEXT    NOT NULL DEFAULT '{}',
    actions              TEXT    NOT NULL DEFAULT '',
    camera_source        TEXT    NOT NULL DEFAULT '',
    snapshot_path        TEXT    NOT NULL DEFAULT '',
    reply                TEXT    NOT NULL DEFAULT '',
    replied_at           TEXT    NOT NULL DEFAULT '',
    telegram_status      TEXT    NOT NULL DEFAULT '',
    telegram_message_id  INTEGER
);
CREATE INDEX IF NOT EXISTS idx_events_timestamp
    ON events (timestamp DESC);
"""

VALID_REPLIES = {"Confirm", "False alarm"}


class DetectionDatabase:
    """Thread-safe-by-connection SQLite store for detections and alert events.

    Each method opens its own short-lived connection, so the background camera
    worker, alert manager and Streamlit dashboard can safely share one file.
    """

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_schema(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(SCHEMA)
            connection.executescript(EVENT_SCHEMA)

    # ------------------------------------------------------- detection history
    def log_detection(
        self,
        detection_type: str,
        confidence: float,
        camera_source: str,
        status: str,
        timestamp: str | None = None,
    ) -> int:
        """Insert one detection row and return its id."""
        if detection_type not in {"fire", "smoke"}:
            raise ValueError("detection_type must be 'fire' or 'smoke'")
        if timestamp is None:
            from src.utils import format_timestamp

            timestamp = format_timestamp()

        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                """
                INSERT INTO detections
                    (timestamp, detection_type, confidence, camera_source, status)
                VALUES (?, ?, ?, ?, ?)
                """,
                (timestamp, detection_type, float(confidence), camera_source, status),
            )
            return int(cursor.lastrowid)

    def get_history(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return the newest detections first."""
        safe_limit = max(1, int(limit))
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, timestamp, detection_type, confidence, camera_source, status
                FROM detections
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def count_detections(self) -> int:
        """Total number of logged detection events."""
        with closing(self._connect()) as connection:
            (count,) = connection.execute("SELECT COUNT(*) FROM detections").fetchone()
        return int(count)

    def count_by_type(self) -> dict[str, int]:
        """Counts of logged events per detection type."""
        counts = {"fire": 0, "smoke": 0}
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT detection_type, COUNT(*) AS n FROM detections GROUP BY detection_type"
            ).fetchall()
        for row in rows:
            counts[row["detection_type"]] = int(row["n"])
        return counts

    def clear_history(self) -> None:
        """Delete all detection records."""
        with closing(self._connect()) as connection, connection:
            connection.execute("DELETE FROM detections")

    # ---------------------------------------------------------- alert events
    def log_event(
        self,
        *,
        timestamp: str,
        level: str,
        event_type: str = "",
        zone: str = "",
        detection_type: str = "",
        confidence: float = 0.0,
        reasons: str = "",
        rules_fired: str = "",
        facts: dict[str, Any] | str = "{}",
        actions: str = "",
        camera_source: str = "",
        snapshot_path: str = "",
        telegram_status: str = "",
    ) -> int:
        """Insert one alert/log event and return its id."""
        if isinstance(facts, str):
            facts_json = facts
        else:
            facts_json = json.dumps(facts, ensure_ascii=False)
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                """
                INSERT INTO events
                    (timestamp, level, event_type, zone, detection_type, confidence,
                     reasons, rules_fired, facts, actions, camera_source,
                     snapshot_path, telegram_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    level,
                    event_type,
                    zone,
                    detection_type,
                    float(confidence),
                    reasons,
                    rules_fired,
                    facts_json,
                    actions,
                    camera_source,
                    snapshot_path,
                    telegram_status,
                ),
            )
            return int(cursor.lastrowid)

    def update_event_snapshot(self, event_id: int, snapshot_path: str) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "UPDATE events SET snapshot_path = ? WHERE id = ?",
                (str(snapshot_path), int(event_id)),
            )

    def update_event_telegram(
        self,
        event_id: int,
        status: str,
        message_id: int | None = None,
    ) -> None:
        with closing(self._connect()) as connection, connection:
            if message_id is None:
                connection.execute(
                    "UPDATE events SET telegram_status = ? WHERE id = ?",
                    (status, int(event_id)),
                )
            else:
                connection.execute(
                    """
                    UPDATE events
                    SET telegram_status = ?, telegram_message_id = ?
                    WHERE id = ?
                    """,
                    (status, int(message_id), int(event_id)),
                )

    def update_event_actions(self, event_id: int, actions: str) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "UPDATE events SET actions = ? WHERE id = ?",
                (actions, int(event_id)),
            )

    def record_event_reply(
        self,
        event_id: int,
        reply: str,
        replied_at: str | None = None,
    ) -> bool:
        """Store a user's Confirm/False-alarm reply. Returns False if no such event."""
        if reply not in VALID_REPLIES:
            raise ValueError("reply must be 'Confirm' or 'False alarm'")
        if replied_at is None:
            from src.utils import format_timestamp

            replied_at = format_timestamp()
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "UPDATE events SET reply = ?, replied_at = ? WHERE id = ?",
                (reply, replied_at, int(event_id)),
            )
            return cursor.rowcount > 0

    def get_event(self, event_id: int) -> dict[str, Any] | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM events WHERE id = ?", (int(event_id),)
            ).fetchone()
        return dict(row) if row is not None else None

    def get_events(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return the newest events first."""
        safe_limit = max(1, int(limit))
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, timestamp, level, event_type, zone, detection_type,
                       confidence, reasons, rules_fired, facts, actions,
                       camera_source, snapshot_path, reply, replied_at,
                       telegram_status, telegram_message_id
                FROM events
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def count_events(self) -> int:
        with closing(self._connect()) as connection:
            (count,) = connection.execute("SELECT COUNT(*) FROM events").fetchone()
        return int(count)

    def clear_events(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("DELETE FROM events")
