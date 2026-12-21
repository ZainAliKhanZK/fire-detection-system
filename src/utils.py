"""Shared helpers: timestamps, FPS measurement, frame annotation, JPEG encoding."""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime
from typing import TYPE_CHECKING, Iterable

import cv2

from src.zone import StoveZone

if TYPE_CHECKING:  # pragma: no cover - typing only
    from src.detection import Detection
    from src.status import SystemStatus

# BGR colours for OpenCV drawing.
BOX_COLORS = {
    "fire": (0, 60, 240),    # orange-red
    "smoke": (255, 176, 0),  # cyan-blue
    "person": (90, 210, 90), # green
}
LABEL_NAMES = {"fire": "FIRE", "smoke": "SMOKE", "person": "PERSON"}
ZONE_COLOR = (255, 200, 0)  # teal-ish BGR for the stove zone outline
STATUS_BGR = {
    "Normal": (80, 200, 80),
    "Warning": (0, 170, 255),
    "Danger": (0, 100, 255),
    "Critical": (0, 0, 230),
}


def format_timestamp(moment: datetime | None = None) -> str:
    """Local time in a sortable, human-readable format."""
    return (moment or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")


class FpsCounter:
    """Rolling-window frames-per-second estimate."""

    def __init__(self, window: int = 30) -> None:
        self._times: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._times) - 1) / elapsed


def annotate_frame(
    frame,
    detections: Iterable["Detection"],
    status: "SystemStatus | None" = None,
    fps: float | None = None,
    zone: StoveZone | None = None,
):
    """Return a copy of *frame* with zone outline, boxes, labels, status and FPS."""
    canvas = frame.copy()

    if zone is not None:
        zx1, zy1, zx2, zy2 = zone.pixel_rect(canvas.shape)
        # Translucent outline strip: draw on an overlay and blend lightly so
        # the area inside the stove zone stays clearly visible.
        overlay = canvas.copy()
        cv2.rectangle(overlay, (zx1, zy1), (zx2, zy2), ZONE_COLOR, -1)
        cv2.addWeighted(overlay, 0.10, canvas, 0.90, 0, canvas)
        cv2.rectangle(canvas, (zx1, zy1), (zx2, zy2), ZONE_COLOR, 2)
        zone_label = "STOVE ZONE (expected flame)"
        (zw, zh), _ = cv2.getTextSize(zone_label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        label_y = zy1 - 6 if zy1 - 6 - zh > 0 else min(zy2 + zh + 8, canvas.shape[0] - 4)
        cv2.putText(
            canvas,
            zone_label,
            (zx1 + 2, max(label_y, zh + 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            ZONE_COLOR,
            1,
            cv2.LINE_AA,
        )

    for detection in detections:
        color = BOX_COLORS.get(detection.class_name, (255, 255, 255))
        x1, y1, x2, y2 = detection.box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = (
            f"{LABEL_NAMES.get(detection.class_name, detection.class_name.upper())} "
            f"{detection.confidence * 100:.0f}%"
        )
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )
        label_top = max(y1, text_height + 8)
        cv2.rectangle(
            canvas,
            (x1, label_top - text_height - 8),
            (x1 + text_width + 10, label_top + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 5, label_top - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Top-left HUD strip with current status and FPS.
    status_value = getattr(status, "value", str(status)) if status is not None else "-"
    hud_text = f"Status: {status_value}"
    if fps is not None:
        hud_text += f"   |   FPS: {fps:.1f}"
    hud_color = STATUS_BGR.get(status_value, (235, 235, 235))

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], 34), (18, 18, 18), -1)
    canvas = cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0)
    cv2.putText(
        canvas,
        hud_text,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        hud_color,
        2,
        cv2.LINE_AA,
    )
    return canvas


def encode_frame_jpeg(frame, quality: int = 85) -> bytes:
    """Encode a BGR frame as JPEG bytes (used by the dashboard and snapshots)."""
    ok, buffer = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise RuntimeError("Could not encode frame as JPEG.")
    return bytes(buffer)
