"""Camera input handling for laptop webcams and wireless phone streams."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union
from urllib.parse import urlparse

import cv2

WEBCAM_LABEL = "Laptop Webcam"
MOBILE_LABEL = "Mobile Phone Camera"

SourceType = Union[int, str]


class CameraError(RuntimeError):
    """Raised for invalid camera settings (URL/index problems)."""


def normalize_stream_url(url: str) -> str:
    """Validate and tidy a phone camera stream URL.

    If the scheme is omitted (e.g. "192.168.1.50:8080/video"), http:// is added.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        raise CameraError("No phone camera URL was provided.")
    if "://" not in cleaned:
        cleaned = "http://" + cleaned
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in {"http", "https", "rtsp", "rtmp"} or not parsed.netloc:
        raise CameraError(
            "Invalid phone camera URL. Example: http://192.168.1.50:8080/video"
        )
    return cleaned


def parse_source(source: SourceType) -> SourceType:
    """Convert a source into an OpenCV webcam index (int) or stream/path (str)."""
    if isinstance(source, bool):
        raise CameraError("Camera source must be a webcam index or a stream URL.")
    if isinstance(source, int):
        if source < 0:
            raise CameraError("Webcam index cannot be negative.")
        return source
    text = str(source).strip()
    if not text:
        raise CameraError("Camera source is empty.")
    if text.isdigit():
        return int(text)
    return text


class CameraStream:
    """A small wrapper around cv2.VideoCapture with clear error messages."""

    def __init__(self, source: SourceType, label: str = "Camera") -> None:
        self.source = parse_source(source)
        self.label = label
        self._cap: cv2.VideoCapture | None = None
        self.last_error = ""
        # > 0 only for local video files, so playback is paced to their native FPS.
        self.frame_interval = 0.0

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> bool:
        """Open the camera/stream. Returns True on success."""
        self.release()
        self.last_error = ""
        try:
            if isinstance(self.source, int):
                cap = self._open_webcam(self.source)
            else:
                cap = self._open_stream(self.source)
        except Exception as exc:  # OpenCV can raise on odd URLs/backends
            cap = None
            self.last_error = f"Could not open camera: {exc}"

        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            if not self.last_error:
                if isinstance(self.source, int):
                    self.last_error = (
                        f"Webcam index {self.source} could not be opened. "
                        "Is a camera connected and not in use by another app?"
                    )
                else:
                    self.last_error = (
                        f"Could not connect to the camera stream at {self.source}. "
                        "Check the URL and that the phone is on the same Wi-Fi network."
                    )
            return False

        self._cap = cap
        self.frame_interval = 0.0
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low
        except Exception:
            pass
        try:
            if isinstance(self.source, str) and Path(self.source).is_file():
                native_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
                if 1.0 <= native_fps <= 240.0:
                    self.frame_interval = 1.0 / native_fps
        except Exception:
            self.frame_interval = 0.0
        return True

    @staticmethod
    def _open_webcam(index: int) -> cv2.VideoCapture:
        # DirectShow opens faster on Windows; fall back to the default backend.
        if os.name == "nt":
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(index)

    @staticmethod
    def _open_stream(url: str) -> cv2.VideoCapture:
        # Prefer FFmpeg for HTTP/RTSP streams and set short timeouts when
        # supported so an unreachable phone does not freeze the worker forever.
        params: list[int] = []
        open_timeout = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
        read_timeout = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
        if open_timeout is not None:
            params.extend([open_timeout, 4000])
        if read_timeout is not None:
            params.extend([read_timeout, 4000])

        if params:
            try:
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
                if cap.isOpened():
                    return cap
                cap.release()
            except Exception:
                pass
        try:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                return cap
            cap.release()
        except Exception:
            pass
        # Local test videos or unusual backends.
        return cv2.VideoCapture(url)

    def read(self):
        """Read one frame. Returns a BGR numpy array, or None on failure."""
        if not self.is_open:
            self.last_error = "Camera is not open."
            return None
        try:
            ok, frame = self._cap.read()
        except Exception as exc:
            self.last_error = f"Error reading frame: {exc}"
            return None
        if not ok or frame is None:
            return None
        return frame

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self.frame_interval = 0.0
