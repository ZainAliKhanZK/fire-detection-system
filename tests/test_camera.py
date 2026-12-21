"""Tests for camera source handling (without requiring physical hardware)."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from src.camera import CameraError, CameraStream, normalize_stream_url, parse_source


def test_parse_source_handles_webcam_indices():
    assert parse_source(0) == 0
    assert parse_source(2) == 2
    assert parse_source("1") == 1


def test_parse_source_handles_stream_urls_and_paths():
    url = "http://192.168.1.50:8080/video"
    assert parse_source(url) == url
    assert parse_source("  " + url + "  ") == url
    assert parse_source("sample.avi") == "sample.avi"


def test_parse_source_rejects_invalid_values():
    with pytest.raises(CameraError):
        parse_source("")
    with pytest.raises(CameraError):
        parse_source(-1)
    with pytest.raises(CameraError):
        parse_source(True)


def test_normalize_stream_url_adds_scheme():
    assert normalize_stream_url("192.168.1.50:8080/video") == "http://192.168.1.50:8080/video"
    assert normalize_stream_url("http://192.168.1.50:8080/video") == "http://192.168.1.50:8080/video"
    assert normalize_stream_url("rtsp://192.168.1.50:8554/live") == "rtsp://192.168.1.50:8554/live"


def test_normalize_stream_url_rejects_empty_or_bad_scheme():
    with pytest.raises(CameraError):
        normalize_stream_url("")
    with pytest.raises(CameraError):
        normalize_stream_url("ftp://192.168.1.50/video")
    with pytest.raises(CameraError):
        normalize_stream_url("http://")


def test_read_before_open_returns_none():
    stream = CameraStream("http://127.0.0.1:9/video")
    assert stream.read() is None
    assert "not open" in stream.last_error.lower()


def test_video_file_reports_native_fps_pacing_and_stream_has_none(tmp_path):
    video_path = tmp_path / "paced.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (160, 120)
    )
    assert writer.isOpened()
    for _ in range(10):
        writer.write(np.full((120, 160, 3), 80, dtype=np.uint8))
    writer.release()

    camera = CameraStream(str(video_path), "File")
    try:
        assert camera.open() is True, camera.last_error
        assert camera.frame_interval == pytest.approx(0.05, abs=0.01)
        assert camera.read() is not None
    finally:
        camera.release()
    assert camera.frame_interval == 0.0


def test_unreachable_local_file_reports_error():
    stream = CameraStream("definitely-not-a-real-video-file.xyz")
    assert stream.open() is False
    assert stream.last_error
    stream.release()


class _MjpegHandler(BaseHTTPRequestHandler):
    """Tiny local MJPEG server used to test the phone-camera code path."""

    def do_GET(self):
        if self.path != "/video":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            for _ in range(80):
                frame = np.zeros((120, 160, 3), dtype=np.uint8)
                frame[:] = (30, 40, 50)
                cv2.circle(frame, (80, 60), 20, (0, 0, 255), -1)
                ok, buffer = cv2.imencode(".jpg", frame)
                if not ok:
                    break
                data = buffer.tobytes()
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(data)).encode()
                    + b"\r\n\r\n"
                    + data
                    + b"\r\n"
                )
                self.wfile.flush()
                time.sleep(0.02)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        pass


def test_http_mjpeg_stream_can_be_opened_and_read():
    """The same HTTP MJPEG path used by phone IP-camera apps must work."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MjpegHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    camera = CameraStream(f"http://127.0.0.1:{port}/video", "Test Phone Stream")
    try:
        assert camera.open() is True, camera.last_error
        frame = camera.read()
        assert frame is not None
        assert frame.shape == (120, 160, 3)
    finally:
        camera.release()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
