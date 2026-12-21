"""Minimal HTTP server that serves the latest annotated JPEG for the live feed.

Why this exists
---------------
Rendering the live video through ``st.image`` inside a fast-refreshing
fragment registers a new in-memory media file for every published frame.
Streamlit's media manager garbage-collects the previous URLs while the
browser may still be fetching them, so the ``<img>`` intermittently hits
404 and the video "disappears". Hundreds of orphaned ``/media/`` requests
also make the whole app laggy.

This module instead exposes ONE stable URL (``GET /frame``) that always
returns the newest annotated JPEG from the running detection service. The
dashboard embeds a small self-refreshing ``<img>``, completely bypassing
the media manager: no fragment reruns for the video, no orphaned files,
no disappearing frames.
"""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

# Callable returning the newest JPEG bytes (or None if no frame yet).
FrameGetter = Callable[[], "bytes | None"]

# HTML page for the live feed player. The <img> pulls /frame (same origin)
# and re-sets its src every 500 ms so the browser picks up the newest frame
# without any cache interference.
PLAYER_HTML = """<!DOCTYPE html>
<html>
<head><title>Live feed</title></head>
<body style="margin:0;">
  <img id="live-frame" src="/frame" style="max-width:100%;height:auto;display:none;">
  <script>
    (function() {
      var img = document.getElementById('live-frame');
      img.addEventListener('load', function() { img.style.display = 'block'; });
      img.addEventListener('error', function() { img.style.display = 'none'; });
      var n = 0;
      function tick() { img.src = '/frame?t=' + (n++); }
      tick();
      setInterval(tick, 500);
    })();
  </script>
</body>
</html>
"""


class _LiveRequestHandler(BaseHTTPRequestHandler):
    """Serves ``/frame`` (latest JPEG) and ``/player`` (self-refreshing page)."""

    server_version = "FireSmokeLiveView/1.0"

    def do_GET(self) -> None:  # noqa: N802 - http.server API naming
        path = self.path.split("?", 1)[0]
        if path == "/player":
            self._reply(200, PLAYER_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path not in ("/frame", "/frame.jpg"):
            self._reply(404, b"not found", "text/plain; charset=utf-8")
            return
        get_frame = getattr(self.server, "get_frame", None)
        data = get_frame() if callable(get_frame) else None
        if data is None:
            self._reply(503, b"no frame available yet", "text/plain; charset=utf-8")
            return
        self._reply(200, data, "image/jpeg")

    def _reply(self, status: int, body: bytes, content_type: str) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            # Never let the browser or an intermediary cache the live frame.
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.end_headers()
            self.wfile.write(body)
        except Exception:  # client closed early - nothing to do
            pass

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Keep the console quiet; the live view polls several times a second."""


class LiveViewServer:
    """Serve ``GET /frame`` with the newest JPEG returned by *get_frame*.

    The server binds to an ephemeral port (port 0) so several dashboards can
    run on one machine without collisions, and listens on all interfaces so
    the feed also works when the dashboard is opened from another device on
    the same Wi-Fi (the embedded player resolves the host from the page URL).
    """

    def __init__(self, get_frame: FrameGetter, host: str = "") -> None:
        self._get_frame = get_frame
        self._host = host
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def port(self) -> int:
        """The bound port, or 0 when the server is not running."""
        with self._lock:
            return self._httpd.server_address[1] if self._httpd else 0

    @property
    def running(self) -> bool:
        with self._lock:
            return self._httpd is not None

    def start(self) -> int:
        """Start serving and return the chosen port."""
        with self._lock:
            if self._httpd is not None:
                return self._httpd.server_address[1]
            httpd = ThreadingHTTPServer((self._host, 0), _LiveRequestHandler)
            httpd.daemon_threads = True
            httpd.get_frame = self._get_frame  # handler reads this attribute
            self._httpd = httpd
        self._thread = threading.Thread(
            target=httpd.serve_forever,
            name="fire-smoke-live-view",
            daemon=True,
        )
        self._thread.start()
        return httpd.server_address[1]

    def stop(self, timeout: float = 2.0) -> None:
        """Stop serving. Safe to call more than once."""
        with self._lock:
            httpd, self._httpd = self._httpd, None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(max(0.0, timeout))
