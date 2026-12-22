"""Streamlit dashboard for the camera-based Fire & Smoke Detection System.

Run from the project root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st
from src.webcam import start_webcam

from src.alerts import AlertConfig, AlertManager
from src.camera import MOBILE_LABEL, WEBCAM_LABEL, CameraError, CameraStream, normalize_stream_url
from src.config import get_settings
from src.database import DetectionDatabase
from src.detection import FireSmokeDetector, ModelError, PersonDetector, limit_torch_threads
from src.knowledge_base import FACT_LABELS, SENSOR_ONLY_RULES_NOT_ACTIVE
from src.live_server import LiveViewServer
from src.reasoning import RuleConfig
from src.stream import DetectionService, StreamSnapshot
from src.telegram_bot import TelegramClient, TelegramError
from src.zone import StoveZone, ZoneError, clear_zone, load_zone, save_zone

st.set_page_config(
    page_title="Fire & Smoke Detection",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)



# --------------------------------------------------------------------------- CSS
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.8rem; padding-bottom: 2.5rem; max-width: 1400px; }
      div[data-testid="stMetric"] {
          background: rgba(127, 127, 127, 0.08);
          border: 1px solid rgba(127, 127, 127, 0.18);
          border-radius: 0.75rem;
          padding: 0.75rem 0.9rem;
      }
      .status-banner {
          border-radius: 0.85rem;
          padding: 1rem 1.3rem;
          color: #ffffff;
          margin: 0.35rem 0 1rem 0;
          box-shadow: 0 6px 18px rgba(0, 0, 0, 0.12);
      }
      .status-banner .status-level { font-size: 1.45rem; font-weight: 700; letter-spacing: 0.01em; }
      .status-banner .status-desc { font-size: 0.98rem; opacity: 0.95; margin-top: 2px; }
      .video-placeholder {
          border: 1.5px dashed rgba(127, 127, 127, 0.45);
          border-radius: 0.85rem;
          min-height: 380px;
          display: flex;
          align-items: center;
          justify-content: center;
          text-align: center;
          padding: 2rem;
          color: #94a3b8;
          font-size: 1.02rem;
          background: rgba(127, 127, 127, 0.05);
      }
      .conn-pill {
          display: inline-block;
          padding: 0.25rem 0.7rem;
          border-radius: 999px;
          font-size: 0.82rem;
          font-weight: 600;
          margin-bottom: 0.6rem;
      }
      .conn-ok { background: rgba(22, 163, 74, 0.15); color: #16a34a; border: 1px solid rgba(22, 163, 74, 0.35); }
      .conn-bad { background: rgba(220, 38, 38, 0.15); color: #dc2626; border: 1px solid rgba(220, 38, 38, 0.35); }
      .conn-idle { background: rgba(100, 116, 139, 0.15); color: #64748b; border: 1px solid rgba(100, 116, 139, 0.35); }
      .conn-wait { background: rgba(217, 119, 6, 0.15); color: #d97706; border: 1px solid rgba(217, 119, 6, 0.35); }
    </style>
    """,
    unsafe_allow_html=True,
)

settings = get_settings()
# Keep torch's CPU thread pool small so inference does not fight the
# capture/display threads for cores (TORCH_NUM_THREADS=0 -> auto, max 4).
limit_torch_threads(settings.torch_num_threads)
if "service" not in st.session_state:
    st.session_state["service"] = None

# Open the history database once per browser session. Its methods use
# short-lived connections, so the worker thread can safely share the file.
if "database" not in st.session_state:
    try:
        st.session_state["database"] = DetectionDatabase(settings.database_path)
        st.session_state["database_error"] = ""
    except Exception as exc:
        st.session_state["database"] = None
        st.session_state["database_error"] = f"Could not open detection history: {exc}"

# Load the saved stove zone once per browser session.
if "stove_zone" not in st.session_state:
    try:
        st.session_state["stove_zone"] = load_zone(settings.stove_zone_path)
        st.session_state["zone_error"] = ""
    except ZoneError as exc:
        st.session_state["stove_zone"] = None
        st.session_state["zone_error"] = str(exc)

# Reset the zone number inputs before they are instantiated on the next run
# (Streamlit does not allow changing widget-backed state after creation).
if st.session_state.pop("_reset_zone_inputs", False):
    for _zone_key, _zone_default in zip(
        ("zone_x1", "zone_y1", "zone_x2", "zone_y2"), (25.0, 25.0, 75.0, 80.0)
    ):
        st.session_state[_zone_key] = _zone_default

telegram_configured = bool(settings.telegram_bot_token and settings.telegram_chat_id)
person_model_available = settings.person_model_path.exists()


def _get_frame_cell() -> dict:
    """Return the mutable cell that holds the current service.

    The cell is stored in session_state so it survives script reruns
    (module-level variables are re-created on every rerun).
    """
    if "live_frame_cell" not in st.session_state:
        st.session_state["live_frame_cell"] = {"service": None}
    return st.session_state["live_frame_cell"]


def _get_live_frame(cell: dict) -> bytes | None:
    """Return the newest annotated JPEG from the service in *cell*.

    Used by the built-in live view server (``/frame``) so the browser can
    fetch the latest frame without going through Streamlit's media manager.
    """
    service = cell.get("service")
    if service is None:
        return None
    try:
        return service.get_snapshot().frame_jpeg
    except Exception:
        return None


def _ensure_live_view() -> int | None:
    """Start the /frame HTTP server once per session; return its port."""
    if "live_view_port" in st.session_state:
        return st.session_state["live_view_port"]
    cell = _get_frame_cell()
    server = LiveViewServer(lambda: _get_live_frame(cell))
    port = server.start()
    st.session_state["live_view_port"] = port
    st.session_state["live_view_server"] = server
    return port


_ensure_live_view()



# st.title("Fire Detection System")

# start_webcam()

webcam_ctx = start_webcam()


# ----------------------------------------------------------------------- Sidebar
with st.sidebar:
    st.header("🎛️ Camera controls")
    

    current_service = st.session_state.get("service")
    running = bool(current_service is not None and current_service.is_running)

    source_options = [WEBCAM_LABEL, MOBILE_LABEL, "Recorded video", "Picture capture"]
    default_source_index = {
        "webcam": 0,
        "mobile": 1,
        "recorded_video": 2,
        "picture": 3,
    }.get(settings.default_camera_source, 0)
    selected_source = st.radio(
        "Camera source",
        options=source_options,
        index=default_source_index,
        disabled=running,
        key="camera_source_radio",
    )

    phone_url = ""
    video_file = None
    webcam_index = int(settings.webcam_index)
    if selected_source == WEBCAM_LABEL:
        webcam_index = st.number_input(
            "Webcam index",
            min_value=0,
            max_value=10,
            value=int(settings.webcam_index),
            step=1,
            disabled=running,
            help="0 = built-in laptop webcam. Try 1 or 2 for a USB/external camera.",
        )
        st.caption("Uses this laptop's built-in or USB webcam.")
    elif selected_source == MOBILE_LABEL:
        phone_url = st.text_input(
            "Phone stream URL",
            value=settings.mobile_stream_url,
            placeholder="http://192.168.1.50:8080/video",
            disabled=running,
            help="Paste the video stream URL shown by the IP camera app on your phone.",
        )
        with st.expander("📱 How to connect your phone camera"):
            st.markdown(
                """
1. Connect **the phone and this laptop to the same Wi-Fi network**.
2. **Android:** install the free **IP Webcam** app from Google Play, open it, and tap **Start server**.
3. **iPhone:** use any free IP-camera app that exposes an **MJPEG or RTSP** stream URL, and start its server.
4. The app shows an address such as `http://192.168.1.50:8080/video` (IP Webcam uses port `8080`, path `/video`). Paste the **full video stream URL** here — not a browser page.
5. Press **Start camera** below. The phone should stay on the same Wi-Fi and keep its screen on.
6. If it cannot connect, check the IP/port, allow camera access through the phone's firewall, and make sure the phone and laptop are not on separate guest networks.

No separate mobile app needs to be developed — any app that provides a stream URL works.
                """
            )
        if st.button("Test phone stream URL", disabled=running):
            if not phone_url.strip():
                st.caption("❌ Enter a phone stream URL first.")
            else:
                try:
                    test_stream = CameraStream(phone_url)
                    if test_stream.open():
                        st.caption("✅ Connected to the phone stream.")
                        test_stream.release()
                    else:
                        st.caption(f"❌ Could not connect: {test_stream.last_error}")
                except Exception as exc:
                    st.caption(f"❌ Error: {exc}")
    elif selected_source == "Recorded video":
        video_file = st.file_uploader(
            "Upload recorded video",
            type=["mp4", "avi", "mov", "mkv"],
            help="Select a video file to test the detection model.",
            disabled=running,
        )
        if video_file is not None:
            st.caption(f"Selected: {video_file.name} ({video_file.size // 1024} KB)")
    elif selected_source == "Picture capture":
        st.caption(
            "Captures one still photo from the webcam every N seconds and runs "
            "the full detection + rules on it. Much lighter than video — no "
            "FPS drop, no lag."
        )
        picture_interval = st.number_input(
            "Capture interval (seconds)",
            min_value=1,
            max_value=300,
            value=int(settings.picture_interval),
            step=1,
            disabled=running,
            help="How often to grab a photo for detection (default 5 s).",
        )
    if selected_source != "Picture capture":
        picture_interval = float(settings.picture_interval)

    st.divider()
    st.subheader("Detection settings")
    confidence_threshold = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(settings.confidence_threshold),
        step=0.05,
        disabled=running,
        help="Detections below this confidence are ignored. Lower = more sensitive.",
    )
    sample_every = int(
        st.number_input(
            "Rule sampling interval (frames)",
            min_value=1,
            max_value=60,
            value=int(settings.sample_every),
            step=1,
            disabled=running,
            key="sample_every_input",
            help=(
                "The live feed updates at camera rate. The fire/smoke and person "
                "models run on the newest frame; the person model and the "
                "voting/flicker rules run on every Nth AI-processed frame "
                "(default 5)."
            ),
        )
    )
    st.caption(
        f"Live feed runs at camera rate. Fire/smoke model input "
        f"{settings.image_size}px, person model input "
        f"{settings.person_image_size}px; rule window uses every Nth AI frame."
    )

    # --- Stove zone ---------------------------------------------------------
    st.divider()
    st.subheader("🔥 Stove zone")
    st.caption(
        "Flame whose box centre is inside this rectangle is treated as expected "
        "(stove) flame; everything else is unexpected flame. Coordinates are "
        "percentages of the camera frame."
    )
    saved_zone: StoveZone | None = st.session_state.get("stove_zone")
    zone_error: str = st.session_state.get("zone_error", "")
    if zone_error:
        st.error(f"Saved stove zone could not be loaded: {zone_error}")

    default_coords = (
        (saved_zone.x1 * 100.0, saved_zone.y1 * 100.0, saved_zone.x2 * 100.0, saved_zone.y2 * 100.0)
        if saved_zone is not None
        else (25.0, 25.0, 75.0, 80.0)
    )
    for key, default in zip(
        ("zone_x1", "zone_y1", "zone_x2", "zone_y2"), default_coords
    ):
        if key not in st.session_state:
            st.session_state[key] = round(float(default), 1)

    zone_disabled = running
    zc1, zc2 = st.columns(2)
    with zc1:
        zone_x1 = st.number_input("Left X1 (%)", 0.0, 100.0, step=1.0, key="zone_x1", disabled=zone_disabled)
        zone_x2 = st.number_input("Right X2 (%)", 0.0, 100.0, step=1.0, key="zone_x2", disabled=zone_disabled)
    with zc2:
        zone_y1 = st.number_input("Top Y1 (%)", 0.0, 100.0, step=1.0, key="zone_y1", disabled=zone_disabled)
        zone_y2 = st.number_input("Bottom Y2 (%)", 0.0, 100.0, step=1.0, key="zone_y2", disabled=zone_disabled)

    save_col, clear_col = st.columns(2)
    save_zone_clicked = save_col.button(
        "💾 Save zone", disabled=zone_disabled, width="stretch"
    )
    clear_zone_clicked = clear_col.button(
        "🗑️ Clear zone", disabled=zone_disabled or saved_zone is None, width="stretch"
    )

    if saved_zone is not None:
        st.caption(
            f"Active zone: X {saved_zone.x1 * 100:.0f}%–{saved_zone.x2 * 100:.0f}%, "
            f"Y {saved_zone.y1 * 100:.0f}%–{saved_zone.y2 * 100:.0f}%."
        )
    else:
        st.warning(
            "No stove zone set: every flame is treated as **outside the stove zone** "
            "(Danger, D1). Save a zone to enable the stove-attendance rules."
        )
    if person_model_available:
        st.caption(f"Person model: `{settings.person_model_path.name}` available ✓")
    else:
        st.caption(
            f"Person model: `{settings.person_model_path.name}` **missing** — "
            "attendance rules need it (`python scripts/download_model.py`)."
        )

    if save_zone_clicked:
        try:
            candidate = StoveZone(
                x1=float(zone_x1) / 100.0,
                y1=float(zone_y1) / 100.0,
                x2=float(zone_x2) / 100.0,
                y2=float(zone_y2) / 100.0,
            )
            save_zone(settings.stove_zone_path, candidate)
            st.session_state["stove_zone"] = candidate
            st.session_state["zone_error"] = ""
            st.session_state["zone_message"] = "Stove zone saved."
            st.rerun()
        except (ZoneError, OSError) as exc:
            st.error(f"Could not save stove zone: {exc}")
    if clear_zone_clicked:
        clear_zone(settings.stove_zone_path)
        st.session_state["stove_zone"] = None
        st.session_state["zone_error"] = ""
        st.session_state["zone_message"] = "Stove zone cleared."
        st.session_state["_reset_zone_inputs"] = True
        st.rerun()
    zone_message = st.session_state.pop("zone_message", "")
    if zone_message:
        st.success(zone_message)

    st.caption("Stop the camera to change the source, thresholds, sampling or zone.")

    # --- Start / Stop -------------------------------------------------------
    st.divider()
    button_left, button_right = st.columns(2)
    with button_left:
        start_clicked = st.button(
            "▶ Start camera",
            type="primary",
            disabled=running,
            width="stretch",
        )
    with button_right:
        stop_clicked = st.button(
            "⏹ Stop camera",
            disabled=not running,
            width="stretch",
        )

    # --- Telegram -----------------------------------------------------------
    st.divider()
    st.subheader("📨 Telegram alerts")
    if telegram_configured:
        st.markdown('<span class="conn-pill conn-ok">● Configured</span>', unsafe_allow_html=True)
        st.caption(
            f"Cooldown {settings.telegram_cooldown_seconds:.0f}s; Critical repeats "
            f"every {settings.critical_repeat_seconds:.0f}s until you press "
            "Confirm / False alarm."
        )
        test_clicked = st.button("Send test message", width="stretch")
        if test_clicked:
            try:
                TelegramClient(
                    settings.telegram_bot_token,
                    settings.telegram_chat_id,
                    base_url=settings.telegram_api_base,
                    timeout=settings.telegram_timeout,
                ).send_message("✅ Fire & Smoke Detection System test message.")
                st.success("Test message sent to Telegram.")
            except TelegramError as exc:
                st.error(f"Telegram test failed: {exc}")
    else:
        st.markdown('<span class="conn-pill conn-idle">● Not configured</span>', unsafe_allow_html=True)
        st.caption(
            "Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` to send "
            "alert photos with Confirm / False alarm buttons. Without them the "
            "rules still run and events are still logged."
        )

    st.divider()
    st.caption(f"Fire/smoke model: `{settings.model_path.name}`")
    st.caption("Camera + rule engine + Telegram. No physical sensors or ESP32 required.")

# ------------------------------------------------------------------ Start / Stop
if start_clicked:
    try:
        # Stop any existing service to ensure a clean state
        # (e.g. after switching camera source while previously running).
        existing_service = st.session_state.get("service")
        if existing_service is not None and existing_service.is_running:
            existing_service.stop()
        # Resolve the camera source and mode.
        picture_capture_interval: float | None = None
        if selected_source == WEBCAM_LABEL:
            source = int(webcam_index)
            camera_label = WEBCAM_LABEL
        elif selected_source == "Recorded video":
            if video_file is None:
                raise CameraError("No video file selected.")
            # Save the upload to a temp file and stream it like a camera.
            import os
            import tempfile

            t = tempfile.NamedTemporaryFile(
                delete=False, suffix=os.path.splitext(video_file.name)[1]
            )
            t.write(video_file.read())
            t.close()
            source = t.name
            camera_label = "Recorded video"
        elif selected_source == "Picture capture":
            source = int(webcam_index)
            camera_label = "Picture capture"
            picture_capture_interval = max(1.0, float(picture_interval))
        else:
            source = normalize_stream_url(phone_url)
            camera_label = MOBILE_LABEL

        zone: StoveZone | None = st.session_state.get("stove_zone")
        detector = FireSmokeDetector(
            settings.model_path,
            confidence_threshold=float(confidence_threshold),
            iou_threshold=settings.iou_threshold,
            image_size=settings.image_size,
        )

        person_detector: PersonDetector | None = None
        if zone is not None:
            # The stove-attendance rules (N1/N2/W1/R6) are only safe when a
            # person detector is available, so require it when a zone is set.
            if not person_model_available:
                raise ModelError(
                    "A stove zone is configured, but the person model weights are "
                    f"missing: {settings.person_model_path}\n"
                    "Download them with:\n  python scripts/download_model.py"
                )
            person_detector = PersonDetector(
                settings.person_model_path,
                confidence_threshold=settings.person_confidence_threshold,
                iou_threshold=settings.iou_threshold,
                image_size=settings.person_image_size,
            )

        database = st.session_state.get("database")
        if database is None:
            database = DetectionDatabase(settings.database_path)
            st.session_state["database"] = database
            st.session_state["database_error"] = ""

        telegram_client: TelegramClient | None = None
        if telegram_configured:
            telegram_client = TelegramClient(
                settings.telegram_bot_token,
                settings.telegram_chat_id,
                base_url=settings.telegram_api_base,
                timeout=settings.telegram_timeout,
            )
        alert_manager = AlertManager(
            telegram_client,
            database,
            AlertConfig(
                cooldown_seconds=settings.telegram_cooldown_seconds,
                critical_repeat_seconds=settings.critical_repeat_seconds,
                retry_seconds=settings.telegram_retry_seconds,
                poll_interval=settings.telegram_poll_interval,
                snapshot_quality=settings.jpeg_quality,
                camera_offline_seconds=settings.camera_offline_seconds,
            ),
            snapshot_dir=settings.snapshot_dir,
        )
        rule_config = RuleConfig(
            vote_window=settings.vote_window,
            vote_min_hits=settings.vote_min_hits,
            grow_ratio=settings.grow_ratio,
            flicker_min=settings.flicker_min,
            person_margin_px=settings.person_margin_px,
            no_person_seconds=settings.no_person_seconds,
        )
        new_service = DetectionService(
            source=source,
            camera_label=camera_label,
            detector=detector,
            database=database,
            log_cooldown=settings.event_log_cooldown,
            jpeg_quality=settings.jpeg_quality,
            person_detector=person_detector,
            zone=zone,
            rule_config=rule_config,
            alert_manager=alert_manager,
            sample_every=sample_every,
            camera_offline_seconds=settings.camera_offline_seconds,
            picture_capture_interval=picture_capture_interval,
            display_fps=settings.display_fps,
        )
        new_service.start()
        st.session_state["service"] = new_service
        _get_frame_cell()["service"] = new_service
        st.rerun()
    except (CameraError, ModelError, ZoneError) as exc:
        st.error(str(exc))
    except Exception as exc:  # keep the UI usable on unexpected startup errors
        st.error(f"Could not start the camera: {exc}")

if stop_clicked:
    service_to_stop = st.session_state.get("service")
    if service_to_stop is not None:
        service_to_stop.stop()
    _get_frame_cell()["service"] = None
    live_view_server = st.session_state.pop("live_view_server", None)
    if live_view_server is not None:
        live_view_server.stop()
    st.rerun()

# ------------------------------------------------------------------------- Header
st.title("🔥 Fire & Smoke Detection System")
st.caption(
    "Camera monitoring • Pretrained YOLOv8n fire/smoke + person models • "
    "Camera-side KRR rules + Telegram alerts"
)


# ------------------------------------------------------------------ Live sections
# Status and activity fragments refresh on their own schedule. The live
# feed is NOT a fast fragment: it renders a self-refreshing player that
# pulls frames from the built-in /frame endpoint (see src/live_server.py),
# so no fragment reruns flood Streamlit's media pipeline with orphaned
# /media/ URLs (the "laggy, disappearing video" bug).
STATUS_REFRESH_SECONDS = 0.5
ACTIVITY_REFRESH_SECONDS = 0.75


def _live_state() -> tuple[object | None, StreamSnapshot, bool, bool]:
    service = st.session_state.get("service")
    snapshot: StreamSnapshot = (
        service.get_snapshot() if service is not None else StreamSnapshot()
    )
    running_now = bool(service is not None and service.is_running)
    camera_live = running_now and snapshot.camera_connected
    return service, snapshot, running_now, camera_live


def _read_counts() -> tuple[DetectionDatabase | None, str, int, int]:
    database: DetectionDatabase | None = st.session_state.get("database")
    db_error: str = st.session_state.get("database_error", "")
    total_detections = 0
    total_events = 0
    if database is not None:
        try:
            total_detections = database.count_detections()
            total_events = database.count_events()
        except Exception as exc:
            db_error = f"Could not read detection history: {exc}"
    elif not db_error:
        db_error = "Detection history is unavailable."
    return database, db_error, total_detections, total_events


def _render_live_player() -> None:
    """Embed the self-refreshing live player served by the /frame server.

    The player page (``GET /player`` on the live view server) contains an
    <img> that pulls ``/frame`` (same origin) and re-sets its src every
    500 ms. Using st.iframe avoids st.components.v1.html (deprecated).
    """
    port = st.session_state.get("live_view_port")
    if not port:
        return
    src = f"http://127.0.0.1:{port}/player"
    st.iframe(src=src, height=420)


@st.fragment(run_every=STATUS_REFRESH_SECONDS)
def render_summary() -> None:
    service, snapshot, running_now, camera_live = _live_state()
    live = camera_live and snapshot.status is not None
    _database, _db_error, total_detections, _total_events = _read_counts()

    # --- Status banner -------------------------------------------------------
    if live:
        status = snapshot.status
        banner = (
            f'<div class="status-banner" style="background:{status.color};">'
            f'<div class="status-level">{status.icon} {status.level.value}</div>'
            f'<div class="status-desc">{status.description}</div>'
            "</div>"
        )
    elif camera_live:
        banner = (
            '<div class="status-banner" style="background:#475569;">'
            '<div class="status-level">🔎 Evaluating camera…</div>'
            '<div class="status-desc">Collecting sampled frames for the voting '
            "window before the first rule decision.</div>"
            "</div>"
        )
    elif running_now:
        message = snapshot.camera_message or "Connecting..."
        headline = (
            "Camera disconnected"
            if snapshot.camera_message == "Disconnected"
            else "Connecting to camera..."
        )
        banner = (
            '<div class="status-banner" style="background:#475569;">'
            f'<div class="status-level">📡 {headline}</div>'
            f'<div class="status-desc">{message} — {snapshot.camera_label}</div>'
            "</div>"
        )
    else:
        banner = (
            '<div class="status-banner" style="background:#475569;">'
            '<div class="status-level">⏸️ System idle</div>'
            '<div class="status-desc">Choose a camera source in the sidebar and press '
            "<b>Start camera</b> to begin monitoring.</div>"
            "</div>"
        )
    st.markdown(banner, unsafe_allow_html=True)

    # --- Metric cards --------------------------------------------------------
    if live:
        status_text = snapshot.status.level.value
        fire_text = "Detected" if snapshot.status.fire_detected else "Not detected"
        smoke_text = "Detected" if snapshot.status.smoke_detected else "Not detected"
        confidence_text = f"{snapshot.status.max_confidence:.0%}"
    else:
        status_text = fire_text = smoke_text = confidence_text = "—"

    metric_cols = st.columns(5)
    metric_cols[0].metric("System Status", status_text)
    metric_cols[1].metric("Fire", fire_text)
    metric_cols[2].metric("Smoke", smoke_text)
    metric_cols[3].metric("Peak Confidence", confidence_text)
    metric_cols[4].metric("Total Detections", f"{total_detections}")


def render_live_feed() -> None:
    _service, snapshot, running_now, _camera_live = _live_state()
    st.subheader("📹 Live camera feed")
    if running_now:
        # The self-refreshing player pulls the latest frame from the
        # built-in /frame endpoint. Until the first frame arrives the
        # endpoint returns 503 and the image stays hidden.
        if st.session_state.get("live_view_port"):
            _render_live_player()
        else:
            st.markdown(
                f'<div class="video-placeholder">📡 Waiting for video from '
                f"<b>{snapshot.camera_label}</b>...<br>"
                "If a phone camera is selected, check that the phone and laptop are on "
                "the same Wi-Fi network and that the stream URL is correct.</div>",
                unsafe_allow_html=True,
            )
            if snapshot.last_error:
                st.error(snapshot.last_error)
    else:
        st.markdown(
            '<div class="video-placeholder">📷 Camera is stopped.<br>'
            "Select <b>Laptop Webcam</b> or <b>Mobile Phone Camera</b> in the sidebar "
            "and press <b>Start camera</b>.</div>",
            unsafe_allow_html=True,
        )


@st.fragment(run_every=STATUS_REFRESH_SECONDS)
def render_info_panel() -> None:
    service, snapshot, running_now, camera_live = _live_state()
    live = camera_live and snapshot.status is not None

    st.subheader("📋 Current reading")
    if live:
        pill = '<span class="conn-pill conn-ok">● Connected</span>'
    elif running_now:
        pill = '<span class="conn-pill conn-bad">● Disconnected / connecting</span>'
    else:
        pill = '<span class="conn-pill conn-idle">● Idle</span>'
    st.markdown(pill, unsafe_allow_html=True)

    alert_status = service.get_alert_status() if service is not None else None

    if live:
        status = snapshot.status
        st.markdown("**Why this status**")
        for reason in status.reasons:
            st.markdown(f"- {reason}")

        if status.rules_fired:
            st.markdown(
                "**Rules fired:** " + " · ".join(f"`{rid}`" for rid in status.rules_fired)
            )
        else:
            st.caption("No rule fired in this window.")

        if status.alert_level is None:
            st.caption(
                "No alert level rule fired — logged only (T1)."
            )

        with st.expander("🧠 Facts in this window (three-valued logic)"):
            fact_rows = [
                {
                    "Fact": FACT_LABELS.get(token, token),
                    "State": state,
                }
                for token, state in status.facts.items()
            ]
            if fact_rows:
                st.dataframe(
                    pd.DataFrame(fact_rows),
                    hide_index=True,
                    width="stretch",
                )
            st.caption(
                "Sensor facts are **Unknown** in this build (no physical sensor "
                "unit), so rules that require a sensor never fire."
            )

        st.markdown("**Raw model boxes in this frame**")
        if snapshot.detections:
            for detection in snapshot.detections:
                icon = "🔥" if detection.class_name == "fire" else "💨"
                st.markdown(
                    f"{icon} **{detection.class_name.title()}** — "
                    f"{detection.confidence:.0%} confidence"
                )
            st.caption(
                "Boxes are accepted as facts only after the voting and "
                "flicker checks."
            )
        else:
            st.caption("No fire or smoke box in this frame.")

        person_state = status.facts.get("person_near", "Unknown")
        st.markdown(
            f"**Person near stove zone:** {person_state}"
            + (
                " (stove zone not set; attendance rules inactive)"
                if snapshot.zone is None
                else ""
            )
        )

        st.markdown("**Stream info**")
        st.markdown(
            f"- **Camera:** {snapshot.camera_label}\n"
            f"- **Live feed FPS:** {snapshot.fps:.1f}\n"
            f"- **AI inference FPS:** {snapshot.inference_fps:.1f}\n"
            f"- **Frames displayed:** {snapshot.frames_processed}\n"
            f"- **AI frames processed:** {snapshot.ai_frames_processed}\n"
            f"- **Decision samples:** {snapshot.samples_processed} "
            f"(every {snapshot.sample_every} AI frames)\n"
            f"- **Last update:** {snapshot.updated_at or '—'}"
        )

        if alert_status is not None:
            if not alert_status.get("configured"):
                telegram_text = "Not configured (events logged only)"
            elif not alert_status.get("enabled"):
                telegram_text = "Client disabled"
            else:
                telegram_text = (
                    f"Enabled — polling: {'yes' if alert_status.get('online') else 'starting'}, "
                    f"pending: {alert_status.get('pending_jobs', 0)}, "
                    f"Critical reminder: {'active' if alert_status.get('critical_repeating') else 'no'}"
                )
                if alert_status.get("last_error"):
                    telegram_text += f" — error: {alert_status['last_error']}"
            st.markdown(f"**Telegram:** {telegram_text}")

    elif running_now and snapshot.camera_connected:
        st.caption(
            "Camera connected. Waiting for enough sampled frames "
            f"(every {snapshot.sample_every}th AI frame, 3 of the last 5 needed) "
            "before the first rule decision."
        )
        st.markdown(
            f"- **Camera:** {snapshot.camera_label}\n"
            f"- **Live feed FPS:** {snapshot.fps:.1f}\n"
            f"- **AI inference FPS:** {snapshot.inference_fps:.1f}\n"
            f"- **Frames displayed:** {snapshot.frames_processed}\n"
            f"- **AI frames processed:** {snapshot.ai_frames_processed}\n"
            f"- **Decision samples:** {snapshot.samples_processed}\n"
            f"- **Last update:** {snapshot.updated_at or '—'}"
        )
    elif running_now:
        st.caption(
            "The system is trying to open the camera. The status will update "
            "automatically once the first frame arrives."
        )
        st.markdown(
            f"- **Camera:** {snapshot.camera_label}\n"
            "- **State:** Not connected yet"
        )
    else:
        st.caption(
            "Live status, fire/smoke facts, confidence and rule explanations will "
            "appear here after the camera starts."
        )

    with st.expander("ℹ️ Rules active in this camera-only build"):
        st.caption(
            "Implemented from the report's Appendix A: O1–O2, E1, C1–C3, C6–C7, "
            "R5–R7, R11, N1–N2, W1–W2, D1–D2, K1–K2 (K2 inactive), H1, and action "
            "rules T1–T2, T4–T8. Sensor facts stay Unknown."
        )
        st.caption("Not active without physical sensors:")
        for item in SENSOR_ONLY_RULES_NOT_ACTIVE:
            st.markdown(f"- {item}")


@st.fragment(run_every=ACTIVITY_REFRESH_SECONDS)
def render_activity() -> None:
    database, db_error, total_detections, total_events = _read_counts()

    # --- Event log (rule decisions + Telegram replies) -----------------------
    st.divider()
    event_title_col, event_limit_col = st.columns([3, 1])
    with event_title_col:
        st.subheader("🚨 Alert & rule event log")
        st.caption(
            "Rule decisions stored in the SQLite `events` table: level, reasons, "
            "rules fired, snapshot path and any Telegram Confirm / False alarm reply."
        )
    limit_options = sorted(set([10, 25, 50, 100, 250, int(settings.history_limit)]))
    default_limit_index = limit_options.index(int(settings.history_limit))
    with event_limit_col:
        history_limit = st.selectbox(
            "Rows shown",
            options=limit_options,
            index=default_limit_index,
            key="history_limit_select",
            label_visibility="collapsed",
        )

    if db_error or database is None:
        st.error(db_error or "Detection history is unavailable.")
    else:
        try:
            events = database.get_events(limit=int(history_limit))
        except Exception as exc:
            st.error(f"Could not read event log: {exc}")
            events = []
        if not events:
            st.info(
                "No rule decisions recorded yet. Start the camera: the first "
                "evaluated window logs a decision (Normal windows are log-only)."
            )
        else:
            events_df = pd.DataFrame(events)
            events_df["confidence"] = (
                events_df["confidence"].astype(float) * 100
            ).round(1)
            events_df["reply"] = events_df["reply"].replace("", "—")
            events_df["telegram_status"] = events_df["telegram_status"].replace("", "—")
            events_df = events_df[
                [
                    "timestamp",
                    "level",
                    "event_type",
                    "zone",
                    "detection_type",
                    "confidence",
                    "reasons",
                    "rules_fired",
                    "reply",
                    "telegram_status",
                ]
            ].copy()
            events_df.columns = [
                "Timestamp",
                "Level",
                "Event type",
                "Zone",
                "Detection",
                "Confidence",
                "Reasons",
                "Rules fired",
                "Reply",
                "Telegram",
            ]
            st.dataframe(
                events_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence",
                        min_value=0,
                        max_value=100,
                        format="%.1f%%",
                    )
                },
            )
            st.caption(
                f"Showing the latest {len(events_df)} of {total_events} logged "
                "rule decision(s)."
            )

    # --- Detection history ---------------------------------------------------
    st.divider()
    st.subheader("🗂️ Detection history")
    st.caption(
        "Accepted fire / smoke facts stored in SQLite with timestamp, confidence, "
        "status and camera source (throttled per class; rejected raw boxes are "
        "not logged here)."
    )

    if db_error or database is None:
        st.error(db_error or "Detection history is unavailable.")
    else:
        try:
            history = database.get_history(limit=int(history_limit))
        except Exception as exc:
            st.error(f"Could not read detection history: {exc}")
            history = []
        if not history:
            st.info(
                "No accepted detections recorded yet. Fire or smoke that passes the "
                "voting and flicker checks will appear here."
            )
        else:
            history_df = pd.DataFrame(history)
            history_df = history_df[
                ["timestamp", "detection_type", "confidence", "status", "camera_source"]
            ].copy()
            history_df["timestamp"] = history_df["timestamp"].astype(str)
            history_df["detection_type"] = history_df["detection_type"].str.title()
            history_df["confidence"] = (history_df["confidence"].astype(float) * 100).round(1)
            history_df.columns = ["Timestamp", "Detection", "Confidence", "Status", "Camera"]
            st.dataframe(
                history_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Timestamp": st.column_config.TextColumn("Timestamp"),
                    "Detection": st.column_config.TextColumn("Detection"),
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence",
                        min_value=0,
                        max_value=100,
                        format="%.1f%%",
                    ),
                    "Status": st.column_config.TextColumn("Status"),
                    "Camera": st.column_config.TextColumn("Camera"),
                },
            )
            st.caption(
                f"Showing the latest {len(history_df)} of {total_detections} logged "
                "accepted detection(s)."
            )


render_summary()

feed_col, info_col = st.columns([2.1, 1], gap="medium")
with feed_col:
    render_live_feed()
with info_col:
    render_info_panel()

render_activity()

st.divider()
st.caption(
    "⚠️ Educational prototype only. This system is not certified fire-safety equipment "
    "and must not replace a working smoke detector or emergency services."
)
