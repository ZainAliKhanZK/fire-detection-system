"""Background camera + detection pipeline used by the Streamlit dashboard.

The worker is split into two cooperating daemon threads so a slow CPU model
does not make the live video choppy:

* **Capture/display thread** owns ``CameraStream``. It reads every camera frame,
  overlays the latest detections/status, JPEG-encodes it and publishes a
  ``StreamSnapshot`` at the camera's own frame rate.
* **Detection thread** always works on the newest available frame, runs the
  pretrained fire/smoke detector, and on every ``sample_every``-th processed
  frame also runs the person detector + camera reasoning engine
  (:mod:`src.reasoning`) and the alert manager (:mod:`src.alerts`).

Frames may be skipped between AI inferences, but accepted facts and voting are
always computed from the sampled AI frames, so the report rules are unchanged.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from typing import Protocol

import cv2

from src.alerts import AlertManager
from src.camera import CameraStream
from src.database import DetectionDatabase
from src.detection import Detection
from src.reasoning import ReasoningEngine, ReasoningResult, RuleConfig
from src.utils import FpsCounter, annotate_frame, encode_frame_jpeg, format_timestamp
from src.zone import StoveZone


class DetectorProtocol(Protocol):
    """Anything with a predict(frame) method, e.g. FireSmokeDetector or a fake in tests."""

    def predict(self, frame, conf: float | None = None) -> list[Detection]: ...


@dataclass
class StreamSnapshot:
    """Immutable-ish copy of the worker's latest state, read by the dashboard."""

    running: bool = False
    camera_connected: bool = False
    camera_message: str = "Stopped"
    camera_label: str = ""
    frame_jpeg: bytes | None = None
    detections: list[Detection] = field(default_factory=list)
    person_detections: list[Detection] = field(default_factory=list)
    status: ReasoningResult | None = None
    zone: StoveZone | None = None
    fps: float = 0.0
    inference_fps: float = 0.0
    frames_processed: int = 0
    ai_frames_processed: int = 0
    samples_processed: int = 0
    sample_every: int = 1
    last_error: str = ""
    updated_at: str = ""


class DetectionService:
    """Owns camera capture, display encoding, inference, reasoning and logging.

    Two daemon threads keep the live feed smooth while detection runs as fast as
    the CPU allows on the newest frame. The public surface is deliberately
    small: start(), stop(), is_running, get_snapshot() and get_alert_status().
    """

    def __init__(
        self,
        source,
        camera_label: str,
        detector: DetectorProtocol,
        database: DetectionDatabase,
        log_cooldown: float = 5.0,
        jpeg_quality: int = 85,
        person_detector: DetectorProtocol | None = None,
        zone: StoveZone | None = None,
        rule_config: RuleConfig | None = None,
        alert_manager: AlertManager | None = None,
        sample_every: int = 5,
        camera_offline_seconds: float = 10.0,
        picture_capture_interval: float | None = None,
        display_fps: float = 8.0,
    ) -> None:
        self.source = source
        self.camera_label = camera_label
        self.detector = detector
        self.person_detector = person_detector
        self.database = database
        self.log_cooldown = max(0.0, float(log_cooldown))
        self.jpeg_quality = int(jpeg_quality)
        self.zone = zone
        self.rule_config = rule_config or RuleConfig()
        self.alert_manager = alert_manager
        self.sample_every = max(1, int(sample_every))
        self.camera_offline_seconds = max(0.0, float(camera_offline_seconds))
        # None = continuous video mode. > 0 = capture one still every N seconds.
        self.picture_capture_interval = (
            max(0.1, float(picture_capture_interval)) if picture_capture_interval else None
        )
        # The browser cannot display more than ~8-10 fps of st.image data;
        # encoding + publishing every camera frame floods the Streamlit media
        # pipeline (hundreds of orphaned /media/ URLs -> lag + disappearing
        # video). Throttle the *display* output; detection still sees every
        # frame it needs (see the detector thread).
        self.display_fps = max(0.5, float(display_fps))
        self._display_interval = 1.0 / self.display_fps

        self._capture_thread: threading.Thread | None = None
        self._detector_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        # One condition guards both the public snapshot and the newest-frame slot.
        self._condition = threading.Condition()
        self._latest_frame = None
        self._frame_seq = 0
        self._reset_epoch = 0
        self._snapshot = StreamSnapshot(
            camera_label=camera_label,
            zone=zone,
            sample_every=self.sample_every,
        )

    # ------------------------------------------------------------------ API
    @property
    def is_running(self) -> bool:
        return any(
            thread is not None and thread.is_alive()
            for thread in (self._capture_thread, self._detector_thread)
        )

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        with self._condition:
            self._latest_frame = None
            self._frame_seq = 0
            self._reset_epoch = 0
            self._snapshot = StreamSnapshot(
                camera_label=self.camera_label,
                zone=self.zone,
                sample_every=self.sample_every,
                running=True,
                camera_message="Connecting...",
            )
        self._detector_thread = threading.Thread(
            target=self._run_detector,
            name="fire-smoke-detection-ai",
            daemon=True,
        )
        self._capture_thread = threading.Thread(
            target=self._run_capture,
            name="fire-smoke-detection-camera",
            daemon=True,
        )
        self._detector_thread.start()
        self._capture_thread.start()

    def stop(self, timeout: float = 6.0) -> None:
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        deadline = time.monotonic() + max(0.0, float(timeout))
        for thread in (self._capture_thread, self._detector_thread):
            if thread is not None and thread.is_alive():
                thread.join(max(0.0, deadline - time.monotonic()))
        capture_alive = self._capture_thread is not None and self._capture_thread.is_alive()
        detector_alive = (
            self._detector_thread is not None and self._detector_thread.is_alive()
        )
        if not capture_alive and not detector_alive:
            self._capture_thread = None
            self._detector_thread = None
            self._update(
                running=False, camera_connected=False, camera_message="Stopped"
            )
        if self.alert_manager is not None:
            self.alert_manager.stop(timeout=2.0)

    def get_snapshot(self) -> StreamSnapshot:
        with self._condition:
            return replace(
                self._snapshot,
                detections=list(self._snapshot.detections),
                person_detections=list(self._snapshot.person_detections),
            )

    def get_alert_status(self) -> dict:
        """Return Telegram/alert worker status for the dashboard."""
        if self.alert_manager is None:
            return {
                "configured": False,
                "enabled": False,
                "online": False,
                "pending_jobs": 0,
                "critical_repeating": False,
                "last_error": "",
            }
        return self.alert_manager.get_status()

    # ------------------------------------------------------------- internals
    def _update(self, **changes) -> None:
        with self._condition:
            self._snapshot = replace(self._snapshot, **changes)

    def _epoch_is(self, epoch: int) -> bool:
        with self._condition:
            return self._reset_epoch == epoch

    def _update_if_epoch(self, epoch: int, **changes) -> bool:
        """Apply snapshot changes only if no camera reset happened meanwhile."""
        with self._condition:
            if self._reset_epoch != epoch:
                return False
            self._snapshot = replace(self._snapshot, **changes)
            return True

    def _clear_decision_state(self) -> None:
        """Drop stale frames/decisions and tell the detector to reset its engine."""
        with self._condition:
            self._reset_epoch += 1
            self._latest_frame = None
            self._snapshot = replace(
                self._snapshot,
                status=None,
                detections=[],
                person_detections=[],
            )

    # ------------------------------------------------------ capture / display

    # ------------------------------------------------------ capture / display
    def _run_capture(self) -> None:
        """Read frames, annotate and publish snapshots.

        One loop serves both modes:
        * **continuous** (webcam / phone / recorded video): frames are read at
          the camera's own rate, and only the newest frame is handed to the
          AI thread. The annotated JPEG for the browser is throttled to
          ``display_fps`` — the browser cannot show more anyway, and encoding
          every frame floods Streamlit's media pipeline (the "laggy and
          disappearing video" bug).
        * **picture mode** (``picture_capture_interval`` set): one still is
          captured every N seconds and treated exactly like a sampled video
          frame, so all rules keep working.
        """
        camera = CameraStream(self.source, self.camera_label)
        display_fps_counter = FpsCounter()
        capture_fps_counter = FpsCounter()
        disconnected_since: float | None = None
        offline_reported = False
        frames_processed = 0          # frames handed to the AI thread
        next_frame_at: float | None = None
        next_display_at: float = 0.0  # earliest time we may publish another JPEG
        next_picture_at: float | None = None  # picture-mode schedule

        def note_disconnected(now: float) -> None:
            nonlocal disconnected_since, offline_reported
            if disconnected_since is None:
                disconnected_since = now
            self._clear_decision_state()
            if (
                not offline_reported
                and (now - disconnected_since) >= self.camera_offline_seconds
            ):
                offline_reported = True
                if self.alert_manager is not None:
                    try:
                        self.alert_manager.notify_camera_offline(
                            self.camera_label,
                            offline_seconds=now - disconnected_since,
                        )
                    except Exception as exc:
                        self._update(last_error=f"Alert error: {exc}")

        def mark_online() -> None:
            nonlocal disconnected_since, offline_reported
            if disconnected_since is not None:
                disconnected_since = None
                if offline_reported and self.alert_manager is not None:
                    try:
                        self.alert_manager.notify_camera_online()
                    except Exception:
                        pass
                offline_reported = False

        try:
            while not self._stop_event.is_set():
                # --- Connect / reconnect if needed ---------------------------
                if not camera.is_open:
                    self._update(
                        running=True,
                        camera_connected=False,
                        camera_message="Connecting...",
                    )
                    if not camera.open():
                        note_disconnected(time.monotonic())
                        self._update(
                            running=True,
                            camera_connected=False,
                            camera_message="Disconnected",
                            last_error=camera.last_error,
                        )
                        self._stop_event.wait(2.0)
                        continue
                    next_frame_at = None
                    next_picture_at = None
                    self._update(
                        running=True,
                        camera_connected=True,
                        camera_message="Connected",
                        last_error="",
                    )

                # --- Picture mode: wait for the next scheduled still ----------
                if self.picture_capture_interval is not None:
                    now = time.monotonic()
                    if next_picture_at is None:
                        next_picture_at = now  # capture the first still immediately
                    if now < next_picture_at:
                        self._stop_event.wait(min(0.25, next_picture_at - now))
                        continue
                    next_picture_at = now + self.picture_capture_interval

                # --- Read one frame -------------------------------------------
                frame = camera.read()
                if frame is None:
                    camera.release()
                    note_disconnected(time.monotonic())
                    self._update(
                        camera_connected=False,
                        camera_message="Disconnected",
                        last_error=(
                            f"Camera stream lost ({self.camera_label}). "
                            "Trying to reconnect..."
                        ),
                    )
                    self._stop_event.wait(1.5)
                    continue

                # A frame arrived: any offline episode is over.
                mark_online()

                # --- Normalize the frame format once (BGR, 3 channels) --------
                # Phone MJPEG streams can deliver grayscale or RGBA frames;
                # normalize before anything else touches the frame.
                if frame.ndim == 2 or frame.shape[2] == 1:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                elif frame.shape[2] == 4:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

                frames_processed += 1
                capture_fps = capture_fps_counter.tick()

                # --- Publish the newest raw frame for the AI thread -----------
                with self._condition:
                    if self._stop_event.is_set():
                        break
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._condition.notify_all()

                # --- Throttled annotate + JPEG for the browser ----------------
                now = time.monotonic()
                if now >= next_display_at:
                    next_display_at = now + self._display_interval
                    with self._condition:
                        detections = list(self._snapshot.detections)
                        person_detections = list(self._snapshot.person_detections)
                        level = (
                            self._snapshot.status.level
                            if self._snapshot.status is not None
                            else None
                        )
                    display_fps = display_fps_counter.tick()
                    annotated = annotate_frame(
                        frame,
                        detections + person_detections,
                        level,
                        display_fps,
                        zone=self.zone,
                    )
                    encoding_error = ""
                    try:
                        frame_jpeg: bytes | None = encode_frame_jpeg(
                            annotated, quality=self.jpeg_quality
                        )
                    except Exception as exc:
                        frame_jpeg = None
                        encoding_error = f"Frame encoding error: {exc}"

                    with self._condition:
                        changes = dict(
                            running=True,
                            camera_connected=True,
                            camera_message="Connected",
                            frame_jpeg=frame_jpeg,
                            fps=round(display_fps, 1),
                            frames_processed=frames_processed,
                            updated_at=format_timestamp(),
                        )
                        if encoding_error:
                            changes["last_error"] = encoding_error
                        self._snapshot = replace(self._snapshot, **changes)

                # Local video files are paced to their native FPS; live cameras
                # and network streams block in read() at their own rate.
                interval = camera.frame_interval
                if interval > 0:
                    now = time.monotonic()
                    if next_frame_at is None:
                        next_frame_at = now + interval
                    else:
                        next_frame_at += interval
                    delay = next_frame_at - now
                    if delay > 0:
                        self._stop_event.wait(delay)
                    elif delay < -0.5:
                        next_frame_at = now

        except Exception as exc:  # pragma: no cover - last-resort guard
            self._update(
                running=False,
                camera_connected=False,
                camera_message="Stopped",
                last_error=f"Detection stream stopped unexpectedly: {exc}",
            )
        finally:
            camera.release()
            self._clear_decision_state()
            self._update(running=False, camera_connected=False, camera_message="Stopped")
            self._stop_event.set()
            with self._condition:
                self._condition.notify_all()

    # --------------------------------------------------------- AI / reasoning
    def _run_detector(self) -> None:
        engine = ReasoningEngine(config=self.rule_config, zone=self.zone)
        fps_counter = FpsCounter()
        last_logged: dict[str, float] = {}
        frame_index = 0
        ai_frames_processed = 0
        samples_processed = 0
        last_result: ReasoningResult | None = None
        last_seen_seq = -1
        with self._condition:
            local_epoch = self._reset_epoch

        while not self._stop_event.is_set():
            with self._condition:
                while not self._stop_event.is_set() and (
                    self._latest_frame is None or self._frame_seq == last_seen_seq
                ):
                    self._condition.wait(timeout=0.05)
                if self._stop_event.is_set():
                    break
                frame = self._latest_frame
                last_seen_seq = self._frame_seq
                epoch_changed = self._reset_epoch != local_epoch
                if epoch_changed:
                    local_epoch = self._reset_epoch

            epoch = local_epoch
            if epoch_changed:
                engine.reset()
                last_result = None
                fps_counter = FpsCounter()

            # --- Fire and smoke on the newest frame --------------------------
            try:
                detections = self.detector.predict(frame)
            except Exception as exc:  # keep the worker alive on inference errors
                self._update_if_epoch(epoch, last_error=f"Detection error: {exc}")
                self._stop_event.wait(0.2)
                continue
            if self._stop_event.is_set() or not self._epoch_is(epoch):
                continue

            frame_index += 1
            ai_frames_processed += 1
            inference_fps = fps_counter.tick()
            timestamp = format_timestamp()
            sample_due = frame_index % self.sample_every == 0
            error_message = ""
            person_detections: list[Detection] | None = None
            result = last_result

            # --- Sampled decision window: person model + rule engine -------
            if sample_due:
                if self.person_detector is None:
                    person_detections = None
                else:
                    try:
                        person_detections = self.person_detector.predict(frame)
                    except Exception as exc:
                        person_detections = None
                        error_message = f"Person detection error: {exc}"
                if self._stop_event.is_set() or not self._epoch_is(epoch):
                    continue

                try:
                    result = engine.update(
                        fire_detections=detections,
                        smoke_detections=detections,
                        person_detections=person_detections,
                        frame_shape=frame.shape,
                        now=time.monotonic(),
                    )
                    last_result = result
                    samples_processed += 1
                except Exception as exc:
                    error_message = f"Reasoning error: {exc}"
                    result = last_result

            # --- Publish detections/status for the live overlay and UI -----
            changes = dict(
                detections=list(detections),
                inference_fps=round(inference_fps, 1),
                ai_frames_processed=ai_frames_processed,
                last_error=error_message,
            )
            if sample_due:
                changes["person_detections"] = list(person_detections or [])
                changes["status"] = result
                changes["samples_processed"] = samples_processed
            if not self._update_if_epoch(epoch, **changes):
                continue

            # --- Log accepted facts and run the action rules ----------------
            if sample_due and result is not None and self._epoch_is(epoch):
                self._log_reasoning(result, last_logged)
                if self.alert_manager is not None:
                    try:
                        alert_frame = annotate_frame(
                            frame,
                            list(detections) + list(person_detections or []),
                            result.level,
                            inference_fps,
                            zone=self.zone,
                        )
                        self.alert_manager.process(
                            result,
                            alert_frame,
                            self.camera_label,
                            timestamp=timestamp,
                        )
                    except Exception as exc:
                        self._update(last_error=f"Alert error: {exc}")

    def _log_reasoning(
        self,
        result: ReasoningResult,
        last_logged: dict[str, float],
    ) -> None:
        """Persist accepted fire/smoke facts to the detection history.

        Raw model boxes that the voting/flicker rules rejected are deliberately
        not logged here; the events table keeps the full rule decision instead.
        """
        now = time.monotonic()
        accepted: list[tuple[str, float]] = []
        if result.fire_detected:
            accepted.append(("fire", result.fire_confidence))
        if result.smoke_detected:
            accepted.append(("smoke", result.smoke_confidence))

        for detection_type, confidence in accepted:
            last_time = last_logged.get(detection_type)
            if last_time is not None and (now - last_time) < self.log_cooldown:
                continue
            try:
                self.database.log_detection(
                    detection_type=detection_type,
                    confidence=confidence,
                    camera_source=self.camera_label,
                    status=result.level.value,
                )
                last_logged[detection_type] = now
            except Exception as exc:
                self._update(last_error=f"Database error: {exc}")
