
    def _run_capture(self) -> None:
        """Read frames, annotate and publish snapshots.

        Supports both normal OpenCV cameras and external frame sources such
        as the browser webcam provided by Streamlit WebRTC.
        """

        # An object with the camera interface is treated as an external
        # frame source. Integers and strings use the normal OpenCV camera.
        external_frame_source = (
            not isinstance(self.source, (int, str))
            and all(
                hasattr(self.source, attr)
                for attr in ("read", "open", "release", "is_open")
            )
        )

        if external_frame_source:
            camera = self.source
        else:
            camera = CameraStream(self.source, self.camera_label)

        display_fps_counter = FpsCounter()
        capture_fps_counter = FpsCounter()

        disconnected_since: float | None = None
        offline_reported = False

        frames_processed = 0
        next_frame_at: float | None = None
        next_display_at = 0.0
        next_picture_at: float | None = None

        def note_disconnected(now: float) -> None:
            nonlocal disconnected_since, offline_reported

            # Reset reasoning only once per disconnection episode.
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

                # ----------------------------------------------------------
                # Connect or reconnect
                # ----------------------------------------------------------
                if not camera.is_open:
                    self._update(
                        running=True,
                        camera_connected=False,
                        camera_message="Connecting...",
                    )

                    if not camera.open():
                        now = time.monotonic()
                        note_disconnected(now)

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

                    if external_frame_source:
                        # WebRTC may open before the browser sends its
                        # first frame. Do not report it as connected yet.
                        self._update(
                            running=True,
                            camera_connected=False,
                            camera_message="Waiting for browser camera...",
                            last_error="",
                        )
                    else:
                        self._update(
                            running=True,
                            camera_connected=True,
                            camera_message="Connected",
                            last_error="",
                        )

                # ----------------------------------------------------------
                # Picture capture mode
                # ----------------------------------------------------------
                if self.picture_capture_interval is not None:
                    now = time.monotonic()

                    if next_picture_at is None:
                        next_picture_at = now

                    if now < next_picture_at:
                        self._stop_event.wait(
                            min(0.25, next_picture_at - now)
                        )
                        continue

                    next_picture_at = (
                        now + self.picture_capture_interval
                    )

                # ----------------------------------------------------------
                # Read frame
                # ----------------------------------------------------------
                frame = camera.read()

                if frame is None:
                    now = time.monotonic()
                    note_disconnected(now)

                    if external_frame_source:
                        # A WebRTC read timeout can simply mean that
                        # the browser has not delivered another frame.
                        # Keep the source open and wait for the next one.
                        elapsed = (
                            now - disconnected_since
                            if disconnected_since is not None
                            else 0.0
                        )

                        if elapsed >= self.camera_offline_seconds:
                            message = "Disconnected"
                            error = (
                                f"No browser camera frames received "
                                f"({self.camera_label}). Waiting for reconnection..."
                            )
                        else:
                            message = "Waiting for browser camera..."
                            error = ""

                        self._update(
                            running=True,
                            camera_connected=False,
                            camera_message=message,
                            last_error=error,
                        )

                        self._stop_event.wait(0.1)
                        continue

                    # Normal OpenCV camera or video source:
                    # a failed read requires reconnection.
                    camera.release()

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

                # A valid frame arrived.
                mark_online()

                # ----------------------------------------------------------
                # Normalize frame to BGR
                # ----------------------------------------------------------
                if frame.ndim == 2 or frame.shape[2] == 1:
                    frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_GRAY2BGR,
                    )
                elif frame.shape[2] == 4:
                    frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_RGBA2BGR,
                    )

                frames_processed += 1
                capture_fps_counter.tick()

                # ----------------------------------------------------------
                # Publish newest frame to AI detection thread
                # ----------------------------------------------------------
                with self._condition:
                    if self._stop_event.is_set():
                        break

                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._condition.notify_all()

                # ----------------------------------------------------------
                # Annotate and publish browser display frame
                # ----------------------------------------------------------
                now = time.monotonic()

                if now >= next_display_at:
                    next_display_at = now + self._display_interval

                    with self._condition:
                        detections = list(
                            self._snapshot.detections
                        )
                        person_detections = list(
                            self._snapshot.person_detections
                        )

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
                        frame_jpeg = encode_frame_jpeg(
                            annotated,
                            quality=self.jpeg_quality,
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

                        self._snapshot = replace(
                            self._snapshot,
                            **changes,
                        )

                # ----------------------------------------------------------
                # Pace local video files
                # ----------------------------------------------------------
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

        except Exception as exc:
            self._update(
                running=False,
                camera_connected=False,
                camera_message="Stopped",
                last_error=(
                    f"Detection stream stopped unexpectedly: {exc}"
                ),
            )

        finally:
            camera.release()
            self._clear_decision_state()

            self._update(
                running=False,
                camera_connected=False,
                camera_message="Stopped",
            )

            self._stop_event.set()

            with self._condition:
                self._condition.notify_all()
