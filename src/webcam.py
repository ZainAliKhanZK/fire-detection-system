
"""Browser webcam input using WebRTC."""

from __future__ import annotations

import threading

import av
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer


class WebRTCCameraStream:
    """Thread-safe bridge between browser webcam and DetectionService."""

    def __init__(self):
        self._condition = threading.Condition()
        self._frame = None
        self._sequence = 0
        self._last_read_sequence = 0
        self._opened = False
        self.last_error = ""
        self.frame_interval = 0.0

    @property
    def is_open(self):
        return self._opened

    def open(self):
        self._opened = True
        with self._condition:
            self._last_read_sequence = self._sequence
        return True

    def push_frame(self, frame):
        with self._condition:
            self._frame = frame.copy()
            self._sequence += 1
            self._condition.notify_all()

    def read(self):
        with self._condition:
            received = self._condition.wait_for(
                lambda: self._sequence != self._last_read_sequence,
                timeout=1.0,
            )

            if not received or self._frame is None:
                return None

            self._last_read_sequence = self._sequence
            return self._frame.copy()

    def release(self):
        self._opened = False


class WebcamProcessor(VideoProcessorBase):

    def __init__(self, camera_stream):
        self.camera_stream = camera_stream

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        # Send browser webcam frame to the existing detection pipeline.
        self.camera_stream.push_frame(img)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


def start_webcam(camera_stream):

    rtc_configuration = {
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    }

    return webrtc_streamer(
        key="fire-detection-camera",
        video_processor_factory=lambda: WebcamProcessor(camera_stream),
        rtc_configuration=rtc_configuration,
        media_stream_constraints={
            "video": True,
            "audio": False,
        },
        async_processing=True,
    )
