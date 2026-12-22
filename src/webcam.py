
import av
import streamlit as st
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
)


class WebcamProcessor(VideoProcessorBase):

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        # Video frames will be connected to YOLO detection
        # in the next integration step.

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


def start_webcam():

    rtc_configuration = {
        "iceServers": [
            {
                "urls": [
                    "stun:stun.l.google.com:19302"
                ]
            }
        ]
    }

    ctx = webrtc_streamer(
        key="fire-detection-camera",
        video_processor_factory=WebcamProcessor,
        rtc_configuration=rtc_configuration,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True,
    )

    return ctx
