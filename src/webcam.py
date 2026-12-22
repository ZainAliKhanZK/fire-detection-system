
import av
import cv2
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


class WebcamProcessor(VideoProcessorBase):

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        # Your YOLO fire detection goes here
        # results = model(img)
        # img = results[0].plot()

        return av.VideoFrame.from_ndarray(
            img,
            format="bgr24"
        )


def start_webcam():

    webrtc_streamer(
        key="fire-detection-camera",
        video_processor_factory=WebcamProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )
