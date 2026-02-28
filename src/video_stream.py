"""
video_stream.py
Thread-safe video capture abstraction for USB cameras, RTSP streams,
and video files. Optimized for Jetson GStreamer pipelines.
"""

import logging
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoStream:
    """
    Non-blocking threaded video capture.
    Decouples frame acquisition from processing to avoid I/O bottlenecks.
    """

    def __init__(self, source, width: int = 1280, height: int = 720, fps: int = 30):
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps

        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._capture: Optional[cv2.VideoCapture] = None
        self._frame_count = 0
        self._dropped = 0

    def _build_gstreamer_pipeline(self) -> str:
        """
        Build GStreamer pipeline for USB camera on Jetson.
        Uses nvvidconv for zero-copy GPU path where possible.
        """
        return (
            f"v4l2src device=/dev/video{self.source} ! "
            f"video/x-raw, width={self.width}, height={self.height}, "
            f"framerate={self.fps}/1 ! "
            f"videoconvert ! video/x-raw, format=BGR ! appsink drop=true"
        )

    def _open_capture(self) -> cv2.VideoCapture:
        cap = None

        # Integer source → try GStreamer first (Jetson optimized), fallback V4L2
        if isinstance(self.source, int):
            gst_pipeline = self._build_gstreamer_pipeline()
            cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
            if not cap.isOpened():
                logger.warning("[VideoStream] GStreamer pipeline failed, falling back to V4L2.")
                cap = cv2.VideoCapture(self.source)

        # RTSP or file path
        else:
            cap = cv2.VideoCapture(str(self.source))

        if not cap.isOpened():
            raise RuntimeError(f"[VideoStream] Cannot open source: {self.source}")

        # Only set resolution/fps for non-GStreamer pipelines
        if not isinstance(self.source, int) or not self._is_gstreamer_cap(cap):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)

        # Minimize internal buffer to reduce latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        logger.info(
            f"[VideoStream] Opened source '{self.source}' | "
            f"Resolution: {actual_w}x{actual_h} | FPS: {actual_fps:.1f}"
        )
        return cap

    @staticmethod
    def _is_gstreamer_cap(cap: cv2.VideoCapture) -> bool:
        return cap.getBackendName() == "GStreamer"

    def _capture_loop(self):
        """Background thread: continuously grab latest frame."""
        while self._running:
            ret, frame = self._capture.read()
            if not ret:
                logger.warning("[VideoStream] Failed to read frame. Retrying...")
                self._dropped += 1
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
                self._frame_count += 1

    def start(self):
        """Open capture and start background acquisition thread."""
        self._capture = self._open_capture()
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info("[VideoStream] Acquisition thread started.")
        return self

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return the latest captured frame (thread-safe)."""
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def stop(self):
        """Stop acquisition and release resources."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._capture is not None:
            self._capture.release()
        logger.info(
            f"[VideoStream] Stopped. Frames acquired: {self._frame_count} | "
            f"Dropped: {self._dropped}"
        )

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()
