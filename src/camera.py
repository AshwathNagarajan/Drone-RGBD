"""Pluggable video-source abstractions.

The rest of the perception pipeline consumes RGB ``numpy.ndarray`` frames and
has no dependency on OpenCV's webcam API. A future UAV integration therefore
only needs to implement :class:`VideoSource`.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when a video source cannot be opened or read."""


class VideoSource(ABC):
    """Interface shared by webcam and future drone camera sources."""

    @abstractmethod
    def open(self) -> None:
        """Acquire the source."""

    @abstractmethod
    def read(self) -> np.ndarray:
        """Return the next frame as an HxWx3 uint8 RGB array."""

    @abstractmethod
    def release(self) -> None:
        """Release source resources."""

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


class WebcamVideoSource(VideoSource):
    """OpenCV webcam implementation of :class:`VideoSource`."""

    def __init__(
        self,
        camera_index: int = 0,
        frame_size: Tuple[int, int] = (640, 480),
        requested_fps: Optional[int] = 30,
    ) -> None:
        width, height = frame_size
        if width <= 0 or height <= 0:
            raise ValueError("frame dimensions must be positive")
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.requested_fps = requested_fps
        self._capture: Optional[cv2.VideoCapture] = None

    def open(self) -> None:
        """Open the webcam, preferring DirectShow on Windows."""
        if self._capture is not None and self._capture.isOpened():
            return

        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        capture = cv2.VideoCapture(self.camera_index, backend)
        if not capture.isOpened() and backend != cv2.CAP_ANY:
            capture.release()
            capture = cv2.VideoCapture(self.camera_index)

        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"Could not open webcam index {self.camera_index}. Check that a "
                "camera is connected, Windows camera access is enabled, and no "
                "other application is using it. Try --camera-index 1 if needed."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.requested_fps is not None:
            capture.set(cv2.CAP_PROP_FPS, self.requested_fps)
        self._capture = capture
        LOGGER.info(
            "Webcam %d opened at requested size %dx%d",
            self.camera_index,
            self.width,
            self.height,
        )

    def read(self) -> np.ndarray:
        """Read, resize, and convert a webcam frame from BGR to RGB."""
        if self._capture is None or not self._capture.isOpened():
            raise CameraError("The webcam is not open.")

        ok, bgr_frame = self._capture.read()
        if not ok or bgr_frame is None:
            raise CameraError(
                "The webcam opened but did not return a frame. Reconnect it or "
                "close any application that may have exclusive camera access."
            )

        if (bgr_frame.shape[1], bgr_frame.shape[0]) != (self.width, self.height):
            bgr_frame = cv2.resize(
                bgr_frame,
                (self.width, self.height),
                interpolation=cv2.INTER_AREA,
            )
        return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

    def release(self) -> None:
        """Release the OpenCV capture handle."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

