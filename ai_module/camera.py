"""Camera abstraction for SmartAttend.

Wraps cv2.VideoCapture so the rest of the pipeline never deals with
backends, reconnects, or buffer behaviour directly.
"""
from __future__ import annotations

import logging
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

Source = Union[int, str]


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or recovered."""


class Camera:
    """A camera source that can be a device index or a stream URL."""

    def __init__(
        self,
        source: Source,
        width: Optional[int] = None,
        height: Optional[int] = None,
        max_reconnect_attempts: int = 5,
        reconnect_delay: float = 2.0,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.max_reconnect_attempts = max_reconnect_attempts
        self.reconnect_delay = reconnect_delay
        self._cap: Optional[cv2.VideoCapture] = None

    # ---- lifecycle ----
    def open(self) -> None:
        """Open the camera and verify that it delivers a real frame."""
        self.release()

        if isinstance(self.source, int):
            # DirectShow is the most reliable backend for DroidCam on Windows.
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.source)

        if not cap.isOpened():
            cap.release()
            raise CameraError(f"Could not open camera source: {self.source!r}")

        if self.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        # Keep the internal buffer small so we don't process stale frames.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Warm-up: some devices return empty frames for the first few reads.
        for _ in range(10):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                self._cap = cap
                logger.info("Camera opened: %r (%dx%d)", self.source,
                            frame.shape[1], frame.shape[0])
                return
            time.sleep(0.1)

        cap.release()
        raise CameraError(f"Camera {self.source!r} opened but returned no frames")

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    # ---- reading ----
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read one frame. Tries to reconnect on failure.

        Returns (True, frame) on success.
        Raises CameraError if the camera cannot be recovered.
        """
        if self._cap is None:
            self.open()

        ok, frame = self._cap.read()
        if ok and frame is not None and frame.size > 0:
            return True, frame

        logger.warning("Frame read failed on %r; attempting reconnect", self.source)
        self._reconnect()
        ok, frame = self._cap.read()
        if ok and frame is not None and frame.size > 0:
            return True, frame
        raise CameraError("Camera reconnected but still returns no frames")

    def _reconnect(self) -> None:
        for attempt in range(1, self.max_reconnect_attempts + 1):
            logger.info("Reconnect attempt %d/%d", attempt, self.max_reconnect_attempts)
            time.sleep(self.reconnect_delay)
            try:
                self.open()
                return
            except CameraError as exc:
                logger.warning("Reconnect failed: %s", exc)
        raise CameraError(
            f"Could not reconnect to {self.source!r} after "
            f"{self.max_reconnect_attempts} attempts"
        )