"""Shared data structures and runtime utilities."""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Tuple

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)

BoundingBox = Tuple[int, int, int, int]
Point = Tuple[int, int]


@dataclass(frozen=True, slots=True)
class Detection:
    """One object detection in image-pixel coordinates."""

    class_name: str
    confidence: float
    bounding_box: BoundingBox
    center: Point
    track_id: int | None = None
    mask: np.ndarray | None = None
    face_width_px: float | None = None
    shoulder_width_px: float | None = None


@dataclass(frozen=True, slots=True)
class FusedDetection:
    """A detection augmented with an estimated metric distance."""

    object_name: str
    confidence: float
    bounding_box: BoundingBox
    center: Point
    estimated_depth: float
    depth_label: str
    depth_unit: str = "m"
    track_id: int | None = None
    mask: np.ndarray | None = None
    depth_confidence: float = 0.0
    depth_uncertainty_meters: float = 0.0
    valid_depth_fraction: float = 0.0
    raw_depth_meters: float = 0.0
    geometric_depth_meters: float | None = None
    distance_method: str = "metric_depth"
    face_width_px: float | None = None
    shoulder_width_px: float | None = None
    position_xyz: tuple[float, float, float] | None = None
    relative_velocity_mps: float = 0.0
    time_to_collision_seconds: float | None = None
    tracking_stability: float = 0.0


class FPSMeter:
    """Stable rolling frames-per-second measurement."""

    def __init__(self, window_size: int = 30) -> None:
        if window_size < 2:
            raise ValueError("window_size must be at least 2")
        self._timestamps: Deque[float] = deque(maxlen=window_size)

    def update(self) -> float:
        """Record a completed frame and return rolling FPS."""
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0


def select_device() -> torch.device:
    """Select CUDA when usable, otherwise provide a safe CPU fallback."""
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        LOGGER.info("CUDA available: using %s", torch.cuda.get_device_name(device))
        return device
    LOGGER.warning("CUDA is unavailable; inference will run on CPU.")
    return torch.device("cpu")


def require_file(path: Path, purpose: str, help_text: str) -> Path:
    """Validate a required file and raise an actionable error."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(
            f"{purpose} was not found at:\n  {resolved}\n\n{help_text}"
        )
    return resolved
