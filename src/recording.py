"""Synchronized RGB/dashboard/depth session recording."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np


class SessionRecorder:
    """Record a deterministic visual replay plus metric depth snapshots."""

    def __init__(
        self,
        directory: Path,
        fps: float = 20.0,
    ) -> None:
        self.directory = directory.expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.depth_directory = self.directory / "depth"
        self.depth_directory.mkdir(exist_ok=True)
        self.fps = fps
        self._rgb_writer: cv2.VideoWriter | None = None
        self._dashboard_writer: cv2.VideoWriter | None = None
        self._frames = 0
        self._depth_frames = 0
        self._started = time.time()

    def record(
        self,
        frame_index: int,
        rgb_frame: np.ndarray,
        dashboard_bgr: np.ndarray,
        metric_depth: np.ndarray | None,
        depth_updated: bool,
    ) -> None:
        rgb_bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        if self._rgb_writer is None:
            self._rgb_writer = self._writer(
                self.directory / "rgb.mp4",
                (rgb_bgr.shape[1], rgb_bgr.shape[0]),
            )
        if self._dashboard_writer is None:
            self._dashboard_writer = self._writer(
                self.directory / "dashboard.mp4",
                (dashboard_bgr.shape[1], dashboard_bgr.shape[0]),
            )
        self._rgb_writer.write(rgb_bgr)
        self._dashboard_writer.write(dashboard_bgr)
        self._frames += 1
        if depth_updated and metric_depth is not None:
            np.savez_compressed(
                self.depth_directory / f"depth_{frame_index:06d}.npz",
                depth_meters=metric_depth.astype(np.float32),
            )
            self._depth_frames += 1

    def _writer(
        self,
        path: Path,
        size: tuple[int, int],
    ) -> cv2.VideoWriter:
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            size,
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create video recording: {path}")
        return writer

    def close(self) -> None:
        if self._rgb_writer is not None:
            self._rgb_writer.release()
        if self._dashboard_writer is not None:
            self._dashboard_writer.release()
        metadata = {
            "started_unix_time": self._started,
            "duration_seconds": time.time() - self._started,
            "video_fps": self.fps,
            "frames": self._frames,
            "depth_snapshots": self._depth_frames,
            "files": {
                "rgb": "rgb.mp4",
                "dashboard": "dashboard.mp4",
                "depth_directory": "depth",
            },
        }
        (self.directory / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )

