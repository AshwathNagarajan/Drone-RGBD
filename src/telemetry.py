"""CSV telemetry recording for validation and replay analysis."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import TextIO

from src.avoidance import ObstacleAssessment
from src.grasping import GraspAnalysis
from src.utils import FusedDetection


class TelemetryRecorder:
    """Write one timestamped row per localized object and frame."""

    HEADER = [
        "timestamp",
        "frame_index",
        "fps",
        "overall_advisory",
        "track_id",
        "class_name",
        "detection_confidence",
        "depth_confidence",
        "depth_uncertainty_m",
        "distance_m",
        "x_m",
        "y_m",
        "z_m",
        "relative_velocity_mps",
        "time_to_collision_s",
        "tracking_stability",
        "risk_level",
        "risk_score",
        "object_advisory",
        "is_target",
        "graspability",
        "grasp_x_m",
        "grasp_y_m",
        "grasp_z_m",
        "orientation_degrees",
        "mission_state",
    ]

    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream: TextIO = self.path.open(
            "w",
            newline="",
            encoding="utf-8",
        )
        self._writer = csv.writer(self._stream)
        self._writer.writerow(self.HEADER)

    def record(
        self,
        frame_index: int,
        fps: float,
        objects: list[FusedDetection],
        assessments: list[ObstacleAssessment],
        overall_advisory: str,
        grasp_analyses: list[GraspAnalysis] | None = None,
        target_track_id: int | None = None,
        mission_state: str = "",
    ) -> None:
        risk_by_key = {
            self._key(item.track_id, item.object_name): item
            for item in assessments
        }
        grasp_by_key = {
            self._key(item.track_id, item.object_name): item
            for item in (grasp_analyses or [])
        }
        timestamp = time.time()
        if not objects:
            self._writer.writerow(
                [timestamp, frame_index, fps, overall_advisory]
                + [""] * (len(self.HEADER) - 4)
            )
        for item in objects:
            risk = risk_by_key.get(self._key(item.track_id, item.object_name))
            grasp = grasp_by_key.get(self._key(item.track_id, item.object_name))
            x, y, z = item.position_xyz or ("", "", "")
            grasp_x, grasp_y, grasp_z = (
                grasp.grasp_xyz if grasp is not None else ("", "", "")
            )
            self._writer.writerow(
                [
                    timestamp,
                    frame_index,
                    fps,
                    overall_advisory,
                    item.track_id if item.track_id is not None else "",
                    item.object_name,
                    item.confidence,
                    item.depth_confidence,
                    item.depth_uncertainty_meters,
                    item.estimated_depth,
                    x,
                    y,
                    z,
                    item.relative_velocity_mps,
                    (
                        item.time_to_collision_seconds
                        if item.time_to_collision_seconds is not None
                        else ""
                    ),
                    item.tracking_stability,
                    risk.level if risk else "",
                    risk.score if risk else "",
                    risk.advisory if risk else "",
                    item.track_id == target_track_id,
                    grasp.score if grasp else "",
                    grasp_x,
                    grasp_y,
                    grasp_z,
                    grasp.orientation_degrees if grasp else "",
                    mission_state,
                ]
            )
        if frame_index % 30 == 0:
            self._stream.flush()

    @staticmethod
    def _key(track_id: int | None, object_name: str) -> tuple[object, str]:
        return track_id, object_name

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.flush()
            self._stream.close()

    def __enter__(self) -> "TelemetryRecorder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
