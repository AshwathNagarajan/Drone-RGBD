"""Perception-level obstacle risk and avoidance advisories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.utils import FusedDetection

RISK_PRIORITY = {"CLEAR": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
PROTECTED_OBSTACLE_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "dog",
    "cat",
}


@dataclass(frozen=True, slots=True)
class ObstacleAssessment:
    """Risk decision associated with one localized object."""

    track_id: int | None
    object_name: str
    level: str
    score: float
    advisory: str
    reason: str
    is_target: bool = False


class ObstacleRiskAnalyzer:
    """Rank obstacles in a configurable forward flight corridor."""

    def __init__(
        self,
        frame_size: tuple[int, int],
        critical_distance_meters: float = 0.75,
        warning_distance_meters: float = 2.0,
        target_class: str | None = None,
    ) -> None:
        self.width, self.height = frame_size
        if critical_distance_meters <= 0:
            raise ValueError("critical_distance_meters must be positive")
        if warning_distance_meters <= critical_distance_meters:
            raise ValueError(
                "warning_distance_meters must exceed critical distance"
            )
        self.critical_distance = critical_distance_meters
        self.warning_distance = warning_distance_meters
        self.target_class = target_class.casefold() if target_class else None
        self.target_track_id: int | None = None

    def select_target(
        self,
        track_id: int | None,
        class_name: str | None = None,
    ) -> None:
        """Select one tracked instance as the grasp target."""
        self.target_track_id = track_id
        if class_name is not None:
            self.target_class = class_name.casefold()

    def clear_target(self) -> None:
        self.target_track_id = None
        self.target_class = None

    def analyze(
        self,
        objects: list[FusedDetection],
    ) -> tuple[list[ObstacleAssessment], str]:
        assessments = [self._assess(item) for item in objects]
        obstacles = [item for item in assessments if not item.is_target]
        if not obstacles:
            return assessments, "PATH CLEAR - NO OBSTACLE IN CORRIDOR"
        worst = max(obstacles, key=lambda item: RISK_PRIORITY[item.level])
        if worst.level in {"CRITICAL", "HIGH"}:
            return (
                assessments,
                f"{worst.level}: {worst.advisory} - {worst.object_name}",
            )
        if worst.level == "MEDIUM":
            return assessments, f"CAUTION: {worst.object_name} - HOLD COURSE"
        return assessments, "PATH CLEAR - MONITORING"

    def _assess(self, item: FusedDetection) -> ObstacleAssessment:
        name = item.object_name.casefold()
        is_protected = name in PROTECTED_OBSTACLE_CLASSES
        is_target = (
            (
                self.target_track_id is not None
                and item.track_id == self.target_track_id
            )
            or (
                self.target_track_id is None
                and self.target_class is not None
                and name == self.target_class
            )
        ) and not is_protected
        if is_target:
            return ObstacleAssessment(
                item.track_id,
                item.object_name,
                "CLEAR",
                0.0,
                "APPROACH TARGET",
                "selected grasp target",
                True,
            )

        x1, y1, x2, y2 = item.bounding_box
        coverage = ((x2 - x1) * (y2 - y1)) / (self.width * self.height)
        horizontal = item.center[0] / self.width
        vertical = item.center[1] / self.height
        in_corridor = 0.25 <= horizontal <= 0.75 and 0.10 <= vertical <= 0.95
        distance_risk = float(
            np.clip(
                (self.warning_distance - item.estimated_depth)
                / (self.warning_distance - self.critical_distance),
                0.0,
                1.0,
            )
        )
        centrality = 1.0 - min(1.0, abs(horizontal - 0.5) / 0.5)
        score = float(
            np.clip(
                0.55 * distance_risk
                + 0.20 * centrality
                + 0.15 * min(1.0, coverage / 0.25)
                + 0.10 * item.depth_confidence,
                0.0,
                1.0,
            )
        )

        ttc = item.time_to_collision_seconds
        if in_corridor and (
            item.estimated_depth <= self.critical_distance
            or (ttc is not None and ttc <= 2.0)
        ):
            level = "CRITICAL"
        elif in_corridor and (
            item.estimated_depth <= self.warning_distance
            or score >= 0.65
            or (ttc is not None and ttc <= 4.0)
        ):
            level = "HIGH"
        elif score >= 0.45 or is_protected:
            level = "MEDIUM"
        else:
            level = "LOW"

        if horizontal < 0.42:
            advisory = "STEER RIGHT"
        elif horizontal > 0.58:
            advisory = "STEER LEFT"
        else:
            advisory = "HOLD / CLIMB"
        reason = (
            f"{item.estimated_depth:.2f} m, corridor={in_corridor}, "
            f"depth confidence={item.depth_confidence:.0%}, "
            f"TTC={ttc:.1f}s" if ttc is not None else
            f"{item.estimated_depth:.2f} m, corridor={in_corridor}, "
            f"depth confidence={item.depth_confidence:.0%}, TTC=n/a"
        )
        return ObstacleAssessment(
            item.track_id,
            item.object_name,
            level,
            score,
            advisory,
            reason,
        )
