"""Perception-only aerial-grasping mission state machine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.avoidance import ObstacleAssessment
from src.grasping import GraspAnalysis
from src.utils import FusedDetection


class MissionState(str, Enum):
    SEARCH = "SEARCH"
    TARGET_ACQUIRED = "TARGET ACQUIRED"
    TARGET_VALIDATED = "TARGET VALIDATED"
    APPROACH_RECOMMENDED = "APPROACH RECOMMENDED"
    HOLD_REPLAN = "HOLD / REPLAN"
    GRASP_POINT_READY = "GRASP POINT READY"


@dataclass(frozen=True, slots=True)
class MissionDecision:
    state: MissionState
    reason: str


class MissionStateMachine:
    def update(
        self,
        objects: list[FusedDetection],
        risks: list[ObstacleAssessment],
        grasps: list[GraspAnalysis],
        target_track_id: int | None,
    ) -> MissionDecision:
        if target_track_id is None:
            return MissionDecision(
                MissionState.SEARCH,
                "select a segmented target",
            )
        target = next(
            (item for item in objects if item.track_id == target_track_id),
            None,
        )
        if target is None:
            return MissionDecision(
                MissionState.SEARCH,
                "selected target temporarily lost",
            )
        if any(
            item.level in {"CRITICAL", "HIGH"} and not item.is_target
            for item in risks
        ):
            return MissionDecision(
                MissionState.HOLD_REPLAN,
                "obstacle blocks the approach corridor",
            )
        if target.depth_confidence < 0.55 or target.tracking_stability < 0.35:
            return MissionDecision(
                MissionState.TARGET_ACQUIRED,
                "waiting for stable depth and track history",
            )
        grasp = next(
            (item for item in grasps if item.track_id == target_track_id),
            None,
        )
        if grasp is None or grasp.score < 0.55:
            return MissionDecision(
                MissionState.TARGET_VALIDATED,
                "target valid but graspability is insufficient",
            )
        if grasp.score >= 0.75 and target.estimated_depth <= 1.5:
            return MissionDecision(
                MissionState.GRASP_POINT_READY,
                f"graspability {grasp.score:.0%}",
            )
        return MissionDecision(
            MissionState.APPROACH_RECOMMENDED,
            f"target clear; graspability {grasp.score:.0%}",
        )

