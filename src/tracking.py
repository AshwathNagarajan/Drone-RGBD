"""Temporal stabilization for tracked object depth and position."""

from __future__ import annotations

from dataclasses import dataclass, replace
import time

import numpy as np

from src.utils import FusedDetection


@dataclass(slots=True)
class _FilterState:
    depth: float
    position_xyz: tuple[float, float, float] | None
    last_seen_frame: int
    velocity_z_mps: float
    last_measurement_time: float
    measurement_updates: int


class TemporalObjectFilter:
    """Confidence-adaptive smoothing keyed by persistent tracker ID."""

    def __init__(
        self,
        base_alpha: float = 0.35,
        maximum_depth_jump_meters: float = 0.75,
        stale_after_frames: int = 60,
    ) -> None:
        if not 0.0 < base_alpha <= 1.0:
            raise ValueError("base_alpha must be in (0, 1]")
        self.base_alpha = base_alpha
        self.maximum_depth_jump_meters = maximum_depth_jump_meters
        self.stale_after_frames = stale_after_frames
        self._states: dict[object, _FilterState] = {}

    def update(
        self,
        detections: list[FusedDetection],
        frame_index: int,
        timestamp: float | None = None,
        measurement_updated: bool = True,
    ) -> list[FusedDetection]:
        now = timestamp if timestamp is not None else time.monotonic()
        stabilized: list[FusedDetection] = []
        active_keys: set[object] = set()
        for item in detections:
            key = self._key(item)
            active_keys.add(key)
            previous = self._states.get(key)
            if previous is None:
                state = _FilterState(
                    item.estimated_depth,
                    item.position_xyz,
                    frame_index,
                    0.0,
                    now,
                    1,
                )
            else:
                if measurement_updated:
                    proposed = item.estimated_depth
                    delta = proposed - previous.depth
                    if abs(delta) > self.maximum_depth_jump_meters:
                        proposed = previous.depth + np.sign(delta) * (
                            self.maximum_depth_jump_meters
                        )
                    alpha = float(
                        np.clip(
                            self.base_alpha
                            + 0.35 * (item.depth_confidence - 0.5),
                            0.15,
                            0.75,
                        )
                    )
                    smoothed_depth = (
                        alpha * proposed + (1.0 - alpha) * previous.depth
                    )
                    elapsed = max(now - previous.last_measurement_time, 1e-3)
                    measured_velocity = (
                        smoothed_depth - previous.depth
                    ) / elapsed
                    velocity = (
                        0.35 * measured_velocity
                        + 0.65 * previous.velocity_z_mps
                    )
                    measurement_time = now
                    updates = previous.measurement_updates + 1
                else:
                    alpha = 0.25
                    smoothed_depth = previous.depth
                    velocity = previous.velocity_z_mps
                    measurement_time = previous.last_measurement_time
                    updates = previous.measurement_updates
                smoothed_xyz = self._smooth_position(
                    previous.position_xyz,
                    item.position_xyz,
                    alpha,
                )
                state = _FilterState(
                    float(smoothed_depth),
                    smoothed_xyz,
                    frame_index,
                    float(velocity),
                    measurement_time,
                    updates,
                )
            self._states[key] = state
            ttc = (
                state.depth / -state.velocity_z_mps
                if state.velocity_z_mps < -0.03
                else None
            )
            stabilized.append(
                replace(
                    item,
                    estimated_depth=state.depth,
                    position_xyz=state.position_xyz,
                    relative_velocity_mps=state.velocity_z_mps,
                    time_to_collision_seconds=ttc,
                    tracking_stability=min(1.0, state.measurement_updates / 8.0),
                )
            )

        stale = [
            key
            for key, state in self._states.items()
            if key not in active_keys
            and frame_index - state.last_seen_frame > self.stale_after_frames
        ]
        for key in stale:
            del self._states[key]
        return stabilized

    @staticmethod
    def _key(item: FusedDetection) -> object:
        if item.track_id is not None:
            return ("track", item.track_id)
        return (
            "spatial",
            item.object_name,
            item.center[0] // 80,
            item.center[1] // 80,
        )

    @staticmethod
    def _smooth_position(
        previous: tuple[float, float, float] | None,
        current: tuple[float, float, float] | None,
        alpha: float,
    ) -> tuple[float, float, float] | None:
        if previous is None:
            return current
        if current is None:
            return previous
        return tuple(
            float(alpha * new + (1.0 - alpha) * old)
            for old, new in zip(previous, current)
        )
