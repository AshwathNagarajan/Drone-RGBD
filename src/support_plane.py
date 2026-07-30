"""Known-camera-pose support-plane reasoning for floor/table targets."""

from __future__ import annotations

from dataclasses import dataclass
import math

from src.geometry import CameraIntrinsics
from src.utils import FusedDetection


@dataclass(frozen=True, slots=True)
class SupportPlaneRelation:
    track_id: int | None
    object_name: str
    geometric_range_meters: float | None
    estimated_object_height_meters: float
    agreement_meters: float | None


class SupportPlaneEstimator:
    """Estimate bottom-point range using known camera height and pitch."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        camera_height_meters: float | None,
        downward_pitch_degrees: float = 0.0,
    ) -> None:
        if camera_height_meters is not None and camera_height_meters <= 0:
            raise ValueError("camera_height_meters must be positive")
        self.intrinsics = intrinsics
        self.camera_height = camera_height_meters
        self.pitch = math.radians(downward_pitch_degrees)

    def analyze(
        self,
        objects: list[FusedDetection],
    ) -> list[SupportPlaneRelation]:
        return [self._analyze_one(item) for item in objects]

    def _analyze_one(self, item: FusedDetection) -> SupportPlaneRelation:
        x1, y1, x2, y2 = item.bounding_box
        pixel_height = max(1, y2 - y1)
        estimated_height = (
            pixel_height * item.estimated_depth / self.intrinsics.fy
        )
        geometric_range = None
        agreement = None
        if self.camera_height is not None:
            u = (x1 + x2) * 0.5
            v = y2
            ray_x = (u - self.intrinsics.cx) / self.intrinsics.fx
            ray_y = (v - self.intrinsics.cy) / self.intrinsics.fy
            vertical_down = (
                math.sin(self.pitch) + ray_y * math.cos(self.pitch)
            )
            if vertical_down > 0.03:
                scale = self.camera_height / vertical_down
                forward = scale * (
                    math.cos(self.pitch) - ray_y * math.sin(self.pitch)
                )
                lateral = scale * ray_x
                geometric_range = float(math.hypot(forward, lateral))
                agreement = abs(geometric_range - item.estimated_depth)
        return SupportPlaneRelation(
            item.track_id,
            item.object_name,
            geometric_range,
            float(estimated_height),
            agreement,
        )

