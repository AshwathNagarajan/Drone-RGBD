"""Perception-only graspability, grasp-point, and orientation analysis."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.geometry import CameraIntrinsics
from src.utils import FusedDetection


@dataclass(frozen=True, slots=True)
class GraspAnalysis:
    track_id: int | None
    object_name: str
    score: float
    grasp_pixel: tuple[int, int]
    grasp_xyz: tuple[float, float, float]
    orientation_degrees: float
    boundary_clearance_pixels: float
    recommendation: str


class GraspabilityAnalyzer:
    """Propose a safe interior 2D point and back-project it to 3D."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        frame_size: tuple[int, int],
    ) -> None:
        self.intrinsics = intrinsics
        self.width, self.height = frame_size

    def analyze(
        self,
        objects: list[FusedDetection],
    ) -> list[GraspAnalysis]:
        return [self._analyze_one(item) for item in objects]

    def _analyze_one(self, item: FusedDetection) -> GraspAnalysis:
        mask = self._object_mask(item)
        distance = cv2.distanceTransform(
            mask.astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
        _, maximum, _, maximum_location = cv2.minMaxLoc(distance)
        grasp_pixel = (int(maximum_location[0]), int(maximum_location[1]))
        orientation = self._orientation(mask)
        grasp_xyz = self.intrinsics.pixel_to_camera(
            grasp_pixel,
            item.estimated_depth,
        )

        x1, y1, x2, y2 = item.bounding_box
        minimum_dimension = max(1, min(x2 - x1, y2 - y1))
        clearance_quality = min(1.0, maximum / (0.20 * minimum_dimension))
        border_margin = min(x1, y1, self.width - x2, self.height - y2)
        border_quality = float(np.clip(border_margin / 40.0, 0.0, 1.0))
        distance_quality = float(
            np.clip(
                1.0 - abs(item.estimated_depth - 1.0) / 2.0,
                0.0,
                1.0,
            )
        )
        score = float(
            np.clip(
                0.27 * item.depth_confidence
                + 0.20 * item.confidence
                + 0.18 * item.tracking_stability
                + 0.15 * clearance_quality
                + 0.10 * border_quality
                + 0.10 * distance_quality,
                0.0,
                1.0,
            )
        )
        if score >= 0.75:
            recommendation = "SUITABLE"
        elif score >= 0.55:
            recommendation = "MARGINAL"
        else:
            recommendation = "UNSUITABLE"
        return GraspAnalysis(
            item.track_id,
            item.object_name,
            score,
            grasp_pixel,
            grasp_xyz,
            orientation,
            float(maximum),
            recommendation,
        )

    def _object_mask(self, item: FusedDetection) -> np.ndarray:
        if item.mask is not None and item.mask.shape == (self.height, self.width):
            return item.mask
        mask = np.zeros((self.height, self.width), dtype=bool)
        x1, y1, x2, y2 = item.bounding_box
        mask[y1:y2, x1:x2] = True
        return mask

    @staticmethod
    def _orientation(mask: np.ndarray) -> float:
        y, x = np.nonzero(mask)
        if x.size < 3:
            return 0.0
        points = np.column_stack([x, y]).astype(np.float64)
        points -= points.mean(axis=0)
        covariance = np.cov(points, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        major_axis = eigenvectors[:, int(np.argmax(eigenvalues))]
        angle = np.degrees(np.arctan2(major_axis[1], major_axis[0]))
        return float(angle % 180.0)

