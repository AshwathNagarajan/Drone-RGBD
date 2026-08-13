"""Camera intrinsics and object localization in camera coordinates."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from src.utils import FusedDetection


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    """Pinhole camera model at a specific image resolution."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    calibrated: bool = False
    reprojection_error: float | None = None
    distortion_coefficients: tuple[float, ...] = ()
    calibration_method: str = "approximate_fov"
    pitch_degrees: float = 0.0
    yaw_degrees: float = 0.0
    roll_degrees: float = 0.0

    @classmethod
    def approximate(
        cls,
        width: int,
        height: int,
        horizontal_fov_degrees: float = 60.0,
    ) -> "CameraIntrinsics":
        """Construct a documented approximation when calibration is absent."""
        if not 10.0 <= horizontal_fov_degrees <= 170.0:
            raise ValueError("horizontal_fov_degrees must be in [10, 170]")
        fx = width / (
            2.0 * math.tan(math.radians(horizontal_fov_degrees) * 0.5)
        )
        return cls(
            fx=fx,
            fy=fx,
            cx=(width - 1) * 0.5,
            cy=(height - 1) * 0.5,
            width=width,
            height=height,
            calibrated=False,
        )

    @classmethod
    def load_or_approximate(
        cls,
        path: Path,
        width: int,
        height: int,
        horizontal_fov_degrees: float = 60.0,
    ) -> "CameraIntrinsics":
        """Load saved intrinsics and scale them to the active resolution."""
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            return cls.approximate(width, height, horizontal_fov_degrees)
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        original_width = int(payload["width"])
        original_height = int(payload["height"])
        scale_x = width / original_width
        scale_y = height / original_height
        return cls(
            fx=float(payload["fx"]) * scale_x,
            fy=float(payload["fy"]) * scale_y,
            cx=float(payload["cx"]) * scale_x,
            cy=float(payload["cy"]) * scale_y,
            width=width,
            height=height,
            calibrated=True,
            reprojection_error=(
                float(payload["reprojection_error"])
                if payload.get("reprojection_error") is not None
                else None
            ),
            distortion_coefficients=tuple(
                float(value)
                for value in payload.get("distortion_coefficients", [])
            ),
            calibration_method=str(
                payload.get("calibration_method", "chessboard")
            ),
            pitch_degrees=float(payload.get("pitch_degrees", 0.0)),
            yaw_degrees=float(payload.get("yaw_degrees", 0.0)),
            roll_degrees=float(payload.get("roll_degrees", 0.0)),
        )

    @property
    def camera_matrix(self) -> np.ndarray:
        """Return the 3x3 pinhole camera intrinsic matrix."""
        return np.asarray(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def with_pose(
        self,
        pitch_degrees: float = 0.0,
        yaw_degrees: float = 0.0,
        roll_degrees: float = 0.0,
    ) -> "CameraIntrinsics":
        """Attach camera orientation metadata used by the dashboard."""
        return replace(
            self,
            pitch_degrees=pitch_degrees,
            yaw_degrees=yaw_degrees,
            roll_degrees=roll_degrees,
        )

    @property
    def rotation_matrix(self) -> np.ndarray:
        """Return camera-to-world rotation from yaw, pitch, and roll."""
        yaw = math.radians(self.yaw_degrees)
        pitch = math.radians(self.pitch_degrees)
        roll = math.radians(self.roll_degrees)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        rz = np.asarray([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        rx = np.asarray([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
        ry = np.asarray([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]])
        return rz @ rx @ ry

    def save(self, path: Path) -> Path:
        resolved = path.expanduser().resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(
            json.dumps(asdict(self), indent=2) + "\n",
            encoding="utf-8",
        )
        return resolved

    def pixel_to_camera(
        self,
        pixel: tuple[int, int],
        depth_meters: float,
    ) -> tuple[float, float, float]:
        """Back-project pixel and Z depth to X-right, Y-down, Z-forward."""
        u, v = pixel
        x = (u - self.cx) * depth_meters / self.fx
        y = (v - self.cy) * depth_meters / self.fy
        return float(x), float(y), float(depth_meters)

    def undistort(self, rgb_frame: np.ndarray) -> np.ndarray:
        """Remove calibrated radial/tangential lens distortion."""
        if not self.calibrated or not self.distortion_coefficients:
            return rgb_frame
        distortion = np.asarray(
            self.distortion_coefficients,
            dtype=np.float64,
        )
        return cv2.undistort(rgb_frame, self.camera_matrix, distortion)


class ObjectLocalizer:
    """Attach camera-coordinate X/Y/Z positions to fused detections."""

    def __init__(self, intrinsics: CameraIntrinsics) -> None:
        self.intrinsics = intrinsics

    def localize(
        self,
        detections: list[FusedDetection],
    ) -> list[FusedDetection]:
        return [
            replace(
                item,
                position_xyz=self.intrinsics.pixel_to_camera(
                    item.center,
                    item.estimated_depth,
                ),
            )
            for item in detections
        ]
