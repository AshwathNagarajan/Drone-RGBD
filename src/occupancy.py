"""Local bird's-eye occupancy visualization from monocular metric depth."""

from __future__ import annotations

import cv2
import numpy as np

from src.geometry import CameraIntrinsics
from src.utils import FusedDetection


class OccupancyGridBuilder:
    """Project depth samples into a local X/Z occupancy image."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        lateral_range_meters: float = 2.0,
        forward_range_meters: float = 5.0,
        image_size: tuple[int, int] = (240, 220),
    ) -> None:
        self.intrinsics = intrinsics
        self.lateral_range = lateral_range_meters
        self.forward_range = forward_range_meters
        self.image_width, self.image_height = image_size

    def build(
        self,
        metric_depth: np.ndarray,
        objects: list[FusedDetection] | None = None,
    ) -> np.ndarray:
        canvas = np.full(
            (self.image_height, self.image_width, 3),
            28,
            dtype=np.uint8,
        )
        rows, columns = metric_depth.shape
        v, u = np.mgrid[0:rows:6, 0:columns:6]
        z = metric_depth[::6, ::6]
        valid = np.isfinite(z) & (z > 0.1) & (z < self.forward_range)
        x = (u - self.intrinsics.cx) * z / self.intrinsics.fx
        grid_x = (
            (x + self.lateral_range)
            / (2.0 * self.lateral_range)
            * (self.image_width - 1)
        ).astype(np.int32)
        grid_y = (
            (1.0 - z / self.forward_range) * (self.image_height - 1)
        ).astype(np.int32)
        valid &= (
            (grid_x >= 0)
            & (grid_x < self.image_width)
            & (grid_y >= 0)
            & (grid_y < self.image_height)
        )
        canvas[grid_y[valid], grid_x[valid]] = (80, 160, 255)

        for distance in range(1, int(self.forward_range) + 1):
            y = int(
                (1.0 - distance / self.forward_range)
                * (self.image_height - 1)
            )
            cv2.line(canvas, (0, y), (self.image_width - 1, y), (60, 60, 60), 1)
            cv2.putText(
                canvas,
                f"{distance}m",
                (3, max(12, y - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (170, 170, 170),
                1,
                cv2.LINE_AA,
            )

        if objects:
            for item in objects:
                if item.position_xyz is None:
                    continue
                object_x, _, object_z = item.position_xyz
                px = int(
                    (object_x + self.lateral_range)
                    / (2.0 * self.lateral_range)
                    * (self.image_width - 1)
                )
                py = int(
                    (1.0 - object_z / self.forward_range)
                    * (self.image_height - 1)
                )
                if 0 <= px < self.image_width and 0 <= py < self.image_height:
                    cv2.circle(canvas, (px, py), 5, (0, 255, 255), -1)
                    cv2.putText(
                        canvas,
                        f"#{item.track_id}" if item.track_id is not None else item.object_name,
                        (px + 6, py),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        (240, 240, 240),
                        1,
                        cv2.LINE_AA,
                    )
        cv2.drawMarker(
            canvas,
            (self.image_width // 2, self.image_height - 8),
            (80, 255, 80),
            cv2.MARKER_TRIANGLE_UP,
            14,
            2,
        )
        cv2.putText(
            canvas,
            "LOCAL OCCUPANCY (EST.)",
            (8, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        return canvas

