"""OpenCV split-screen rendering for RGB-D perception results."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from src.avoidance import ObstacleAssessment
from src.grasping import GraspAnalysis
from src.image_quality import ImageQualityReport
from src.mission import MissionDecision
from src.support_plane import SupportPlaneRelation
from src.utils import FusedDetection


class RGBDVisualizer:
    """Render detections and depth as a single real-time dashboard."""

    WINDOW_NAME = "Dynamic Aerial Grasping - Perception and Safety"
    HEADER_HEIGHT = 34

    def __init__(self) -> None:
        self._colors = {
            "Near": (60, 220, 60),
            "Medium": (0, 210, 255),
            "Far": (50, 90, 255),
        }
        self._risk_colors = {
            "CRITICAL": (20, 20, 255),
            "HIGH": (0, 120, 255),
            "MEDIUM": (0, 220, 255),
            "LOW": (70, 220, 70),
            "CLEAR": (255, 210, 80),
        }
        self._pending_click: tuple[int, int] | None = None
        self._mouse_callback_ready = False
        self._last_rgb_width = 0

    def render(
        self,
        rgb_frame: np.ndarray,
        normalized_proximity: np.ndarray,
        fused_detections: Iterable[FusedDetection],
        fps: float,
        status_text: str | None = None,
        assessments: Iterable[ObstacleAssessment] | None = None,
        overall_advisory: str | None = None,
        grasp_analyses: Iterable[GraspAnalysis] | None = None,
        occupancy_grid: np.ndarray | None = None,
        mission_decision: MissionDecision | None = None,
        quality_report: ImageQualityReport | None = None,
        support_relations: Iterable[SupportPlaneRelation] | None = None,
        target_track_id: int | None = None,
    ) -> np.ndarray:
        """Create an annotated RGB/depth split screen in OpenCV BGR format."""
        rgb_panel = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        depth_u8 = np.clip(normalized_proximity * 255.0, 0, 255).astype(np.uint8)
        depth_panel = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)

        detections = list(fused_detections)
        risks = list(assessments or [])
        grasps = list(grasp_analyses or [])
        support = list(support_relations or [])
        self._last_rgb_width = rgb_panel.shape[1]
        # Forward flight corridor used by the risk analyzer.
        corridor_left = int(rgb_panel.shape[1] * 0.25)
        corridor_right = int(rgb_panel.shape[1] * 0.75)
        cv2.line(
            rgb_panel,
            (corridor_left, 0),
            (corridor_left, rgb_panel.shape[0]),
            (90, 90, 90),
            1,
        )
        cv2.line(
            rgb_panel,
            (corridor_right, 0),
            (corridor_right, rgb_panel.shape[0]),
            (90, 90, 90),
            1,
        )

        for index, item in enumerate(detections):
            risk = risks[index] if index < len(risks) else None
            color = (
                self._risk_colors.get(risk.level, (255, 255, 255))
                if risk is not None
                else self._colors.get(item.depth_label, (255, 255, 255))
            )
            if item.mask is not None and item.mask.shape == rgb_frame.shape[:2]:
                overlay = np.zeros_like(rgb_panel)
                overlay[item.mask] = color
                rgb_panel = cv2.addWeighted(rgb_panel, 1.0, overlay, 0.22, 0.0)
            x1, y1, x2, y2 = item.bounding_box
            cv2.rectangle(rgb_panel, (x1, y1), (x2, y2), color, 2)
            if item.track_id is not None and item.track_id == target_track_id:
                cv2.rectangle(
                    rgb_panel,
                    (x1 - 2, y1 - 2),
                    (x2 + 2, y2 + 2),
                    (255, 0, 255),
                    3,
                )
            cv2.circle(rgb_panel, item.center, 3, color, -1)
            cv2.rectangle(depth_panel, (x1, y1), (x2, y2), color, 2)
            identifier = (
                f"#{item.track_id} " if item.track_id is not None else ""
            )
            risk_label = f" | {risk.level}" if risk is not None else ""
            label = (
                f"{identifier}{item.object_name} {item.confidence:.0%} | "
                f"Z {item.estimated_depth:.2f} m | "
                f"Dconf {item.depth_confidence:.0%}{risk_label}"
            )
            self._draw_label(rgb_panel, label, (x1, max(20, y1 - 7)), color)
            if item.position_xyz is not None:
                x, y, z = item.position_xyz
                xyz_label = f"XYZ ({x:+.2f}, {y:+.2f}, {z:.2f}) m"
                self._draw_label(
                    rgb_panel,
                    xyz_label,
                    (x1, min(rgb_panel.shape[0] - 5, y1 + 20)),
                    color,
                )
            ttc_text = (
                f"{item.time_to_collision_seconds:.1f}s"
                if item.time_to_collision_seconds is not None
                else "n/a"
            )
            motion_label = (
                f"Vz {item.relative_velocity_mps:+.2f} m/s | TTC {ttc_text}"
            )
            self._draw_label(
                depth_panel,
                motion_label,
                (x1, max(75, y1 - 7)),
                color,
            )
            grasp = grasps[index] if index < len(grasps) else None
            support_relation = support[index] if index < len(support) else None
            if grasp is not None:
                cv2.drawMarker(
                    rgb_panel,
                    grasp.grasp_pixel,
                    (255, 0, 255),
                    cv2.MARKER_CROSS,
                    15,
                    2,
                )
                radians = np.radians(grasp.orientation_degrees)
                direction = (
                    int(25 * np.cos(radians)),
                    int(25 * np.sin(radians)),
                )
                cv2.line(
                    rgb_panel,
                    (
                        grasp.grasp_pixel[0] - direction[0],
                        grasp.grasp_pixel[1] - direction[1],
                    ),
                    (
                        grasp.grasp_pixel[0] + direction[0],
                        grasp.grasp_pixel[1] + direction[1],
                    ),
                    (255, 0, 255),
                    2,
                )
                if item.track_id == target_track_id:
                    support_text = ""
                    if (
                        support_relation is not None
                        and support_relation.geometric_range_meters is not None
                    ):
                        support_text = (
                            f" | plane {support_relation.geometric_range_meters:.2f}m"
                            f" h {support_relation.estimated_object_height_meters:.2f}m"
                        )
                    self._draw_label(
                        rgb_panel,
                        (
                            f"GRASP {grasp.score:.0%} "
                            f"{grasp.recommendation} | "
                            f"axis {grasp.orientation_degrees:.0f}deg"
                            f"{support_text}"
                        ),
                        (x1, min(rgb_panel.shape[0] - 5, y2 - 8)),
                        (255, 0, 255),
                    )

        self._draw_label(
            rgb_panel,
            f"FPS {fps:.1f} | Objects {len(detections)}",
            (10, 25),
            (255, 255, 255),
        )
        if status_text:
            self._draw_label(
                rgb_panel,
                status_text,
                (10, 50),
                (80, 230, 255),
            )
        self._draw_label(
            depth_panel,
            "Estimated metric depth: red=near, blue=far",
            (10, 25),
            (255, 255, 255),
        )
        if overall_advisory:
            advisory_level = overall_advisory.split(":", 1)[0]
            advisory_color = self._risk_colors.get(
                advisory_level,
                (80, 230, 255),
            )
            self._draw_label(
                depth_panel,
                f"PERCEPTION ADVISORY: {overall_advisory}",
                (10, 50),
                advisory_color,
            )
        if mission_decision is not None:
            self._draw_label(
                rgb_panel,
                f"MISSION: {mission_decision.state.value} | {mission_decision.reason}",
                (10, 75),
                (255, 180, 80),
            )
        if quality_report is not None:
            quality_color = (
                (70, 220, 70)
                if quality_report.status == "GOOD"
                else (0, 220, 255)
                if quality_report.status == "FAIR"
                else (20, 20, 255)
            )
            self._draw_label(
                rgb_panel,
                (
                    f"IMAGE {quality_report.status} "
                    f"{quality_report.score:.0%} | {quality_report.reason}"
                ),
                (10, 100),
                quality_color,
            )
        if occupancy_grid is not None:
            inset_width = min(240, depth_panel.shape[1] // 2)
            inset_height = int(
                occupancy_grid.shape[0]
                * inset_width
                / occupancy_grid.shape[1]
            )
            inset = cv2.resize(
                occupancy_grid,
                (inset_width, inset_height),
                interpolation=cv2.INTER_NEAREST,
            )
            top = max(0, depth_panel.shape[0] - inset_height - 8)
            left = depth_panel.shape[1] - inset_width - 8
            depth_panel[top : top + inset_height, left : left + inset_width] = inset

        header_height = self.HEADER_HEIGHT
        separator_width = 4
        height, width = rgb_panel.shape[:2]
        header = np.full(
            (header_height, width * 2 + separator_width, 3),
            28,
            dtype=np.uint8,
        )
        cv2.putText(
            header,
            "RGB FRAME",
            (width // 2 - 55, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            header,
            "DEPTH MAP",
            (width + separator_width + width // 2 - 60, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        separator = np.full((height, separator_width, 3), 235, dtype=np.uint8)
        body = cv2.hconcat([rgb_panel, separator, depth_panel])
        return cv2.vconcat([header, body])

    @staticmethod
    def _draw_label(
        image: np.ndarray,
        text: str,
        origin: tuple[int, int],
        color: tuple[int, int, int],
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.5
        thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, scale, thickness
        )
        x, y = origin
        x = max(0, min(x, image.shape[1] - text_width - 6))
        y = max(text_height + 5, min(y, image.shape[0] - baseline - 2))
        cv2.rectangle(
            image,
            (x, y - text_height - 5),
            (x + text_width + 6, y + baseline + 2),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            image,
            text,
            (x + 3, y),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    def show(
        self,
        dashboard: np.ndarray,
    ) -> tuple[bool, tuple[int, int] | None]:
        """Show dashboard and return continue flag plus RGB-panel click."""
        if not self._mouse_callback_ready:
            cv2.namedWindow(self.WINDOW_NAME)
            cv2.setMouseCallback(self.WINDOW_NAME, self._mouse_callback)
            self._mouse_callback_ready = True
        cv2.imshow(self.WINDOW_NAME, dashboard)
        key = cv2.waitKey(1) & 0xFF
        click = self._pending_click
        self._pending_click = None
        if click is not None and click != (-1, -1):
            x, y = click
            y -= self.HEADER_HEIGHT
            if not (0 <= x < self._last_rgb_width and y >= 0):
                click = None
            else:
                click = (x, y)
        return key not in (ord("q"), 27), click

    def _mouse_callback(
        self,
        event: int,
        x: int,
        y: int,
        _flags: int,
        _parameter: object,
    ) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self._pending_click = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._pending_click = (-1, -1)

    @staticmethod
    def close() -> None:
        """Destroy all OpenCV GUI windows."""
        cv2.destroyAllWindows()
