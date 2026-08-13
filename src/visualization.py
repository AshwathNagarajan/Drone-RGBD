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
    SIDE_PANEL_WIDTH = 420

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
        """Create an annotated RGB dashboard in OpenCV BGR format."""
        rgb_panel = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

        detections = list(fused_detections)
        risks = list(assessments or [])
        grasps = list(grasp_analyses or [])
        support = list(support_relations or [])
        self._last_rgb_width = rgb_panel.shape[1]
        self._draw_alignment_grid(rgb_panel)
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
            identifier = (
                f"#{item.track_id} " if item.track_id is not None else ""
            )
            risk_label = f" | {risk.level}" if risk is not None else ""
            label = (
                f"{identifier}{item.object_name} {item.confidence:.0%} | "
                f"DIST {item.estimated_depth:.2f} m | "
                f"conf {item.depth_confidence:.0%}{risk_label}"
            )
            self._draw_label(rgb_panel, label, (x1, max(20, y1 - 7)), color)
            if item.position_xyz is not None:
                x, y, z = item.position_xyz
                xyz_label = (
                    f"raw {item.raw_depth_meters:.2f}m | "
                    f"geo {item.geometric_depth_meters:.2f}m"
                    if item.geometric_depth_meters is not None
                    else f"raw {item.raw_depth_meters:.2f}m"
                )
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
                rgb_panel,
                motion_label,
                (x1, min(rgb_panel.shape[0] - 5, y2 + 18)),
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
        if overall_advisory:
            advisory_level = overall_advisory.split(":", 1)[0]
            advisory_color = self._risk_colors.get(
                advisory_level,
                (80, 230, 255),
            )
            self._draw_label(
                rgb_panel,
                f"PERCEPTION ADVISORY: {overall_advisory}",
                (10, 125),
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
        header_height = self.HEADER_HEIGHT
        height, width = rgb_panel.shape[:2]
        side_panel = self._measurement_panel(
            height,
            detections,
            risks,
            overall_advisory,
            status_text,
            mission_decision,
        )
        header = np.full(
            (header_height, width + self.SIDE_PANEL_WIDTH, 3),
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
            "DISTANCE ESTIMATION",
            (width + 92, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        body = cv2.hconcat([rgb_panel, side_panel])
        return cv2.vconcat([header, body])

    def _measurement_panel(
        self,
        height: int,
        detections: list[FusedDetection],
        risks: list[ObstacleAssessment],
        overall_advisory: str | None,
        status_text: str | None,
        mission_decision: MissionDecision | None,
    ) -> np.ndarray:
        panel = np.full((height, self.SIDE_PANEL_WIDTH, 3), 18, dtype=np.uint8)
        y = 30
        self._draw_plain(panel, "LIVE DISTANCE READOUT", (16, y), (255, 255, 255), 0.62, 2)
        y += 28
        if status_text:
            self._draw_plain(panel, status_text[:54], (16, y), (80, 230, 255), 0.42, 1)
            y += 24
        if overall_advisory:
            self._draw_plain(panel, overall_advisory[:54], (16, y), (0, 220, 255), 0.44, 1)
            y += 30
        if mission_decision is not None:
            self._draw_plain(panel, f"Mission: {mission_decision.state.value}", (16, y), (255, 180, 80), 0.44, 1)
            y += 30
        if not detections:
            self._draw_plain(panel, "No detected object distance yet", (16, y), (150, 150, 150), 0.48, 1)
            return panel
        for index, item in enumerate(detections[:8]):
            risk = risks[index] if index < len(risks) else None
            color = (
                self._risk_colors.get(risk.level, (255, 255, 255))
                if risk is not None
                else self._colors.get(item.depth_label, (255, 255, 255))
            )
            identifier = f"#{item.track_id} " if item.track_id is not None else ""
            self._draw_plain(
                panel,
                f"{identifier}{item.object_name}  {item.confidence:.0%}",
                (16, y),
                color,
                0.50,
                1,
            )
            y += 22
            self._draw_plain(
                panel,
                f"DISTANCE: {item.estimated_depth:.2f} m  ({item.depth_label})",
                (28, y),
                (255, 255, 255),
                0.56,
                2,
            )
            y += 24
            geo_text = (
                f"{item.geometric_depth_meters:.2f} m"
                if item.geometric_depth_meters is not None
                else "n/a"
            )
            self._draw_plain(
                panel,
                (
                    f"raw {item.raw_depth_meters:.2f} m | geo {geo_text} | "
                    f"{item.distance_method}"
                )[:58],
                (28, y),
                (170, 210, 255),
                0.39,
                1,
            )
            y += 30
            if y > height - 24:
                break
        return panel

    @staticmethod
    def _draw_alignment_grid(image: np.ndarray) -> None:
        height, width = image.shape[:2]
        for fraction in (0.25, 0.5, 0.75):
            x = int(width * fraction)
            y = int(height * fraction)
            cv2.line(image, (x, 0), (x, height), (70, 70, 70), 1)
            cv2.line(image, (0, y), (width, y), (70, 70, 70), 1)
        cv2.drawMarker(
            image,
            (width // 2, height // 2),
            (255, 255, 255),
            cv2.MARKER_CROSS,
            18,
            1,
        )

    @staticmethod
    def _draw_plain(
        image: np.ndarray,
        text: str,
        origin: tuple[int, int],
        color: tuple[int, int, int],
        scale: float,
        thickness: int,
    ) -> None:
        cv2.putText(
            image,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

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
