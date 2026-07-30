"""Deterministic unit tests for the qualification perception pipeline."""

from __future__ import annotations

import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import cv2

from calibrate_camera import (
    detect_chessboard,
    is_diverse_view,
    viewpoint_signature,
)
from calibrate_known_object import estimate_focal_length_pixels
from evaluate_accuracy import run as evaluate_accuracy
from generate_chessboard import generate as generate_chessboard
from main import _find_clicked_object
from src.avoidance import ObstacleRiskAnalyzer
from src.calibration import CalibrationProfile
from src.fusion import RGBDepthFusion
from src.geometry import CameraIntrinsics, ObjectLocalizer
from src.grasping import GraspAnalysis, GraspabilityAnalyzer
from src.image_quality import ImageQualityMonitor
from src.mission import MissionState, MissionStateMachine
from src.occupancy import OccupancyGridBuilder
from src.recording import SessionRecorder
from src.support_plane import SupportPlaneEstimator
from src.telemetry import TelemetryRecorder
from src.tracking import TemporalObjectFilter
from src.utils import Detection, FusedDetection


class CorePipelineTests(unittest.TestCase):
    def test_grasp_point_orientation_and_click_selection(self) -> None:
        mask = np.zeros((480, 640), dtype=bool)
        mask[150:350, 290:350] = True
        item = replace(
            self._fused(name="bottle", distance=1.0),
            mask=mask,
            tracking_stability=1.0,
        )
        analyzer = GraspabilityAnalyzer(
            CameraIntrinsics.approximate(640, 480),
            (640, 480),
        )
        result = analyzer.analyze([item])[0]
        self.assertTrue(mask[result.grasp_pixel[1], result.grasp_pixel[0]])
        self.assertGreater(result.score, 0.7)
        self.assertTrue(80 <= result.orientation_degrees <= 100)
        self.assertEqual(_find_clicked_object([item], (320, 240)), item)

    def test_velocity_ttc_and_mission_state(self) -> None:
        tracker = TemporalObjectFilter(base_alpha=0.5)
        initial = replace(
            self._fused(name="bottle", distance=1.0),
            tracking_stability=1.0,
        )
        tracker.update([initial], 0, timestamp=0.0, measurement_updated=True)
        approaching = tracker.update(
            [replace(initial, estimated_depth=0.5)],
            1,
            timestamp=1.0,
            measurement_updated=True,
        )[0]
        self.assertLess(approaching.relative_velocity_mps, 0)
        self.assertIsNotNone(approaching.time_to_collision_seconds)

        risk_analyzer = ObstacleRiskAnalyzer((640, 480))
        risk_analyzer.select_target(approaching.track_id, "bottle")
        risks, _ = risk_analyzer.analyze([approaching])
        grasp = GraspAnalysis(
            approaching.track_id,
            "bottle",
            0.85,
            approaching.center,
            (0.0, 0.0, approaching.estimated_depth),
            90.0,
            15.0,
            "SUITABLE",
        )
        decision = MissionStateMachine().update(
            [replace(approaching, tracking_stability=1.0)],
            risks,
            [grasp],
            approaching.track_id,
        )
        self.assertEqual(decision.state, MissionState.GRASP_POINT_READY)

    def test_occupancy_support_plane_and_image_quality(self) -> None:
        intrinsics = CameraIntrinsics(
            500.0,
            500.0,
            320.0,
            240.0,
            640,
            480,
        )
        depth = np.full((480, 640), 2.0, dtype=np.float32)
        occupancy = OccupancyGridBuilder(intrinsics).build(
            depth,
            [self._fused(distance=2.0)],
        )
        self.assertEqual(occupancy.ndim, 3)
        self.assertGreater(float(occupancy.std()), 1.0)
        support = SupportPlaneEstimator(
            intrinsics,
            camera_height_meters=1.0,
        ).analyze([self._fused(distance=2.0)])[0]
        self.assertIsNotNone(support.geometric_range_meters)
        report = ImageQualityMonitor().process(
            np.zeros((100, 100, 3), dtype=np.uint8)
        )[1]
        self.assertEqual(report.status, "POOR")

    def test_known_width_focal_estimation(self) -> None:
        focal = estimate_focal_length_pixels(
            pixel_width=210.0,
            object_width_meters=0.210,
            distance_meters=0.50,
        )
        self.assertEqual(focal, 500.0)

    def test_generated_chessboard_is_detectable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            board_path = generate_chessboard(
                9,
                6,
                80,
                40,
                Path(directory) / "board.png",
            )
            gray = cv2.imread(str(board_path), cv2.IMREAD_GRAYSCALE)
            found, corners, _ = detect_chessboard(gray, (9, 6))
            self.assertTrue(found)
            self.assertIsNotNone(corners)
            self.assertEqual(len(corners), 54)
            signature = viewpoint_signature(
                corners,
                (gray.shape[1], gray.shape[0]),
            )
            self.assertTrue(is_diverse_view(signature, []))
            self.assertFalse(is_diverse_view(signature, [signature]))

    def test_mask_fusion_rejects_box_background(self) -> None:
        depth = np.full((100, 120), 8.0, dtype=np.float32)
        mask = np.zeros_like(depth, dtype=bool)
        mask[20:90, 50:70] = True
        depth[mask] = 1.4
        detection = Detection(
            "chair",
            0.9,
            (10, 10, 110, 95),
            (60, 55),
            track_id=4,
            mask=mask,
        )
        result = RGBDepthFusion().fuse([detection], depth)[0]
        self.assertAlmostEqual(result.estimated_depth, 1.4, places=2)
        self.assertEqual(result.track_id, 4)
        self.assertGreater(result.depth_confidence, 0.8)

    def test_one_and_two_point_metric_calibration(self) -> None:
        profile = CalibrationProfile()
        profile.add_sample(1.36, 0.30)
        self.assertAlmostEqual(profile.scale, 0.30 / 1.36)
        profile.add_sample(2.20, 1.00)
        self.assertAlmostEqual(
            profile.scale * 1.36 + profile.offset_meters,
            0.30,
        )
        self.assertAlmostEqual(
            profile.scale * 2.20 + profile.offset_meters,
            1.00,
        )

    def test_camera_coordinate_localization(self) -> None:
        intrinsics = CameraIntrinsics(
            fx=500.0,
            fy=500.0,
            cx=320.0,
            cy=240.0,
            width=640,
            height=480,
        )
        item = self._fused(center=(420, 190), distance=2.0)
        localized = ObjectLocalizer(intrinsics).localize([item])[0]
        self.assertEqual(localized.position_xyz, (0.4, -0.2, 2.0))

    def test_temporal_filter_rejects_depth_jump(self) -> None:
        tracker = TemporalObjectFilter(
            base_alpha=0.5,
            maximum_depth_jump_meters=0.5,
        )
        first = tracker.update([self._fused(distance=1.0)], 0)[0]
        jumped = tracker.update([self._fused(distance=4.0)], 1)[0]
        self.assertEqual(first.estimated_depth, 1.0)
        self.assertLess(jumped.estimated_depth, 1.5)

    def test_target_is_excluded_but_person_is_protected(self) -> None:
        analyzer = ObstacleRiskAnalyzer((640, 480), target_class="bottle")
        bottle = replace(self._fused(name="bottle", distance=0.5), track_id=1)
        person = replace(self._fused(name="person", distance=0.5), track_id=2)
        assessments, advisory = analyzer.analyze([bottle, person])
        self.assertTrue(assessments[0].is_target)
        self.assertFalse(assessments[1].is_target)
        self.assertEqual(assessments[1].level, "CRITICAL")
        self.assertIn("CRITICAL", advisory)

    def test_telemetry_and_accuracy_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            item = self._fused(distance=1.0)
            risks, advisory = ObstacleRiskAnalyzer((640, 480)).analyze([item])
            recorder = TelemetryRecorder(root / "telemetry.csv")
            recorder.record(0, 12.0, [item], risks, advisory)
            recorder.close()
            self.assertGreater((root / "telemetry.csv").stat().st_size, 100)

            measurements = root / "measurements.csv"
            with measurements.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["actual_m", "predicted_m"])
                writer.writerow([0.5, 0.55])
                writer.writerow([1.0, 0.95])
                writer.writerow([2.0, 2.10])
            metrics = evaluate_accuracy(measurements, root / "evaluation")
            self.assertAlmostEqual(metrics["mae_m"], 0.0666666667)
            self.assertTrue((root / "evaluation" / "accuracy_plot.png").is_file())

            recorder = SessionRecorder(root / "session", fps=10.0)
            rgb = np.zeros((64, 96, 3), dtype=np.uint8)
            dashboard = np.zeros((80, 160, 3), dtype=np.uint8)
            recorder.record(0, rgb, dashboard, np.ones((64, 96)), True)
            recorder.record(1, rgb, dashboard, np.ones((64, 96)), False)
            recorder.close()
            self.assertTrue((root / "session" / "rgb.mp4").is_file())
            self.assertTrue((root / "session" / "dashboard.mp4").is_file())
            self.assertTrue((root / "session" / "metadata.json").is_file())

    @staticmethod
    def _fused(
        name: str = "box",
        center: tuple[int, int] = (320, 240),
        distance: float = 1.0,
    ) -> FusedDetection:
        return FusedDetection(
            object_name=name,
            confidence=0.9,
            bounding_box=(250, 150, 390, 350),
            center=center,
            estimated_depth=distance,
            depth_label="Near",
            track_id=3,
            depth_confidence=0.9,
            position_xyz=(0.0, 0.0, distance),
        )


if __name__ == "__main__":
    unittest.main()
