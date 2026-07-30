"""Live RGB-D perception, tracking, localization, and safety application."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.calibration import CalibrationProfile
from src.avoidance import ObstacleRiskAnalyzer
from src.camera import CameraError, WebcamVideoSource
from src.depth_estimator import DepthEstimator
from src.fusion import MetricDistanceCalibrator, RGBDepthFusion
from src.geometry import CameraIntrinsics, ObjectLocalizer
from src.grasping import GraspabilityAnalyzer
from src.image_quality import ImageQualityMonitor
from src.mission import MissionStateMachine
from src.occupancy import OccupancyGridBuilder
from src.recording import SessionRecorder
from src.support_plane import SupportPlaneEstimator
from src.telemetry import TelemetryRecorder
from src.tracking import TemporalObjectFilter
from src.utils import FPSMeter, select_device
from src.visualization import RGBDVisualizer
from src.yolo_detector import YOLODetector

PROJECT_ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("rgbd_aerial_system")


def parse_arguments() -> argparse.Namespace:
    """Parse command-line runtime configuration."""
    parser = argparse.ArgumentParser(
        description=(
            "Live YOLO + Depth Anything V2 RGB-D perception using a webcam."
        )
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument(
        "--profile",
        choices=("fast", "balanced", "accurate"),
        default="balanced",
        help="Adaptive inference-quality profile; explicit sizes override it.",
    )
    parser.add_argument(
        "--yolo-size",
        type=int,
        default=None,
        help="YOLO input size. Auto: 320 on CPU, 640 on CUDA.",
    )
    parser.add_argument(
        "--depth-size",
        type=int,
        default=None,
        help="Depth input size. Auto: 280 on CPU, 392 on CUDA.",
    )
    parser.add_argument(
        "--detect-every",
        type=int,
        default=None,
        help="Run YOLO every N frames. Auto: 2 on CPU, 1 on CUDA.",
    )
    parser.add_argument(
        "--depth-every",
        type=int,
        default=None,
        help="Run metric depth every N frames. Auto: 5 on CPU, 1 on CUDA.",
    )
    parser.add_argument(
        "--near-threshold",
        type=float,
        default=2.0,
        help="Upper distance in metres for the Near label.",
    )
    parser.add_argument(
        "--medium-threshold",
        type=float,
        default=5.0,
        help="Upper distance in metres for the Medium label.",
    )
    parser.add_argument(
        "--metric-scale",
        type=float,
        default=None,
        help="Override the saved camera-calibration scale.",
    )
    parser.add_argument(
        "--metric-offset",
        type=float,
        default=None,
        help="Override the saved camera-calibration offset in metres.",
    )
    parser.add_argument(
        "--calibration-file",
        type=Path,
        default=PROJECT_ROOT / "calibration.json",
        help="Persistent camera metric-calibration profile.",
    )
    parser.add_argument(
        "--calibrate-distance",
        type=float,
        default=None,
        metavar="METERS",
        help=(
            "Collect a reference object at this measured distance and save it "
            "to the camera profile."
        ),
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=12,
        help="Fresh depth readings collected for each calibration point.",
    )
    parser.add_argument(
        "--calibration-class",
        type=str,
        default=None,
        help="Optional YOLO class to use during guided calibration.",
    )
    parser.add_argument(
        "--reset-calibration",
        action="store_true",
        help="Delete the saved calibration profile before starting.",
    )
    parser.add_argument(
        "--intrinsics-file",
        type=Path,
        default=PROJECT_ROOT / "camera_intrinsics.json",
        help="Saved chessboard camera-intrinsics profile.",
    )
    parser.add_argument(
        "--horizontal-fov",
        type=float,
        default=60.0,
        help="Fallback horizontal field of view when intrinsics are absent.",
    )
    parser.add_argument(
        "--target-class",
        type=str,
        default=None,
        help="Selected grasp-target class; other objects remain obstacles.",
    )
    parser.add_argument(
        "--critical-distance",
        type=float,
        default=0.75,
        help="Obstacle distance that triggers a critical advisory.",
    )
    parser.add_argument(
        "--warning-distance",
        type=float,
        default=2.0,
        help="Obstacle distance that triggers corridor warnings.",
    )
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="Disable ByteTrack persistent IDs.",
    )
    parser.add_argument(
        "--detector-model",
        type=Path,
        default=None,
        help="Optional PT/ONNX/OpenVINO YOLO model path.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="Override PyTorch CPU inference thread count.",
    )
    parser.add_argument(
        "--telemetry",
        type=Path,
        default=None,
        metavar="CSV_PATH",
        help="Record object, 3D, depth-confidence, and risk telemetry.",
    )
    parser.add_argument(
        "--uncertainty",
        action="store_true",
        help="Use flip-consistency depth uncertainty (two depth passes).",
    )
    parser.add_argument(
        "--enhance-image",
        action="store_true",
        help="Apply conservative CLAHE enhancement to poor-quality frames.",
    )
    parser.add_argument(
        "--camera-height",
        type=float,
        default=None,
        help="Camera height above a support plane in metres.",
    )
    parser.add_argument(
        "--camera-pitch",
        type=float,
        default=0.0,
        help="Camera downward pitch in degrees for support-plane geometry.",
    )
    parser.add_argument(
        "--no-occupancy",
        action="store_true",
        help="Disable the estimated local occupancy inset.",
    )
    parser.add_argument(
        "--record-session",
        type=Path,
        default=None,
        metavar="DIRECTORY",
        help="Record RGB, dashboard, depth snapshots, and metadata.",
    )
    parser.add_argument(
        "--record-fps",
        type=float,
        default=20.0,
        help="Playback FPS written into recorded videos.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without an OpenCV window (useful for validation/benchmarking).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after this many frames; unlimited by default.",
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    """Initialize models once and execute the live perception loop."""
    calibration_path = args.calibration_file.expanduser().resolve()
    if args.reset_calibration:
        calibration_path.unlink(missing_ok=True)
        LOGGER.info("Reset calibration profile: %s", calibration_path)
    if args.calibrate_distance is not None and args.calibrate_distance <= 0:
        raise ValueError("--calibrate-distance must be positive")
    if args.calibration_samples < 3:
        raise ValueError("--calibration-samples must be at least 3")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be positive")

    calibration_profile = CalibrationProfile.load(calibration_path)
    effective_scale = (
        args.metric_scale
        if args.metric_scale is not None
        else calibration_profile.scale
    )
    effective_offset = (
        args.metric_offset
        if args.metric_offset is not None
        else calibration_profile.offset_meters
    )
    if args.metric_scale is not None or args.metric_offset is not None:
        calibration_status = (
            f"MANUAL CAL: scale {effective_scale:.3f}, "
            f"offset {effective_offset:+.2f} m"
        )
    else:
        calibration_status = calibration_profile.status

    device = select_device()
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            raise ValueError("--cpu-threads must be positive")
        torch.set_num_threads(args.cpu_threads)
    using_cuda = device.type == "cuda"
    cpu_profiles = {
        "fast": (320, 140, 3, 8),
        "balanced": (320, 280, 2, 5),
        "accurate": (640, 392, 1, 1),
    }
    cuda_profiles = {
        "fast": (416, 280, 1, 2),
        "balanced": (640, 392, 1, 1),
        "accurate": (640, 518, 1, 1),
    }
    profile_defaults = (
        cuda_profiles[args.profile] if using_cuda else cpu_profiles[args.profile]
    )
    yolo_size = (
        args.yolo_size if args.yolo_size is not None else profile_defaults[0]
    )
    depth_size = (
        args.depth_size
        if args.depth_size is not None
        else profile_defaults[1]
    )
    detect_every = (
        args.detect_every
        if args.detect_every is not None
        else profile_defaults[2]
    )
    depth_every = (
        args.depth_every
        if args.depth_every is not None
        else profile_defaults[3]
    )
    if detect_every < 1 or depth_every < 1:
        raise ValueError("--detect-every and --depth-every must be at least 1")

    LOGGER.info(
        "Performance profile %s: YOLO %dpx every %d frame(s), depth %dpx "
        "every %d frame(s)",
        args.profile,
        yolo_size,
        detect_every,
        depth_size,
        depth_every,
    )
    detector_model = args.detector_model
    optimized_detector = (
        PROJECT_ROOT / "models" / "yolo11n-seg_openvino_model"
    )
    if (
        detector_model is None
        and not using_cuda
        and yolo_size == 320
        and optimized_detector.is_dir()
    ):
        detector_model = optimized_detector
        LOGGER.info(
            "Using the verified OpenVINO detector automatically on CPU: %s",
            detector_model,
        )
    detector = YOLODetector(
        models_dir=PROJECT_ROOT / "models",
        device=device,
        confidence_threshold=args.confidence,
        image_size=yolo_size,
        enable_tracking=not args.no_tracking,
        model_path=detector_model,
    )
    depth_estimator = DepthEstimator(
        repository_path=PROJECT_ROOT / "depth_anything_v2",
        checkpoint_path=(
            PROJECT_ROOT
            / "checkpoints"
            / "depth_anything_v2_metric_hypersim_vits.pth"
        ),
        device=device,
        input_size=depth_size,
    )
    fusion = RGBDepthFusion(
        MetricDistanceCalibrator(
            near_threshold_meters=args.near_threshold,
            medium_threshold_meters=args.medium_threshold,
            scale=effective_scale,
            offset_meters=effective_offset,
        )
    )
    raw_fusion = RGBDepthFusion(
        MetricDistanceCalibrator(
            near_threshold_meters=args.near_threshold,
            medium_threshold_meters=args.medium_threshold,
        )
    )
    intrinsics = CameraIntrinsics.load_or_approximate(
        args.intrinsics_file,
        args.width,
        args.height,
        args.horizontal_fov,
    )
    localizer = ObjectLocalizer(intrinsics)
    temporal_filter = TemporalObjectFilter()
    grasp_analyzer = GraspabilityAnalyzer(
        intrinsics,
        (args.width, args.height),
    )
    support_estimator = SupportPlaneEstimator(
        intrinsics,
        args.camera_height,
        args.camera_pitch,
    )
    occupancy_builder = OccupancyGridBuilder(intrinsics)
    image_monitor = ImageQualityMonitor(args.enhance_image)
    mission = MissionStateMachine()
    risk_analyzer = ObstacleRiskAnalyzer(
        frame_size=(args.width, args.height),
        critical_distance_meters=args.critical_distance,
        warning_distance_meters=args.warning_distance,
        target_class=args.target_class,
    )
    intrinsics_status = (
        f"INTRINSICS {intrinsics.calibration_method.upper()}"
        if intrinsics.calibrated
        else "INTRINSICS APPROXIMATE"
    )
    calibration_status = f"{calibration_status} | {intrinsics_status}"
    visualizer = RGBDVisualizer()
    fps_meter = FPSMeter()
    telemetry = TelemetryRecorder(args.telemetry) if args.telemetry else None
    session_recorder = (
        SessionRecorder(args.record_session, args.record_fps)
        if args.record_session
        else None
    )
    if telemetry is not None:
        LOGGER.info("Recording telemetry to %s", telemetry.path)

    # Future UAV use changes only this injected VideoSource implementation.
    source = WebcamVideoSource(
        camera_index=args.camera_index,
        frame_size=(args.width, args.height),
    )
    try:
        with source:
            if args.headless:
                LOGGER.info("Pipeline ready in headless mode.")
            else:
                LOGGER.info(
                    "Pipeline ready. Press Q or Escape in the window to exit."
                )
            frame_index = 0
            run_started = time.perf_counter()
            cached_detections = []
            cached_metric_depth = None
            cached_display_proximity = None
            cached_uncertainty = None
            selected_target_id: int | None = None
            calibration_readings: list[float] = []
            calibration_target = args.calibrate_distance
            if calibration_target is not None:
                LOGGER.info(
                    "Calibration: place one clearly detected reference object "
                    "at %.2f m; collecting %d fresh depth readings.",
                    calibration_target,
                    args.calibration_samples,
                )
            while True:
                rgb_frame = intrinsics.undistort(source.read())
                rgb_frame, quality_report = image_monitor.process(rgb_frame)
                if frame_index % detect_every == 0:
                    cached_detections = detector.detect(rgb_frame)
                depth_was_updated = frame_index % depth_every == 0
                if depth_was_updated:
                    if args.uncertainty:
                        (
                            cached_metric_depth,
                            cached_display_proximity,
                            cached_uncertainty,
                        ) = depth_estimator.estimate_with_uncertainty(rgb_frame)
                    else:
                        (
                            cached_metric_depth,
                            cached_display_proximity,
                        ) = depth_estimator.estimate(rgb_frame)
                        cached_uncertainty = None

                if calibration_target is not None and depth_was_updated:
                    raw_candidates = raw_fusion.fuse(
                        cached_detections,
                        cached_metric_depth,
                    )
                    if args.calibration_class:
                        requested_class = args.calibration_class.casefold()
                        raw_candidates = [
                            candidate
                            for candidate in raw_candidates
                            if candidate.object_name.casefold() == requested_class
                        ]
                    if raw_candidates:
                        reference = max(
                            raw_candidates,
                            key=lambda item: (
                                (item.bounding_box[2] - item.bounding_box[0])
                                * (item.bounding_box[3] - item.bounding_box[1])
                            ),
                        )
                        calibration_readings.append(reference.estimated_depth)
                        count = len(calibration_readings)
                        calibration_status = (
                            f"CALIBRATING {count}/{args.calibration_samples}: "
                            f"{reference.object_name} at {calibration_target:.2f} m"
                        )
                        LOGGER.info(
                            "Calibration reading %d/%d: raw %.3f m",
                            count,
                            args.calibration_samples,
                            reference.estimated_depth,
                        )
                        if count >= args.calibration_samples:
                            predicted_meters = float(
                                np.median(calibration_readings)
                            )
                            reading_mad = float(
                                np.median(
                                    np.abs(
                                        np.asarray(calibration_readings)
                                        - predicted_meters
                                    )
                                )
                            )
                            calibration_profile.add_sample(
                                predicted_meters,
                                calibration_target,
                            )
                            saved_path = calibration_profile.save(
                                calibration_path
                            )
                            fusion = RGBDepthFusion(
                                MetricDistanceCalibrator(
                                    near_threshold_meters=args.near_threshold,
                                    medium_threshold_meters=(
                                        args.medium_threshold
                                    ),
                                    scale=calibration_profile.scale,
                                    offset_meters=(
                                        calibration_profile.offset_meters
                                    ),
                                )
                            )
                            calibration_status = (
                                f"{calibration_profile.status} | "
                                f"{intrinsics_status}"
                            )
                            LOGGER.info(
                                "Calibration saved to %s | actual %.3f m, "
                                "raw median %.3f m, reading MAD %.3f m",
                                saved_path,
                                calibration_target,
                                predicted_meters,
                                reading_mad,
                            )
                            calibration_target = None
                    else:
                        requested = args.calibration_class or "largest object"
                        calibration_status = (
                            f"CALIBRATION WAITING: show {requested}"
                        )

                # Both caches are populated on frame zero. Reusing them between
                # neural-network updates keeps CPU display responsive.
                fused = fusion.fuse(
                    cached_detections,
                    cached_metric_depth,
                    cached_uncertainty,
                )
                localized = localizer.localize(fused)
                stabilized = temporal_filter.update(
                    localized,
                    frame_index,
                    time.monotonic(),
                    measurement_updated=depth_was_updated,
                )
                if selected_target_id is None and args.target_class:
                    automatic_target = next(
                        (
                            item
                            for item in stabilized
                            if item.object_name.casefold()
                            == args.target_class.casefold()
                            and item.track_id is not None
                        ),
                        None,
                    )
                    if automatic_target is not None:
                        selected_target_id = automatic_target.track_id
                        risk_analyzer.select_target(
                            automatic_target.track_id,
                            automatic_target.object_name,
                        )
                assessments, overall_advisory = risk_analyzer.analyze(stabilized)
                grasp_analyses = grasp_analyzer.analyze(stabilized)
                support_relations = support_estimator.analyze(stabilized)
                occupancy = (
                    None
                    if args.no_occupancy
                    else occupancy_builder.build(
                        cached_metric_depth,
                        stabilized,
                    )
                )
                mission_decision = mission.update(
                    stabilized,
                    assessments,
                    grasp_analyses,
                    selected_target_id,
                )
                fps = fps_meter.update()
                if telemetry is not None:
                    telemetry.record(
                        frame_index,
                        fps,
                        stabilized,
                        assessments,
                        overall_advisory,
                        grasp_analyses,
                        selected_target_id,
                        mission_decision.state.value,
                    )
                dashboard = visualizer.render(
                    rgb_frame,
                    cached_display_proximity,
                    stabilized,
                    fps,
                    calibration_status,
                    assessments,
                    overall_advisory,
                    grasp_analyses,
                    occupancy,
                    mission_decision,
                    quality_report,
                    support_relations,
                    selected_target_id,
                )
                if session_recorder is not None:
                    session_recorder.record(
                        frame_index,
                        rgb_frame,
                        dashboard,
                        cached_metric_depth,
                        depth_was_updated,
                    )
                if args.headless:
                    continue_running, clicked_pixel = True, None
                else:
                    continue_running, clicked_pixel = visualizer.show(dashboard)
                if clicked_pixel == (-1, -1):
                    selected_target_id = None
                    risk_analyzer.clear_target()
                    LOGGER.info("Cleared interactive grasp target.")
                elif clicked_pixel is not None:
                    clicked_target = _find_clicked_object(
                        stabilized,
                        clicked_pixel,
                    )
                    if clicked_target is not None:
                        selected_target_id = clicked_target.track_id
                        risk_analyzer.select_target(
                            clicked_target.track_id,
                            clicked_target.object_name,
                        )
                        LOGGER.info(
                            "Selected target #%s %s",
                            clicked_target.track_id,
                            clicked_target.object_name,
                        )
                frame_index += 1
                if not continue_running or (
                    args.max_frames is not None
                    and frame_index >= args.max_frames
                ):
                    break
            elapsed = max(time.perf_counter() - run_started, 1e-9)
            LOGGER.info(
                "Processed %d frames in %.2f s (%.2f FPS end-to-end).",
                frame_index,
                elapsed,
                frame_index / elapsed,
            )
    finally:
        if telemetry is not None:
            telemetry.close()
        if session_recorder is not None:
            session_recorder.close()
        source.release()
        visualizer.close()


def _find_clicked_object(
    objects: list,
    pixel: tuple[int, int],
):
    """Return the smallest segmented object containing an RGB-panel click."""
    x, y = pixel
    candidates = []
    for item in objects:
        if (
            item.mask is not None
            and 0 <= y < item.mask.shape[0]
            and 0 <= x < item.mask.shape[1]
            and bool(item.mask[y, x])
        ):
            candidates.append(item)
            continue
        x1, y1, x2, y2 = item.bounding_box
        if x1 <= x <= x2 and y1 <= y <= y2:
            candidates.append(item)
    return min(
        candidates,
        key=lambda item: (
            (item.bounding_box[2] - item.bounding_box[0])
            * (item.bounding_box[3] - item.bounding_box[1])
        ),
        default=None,
    )


def main() -> int:
    """Application entry point with concise, useful failure messages."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        run(parse_arguments())
        return 0
    except (CameraError, FileNotFoundError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        LOGGER.info("Stopped by user.")
        return 0
    except Exception:
        LOGGER.exception("The RGB-D pipeline stopped unexpectedly.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
