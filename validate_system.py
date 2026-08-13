"""Generate a reproducible Phase 1-2 validation report."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch

from src.avoidance import ObstacleRiskAnalyzer
from src.camera import WebcamVideoSource
from src.depth_estimator import DepthEstimator
from src.distance_estimator import BoardlessDistanceEstimator
from src.fusion import RGBDepthFusion
from src.geometry import CameraIntrinsics, ObjectLocalizer
from src.tracking import TemporalObjectFilter
from src.utils import Detection, FusedDetection
from src.visualization import RGBDVisualizer
from src.yolo_detector import YOLODetector

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "validation_report.json",
    )
    return parser.parse_args()


class ValidationReport:
    def __init__(self) -> None:
        self.checks: dict[str, dict[str, Any]] = {}

    def check(self, name: str, action: Callable[[], Any]) -> Any:
        started = time.perf_counter()
        try:
            details = action()
            self.checks[name] = {
                "status": "PASS",
                "duration_seconds": time.perf_counter() - started,
                "details": details,
            }
            return details
        except Exception as exc:
            self.checks[name] = {
                "status": "FAIL",
                "duration_seconds": time.perf_counter() - started,
                "error": f"{type(exc).__name__}: {exc}",
            }
            return None

    @property
    def passed(self) -> bool:
        return all(item["status"] == "PASS" for item in self.checks.values())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def synthetic_pipeline_check() -> dict[str, Any]:
    mask = np.zeros((120, 160), dtype=bool)
    mask[20:110, 45:115] = True
    depth = np.full((120, 160), 6.0, dtype=np.float32)
    depth[mask] = 1.2
    detection = Detection(
        "bottle",
        0.93,
        (40, 15, 120, 115),
        (80, 65),
        track_id=7,
        mask=mask,
    )
    fused = RGBDepthFusion().fuse([detection], depth)
    if len(fused) != 1 or abs(fused[0].estimated_depth - 1.2) > 0.01:
        raise AssertionError("Mask-aware fusion did not isolate foreground")
    intrinsics = CameraIntrinsics.approximate(160, 120)
    localized = ObjectLocalizer(intrinsics).localize(fused)
    stabilized = TemporalObjectFilter().update(localized, 0)
    risks, advisory = ObstacleRiskAnalyzer((160, 120)).analyze(stabilized)
    if risks[0].level not in {"HIGH", "CRITICAL"}:
        raise AssertionError("Close corridor obstacle was not prioritized")
    dashboard = RGBDVisualizer().render(
        np.zeros((120, 160, 3), dtype=np.uint8),
        np.ones((120, 160), dtype=np.float32),
        stabilized,
        15.0,
        "VALIDATION",
        risks,
        advisory,
    )
    return {
        "foreground_distance_m": fused[0].estimated_depth,
        "position_xyz": localized[0].position_xyz,
        "risk_level": risks[0].level,
        "advisory": advisory,
        "dashboard_shape": dashboard.shape,
    }


def run(args: argparse.Namespace) -> tuple[ValidationReport, dict[str, Any]]:
    report = ValidationReport()
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "opencv": cv2.__version__,
    }

    def assets() -> dict[str, Any]:
        metric = (
            PROJECT_ROOT
            / "checkpoints"
            / "depth_anything_v2_metric_hypersim_vits.pth"
        )
        segmentation_candidates = [
            PROJECT_ROOT / "models" / "yolo11s-seg.pt",
            PROJECT_ROOT / "models" / "yolo11n-seg.pt",
        ]
        segmentation = next(
            (path for path in segmentation_candidates if path.is_file()),
            segmentation_candidates[-1],
        )
        for path in (metric, segmentation):
            if not path.is_file() or path.stat().st_size < 1_000_000:
                raise FileNotFoundError(path)
        return {
            metric.name: {
                "bytes": metric.stat().st_size,
                "sha256": sha256(metric),
            },
            segmentation.name: {
                "bytes": segmentation.stat().st_size,
                "sha256": sha256(segmentation),
            },
        }

    report.check("model_assets", assets)
    report.check("synthetic_pipeline", synthetic_pipeline_check)

    captured: dict[str, Any] = {}

    def camera_check() -> dict[str, Any]:
        source = WebcamVideoSource(args.camera_index, (320, 240))
        try:
            source.open()
            frame = source.read()
            second_frame = source.read()
        finally:
            source.release()
        captured["frame"] = frame
        captured["second_frame"] = second_frame
        return {
            "shape": frame.shape,
            "dtype": str(frame.dtype),
            "mean_intensity": float(frame.mean()),
        }

    report.check("camera", camera_check)

    if not args.skip_models and "frame" in captured:
        frame = captured["frame"]
        second_frame = captured["second_frame"]

        def full_models() -> dict[str, Any]:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            detector = YOLODetector(
                PROJECT_ROOT / "models",
                device,
                image_size=320,
            )
            depth_model = DepthEstimator(
                PROJECT_ROOT / "depth_anything_v2",
                PROJECT_ROOT
                / "checkpoints"
                / "depth_anything_v2_metric_hypersim_vits.pth",
                device,
                input_size=140,
            )
            started = time.perf_counter()
            first_detections = detector.detect(frame)
            detections = detector.detect(second_frame)
            detection_seconds = (time.perf_counter() - started) / 2.0
            started = time.perf_counter()
            metric_depth, _ = depth_model.estimate(frame)
            depth_seconds = time.perf_counter() - started
            intrinsics = CameraIntrinsics.load_or_approximate(
                PROJECT_ROOT / "camera_intrinsics.json",
                frame.shape[1],
                frame.shape[0],
            )
            fused = RGBDepthFusion(
                distance_estimator=BoardlessDistanceEstimator(intrinsics)
            ).fuse(detections, metric_depth)
            first_ids = {
                item.track_id
                for item in first_detections
                if item.track_id is not None
            }
            second_ids = {
                item.track_id
                for item in detections
                if item.track_id is not None
            }
            return {
                "detector_model": detector.model_name,
                "detections": len(detections),
                "tracked_ids": [
                    item.track_id
                    for item in detections
                    if item.track_id is not None
                ],
                "persistent_ids_across_frames": sorted(
                    first_ids.intersection(second_ids)
                ),
                "segmentation_masks": sum(
                    item.mask is not None for item in detections
                ),
                "fused_objects": len(fused),
                "distance_methods": sorted(
                    {item.distance_method for item in fused}
                ),
                "detection_seconds": detection_seconds,
                "depth_seconds": depth_seconds,
            }

        report.check("pretrained_models", full_models)

    payload = {
        "status": "PASS" if report.passed else "FAIL",
        "generated_unix_time": time.time(),
        "environment": environment,
        "checks": report.checks,
    }
    output = args.output.expanduser().resolve()
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return report, payload


def main() -> int:
    report, payload = run(parse_arguments())
    print(json.dumps(payload, indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
