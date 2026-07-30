"""Calibrate webcam focal length using a flat object of known width."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.camera import CameraError, WebcamVideoSource
from src.geometry import CameraIntrinsics

PROJECT_ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("known_object_calibration")


def estimate_focal_length_pixels(
    pixel_width: float,
    object_width_meters: float,
    distance_meters: float,
) -> float:
    """Estimate focal length using f = pixel_width * distance / real_width."""
    if pixel_width <= 0 or object_width_meters <= 0 or distance_meters <= 0:
        raise ValueError("Pixel width, object width, and distance must be positive")
    return float(pixel_width * distance_meters / object_width_meters)


@dataclass
class ClickState:
    points: list[tuple[int, int]] = field(default_factory=list)

    def callback(
        self,
        event: int,
        x: int,
        y: int,
        _flags: int,
        _parameter: object,
    ) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) >= 2:
                self.points.clear()
            self.points.append((x, y))


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument(
        "--object-width",
        type=float,
        default=0.210,
        help="Known object width in metres; A4 short edge is 0.210.",
    )
    parser.add_argument(
        "--distance",
        type=float,
        default=0.50,
        help="Camera-lens to object-plane distance in metres.",
    )
    parser.add_argument("--minimum-samples", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "camera_intrinsics.json",
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> Path:
    if args.object_width <= 0 or args.distance <= 0:
        raise ValueError("Object width and distance must be positive")
    if args.minimum_samples < 3:
        raise ValueError("minimum-samples must be at least 3")

    window = "Known-Width Camera Calibration"
    clicks = ClickState()
    focal_samples: list[float] = []
    source = WebcamVideoSource(
        args.camera_index,
        (args.width, args.height),
    )
    try:
        source.open()
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, clicks.callback)
        while True:
            rgb = source.read()
            preview = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for point in clicks.points:
                cv2.circle(preview, point, 6, (0, 255, 255), -1)
            current_focal = None
            if len(clicks.points) == 2:
                cv2.line(
                    preview,
                    clicks.points[0],
                    clicks.points[1],
                    (0, 255, 255),
                    2,
                )
                pixel_width = abs(clicks.points[1][0] - clicks.points[0][0])
                if pixel_width > 0:
                    current_focal = estimate_focal_length_pixels(
                        pixel_width,
                        args.object_width,
                        args.distance,
                    )

            cv2.rectangle(
                preview,
                (0, 0),
                (preview.shape[1], 72),
                (20, 20, 20),
                -1,
            )
            line_one = (
                f"Known width {args.object_width:.3f} m at "
                f"{args.distance:.3f} m | samples "
                f"{len(focal_samples)}/{args.minimum_samples}"
            )
            line_two = (
                "Click LEFT and RIGHT edges | SPACE accept | R reset | "
                "S save | Q quit"
            )
            if current_focal is not None:
                line_two = f"Current focal {current_focal:.1f} px | " + line_two
            cv2.putText(
                preview,
                line_one,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (80, 230, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                preview,
                line_two,
                (10, 53),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                raise KeyboardInterrupt
            if key == ord("r"):
                clicks.points.clear()
                focal_samples.clear()
            if key == ord(" ") and current_focal is not None:
                focal_samples.append(current_focal)
                clicks.points.clear()
                LOGGER.info(
                    "Accepted sample %d: %.2f px",
                    len(focal_samples),
                    current_focal,
                )
            if key == ord("s"):
                if len(focal_samples) < args.minimum_samples:
                    LOGGER.warning(
                        "Need %d more samples.",
                        args.minimum_samples - len(focal_samples),
                    )
                    continue
                break
    finally:
        source.release()
        cv2.destroyAllWindows()

    focal = float(np.median(focal_samples))
    dispersion = float(np.median(np.abs(np.asarray(focal_samples) - focal)))
    intrinsics = CameraIntrinsics(
        fx=focal,
        fy=focal,
        cx=(args.width - 1) * 0.5,
        cy=(args.height - 1) * 0.5,
        width=args.width,
        height=args.height,
        calibrated=True,
        calibration_method="known_width",
    )
    saved = intrinsics.save(args.output)
    LOGGER.info(
        "Saved %s | focal %.2f px | sample MAD %.2f px",
        saved,
        focal,
        dispersion,
    )
    return saved


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        run(parse_arguments())
        return 0
    except KeyboardInterrupt:
        LOGGER.info("Calibration cancelled.")
        return 0
    except (CameraError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
