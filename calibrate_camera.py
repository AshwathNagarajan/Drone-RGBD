"""Interactive chessboard calibration for the laptop webcam."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.camera import CameraError, WebcamVideoSource
from src.geometry import CameraIntrinsics

PROJECT_ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("camera_calibration")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate laptop-camera intrinsics with a chessboard."
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--columns", type=int, default=9)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument(
        "--square-size",
        type=float,
        default=0.025,
        help="Physical chessboard square size in metres.",
    )
    parser.add_argument("--minimum-images", type=int, default=12)
    parser.add_argument(
        "--manual-capture",
        action="store_true",
        help="Disable automatic diverse-view capture; use Space only.",
    )
    parser.add_argument(
        "--capture-delay",
        type=float,
        default=0.8,
        help="Minimum seconds between automatic captures.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "camera_intrinsics.json",
    )
    return parser.parse_args()


def detect_chessboard(
    gray: np.ndarray,
    pattern_size: tuple[int, int],
) -> tuple[bool, np.ndarray | None, str]:
    """Detect inner corners using SB first and the classic method as fallback."""
    found, corners = cv2.findChessboardCornersSB(
        gray,
        pattern_size,
        flags=(
            cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_EXHAUSTIVE
            | cv2.CALIB_CB_ACCURACY
        ),
    )
    if found:
        return True, corners.astype(np.float32), "SB"

    found, corners = cv2.findChessboardCorners(
        gray,
        pattern_size,
        flags=(
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK
        ),
    )
    if not found:
        return False, None, "not found"
    refined = cv2.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001,
        ),
    )
    return True, refined.astype(np.float32), "classic"


def viewpoint_signature(
    corners: np.ndarray,
    image_size: tuple[int, int],
) -> np.ndarray:
    """Compact normalized board pose signature for duplicate rejection."""
    width, height = image_size
    points = corners.reshape(-1, 2)
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    centroid = points.mean(axis=0)
    edge = points[-1] - points[0]
    angle = np.arctan2(edge[1], edge[0]) / np.pi
    return np.asarray(
        [
            centroid[0] / width,
            centroid[1] / height,
            (maximum[0] - minimum[0]) / width,
            (maximum[1] - minimum[1]) / height,
            angle,
        ],
        dtype=np.float32,
    )


def is_diverse_view(
    signature: np.ndarray,
    previous_signatures: list[np.ndarray],
    minimum_distance: float = 0.055,
) -> bool:
    """Return True when the board pose adds useful calibration diversity."""
    if not previous_signatures:
        return True
    weights = np.asarray([1.0, 1.0, 0.8, 0.8, 0.35], dtype=np.float32)
    return all(
        float(np.linalg.norm((signature - previous) * weights))
        >= minimum_distance
        for previous in previous_signatures
    )


def run(args: argparse.Namespace) -> Path:
    if args.columns < 2 or args.rows < 2:
        raise ValueError("Chessboard rows and columns must be at least 2")
    if args.square_size <= 0 or args.minimum_images < 5:
        raise ValueError("Square size must be positive; minimum images >= 5")

    pattern_size = (args.columns, args.rows)
    object_template = np.zeros(
        (args.columns * args.rows, 3),
        dtype=np.float32,
    )
    object_template[:, :2] = (
        np.mgrid[0 : args.columns, 0 : args.rows].T.reshape(-1, 2)
        * args.square_size
    )
    object_points: list[np.ndarray] = []
    image_points: list[np.ndarray] = []
    signatures: list[np.ndarray] = []
    image_size = (args.width, args.height)
    last_capture_time = 0.0
    flash_until = 0.0

    source = WebcamVideoSource(
        args.camera_index,
        (args.width, args.height),
    )
    try:
        with source:
            while True:
                rgb = source.read()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                found, corners, detector_name = detect_chessboard(
                    gray,
                    pattern_size,
                )
                preview = bgr.copy()
                if found:
                    cv2.drawChessboardCorners(
                        preview,
                        pattern_size,
                        corners,
                        found,
                    )
                now = time.monotonic()
                signature = (
                    viewpoint_signature(corners, image_size)
                    if found and corners is not None
                    else None
                )
                diverse = (
                    signature is not None
                    and is_diverse_view(signature, signatures)
                )
                auto_ready = (
                    not args.manual_capture
                    and found
                    and diverse
                    and now - last_capture_time >= args.capture_delay
                )
                if auto_ready and corners is not None and signature is not None:
                    object_points.append(object_template.copy())
                    image_points.append(corners.copy())
                    signatures.append(signature)
                    last_capture_time = now
                    flash_until = now + 0.25
                    LOGGER.info(
                        "Auto-captured calibration view %d",
                        len(image_points),
                    )

                auto_text = "AUTO ON" if not args.manual_capture else "AUTO OFF"
                detection_text = (
                    f"BOARD FOUND ({detector_name})"
                    if found
                    else (
                        f"BOARD NOT FOUND - expected {args.columns}x"
                        f"{args.rows} INNER corners"
                    )
                )
                if found and not diverse:
                    detection_text += " - MOVE/TILT BOARD"
                instruction = (
                    f"{detection_text} | Captured {len(image_points)}/"
                    f"{args.minimum_images}"
                )
                controls = (
                    f"{auto_text} | SPACE force capture | C calibrate | Q quit"
                )
                cv2.rectangle(
                    preview,
                    (0, 0),
                    (preview.shape[1], 62),
                    (25, 110, 25) if now < flash_until else (20, 20, 20),
                    -1,
                )
                cv2.putText(
                    preview,
                    instruction,
                    (10, 23),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (80, 240, 255) if found else (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    preview,
                    controls,
                    (10, 49),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (230, 230, 230),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow("Laptop Camera Intrinsic Calibration", preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    raise KeyboardInterrupt
                if key == ord(" ") and found and corners is not None:
                    object_points.append(object_template.copy())
                    image_points.append(corners.copy())
                    if signature is not None:
                        signatures.append(signature)
                    last_capture_time = now
                    flash_until = now + 0.25
                    LOGGER.info("Captured calibration view %d", len(image_points))
                if key == ord("c"):
                    if len(image_points) < args.minimum_images:
                        LOGGER.warning(
                            "Need %d more valid views.",
                            args.minimum_images - len(image_points),
                        )
                        continue
                    break
    finally:
        source.release()
        cv2.destroyAllWindows()

    rms, camera_matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )
    profile = CameraIntrinsics(
        fx=float(camera_matrix[0, 0]),
        fy=float(camera_matrix[1, 1]),
        cx=float(camera_matrix[0, 2]),
        cy=float(camera_matrix[1, 2]),
        width=image_size[0],
        height=image_size[1],
        calibrated=True,
        reprojection_error=float(rms),
        distortion_coefficients=tuple(
            float(value) for value in distortion.reshape(-1)
        ),
        calibration_method="chessboard",
    )
    saved = profile.save(args.output)
    LOGGER.info("Saved %s (RMS reprojection error %.4f px)", saved, rms)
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
