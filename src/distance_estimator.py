"""Boardless metric distance estimation for monocular RGB-D fusion.

The estimator deliberately avoids user-entered distance calibration. It fuses
Depth Anything V2 metric output with a pinhole-camera geometric estimate built
from class-size priors. This is still monocular vision, so the result is an
estimate, not a measurement from stereo, LiDAR, or a calibrated range sensor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from src.geometry import CameraIntrinsics
from src.utils import BoundingBox


@dataclass(frozen=True, slots=True)
class ObjectSizePrior:
    """Typical real-world object dimensions used for geometric ranging."""

    width_m: float | None = None
    height_m: float | None = None
    confidence: float = 0.45


@dataclass(frozen=True, slots=True)
class DistanceEstimate:
    """Final object-distance estimate and its diagnostics."""

    distance_m: float
    label: str
    confidence: float
    uncertainty_m: float
    method: str
    geometric_m: float | None


DEFAULT_OBJECT_PRIORS: Mapping[str, ObjectSizePrior] = {
    "person": ObjectSizePrior(width_m=0.36, height_m=1.68, confidence=0.68),
    "bottle": ObjectSizePrior(width_m=0.075, height_m=0.24, confidence=0.48),
    "cup": ObjectSizePrior(width_m=0.085, height_m=0.10, confidence=0.45),
    "cell phone": ObjectSizePrior(width_m=0.075, height_m=0.155, confidence=0.42),
    "laptop": ObjectSizePrior(width_m=0.34, height_m=0.23, confidence=0.50),
    "keyboard": ObjectSizePrior(width_m=0.43, height_m=0.14, confidence=0.50),
    "mouse": ObjectSizePrior(width_m=0.065, height_m=0.11, confidence=0.38),
    "chair": ObjectSizePrior(width_m=0.46, height_m=0.85, confidence=0.40),
    "bench": ObjectSizePrior(width_m=1.20, height_m=0.55, confidence=0.25),
    "book": ObjectSizePrior(width_m=0.18, height_m=0.25, confidence=0.42),
    "backpack": ObjectSizePrior(width_m=0.32, height_m=0.45, confidence=0.42),
}


class BoardlessDistanceEstimator:
    """Fuse metric depth with class geometry and camera intrinsics."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        near_threshold_meters: float = 2.0,
        medium_threshold_meters: float = 5.0,
        priors: Mapping[str, ObjectSizePrior] | None = None,
    ) -> None:
        if near_threshold_meters <= 0.0:
            raise ValueError("near_threshold_meters must be positive")
        if medium_threshold_meters <= near_threshold_meters:
            raise ValueError("medium_threshold_meters must exceed near threshold")
        self.intrinsics = intrinsics
        self.effective_fx = self._effective_focal_length(intrinsics.fx, intrinsics.width)
        self.effective_fy = self._effective_focal_length(intrinsics.fy, intrinsics.width)
        self.near_threshold_meters = near_threshold_meters
        self.medium_threshold_meters = medium_threshold_meters
        self.priors = dict(priors or DEFAULT_OBJECT_PRIORS)

    @property
    def unit(self) -> str:
        return "m"

    def label(self, distance_m: float) -> str:
        if distance_m < self.near_threshold_meters:
            return "Near"
        if distance_m < self.medium_threshold_meters:
            return "Medium"
        return "Far"

    def estimate(
        self,
        class_name: str,
        bounding_box: BoundingBox,
        raw_depth_m: float,
        depth_consistency: float,
        valid_fraction: float,
        model_uncertainty_m: float = 0.0,
        face_width_px: float | None = None,
        shoulder_width_px: float | None = None,
    ) -> DistanceEstimate:
        """Estimate object distance in metres.

        The fusion is intentionally conservative:
        - raw metric depth dominates when geometry is unavailable;
        - known-size geometry dominates when the object is very close and fills
          much of the image, where monocular metric models often drift;
        - temporal smoothing happens later in ``TemporalObjectFilter``.
        """
        raw_depth_m = float(raw_depth_m)
        if raw_depth_m <= 0.0 or not np.isfinite(raw_depth_m):
            raw_depth_m = 0.0

        geometric_m, geometry_confidence = self._geometric_distance(
            class_name,
            bounding_box,
            face_width_px,
            shoulder_width_px,
        )
        depth_confidence = float(
            np.clip(0.20 + 0.45 * depth_consistency + 0.35 * valid_fraction, 0.0, 1.0)
        )
        if raw_depth_m <= 0.0 and geometric_m is None:
            return DistanceEstimate(0.0, "Unknown", 0.0, 0.0, "unavailable", None)
        if geometric_m is None:
            uncertainty = max(model_uncertainty_m, raw_depth_m * (1.0 - depth_confidence) * 0.35)
            return DistanceEstimate(
                raw_depth_m,
                self.label(raw_depth_m),
                depth_confidence,
                uncertainty,
                "metric_depth_only",
                None,
            )
        if raw_depth_m <= 0.0:
            uncertainty = max(0.08, geometric_m * (1.0 - geometry_confidence) * 0.45)
            return DistanceEstimate(
                geometric_m,
                self.label(geometric_m),
                geometry_confidence,
                uncertainty,
                "geometry_only",
                geometric_m,
            )

        disagreement = abs(raw_depth_m - geometric_m) / max(min(raw_depth_m, geometric_m), 0.1)
        fills_frame = self._box_area_fraction(bounding_box) > 0.18
        close_person = class_name.casefold() == "person" and fills_frame
        if close_person and disagreement > 0.25:
            if shoulder_width_px is not None:
                geometry_weight = 0.97
                method = "close_person_shoulder_geometry_fusion"
            elif face_width_px is not None:
                geometry_weight = 0.96
                method = "close_person_face_geometry_fusion"
            else:
                geometry_weight = 0.93 if geometric_m < 1.20 else 0.82
                method = "close_person_geometry_fusion"
        elif (
            disagreement > 0.55
            and class_name.casefold() == "person"
            and face_width_px is None
        ):
            geometry_weight = 0.10
            method = "person_metric_guarded_fusion"
        elif disagreement > 0.55 and geometry_confidence >= depth_confidence:
            geometry_weight = 0.65
            method = "geometry_weighted_fusion"
        elif disagreement > 0.55:
            geometry_weight = 0.35
            method = "metric_weighted_fusion"
        else:
            total = max(depth_confidence + geometry_confidence, 1e-6)
            geometry_weight = geometry_confidence / total
            method = "metric_geometry_fusion"

        distance = float(
            np.clip(
                geometry_weight * geometric_m + (1.0 - geometry_weight) * raw_depth_m,
                0.05,
                20.0,
            )
        )
        confidence = float(
            np.clip(
                0.55 * max(depth_confidence, geometry_confidence)
                + 0.35 * min(depth_confidence, geometry_confidence)
                + 0.10 * np.exp(-disagreement),
                0.0,
                1.0,
            )
        )
        uncertainty = max(
            0.05,
            model_uncertainty_m,
            abs(raw_depth_m - geometric_m) * 0.35,
            distance * (1.0 - confidence) * 0.22,
        )
        return DistanceEstimate(
            distance,
            self.label(distance),
            confidence,
            uncertainty,
            method,
            geometric_m,
        )

    def _geometric_distance(
        self,
        class_name: str,
        bounding_box: BoundingBox,
        face_width_px: float | None,
        shoulder_width_px: float | None,
    ) -> tuple[float | None, float]:
        prior = self.priors.get(class_name.casefold())
        if prior is None:
            return None, 0.0
        x1, y1, x2, y2 = bounding_box
        box_width_px = max(1.0, float(x2 - x1))
        box_height_px = max(1.0, float(y2 - y1))
        width_fraction = box_width_px / max(self.intrinsics.width, 1)
        height_fraction = box_height_px / max(self.intrinsics.height, 1)

        candidates: list[tuple[float, float]] = []
        if (
            class_name.casefold() == "person"
            and shoulder_width_px is not None
            and shoulder_width_px >= 30
        ):
            shoulder_width_m = 0.39
            z_shoulder = shoulder_width_m * self.effective_fx / shoulder_width_px
            candidates.append((float(z_shoulder), 0.90))
        if class_name.casefold() == "person" and face_width_px is not None and face_width_px >= 24:
            face_width_m = 0.155
            z_face = face_width_m * self.effective_fx / face_width_px
            candidates.append((float(z_face), 0.84))
        if prior.width_m is not None:
            z_width = prior.width_m * self.effective_fx / box_width_px
            width_conf = prior.confidence * (0.65 + 0.35 * min(1.0, width_fraction / 0.45))
            if class_name.casefold() == "person":
                width_conf *= 0.45 if (face_width_px is not None or shoulder_width_px is not None) else 0.25
            candidates.append((float(z_width), float(width_conf)))
        if prior.height_m is not None:
            if class_name.casefold() == "person" and height_fraction > 0.62:
                # A close webcam view usually sees head/torso, not full body.
                return (
                    float(np.clip(candidates[0][0], 0.05, 20.0)),
                    float(np.clip(candidates[0][1], 0.0, 0.85)),
                ) if candidates else (None, 0.0)
            z_height = prior.height_m * self.effective_fy / box_height_px
            height_conf = prior.confidence * (0.55 + 0.45 * min(1.0, height_fraction / 0.75))
            candidates.append((float(z_height), float(height_conf)))
        if not candidates:
            return None, 0.0
        weights = np.asarray([item[1] for item in candidates], dtype=np.float64)
        depths = np.asarray([item[0] for item in candidates], dtype=np.float64)
        if float(weights.sum()) <= 0.0:
            return None, 0.0
        geometric = float(np.average(depths, weights=weights))
        confidence = float(np.clip(weights.max(), 0.0, 0.85))
        return float(np.clip(geometric, 0.05, 20.0)), confidence

    def _box_area_fraction(self, bounding_box: BoundingBox) -> float:
        x1, y1, x2, y2 = bounding_box
        area = max(0, x2 - x1) * max(0, y2 - y1)
        frame_area = max(1, self.intrinsics.width * self.intrinsics.height)
        return float(area / frame_area)

    @staticmethod
    def _effective_focal_length(focal_px: float, image_width: int) -> float:
        """Reject implausible webcam focal lengths from weak known-width files."""
        minimum = image_width / (2.0 * np.tan(np.radians(82.0) * 0.5))
        maximum = image_width / (2.0 * np.tan(np.radians(52.0) * 0.5))
        if not np.isfinite(focal_px) or focal_px < minimum or focal_px > maximum:
            return float(image_width / (2.0 * np.tan(np.radians(68.0) * 0.5)))
        return float(focal_px)
