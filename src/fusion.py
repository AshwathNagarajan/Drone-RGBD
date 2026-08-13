"""RGB detection and monocular-depth fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Protocol

import numpy as np

from src.distance_estimator import BoardlessDistanceEstimator
from src.utils import Detection, FusedDetection


class DistanceCalibrator(Protocol):
    """Optional correction point for camera-specific metric calibration."""

    unit: str

    def convert(self, median_depth_meters: float) -> float:
        """Correct a model-produced metric depth value."""

    def label(self, distance: float) -> str:
        """Return a human-readable distance band."""


@dataclass(frozen=True)
class MetricDistanceCalibrator:
    """Use metric model output and assign configurable indoor distance bands."""

    near_threshold_meters: float = 2.0
    medium_threshold_meters: float = 5.0
    scale: float = 1.0
    offset_meters: float = 0.0
    unit: str = "m"

    def __post_init__(self) -> None:
        if self.near_threshold_meters <= 0:
            raise ValueError("near_threshold_meters must be positive")
        if self.medium_threshold_meters <= self.near_threshold_meters:
            raise ValueError(
                "medium_threshold_meters must exceed near_threshold_meters"
            )
        if self.scale <= 0:
            raise ValueError("scale must be positive")

    def convert(self, median_depth_meters: float) -> float:
        return max(
            0.0,
            median_depth_meters * self.scale + self.offset_meters,
        )

    def label(self, distance: float) -> str:
        if distance < self.near_threshold_meters:
            return "Near"
        if distance < self.medium_threshold_meters:
            return "Medium"
        return "Far"


class RGBDepthFusion:
    """Estimate object depth while rejecting background inside sparse boxes."""

    def __init__(
        self,
        calibrator: DistanceCalibrator | None = None,
        distance_estimator: BoardlessDistanceEstimator | None = None,
        crop_inset: float = 0.08,
        minimum_valid_pixels: int = 4,
        minimum_layer_fraction: float = 0.08,
        minimum_layer_separation_meters: float = 0.25,
    ) -> None:
        if not 0.0 <= crop_inset < 0.5:
            raise ValueError("crop_inset must be in [0.0, 0.5)")
        if not 0.0 < minimum_layer_fraction < 0.5:
            raise ValueError("minimum_layer_fraction must be in (0.0, 0.5)")
        if minimum_layer_separation_meters <= 0.0:
            raise ValueError("minimum_layer_separation_meters must be positive")
        self.calibrator = calibrator or MetricDistanceCalibrator()
        self.distance_estimator = distance_estimator
        self.crop_inset = crop_inset
        self.minimum_valid_pixels = minimum_valid_pixels
        self.minimum_layer_fraction = minimum_layer_fraction
        self.minimum_layer_separation_meters = (
            minimum_layer_separation_meters
        )

    def fuse(
        self,
        detections: Iterable[Detection],
        metric_depth: np.ndarray,
        uncertainty_map: np.ndarray | None = None,
    ) -> List[FusedDetection]:
        """Fuse instance masks (or boxes) with metric depth."""
        if metric_depth.ndim != 2:
            raise ValueError("metric_depth must be a 2D depth map")
        if uncertainty_map is not None and uncertainty_map.shape != metric_depth.shape:
            raise ValueError("uncertainty_map must match metric_depth")

        height, width = metric_depth.shape
        fused: list[FusedDetection] = []
        for detection in detections:
            x1, y1, x2, y2 = detection.bounding_box
            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
            inset_x = int((x2 - x1) * self.crop_inset)
            inset_y = int((y2 - y1) * self.crop_inset)
            if (
                detection.mask is not None
                and detection.mask.shape == metric_depth.shape
                and np.count_nonzero(detection.mask) >= self.minimum_valid_pixels
            ):
                region = metric_depth[detection.mask]
                uncertainty_region = (
                    uncertainty_map[detection.mask]
                    if uncertainty_map is not None
                    else None
                )
                candidate_count = int(np.count_nonzero(detection.mask))
            else:
                region = metric_depth[
                    y1 + inset_y : y2 - inset_y,
                    x1 + inset_x : x2 - inset_x,
                ]
                uncertainty_region = (
                    uncertainty_map[
                        y1 + inset_y : y2 - inset_y,
                        x1 + inset_x : x2 - inset_x,
                    ]
                    if uncertainty_map is not None
                    else None
                )
                candidate_count = int(region.size)
            valid = region[np.isfinite(region) & (region > 0.0)]
            if valid.size < self.minimum_valid_pixels:
                continue

            object_depth_meters = self._select_foreground_layer(valid)
            valid_fraction = float(
                np.clip(valid.size / max(candidate_count, 1), 0.0, 1.0)
            )
            relative_mad = float(
                np.median(np.abs(valid - object_depth_meters))
                / max(object_depth_meters, 0.1)
            )
            depth_consistency = float(np.exp(-4.0 * relative_mad))
            uncertainty_meters = (
                float(
                    np.median(
                        uncertainty_region[
                            np.isfinite(uncertainty_region)
                            & (uncertainty_region >= 0.0)
                        ]
                    )
                )
                if uncertainty_region is not None
                and np.any(np.isfinite(uncertainty_region))
                else 0.0
            )
            uncertainty_quality = float(
                np.exp(
                    -3.0
                    * uncertainty_meters
                    / max(object_depth_meters, 0.1)
                )
            )
            if self.distance_estimator is None:
                distance = self.calibrator.convert(object_depth_meters)
                distance_label = self.calibrator.label(distance)
                distance_confidence = depth_consistency
                distance_uncertainty = uncertainty_meters
                geometric_depth = None
                distance_method = "metric_depth_only"
            else:
                distance_estimate = self.distance_estimator.estimate(
                    detection.class_name,
                    detection.bounding_box,
                    object_depth_meters,
                    depth_consistency,
                    valid_fraction,
                    uncertainty_meters,
                    detection.face_width_px,
                    detection.shoulder_width_px,
                )
                distance = distance_estimate.distance_m
                distance_label = distance_estimate.label
                distance_confidence = distance_estimate.confidence
                distance_uncertainty = distance_estimate.uncertainty_m
                geometric_depth = distance_estimate.geometric_m
                distance_method = distance_estimate.method
            depth_confidence = float(
                np.clip(
                    0.45 * detection.confidence
                    + 0.35 * distance_confidence
                    + 0.10 * uncertainty_quality
                    + 0.10 * min(1.0, valid_fraction / 0.8),
                    0.0,
                    1.0,
                )
            )
            fused.append(
                FusedDetection(
                    object_name=detection.class_name,
                    confidence=detection.confidence,
                    bounding_box=detection.bounding_box,
                    center=detection.center,
                    estimated_depth=distance,
                    depth_label=distance_label,
                    depth_unit="m",
                    track_id=detection.track_id,
                    mask=detection.mask,
                    depth_confidence=depth_confidence,
                    depth_uncertainty_meters=distance_uncertainty,
                    valid_depth_fraction=valid_fraction,
                    raw_depth_meters=object_depth_meters,
                    geometric_depth_meters=geometric_depth,
                    distance_method=distance_method,
                    face_width_px=detection.face_width_px,
                    shoulder_width_px=detection.shoulder_width_px,
                )
            )
        return fused

    def _select_foreground_layer(self, valid_depth: np.ndarray) -> float:
        """Select a nearer significant depth layer when background dominates.

        Bounding boxes contain background, especially for sparse objects such
        as ladders, chairs, and plants. A two-layer robust clustering separates
        object and background depths. The nearer cluster is used only when both
        clusters have meaningful support and a clear gap; otherwise the normal
        median is retained for flat or continuously sloped surfaces.
        """
        values = np.asarray(valid_depth, dtype=np.float32).reshape(-1)
        fallback_median = float(np.median(values))
        if values.size < max(16, self.minimum_valid_pixels * 2):
            return fallback_median

        low, high = np.percentile(values, (2.0, 98.0))
        trimmed = values[(values >= low) & (values <= high)]
        if trimmed.size < 16:
            return fallback_median

        near_center, far_center = np.percentile(trimmed, (20.0, 80.0))
        if far_center - near_center <= np.finfo(np.float32).eps:
            return fallback_median

        near_mask = np.zeros(trimmed.shape, dtype=bool)
        for _ in range(12):
            split = (near_center + far_center) * 0.5
            near_mask = trimmed <= split
            if not near_mask.any() or near_mask.all():
                return fallback_median
            updated_near = float(np.median(trimmed[near_mask]))
            updated_far = float(np.median(trimmed[~near_mask]))
            if (
                abs(updated_near - near_center) < 1e-4
                and abs(updated_far - far_center) < 1e-4
            ):
                near_center, far_center = updated_near, updated_far
                break
            near_center, far_center = updated_near, updated_far

        near_values = trimmed[near_mask]
        far_values = trimmed[~near_mask]
        near_fraction = near_values.size / trimmed.size
        far_fraction = far_values.size / trimmed.size
        if (
            near_fraction < self.minimum_layer_fraction
            or far_fraction < self.minimum_layer_fraction
        ):
            return fallback_median

        near_mad = float(np.median(np.abs(near_values - near_center)))
        far_mad = float(np.median(np.abs(far_values - far_center)))
        separation = far_center - near_center
        required_separation = max(
            self.minimum_layer_separation_meters,
            near_center * 0.08,
            2.5 * (near_mad + far_mad),
        )
        if separation < required_separation:
            return fallback_median

        return float(np.median(near_values))
