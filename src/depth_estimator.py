"""Depth Anything V2 Small indoor metric-depth inference wrapper."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch

from src.utils import require_file

LOGGER = logging.getLogger(__name__)

SMALL_MODEL_CONFIG = {
    "encoder": "vits",
    "features": 64,
    "out_channels": [48, 96, 192, 384],
}


class DepthEstimator:
    """Load the official indoor metric model and return depth in metres."""

    def __init__(
        self,
        repository_path: Path,
        checkpoint_path: Path,
        device: torch.device,
        input_size: int = 392,
        max_depth_meters: float = 20.0,
    ) -> None:
        self.repository_path = repository_path.resolve()
        self.metric_repository_path = self.repository_path / "metric_depth"
        if not (
            self.metric_repository_path / "depth_anything_v2" / "dpt.py"
        ).is_file():
            raise FileNotFoundError(
                "The official Depth Anything V2 metric implementation was not "
                "found at:\n"
                f"  {self.repository_path}\n\nClone it with:\n"
                "  git clone https://github.com/DepthAnything/Depth-Anything-V2 "
                "depth_anything_v2"
            )
        self.checkpoint_path = require_file(
            checkpoint_path,
            "Depth Anything V2 Small indoor metric checkpoint",
            "Download it with PowerShell:\n"
            "  curl.exe -L --output "
            "checkpoints\\depth_anything_v2_metric_hypersim_vits.pth "
            "https://huggingface.co/depth-anything/"
            "Depth-Anything-V2-Metric-Hypersim-Small/resolve/main/"
            "depth_anything_v2_metric_hypersim_vits.pth",
        )
        if input_size < 140:
            raise ValueError("input_size must be at least 140 pixels")
        if max_depth_meters <= 0:
            raise ValueError("max_depth_meters must be positive")
        self.input_size = input_size
        self.max_depth_meters = max_depth_meters
        self.device = device
        self.model = self._load_model()

    def _load_model(self) -> torch.nn.Module:
        """Import the cloned metric implementation without modifying it."""
        repository_string = str(self.metric_repository_path)
        if repository_string not in sys.path:
            sys.path.insert(0, repository_string)
        try:
            from depth_anything_v2.dpt import DepthAnythingV2
        except ImportError as exc:
            raise RuntimeError(
                "Depth Anything V2 could not be imported from the cloned "
                f"metric implementation at {self.metric_repository_path}: {exc}"
            ) from exc

        LOGGER.info(
            "Loading Depth Anything V2 Small indoor metric checkpoint "
            "(range: 0-%.1f m)",
            self.max_depth_meters,
        )
        model = DepthAnythingV2(
            **SMALL_MODEL_CONFIG,
            max_depth=self.max_depth_meters,
        )
        state_dict = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        return model.to(self.device).eval()

    @torch.inference_mode()
    def estimate(self, rgb_frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return metric depth in metres and display proximity in [0, 1]."""
        if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
            raise ValueError("Depth input must be an HxWx3 RGB image")
        bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        metric_depth = self.model.infer_image(bgr_frame, self.input_size)
        metric_depth = np.asarray(metric_depth, dtype=np.float32)
        display_proximity = self._normalize_metric_depth(metric_depth)
        return metric_depth, display_proximity

    @torch.inference_mode()
    def estimate_with_uncertainty(
        self,
        rgb_frame: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimate depth and flip-consistency uncertainty in metres.

        This performs two model passes and is therefore optional on CPU.
        """
        first, _ = self.estimate(rgb_frame)
        flipped_depth, _ = self.estimate(np.ascontiguousarray(rgb_frame[:, ::-1]))
        aligned_flipped = np.ascontiguousarray(flipped_depth[:, ::-1])
        mean_depth = (first + aligned_flipped) * 0.5
        uncertainty = np.abs(first - aligned_flipped) * 0.5
        display = self._normalize_metric_depth(mean_depth)
        return (
            mean_depth.astype(np.float32),
            display,
            uncertainty.astype(np.float32),
        )

    @staticmethod
    def _normalize_metric_depth(depth_meters: np.ndarray) -> np.ndarray:
        """Normalize metric depth for display, with nearer pixels close to 1."""
        finite = np.isfinite(depth_meters) & (depth_meters > 0.0)
        normalized = np.zeros(depth_meters.shape, dtype=np.float32)
        if not finite.any():
            return normalized

        values = depth_meters[finite]
        low, high = np.percentile(values, (2.0, 98.0))
        if high - low <= np.finfo(np.float32).eps:
            normalized[finite] = 0.5
            return normalized
        normalized[finite] = np.clip(
            1.0 - ((values - low) / (high - low)),
            0.0,
            1.0,
        )
        return normalized
