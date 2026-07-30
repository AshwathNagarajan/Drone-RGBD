"""Pretrained Ultralytics YOLO object detector."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.utils import Detection

LOGGER = logging.getLogger(__name__)


class YOLODetector:
    """Pretrained instance segmentation with persistent ByteTrack IDs."""

    def __init__(
        self,
        models_dir: Path,
        device: torch.device,
        confidence_threshold: float = 0.35,
        image_size: int = 640,
        enable_tracking: bool = True,
        model_path: Path | None = None,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.device = device
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.enable_tracking = enable_tracking
        self.explicit_model_path = (
            model_path.expanduser().resolve() if model_path else None
        )
        self.models_dir = models_dir.resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.model, self.model_name = self._load_pretrained_model()

    def _load_pretrained_model(self) -> tuple[YOLO, str]:
        """Prefer segmentation weights, with detection-only fallbacks."""
        errors: list[str] = []
        candidates = (
            [(self.explicit_model_path, self.explicit_model_path.name)]
            if self.explicit_model_path is not None
            else [
                (self.models_dir / model_name, model_name)
                for model_name in (
                    "yolo11n-seg.pt",
                    "yolo11n.pt",
                    "yolov8n-seg.pt",
                    "yolov8n.pt",
                )
            ]
        )
        for model_path, model_name in candidates:
            try:
                LOGGER.info("Loading pretrained detector %s", model_name)
                # Ultralytics downloads an official missing asset automatically.
                return YOLO(str(model_path)), model_name
            except Exception as exc:  # fallback is intentionally broad
                errors.append(f"{model_name}: {exc}")
                LOGGER.warning("Unable to load %s; trying fallback.", model_name)
        raise RuntimeError(
            "No supported YOLO segmentation/detection model could be loaded. "
            "Check internet access for the initial pretrained-weight download."
            "\n" + "\n".join(errors)
        )

    def detect(self, rgb_frame: np.ndarray) -> List[Detection]:
        """Return class, confidence, box, and center for every detection."""
        if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
            raise ValueError("YOLO input must be an HxWx3 RGB image")

        # Ultralytics' ndarray contract uses OpenCV BGR channel ordering.
        bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        inference_arguments = {
            "source": bgr_frame,
            "conf": self.confidence_threshold,
            "imgsz": self.image_size,
            "device": str(self.device),
            "verbose": False,
        }
        if self.enable_tracking:
            try:
                results = self.model.track(
                    **inference_arguments,
                    persist=True,
                    tracker="bytetrack.yaml",
                )
            except Exception as exc:
                LOGGER.warning(
                    "ByteTrack unavailable for this frame (%s); using "
                    "detection without persistent IDs.",
                    exc,
                )
                results = self.model.predict(**inference_arguments)
        else:
            results = self.model.predict(**inference_arguments)

        detections: list[Detection] = []
        if not results or results[0].boxes is None:
            return detections

        result = results[0]
        names = result.names
        frame_height, frame_width = rgb_frame.shape[:2]
        result_masks = (
            result.masks.data.detach().cpu().numpy()
            if result.masks is not None
            else None
        )
        for index, box in enumerate(result.boxes):
            xyxy = box.xyxy[0].detach().cpu().numpy()
            x1, y1, x2, y2 = (int(round(value)) for value in xyxy)
            x1 = max(0, min(x1, frame_width - 1))
            y1 = max(0, min(y1, frame_height - 1))
            x2 = max(x1 + 1, min(x2, frame_width))
            y2 = max(y1 + 1, min(y2, frame_height))
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            track_id = (
                int(box.id[0].item())
                if box.id is not None and len(box.id) > 0
                else None
            )
            mask = None
            if result_masks is not None and index < len(result_masks):
                resized = cv2.resize(
                    result_masks[index],
                    (frame_width, frame_height),
                    interpolation=cv2.INTER_LINEAR,
                )
                mask = resized >= 0.5
                # Remove uncertain one-pixel mask boundaries that often mix
                # foreground and background depth.
                mask = cv2.erode(
                    mask.astype(np.uint8),
                    np.ones((3, 3), dtype=np.uint8),
                    iterations=1,
                ).astype(bool)
                mask_pixels = np.argwhere(mask)
                if mask_pixels.size:
                    center = (
                        int(round(float(mask_pixels[:, 1].mean()))),
                        int(round(float(mask_pixels[:, 0].mean()))),
                    )
                else:
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
            else:
                center = ((x1 + x2) // 2, (y1 + y2) // 2)
            detections.append(
                Detection(
                    class_name=str(names[class_id]),
                    confidence=confidence,
                    bounding_box=(x1, y1, x2, y2),
                    center=center,
                    track_id=track_id,
                    mask=mask,
                )
            )
        return detections
