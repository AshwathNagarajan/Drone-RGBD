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
        self.face_cascade = self._load_face_cascade()
        self.model, self.model_name = self._load_pretrained_model()
        self.pose_model = self._load_pose_model()

    def _load_pretrained_model(self) -> tuple[YOLO, str]:
        """Prefer segmentation weights, with detection-only fallbacks."""
        errors: list[str] = []
        candidates = (
            [(self.explicit_model_path, self.explicit_model_path.name)]
            if self.explicit_model_path is not None
            else [
                (self.models_dir / model_name, model_name)
                for model_name in (
                    "yolo11s-seg.pt",
                    "yolo11n-seg.pt",
                    "yolo11s.pt",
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

    def _load_pose_model(self) -> YOLO | None:
        try:
            model_path = self.models_dir / "yolo11n-pose.pt"
            LOGGER.info("Loading optional person pose model %s", model_path.name)
            return YOLO(str(model_path))
        except Exception as exc:
            LOGGER.warning("Person pose cue unavailable: %s", exc)
            return None

    @staticmethod
    def _load_face_cascade() -> cv2.CascadeClassifier | None:
        cascade_factory = getattr(cv2, "CascadeClassifier", None)
        if cascade_factory is None:
            return None
        cascade_path = (
            Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        )
        cascade = cascade_factory(str(cascade_path))
        return None if cascade.empty() else cascade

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
        shoulder_cues = self._estimate_shoulder_widths(bgr_frame)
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
            face_width_px = (
                self._estimate_face_width(bgr_frame, (x1, y1, x2, y2))
                if str(names[class_id]).casefold() == "person"
                else None
            )
            shoulder_width_px = (
                self._match_shoulder_width((x1, y1, x2, y2), shoulder_cues)
                if str(names[class_id]).casefold() == "person"
                else None
            )
            detections.append(
                Detection(
                    class_name=str(names[class_id]),
                    confidence=confidence,
                    bounding_box=(x1, y1, x2, y2),
                    center=center,
                    track_id=track_id,
                    mask=mask,
                    face_width_px=face_width_px,
                    shoulder_width_px=shoulder_width_px,
                )
            )
        return detections

    def _estimate_shoulder_widths(
        self,
        bgr_frame: np.ndarray,
    ) -> list[tuple[tuple[int, int, int, int], float]]:
        if self.pose_model is None:
            return []
        try:
            results = self.pose_model.predict(
                source=bgr_frame,
                conf=max(0.20, self.confidence_threshold * 0.6),
                imgsz=self.image_size,
                device=str(self.device),
                verbose=False,
            )
        except Exception as exc:
            LOGGER.debug("Pose cue failed for this frame: %s", exc)
            return []
        if not results or results[0].keypoints is None or results[0].boxes is None:
            return []
        cues: list[tuple[tuple[int, int, int, int], float]] = []
        keypoints_xy = results[0].keypoints.xy.detach().cpu().numpy()
        keypoints_conf = (
            results[0].keypoints.conf.detach().cpu().numpy()
            if results[0].keypoints.conf is not None
            else None
        )
        for index, box in enumerate(results[0].boxes):
            if index >= len(keypoints_xy):
                continue
            points = keypoints_xy[index]
            if points.shape[0] <= 6:
                continue
            if keypoints_conf is not None and (
                keypoints_conf[index][5] < 0.35 or keypoints_conf[index][6] < 0.35
            ):
                continue
            left_shoulder = points[5]
            right_shoulder = points[6]
            shoulder_width = float(np.linalg.norm(left_shoulder - right_shoulder))
            if shoulder_width < 20.0:
                continue
            xyxy = box.xyxy[0].detach().cpu().numpy()
            x1, y1, x2, y2 = (int(round(value)) for value in xyxy)
            cues.append(((x1, y1, x2, y2), shoulder_width))
        return cues

    @staticmethod
    def _match_shoulder_width(
        bounding_box: tuple[int, int, int, int],
        shoulder_cues: list[tuple[tuple[int, int, int, int], float]],
    ) -> float | None:
        best_width = None
        best_iou = 0.0
        for cue_box, shoulder_width in shoulder_cues:
            iou = YOLODetector._iou(bounding_box, cue_box)
            if iou > best_iou:
                best_iou = iou
                best_width = shoulder_width
        return best_width if best_iou >= 0.20 else None

    @staticmethod
    def _iou(
        first: tuple[int, int, int, int],
        second: tuple[int, int, int, int],
    ) -> float:
        ax1, ay1, ax2, ay2 = first
        bx1, by1, bx2, by2 = second
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    def _estimate_face_width(
        self,
        bgr_frame: np.ndarray,
        bounding_box: tuple[int, int, int, int],
    ) -> float | None:
        if self.face_cascade is None:
            return None
        x1, y1, x2, y2 = bounding_box
        person_crop = bgr_frame[y1:y2, x1:x2]
        if person_crop.size == 0:
            return None
        crop_height, crop_width = person_crop.shape[:2]
        upper_crop = person_crop[: max(1, int(crop_height * 0.62)), :]
        gray = cv2.cvtColor(upper_crop, cv2.COLOR_BGR2GRAY)
        min_face = max(24, int(min(crop_width, crop_height) * 0.12))
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(min_face, min_face),
        )
        if len(faces) == 0:
            return None
        largest = max(faces, key=lambda item: item[2] * item[3])
        return float(largest[2])
