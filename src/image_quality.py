"""Webcam quality monitoring and optional conservative enhancement."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class ImageQualityReport:
    score: float
    brightness: float
    contrast: float
    blur_variance: float
    status: str
    reason: str


class ImageQualityMonitor:
    def __init__(self, enhance: bool = False) -> None:
        self.enhance = enhance
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def process(
        self,
        rgb_frame: np.ndarray,
    ) -> tuple[np.ndarray, ImageQualityReport]:
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        brightness = float(gray.mean())
        contrast = float(gray.std())
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        reasons: list[str] = []
        if brightness < 45:
            reasons.append("low light")
        elif brightness > 220:
            reasons.append("overexposure")
        if contrast < 28:
            reasons.append("low contrast")
        if blur < 55:
            reasons.append("motion/focus blur")
        brightness_quality = 1.0 - min(1.0, abs(brightness - 128.0) / 128.0)
        contrast_quality = min(1.0, contrast / 55.0)
        blur_quality = min(1.0, blur / 180.0)
        score = float(
            0.35 * brightness_quality
            + 0.25 * contrast_quality
            + 0.40 * blur_quality
        )
        status = "GOOD" if score >= 0.65 else "FAIR" if score >= 0.4 else "POOR"
        report = ImageQualityReport(
            score,
            brightness,
            contrast,
            blur,
            status,
            ", ".join(reasons) if reasons else "nominal",
        )
        if not self.enhance or status == "GOOD":
            return rgb_frame, report
        lab = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2LAB)
        lightness, a, b = cv2.split(lab)
        enhanced = cv2.merge([self._clahe.apply(lightness), a, b])
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB), report

