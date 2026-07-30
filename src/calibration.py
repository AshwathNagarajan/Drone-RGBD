"""Persistent camera-specific calibration for monocular metric depth."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class CalibrationSample:
    """One robust model prediction paired with a measured ground truth."""

    predicted_meters: float
    actual_meters: float
    captured_at: str


@dataclass(slots=True)
class CalibrationProfile:
    """Linear correction fitted from one or more measured reference points."""

    samples: list[CalibrationSample] = field(default_factory=list)
    scale: float = 1.0
    offset_meters: float = 0.0
    rmse_meters: float | None = None
    version: int = 1

    @classmethod
    def load(cls, path: Path) -> "CalibrationProfile":
        """Load a profile, returning an uncalibrated profile if absent."""
        resolved = path.expanduser().resolve()
        if not resolved.exists():
            return cls()
        try:
            payload: dict[str, Any] = json.loads(
                resolved.read_text(encoding="utf-8")
            )
            samples = [
                CalibrationSample(
                    predicted_meters=float(item["predicted_meters"]),
                    actual_meters=float(item["actual_meters"]),
                    captured_at=str(item["captured_at"]),
                )
                for item in payload.get("samples", [])
            ]
            profile = cls(samples=samples, version=int(payload.get("version", 1)))
            profile._fit()
            return profile
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Calibration profile is invalid: {resolved}\n{exc}"
            ) from exc

    @property
    def is_calibrated(self) -> bool:
        return bool(self.samples)

    @property
    def status(self) -> str:
        """Short status suitable for the live dashboard."""
        count = len(self.samples)
        if count == 0:
            return "UNCALIBRATED METRES"
        if count == 1:
            return f"CALIBRATED: 1 point | scale {self.scale:.3f}"
        correction = (
            f"scale {self.scale:.3f}, offset {self.offset_meters:+.2f} m"
        )
        if count == 2:
            return f"CALIBRATED: 2 points | {correction}"
        rmse = self.rmse_meters if self.rmse_meters is not None else 0.0
        return f"CALIBRATED: {count} points | RMSE {rmse:.2f} m | {correction}"

    def add_sample(
        self,
        predicted_meters: float,
        actual_meters: float,
    ) -> None:
        """Add or replace a ground-truth distance and refit the correction."""
        if predicted_meters <= 0 or not np.isfinite(predicted_meters):
            raise ValueError("predicted_meters must be finite and positive")
        if actual_meters <= 0 or not np.isfinite(actual_meters):
            raise ValueError("actual_meters must be finite and positive")

        sample = CalibrationSample(
            predicted_meters=float(predicted_meters),
            actual_meters=float(actual_meters),
            captured_at=datetime.now(timezone.utc).isoformat(),
        )
        # Repeating the same physical reference replaces its old observation
        # rather than accidentally giving that distance extra regression weight.
        replacement_index = next(
            (
                index
                for index, existing in enumerate(self.samples)
                if abs(existing.actual_meters - actual_meters) <= 0.01
            ),
            None,
        )
        if replacement_index is None:
            self.samples.append(sample)
        else:
            self.samples[replacement_index] = sample
        self._fit()

    def _fit(self) -> None:
        """Fit actual = scale * predicted + offset."""
        if not self.samples:
            self.scale = 1.0
            self.offset_meters = 0.0
            self.rmse_meters = None
            return

        predicted = np.asarray(
            [sample.predicted_meters for sample in self.samples],
            dtype=np.float64,
        )
        actual = np.asarray(
            [sample.actual_meters for sample in self.samples],
            dtype=np.float64,
        )
        if predicted.size == 1:
            self.scale = float(actual[0] / predicted[0])
            self.offset_meters = 0.0
        else:
            design = np.column_stack([predicted, np.ones_like(predicted)])
            scale, offset = np.linalg.lstsq(design, actual, rcond=None)[0]
            if scale <= 0:
                raise ValueError(
                    "Calibration points produced a non-positive scale. Check "
                    "that farther reference points have larger predictions."
                )
            self.scale = float(scale)
            self.offset_meters = float(offset)

        residuals = actual - (self.scale * predicted + self.offset_meters)
        self.rmse_meters = float(np.sqrt(np.mean(np.square(residuals))))

    def save(self, path: Path) -> Path:
        """Atomically save the profile as readable JSON."""
        resolved = path.expanduser().resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "scale": self.scale,
            "offset_meters": self.offset_meters,
            "rmse_meters": self.rmse_meters,
            "samples": [asdict(sample) for sample in self.samples],
        }
        temporary = resolved.with_suffix(resolved.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, resolved)
        return resolved
