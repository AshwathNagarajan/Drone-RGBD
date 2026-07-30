"""Evaluate held-out metric-depth measurements and generate evidence artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "measurements",
        type=Path,
        help="CSV containing actual_m and predicted_m columns.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation"))
    return parser.parse_args()


def run(measurements: Path, output_dir: Path) -> dict[str, float | int]:
    with measurements.expanduser().resolve().open(
        newline="",
        encoding="utf-8",
    ) as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Measurement CSV contains no rows")
    actual = np.asarray([float(row["actual_m"]) for row in rows])
    predicted = np.asarray([float(row["predicted_m"]) for row in rows])
    if np.any(actual <= 0) or not np.all(np.isfinite(predicted)):
        raise ValueError("Distances must be finite and actual_m must be positive")

    error = predicted - actual
    metrics: dict[str, float | int] = {
        "samples": len(rows),
        "mae_m": float(np.mean(np.abs(error))),
        "rmse_m": float(math.sqrt(np.mean(np.square(error)))),
        "mean_relative_error_percent": float(
            np.mean(np.abs(error) / actual) * 100.0
        ),
        "bias_m": float(np.mean(error)),
        "standard_deviation_m": float(np.std(error)),
        "maximum_absolute_error_m": float(np.max(np.abs(error))),
    }
    resolved_output = output_dir.expanduser().resolve()
    resolved_output.mkdir(parents=True, exist_ok=True)
    (resolved_output / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].scatter(actual, predicted, color="#1f77b4")
    bounds = [0.0, float(max(actual.max(), predicted.max()) * 1.05)]
    axes[0].plot(bounds, bounds, "--", color="#444444", label="Ideal")
    axes[0].set(
        xlabel="Actual distance (m)",
        ylabel="Predicted distance (m)",
        title="Metric Depth Accuracy",
        xlim=bounds,
        ylim=bounds,
    )
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].axhline(0.0, linestyle="--", color="#444444")
    axes[1].scatter(actual, error, color="#d62728")
    axes[1].set(
        xlabel="Actual distance (m)",
        ylabel="Signed error (m)",
        title=f"Error (MAE {metrics['mae_m']:.3f} m)",
    )
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(resolved_output / "accuracy_plot.png", dpi=180)
    plt.close(figure)
    return metrics


def main() -> int:
    args = parse_arguments()
    try:
        metrics = run(args.measurements, args.output_dir)
        print(json.dumps(metrics, indent=2))
        return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

