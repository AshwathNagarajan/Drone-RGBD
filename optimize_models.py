"""Export YOLO segmentation weights for accelerated CPU deployment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "yolo11n-seg.pt",
    )
    parser.add_argument(
        "--format",
        choices=("onnx", "openvino"),
        default="openvino",
    )
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Request INT8 export when supported; calibration data may download.",
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> Path:
    model_path = args.model.expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    exported = YOLO(str(model_path)).export(
        format=args.format,
        imgsz=args.image_size,
        dynamic=False,
        simplify=True,
        int8=args.int8,
    )
    return Path(exported).resolve()


def main() -> int:
    try:
        exported = run(parse_arguments())
        print(f"Exported model: {exported}")
        print(f"Run with: python main.py --detector-model \"{exported}\"")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
