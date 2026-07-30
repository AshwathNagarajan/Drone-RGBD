"""Generate an exact chessboard image for camera intrinsic calibration."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--columns", type=int, default=9)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--square-pixels", type=int, default=140)
    parser.add_argument("--margin-pixels", type=int, default=100)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "calibration_chessboard_9x6.png",
    )
    return parser.parse_args()


def generate(
    columns: int,
    rows: int,
    square_pixels: int,
    margin_pixels: int,
    output: Path,
) -> Path:
    if columns < 2 or rows < 2:
        raise ValueError("Inner-corner rows and columns must be at least 2")
    if square_pixels < 20 or margin_pixels < 0:
        raise ValueError("square_pixels must be >= 20 and margin must be >= 0")
    squares_x = columns + 1
    squares_y = rows + 1
    width = squares_x * square_pixels + 2 * margin_pixels
    height = squares_y * square_pixels + 2 * margin_pixels
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    for row in range(squares_y):
        for column in range(squares_x):
            if (row + column) % 2 == 0:
                left = margin_pixels + column * square_pixels
                top = margin_pixels + row * square_pixels
                draw.rectangle(
                    (
                        left,
                        top,
                        left + square_pixels - 1,
                        top + square_pixels - 1,
                    ),
                    fill=0,
                )
    resolved = output.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    image.save(resolved)
    return resolved


if __name__ == "__main__":
    args = parse_arguments()
    saved = generate(
        args.columns,
        args.rows,
        args.square_pixels,
        args.margin_pixels,
        args.output,
    )
    print(saved)
