"""Replay a recorded qualification dashboard without running inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--speed", type=float, default=1.0)
    return parser.parse_args()


def run(session: Path, speed: float) -> None:
    if speed <= 0:
        raise ValueError("speed must be positive")
    video = session.expanduser().resolve() / "dashboard.mp4"
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Recorded dashboard not found: {video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
    delay = max(1, int(1000.0 / (source_fps * speed)))
    paused = False
    try:
        while True:
            if not paused:
                ok, frame = capture.read()
                if not ok:
                    break
            cv2.imshow("Recorded Qualification Replay", frame)
            key = cv2.waitKey(0 if paused else delay) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> int:
    args = parse_arguments()
    try:
        run(args.session, args.speed)
        return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
