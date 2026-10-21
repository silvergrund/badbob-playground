"""Explicit offline/camera entry points; all HighGUI calls stay on main."""

import argparse
import math
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2

from .detector import OnnxDetector
from .labels import load_labels
from .presentation import annotate_frame, write_new_png
from .runner import Runner
from .sources import CameraSource, ImageSource


@dataclass(frozen=True)
class ImageOptions:
    model: Path
    labels: Path
    image: Path
    output: Path


@dataclass(frozen=True)
class CameraOptions:
    model: Path
    labels: Path
    camera: int


def parse_options(argv: list[str] | None = None) -> ImageOptions | CameraOptions:
    parser = argparse.ArgumentParser(
        description="Local CPU ONNX detector; camera access is explicit"
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--camera", type=int)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args(argv)
    if options.image is not None and options.output is None:
        parser.error("--image requires --output with a new .png path")
    if options.camera is not None and (options.camera < 0 or options.output is not None):
        parser.error("--camera requires a nonnegative index and does not accept --output")
    # argparse's declared type/required options establish these concrete boundaries.
    model = cast(Path, options.model)
    labels = cast(Path, options.labels)
    if options.image is not None:
        return ImageOptions(model, labels, cast(Path, options.image), cast(Path, options.output))
    return CameraOptions(model, labels, cast(int, options.camera))


def run_image(runner: Runner, labels: tuple[str, ...], output: Path) -> None:
    runner.start()
    try:
        runner.finished.wait()
        if runner.error:
            raise RuntimeError(runner.error)
        result = runner.results.take()
        if result is None:
            raise RuntimeError("Input image produced no result")
        write_new_png(output, annotate_frame(result, labels))
        print(f"Wrote {output}: {len(result.detections)} detection(s)")
    finally:
        runner.stop()


def window_visible(name: str) -> bool | None:
    try:
        value = cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value >= 0.5


class WindowEvents:
    def __init__(self, name: str) -> None:
        self._name = name
        self.supports_close_detection = window_visible(name) is not None

    def is_open(self, key: int) -> bool:
        if key in (27, ord("q"), ord("Q")):
            return False
        if not self.supports_close_detection:
            return True

        # A previously supported query becoming unavailable means the window closed.
        return window_visible(self._name) is True


def run_camera(runner: Runner, labels: tuple[str, ...]) -> None:
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Camera presentation must run on the main thread")

    name = "BadBob Playground - Python"
    window_created = False
    events: WindowEvents | None = None
    runner.start()
    try:
        while True:
            if runner.error:
                raise RuntimeError(runner.error)
            # Poll before imshow so a completed frame cannot recreate a closed window.
            if events is not None and not events.is_open(cv2.waitKey(10) & 0xFF):
                break

            result = runner.results.take()
            if result is not None:
                if not window_created:
                    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
                    window_created = True
                cv2.imshow(name, annotate_frame(result, labels))
                if events is None:
                    events = WindowEvents(name)
                    if not events.supports_close_detection:
                        print(
                            "Window visibility unavailable: press Q or Escape to stop.",
                            file=sys.stderr,
                        )

            if runner.finished.is_set():
                if runner.error:
                    raise RuntimeError(runner.error)
                break
            if not window_created:
                runner.finished.wait(0.01)
    finally:
        runner.stop()
        if window_created:
            cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    options = parse_options(argv)
    try:
        labels = load_labels(options.labels)

        def detector_factory() -> OnnxDetector:
            return OnnxDetector(options.model, labels)

        if isinstance(options, ImageOptions):
            runner = Runner(detector_factory, lambda: ImageSource(options.image))
            run_image(runner, labels, options.output)
            return 0

        runner = Runner(detector_factory, lambda: CameraSource(options.camera))
        run_camera(runner, labels)
        return 0
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
