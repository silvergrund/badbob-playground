"""Draw paired predictions and exclusively create encoded PNG output."""

import math
from pathlib import Path

import cv2

from .image_contract import validate_image
from .types import FrameResult, Image


def annotate_frame(result: FrameResult, labels: tuple[str, ...]) -> Image:
    canvas = result.image.copy()
    height, width = canvas.shape[:2]
    for detection in result.detections:
        box = detection.box
        left = max(0, min(width - 1, math.floor(box.x)))
        top = max(0, min(height - 1, math.floor(box.y)))
        right = max(left, min(width - 1, math.ceil(box.x + box.width)))
        bottom = max(top, min(height - 1, math.ceil(box.y + box.height)))
        cv2.rectangle(canvas, (left, top), (right, bottom), (40, 220, 180), 2)
        text = f"{labels[detection.label]} {detection.score:.2f}"
        cv2.putText(
            canvas,
            text,
            (left, max(14, top - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (40, 220, 180),
            1,
            cv2.LINE_AA,
        )

    return canvas


def write_new_png(path: Path, image: Image) -> None:
    if path.suffix.lower() != ".png":
        raise ValueError("Output must be a new .png file")
    validate_image(image)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("OpenCV could not encode PNG output")

    # Exclusive creation is atomic between competing writers; never truncate.
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())
