"""OpenCV acquisition adapters. Construction and release belong to a worker."""

from pathlib import Path

import cv2

from .image_contract import validate_image
from .types import Image


class CameraSource:
    def __init__(self, index: int) -> None:
        if index < 0:
            raise ValueError("Camera index must be nonnegative")
        self._capture = cv2.VideoCapture(index)
        if not self._capture.isOpened():
            self._capture.release()
            raise RuntimeError(
                "Camera unavailable or permission denied; check the selected device and OS settings"
            )

    def read(self) -> Image | None:
        success, frame = self._capture.read()
        if not success:
            raise RuntimeError("Camera read failed or stream was interrupted")
        return validate_image(frame)

    def close(self) -> None:
        self._capture.release()


class ImageSource:
    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise ValueError("Input image does not exist")
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("OpenCV could not decode the input image")
        self._frame: Image | None = validate_image(frame)

    def read(self) -> Image | None:
        frame, self._frame = self._frame, None
        return frame

    def close(self) -> None:
        self._frame = None
