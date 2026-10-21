"""Concrete data and narrow acquisition/inference boundaries."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Tensor = NDArray[np.float32]


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class Letterbox:
    original_width: int
    original_height: int
    width: int
    height: int
    left: int
    top: int
    edge: int = 640


@dataclass(frozen=True)
class Detection:
    box: Box
    label: int
    score: float


@dataclass(frozen=True)
class FrameResult:
    image: Image
    detections: tuple[Detection, ...]
    sequence: int


class FrameSource(Protocol):
    def read(self) -> Image | None:
        """Return one BGR image; None denotes normal end of stream."""
        ...

    def close(self) -> None:
        """Release resources on the owning worker."""
        ...


class Detector(Protocol):
    def detect(self, frame: Image) -> tuple[Detection, ...]:
        """Return validated predictions for this exact BGR frame."""
        ...

    def close(self) -> None:
        """Release the detector on its owning worker."""
        ...
