"""Shared validated BGR image contract, independent of the inference backend."""

from typing import cast

import numpy as np

from .types import Image


def validate_image(frame: object) -> Image:
    if (
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.shape[0] == 0
        or frame.shape[1] == 0
    ):
        raise ValueError("Expected a nonempty uint8 BGR image with three channels")
    return cast(Image, frame)
