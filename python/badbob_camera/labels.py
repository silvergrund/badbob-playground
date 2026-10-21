"""Validate label spelling, count and available exporter order metadata."""

import json
from collections.abc import Mapping
from pathlib import Path


def load_labels(path: Path) -> tuple[str, ...]:
    labels = tuple(path.read_text(encoding="utf-8").splitlines())
    if not 1 <= len(labels) <= 1024:
        raise ValueError("Expected 1..1024 class labels")
    if any(
        not label
        or label != label.strip()
        or len(label) > 160
        or any(ord(character) < 32 or ord(character) == 127 for character in label)
        for label in labels
    ):
        raise ValueError("Labels must be nonempty, trimmed names without control characters")
    if len(set(labels)) != len(labels):
        raise ValueError("Labels must be distinct and in model class order")

    return labels


def validate_label_metadata(metadata: Mapping[str, str], labels: tuple[str, ...]) -> None:
    encoded = metadata.get("names")
    if encoded is None:
        return

    try:
        names: object = json.loads(encoded)
    except json.JSONDecodeError as error:
        raise ValueError("Model names metadata must be a JSON list or indexed object") from error

    if isinstance(names, dict):
        expected_keys = {str(index) for index in range(len(labels))}
        if set(names) != expected_keys:
            raise ValueError("Model names metadata must contain contiguous class indices")
        names = [names[str(index)] for index in range(len(labels))]

    if not isinstance(names, list) or names != list(labels):
        raise ValueError("Label order/count does not match model names metadata")
