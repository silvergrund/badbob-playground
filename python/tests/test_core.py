import tempfile
import unittest
from pathlib import Path

import numpy as np

from badbob_camera.geometry import calculate_letterbox, decode_predictions, unproject_box
from badbob_camera.labels import load_labels, validate_label_metadata
from badbob_camera.types import Box


class GeometryTests(unittest.TestCase):
    def test_rounded_resize_is_used_for_inverse_geometry(self):
        transform = calculate_letterbox(1000, 333)
        self.assertEqual((transform.width, transform.height, transform.top), (640, 213, 213))
        box = unproject_box(Box(0, 213, 640, 213), transform)
        self.assertEqual(box, Box(0, 0, 1000, 333))

    def test_rounding_half_goes_up_like_the_cpp_track(self):
        transform = calculate_letterbox(1280, 17)
        self.assertEqual(transform.height, 9)

    def test_clips_padding_and_rejects_invalid_dimensions(self):
        transform = calculate_letterbox(640, 320)
        self.assertEqual(unproject_box(Box(-20, 150, 700, 340), transform), Box(0, 0, 640, 320))
        for width, height in [(0, 1), (1, -1)]:
            with self.assertRaises(ValueError):
                calculate_letterbox(width, height)
        with self.assertRaises(ValueError):
            unproject_box(Box(0, 0, float("inf"), 1), transform)

    def test_class_aware_suppression_preserves_model_order_for_ties(self):
        data = np.array(
            [
                [
                    [320, 321, 320],
                    [320, 320, 320],
                    [100, 100, 100],
                    [100, 100, 100],
                    [0.9, 0.9, 0.1],
                    [0.1, 0.1, 0.9],
                ]
            ],
            dtype=np.float32,
        )
        detections = decode_predictions(data, 2, calculate_letterbox(640, 640))
        self.assertEqual([item.label for item in detections], [0, 1])
        self.assertEqual(detections[0].box.x, 270)

    def test_rejects_nonfinite_low_confidence_geometry_and_invalid_scores(self):
        for channel, value in [(0, np.nan), (2, -1), (3, np.inf), (4, -0.1), (4, 1.1)]:
            data = np.array([[[320], [320], [100], [100], [0.1]]], dtype=np.float32)
            data[0, channel, 0] = value
            with self.assertRaises(ValueError):
                decode_predictions(data, 1, calculate_letterbox(640, 640))

    def test_rejects_wrong_layout_type_and_thresholds(self):
        for data in [
            np.zeros((1, 6, 5), dtype=np.float32),
            np.zeros((1, 5, 0), dtype=np.float32),
            np.zeros((1, 5, 1), dtype=np.float64),
        ]:
            with self.assertRaises(ValueError):
                decode_predictions(data, 1, calculate_letterbox(640, 640))
        with self.assertRaises(ValueError):
            decode_predictions(
                np.zeros((1, 5, 1), dtype=np.float32),
                1,
                calculate_letterbox(640, 640),
                confidence=np.nan,
            )

    def test_bounded_nms_returns_at_most_300_boxes(self):
        data = np.zeros((1, 5, 4000), dtype=np.float32)
        data[0, 0, :] = np.arange(4000) % 100 * 6 + 2
        data[0, 1, :] = np.arange(4000) // 100 * 6 + 2
        data[0, 2:4, :] = 1
        data[0, 4, :] = 0.9
        self.assertEqual(len(decode_predictions(data, 1, calculate_letterbox(640, 640))), 300)


class LabelTests(unittest.TestCase):
    def test_preserves_utf8_class_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            path.write_text("hund\nkatt\nälg\n", encoding="utf-8")
            self.assertEqual(load_labels(path), ("hund", "katt", "älg"))

    def test_rejects_blank_duplicate_whitespace_and_invalid_utf8_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.txt"
            for data in [b"", b"dog\n\ncat", b"dog\ndog", b" dog", b"dog\xff", b"dog\x00"]:
                path.write_bytes(data)
                with self.assertRaises((ValueError, UnicodeError)):
                    load_labels(path)

    def test_metadata_enforces_order_when_exporter_provides_names(self):
        validate_label_metadata({}, ("dog", "cat"))
        validate_label_metadata({"names": '["dog", "cat"]'}, ("dog", "cat"))
        validate_label_metadata({"names": '{"0":"dog","1":"cat"}'}, ("dog", "cat"))
        for names in ['["cat", "dog"]', '{"1":"cat"}', "not JSON"]:
            with self.assertRaises(ValueError):
                validate_label_metadata({"names": names}, ("dog", "cat"))
