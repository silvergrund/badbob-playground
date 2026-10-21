import concurrent.futures
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from badbob_camera.cli import window_visible
from badbob_camera.detector import prepare_input
from badbob_camera.presentation import write_new_png


class OutputTests(unittest.TestCase):
    def test_png_is_valid_and_existing_file_survives(self):
        image = np.zeros((10, 20, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.png"
            write_new_png(output, image)
            original = output.read_bytes()
            self.assertEqual(cv2.imread(str(output)).shape, image.shape)
            with self.assertRaises(FileExistsError):
                write_new_png(output, image + 255)
            self.assertEqual(output.read_bytes(), original)

    def test_concurrent_writers_have_exactly_one_winner(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.png"

            def attempt(index):
                try:
                    write_new_png(output, np.full((4, 4, 3), index, dtype=np.uint8))
                    return True
                except FileExistsError:
                    return False

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                winners = list(pool.map(attempt, range(8)))
            self.assertEqual(sum(winners), 1)
            self.assertIsNotNone(cv2.imread(str(output)))

    def test_invalid_extension_and_frame_create_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, frame in [
                ("bad.jpg", np.zeros((2, 2, 3), dtype=np.uint8)),
                ("bad.png", np.zeros((0, 2, 3), dtype=np.uint8)),
            ]:
                output = Path(directory) / name
                with self.assertRaises(ValueError):
                    write_new_png(output, frame)
                self.assertFalse(output.exists())

    def test_preprocessing_converts_bgr_to_rgb_and_pads_114(self):
        frame = np.zeros((320, 640, 3), dtype=np.uint8)
        frame[:, :, 2] = 255
        tensor, transform = prepare_input(frame)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_allclose(tensor[0, :, 0, 0], np.full(3, 114 / 255))
        np.testing.assert_array_equal(tensor[0, :, 200, 0], [1, 0, 0])
        self.assertEqual(transform.top, 160)


class WindowTests(unittest.TestCase):
    def test_window_property_falls_back_when_backend_cannot_report_it(self):
        from unittest.mock import patch

        with patch("badbob_camera.cli.cv2.getWindowProperty", side_effect=cv2.error("unsupported")):
            self.assertIsNone(window_visible("test"))
        with patch("badbob_camera.cli.cv2.getWindowProperty", return_value=-1):
            self.assertIsNone(window_visible("test"))
        with patch("badbob_camera.cli.cv2.getWindowProperty", return_value=float("nan")):
            self.assertIsNone(window_visible("test"))
        with patch("badbob_camera.cli.cv2.getWindowProperty", return_value=0):
            self.assertFalse(window_visible("test"))
        with patch("badbob_camera.cli.cv2.getWindowProperty", return_value=1):
            self.assertTrue(window_visible("test"))


class CameraWindowLifecycleTests(unittest.TestCase):
    def run_event_sequence(self, property_values, key_values):
        import contextlib
        import io
        import threading
        from unittest.mock import patch

        from badbob_camera.cli import run_camera
        from badbob_camera.types import FrameResult

        class PresentationRunner:
            def __init__(self):
                self.results = self
                self.finished = threading.Event()
                self.error = None
                self.stopped = False
                self.sequence = 0

            def start(self):
                pass

            def take(self):
                self.sequence += 1
                return FrameResult(np.zeros((2, 2, 3), dtype=np.uint8), (), self.sequence)

            def stop(self):
                self.stopped = True

        runner = PresentationRunner()
        messages = io.StringIO()
        with (
            patch("badbob_camera.cli.cv2.namedWindow") as create,
            patch("badbob_camera.cli.cv2.imshow") as show,
            patch("badbob_camera.cli.cv2.destroyAllWindows") as destroy,
            patch("badbob_camera.cli.cv2.waitKey", side_effect=key_values),
            patch("badbob_camera.cli.cv2.getWindowProperty", side_effect=property_values) as query,
            contextlib.redirect_stderr(messages),
        ):
            run_camera(runner, ("fixture",))

        self.assertTrue(runner.stopped)
        self.assertEqual(create.call_count, 1)
        self.assertEqual(destroy.call_count, 1)
        return show.call_count, query.call_count, messages.getvalue()

    def test_visible_then_zero_stops_before_another_frame(self):
        shown, queries, message = self.run_event_sequence([1, 0, 0], [-1, -1, ord("q")])
        self.assertEqual(shown, 1)
        self.assertEqual(queries, 2)
        self.assertEqual(message, "")

    def test_visible_then_negative_stops_before_another_frame(self):
        shown, queries, message = self.run_event_sequence([1, -1, 0], [-1, -1, ord("q")])
        self.assertEqual(shown, 1)
        self.assertEqual(queries, 2)
        self.assertEqual(message, "")

    def test_visible_then_exception_stops_before_another_frame(self):
        shown, queries, message = self.run_event_sequence(
            [1, cv2.error("window removed"), 0], [-1, -1, ord("q")]
        )
        self.assertEqual(shown, 1)
        self.assertEqual(queries, 2)
        self.assertEqual(message, "")

    def test_initially_unsupported_uses_keyboard_exit_without_reprobe(self):
        for unavailable in [-1, float("nan"), cv2.error("unsupported")]:
            with self.subTest(unavailable=unavailable):
                shown, queries, message = self.run_event_sequence(
                    [unavailable, unavailable, unavailable], [-1, -1, ord("q")]
                )
                self.assertEqual(shown, 3)
                self.assertEqual(queries, 1)
                self.assertEqual(message.count("press Q or Escape"), 1)
