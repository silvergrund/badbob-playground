import threading
import unittest

import numpy as np

from badbob_camera.runner import LatestResult, Runner
from badbob_camera.types import Box, Detection, FrameResult


class FakeDetector:
    def __init__(self, closed, detected=None):
        self.closed = closed
        self.detected = detected

    def detect(self, frame):
        if self.detected:
            self.detected.set()
        return (Detection(Box(float(frame[0, 0, 0]), 0, 1, 1), 0, 0.9),)

    def close(self):
        self.closed.append(("detector", threading.get_ident()))


class FakeSource:
    def __init__(self, closed, count=2):
        self.closed = closed
        self.count = count
        self.buffer = np.zeros((2, 2, 3), dtype=np.uint8)

    def read(self):
        if self.count == 0:
            return None
        self.count -= 1
        self.buffer.fill(self.count)
        return self.buffer

    def close(self):
        self.closed.append(("source", threading.get_ident()))


class RuntimeTests(unittest.TestCase):
    def test_latest_slot_replaces_pair_and_close_rejects_stale_work(self):
        slot = LatestResult()
        first = FrameResult(np.zeros((1, 1, 3), dtype=np.uint8), (), 1)
        second = FrameResult(np.ones((1, 1, 3), dtype=np.uint8), (), 2)
        self.assertTrue(slot.publish(first))
        self.assertTrue(slot.publish(second))
        self.assertIs(slot.take(), second)
        self.assertIsNone(slot.take())
        slot.close()
        self.assertFalse(slot.publish(first))
        self.assertIsNone(slot.take())

    def test_worker_owns_cleanup_and_completed_frame_copy(self):
        closed = []
        source = FakeSource(closed)
        runner = Runner(lambda: FakeDetector(closed), lambda: source)
        runner.start()
        self.assertTrue(runner.finished.wait(3))
        result = runner.results.take()
        runner.stop()
        self.assertIsNotNone(result)
        self.assertEqual(result.sequence, 2)
        source.buffer.fill(99)
        self.assertEqual(int(result.image[0, 0, 0]), 0)
        self.assertEqual(result.detections[0].box.x, 0)
        self.assertEqual([item[0] for item in closed], ["source", "detector"])
        self.assertTrue(all(item[1] != threading.get_ident() for item in closed))

    def test_model_initialization_failure_never_opens_camera(self):
        opened = []

        def fail():
            raise ValueError("invalid model")

        runner = Runner(fail, lambda: opened.append(True))
        runner.start()
        self.assertTrue(runner.finished.wait(3))
        runner.stop()
        self.assertEqual(opened, [])
        self.assertIn("invalid model", runner.error)

    def test_camera_denial_closes_detector(self):
        closed = []

        def deny():
            raise RuntimeError("camera denied")

        runner = Runner(lambda: FakeDetector(closed), deny)
        runner.start()
        self.assertTrue(runner.finished.wait(3))
        runner.stop()
        self.assertEqual([item[0] for item in closed], ["detector"])
        self.assertIn("camera denied", runner.error)

    def test_stop_during_inference_discards_completed_work_and_joins(self):
        entered = threading.Event()
        release = threading.Event()
        closed = []

        class BlockingDetector(FakeDetector):
            def detect(self, frame):
                entered.set()
                release.wait(3)
                return ()

        runner = Runner(lambda: BlockingDetector(closed), lambda: FakeSource(closed))
        runner.start()
        self.assertTrue(entered.wait(3))
        stopper = threading.Thread(target=runner.stop)
        stopper.start()
        self.assertTrue(runner.stop_requested.wait(3))
        release.set()
        stopper.join(3)
        self.assertFalse(stopper.is_alive())
        self.assertIsNone(runner.results.take())
        self.assertEqual([item[0] for item in closed], ["source", "detector"])

    def test_repeated_start_is_rejected(self):
        closed = []
        runner = Runner(lambda: FakeDetector(closed), lambda: FakeSource(closed, 0))
        runner.start()
        self.assertTrue(runner.finished.wait(3))
        with self.assertRaises(RuntimeError):
            runner.start()
        runner.stop()

    def test_read_error_clears_pending_results_and_releases_both_resources(self):
        closed = []

        class FailingSource(FakeSource):
            def read(self):
                if self.count == 1:
                    raise RuntimeError("capture interrupted")
                return super().read()

        runner = Runner(lambda: FakeDetector(closed), lambda: FailingSource(closed))
        runner.start()
        self.assertTrue(runner.finished.wait(3))
        self.assertIsNone(runner.results.take())
        runner.stop()
        self.assertIn("capture interrupted", runner.error)
        self.assertEqual([item[0] for item in closed], ["source", "detector"])


class CleanupTests(unittest.TestCase):
    def test_source_cleanup_failure_still_closes_detector(self):
        closed = []

        class FailingCleanup(FakeSource):
            def close(self):
                super().close()
                raise RuntimeError("release failed")

        runner = Runner(lambda: FakeDetector(closed), lambda: FailingCleanup(closed, 0))
        runner.start()
        self.assertTrue(runner.finished.wait(3))
        runner.stop()
        self.assertEqual([item[0] for item in closed], ["source", "detector"])
        self.assertIn("release failed", runner.error)


class CameraAdapterTests(unittest.TestCase):
    def test_actual_adapter_releases_a_denied_backend_without_device_access(self):
        from unittest.mock import patch

        from badbob_camera.sources import CameraSource

        class DeniedCapture:
            released = False

            def isOpened(self):
                return False

            def release(self):
                self.released = True

        capture = DeniedCapture()
        with patch("badbob_camera.sources.cv2.VideoCapture", return_value=capture):
            with self.assertRaisesRegex(RuntimeError, "permission denied"):
                CameraSource(0)
        self.assertTrue(capture.released)

    def test_actual_adapter_read_interruption_closes_on_owning_worker(self):
        from unittest.mock import patch

        from badbob_camera.sources import CameraSource

        closed = []

        class InterruptedCapture:
            def isOpened(self):
                return True

            def read(self):
                return False, None

            def release(self):
                closed.append(("capture", threading.get_ident()))

        with patch("badbob_camera.sources.cv2.VideoCapture", return_value=InterruptedCapture()):
            runner = Runner(lambda: FakeDetector(closed), lambda: CameraSource(0))
            runner.start()
            self.assertTrue(runner.finished.wait(3))
            runner.stop()
        self.assertIn("interrupted", runner.error)
        self.assertEqual([item[0] for item in closed], ["capture", "detector"])
        self.assertTrue(all(item[1] != threading.get_ident() for item in closed))


class MainThreadTests(unittest.TestCase):
    def test_camera_ui_rejects_a_non_main_thread_before_starting_worker(self):
        from badbob_camera.cli import run_camera

        opened = []
        errors = []
        runner = Runner(lambda: opened.append("detector"), lambda: opened.append("camera"))

        def attempt():
            try:
                run_camera(runner, ("fixture",))
            except RuntimeError as error:
                errors.append(str(error))

        thread = threading.Thread(target=attempt)
        thread.start()
        thread.join(3)
        self.assertEqual(opened, [])
        self.assertEqual(errors, ["Camera presentation must run on the main thread"])
