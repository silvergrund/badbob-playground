"""Acquisition and rendering remain usable without the ONNX inference backend."""

import subprocess
import sys
import textwrap
import unittest
from pathlib import Path


class ImportBoundaryTests(unittest.TestCase):
    def test_acquisition_and_rendering_import_without_onnx_runtime(self):
        script = textwrap.dedent(
            """
            import importlib
            import importlib.abc
            import sys

            class UnavailableOnnxRuntime(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path, target=None):
                    if fullname == "onnxruntime" or fullname.startswith("onnxruntime."):
                        raise ModuleNotFoundError("ONNX Runtime deliberately unavailable")
                    return None

            sys.meta_path.insert(0, UnavailableOnnxRuntime())
            importlib.import_module(sys.argv[1])
            """
        )
        for module in ("badbob_camera.sources", "badbob_camera.presentation"):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-B", "-c", script, module],
                    cwd=Path(__file__).resolve().parents[1],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
