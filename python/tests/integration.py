"""Owned synthetic ONNX CPU/CLI acceptance; no camera, GUI or downloaded weights."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Suppress runtime telemetry before this test or its subprocess imports ORT.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from badbob_camera.detector import OnnxDetector


def make_model(
    path: Path,
    *,
    shape: tuple[int, ...] = (1, 5, 1),
    score: float = 0.9,
    width: float = 100,
    input_shape: tuple[int, ...] = (1, 3, 640, 640),
    names: str | None = None,
) -> None:
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["image"], ["pooled"]),
            helper.make_node("Conv", ["pooled", "weights", "bias"], ["boxes"], kernel_shape=[1, 1]),
            helper.make_node("Reshape", ["boxes", "shape"], ["output"]),
        ],
        "Original BadBob synthetic detector",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, list(input_shape))],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, list(shape))],
        [
            numpy_helper.from_array(np.zeros((5, 3, 1, 1), dtype=np.float32), "weights"),
            numpy_helper.from_array(
                np.array([320, 320, width, 100, score], dtype=np.float32), "bias"
            ),
            numpy_helper.from_array(np.array(shape, dtype=np.int64), "shape"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    if names is not None:
        helper.set_model_props(model, {"names": names})
    onnx.checker.check_model(model)
    onnx.save_model(model, path)


def run_cli(*arguments: str | Path, success: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [sys.executable, "-m", "badbob_camera", *map(str, arguments)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    return result


def verify(root: Path) -> None:
    model, image, labels, output = [
        root / name for name in ("fixture.onnx", "frame.png", "labels.txt", "result.png")
    ]
    make_model(model, names='["fixture"]')
    labels.write_text("fixture\n", encoding="utf-8")
    frame = np.full((320, 640, 3), 114, dtype=np.uint8)
    assert cv2.imwrite(str(image), frame)
    arguments = ["--model", model, "--labels", labels, "--image", image, "--output", output]
    result = run_cli(*arguments)
    assert "1 detection(s)" in result.stdout
    rendered = cv2.imread(str(output))
    assert rendered.shape == frame.shape
    assert not np.array_equal(rendered, frame)
    preserved = output.read_bytes()
    assert "File exists" in run_cli(*arguments, success=False).stderr
    assert output.read_bytes() == preserved
    output.unlink()

    detector = OnnxDetector(model, ("fixture",))
    (detection,) = detector.detect(frame)
    assert detection.label == 0 and abs(detection.score - 0.9) < 1e-5
    assert detection.box.x == 270 and detection.box.y == 110
    detector.close()
    try:
        detector.detect(frame)
        raise AssertionError("Closed detector accepted inference")
    except RuntimeError:
        pass

    for changes in [
        {"score": float("nan")},
        {"width": -1},
        {"score": 1.1},
        {"shape": (1, 1, 5)},
        {"input_shape": (1, 3, 320, 320)},
        {"names": '["different"]'},
    ]:
        make_model(model, **changes)
        assert "Error:" in run_cli(*arguments, success=False).stderr
        assert not output.exists()

    make_model(model)
    labels.write_text("fixture\nsecond\n", encoding="utf-8")
    assert "label count" in run_cli(*arguments, success=False).stderr
    labels.write_text("fixture\n\n", encoding="utf-8")
    assert "Labels" in run_cli(*arguments, success=False).stderr
    labels.write_text("fixture\n", encoding="utf-8")
    assert run_cli("--model", model, "--labels", labels, success=False).returncode == 2
    assert run_cli(*arguments, "--camera", "0", success=False).returncode == 2
    assert (
        run_cli("--model", model, "--labels", labels, "--image", image, success=False).returncode
        == 2
    )
    print(
        "PASS: real CPU forward, geometry, PNG annotations, exclusive output, malformed models/labels and explicit CLI"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m tests.integration /path/to/external-test-directory")
    parent = Path(sys.argv[1]).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="synthetic-", dir=parent) as temporary:
        verify(Path(temporary))
