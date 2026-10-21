"""Owned synthetic ONNX forward/CLI test. Never opens a camera or a GUI."""

from __future__ import annotations
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def make_model(path: Path, shape: list[int]) -> None:
    graph = helper.make_graph(
        [
            helper.make_node("GlobalAveragePool", ["image"], ["pooled"]),
            helper.make_node(
                "Conv", ["pooled", "weights", "bias"], ["boxes"], kernel_shape=[1, 1]
            ),
            helper.make_node("Reshape", ["boxes", "shape"], ["output"]),
        ],
        "BadBob owned synthetic detector fixture",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 640, 640])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)],
        [
            numpy_helper.from_array(
                np.zeros((5, 3, 1, 1), dtype=np.float32), "weights"
            ),
            numpy_helper.from_array(
                np.array([320, 320, 100, 100, 0.9], dtype=np.float32), "bias"
            ),
            numpy_helper.from_array(np.array(shape, dtype=np.int64), "shape"),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


def chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def verify(executable: Path, root: Path) -> None:
    def run(
        *arguments: str | Path, success: bool = True
    ) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            [str(executable), *map(str, arguments)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode >= 0, "Process crashed: " + result.stdout + result.stderr
        assert (result.returncode == 0) == success, result.stdout + result.stderr
        return result

    model, image, labels, output = [
        root / name
        for name in ("fixture.onnx", "frame.png", "labels.txt", "result.png")
    ]
    make_model(model, [1, 5, 1])
    labels.write_text("fixture\n", encoding="utf-8")
    raw = (b"\0" + bytes([114, 114, 114]) * 320) * 180
    image.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 320, 180, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    arguments = [
        "--model",
        model,
        "--labels",
        labels,
        "--image",
        image,
        "--output",
        output,
    ]
    assert "1 detections" in run(*arguments).stdout
    assert struct.unpack(">II", output.read_bytes()[16:24]) == (320, 180)
    original_output = output.read_bytes()
    run(*arguments, success=False)  # No overwriting a previous image.
    assert output.read_bytes() == original_output
    run("--help")
    run(success=False)  # No implicit camera when no options are supplied.
    run("--camera", "not-an-index", success=False)
    run("--unknown", "value", success=False)
    output.unlink()
    labels.write_text("fixture\nextra-class\n", encoding="utf-8")
    assert "[1,4+C,N]" in run(*arguments, success=False).stderr
    labels.write_text("fixture\n", encoding="utf-8")
    make_model(model, [1, 1, 5])
    assert "[1,4+C,N]" in run(*arguments, success=False).stderr
    labels.write_text("fixture\n\n", encoding="utf-8")
    assert "nonempty" in run(*arguments, success=False).stderr
    assert not output.exists()
    labels.write_text("fixture\n", encoding="utf-8")
    model.write_bytes(b"BadBob deliberately malformed owned ONNX fixture")
    run(*arguments, success=False)
    assert not output.exists()
    print(
        "PASS real synthetic ONNX forward, PNG dimensions, wrong layout/labels, invalid CLI and overwrite protection"
    )


if __name__ == "__main__":
    executable = Path(sys.argv[1]).resolve(strict=True)
    parent = Path(sys.argv[2]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="badbob-rust-", dir=parent) as directory:
        verify(executable, Path(directory))
