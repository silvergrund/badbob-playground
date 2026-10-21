# BadBob Playground — Python

Original teaching code by Johan Silvergrund, licensed under MIT. Run a trusted local ONNX object detector against an image or an explicitly selected camera. No weights, tracking, recording or model/image upload is included. The sample sets ONNX Runtime's POSIX telemetry opt-out before import and disables runtime events before session creation. Dependencies and model weights retain their own licenses; the MIT license covers this original sample.

## Install

Use CPython 3.12 with a virtual environment. A compatible newer CPython needs wheels for every pinned dependency. This sample targets OpenCV **4.x**, not its separate 5.x API. Runtime versions are NumPy 2.5.4, opencv-python 4.14.0.94 and ONNX Runtime 1.31.0. `requirements-lock.txt` constrains the full tested dependency graph; `requirements.txt` installs the runtime subset. Do not install multiple OpenCV wheel variants in the same environment. Camera mode needs a desktop GUI build; `opencv-python-headless` does not provide it.

Run from the extracted package directory. Choose an external working directory for environments, caches, test fixtures and outputs. These POSIX shell commands keep them on the development volume used for this sample:

```bash
export BADBOB_PYTHON_WORK=/Volumes/DiceScoreDev/BuildArtifacts/BadBobPlaygroundLanguages/python
mkdir -p "$BADBOB_PYTHON_WORK/tmp" "$BADBOB_PYTHON_WORK/pip-cache"
export TMPDIR="$BADBOB_PYTHON_WORK/tmp"
export PIP_CACHE_DIR="$BADBOB_PYTHON_WORK/pip-cache"
export RUFF_CACHE_DIR="$BADBOB_PYTHON_WORK/ruff-cache"
export MYPY_CACHE_DIR="$BADBOB_PYTHON_WORK/mypy-cache"
export PYTHONDONTWRITEBYTECODE=1
python3.12 -m venv "$BADBOB_PYTHON_WORK/venv"
. "$BADBOB_PYTHON_WORK/venv/bin/activate"
python -m pip install -r requirements.txt
```

On other machines, replace the external path first. On Windows, activate the environment through its `Scripts` directory and set the equivalent environment variables. The pinned Apple Silicon wheels require an OS supported by their publishers; the tested environment is macOS with arm64 CPython 3.12. Windows/Linux installation, GUI and camera behavior still require target-platform acceptance.

## Exact supported model contract

Use your own licensed, trusted `.onnx` model and UTF-8 `labels.txt`: one distinct nonempty class name per line, in exact model class order. No blank separators, leading/trailing whitespace or control characters. There must be 1..1024 labels, each at most 160 characters. Class order cannot be inferred from unlabeled tensors: confirm it against the export configuration. If the model has `names` metadata, this adapter requires a JSON list or a JSON object with contiguous string indices and validates its exact order. Python-literal metadata needs conversion to JSON when exporting; it is never evaluated as code.

- Exactly one float32 RGB NCHW input `[1,3,640,640]`, with fixed dimensions.
- Aspect-preserving resize; positive half-rounding matches the C++ track. Padding is 114. Normalize by 255, with no mean subtraction, crop or mirror.
- Exactly one float32 output `[1,4+C,N]`. `C` must equal the label count. `N` may be dynamic in metadata but the actual output must contain 1..100000 candidates. Channels 0..3 are center x, center y, width and height in **640-pixel input coordinates**. Remaining channels are class probabilities in `[0,1]`. There is no objectness channel, logits or embedded NMS.
- Reject nonfinite geometry/probabilities and negative sizes, even for low-confidence candidates. Undo the actual rounded resize dimensions and integer padding, then clip boxes to the source image.
- Confidence is 0.25 and class-aware IoU suppression is 0.45. Keep the best 3000 valid candidates and at most 300 detections. Ties preserve model candidate order. These limits bound postprocessing, not the execution time or memory of an arbitrary model graph.

A `.onnx` suffix is not a compatibility guarantee. Core ML `.mlmodel`/`.mlpackage`, classifiers, segmentation, NHWC, different normalization, objectness and end-to-end `[1,N,6]` exports require another adapter. A real CPU dry forward validates output shape and values before the worker acquires a camera. Only load trusted graphs; this is not a model sandbox.

## Run offline first

This mode opens no camera or GUI. `--output` must name a **new** PNG. The renderer encodes first and uses exclusive creation so concurrent writers cannot overwrite an existing file. Encoding/write/close failures are reported. A failed disk write may leave a partial new file; inspect it before removing it or choosing another name.

```bash
python -m badbob_camera --model detector.onnx --labels labels.txt --image frame.png --output "$BADBOB_PYTHON_WORK/result.png"
```

Camera acquisition occurs only with `--camera`. `0` is a backend device index, not a promise about which physical device it identifies. Press Q or Escape to stop. The window close button is detected when HighGUI's backend supports a visibility property. If the initial property query is unsupported, the console explains that Q or Escape is required. After a query has confirmed support, zero, a negative/nonfinite value or a backend exception stops the loop before the next frame is drawn; an unavailable closed window is not treated as a new unsupported backend.

```bash
python -m badbob_camera --model detector.onnx --labels labels.txt --camera 0
```

Camera use can trigger OS permission for Python or its terminal/host application. On macOS, check System Settings → Privacy & Security → Camera if access is denied. Packaged applications must provide their own camera usage description and distribution/signing setup. This is source teaching material, not a signed/notarized application. No physical camera was accessed in automated verification.

## Source tree and responsibilities

```text
badbob_camera/
    types.py           # Box/Detection/FrameResult and FrameSource/Detector Protocols
    geometry.py        # Letterbox, clipped inverse geometry and bounded NMS
    labels.py          # Ordered UTF-8 labels and optional model names metadata
    detector.py        # Explicit CPU ONNX contract and preprocessing
    sources.py         # OpenCV camera and one-image acquisition adapters
    runner.py          # Worker ownership and one replaceable completed result
    presentation.py    # Annotation and non-overwriting PNG output
    cli.py             # Typed options and main-thread presentation
    __main__.py        # python -m badbob_camera entry point
    __init__.py        # Disable runtime telemetry before import
tests/
    test_core.py       # Geometry, scores, layouts and labels
    test_runtime.py    # Pairing, stop/failure and cleanup with fake sources
    test_output.py     # Preprocessing, concurrent writers and window fallback
    integration.py     # Owned synthetic ONNX model + real CPU/CLI integration
requirements.txt / requirements-dev.txt / requirements-lock.txt
pyproject.toml / LICENSE / README.md
```

`FrameSource.read/close` separates acquisition from inference. `Detector.detect/close` separates the ONNX implementation from the runner. These small Protocols allow deterministic fakes without a camera permission prompt. Concrete immutable data classes carry geometry and detections; `FrameResult` owns an image copy with that exact image's predictions. This applies single responsibility and dependency inversion to useful boundaries without a generic plugin framework.

`prepare_input` constructs RGB NCHW data; `calculate_letterbox` records rounded geometry; `decode_predictions` validates, unprojects and suppresses. `OnnxDetector.detect` runs only the selected CPU provider. `Runner._run` constructs the detector, validates its dry forward, acquires the source and always releases both on the worker. `LatestResult.publish/take` replaces or consumes one paired result. `annotate_frame` draws clipped boxes, `write_new_png` exclusively writes PNG bytes, and `run_camera` owns HighGUI on the main thread.

## Symptom → cause → remedy

**Wrong boxes or labels:** preprocessing, tensor layout or class order differs. Compare the export against the exact contract and verify label order. Use the recorded rounded resize/padding for inverse geometry. OpenCV's simple text renderer does not correctly render every Unicode label; use a Unicode-capable renderer for a production localized UI.

**Frozen UI or growing memory:** capture/inference is running on the UI thread or frames are accumulating. This runner processes capture/inference sequentially on one worker, never queues inputs, and keeps one complete pending result. A slow viewer replaces that pair; it never combines new pixels with old boxes. The backend may buffer camera frames internally; the application's slot cannot bound driver buffers.

**Stop takes time:** OpenCV `VideoCapture` construction/read or ONNX Runtime construction/run can block inside native code. Stop closes the result slot, rejects stale results and joins the non-daemon worker. Resource cleanup runs on that worker, including failures during source acquisition, inference or source release. The sample never detaches a worker or releases an active capture from a competing thread. A stop flag cannot interrupt a blocked native call; window closing or Ctrl+C can therefore wait. Production software needing a shutdown deadline must select a backend with working timeouts or isolate work in a process.

**Camera unavailable or denied:** verify the explicit device index and host application's OS permission. A failed camera initialization releases its OpenCV handle; inference initialization happens first. For deterministic development, run the image mode and the test doubles described below.

## Verify without hardware

Install the pinned development tools in the same external environment, then run from this directory:

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
ruff check .
ruff format --check .
mypy badbob_camera
python -m tests.integration "$BADBOB_PYTHON_WORK/integration"
```

The synthetic test generates an original tiny ONNX graph and disposable neutral image, checks a real CPU forward, expected inverse geometry, PNG annotations, exclusive output, malformed shapes/values/labels and explicit CLI selection. Test weights and images are created only in the supplied disposable directory and removed afterward. No weights are bundled or downloaded. Unit tests race eight output writers, replace completed pairs, reject stale results during stop, verify same-worker cleanup and simulate unavailable/interrupted capture without opening a device. Window fallback tests replace only the native visibility query and create no GUI.

Locally verified on Apple Silicon with CPython 3.12.14, OpenCV 4.14.0, ONNX Runtime 1.31.0 and NumPy 2.5.4. These checks do not establish physical-camera acceptance, Windows/Linux runtime behavior, every ONNX operator or performance claims.

## Official API references

- [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html): explicit CPU provider, input/output metadata and `InferenceSession.run`.
- [OpenCV video capture](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html), [HighGUI event/window API](https://docs.opencv.org/4.x/d7/dfc/group__highgui.html) and [image codec API](https://docs.opencv.org/4.x/d4/da8/group__imgcodecs.html).
- [Python exclusive file creation](https://docs.python.org/3.12/library/functions.html#open).
- [ONNX Runtime telemetry environment control](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/platform/telemetry_environment.h).

Keep functions focused, concrete boundary types, four-space indentation and whitespace between logical stages. Use the checked-in Ruff configuration on the downloadable source, and keep guide snippets identical to their source functions.
