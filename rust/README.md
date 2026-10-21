# BadBob Playground — Rust

Original MIT reference code by Johan Silvergrund. Run a trusted local ONNX detector on an image or an explicitly selected camera. No model weights, tracking, recording, identity recognition or network upload are included. Dependencies and models retain their own licenses.

## Requirements and setup

Rust 1.88+ with Cargo and rustfmt, a C++ compiler, libclang and OpenCV **4.x**, including core, dnn, imgproc, imgcodecs, videoio and highgui. This package pins `opencv = 0.101.1`; keep `Cargo.lock` and use `--locked`. OpenCV 5 has a different API and is not this example's target. Install an official OpenCV 4.x build using the [OpenCV installation guide](https://docs.opencv.org/4.x/d0/d3d/tutorial_general_install.html); follow the binding's [system dependency instructions](https://github.com/twistedfall/opencv-rust/blob/master/INSTALL.md).

```bash
cargo build --locked
cargo test --locked
cargo fmt --check
```

If discovery fails, set `OpenCV_DIR` to the installation's `lib/cmake/opencv4` directory. `LIBCLANG_PATH` may be needed for libclang. If a custom macOS OpenCV build uses `@rpath`, set `DYLD_LIBRARY_PATH` to that installation's `lib` directory for both Cargo tests and the executable. On Linux configure its dynamic-library search path; on Windows put its DLL directory on PATH. Build caches are not downloadable source.

To keep all local outputs on an external volume, set these before building (create the directories first):

```bash
export CARGO_HOME=/path/on/external/build/rust/cargo-home
export CARGO_TARGET_DIR=/path/on/external/build/rust/target
export TMPDIR=/path/on/external/build/rust/tmp
```

## Exact model contract

Supply your own trusted, licensed `.onnx` model and UTF-8 `labels.txt`. Each distinct nonempty line is one class in the exact model class order. At most 1024 labels, 120 UTF-8 bytes per name; control characters and blank separators are rejected. OpenCV's Hershey renderer is limited for non-ASCII text; use a Unicode renderer for production localization.

- One RGB float32 NCHW input `[1,3,640,640]`.
- Aspect-preserving rounded resize, centered padding 114, division by 255. No crop, mean subtraction or mirror.
- Exactly one float32 output `[1,4+C,N]`, with `C` equal to the label count and `N` between 1 and 100000. Channels 0–3 contain center x, center y, width and height in input pixels. Remaining channels contain class probabilities in [0,1]. No objectness, logits, embedded NMS or `[1,N,6]` output.
- Finite geometry, nonnegative sizes, inverse letterbox using the actual rounded dimensions, clipping to the original image. Confidence 0.25 and class-aware IoU 0.45. Stable score ordering, at most 3000 candidates considered by NMS and at most 300 returned detections.

The extension alone is not a compatibility guarantee. Core ML, classifiers, segmentation and differently shaped ONNX exports need a different adapter. Model loading runs an actual dry forward before acquiring a camera. Output layout and values are checked; unsupported input shapes/operators are reported by OpenCV. The NMS limits bound this sample's postprocessing, not the memory/runtime of an arbitrary graph. Only load trusted local models.

## Run an image first

This path opens no camera or window. The output must have a `.png` extension and must not exist. Encoding precedes exclusive file creation, so concurrent writers cannot overwrite an existing file. Write/flush/sync errors are reported; a disk failure may leave a partial new file.

```bash
cargo run --locked -- --model detector.onnx --labels labels.txt --image frame.png --output result.png
```

Camera acquisition only starts with `--camera`. Camera 0 is the backend's first device. Press Q/Escape in the window to stop. Window close is checked from window creation, including model startup and the wait for the first frame, when `WND_PROP_VISIBLE` is supported. Events and closure are handled before displaying a pending result. When the backend cannot report visibility, the program explains that Q/Escape is required.

```bash
cargo run --locked -- --model detector.onnx --labels labels.txt --camera 0
```

All HighGUI creation, display and events run on the original main OS thread. `build.rs` embeds the macOS camera usage description from `Info.plist`. macOS may associate permission with the terminal/host; check System Settings → Privacy & Security → Camera after a denial. This is a source example, not a signed/notarized app. Verify your target backend and platform separately.

## Source and responsibilities

`geometry.rs` owns `letterbox`, `unproject`, `decode` and bounded class-aware NMS. `labels.rs` validates label order/names. `opencv_adapter.rs` owns `OpenCvDetector::load`, `prepare_input`, `validate_output_shape`, `detect`, `OpenCvCamera::next_frame`, annotation and PNG encoding. `runtime.rs` defines narrow typed `FrameSource`/`Detector` traits, an owned `FrameResult`, a one-item `Latest` slot and a joined `Worker`. `window.rs` tracks supported visibility and runs the presentation loop through a small `CameraView` test seam. `output.rs` exclusively creates PNG files. `main.rs` validates the explicit mode and owns presentation. The traits are test seams and dependency inversion at actual acquisition/inference boundaries; no general plugin framework is needed.

One worker owns model initialization, capture and inference in sequence. It publishes the complete owned image and its own predictions together. A slow UI replaces the one pending result; it cannot accumulate an input queue. Replaced/closed results drop their Mats. Stop closes and clears the slot, rejects late work and joins the worker. `Drop` provides the same cleanup on errors. Camera/network Mats are RAII-managed by the binding. Device/backend buffering is outside the one-item slot.

**Wrong boxes or model error → contract mismatch →** verify normalization, axis order, label order and actual letterbox dimensions before changing geometry.

**Old boxes or growing memory → unpaired/unbounded work →** keep image and detections in one owned result and replace pending work, as this worker does.

**Slow shutdown → blocking OpenCV backend call →** stop rejects results but cannot interrupt model loading, read or forward. The worker is always joined; resources are never detached. Bounded shutdown requires a backend with timeouts or process isolation. A window may close while joining is still waiting.

## Verification

Tests cover rounded inverse geometry/clipping, invalid finite/probability/layout/count contracts, class-aware stable bounded NMS, label validation, exact RGB float32 NCHW normalization/padding, latest-slot replacement, model failure before camera acquisition, capture/model cleanup, stop during inference, window closure during blocked model startup before any camera/first frame, and eight concurrent exclusive output writers. Tests use synthetic Mats/fake sources and never open a physical camera or GUI.

Optional integration tooling needs Python with `onnx==1.19.0` and NumPy (not application dependencies). It creates an owned tiny synthetic model and image in the supplied disposable directory, runs a real CPU forward, checks PNG dimensions and rejection of wrong layouts/label counts/CLI options and overwrite attempts:

```bash
python tests/integration.py target/debug/badbob-camera /path/to/disposable-directory
```

Locally verified on Apple Silicon using Rust/Cargo 1.96.1, opencv crate 0.101.1, Apple Clang and an official OpenCV 4.14.0 six-module source build. Physical cameras/permissions, Windows/Linux runtime, all ONNX operators and performance have not been validated.
