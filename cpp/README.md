# BadBob Playground — C++

Original sample code under MIT. A local object/animal detection viewer with OpenCV 4.x and an explicit ONNX adapter. No trained model, tracking, recording, identity recognition or network upload is included. Third-party libraries and model weights keep their own licenses.

## Requirements and build

C++20 compiler, CMake 3.24+ and OpenCV 4.13+ **4.x**, including core, imgproc, imgcodecs, videoio, highgui, dnn. OpenCV 5 is a separate API and is not the target of this reference. Install a supported4.x package or build an official4.x release following https://docs.opencv.org/4.13.0/d0/d3d/tutorial_general_install.html .

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

If CMake cannot locate OpenCV, add `-DOpenCV_DIR=/path/to/opencv4/lib/cmake/opencv4` to the configure command. Multi-configuration generators place the executable under `build/Release/`. Build outputs and local dependencies are not part of the downloadable source archive.

## Exact supported model contract

Supply your own licensed/trusted ONNX detector and a UTF-8 labels.txt file, one distinct nonempty class name per line in the exact model class order. No blank separator lines. OpenCV's simple text renderer is limited for non-ASCII labels; use a Unicode-capable renderer for production localization.

- One float32 RGB NCHW input `[1,3,640,640]`.
- Letterbox preserving aspect ratio, rounded resize dimensions, padding 114 and normalization 1/255. No mean subtraction, crop or mirror.
- One float32 output `[1,4+C,N]`; `C` exactly matches the number of labels. Channels 0–3 contain center x,y,width,height in **input pixels**; the remaining channels are class probabilities in [0,1]. No objectness, logits, embedded NMS or end-to-end `[1,N,6]` output.
- At most 1024 classes and 100000 candidates. Confidence 0.25, class-aware IoU threshold 0.45. NMS considers the best 3000 candidates and returns at most 300 boxes; ties retain model candidate order. This bounds postprocessing work, not the runtime/memory used by an arbitrary ONNX graph.

Core ML `.mlmodel`/`.mlpackage`, segmentation, classifiers and ONNX models with another layout require a different adapter. An `.onnx` extension alone does not guarantee compatibility. Model initialization performs a dry forward pass **before acquiring a camera**. OpenCV reports unsupported inputs/operators; the adapter checks the output contract and values. Only load trusted local models; this is not a sandbox for untrusted graphs.

## Run

Start offline first; this does not create a window or open a camera. Output must be a new .png file. PNG data is encoded first, then an exclusive create prevents existing files from being overwritten even by concurrent processes. Write and close errors are reported; a failed disk write can leave a partial new file.

```bash
./build/badbob-camera --model detector.onnx --labels labels.txt --image frame.png --output result.png
```

Open a camera only through the explicit camera option. Camera 0 is the first backend device, not a promise about a particular physical camera. Press Q or Escape to stop. The close button also stops capture when the backend supports a window-status property. For backends without one, a console message explains that you must press Q or Escape while the window is open.

```bash
./build/badbob-camera --model detector.onnx --labels labels.txt --camera 0
```

On macOS the executable embeds an NSCameraUsageDescription. The OS may ask permission for the terminal/host process; check System Settings → Privacy & Security → Camera if access fails. This source example is not a signed/notarized distributable app. Windows/Linux backends may differ; verify permission and capture behavior on your target platform.

## Structure and SOLID

`detection.hpp`/`detection.cpp` own geometry, output decoding and NMS without OpenCV. `Detector` and `FrameSource` are narrow interfaces; the worker can use real adapters or test doubles. `OpenCVDetector` owns its network. `Runner` owns a single worker and a bounded latest-result slot. `main.cpp` owns options, explicit camera selection and main-thread presentation. This is single responsibility and dependency inversion applied to concrete boundaries, without a generic plugin framework. Public interfaces use concrete types. Functions validate at their boundary and delegate focused work; early returns keep the main flow flat. Logical steps are separated by whitespace, and the included .clang-format keeps formatting consistent.

A completed result contains both its image and detections. The UI never combines boxes from an old frame with a new preview. Capture and inference run sequentially on one worker; there is no thread per frame and no unbounded input queue. A slow UI replaces pending completed results. A backend itself may buffer camera frames: this sample bounds its own queue, not the device driver's buffers.

## Keep in mind: symptom → cause → remedy

**Wrong boxes or model load failure:** input normalization, tensor layout or label order differs. Check the exact contract before changing geometry. Undo the actual rounded resize/padding; clip floating boxes before integer drawing.

**UI freezes or memory grows:** synchronous processing or queued frames share the UI path. Keep HighGUI events on the main thread and capture/inference on the worker. Publish only one complete owned result; don't append every frame to a growing collection.

**Stopping takes time:** an OpenCV read, model initialization or forward call may still block. Runner requests stop, rejects further results and joins the worker; it never detaches live resources. Cancellation cannot interrupt those backend calls. Production applications needing bounded shutdown must choose a backend with appropriate timeouts or isolate capture in a process; adding a stop flag alone does not provide a timeout. Closing the UI may therefore wait for the active backend call.

## Verification

CTest also races eight output writers and checks window-property fallback without a GUI. It exercises actual rounding/clipping, decoder rejection, class-aware NMS, move-only latest-result replacement, paired results, initialization failures before camera access, and release of capture on worker teardown. Tests do not open a physical camera.

An optional owned synthetic ONNX integration test verifies a real CPU forward pass and command-line failures. It needs Python with `onnx==1.19.0` (test tooling only):

```bash
python tests/integration.py ./build/badbob-camera /path/to/disposable-test-directory
```

Validated locally with Apple Clang 21, CMake 4.3.2 and an official OpenCV 4.14.0 source build on Apple Silicon. Geometry/slot tests additionally ran with AddressSanitizer and UndefinedBehaviorSanitizer. The sample does not claim real-camera acceptance, Windows/Linux runtime validation, every ONNX operator, or any performance result.

## Readability and contributions

Keep each method responsible for one clear task. Validate at boundaries and delegate focused work; prefer early returns and a flat main flow. Use concrete types, descriptive names and whitespace between logical steps. Apply the included formatter configuration, preserving the separation between methods and namespace/type closures. Changes must keep the source shown in the guide identical to the downloadable code.
