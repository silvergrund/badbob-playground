# BadBob Playground · Swift live object detection

An intentionally small macOS app showing how to use your own Core ML object detector with a camera. This code is separate from the BadBob application and is licensed under MIT. No trained model or camera image is included.

## Requirements

- macOS 14 or later, a camera, and Xcode 16 or later with the Swift 6 toolchain.
- A Vision-compatible Core ML object detector: `.mlmodel`, `.mlpackage`, or `.mlmodelc`, with one image input and recognized-object outputs. A Create ML object detector exported by BadBob is the intended input. A classifier or segmentation checkpoint requires a different example.
- You grant camera permission only after choosing a model and pressing **Start camera**.

## Build and run

```sh
swift test
./build-app.sh
open ".build/BadBob Playground.app"
```

The script builds a local Release app and ad-hoc signs it. This is a source build, not a notarized distribution. `PLAYGROUND_BUILD_ROOT=/path/to/output ./build-app.sh` selects another build/output directory. The app never starts the camera automatically.

Choose your model, press **Start camera**, and try the confidence and mirror controls. An interrupted, disconnected or failed capture ends the run with a useful error; reconnect and press **Start camera** to restart. Closing the window stops capture. No frames, model files, labels, telemetry, or account information are uploaded.

## Read it in this order

1. `CameraController.swift`: main-actor UI state, explicit permission, cancellation and run identity.
2. `VisionDetector.swift`: model loading, image-input validation and Vision object observations.
3. `CameraService.swift`: capture actor with its own serial executor; one serial frame processor.
4. `OverlayGeometry.swift`: normalized Vision bounds to an aspect-fit, optionally mirrored viewport.
5. `CaptureSessionMonitor.swift`: session-filtered terminal notifications, observer cleanup and explicit restart.
6. `CameraWindow.swift`: render the processed image and its matching detections together.

The actor owns the capture session. No pixel buffer or mutable Vision request is sent into a Task or the UI. The delegate runs on the same serial queue as capture configuration. Late camera frames are discarded; the async stream keeps only the newest finished frame. The displayed image and boxes share one frame, so an older result is not drawn over a newer independent preview.

A run UUID prevents a cancelled task's cleanup from stopping a newer run. Cancellation is checked after permission and model preparation. Temporary model compilations and any security-scoped model access are retained for inference lifetime and released when the processor is torn down. The original model is never changed or deleted.

## Coordinates and performance

Vision reports normalized bounds with a bottom-left origin. The renderer uses a top-left origin, preserves aspect ratio and may mirror the view. The geometry helper handles all three together and clips boxes at the image boundary. Do not mix these coordinates with a separately cropped preview.

Core ML and Vision run off the main actor. The example favors a synchronized, understandable pipeline over a separate high-frame-rate camera preview. Rendering and inference performance depend on your model and Mac. Do not assume a fixed frame rate or that every model supports every compute device.

## Tests and validation

The Swift Testing tests cover aspect fit, origin conversion, mirroring, clipping, invalid geometry, denied permission, missing model, cancellation during permission, failure cleanup, session interruptions and observer isolation. Session tests post synthetic notifications without accessing a camera. Build with `swift test -Xswiftc -warnings-as-errors` to keep Swift 6 diagnostics visible.

These automated tests do not replace a real camera/model acceptance check on your target Mac. Check permission denial/retry, stop/restart, camera disconnection, a classifier chosen by mistake, an incompatible model and a known image/object. Always compare a few known predictions before relying on a new model.

## Further languages

Core ML, ONNX and training checkpoints are distinct runtime formats. This example does not convert Core ML to ONNX. Future Python, JavaScript, Rust and Go guides will identify their supported format, platform and preprocessing explicitly.

## Example scope

This learning example is for object and animal detection in a controlled setting. It does not include person identification, people surveillance, or behavioral analysis. Keep unrelated people and private information out of the camera view. A local camera app and an open source license do not determine whether a particular camera deployment is lawful.

## Readability and contributions

Keep each method responsible for one clear task. Validate at boundaries and delegate focused work; prefer early returns and a flat main flow. Use concrete types, descriptive names and whitespace between logical steps. Apply the included formatter configuration, preserving the separation between methods and namespace/type closures. Changes must keep the source shown in the guide identical to the downloadable code.
