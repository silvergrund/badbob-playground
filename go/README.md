# BadBob Playground — Go

MIT-licensed example code. Use a trusted local ONNX detector with an image or an explicitly chosen camera. No model weights, tracking, recording, identity recognition or network upload are included. Third-party libraries and models retain their own licenses.

## Requirements and setup

Go 1.27+, a C/C++ compiler with cgo enabled, pkg-config and OpenCV **4.x** with core, dnn, imgproc, imgcodecs, videoio and highgui. `go.mod` pins GoCV `v0.43.0`; `go.sum` verifies it. GoCV's [official platform instructions](https://gocv.io/getting-started/) document its OpenCV 4.13 baseline. This package was actually built/tested against the official OpenCV 4.14.0 sources. OpenCV 5 is not this example's target.

The build uses GoCV's selective module tags so it needs these six modules, without contrib. Keep the tags when running tests. A standard installation exposing `opencv4.pc` works through pkg-config:

```bash
./build.sh ./build/badbob-camera
go test -race -tags 'gocv_specific_modules,gocv_dnn,gocv_imgproc,gocv_imgcodecs,gocv_videoio' ./...
./format.sh
```

`build.sh` builds `./cmd/badbob-camera` and embeds `Info.plist` on macOS to provide the camera usage description. It uses the standard external linker, without changing cgo's flag-validation rules. A temporary plist copy beside the output forces relinking after metadata edits and is removed when the build finishes. Checkout and output paths containing spaces are supported. For Windows, use a compatible C++ compiler, GoCV's documented custom environment/DLL setup and build with the same module tags; the POSIX helper is intended for macOS/Linux shells. Those other runtime platforms have not been validated here.

Keep local caches, temporary files and output on a volume of your choice by setting these before building (create the directories first):

```bash
export GOCACHE=/path/on/external/build/go/cache
export GOMODCACHE=/path/on/external/build/go/mod
export TMPDIR=/path/on/external/build/go/tmp
./build.sh /path/on/external/build/go/badbob-camera
```

For a custom OpenCV build without pkg-config, use GoCV's documented `customenv` tag, headers/library flags and runtime library lookup. For example, on macOS/Linux:

```bash
export CUSTOM_OPENCV=1
export CGO_CPPFLAGS="-I/path/to/opencv/include/opencv4"
export CGO_LDFLAGS="-L/path/to/opencv/lib -lopencv_core -lopencv_dnn -lopencv_imgproc -lopencv_imgcodecs -lopencv_videoio -lopencv_highgui -Wl,-rpath,/path/to/opencv/lib"
./build.sh /path/on/external/build/go/badbob-camera
go test -race -tags 'customenv,gocv_specific_modules,gocv_dnn,gocv_imgproc,gocv_imgcodecs,gocv_videoio' ./...
```

`GO` and `GOFMT` can select an SDK by absolute path. There are no global installation steps in this package. `format.sh` recursively formats `cmd` and `internal` with gofmt, then renders its tab stops as four spaces to follow the reference-source convention; `.editorconfig` and `.clang-format` describe the checked-in layout. Use clang-format for `internal/opencv/window_native.cpp`/`.h`.

## Exact model contract

Provide your own trusted, licensed `.onnx` detector and UTF-8 `labels.txt`. Each distinct nonempty line is one class in the exact output order. Blank separator lines, control characters and duplicate names are rejected; at most 1024 classes, 120 UTF-8 bytes per name. OpenCV's Hershey renderer is limited for non-ASCII labels; production localization needs a Unicode renderer.

- One RGB float32 NCHW input `[1,3,640,640]`.
- Aspect-preserving rounded resize, centered 114 padding and division by 255. No crop, mean subtraction or mirror.
- Exactly one float32 output `[1,4+C,N]`, with `C` matching the labels and `N` between 1 and 100000. Channels 0–3 are center x/y/width/height in input pixels. Remaining channels are probabilities in [0,1]. No objectness, logits, embedded NMS or `[1,N,6]` output.
- Finite geometry and nonnegative sizes; inverse letterbox uses the actual rounded dimensions and clips to the original image. Confidence 0.25, class-aware IoU 0.45, stable score ordering, best 3000 candidates for NMS and at most 300 returned detections.

The extension is not a compatibility guarantee. Core ML, classifiers, segmentation and different ONNX layouts need another adapter. `opencv.LoadDetector` runs a real dry forward before the camera factory can run. OpenCV reports unsupported inputs/operators; the adapter checks output layout and values. NMS bounds postprocessing, not arbitrary graph memory/runtime. Only load trusted local models.

## Run an image first

This mode opens no camera or window. Output must be a new `.png` file. PNG encoding finishes before exclusive creation (`O_EXCL`), so concurrent writers cannot overwrite another output. Write/sync/close errors are reported; disk failure can leave a partial new file.

```bash
./build/badbob-camera --model detector.onnx --labels labels.txt --image frame.png --output result.png
```

Camera access only starts with `--camera`. Camera 0 means the backend's first device. Q/Escape stops capture. Window close is checked from creation, including model startup and the wait for the first frame, when the backend supports visibility reporting. Events and closure are handled before displaying a pending result. Unsupported visibility is explained in the console, where Q/Escape remains the stop method.

```bash
./build/badbob-camera --model detector.onnx --labels labels.txt --camera 0
```

`init` locks the initial main goroutine to the original OS thread; every HighGUI creation/display/event call stays there. macOS may associate camera permission with the terminal/host; check System Settings → Privacy & Security → Camera after denial. This source example is not a signed/notarized app. Verify camera/window behavior and permissions on your target platform separately.

## Source and responsibilities

One module uses the canonical path `github.com/silvergrund/badbob-playground/go`. Its packages follow the responsibilities that can grow independently:

```text
cmd/badbob-camera/       CLI validation, image/camera composition and presentation orchestration
internal/detection/     geometry, labels and validated detection types; no OpenCV dependency
internal/pipeline/      FrameSource/Detector consumer interfaces, owned results, Latest and Worker
internal/opencv/        ONNX/capture adapters, preprocessing, drawing, PNG output and HighGUI bridge
```

The command imports all three internal packages. Both `pipeline` and `opencv` import `detection`; neither imports the other. `pipeline` uses GoCV's image type while its acquisition and inference interfaces accept concrete adapters or test fakes. Go's `internal` boundary keeps these implementation packages within this module's source tree.

`detection.NewLetterbox`, `Unproject`, `Decode` and `ParseLabels` implement the model's geometry and label contract. `pipeline.StartWorker` owns initialization, sequential capture/inference and cleanup; `Latest` transfers paired image/prediction ownership. `opencv.LoadDetector`, `OpenCamera`, `ReadImage`, `Annotate`, `EncodePNG`, `WriteNewPNG` and `OpenWindow` implement the native and filesystem boundaries. The command owns a narrow `CameraView` consumer interface for presentation tests. These interfaces invert actual acquisition/inference dependencies and allow fake sources; they are not a generic plugin framework.

Pure geometry and label tests require only Go, with no OpenCV installation, native compiler or build tags:

```bash
CGO_ENABLED=0 go test ./internal/detection
```

GoCV 0.43's legacy DNN/capture wrappers report exceptions through process-global state. Calling its legacy HighGUI error wrappers concurrently would share that state. The small original `internal/opencv/window_native.cpp`/`.h` bridge returns HighGUI errors in each call instead. `internal/opencv/window.go` narrows the C status into typed Go errors/visibility; model/camera/global-error access stays exclusively on one worker. GoCV's drawing APIs already return errors per call. Do not add independent concurrent GoCV DNN/capture users without revisiting this boundary. The bridge contains no copied GoCV implementation and changes no dependency source.

One worker initializes the model, acquires a camera, captures and infers sequentially. It owns each image until it publishes that image and its predictions together. Publishing replaces and closes the one pending result; `Take` transfers ownership to the UI, which closes it after display. Stop clears/closes the slot, rejects/disposes late results and waits for the goroutine. Camera/model cleanup runs on the worker, including initialization/read/inference failures. Device/backend frame buffering is outside the sample's one-item queue.

**Wrong boxes/model errors → contract mismatch →** check RGB normalization, axis/label order and actual rounded resize dimensions before changing geometry.

**Old boxes/memory growth → unpaired/unbounded work →** keep predictions with the owned input image and replace one pending result, as this sample does.

**Slow shutdown → blocking OpenCV call →** stop cannot interrupt model loading, capture or forward. The worker is always joined; resources are never detached. Bounded shutdown requires backend timeouts or process isolation. Closing a window can still wait for an active backend call.

## Verification

The suite checks geometry/clipping, invalid layout/count/probability/finite contracts, stable class-aware bounded NMS, labels/UTF-8, exact RGB float32 NCHW preprocessing and 114 padding, strict explicit CLI modes, resource release on failure, model validation before acquisition, paired latest replacement/disposal, stop during inference, concurrent stop/publish/take and eight competing exclusive output writers. Window tests distinguish closed from unsupported status and simulate closure during blocked model startup, before any camera or first frame. The race detector covers Go memory, not OpenCV's internal native state.

Optional synthetic integration requires Python with `onnx==1.19.0` and NumPy (test tooling only). It creates an owned tiny ONNX model/image in a disposable directory and tests real CPU forward, output dimensions, wrong layout/labels, malformed models, invalid CLI and overwrite rejection. No hardware camera, GUI or permission prompt is used:

```bash
python integration.py ./build/badbob-camera /path/to/disposable-directory
```

Locally verified with Go 1.27.3, GoCV 0.43.0, Apple Clang and official OpenCV 4.14.0 on Apple Silicon. Physical camera acceptance/permissions, Windows/Linux runtime, arbitrary ONNX operators and performance remain unverified.
