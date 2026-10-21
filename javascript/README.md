# BadBob Playground — JavaScript / TypeScript

Original MIT source for a local browser object detector. TypeScript gives the JavaScript track concrete, checked boundaries. Vite builds the application; ONNX Runtime Web runs inference in a dedicated worker. No model weights, dependency binaries, recording, tracking or upload service are included. This is a source application, not a signed app or a hosted live demo.

## Install and run the source

Use Node.js 22.12+ and npm. The checked-in lockfile pins all transitive packages. Direct versions: ONNX Runtime Web 1.30.0, Vite 8.3.4, TypeScript 7.0.2, tsx 4.23.15 and Prettier 3.9.10.

```bash
npm ci
npm test
npm run check
npm run build
npm run preview -- --port 4176
```

Open the local URL printed by Vite. `npm run dev` starts the source development server. Production output is `dist/`; preview serves that built output. Do not open `index.html` through `file://`: workers and WebAssembly assets need an HTTP origin. Camera access requires HTTPS or localhost.

`BADBOB_BUILD_DIR=/absolute/path/to/artifacts npm run build` places production output and Vite's cache below that directory; pass the same variable to `npm run preview`. On Johan's machine, use `/Volumes/DiceScoreDev/BuildArtifacts/BadBobPlaygroundLanguages/javascript` and keep npm's cache/dependencies on that external volume. Neither dependencies nor build output belong in a source archive.

A current browser must support module workers, ImageBitmap transfer, worker OffscreenCanvas 2D and WebAssembly SIMD. The sample deliberately uses one WASM thread, so it does not require cross-origin isolation or SharedArrayBuffer. No WebGPU or WebNN path is claimed.

## Try an offline image first

1. Choose your trusted local `.onnx` model and its UTF-8 labels file.
2. Click **Load model and labels**. A dry inference validates model metadata, output shape and values before camera access is possible.
3. Choose a local PNG/JPEG/other browser-decodable image, then click **Run offline image**.
4. Read the status and inspect the annotated Canvas. The image and predictions belong to the same completed frame.
5. Click **Stop and release** to close the worker/session and clear the Canvas. Reload the model before starting again.

File selection alone does not open the camera. Only **Start camera** requests video permission; no audio is requested. Stop closes every media track immediately. A camera request already waiting on the browser permission UI cannot be canceled by JavaScript; if it resolves after Stop, the arriving stream is stopped before playback. Camera denial, failed video playback and interrupted tracks are reported as errors with cleanup.

Model, labels, images and frames stay in this browser. Model bytes enter the worker through a transferred ArrayBuffer, not a URL or network request. Vite copies the matching runtime `.mjs` and `.wasm` into the built application's assets. The worker rejects runtime asset URLs from a different origin. There is no CDN fallback, third-party model upload, fetch-by-model-URL or dependency on the BadBob website. Your browser must first load the application/runtime assets from its own origin; this is not an installable/offline-cached PWA.

The app does not write image files. Canvas results are temporary, so it cannot overwrite an existing local output image. The browser's normal permission and file selection controls remain in charge.

## Exact model contract

Supply one distinct nonempty label per line, in the model's **exact class order**. Blank separators and duplicate labels are rejected; one trailing newline and UTF-8 BOM are accepted. There must be 1–1024 classes. Model class count is checked; semantic label order cannot be inferred from an unlabeled ONNX graph and remains your responsibility.

- Exactly one static float32 RGB NCHW input `[1,3,640,640]`.
- Aspect-preserving letterbox: rounded resize dimensions, centered integer padding **114**, then RGB planes divided by **255**. No mean subtraction, crop or mirror. Canvas composites transparent source pixels over the padding color.
- Exactly one float32 output `[1,4+C,N]`. `C` must equal the label count; `N` must be 1–100000. A symbolic metadata dimension for `N` is accepted only when the actual dry-run and subsequent outputs satisfy those bounds.
- First four channels are center x, center y, width and height in **input pixels**. Remaining channels are class probabilities in `[0,1]`. All coordinates/probabilities must be finite; width and height must be nonnegative. Every candidate is validated, including candidates below confidence threshold.
- No objectness channel, logits, embedded NMS, end-to-end `[1,N,6]`, segmentation or Core ML. An `.onnx` extension does not establish compatibility.
- Confidence threshold 0.25 and class-aware IoU threshold 0.45. Stable score sorting preserves model order for ties. NMS considers the best 3000 candidates and returns at most 300 boxes.
- Inverse letterbox uses the actual rounded resize and padding, then clips to the original image bounds before rendering.

Models must be at most 512 MiB and labels at most 1 MiB. Images are limited to 16384 pixels per side and 64 MP after browser decoding. This limits the sample's own work; it does not bound an arbitrary model's runtime/memory or a browser decoder's peak allocation. Use trusted, licensed models. Browser interpolation can differ slightly from OpenCV interpolation; preprocessing conventions and geometry are shared, not a promise of bitwise identical pixels across runtimes.

## Structure and responsibilities

```text
javascript-live-camera/
├── index.html                    local file controls, explicit camera action
├── package.json / package-lock.json
├── tsconfig.json / vite.config.ts
├── .prettierrc.json               four-space formatter
├── public/notices/               matching ONNX Runtime legal notices
├── src/
│   ├── types.ts                  concrete geometry and Detector boundary
│   ├── core.ts                   label/input geometry validation, RGB planes, decode/NMS
│   ├── onnx-detector.ts           ONNX session ownership, dry inference, worker preprocessing
│   ├── engine.ts                 one in-flight operation, paired results, release lifecycle
│   ├── protocol.ts               discriminated requests and runtime narrowing
│   ├── worker.ts                 same-origin runtime setup and message dispatch
│   ├── worker-client.ts          transferred frame ownership and generation/id rejection
│   ├── frame-source.ts           FrameSource, ImageSource and CameraSource
│   ├── render.ts                 Canvas annotations for a complete paired result
│   ├── main.ts                   file selection, explicit startup, UI orchestration
│   └── style.css
├── tests/
│   ├── core.test.ts              malformed tensors, exact geometry and bounded class-aware NMS
│   ├── model.test.ts             static input/output metadata contracts
│   ├── engine.test.ts            slow detector, stop/init races, paired ownership
│   ├── client.test.ts            worker boundary and stale generations
│   ├── source.test.ts            camera denial/interruption and resource ownership
│   └── offline.ts                optional real WASM synthetic-model integration
└── LICENSE
```

`FrameSource.next()` supplies one owned ImageBitmap; `stop()` releases acquisition resources. `Detector.detect()` transforms one image into typed detections; `dispose()` releases its session. `OnnxDetector.create()` validates metadata and performs a dry forward pass. `OnnxDetector.predict()` checks normalized tensor input, runs the session and disposes input/output tensors. Pure `letterbox()`, `rgbaToNchw()` and `decode()` have no browser dependency.

`InferenceEngine` depends on the small Detector boundary and a publish callback, so lifecycle tests can inject a slow or failing detector without a camera or ONNX. Each unit has one responsibility: acquisition, inference, geometry, presentation or orchestration. Concrete TypeScript interfaces enforce these useful SOLID boundaries; there is no general plugin framework.

`CameraApp.processFrames()` awaits capture, one inference and presentation in order. It does not capture another frame while inference is busy. The worker client and engine also reject a second pending inference. A result transfers the **same** ImageBitmap back with its detections. Rendering closes that bitmap in `finally`. No unbounded frame/result queue or raw live preview is layered under stale annotations. A camera/browser may buffer frames internally; this sample bounds its own work only.

Stop/model replacement invalidate the UI epoch and worker generation, reject pending requests and close late bitmaps. Old workers finish before a replacement worker starts. Stop requests cooperative `session.release()` once the current initialization/inference completes. WASM cannot process a stop message during a synchronous runtime call; after five seconds the client terminates the worker, destroying its context rather than claiming the active call was cooperatively canceled. Page exit stops tracks and requests worker cleanup; the browser ultimately tears down the document and worker.

## Troubleshooting: symptom → cause → remedy

**Model rejected or boxes look wrong:** the preprocessing/output contract or labels differ. Check RGB order, 640-square letterbox, `/255`, pixel-space center XYWH and `[1,4+C,N]`; do not tune geometry to hide an incompatible export. Labels must follow the model's class order.

**Worker/WASM fails to load:** static runtime assets are absent, mismatched, blocked or served with the wrong type. Build and serve the entire `dist/` folder, including its `.mjs`, `.wasm` and notices. Use the pinned runtime JS/binary pair and a current browser; check the local server's network/console errors. Vite preview is the reference local server.

**Camera unavailable or denied:** the page is not a secure context, the browser lacks the required APIs, permission was refused, or the device ended. Try the offline image path, check HTTPS/localhost and browser/system camera permission, then reload the model and explicitly start again. Tests simulate these conditions without opening a physical camera.

**UI appears slower than the camera:** annotations wait for the completed paired frame. Do not add an unbounded capture queue to hide inference latency. This reference makes no FPS or target-device performance claim.

**Stop takes a few seconds:** an active WASM call cannot be interrupted by a stop flag. Tracks close immediately, stale results are rejected and the worker is released cooperatively or terminated after the five-second limit. No new model starts until the previous worker is closed.

## Verification

```bash
npm test
npm run check
npm run format:check
npm run build
```

The unit/boundary tests exercise real production decoder/lifecycle/source code. Browser I/O doubles stand in for Worker, ImageBitmap, media permission and video playback. These tests do not prove a physical camera, actual device permission UI, browser bitmap transfer or every target browser.

The optional integration test expects an **owned synthetic fixture**, not your trained model. The fixture has input `[1,3,640,640]` and constant output `[1,5,1]` containing `[320,320,100,100,0.9]`, with one label. It verifies a real ONNX Runtime Web WASM CPU forward, normalized-input rejection, exact inverse letterbox within floating tolerance, disposed-session rejection, wrong class count and invalid model failure. No camera APIs are imported by that test.

```bash
npm run test:offline -- /path/to/owned-synthetic.onnx /path/to/labels.txt
```

Locally verified with Node 26.4.0/npm 11.18.0 on Apple Silicon. The separate browser acceptance procedure is: serve the production build, load that fixture plus a 320×180 image, run the offline action and expect one box at `(135,65,50,50)` and status `Offline image: 1 detections. 320×180.`. Then Stop must clear the Canvas and disable input actions until model reload. Browser acceptance and physical-camera acceptance are separate from Node/WASM integration; no real-camera acceptance is claimed.

## Readability, licenses and official references

Use one clear responsibility per function, descriptive English names, concrete boundary types, early returns and a blank line between logical stages/methods. Run the included four-space Prettier configuration. Keep guide snippets identical to the source app.

Application source is MIT, copyright Johan Silvergrund. ONNX Runtime Web and its compiled runtime assets are Microsoft's third-party implementation, not original BadBob code. Matching upstream license/notices are retained in `public/notices/` and copied into builds; upstream headers remain under their own licenses. Vite/TypeScript/tsx/Prettier and transitive packages retain their own licenses. Trained models and label datasets require their own permissions and are not part of this source distribution.

APIs and packaging were checked against the primary documentation:

- [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html)
- [InferenceSession lifecycle and tensor metadata](https://onnxruntime.ai/docs/api/js/interfaces/InferenceSession.html)
- [WASM environment flags and explicit asset paths](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html)
- [Vite module workers and TypeScript checks](https://vite.dev/guide/features)
- [Vite static assets](https://vite.dev/guide/assets)
