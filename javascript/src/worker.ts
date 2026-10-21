import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import moduleUrl from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";
import { InferenceEngine } from "./engine.ts";
import { OnnxDetector } from "./onnx-detector.ts";
import { isWorkerRequest } from "./protocol.ts";
import type { WorkerResponse } from "./protocol.ts";

const wasm = new URL(wasmUrl, self.location.href);
const mjs = new URL(moduleUrl, self.location.href);

if (wasm.origin !== self.location.origin || mjs.origin !== self.location.origin) {
    throw new Error("Runtime assets must be served from this app's origin.");
}

ort.env.wasm.wasmPaths = { wasm: wasm.href, mjs: mjs.href };
let engine: InferenceEngine<ImageBitmap> | undefined;

async function initializeDetector(model: ArrayBuffer, labels: string): Promise<OnnxDetector> {
    if (typeof OffscreenCanvas === "undefined" || !new OffscreenCanvas(1, 1).getContext("2d")) {
        throw new Error(
            "This browser needs OffscreenCanvas 2D in workers for image preprocessing.",
        );
    }

    return OnnxDetector.create(model, labels);
}

function publish(message: WorkerResponse): void {
    const transfers: Transferable[] = message.kind === "result" ? [message.frame] : [];
    self.postMessage(message, { transfer: transfers });
}

self.addEventListener("message", (event: MessageEvent<unknown>) => {
    if (!isWorkerRequest(event.data)) {
        return;
    }

    const request = event.data;

    if (request.kind === "initialize") {
        if (engine) {
            publish({
                kind: "error",
                generation: request.generation,
                id: null,
                message: "Replace the worker when replacing a model.",
            });
            return;
        }

        engine = new InferenceEngine(request.generation, initializeDetector, publish);
        void engine.initialize(request.model, request.labels);
        return;
    }

    if (request.kind === "stop") {
        void engine?.shutdown();
        return;
    }

    if (!engine) {
        request.frame.close();
        publish({
            kind: "error",
            generation: request.generation,
            id: request.id,
            message: "Load a model first.",
        });
        return;
    }

    void engine.infer(request.generation, request.id, request.frame);
});
