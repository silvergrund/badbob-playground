import assert from "node:assert/strict";
import test from "node:test";
import type { InferenceSession } from "onnxruntime-web/wasm";
import { validateModelMetadata } from "../src/onnx-detector.ts";

const input: InferenceSession.ValueMetadata = {
    name: "image",
    isTensor: true,
    type: "float32",
    shape: [1, 3, 640, 640],
};
const output: InferenceSession.ValueMetadata = {
    name: "boxes",
    isTensor: true,
    type: "float32",
    shape: [1, 6, 100],
};

test("metadata rejects quantization, wrong label counts and extra input/output bindings", () => {
    validateModelMetadata([input], [output], 2);
    assert.throws(() => validateModelMetadata([input, input], [output], 2));
    assert.throws(() => validateModelMetadata([input], [output, output], 2));
    assert.throws(() => validateModelMetadata([{ ...input, type: "uint8" }], [output], 2));
    assert.throws(() =>
        validateModelMetadata([{ ...input, shape: [1, 640, 640, 3] }], [output], 2),
    );
    assert.throws(() => validateModelMetadata([input], [output], 1));
    assert.throws(() => validateModelMetadata([input], [{ ...output, type: "float16" }], 2));
});
