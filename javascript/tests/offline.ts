import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { letterbox } from "../src/core.ts";
import { OnnxDetector } from "../src/onnx-detector.ts";

class FixtureImageSize {
    get width(): number {
        return 320;
    }

    get height(): number {
        return 180;
    }
}

const fixtureTransform = letterbox(new FixtureImageSize());

const [modelPath, labelsPath] = process.argv.slice(2);

if (!modelPath || !labelsPath) {
    throw new Error(
        "Usage: npm run test:offline -- /path/to/owned-synthetic.onnx /path/to/labels.txt",
    );
}

const bytes = await readFile(modelPath);
const labels = await readFile(labelsPath, "utf8");
const model = Uint8Array.from(bytes).buffer;
const detector = await OnnxDetector.create(model, labels);

try {
    const input = new Float32Array(3 * 640 * 640).fill(114 / 255);
    for (const value of [NaN, Infinity, -0.1, 1.1]) {
        const malformed = input.slice();
        malformed[0] = value;
        await assert.rejects(() => detector.predict(malformed, fixtureTransform));
    }

    const results = await detector.predict(input, fixtureTransform);
    assert.equal(results.length, 1);
    const box = results[0]!.box;
    assert.ok(Math.abs(box.x - 135) < 0.000001);
    assert.ok(Math.abs(box.y - 65) < 0.000001);
    assert.ok(Math.abs(box.width - 50) < 0.000001);
    assert.ok(Math.abs(box.height - 50) < 0.000001);
    assert.equal(results[0]?.label, 0);
    assert.ok(Math.abs(results[0]!.score - 0.9) < 0.000001);
    console.log(
        "PASS: real ONNX Runtime Web WASM synthetic forward + strict decode, 1 decoded box in 320×180 image coordinates.",
    );
} finally {
    await detector.dispose();
    await detector.dispose();
}

await assert.rejects(() =>
    detector.predict(new Float32Array(3 * 640 * 640), letterbox({ width: 640, height: 640 })),
);
await assert.rejects(() => OnnxDetector.create(model, "one\ntwo\n"));
await assert.rejects(() => OnnxDetector.create(new ArrayBuffer(1), "fixture\n"));
console.log(
    "PASS: disposed-session reuse, wrong label count and invalid ONNX rejected without camera access.",
);
