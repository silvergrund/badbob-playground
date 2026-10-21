import assert from "node:assert/strict";
import test from "node:test";
import { InferenceEngine } from "../src/engine.ts";
import type { EngineEvent } from "../src/engine.ts";
import type { Detection, Detector, OwnedImage } from "../src/types.ts";

class Frame implements OwnedImage {
    width = 640;
    height = 640;
    closes = 0;
    close(): void {
        this.closes += 1;
    }
}

function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void } {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>((done) => {
        resolve = done;
    });
    return { promise, resolve };
}

class SlowDetector implements Detector<Frame> {
    pending = deferred<Detection[]>();
    calls = 0;
    releases = 0;
    async detect(_frame: Frame): Promise<Detection[]> {
        this.calls += 1;
        return this.pending.promise;
    }
    async dispose(): Promise<void> {
        this.releases += 1;
    }
}

test("worker sends the same owned frame with predictions and rejects a second pending frame", async () => {
    const events: EngineEvent<Frame>[] = [];
    const detector = new SlowDetector();
    const engine = new InferenceEngine(
        7,
        async () => detector,
        (event) => events.push(event),
    );
    await engine.initialize(new ArrayBuffer(1), "cat");
    assert.equal(events[0]?.kind, "ready");
    const frame = new Frame();
    const running = engine.infer(7, 12, frame);
    const extra = new Frame();
    await engine.infer(7, 13, extra);
    assert.equal(extra.closes, 1);
    assert.equal(detector.calls, 1);
    const predictions: Detection[] = [
        { box: { x: 1, y: 2, width: 3, height: 4 }, label: 0, score: 0.8 },
    ];
    detector.pending.resolve(predictions);
    await running;
    const result = events.find((event) => event.kind === "result");
    assert.equal(result?.frame, frame);
    assert.equal(result?.id, 12);
    assert.deepEqual(result?.detections, predictions);
    assert.equal(frame.closes, 0);
    await engine.shutdown();
    assert.equal(detector.releases, 1);
});

test("stop during inference drops the stale result, closes its bitmap and releases once", async () => {
    const events: EngineEvent<Frame>[] = [];
    const detector = new SlowDetector();
    const engine = new InferenceEngine(
        3,
        async () => detector,
        (event) => events.push(event),
    );
    await engine.initialize(new ArrayBuffer(1), "cat");
    const frame = new Frame();
    const running = engine.infer(3, 1, frame);
    const shutdown = engine.shutdown();
    assert.equal(detector.releases, 0);
    detector.pending.resolve([]);
    await Promise.all([running, shutdown, engine.shutdown()]);
    assert.equal(events.filter((event) => event.kind === "result").length, 0);
    assert.equal(frame.closes, 1);
    assert.equal(detector.releases, 1);
    assert.equal(events.filter((event) => event.kind === "disposed").length, 1);
});

test("stop during model initialization never publishes ready and releases the arriving session", async () => {
    const events: EngineEvent<Frame>[] = [];
    const detector = new SlowDetector();
    const arriving = deferred<Detector<Frame>>();
    const engine = new InferenceEngine(
        4,
        async () => arriving.promise,
        (event) => events.push(event),
    );
    const loading = engine.initialize(new ArrayBuffer(1), "cat");
    const closing = engine.shutdown();
    arriving.resolve(detector);
    await Promise.all([loading, closing]);
    assert.equal(detector.releases, 1);
    assert.deepEqual(
        events.map((event) => event.kind),
        ["disposed"],
    );
});

test("wrong generation never enters inference and failed inference closes its bitmap", async () => {
    const events: EngineEvent<Frame>[] = [];
    let calls = 0;
    let releases = 0;
    const engine = new InferenceEngine<Frame>(
        6,
        async () => ({
            async detect() {
                calls += 1;
                throw new Error("backend interrupted");
            },
            async dispose() {
                releases += 1;
            },
        }),
        (event) => events.push(event),
    );
    await engine.initialize(new ArrayBuffer(1), "cat");
    const stale = new Frame();
    await engine.infer(5, 1, stale);
    assert.equal(calls, 0);
    assert.equal(stale.closes, 1);
    const broken = new Frame();
    await engine.infer(6, 2, broken);
    assert.equal(broken.closes, 1);
    assert.ok(events.some((event) => event.kind === "error" && event.id === 2));
    await engine.shutdown();
    assert.equal(releases, 1);
});

test("model initialization failure is visible and shutdown still completes", async () => {
    const events: EngineEvent<Frame>[] = [];
    const engine = new InferenceEngine<Frame>(
        8,
        async () => {
            throw new Error("bad model");
        },
        (event) => events.push(event),
    );
    await engine.initialize(new ArrayBuffer(1), "cat");
    assert.ok(events.some((event) => event.kind === "error" && event.id === null));
    await engine.shutdown();
    assert.equal(events.at(-1)?.kind, "disposed");
});
