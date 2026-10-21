import assert from "node:assert/strict";
import test from "node:test";
import type { TestContext } from "node:test";
import { WorkerDetector } from "../src/worker-client.ts";

class Bitmap {
    width = 640;
    height = 640;
    closes = 0;
    close(): void {
        this.closes += 1;
    }
}

class FakeWorker {
    static instances: FakeWorker[] = [];
    static sendFailure: Error | undefined;
    messages: unknown[] = [];
    terminations = 0;
    listeners = new Map<string, (event: { data: unknown }) => void>();
    constructor() {
        FakeWorker.instances.push(this);
    }
    addEventListener(name: string, listener: (event: { data: unknown }) => void): void {
        this.listeners.set(name, listener);
    }
    postMessage(message: unknown): void {
        if (FakeWorker.sendFailure) {
            throw FakeWorker.sendFailure;
        }

        this.messages.push(message);
    }
    terminate(): void {
        this.terminations += 1;
    }
    emit(data: unknown): void {
        this.listeners.get("message")?.({ data });
    }
    get generation(): number {
        const message = this.messages[0];
        assert.ok(typeof message === "object" && message !== null && "generation" in message);
        assert.equal(typeof message.generation, "number");
        return Number(message.generation);
    }
}

function install(context: TestContext): void {
    for (const [name, value] of [
        ["Worker", FakeWorker],
        ["ImageBitmap", Bitmap],
    ] as const) {
        const previous = Object.getOwnPropertyDescriptor(globalThis, name);
        Object.defineProperty(globalThis, name, { value, configurable: true });
        context.after(() => {
            if (previous) {
                Object.defineProperty(globalThis, name, previous);
                return;
            }
            Reflect.deleteProperty(globalThis, name);
        });
    }
    FakeWorker.instances = [];
    FakeWorker.sendFailure = undefined;
}

function image(): ImageBitmap {
    // Minimal external browser object at the test I/O boundary; no camera or real bitmap is created.
    return new Bitmap() as unknown as ImageBitmap;
}

test("client matches request ids, closes late images on stop and waits for worker disposal", async (context) => {
    install(context);
    const detector = new WorkerDetector(new ArrayBuffer(1), "cat");
    const worker = FakeWorker.instances[0]!;
    worker.emit({ kind: "ready", generation: worker.generation });
    await detector.ready;
    const first = detector.infer(image());
    const rejected = assert.rejects(first, /stopped/);
    const stopping = detector.dispose();
    const late = new Bitmap();
    worker.emit({
        kind: "result",
        generation: worker.generation,
        id: 1,
        frame: late,
        detections: [],
    });
    assert.equal(late.closes, 1);
    assert.equal(worker.terminations, 0);
    worker.emit({ kind: "disposed", generation: worker.generation });
    await Promise.all([stopping, rejected]);
    assert.equal(worker.terminations, 1);
});

test("stale model generations cannot resolve frames or close the active worker", async (context) => {
    install(context);
    const detector = new WorkerDetector(new ArrayBuffer(1), "cat");
    const worker = FakeWorker.instances[0]!;
    worker.emit({ kind: "ready", generation: worker.generation });
    await detector.ready;
    const pending = detector.infer(image());
    const stale = new Bitmap();
    worker.emit({
        kind: "result",
        generation: worker.generation + 1,
        id: 1,
        frame: stale,
        detections: [],
    });
    assert.equal(stale.closes, 1);
    worker.emit({ kind: "disposed", generation: worker.generation + 1 });
    assert.equal(worker.terminations, 0);
    const accepted = new Bitmap();
    worker.emit({
        kind: "result",
        generation: worker.generation,
        id: 1,
        frame: accepted,
        detections: [],
    });
    assert.equal((await pending).frame, accepted);
    const stopping = detector.dispose();
    worker.emit({ kind: "disposed", generation: worker.generation });
    await stopping;
});

test("startup transfer failure rejects readiness and terminates its worker", async (context) => {
    install(context);
    FakeWorker.sendFailure = new Error("transfer failed");
    let detector!: WorkerDetector;
    assert.doesNotThrow(() => {
        detector = new WorkerDetector(new ArrayBuffer(1), "cat");
    });
    await assert.rejects(detector.ready, /transfer failed/);
    assert.equal(FakeWorker.instances[0]?.terminations, 1);
    await detector.dispose();
});
