import assert from "node:assert/strict";
import test from "node:test";
import type { TestContext } from "node:test";
import { CameraSource, ImageSource } from "../src/frame-source.ts";

class FakeVideo {
    muted = false;
    playsInline = false;
    srcObject: unknown = null;
    videoWidth = 640;
    videoHeight = 480;
    plays = 0;
    pauses = 0;
    reloads = 0;
    playFailure: Error | undefined;
    async play(): Promise<void> {
        this.plays += 1;
        if (this.playFailure) {
            throw this.playFailure;
        }
    }
    pause(): void {
        this.pauses += 1;
    }
    removeAttribute(_name: string): void {}
    load(): void {
        this.reloads += 1;
    }
}

class FakeBitmap {
    width = 640;
    height = 480;
    closes = 0;
    close(): void {
        this.closes += 1;
    }
}

function replaceGlobal(context: TestContext, name: string, value: unknown): void {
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

function platform(context: TestContext, getStream?: () => Promise<unknown>) {
    const video = new FakeVideo();
    const tracks = [
        {
            stops: 0,
            readyState: "live",
            stop() {
                this.stops += 1;
            },
        },
    ];
    const stream = { getTracks: () => tracks, getVideoTracks: () => tracks };
    const bitmap = new FakeBitmap();
    const calls = { captures: 0, requests: 0 };
    replaceGlobal(context, "navigator", {
        mediaDevices: {
            getUserMedia: async () => {
                calls.requests += 1;
                return getStream ? getStream() : stream;
            },
        },
    });
    replaceGlobal(context, "document", { createElement: () => video });
    replaceGlobal(context, "createImageBitmap", async () => {
        calls.captures += 1;
        return bitmap;
    });
    return { video, tracks, stream, bitmap, calls };
}

test("camera opens only on explicit open and stop releases every track exactly once", async (context) => {
    const io = platform(context);
    assert.equal(io.calls.requests, 0);
    const source = await CameraSource.open(new AbortController().signal);
    assert.equal(io.calls.requests, 1);
    assert.equal(await source.next(), io.bitmap);
    source.stop();
    source.stop();
    assert.equal(io.tracks[0]?.stops, 1);
    assert.equal(io.video.srcObject, null);
    assert.equal(io.video.pauses, 1);
    assert.equal(await source.next(), null);
});

test("camera denial is reported without capture or video playback", async (context) => {
    const io = platform(context, async () => {
        throw new Error("permission denied");
    });
    await assert.rejects(
        () => CameraSource.open(new AbortController().signal),
        /permission denied/,
    );
    assert.equal(io.video.plays, 0);
    assert.equal(io.calls.captures, 0);
});

test("a permission request that resolves after stop immediately releases the arriving stream", async (context) => {
    let arrive!: (stream: unknown) => void;
    const pending = new Promise<unknown>((resolve) => {
        arrive = resolve;
    });
    const io = platform(context, async () => pending);
    const stop = new AbortController();
    const opening = CameraSource.open(stop.signal);
    stop.abort();
    arrive(io.stream);
    await assert.rejects(() => opening, /stopped/);
    assert.equal(io.tracks[0]?.stops, 1);
    assert.equal(io.video.plays, 0);
});

test("playback failure and interrupted video tracks release or reject without capturing", async (context) => {
    const io = platform(context);
    io.video.playFailure = new Error("video unavailable");
    await assert.rejects(() => CameraSource.open(new AbortController().signal), /unavailable/);
    assert.equal(io.tracks[0]?.stops, 1);
    io.video.playFailure = undefined;
    const source = await CameraSource.open(new AbortController().signal);
    io.tracks[0]!.readyState = "ended";
    await assert.rejects(() => source.next(), /ended/);
    assert.equal(io.calls.captures, 0);
    source.stop();
});

test("offline image ownership transfers once and unused or invalid bitmaps close", async (context) => {
    const io = platform(context);
    const file = new File(["owned fixture"], "fixture.png", { type: "image/png" });
    const source = await ImageSource.open(file);
    assert.equal(await source.next(), io.bitmap);
    assert.equal(await source.next(), null);
    source.stop();
    assert.equal(io.bitmap.closes, 0);
    const unused = await ImageSource.open(file);
    unused.stop();
    assert.equal(io.bitmap.closes, 1);
    io.bitmap.width = 0;
    await assert.rejects(() => ImageSource.open(file));
    assert.equal(io.bitmap.closes, 2);
    assert.equal(io.calls.requests, 0);
});
