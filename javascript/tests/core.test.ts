import assert from "node:assert/strict";
import test from "node:test";
import { decode, letterbox, parseLabels, rgbaToNchw } from "../src/core.ts";

function tensor(rows: number[][]): Float32Array {
    return Float32Array.from(rows.flat());
}

const transform = {
    original: { width: 800, height: 400 },
    resized: { width: 640, height: 320 },
    left: 0,
    top: 160,
    edge: 640,
};

test("labels preserve class order and reject blank, duplicate and excessive classes", () => {
    assert.deepEqual(parseLabels("cat\r\ndog\n"), ["cat", "dog"]);
    for (const text of ["", "cat\n\ndog", "cat\ncat", Array(1025).fill("x").join("\n")]) {
        assert.throws(() => parseLabels(text));
    }
});

test("letterbox rounds odd dimensions and rejects invalid image sizes", () => {
    assert.deepEqual(letterbox({ width: 801, height: 401 }), {
        original: { width: 801, height: 401 },
        resized: { width: 640, height: 320 },
        left: 0,
        top: 160,
        edge: 640,
    });
    for (const width of [0, -1, Infinity, 0.5, 40000]) {
        assert.throws(() => letterbox({ width, height: 10 }));
    }
});

test("letterbox preserves dimensions exposed by inherited bitmap getters", () => {
    class BitmapSize {
        get width(): number {
            return 320;
        }

        get height(): number {
            return 180;
        }
    }

    const transform = letterbox(new BitmapSize());
    assert.deepEqual(transform.original, { width: 320, height: 180 });
    const results = decode(tensor([[320], [320], [100], [100], [0.9]]), [1, 5, 1], 1, transform);
    const box = results[0]?.box;
    assert.ok(box);
    assert.ok(Math.abs(box.x - 135) < 0.000001);
    assert.ok(Math.abs(box.y - 65) < 0.000001);
    assert.ok(Math.abs(box.width - 50) < 0.000001);
    assert.ok(Math.abs(box.height - 50) < 0.000001);
});

test("RGBA converts to RGB planar float32 divided by 255", () => {
    const rgba = new Uint8ClampedArray(640 * 640 * 4).fill(114);
    rgba.set([255, 128, 0, 255]);
    const data = rgbaToNchw(rgba);
    assert.equal(data.length, 3 * 640 * 640);
    assert.equal(data[0], 1);
    assert.ok(Math.abs(data[640 * 640]! - 128 / 255) < 0.000001);
    assert.equal(data[2 * 640 * 640], 0);
    assert.ok(Math.abs(data[1]! - 114 / 255) < 0.000001);
    assert.throws(() => rgbaToNchw(new Uint8ClampedArray(4)));
});

test("inverse letterbox clips boxes and suppresses overlap only within a class", () => {
    const data = tensor([
        [320, 320, 320, 0],
        [320, 320, 320, 160],
        [320, 320, 320, 160],
        [160, 160, 160, 160],
        [0.9, 0.8, 0, 0.7],
        [0, 0, 0.85, 0],
    ]);
    const results = decode(data, [1, 6, 4], 2, transform);
    assert.equal(results.length, 3);
    assert.deepEqual(results[0]?.box, { x: 200, y: 100, width: 400, height: 200 });
    assert.equal(results[0]?.label, 0);
    assert.equal(results[1]?.label, 1);
    assert.deepEqual(results[2]?.box, { x: 0, y: 0, width: 100, height: 100 });
});

test("decoder rejects malformed layouts, all nonfinite geometry and invalid probabilities", () => {
    const valid = tensor([[320], [320], [100], [100], [0.9]]);
    for (const dims of [
        [1, 1, 5],
        [1, 6, 1],
        [2, 5, 1],
        [1, 5, 0],
        [1, 5, 100001],
    ]) {
        assert.throws(() => decode(valid, dims, 1, transform));
    }
    for (const [index, value] of [
        [0, NaN],
        [1, Infinity],
        [2, -1],
        [3, NaN],
        [4, 1.1],
        [4, -0.1],
        [4, NaN],
    ] as const) {
        const changed = valid.slice();
        changed[index] = value;
        assert.throws(() => decode(changed, [1, 5, 1], 1, transform));
    }
    assert.throws(() => decode(valid, [1, 5, 1], 0, transform));
    assert.throws(() => decode(valid, [1, 5, 1], 1, { ...transform, left: -1 }));
});

test("NMS bounds selected boxes and preserves candidate order on equal scores", () => {
    const count = 3100;
    const rows = Array.from({ length: 5 }, () => Array<number>(count).fill(0));
    for (let i = 0; i < count; i += 1) {
        rows[0]![i] = (i % 64) * 10 + 2;
        rows[1]![i] = Math.floor(i / 64) * 10 + 2;
        rows[2]![i] = 2;
        rows[3]![i] = 2;
        rows[4]![i] = 0.9;
    }
    const result = decode(tensor(rows), [1, 5, count], 1, letterbox({ width: 640, height: 640 }));
    assert.equal(result.length, 300);
    assert.equal(result[0]?.box.x, 1);
    assert.equal(result[1]?.box.x, 11);
});

test("NMS excludes candidates after the best 3000 even when earlier boxes overlap", () => {
    const count = 3001;
    const rows = [
        Array<number>(count).fill(100),
        Array<number>(count).fill(100),
        Array<number>(count).fill(20),
        Array<number>(count).fill(20),
        Array<number>(count).fill(0.9),
    ];
    rows[0]![3000] = 400;
    rows[4]![3000] = 0.8;
    const result = decode(tensor(rows), [1, 5, count], 1, letterbox({ width: 640, height: 640 }));
    assert.equal(result.length, 1);
    assert.equal(result[0]?.box.x, 90);
});
