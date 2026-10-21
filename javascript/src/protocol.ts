import type { EngineEvent } from "./engine.ts";

export type WorkerRequest =
    | { kind: "initialize"; generation: number; model: ArrayBuffer; labels: string }
    | { kind: "infer"; generation: number; id: number; frame: ImageBitmap }
    | { kind: "stop"; generation: number };

export type WorkerResponse = EngineEvent<ImageBitmap>;

function record(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null;
}

function identifier(value: unknown): value is number {
    return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

export function isWorkerRequest(value: unknown): value is WorkerRequest {
    if (!record(value) || !identifier(value.generation)) {
        return false;
    }

    if (value.kind === "initialize") {
        return value.model instanceof ArrayBuffer && typeof value.labels === "string";
    }

    if (value.kind === "infer") {
        return identifier(value.id) && value.frame instanceof ImageBitmap;
    }

    return value.kind === "stop";
}

export function isWorkerResponse(value: unknown): value is WorkerResponse {
    if (!record(value) || !identifier(value.generation)) {
        return false;
    }

    if (value.kind === "ready" || value.kind === "disposed") {
        return true;
    }

    if (value.kind === "error") {
        return (value.id === null || identifier(value.id)) && typeof value.message === "string";
    }

    if (
        value.kind !== "result" ||
        !identifier(value.id) ||
        !(value.frame instanceof ImageBitmap) ||
        !Array.isArray(value.detections) ||
        value.detections.length > 300
    ) {
        return false;
    }

    return value.detections.every(
        (item: unknown) =>
            record(item) &&
            record(item.box) &&
            identifier(item.label) &&
            typeof item.score === "number" &&
            Number.isFinite(item.score) &&
            item.score >= 0 &&
            item.score <= 1 &&
            [item.box.x, item.box.y, item.box.width, item.box.height].every(
                (coordinate) =>
                    typeof coordinate === "number" &&
                    Number.isFinite(coordinate) &&
                    coordinate >= 0,
            ),
    );
}
