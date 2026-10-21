import type { PairedResult } from "./worker-client.ts";

export function renderResult(
    canvas: HTMLCanvasElement,
    result: PairedResult,
    labels: readonly string[],
): void {
    const { frame, detections } = result;
    canvas.width = frame.width;
    canvas.height = frame.height;
    const context = canvas.getContext("2d");

    if (!context) {
        throw new Error("Canvas 2D is unavailable in this browser.");
    }

    context.drawImage(frame, 0, 0);
    const scale = Math.max(1, frame.width / 900);
    context.lineWidth = 2 * scale;
    context.font = `${16 * scale}px system-ui`;
    context.textBaseline = "top";

    for (const detection of detections) {
        const { x, y, width, height } = detection.box;
        const label = labels[detection.label];

        if (label === undefined) {
            throw new Error("Detection label does not match the loaded label list.");
        }

        const text = `${label} ${(detection.score * 100).toFixed(0)}%`;
        const textWidth = context.measureText(text).width + 8 * scale;
        const textY = Math.max(0, y - 24 * scale);
        context.strokeStyle = "#62dfcc";
        context.strokeRect(x, y, width, height);
        context.fillStyle = "#0b2530";
        context.fillRect(x, textY, Math.min(textWidth, frame.width - x), 24 * scale);
        context.fillStyle = "#ffffff";
        context.fillText(
            text,
            x + 4 * scale,
            textY + 3 * scale,
            Math.max(1, frame.width - x - 4 * scale),
        );
    }
}
