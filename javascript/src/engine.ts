import type { Detection, Detector, OwnedImage } from "./types.ts";

export type EngineEvent<Frame extends OwnedImage> =
    | { kind: "ready"; generation: number }
    | { kind: "result"; generation: number; id: number; frame: Frame; detections: Detection[] }
    | { kind: "error"; generation: number; id: number | null; message: string }
    | { kind: "disposed"; generation: number };

export type DetectorFactory<Frame extends OwnedImage> = (
    model: ArrayBuffer,
    labels: string,
) => Promise<Detector<Frame>>;

export class InferenceEngine<Frame extends OwnedImage> {
    private detector: Detector<Frame> | undefined;
    private busy = false;
    private stopping = false;
    private releasing = false;
    private readonly closed: Promise<void>;
    private resolveClosed!: () => void;

    constructor(
        private readonly generation: number,
        private readonly factory: DetectorFactory<Frame>,
        private readonly publish: (event: EngineEvent<Frame>) => void,
    ) {
        this.closed = new Promise((resolve) => {
            this.resolveClosed = resolve;
        });
    }

    async initialize(model: ArrayBuffer, labels: string): Promise<void> {
        if (this.busy || this.detector || this.stopping) {
            this.reportError(null, new Error("This worker already has a model or is stopping."));
            return;
        }

        this.busy = true;

        try {
            this.detector = await this.factory(model, labels);

            if (!this.stopping) {
                this.publish({ kind: "ready", generation: this.generation });
            }
        } catch (error: unknown) {
            this.reportError(null, error);
        } finally {
            this.busy = false;

            if (this.stopping) {
                await this.releaseDetector();
            }
        }
    }

    async infer(generation: number, id: number, frame: Frame): Promise<void> {
        if (generation !== this.generation || this.stopping || this.busy || !this.detector) {
            frame.close();
            this.reportError(
                id,
                new Error("Frame rejected: stale generation, busy worker or no model."),
            );
            return;
        }

        this.busy = true;

        try {
            const detections = await this.detector.detect(frame);

            if (this.stopping) {
                frame.close();
                return;
            }

            this.publish({ kind: "result", generation, id, frame, detections });
        } catch (error: unknown) {
            frame.close();
            this.reportError(id, error);
        } finally {
            this.busy = false;

            if (this.stopping) {
                await this.releaseDetector();
            }
        }
    }

    async shutdown(): Promise<void> {
        this.stopping = true;

        if (!this.busy) {
            await this.releaseDetector();
        }

        await this.closed;
    }

    private async releaseDetector(): Promise<void> {
        if (this.releasing) {
            return;
        }

        this.releasing = true;
        const detector = this.detector;
        this.detector = undefined;

        try {
            await detector?.dispose();
        } catch (error: unknown) {
            this.reportError(null, error);
        } finally {
            this.publish({ kind: "disposed", generation: this.generation });
            this.resolveClosed();
        }
    }

    private reportError(id: number | null, error: unknown): void {
        this.publish({
            kind: "error",
            generation: this.generation,
            id,
            message: error instanceof Error ? error.message : String(error),
        });
    }
}
