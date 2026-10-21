import { parseLabels } from "./core.ts";
import { CameraSource, ImageSource } from "./frame-source.ts";
import type { FrameSource } from "./frame-source.ts";
import { renderResult } from "./render.ts";
import { WorkerDetector } from "./worker-client.ts";
import "./style.css";

type Phase = "empty" | "loading" | "ready" | "starting" | "running" | "stopping";

function element<T extends HTMLElement>(selector: string): T {
    const result = document.querySelector<T>(selector);

    if (!result) {
        throw new Error(`Missing page element: ${selector}`);
    }

    return result;
}

class CameraApp {
    private readonly modelInput = element<HTMLInputElement>("#model");
    private readonly labelsInput = element<HTMLInputElement>("#labels");
    private readonly imageInput = element<HTMLInputElement>("#image");
    private readonly loadButton = element<HTMLButtonElement>("#load");
    private readonly imageButton = element<HTMLButtonElement>("#run-image");
    private readonly cameraButton = element<HTMLButtonElement>("#start-camera");
    private readonly stopButton = element<HTMLButtonElement>("#stop");
    private readonly status = element<HTMLOutputElement>("#status");
    private readonly canvas = element<HTMLCanvasElement>("#result");
    private phase: Phase = "empty";
    private epoch = 0;
    private detector: WorkerDetector | undefined;
    private source: FrameSource | undefined;
    private startup: AbortController | undefined;
    private labels: string[] = [];
    private closing: Promise<void> = Promise.resolve();

    constructor() {
        this.loadButton.addEventListener("click", () => {
            void this.loadModel();
        });
        this.imageButton.addEventListener("click", () => {
            void this.start(false);
        });
        this.cameraButton.addEventListener("click", () => {
            void this.start(true);
        });
        this.stopButton.addEventListener("click", () => {
            void this.stop();
        });
        window.addEventListener("pagehide", () => {
            void this.stop();
        });
        this.setPhase(
            "empty",
            "Choose your local model and labels, then load them. Camera stays off.",
        );
    }

    private async loadModel(): Promise<void> {
        if (
            typeof Worker === "undefined" ||
            typeof ImageBitmap === "undefined" ||
            typeof createImageBitmap === "undefined" ||
            typeof WebAssembly === "undefined"
        ) {
            this.status.textContent =
                "This browser needs module workers, ImageBitmap and WebAssembly. Use a current supported browser.";
            return;
        }

        const model = this.modelInput.files?.[0];
        const labels = this.labelsInput.files?.[0];

        if (!model || !labels) {
            this.status.textContent = "Choose both an ONNX model and its labels file.";
            return;
        }

        if (model.size > 512 * 1024 * 1024 || labels.size > 1024 * 1024) {
            this.status.textContent = "Use a model up to 512 MiB and a labels file up to 1 MiB.";
            return;
        }

        const epoch = ++this.epoch;
        this.setPhase(
            "loading",
            "Loading and validating the model with a dry inference. Camera stays off.",
        );

        try {
            await this.releaseCurrent();
            const labelsText = new TextDecoder("utf-8", { fatal: true }).decode(
                await labels.arrayBuffer(),
            );
            const names = parseLabels(labelsText);
            const modelBytes = await model.arrayBuffer();

            if (epoch !== this.epoch) {
                return;
            }

            const detector = new WorkerDetector(modelBytes, labelsText);
            this.detector = detector;
            await detector.ready;

            if (epoch !== this.epoch) {
                return;
            }

            this.labels = names;
            this.setPhase(
                "ready",
                `Model ready: ${names.length} classes. Run an offline image or explicitly start the camera.`,
            );
        } catch (error: unknown) {
            await this.handleFailure(error, epoch);
        }
    }

    private async start(camera: boolean): Promise<void> {
        const detector = this.detector;

        if (this.phase !== "ready" || !detector) {
            return;
        }

        const image = this.imageInput.files?.[0];

        if (!camera && !image) {
            this.status.textContent = "Choose an offline image first.";
            return;
        }

        const epoch = ++this.epoch;
        const startup = new AbortController();
        this.startup = startup;
        this.setPhase(
            "starting",
            camera ? "Waiting for camera permission…" : "Decoding the local image…",
        );

        try {
            const source = camera
                ? await CameraSource.open(startup.signal)
                : await ImageSource.open(image!);

            if (epoch !== this.epoch) {
                source.stop();
                return;
            }

            this.source = source;
            this.startup = undefined;
            this.setPhase(
                "running",
                camera
                    ? "Camera running. Each displayed frame includes its own predictions."
                    : "Processing the local image…",
            );
            await this.processFrames(source, detector, epoch, camera);
        } catch (error: unknown) {
            await this.handleFailure(error, epoch);
        }
    }

    private async processFrames(
        source: FrameSource,
        detector: WorkerDetector,
        epoch: number,
        continuous: boolean,
    ): Promise<void> {
        try {
            while (epoch === this.epoch) {
                const frame = await source.next();

                if (!frame) {
                    break;
                }

                if (epoch !== this.epoch) {
                    frame.close();
                    break;
                }

                const result = await detector.infer(frame);

                try {
                    if (epoch !== this.epoch) {
                        break;
                    }

                    renderResult(this.canvas, result, this.labels);
                    this.status.textContent = `${continuous ? "Camera" : "Offline image"}: ${result.detections.length} detections. ${result.frame.width}×${result.frame.height}.`;
                } finally {
                    result.frame.close();
                }

                if (!continuous) {
                    break;
                }

                await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
            }
        } finally {
            source.stop();

            if (epoch === this.epoch) {
                this.source = undefined;
                this.setPhase("ready");
            }
        }
    }

    async stop(): Promise<void> {
        const epoch = ++this.epoch;
        this.setPhase("stopping", "Stopping capture and releasing the inference session…");
        await this.releaseCurrent();

        if (epoch === this.epoch) {
            this.canvas.width = 0;
            this.canvas.height = 0;
            this.setPhase(
                "empty",
                "Stopped. Camera tracks and inference worker released. Load the model to start again.",
            );
        }
    }

    private async releaseCurrent(): Promise<void> {
        this.startup?.abort();
        this.startup = undefined;
        this.source?.stop();
        this.source = undefined;
        const detector = this.detector;
        this.detector = undefined;
        this.closing = this.closing.then(async () => {
            await detector?.dispose();
        });
        await this.closing;
    }

    private async handleFailure(error: unknown, epoch: number): Promise<void> {
        if (epoch !== this.epoch) {
            return;
        }

        const message = error instanceof Error ? error.message : String(error);
        const failureEpoch = ++this.epoch;
        this.setPhase("stopping", "Releasing resources after an error…");
        await this.releaseCurrent();

        if (failureEpoch === this.epoch) {
            this.setPhase("empty", `Stopped: ${message}`);
        }
    }

    private setPhase(phase: Phase, message?: string): void {
        this.phase = phase;
        this.loadButton.disabled = phase === "loading" || phase === "stopping";
        this.imageButton.disabled = phase !== "ready";
        this.cameraButton.disabled = phase !== "ready";
        this.stopButton.disabled = phase === "empty" || phase === "stopping";

        if (message !== undefined) {
            this.status.textContent = message;
        }
    }
}

new CameraApp();
