export interface Size {
    width: number;
    height: number;
}

export interface Box extends Size {
    x: number;
    y: number;
}

export interface Detection {
    box: Box;
    label: number;
    score: number;
}

export interface Letterbox {
    original: Size;
    resized: Size;
    left: number;
    top: number;
    edge: number;
}

export interface OwnedImage extends Size {
    close(): void;
}

export interface Detector<Frame extends OwnedImage = ImageBitmap> {
    detect(frame: Frame): Promise<Detection[]>;
    dispose(): Promise<void>;
}
