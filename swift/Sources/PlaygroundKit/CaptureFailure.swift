import Foundation

public enum CaptureFailure: LocalizedError, Sendable {
    case permissionDenied, noCamera, configuration, unsupportedModel, imageCreation
    case model(String), inference(String)
    case sessionInterrupted, sessionStopped, sessionFailed

    public var errorDescription: String? {
        switch self {
        case .permissionDenied:
            "Camera permission is required. You can allow it in System Settings → Privacy & Security → Camera."
        case .noCamera: "No camera is available. Connect a camera and try again."
        case .configuration:
            "This camera could not provide video frames. Try another camera or close another camera app."
        case .unsupportedModel:
            "Choose a Core ML object detector with one image input and Vision object detection outputs."
        case .imageCreation: "The camera frame could not be rendered. Stop and try again."
        case .model(let detail): "The model could not be loaded: \(detail)"
        case .inference(let detail): "Prediction stopped: \(detail)"
        case .sessionInterrupted:
            "Camera capture was interrupted. Check your camera, then choose Start camera to restart."
        case .sessionStopped:
            "Camera capture stopped unexpectedly. Check the connection, then choose Start camera to restart."
        case .sessionFailed:
            "The camera reported an error. Check the connection, then choose Start camera to restart."
        }
    }
}
