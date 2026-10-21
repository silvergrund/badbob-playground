import AVFoundation
import Foundation
import Observation

public typealias FrameStream = AsyncThrowingStream<DetectionFrame, any Error>

public protocol CameraCapturing: Sendable {
    func start(runID: UUID, modelURL: URL) async throws -> FrameStream
    func stop(runID: UUID) async
}

/// UI state never owns a capture session, Vision request, pixel buffer, or background queue.
@MainActor @Observable public final class CameraController {
    public enum Phase: Sendable { case idle, authorizing, starting, running, failed }
    public private(set) var phase: Phase = .idle
    public private(set) var message = "Choose an object detection model to begin."
    public private(set) var modelURL: URL?
    public private(set) var frame: DetectionFrame?
    public var confidence: Float = 0.5
    public var mirrored = false
    public var isBusy: Bool { activeRunID != nil }
    @ObservationIgnored private let camera: any CameraCapturing
    @ObservationIgnored private let requestPermission: @Sendable () async -> Bool
    @ObservationIgnored private var activeRunID: UUID?
    @ObservationIgnored private var task: Task<Void, Never>?

    public init(
        camera: any CameraCapturing = CameraService(),
        requestPermission: @escaping @Sendable () async -> Bool = {
            await AVCaptureDevice.requestAccess(for: .video)
        }
    ) {
        self.camera = camera
        self.requestPermission = requestPermission
    }

    public func selectModel(_ url: URL) {
        guard !isBusy else {
            return
        }

        modelURL = url
        frame = nil
        phase = .idle
        message = "Model selected. Start when you are ready."
    }

    @discardableResult public func start() -> Task<Void, Never>? {
        guard let modelURL, !isBusy else {
            return nil
        }

        let id = UUID()
        activeRunID = id
        frame = nil
        phase = .authorizing
        message = "Waiting for camera permission…"
        task = Task { [camera, requestPermission] in

            do {
                guard await requestPermission() else {
                    throw CaptureFailure.permissionDenied
                }

                try Task.checkCancellation()

                guard activeRunID == id else {
                    throw CancellationError()
                }

                phase = .starting
                message = "Loading your model and starting the camera…"
                let frames = try await camera.start(runID: id, modelURL: modelURL)
                try Task.checkCancellation()

                guard activeRunID == id else {
                    throw CancellationError()
                }

                phase = .running
                message = "Camera and inference run locally on your Mac."
                for try await value in frames {
                    try Task.checkCancellation()

                    guard activeRunID == id else {
                        break
                    }

                    frame = value
                }
            } catch is CancellationError {
                // The explicit stop action already reset the current UI state.
            } catch {
                if activeRunID == id {
                    phase = .failed
                    message = error.localizedDescription
                }
            }

            await camera.stop(runID: id)

            if activeRunID == id {
                activeRunID = nil
                frame = nil

                if phase != .failed {
                    phase = .idle
                    message = "Camera stopped."
                }

                task = nil
            }
        }

        return task
    }

    public func stop() {
        let id = activeRunID
        task?.cancel()
        task = nil
        activeRunID = nil
        frame = nil
        phase = .idle
        message = "Camera stopped."

        if let id { Task { [camera] in await camera.stop(runID: id) } }
    }
}
