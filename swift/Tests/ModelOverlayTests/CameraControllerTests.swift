import CoreGraphics
import Foundation
import Testing
@testable import PlaygroundKit

private actor FakeCamera: CameraCapturing {
    private(set) var starts = 0
    func start(runID: UUID, modelURL: URL) async throws -> FrameStream {
        starts += 1
        return FrameStream { $0.finish() }
    }
    func stop(runID: UUID) async {}
}

@MainActor @Test func deniedPermissionNeverStartsCameraAndRemainsActionable() async {
    let camera = FakeCamera()
    let controller = CameraController(camera: camera, requestPermission: { false })
    controller.selectModel(URL(fileURLWithPath: "/synthetic/model.mlmodel"))
    await controller.start()?.value
    #expect(await camera.starts == 0)
    #expect(controller.phase == .failed)
    #expect(controller.message.contains("permission"))
    #expect(!controller.isBusy)
}

@MainActor @Test func noModelDoesNotRequestCameraPermission() async {
    let camera = FakeCamera()
    let controller = CameraController(
        camera: camera,
        requestPermission: {
            Issue.record("Permission requested without a model"); return true
        })
    #expect(controller.start() == nil)
    #expect(await camera.starts == 0)
}

private actor PermissionGate {
    private var continuation: CheckedContinuation<Bool, Never>?
    private var waiting: CheckedContinuation<Void, Never>?
    private var asked = false
    func request() async -> Bool {
        asked = true
        waiting?.resume(); waiting = nil
        return await withCheckedContinuation { continuation = $0 }
    }
    func waitUntilAsked() async {
        if asked { return }
        await withCheckedContinuation { waiting = $0 }
    }
    func allow() { continuation?.resume(returning: true); continuation = nil }
}

@MainActor @Test func stoppingDuringPermissionPromptCannotStartCameraLater() async {
    let gate = PermissionGate()
    let camera = FakeCamera()
    let controller = CameraController(camera: camera, requestPermission: { await gate.request() })
    controller.selectModel(URL(fileURLWithPath: "/synthetic/model.mlmodel"))
    let run = controller.start()
    await gate.waitUntilAsked()
    controller.stop()
    await gate.allow()
    await run?.value
    #expect(await camera.starts == 0)
    #expect(controller.phase == .idle)
    #expect(!controller.isBusy)
}

private actor FailingCamera: CameraCapturing {
    func start(runID: UUID, modelURL: URL) async throws -> FrameStream {
        let (stream, continuation) = FrameStream.makeStream(bufferingPolicy: .bufferingNewest(1))
        continuation.yield(try syntheticFrame())
        continuation.finish(throwing: CaptureFailure.imageCreation)
        return stream
    }
    func stop(runID: UUID) {}
}

@MainActor @Test func failedInferenceClearsOldResultsBeforeSelectingAnotherModel() async {
    let controller = CameraController(camera: FailingCamera(), requestPermission: { true })
    controller.selectModel(URL(fileURLWithPath: "/synthetic/old.mlmodel"))
    await controller.start()?.value
    #expect(controller.phase == .failed)
    #expect(!controller.isBusy)
    #expect(controller.frame == nil, "A failed model must not leave its predictions on screen")
    controller.selectModel(URL(fileURLWithPath: "/synthetic/new.mlmodel"))
    #expect(controller.phase == .idle)
    #expect(controller.frame == nil)
    controller.stop()
    #expect(controller.frame == nil)
}

private func syntheticFrame() throws -> DetectionFrame {
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let context = try #require(
        CGContext(
            data: nil, width: 2, height: 2, bitsPerComponent: 8,
            bytesPerRow: 8, space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
    let image = try #require(context.makeImage())
    return DetectionFrame(
        image: image,
        detections: [
            Detection(
                id: 0, label: "OLD_MODEL_RESULT",
                confidence: 0.9, bounds: CGRect(x: 0, y: 0, width: 1, height: 1))
        ])
}
