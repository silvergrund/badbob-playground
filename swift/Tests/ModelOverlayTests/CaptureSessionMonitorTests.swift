import AVFoundation
import Foundation
import Testing
@testable import PlaygroundKit

@Test(arguments: [
    AVCaptureSession.runtimeErrorNotification,
    AVCaptureSession.wasInterruptedNotification,
    AVCaptureSession.didStopRunningNotification,
])
func sessionFailureTerminatesItsStreamWithoutCameraAccess(_ event: Notification.Name) async {
    let center = NotificationCenter()
    let session = AVCaptureSession()
    let (stream, continuation) = FrameStream.makeStream(bufferingPolicy: .bufferingNewest(1))
    let monitor = CaptureSessionMonitor(
        session: session, continuation: continuation, center: center)
    center.post(name: event, object: session)
    continuation.finish()  // Bound the test even if the observer is accidentally removed.
    var iterator = stream.makeAsyncIterator()
    do {
        _ = try await iterator.next()
        Issue.record("An unexpected session failure must report an actionable error")
    } catch {
        #expect(error is CaptureFailure)
        #expect(error.localizedDescription.contains("Start camera"))
    }
    monitor.invalidate()
}

@Test func unrelatedSessionAndInvalidatedObserversCannotTerminateANewRun() async throws {
    let center = NotificationCenter()
    let oldSession = AVCaptureSession()
    let newSession = AVCaptureSession()
    let (stream, continuation) = FrameStream.makeStream(bufferingPolicy: .bufferingNewest(1))
    let monitor = CaptureSessionMonitor(
        session: newSession, continuation: continuation, center: center)
    center.post(name: AVCaptureSession.runtimeErrorNotification, object: oldSession)
    monitor.invalidate()
    center.post(name: AVCaptureSession.runtimeErrorNotification, object: newSession)
    continuation.finish()
    var iterator = stream.makeAsyncIterator()
    let value = try await iterator.next()
    #expect(value == nil, "Only the monitored, active session may terminate its run")
}
