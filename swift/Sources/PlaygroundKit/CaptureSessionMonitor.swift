import AVFoundation
import Foundation

/// Notifications finish only this session's stream. The owning capture actor
/// handles teardown; an interrupted camera never restarts without a user action.
final class CaptureSessionMonitor {
    private let center: NotificationCenter
    private var observers: [NSObjectProtocol] = []

    init(
        session: AVCaptureSession, continuation: FrameStream.Continuation,
        center: NotificationCenter = .default
    ) {
        self.center = center
        let failures: [(Notification.Name, CaptureFailure)] = [
            (AVCaptureSession.runtimeErrorNotification, .sessionFailed),
            (AVCaptureSession.wasInterruptedNotification, .sessionInterrupted),
            (AVCaptureSession.didStopRunningNotification, .sessionStopped),
        ]
        observers = failures.map { name, failure in
            center.addObserver(forName: name, object: session, queue: nil) { _ in
                // The continuation is thread-safe; no session/notification object
                // or mutable capture state crosses into the UI actor.
                continuation.finish(throwing: failure)
            }
        }
    }

    func invalidate() {
        observers.forEach(center.removeObserver)
        observers.removeAll()
    }

    deinit { observers.forEach(center.removeObserver) }
}
