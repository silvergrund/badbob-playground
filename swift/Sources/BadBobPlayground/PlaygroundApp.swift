import SwiftUI

@main struct PlaygroundApp: App {
    var body: some Scene {
        WindowGroup { CameraWindow() }
            .defaultSize(width: 1080, height: 760)
    }
}
