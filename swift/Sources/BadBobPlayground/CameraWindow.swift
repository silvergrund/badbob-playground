import AppKit
import ModelOverlay
import PlaygroundKit
import SwiftUI
import UniformTypeIdentifiers

struct CameraWindow: View {
    @State private var camera = CameraController()

    var body: some View {
        VStack(spacing: 20) {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("BadBob Playground").font(.title2.bold())
                    Text(camera.modelURL?.lastPathComponent ?? "Live object detection · Core ML")
                        .font(.caption).foregroundStyle(.secondary)
                }

                Spacer()
                Button("Choose model…", systemImage: "folder") { chooseModel() }
                    .disabled(camera.isBusy)

                if camera.isBusy {
                    Button("Stop", systemImage: "stop.fill", action: camera.stop)
                } else {
                    Button("Start camera", systemImage: "camera") { camera.start() }
                        .disabled(camera.modelURL == nil)
                }
            }

            preview
                .background(.black)
                .clipShape(RoundedRectangle(cornerRadius: 12))
            HStack(spacing: 20) {
                Text("Confidence")
                Slider(value: $camera.confidence, in: 0.05...0.95)
                    .frame(maxWidth: 200)
                    .accessibilityLabel("Minimum detection confidence")
                Text(camera.confidence, format: .percent.precision(.fractionLength(0)))
                    .monospacedDigit().frame(width: 46)
                Toggle("Mirror preview", isOn: $camera.mirrored)
                Spacer()

                if [.authorizing, .starting].contains(camera.phase) {
                    ProgressView().controlSize(.small)
                }
            }

            Text(camera.message)
                .font(.callout)
                .foregroundStyle(camera.phase == .failed ? .red : .secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityAddTraits(.updatesFrequently)
        }

        .padding(24)
        .frame(minWidth: 720, minHeight: 600)
        .onDisappear { camera.stop() }
    }

    private var preview: some View {
        GeometryReader { geometry in

            if let frame = camera.frame {
                Image(decorative: frame.image, scale: 1)
                    .resizable().scaledToFit()
                    .frame(width: geometry.size.width, height: geometry.size.height)
                    .scaleEffect(x: camera.mirrored ? -1 : 1, y: 1)
                    .overlay {
                        ForEach(frame.detections.filter { $0.confidence >= camera.confidence }) {
                            detection in

                            if let rect = OverlayGeometry.project(
                                detection.bounds,
                                imageSize: frame.imageSize, viewport: geometry.size,
                                mirrored: camera.mirrored)
                            {
                                Rectangle().stroke(.mint, lineWidth: 2)
                                    .frame(width: rect.width, height: rect.height)
                                    .overlay(alignment: .topLeading) {
                                        Text(
                                            "\(detection.label) · \(detection.confidence.formatted(.percent.precision(.fractionLength(0))))"
                                        )
                                        .font(.caption.monospaced()).padding(5)
                                        .background(.black.opacity(0.75)).foregroundStyle(.mint)
                                        .fixedSize()
                                    }

                                    .position(x: rect.midX, y: rect.midY)
                                    .accessibilityLabel(
                                        "\(detection.label), confidence \(detection.confidence.formatted(.percent))"
                                    )
                            }
                        }
                    }
            } else {
                ContentUnavailableView(
                    "Your model. Your camera.", systemImage: "viewfinder",
                    description: Text(
                        "Choose a Core ML object detector and start the camera. Frames stay on your Mac."
                    )
                )
                .frame(width: geometry.size.width, height: geometry.size.height)
            }
        }

        .accessibilityLabel("Camera frame with matching object detections")
    }

    private func chooseModel() {
        let panel = NSOpenPanel()
        panel.title = "Choose your Core ML object detector"
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = true
        panel.allowedContentTypes = ["mlmodel", "mlpackage", "mlmodelc"].compactMap {
            UTType(filenameExtension: $0)
        }

        guard panel.runModal() == .OK, let url = panel.url else {
            return
        }

        camera.selectModel(url)
    }
}
