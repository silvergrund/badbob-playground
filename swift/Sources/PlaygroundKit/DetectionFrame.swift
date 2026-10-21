import CoreGraphics

public struct Detection: Sendable, Identifiable {
    public let id: Int
    public let label: String
    public let confidence: Float
    public let bounds: CGRect
}

/// Pixels and observations belong to the same frame, so overlays never lag a separate preview.
public struct DetectionFrame: Sendable {
    public let image: CGImage
    public let detections: [Detection]
    public var imageSize: CGSize { CGSize(width: image.width, height: image.height) }
}
