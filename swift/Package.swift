// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "BadBobPlayground",
    platforms: [.macOS(.v14)],
    products: [.executable(name: "BadBobPlayground", targets: ["BadBobPlayground"])],
    targets: [
        .target(name: "ModelOverlay"),
        .target(name: "PlaygroundKit", dependencies: ["ModelOverlay"]),
        .executableTarget(name: "BadBobPlayground", dependencies: ["PlaygroundKit", "ModelOverlay"]),
        .testTarget(name: "ModelOverlayTests", dependencies: ["ModelOverlay", "PlaygroundKit"]),
    ],
    swiftLanguageModes: [.v6]
)
