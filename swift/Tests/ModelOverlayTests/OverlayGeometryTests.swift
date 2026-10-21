import CoreGraphics
import Testing
@testable import ModelOverlay

@Test func normalizedVisionBoundsRespectAspectFitAndYDirection() {
    let result = OverlayGeometry.project(
        CGRect(x: 0.25, y: 0.25, width: 0.5, height: 0.5),
        imageSize: CGSize(width: 1920, height: 1080),
        viewport: CGSize(width: 1000, height: 1000), mirrored: false
    )
    #expect(result != nil)
    #expect(abs(result!.minX - 250) < 0.0001)
    #expect(abs(result!.minY - 359.375) < 0.0001)
    #expect(abs(result!.width - 500) < 0.0001)
    #expect(abs(result!.height - 281.25) < 0.0001)
}

@Test func mirroringReflectsTheBoxWithoutChangingItsSize() {
    let bounds = CGRect(x: 0.1, y: 0.2, width: 0.2, height: 0.3)
    let size = CGSize(width: 1000, height: 500)
    let normal = OverlayGeometry.project(bounds, imageSize: size, viewport: size, mirrored: false)!
    let mirrored = OverlayGeometry.project(bounds, imageSize: size, viewport: size, mirrored: true)!
    #expect(abs(mirrored.minX - (size.width - normal.maxX)) < 0.0001)
    #expect(normal.size == mirrored.size)
    #expect(normal.minY == mirrored.minY)
}

@Test func portraitImageIsCenteredAndOutOfFrameBoxesAreClipped() {
    let result = OverlayGeometry.project(
        CGRect(x: -0.1, y: 0, width: 0.3, height: 1),
        imageSize: CGSize(width: 100, height: 200), viewport: CGSize(width: 400, height: 400),
        mirrored: false)!
    #expect(result.minX == 100)
    #expect(abs(result.width - 40) < 0.0001)
    #expect(result.height == 400)
}

@Test func invalidOrEmptyGeometryNeverReachesTheRenderer() {
    for size in [
        CGSize.zero, CGSize(width: -1, height: 2), CGSize(width: CGFloat.infinity, height: 2),
    ] {
        #expect(
            OverlayGeometry.project(
                CGRect(x: 0, y: 0, width: 1, height: 1),
                imageSize: size, viewport: CGSize(width: 100, height: 100), mirrored: false) == nil)
    }
    #expect(
        OverlayGeometry.project(
            CGRect(x: 2, y: 2, width: 1, height: 1),
            imageSize: CGSize(width: 100, height: 100), viewport: CGSize(width: 100, height: 100),
            mirrored: false) == nil)
}
