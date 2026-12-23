import CoreImage
import CoreVideo
import Foundation
import Vision

enum CutoutError: Error {
    case unsupportedSystem, noForeground
}

@available(macOS 14.0, *)
func principalInstance(in observation: VNInstanceMaskObservation) -> IndexSet {
    let instances = observation.allInstances
    let mask = observation.instanceMask
    guard instances.count > 1,
          CVPixelBufferGetPixelFormatType(mask) == kCVPixelFormatType_OneComponent8,
          CVPixelBufferLockBaseAddress(mask, .readOnly) == kCVReturnSuccess else {
        return instances
    }
    defer { CVPixelBufferUnlockBaseAddress(mask, .readOnly) }
    guard let pixels = CVPixelBufferGetBaseAddress(mask)?.assumingMemoryBound(to: UInt8.self) else {
        return instances
    }
    let stride = CVPixelBufferGetBytesPerRow(mask)
    let width = CVPixelBufferGetWidth(mask)
    let height = CVPixelBufferGetHeight(mask)
    var counts = [Int](repeating: 0, count: 256)
    for y in 0..<height {
        for x in 0..<width {
            counts[Int(pixels[y * stride + x])] += 1
        }
    }
    guard let largest = instances.max(by: { counts[$0] < counts[$1] }) else {
        return instances
    }
    return IndexSet(integer: largest)
}

func removeBackground(input: URL, output: URL) throws {
    guard #available(macOS 14.0, *) else { throw CutoutError.unsupportedSystem }
    let handler = VNImageRequestHandler(url: input, orientation: .up)
    let request = VNGenerateForegroundInstanceMaskRequest()
    try handler.perform([request])
    guard let observation = request.results?.first, !observation.allInstances.isEmpty else {
        throw CutoutError.noForeground
    }
    let pixels = try observation.generateMaskedImage(
        ofInstances: principalInstance(in: observation), from: handler, croppedToInstancesExtent: false
    )
    let image = CIImage(cvPixelBuffer: pixels)
    try CIContext().writePNGRepresentation(
        of: image, to: output, format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!
    )
}

do {
    let input = URL(fileURLWithPath: CommandLine.arguments[1])
    let output = URL(fileURLWithPath: CommandLine.arguments[2])
    try removeBackground(input: input, output: output)
} catch CutoutError.noForeground {
    exit(2)
} catch {
    FileHandle.standardError.write(Data("\(error)\n".utf8))
    exit(1)
}
