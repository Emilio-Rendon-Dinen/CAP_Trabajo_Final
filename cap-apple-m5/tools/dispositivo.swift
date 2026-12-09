import Foundation
import Metal

guard let gpu = MTLCreateSystemDefaultDevice() else {
    FileHandle.standardError.write(Data("Metal no ha detectado una GPU.\n".utf8))
    exit(1)
}
print("GPU Metal: \(gpu.name)")
