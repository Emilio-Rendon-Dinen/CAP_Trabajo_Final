import Dispatch
import Foundation
import Metal
import MetalPerformanceShaders

func fallo(_ mensaje: String) -> Never {
    FileHandle.standardError.write(Data(("ERROR: " + mensaje + "\n").utf8))
    exit(1)
}

func ejecutar() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    let claves: Set<String> = ["--impl", "--a", "--b", "--out", "--n", "--warmups", "--reps"]
    var opt = [String: String]()
    guard args.count.isMultiple(of: 2) else { fallo("Falta un valor de la CLI.") }
    for i in stride(from: 0, to: args.count, by: 2) {
        guard claves.contains(args[i]), opt[args[i]] == nil else { fallo("Opción desconocida o repetida.") }
        opt[args[i]] = args[i + 1]
    }
    guard opt["--impl"] == "metal_gemv", let n = Int(opt["--n"] ?? ""), n > 0,
          let a = opt["--a"], let x = opt["--b"], let y = opt["--out"],
          let warm = Int(opt["--warmups"] ?? "0"), warm >= 0,
          let reps = Int(opt["--reps"] ?? "1"), reps > 0 else { fallo("Argumentos de GEMV inválidos.") }
    let urls = [a, x, y].map { URL(fileURLWithPath: $0).standardizedFileURL.resolvingSymlinksInPath() }
    guard !urls.prefix(2).contains(urls[2]) else { fallo("La salida coincide con una entrada.") }
    guard let gpu = MTLCreateSystemDefaultDevice(), let cola = gpu.makeCommandQueue() else { fallo("Falta Metal.") }
    guard n <= gpu.maxBufferLength / 4 / n else { fallo("Matriz demasiado grande.") }
    let strideA = MPSMatrixDescriptor.rowBytes(forColumns: n, dataType: .float32)
    let strideX = MPSVectorDescriptor.vectorBytes(forLength: n, dataType: .float32)
    guard strideA >= n*4, strideA <= gpu.maxBufferLength / n, strideX >= n*4 else { fallo("Paso inválido.") }
    guard let ba = gpu.makeBuffer(length: n*strideA, options: .storageModeShared),
          let bx = gpu.makeBuffer(length: strideX, options: .storageModeShared),
          let by = gpu.makeBuffer(length: strideX, options: .storageModeShared) else { fallo("Faltan buffers.") }
    let da = try Data(contentsOf: urls[0], options: .mappedIfSafe)
    let dx = try Data(contentsOf: urls[1], options: .mappedIfSafe)
    guard da.count == n*n*4, dx.count == n*4 else { fallo("Longitud incorrecta de A o x.") }
    da.withUnsafeBytes { (origen: UnsafeRawBufferPointer) in
        for fila in 0..<n {
            ba.contents().advanced(by: fila*strideA).copyMemory(
                from: origen.baseAddress!.advanced(by: fila*n*4), byteCount: n*4)
        }
    }
    dx.copyBytes(to: bx.contents().assumingMemoryBound(to: UInt8.self), count: dx.count)
    let matriz = MPSMatrix(buffer: ba, descriptor: MPSMatrixDescriptor(rows: n, columns: n, rowBytes: strideA, dataType: .float32))
    let vector = MPSVectorDescriptor(length: n, vectors: 1, vectorBytes: strideX, dataType: .float32)
    let entrada = MPSVector(buffer: bx, descriptor: vector)
    let salida = MPSVector(buffer: by, descriptor: vector)
    let op = MPSMatrixVectorMultiplication(device: gpu, transpose: false, rows: n, columns: n, alpha: 1, beta: 0)
    FileHandle.standardError.write(Data("backend=Metal/MPS gpu=\(gpu.name) n=\(n) rowBytes=\(strideA) dtype=fp32\n".utf8))
    for vuelta in 0..<(warm + reps) {
        autoreleasepool {
            let inicio = DispatchTime.now().uptimeNanoseconds
            guard let cmd = cola.makeCommandBuffer() else { fallo("Falta el command buffer.") }
            op.encode(commandBuffer: cmd, inputMatrix: matriz, inputVector: entrada, resultVector: salida)
            cmd.commit()
            cmd.waitUntilCompleted()
            let host = DispatchTime.now().uptimeNanoseconds - inicio
            guard cmd.status == .completed else { fallo(cmd.error?.localizedDescription ?? "Comando fallido.") }
            if vuelta >= warm {
                let t0 = cmd.gpuStartTime, t1 = cmd.gpuEndTime
                let dispositivo = t1 > t0 && t0 > 0 ? String(Int64(((t1 - t0) * 1e9).rounded())) : ""
                print("\(vuelta - warm + 1),\(host),\(dispositivo)")
            }
        }
    }
    try Data(bytes: by.contents(), count: n*4).write(to: urls[2], options: .atomic)
}

do { try ejecutar() } catch { fallo(error.localizedDescription) }
