import Dispatch
import Foundation
import Metal
import MetalPerformanceShaders

func informar(_ texto: String) {
    FileHandle.standardError.write(Data((texto + "\n").utf8))
}

func fallar(_ texto: String) -> Never {
    informar("ERROR: " + texto)
    exit(1)
}

func ejecutar(_ argumentos: [String]) throws {
    let uso = "apple_mps --impl metal_sgemm|metal_gemm_fp16 --n N --a A --b B --out C [--warmups W] [--reps R]"
    let claves: Set<String> = ["--impl", "--n", "--a", "--b", "--out", "--warmups", "--reps"]
    var opciones = [String: String]()
    guard argumentos.count.isMultiple(of: 2) else { fallar(uso) }
    for i in stride(from: 0, to: argumentos.count, by: 2) {
        let clave = argumentos[i]
        guard claves.contains(clave), opciones[clave] == nil else { fallar(uso) }
        opciones[clave] = argumentos[i + 1]
    }
    guard let impl = opciones["--impl"], ["metal_sgemm", "metal_gemm_fp16"].contains(impl),
          let n = Int(opciones["--n"] ?? ""), n > 0,
          let a = opciones["--a"], let b = opciones["--b"], let c = opciones["--out"],
          let warmups = Int(opciones["--warmups"] ?? "0"), warmups >= 0,
          let reps = Int(opciones["--reps"] ?? "1"), reps > 0 else { fallar(uso) }
    let entradas = [a, b].map { URL(fileURLWithPath: $0).standardizedFileURL.resolvingSymlinksInPath() }
    let salida = URL(fileURLWithPath: c).standardizedFileURL.resolvingSymlinksInPath()
    guard !entradas.contains(salida) else { fallar("C debe tener una ruta distinta de A y B.") }

    guard let gpu = MTLCreateSystemDefaultDevice(), let cola = gpu.makeCommandQueue() else {
        fallar("Metal no pudo abrir el dispositivo o su cola de comandos.")
    }
    let usaFP16 = impl == "metal_gemm_fp16"
    let tipo: MPSDataType = usaFP16 ? .float16 : .float32
    let bytesPorValor = usaFP16 ? MemoryLayout<Float16>.stride : MemoryLayout<Float>.stride
    guard n <= gpu.maxBufferLength / bytesPorValor / n else { fallar("N excede la capacidad de un buffer.") }
    let filaUtil = n * bytesPorValor
    let filaMPS = MPSMatrixDescriptor.rowBytes(forColumns: n, dataType: tipo)
    guard filaMPS >= filaUtil, filaMPS <= gpu.maxBufferLength / n else { fallar("Paso de fila MPS inválido.") }
    let descriptor = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: filaMPS, dataType: tipo)

    func matriz(_ nombre: String, desde archivo: URL? = nil) throws -> MPSMatrix {
        guard let buffer = gpu.makeBuffer(length: n * filaMPS, options: .storageModeShared) else {
            fallar("No se pudo reservar el buffer de " + nombre)
        }
        buffer.label = nombre
        let destino = buffer.contents()
        destino.initializeMemory(as: UInt8.self, repeating: 0, count: n * filaMPS)
        if let archivo = archivo {
            let datos = try Data(contentsOf: archivo, options: .mappedIfSafe)
            guard datos.count == n * filaUtil else { fallar("Longitud incorrecta: " + archivo.path) }
            datos.withUnsafeBytes { (origen: UnsafeRawBufferPointer) in
                for i in 0..<n {
                    destino.advanced(by: i * filaMPS).copyMemory(
                        from: origen.baseAddress!.advanced(by: i * filaUtil), byteCount: filaUtil)
                }
            }
        }
        return MPSMatrix(buffer: buffer, descriptor: descriptor)
    }

    let izq = try matriz("A", desde: entradas[0])
    let der = try matriz("B", desde: entradas[1])
    let resultado = try matriz("C")
    let producto = MPSMatrixMultiplication(device: gpu, transposeLeft: false, transposeRight: false,
                                          resultRows: n, resultColumns: n, interiorColumns: n,
                                          alpha: 1, beta: 0)
    let precision = usaFP16 ? "fp16" : "fp32"
    informar("backend=Metal/MPS gpu=\(gpu.name) n=\(n) rowBytes=\(filaMPS) dtype=\(precision)")

    // Recursos residentes. La latencia incluye crear, codificar, enviar y esperar el comando.
    func multiplicar() -> (UInt64, UInt64?) {
        let inicio = DispatchTime.now().uptimeNanoseconds
        guard let comando = cola.makeCommandBuffer() else { fallar("Falta el buffer de comandos.") }
        producto.encode(commandBuffer: comando, leftMatrix: izq, rightMatrix: der, resultMatrix: resultado)
        comando.commit()
        comando.waitUntilCompleted()
        let fin = DispatchTime.now().uptimeNanoseconds
        guard comando.status == .completed else { fallar(comando.error?.localizedDescription ?? "Comando fallido.") }
        let t0 = comando.gpuStartTime, t1 = comando.gpuEndTime
        let nsGPU = ((t1 - t0) * 1e9).rounded()
        let tiempoGPU: UInt64? = (t0 > 0 && t1 > t0 && nsGPU >= 1 && nsGPU < Double(UInt64.max)) ? UInt64(nsGPU) : nil
        return (fin - inicio, tiempoGPU)
    }
    for _ in 0..<warmups { autoreleasepool { _ = multiplicar() } }
    var muestras = [(UInt64, UInt64?)]()
    for _ in 0..<reps { muestras.append(autoreleasepool { multiplicar() }) }

    var d = Data(count: n * filaUtil)
    let origen = resultado.data.contents()
    d.withUnsafeMutableBytes { (destino: UnsafeMutableRawBufferPointer) in
        for i in 0..<n {
            destino.baseAddress!.advanced(by: i * filaUtil).copyMemory(
                from: origen.advanced(by: i * filaMPS), byteCount: filaUtil)
        }
    }
    try d.write(to: salida, options: .atomic)
    for (i, muestra) in muestras.enumerated() {
        let gpuNS = muestra.1.map { String($0) } ?? ""
        print("\(i + 1),\(muestra.0),\(gpuNS)")
    }
}

do { try ejecutar(Array(CommandLine.arguments.dropFirst())) }
catch { fallar(error.localizedDescription) }
