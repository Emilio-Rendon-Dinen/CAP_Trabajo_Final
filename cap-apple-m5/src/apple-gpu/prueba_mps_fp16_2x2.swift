import Foundation
import Metal
import MetalPerformanceShaders

func fallar(_ mensaje: String) -> Never {
    FileHandle.standardError.write(Data(("ERROR: " + mensaje + "\n").utf8))
    exit(1)
}

guard let gpu = MTLCreateSystemDefaultDevice(), let cola = gpu.makeCommandQueue() else {
    fallar("No se pudo abrir la GPU Metal o su cola de comandos.")
}

let n = 2
let bytesPorFila = MPSMatrixDescriptor.rowBytes(forColumns: n, dataType: .float16)
let bytesPorValor = MemoryLayout<Float16>.stride
guard bytesPorFila >= n * bytesPorValor, bytesPorFila.isMultiple(of: bytesPorValor) else {
    fallar("Paso de fila inválido para una matriz FP16.")
}
let paso = bytesPorFila / bytesPorValor
let descriptor = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: bytesPorFila, dataType: .float16)
let producto = MPSMatrixMultiplication(device: gpu, transposeLeft: false, transposeRight: false,
                                      resultRows: n, resultColumns: n, interiorColumns: n,
                                      alpha: 1, beta: 0)

func matriz(_ valores: [Float16], nombre: String) -> MPSMatrix {
    precondition(valores.count == n * n)
    guard let buffer = gpu.makeBuffer(length: n * bytesPorFila, options: .storageModeShared) else {
        fallar("No se pudo reservar la matriz " + nombre)
    }
    buffer.label = nombre
    let datos = buffer.contents().bindMemory(to: Float16.self, capacity: n * paso)
    datos.initialize(repeating: 0, count: n * paso)
    for fila in 0..<n {
        for col in 0..<n {
            datos[fila * paso + col] = valores[fila * n + col]
        }
    }
    return MPSMatrix(buffer: buffer, descriptor: descriptor)
}

func comprobar(_ caso: String, a: [Float16], b: [Float16], esperado: [Float16]) {
    let izq = matriz(a, nombre: "A")
    let der = matriz(b, nombre: "B")
    let salida = matriz([0, 0, 0, 0], nombre: "C")
    guard let comando = cola.makeCommandBuffer() else { fallar("Falta el buffer de comandos.") }
    comando.label = "GEMM FP16 2x2 " + caso
    producto.encode(commandBuffer: comando, leftMatrix: izq, rightMatrix: der, resultMatrix: salida)
    comando.commit()
    comando.waitUntilCompleted()
    guard comando.status == .completed else {
        fallar(comando.error?.localizedDescription ?? "El comando no terminó correctamente.")
    }

    let datos = salida.data.contents().assumingMemoryBound(to: Float16.self)
    var resultado: [Float] = []
    for fila in 0..<n {
        for col in 0..<n {
            let valor = datos[fila * paso + col]
            let referencia = esperado[fila * n + col]
            guard valor == referencia else {
                fallar("\(caso) C[\(fila),\(col)]: esperado \(referencia), obtenido \(valor)")
            }
            resultado.append(Float(valor))
        }
    }
    print("\(caso): PASS \(resultado)")
}

print("GPU Metal: \(gpu.name) | A/B/C: FP16 | bytes por fila: \(bytesPorFila)")
// Todos los productos, sumas y resultados de ambos ejemplos son exactos en FP16.
comprobar("control", a: [1, 2, 3, 4], b: [5, 6, 7, 8], esperado: [19, 22, 43, 50])
comprobar("fracciones con signo", a: [1.5, -2, 0.5, 3], b: [2, 0.5, -1, 4],
          esperado: [5, -7.25, -2, 12.25])
