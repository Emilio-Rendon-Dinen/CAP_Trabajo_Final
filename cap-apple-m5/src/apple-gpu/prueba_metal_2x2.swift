import Foundation
import Metal
import MetalPerformanceShaders

func fallar(_ mensaje: String) -> Never {
    FileHandle.standardError.write(Data(("ERROR: " + mensaje + "\n").utf8))
    exit(1)
}

func ejecutarPiloto() {
    guard let gpu = MTLCreateSystemDefaultDevice() else {
        fallar("Metal no ha detectado una GPU.")
    }
    guard let cola = gpu.makeCommandQueue(), let comando = cola.makeCommandBuffer() else {
        fallar("No se pudo crear la cola o el buffer de comandos de Metal.")
    }

    let n = 2
    let bytesPorFila = MPSMatrixDescriptor.rowBytes(forColumns: n, dataType: .float32)
    let paso = bytesPorFila / MemoryLayout<Float>.stride
    let descriptor = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: bytesPorFila,
                                         dataType: .float32)

    func matriz(_ valores: [Float], nombre: String) -> MPSMatrix {
        precondition(valores.count == n * n)
        guard let buffer = gpu.makeBuffer(length: n * bytesPorFila, options: .storageModeShared) else {
            fallar("No se pudo reservar el buffer de " + nombre)
        }
        buffer.label = nombre
        let datos = buffer.contents().bindMemory(to: Float.self, capacity: n * paso)
        datos.initialize(repeating: 0, count: n * paso)
        // MPS puede dejar espacio al final de cada fila.
        for fila in 0..<n {
            for columna in 0..<n {
                datos[fila * paso + columna] = valores[fila * n + columna]
            }
        }
        return MPSMatrix(buffer: buffer, descriptor: descriptor)
    }

    let a = matriz([1, 2, 3, 4], nombre: "A")
    let b = matriz([5, 6, 7, 8], nombre: "B")
    let c = matriz([0, 0, 0, 0], nombre: "C")
    let producto = MPSMatrixMultiplication(device: gpu, transposeLeft: false, transposeRight: false,
                                          resultRows: n, resultColumns: n, interiorColumns: n,
                                          alpha: 1, beta: 0)
    comando.label = "SGEMM 2x2 FP32"
    producto.encode(commandBuffer: comando, leftMatrix: a, rightMatrix: b, resultMatrix: c)
    comando.commit()
    comando.waitUntilCompleted()
    guard comando.status == .completed else {
        fallar(comando.error?.localizedDescription ?? "El comando de Metal no se completó.")
    }

    let datosC = c.data.contents().assumingMemoryBound(to: Float.self)
    let resultado = [[datosC[0], datosC[1]], [datosC[paso], datosC[paso + 1]]]
    let esperado: [[Float]] = [[19, 22], [43, 50]]
    print("GPU Metal: " + gpu.name)
    guard resultado == esperado else {
        fallar("Metal/MPS FP32 2x2: FAIL \(resultado); esperado \(esperado)")
    }
    print("Metal/MPS FP32 2x2: PASS \(resultado)")
}

ejecutarPiloto()
