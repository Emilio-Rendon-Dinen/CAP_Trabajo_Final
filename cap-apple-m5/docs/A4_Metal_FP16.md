# A4 · Corrección de GEMM en FP16 con Metal/MPS en el Apple M5

El Mac con GPU Apple M5 calculó correctamente los dos casos de 2×2 del piloto FP16 y las 289 y 65 536 celdas de los casos de 17×17 y 256×256. En estos dos últimos tamaños, el mismo ejecutable `apple_mps` pasó también el control FP32 con los mismos valores de entrada.

## Operación y contrato numérico

Se calculó `C = A × B` con matrices cuadradas por filas, sin transposición, con `alpha = 1` y `beta = 0`. La ruta `metal_gemm_fp16` almacena A, B y C en FP16. La ruta `metal_sgemm` almacena las tres en FP32. La precisión interna con la que MPS acumula los productos queda **sin determinar** en este piloto.

## Resultados observados

| Tamaño | Formato de A, B y C | Bytes útiles por fila | Paso entre filas comunicado por MPS, en bytes | Relleno por fila, en bytes | Comprobación |
|---|---|---:|---:|---:|---|
| 2×2 | FP16 | 4 | 16 | 12 | 2 casos, 4 valores correctos en cada uno |
| 17×17 | FP32 | 68 | 80 | 12 | 289 de 289 |
| 17×17 | FP16 | 34 | 48 | 14 | 289 de 289 |
| 256×256 | FP32 | 1024 | 1024 | 0 | 65 536 de 65 536 |
| 256×256 | FP16 | 512 | 512 | 0 | 65 536 de 65 536 |

Para 2×2 se comprobaron dos salidas conocidas, en orden por filas: `[19, 22, 43, 50]` y `[5, -7.25, -2, 12.25]`. En 17×17 y 256×256 se utilizó la semilla `20261211`. El verificador genera enteros de −2 a 2 y los divide por dos para obtener los elementos de A y B. Calcula la referencia multiplicando las matrices de enteros y dividiendo cada suma final por cuatro. Las entradas, los productos y las sumas de estos casos son exactamente representables en ambos formatos. Esto permite exigir igualdad en cada celda. La prueba cubre la orientación de las matrices y la lectura y escritura de sus filas con y sin relleno.

Estos ensayos validan resultados. La comparación de latencia, rendimiento y energía requiere mediciones separadas por tamaño y precisión.

## Reproducir desde `cap-apple-m5` en el Mac

```bash
mkdir -p build-m5 &&
xcrun swiftc -O src/apple-gpu/prueba_mps_fp16_2x2.swift \
  -framework Metal -framework MetalPerformanceShaders \
  -o build-m5/prueba_mps_fp16_2x2 &&
./build-m5/prueba_mps_fp16_2x2 &&
xcrun swiftc -O src/apple-gpu/apple_mps.swift \
  -framework Metal -framework MetalPerformanceShaders \
  -o build-m5/apple_mps &&
python3 tools/comprobar_mps_fp16.py --n 17 &&
python3 tools/comprobar_mps_fp16.py --n 256
```

Los registros originales del piloto se guardan en [2×2](../results/pilot/metal_fp16_2x2.txt), [17×17](../results/pilot/metal_fp16_17x17.txt) y [256×256](../results/pilot/metal_fp16_256x256.txt).
