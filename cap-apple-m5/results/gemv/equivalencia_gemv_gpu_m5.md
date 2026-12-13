# Equivalencia de la ruta GPU para GEMV en el M5

## 1. Objeto de la comparación

Se contrasta la misma operación GEMV `y = A·x` en FP32, con `A` por filas, `alpha=1`, `beta=0`, ejecutada en dos rutas sobre la misma máquina Apple M5:

- **CPU**: `gemv_bench` (Yide), OpenMP, 1/2/4 hilos.
- **GPU**: `gemv_mps` (Emilio), `MPSMatrixVectorMultiplication` de Metal Performance Shaders, sin transposición, `alpha=1`, `beta=0`.

Ambas rutas comparten entrada, semilla, precisión y convención de bytes (`4N² + 8N` bytes útiles, `2N²` FLOPs). Por tanto son comparables y se denominan *rutas equivalentes*.

## 2. Equivalencia verificada

| Comprobación | Resultado |
|---|---|
| Declaración del ejecutable CPU en `sesion.json` | `gemv_bench` = `c4f58ecc45154f1591dd83172d37113da67157816fffa78dde1c5a8558add07f` |
| Misma entrada por tamaño | `sesion.json` registra un único `sha256` de `A.bin` y `x.bin` por `N`, compartido por todas las rutas |
| Mismo resultado por tamaño | Un único `sha256_y` por `N` en las 120 filas de `mediciones.csv` (CPU y GPU coinciden) |
| Validación numérica | 120/120 PASS, comparación elemento a elemento contra referencia exacta |
| Fallos | `fallos: []` en `sesion.json` |

La coincidencia bit a bit de `y` entre CPU y GPU para los seis tamaños confirma que la ruta GPU calcula exactamente la misma operación que la ruta CPU.

## 3. Alcance cubierto en el M5

| Dimensión | Valor |
|---|---|
| Precisión | FP32 (`MPSMatrixDataType.float32`) |
| Operación | GEMV `y = A·x`, `alpha=1`, `beta=0`, sin transposición |
| Tamaños `N` | 2, 17, 128, 512, 2048, 4096 |
| Rutas CPU | `cpu_1h`, `cpu_2h`, `cpu_4h` |
| Ruta GPU | `metal` (MPS) |
| Repeticiones | `warmups=2`, `reps=5`, `bloques=1` |
| Semilla | 20261213 |
| Commit | `24c94b30524a86cdb0393b78018e3880882d1ca9` |
| Chip | Apple M5 |

Nota: el conjunto de tamaños incluye los bordes `N=2` y `N=17` además de los cuatro tamaños principales (`128/512/2048/4096`) medidos en Linux.

## 4. Resultados (medianas de 5 repeticiones)

Dos métricas de tiempo distintas: `host` es el tiempo de pared medido por el proceso (incluye envío del command buffer y espera); `GPU dev` es el tiempo de ejecución en el dispositivo (`gpuEndTime − gpuStartTime`). Para comparar rendimiento de cálculo se usa `GPU dev`.

| N | CPU 1h (ms) | CPU 2h (ms) | CPU 4h (ms) | GPU host (ms) | GPU dev (ms) | CPU 1h / GPU dev | CPU 4h / GPU dev | GB/s GPU dev | GB/s CPU 4h |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.00013 | 0.0095 | 0.01475 | 0.27396 | 0.00954 | 0.01× | 1.55× | — | — |
| 17 | 0.00013 | 0.0066 | 0.01121 | 0.31083 | 0.00992 | 0.01× | 1.13× | 0.13 | 0.12 |
| 128 | 0.00375 | 0.0085 | 0.01067 | 0.56042 | 0.01287 | 0.29× | 0.83× | 5.17 | 6.24 |
| 512 | 0.08400 | 0.0546 | 0.03267 | 0.67771 | 0.04537 | 1.85× | 0.72× | 23.20 | 32.23 |
| 2048 | 1.81271 | 0.9295 | 0.50171 | 0.66796 | 0.25412 | 7.13× | 1.97× | 66.08 | 33.47 |
| 4096 | 7.56779 | 3.8775 | 2.06325 | 1.11717 | 0.84262 | 8.98× | 2.45× | 79.68 | 32.54 |

Lectura:

- En `N ≤ 128` el tiempo `host` de GPU (0.27–0.56 ms) está dominado por el coste de envío y sincronización del command buffer, no por el cálculo; el tiempo `GPU dev` (~0.01 ms) es el indicativo.
- La GPU supera a la CPU de un hilo a partir de `N=512` (1.85×) y la ventaja crece con el tamaño: 7.13× en `N=2048`, 8.98× en `N=4096`.
- Frente a la CPU de 4 hilos la ventaja es menor (2.45× en `N=4096`), porque el OpenMP de 4 hilos ya alcanza 32.54 GB/s.
- El ancho de banda efectivo de la GPU crece con `N` hasta 79.68 GB/s, frente a 32.54 GB/s de la CPU con 4 hilos.

## 5. Limitaciones

- La comparación es **solo FP32**. No hay ruta GPU equivalente en FP64 dentro de este conjunto.
- El tiempo `host` de GPU no es comparable con el tiempo CPU: incluye la sobrecarga de despacho. Se reporta para documentar el coste total de la llamada, no como tiempo de cálculo.
- Para `N=2` y `N=17` las cifras de ancho de banda no son significativas (el volumen de datos es despreciable frente a la latencia de lanzamiento).
- ANE queda fuera de esta comparación: no forma parte de la ruta GEMV equivalente y no se ha atribuido en esta sesión.
- Los tiempos de Linux de `results/gemv/` corresponden a otra máquina y **no se mezclan** con los de esta tabla, obtenida íntegramente en el M5.

## 6. Evidencias

- `results/gemv-m5/gemv-qgfm776t/sesion.json` — commit, chip, semilla, hashes de entradas, ejecutables y referencias.
- `results/gemv-m5/gemv-qgfm776t/mediciones.csv` — 120 registros `n, ruta, rep, host_ns, gpu_command_buffer_ns, validacion, elementos_verificados, sha256_y`.
- `results/gemv-m5/gemv-qgfm776t/<N>-<ruta>.out` / `.err` — salida cruda de cada ejecución.
- `src/apple-gpu/gemv_mps.swift` — implementación GPU (MPS).
- `src/cpu/gemv_bench.cpp` — implementación CPU.
- `tools/piloto_gemv_m5.py` — script que genera entradas idénticas, ejecuta ambas rutas y valida elemento a elemento.
