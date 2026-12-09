# Breve introducción a la parte B (CPU portátil)

> Para que A y C entiendan rápidamente el código entregado. Documento de acompañamiento de `cpu_bench.cpp` + `CMakeLists.txt`.

## 1. Qué es

**Un único archivo fuente, tres funciones, un ejecutable.** La opción `--impl` elige qué función se ejecuta:

| `--impl` | Qué hace | Por qué importa |
|---|---|---|
| `ijk` | Para cada `C[i,j]`, acumula sobre `k` | Acceso no contiguo a B; referencia de localidad |
| `ikj` | Para cada fila `i`, recorre `k` y después `j` consecutivo | Fila de C contigua →vectorizable |
| `omp` | Igual que `ikj` pero paraleliza solo el bucle exterior `i` | Cada hilo inicializa y escribe sus propias filas |

No hay tres archivos ni tres ejecutables: es el mismo binario con tres rutas internas.

## 2. CMakeLists.txt

- Estándar C++17.
- `find_package(OpenMP REQUIRED COMPONENTS CXX)` y enlace `OpenMP::OpenMP_CXX`.
- Objetivo: `cpu_bench`.
- Compilación Release (con `-O3`) para que el informe de vectorización sea representativo.

## 3. Compilación

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

```bash
cmake --build build --config Release
```

En el Mac, usa el LLVM de Homebrew y libomp (ver `README-B-CPU-ES.md`, sección de compilación).

## 4. Uso

```bash
./build/cpu_bench --impl omp --threads 2 --n 17 --a data/17/A.f32 --b data/17/B.f32 --out C.f32 --warmups 1 --reps 2
```

| Opción | Significado |
|---|---|
| `--impl` | `ijk` \| `ikj` \| `omp` |
| `--n` | Dimensión N de las matrices cuadradas |
| `--a`, `--b`, `--out` | Archivos binarios FP32, orden por filas, little-endian, `4*N*N` bytes cada uno |
| `--warmups` | Repeticiones de calentamiento (no se cronometran) |
| `--reps` | Repeticiones medidas |
| `--threads` | Hilos solicitados (solo `omp`) |

## 5. Formato de salida (acuerdo común)

- **stdout**: una fila por repetición medida, exactamente `rep,t_ns,gpu_ms` (tres campos, sin cabecera).
  - Segundo campo: tiempo entero en **nanosegundos**, sin decimales (según `PROTOCOLO.md`, fase 3).
  - En CPU, `gpu_ms` queda **vacío** (no se inventa un cero).
- **stderr**: diagnósticos; imprime `threads_requested=<valor pedido>` y `omp_threads=<valor real>`. El valor real puede ser menor si la máquina tiene menos núcleos.

**Frontera de medida**: el cronómetro cubre solo la multiplicación. La escritura de C ocurre una sola vez al final del bloque y la consumición antioptimización va después del cronómetro; los calentamientos no cuentan como muestras.

## 6. Notas para A

En el Mac, compila este mismo código con LLVM de Homebrew + libomp y obtendrás la línea base de CPU para A4. El ejecutable se usa tal cual: mismos archivos de entrada y mismo formato `rep,wall_ms,gpu_ms` que Accelerate y MPS. Para el barrido de hilos, ejecuta con `--impl omp` y distintos valores de `--threads`.

## 7. Notas para C

La interfaz y el formato de salida están fijos: `tools/run.py` puede invocar el binario por `subprocess` y parsear stdout directamente. Caso conocido para la prueba de corrección:

- A = `[[1,2],[3,4]]`, B = `[[5,6],[7,8]]`
- C esperada = `[[19,22],[43,50]]`

Las tres implementaciones deben dar exactamente esos cuatro valores en ese orden. El piloto ampliado (`investigacion_m5/piloto_cpu.py`) comprueba además N=17 con enteros pequeños de ambos signos: seis observaciones PASS entre dos tamaños y tres algoritmos.

La interfaz de opciones sigue siendo `--impl`, `--n`, `--a`, `--b`, `--out`, `--warmups`, `--reps` y `--threads`. El cambio de ms a ns no altera el número de campos: el ejecutor y el verificador pueden seguir parseando tres columnas.
