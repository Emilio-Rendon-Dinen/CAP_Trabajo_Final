# Análisis

Entradas: results/campana/tiempos-sEWlVr/mediciones.csv
Ejecuciones válidas: 210 de 210. Margen de ventaja: 5%. Bootstrap: 2000 remuestreos por bloques, semilla fija.

| Fichero | Contenido |
|---|---|
| cobertura.csv | qué se midió, qué falló y por qué, y la evidencia de cada ruta |
| resumen.csv | mediana y Q1–Q3 por bloques, GFLOP/s |
| cocientes.csv | T_ref/T_cand por tamaño con IC 95 % y ganador |
| cruces.csv | dictamen de cruce por pareja |
| latencia.svg, gflops.svg, cocientes.svg | figuras |

## Cruces

- **blis_cpu_dgemm vs blis_aaplmx_dgemm** (fp64): sin cruce estable: blis_aaplmx_dgemm es el único que gana de forma sostenida (censura inferior: la candidata ya gana en el primer tamaño)
- **blis_cpu_dgemm vs accelerate_dgemm** (fp64): sin cruce estable: accelerate_dgemm es el único que gana de forma sostenida (censura inferior: la candidata ya gana en el primer tamaño)
- **accelerate_dgemm vs blis_aaplmx_dgemm** (fp64): sin cruce estable: accelerate_dgemm es el único que gana de forma sostenida; además, en un solo tamaño: N=512 gana blis_aaplmx_dgemm

## Evidencia de cada ruta

| Ruta | N | Hardware observado | Evidencia |
|---|---|---|---|
| accelerate_dgemm (fp64) | 32, 64, 128, 256, 512, 1024, 2048 | Accelerate, interno desconocido | llamada_publica |
| blis_aaplmx_dgemm (fp64) | 32, 64, 128, 256, 512, 1024, 2048 | kernel aaplmx | LLDB en N=17, 128 y 1536; AMX_FMA64 vista solo en FP64 N=1536 |
| blis_cpu_dgemm (fp64) | 32, 64, 128, 256, 512, 1024, 2048 | CPU, kernel armv8a | LLDB en N=17, 128 y 1536 |

## Energía

Sin tabla de energía: N/D en todas las rutas.
