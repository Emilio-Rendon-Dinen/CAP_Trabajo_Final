# Análisis

Entradas: results/campana/tiempos-sEWlVr/mediciones.csv
Ejecuciones válidas: 560 de 560. Margen de ventaja: 5%. Bootstrap: 2000 remuestreos por bloques, semilla fija.

| Fichero | Contenido |
|---|---|
| cobertura.csv | qué se midió, qué falló y por qué, y la evidencia de cada ruta |
| resumen.csv | mediana y Q1–Q3 por bloques, GFLOP/s |
| cocientes.csv | T_ref/T_cand por tamaño con IC 95 % y ganador |
| cruces.csv | dictamen de cruce por pareja |
| latencia.svg, gflops.svg, cocientes.svg | figuras |

## Cruces

- **cpu_ikj_1h vs cpu_omp_2h** (fp32): sin cruce estable: cpu_omp_2h es el único que gana de forma sostenida; además, en un solo tamaño: N=32 gana cpu_ikj_1h
- **cpu_ikj_1h vs cpu_omp_4h** (fp32): sin cruce estable: cpu_omp_4h es el único que gana de forma sostenida; además, en un solo tamaño: N=32 gana cpu_ikj_1h
- **cpu_ikj_1h vs cpu_omp_10h** (fp32): cruce estable [64, 128] pasa a ganar cpu_omp_10h
- **cpu_ikj_1h vs blis_cpu_sgemm** (fp32): sin cruce estable: blis_cpu_sgemm es el único que gana de forma sostenida (censura inferior: la candidata ya gana en el primer tamaño)
- **cpu_ikj_1h vs blis_aaplmx_sgemm** (fp32): sin cruce estable: blis_aaplmx_sgemm es el único que gana de forma sostenida (censura inferior: la candidata ya gana en el primer tamaño)
- **cpu_ikj_1h vs accelerate_sgemm** (fp32): sin cruce estable: accelerate_sgemm es el único que gana de forma sostenida (censura inferior: la candidata ya gana en el primer tamaño)
- **cpu_ikj_1h vs metal_sgemm** (fp32): cruce estable [128, 256] pasa a ganar metal_sgemm
- **blis_cpu_sgemm vs cpu_omp_10h** (fp32): cruce estable [128, 256] pasa a ganar cpu_omp_10h
- **blis_cpu_sgemm vs blis_aaplmx_sgemm** (fp32): sin cruce estable: blis_aaplmx_sgemm es el único que gana de forma sostenida (censura inferior: la candidata ya gana en el primer tamaño)
- **blis_cpu_sgemm vs metal_sgemm** (fp32): cruce estable [256, 512] pasa a ganar metal_sgemm
- **cpu_omp_10h vs metal_sgemm** (fp32): cruce estable [256, 512] pasa a ganar metal_sgemm
- **accelerate_sgemm vs blis_aaplmx_sgemm** (fp32): sin cruce estable: accelerate_sgemm es el único que gana de forma sostenida
- **accelerate_sgemm vs metal_sgemm** (fp32): sin cruce estable: accelerate_sgemm es el único que gana de forma sostenida; además, en un solo tamaño: N=2048 gana metal_sgemm (último medido: haría falta uno mayor para saber si se mantiene)

## Evidencia de cada ruta

| Ruta | N | Hardware observado | Evidencia |
|---|---|---|---|
| accelerate_sgemm (fp32) | 32, 64, 128, 256, 512, 1024, 2048 | Accelerate, interno desconocido | llamada_publica |
| blis_aaplmx_sgemm (fp32) | 32, 64, 128, 256, 512, 1024, 2048 | kernel aaplmx | LLDB en N=17, 128 y 1536; AMX_FMA64 vista solo en FP64 N=1536 |
| blis_cpu_sgemm (fp32) | 32, 64, 128, 256, 512, 1024, 2048 | CPU, kernel armv8a | LLDB en N=17, 128 y 1536 |
| cpu_ikj_1h (fp32) | 32, 64, 128, 256, 512, 1024, 2048 | CPU | codigo_propio |
| cpu_omp_10h (fp32) | 32, 64, 128, 256, 512, 1024, 2048 | CPU | codigo_propio |
| cpu_omp_2h (fp32) | 32, 64, 128, 256, 512, 1024, 2048 | CPU | codigo_propio |
| cpu_omp_4h (fp32) | 32, 64, 128, 256, 512, 1024, 2048 | CPU | codigo_propio |
| metal_sgemm (fp32) | 32, 64, 128, 256, 512, 1024, 2048 | GPU | traza previa de A4 en N=256, no de esta tanda |

## Energía

Sin tabla de energía: N/D en todas las rutas.
