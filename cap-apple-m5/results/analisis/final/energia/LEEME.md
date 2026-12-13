# Análisis

Entradas: results/campana/energia-K43nLI/mediciones.csv
Ejecuciones válidas: 30 de 30. Margen de ventaja: 5%. Bootstrap: 2000 remuestreos por bloques, semilla fija.

| Fichero | Contenido |
|---|---|
| cobertura.csv | qué se midió, qué falló y por qué, y la evidencia de cada ruta |
| resumen.csv | mediana y Q1–Q3 por bloques, GFLOP/s, energía |
| cocientes.csv | T_ref/T_cand por tamaño con IC 95 % y ganador |
| cruces.csv | dictamen de cruce por pareja |
| latencia.svg, gflops.svg, cocientes.svg, energia.svg, eficiencia.svg | figuras |

## Cruces

- **accelerate_sgemm vs blis_aaplmx_sgemm** (fp32): solo 2 tamaños medidos (hacen falta al menos 4): no se puede establecer ni descartar un cruce
- **accelerate_sgemm vs blis_cpu_sgemm** (fp32): solo 2 tamaños medidos (hacen falta al menos 4): no se puede establecer ni descartar un cruce
- **accelerate_sgemm vs cpu_omp_10h** (fp32): solo 2 tamaños medidos (hacen falta al menos 4): no se puede establecer ni descartar un cruce
- **accelerate_sgemm vs metal_sgemm** (fp32): solo 2 tamaños medidos (hacen falta al menos 4): no se puede establecer ni descartar un cruce

## Evidencia de cada ruta

| Ruta | N | Hardware observado | Evidencia |
|---|---|---|---|
| accelerate_sgemm (fp32) | 1024, 2048 | Accelerate, interno desconocido | llamada_publica |
| blis_aaplmx_sgemm (fp32) | 1024, 2048 | kernel aaplmx | LLDB en N=17, 128 y 1536; AMX_FMA64 vista solo en FP64 N=1536 |
| blis_cpu_sgemm (fp32) | 1024, 2048 | CPU, kernel armv8a | LLDB en N=17, 128 y 1536 |
| cpu_omp_10h (fp32) | 1024, 2048 | CPU | codigo_propio |
| metal_sgemm (fp32) | 1024, 2048 | GPU | traza previa de A4 en N=256, no de esta tanda |

## Energía

Dominio CPU+GPU+ANE: 30 de 30 ejecuciones con energía, 0 N/D.
