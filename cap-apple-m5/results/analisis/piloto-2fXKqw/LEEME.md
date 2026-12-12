# Análisis

Entradas: results/yide-m5-20261211/campana-2fXKqw/mediciones.csv
Ejecuciones válidas: 42 de 42. Margen de ventaja: 5%. Bootstrap: 2000 remuestreos por bloques, semilla fija.

| Fichero | Contenido |
|---|---|
| cobertura.csv | qué se midió, qué falló y por qué, y la evidencia de cada ruta |
| resumen.csv | mediana y Q1–Q3 por bloques, GFLOP/s, energía |
| cocientes.csv | T_ref/T_cand por tamaño con IC 95 % y ganador |
| cruces.csv | dictamen de cruce por pareja |
| latencia.svg, gflops.svg, cocientes.svg | figuras |

## Cruces

- **cpu_ikj_1h vs cpu_omp_2h** (fp32): solo 2 tamaños medidos (hacen falta al menos 4): no se puede establecer ni descartar un cruce
- **cpu_ikj_1h vs cpu_omp_4h** (fp32): solo 2 tamaños medidos (hacen falta al menos 4): no se puede establecer ni descartar un cruce
- **cpu_ikj_1h vs cpu_omp_10h** (fp32): solo 2 tamaños medidos (hacen falta al menos 4): no se puede establecer ni descartar un cruce
- **cpu_ikj_1h vs accelerate_sgemm** (fp32): solo 2 tamaños medidos (hacen falta al menos 4): no se puede establecer ni descartar un cruce
- **cpu_ikj_1h vs metal_sgemm** (fp32): solo 2 tamaños medidos (hacen falta al menos 4): no se puede establecer ni descartar un cruce
- **accelerate_sgemm vs metal_sgemm** (fp32): solo 2 tamaños medidos (hacen falta al menos 4): no se puede establecer ni descartar un cruce

## Evidencia de cada ruta

| Ruta | N | Hardware observado | Evidencia |
|---|---|---|---|
| accelerate_sgemm (fp32) | 128, 256 | Accelerate, interno desconocido | llamada_publica |
| cpu_ikj_1h (fp32) | 128, 256 | CPU | codigo_propio |
| cpu_omp_10h (fp32) | 128, 256 | CPU | codigo_propio |
| cpu_omp_1h (fp32) | 128, 256 | CPU | codigo_propio |
| cpu_omp_2h (fp32) | 128, 256 | CPU | codigo_propio |
| cpu_omp_4h (fp32) | 128, 256 | CPU | codigo_propio |
| metal_sgemm (fp32) | 128, 256 | GPU confirmada en A4 para N=256 | traza previa A4 N=256; no se perfila esta tanda |

## Energía

Dominio CPU+GPU+ANE: 0 de 42 ejecuciones con energía, 42 N/D.
- N/D: sin cobertura: 0 muestras interiores, 0.00 s de 0.01 s (mínimo 5 muestras y 50%)
- N/D: sin cobertura: 0 muestras interiores, 0.00 s de 0.03 s (mínimo 5 muestras y 50%)
- N/D: sin cobertura: 0 muestras interiores, 0.00 s de 0.14 s (mínimo 5 muestras y 50%)
- N/D: sin cobertura: 0 muestras interiores, 0.00 s de 0.20 s (mínimo 5 muestras y 50%)
