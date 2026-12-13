# Análisis

Entradas: results/campana/tiempos-sEWlVr/mediciones.csv
Ejecuciones válidas: 70 de 70. Margen de ventaja: 5%. Bootstrap: 2000 remuestreos por bloques, semilla fija.

| Fichero | Contenido |
|---|---|
| cobertura.csv | qué se midió, qué falló y por qué, y la evidencia de cada ruta |
| resumen.csv | mediana y Q1–Q3 por bloques, GFLOP/s |
| latencia.svg, gflops.svg | figuras |

## Cruces

Una sola ruta: no hay pareja que comparar.

## Evidencia de cada ruta

| Ruta | N | Hardware observado | Evidencia |
|---|---|---|---|
| metal_gemm_fp16 (fp16) | 32, 64, 128, 256, 512, 1024, 2048 | sin_verificar | llamada_publica |

## Energía

Sin tabla de energía: N/D en todas las rutas.
