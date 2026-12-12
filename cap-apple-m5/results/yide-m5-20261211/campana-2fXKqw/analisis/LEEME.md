# Análisis 

Entradas: /Users/emiliorendon/Documents/CAP-M5-hhjOvS/entrega/campana-2fXKqw/mediciones.csv
Ejecuciones válidas: 42 de 42. Margen de ventaja: 5%. Bootstrap: 2000 remuestreos por bloques, semilla fija.

| Fichero | Contenido |
|---|---|
| cobertura.csv | qué se midió, qué falló y por qué, y la evidencia de cada ruta |
| resumen.csv | mediana y Q1–Q3 por bloques, GFLOP/s |
| cocientes.csv | T_ref/T_cand por tamaño con IC 95 % y ganador |
| cruces.csv | dictamen de cruce por pareja |
| latencia.svg, gflops.svg, cocientes.svg | figuras |

## Cruces

- **cpu_ikj_1h vs metal_sgemm** (fp32): sin ganador sostenido dos tamaños: sin cruce estable
