# Contraste de cifras con Yide

Las medianas se recalcularon desde los CSV crudos, sin usar `analisis.py`. GFLOP/s = 2N³ / t_ns.

## Comparación de BLIS de Yide

| Precisión | N | Convencional (ns) | aaplmx (ns) | Aceleración | GFLOP/s conv. | GFLOP/s aaplmx |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 17 | 3459 | 4708 | 0,73× | 2,84 | 2,09 |
| FP32 | 128 | 42 417 | 4333 | 9,79× | 98,88 | 967,99 |
| FP32 | 1536 | 54 346 875 | 4 056 792 | 13,40× | 133,36 | 1786,57 |
| FP64 | 17 | 834 | 2333 | 0,36× | 11,78 | 4,21 |
| FP64 | 128 | 69 583 | 12 750 | 5,46× | 60,28 | 328,97 |
| FP64 | 1536 | 108 967 208 | 15 584 042 | 6,99× | **66,51** | **465,08** |

Las seis aceleraciones y las dos cifras de GFLOP/s de FP64 N=1536 coinciden con [su tabla](../../yide-m5-20261211/comparacion_blis_amx.md). Son tres repeticiones de un solo proceso: no hay bloques, así que no llevan intervalo de confianza.

## Una fila de la campaña

`cpu_omp_10h`, FP32, N=256: 226 333 ns y 148,25 GFLOP/s, tanto en [resumen.csv](resumen.csv) como en el recálculo independiente. El [escalado de OpenMP](../../yide-m5-20261211/campana-2fXKqw/escalado_openmp.txt) publicado da 226,33 µs.
