# Comparación emparejada: BLIS convencional frente a BLIS aaplmx

> Análisis B6 · Datos del Apple M5, 11 de diciembre de 2026 · Trabajo realizado desde Linux sobre los CSV publicados.

## 1. Igualdad de condiciones

| Comprobación | BLIS convencional (`blis-cpu-QdRtIb`) | BLIS aaplmx (`blis-amx-gQFmck`) | Resultado |
|---|---|---|---|
| `manifiesto_E1.json` | contrato `c1-v1`, semilla `20261210`, SplitMix64 | idéntico (diff vacío) | Mismas entradas |
| `id` en `fp64_n1536.json` | `E1/aleatorio/n1536/fp64/lote1` | idéntico | Mismo caso |
| `veredicto` | `PASS` | `PASS` | Validación numérica correcta |
| `error_abs_max` | `3.219646771412954e-15` | idéntico | Misma precisión |
| `.err` hilos solicitados | `blis_threads_env=1` | `blis_threads_env=1` | Mismo número de hilos |

Los seis casos (FP32/FP64 × N=17/128/1536) usan entradas, precisión y hilos idénticos; la comparación es emparejada.

## 2. Medianas de tiempo y aceleración

Mediana de tres repeticiones por CSV. Aceleración = mediana convencional ÷ mediana aaplmx.

| Precisión | N | Convencional (ms) | aaplmx (ms) | Aceleración |
|---|---|---|---|---|
| FP32 | 17 | 0.003 | 0.005 | 0.73× |
| FP32 | 128 | 0.042 | 0.004 | 9.79× |
| FP32 | 1536 | 54.347 | 4.057 | 13.40× |
| FP64 | 17 | 0.001 | 0.002 | 0.36× |
| FP64 | 128 | 0.070 | 0.013 | 5.46× |
| FP64 | 1536 | 108.967 | 15.584 | 6.99× |

La variante aaplmx solo es más rápida a partir de N=128. En N=17 es más lenta: el coste de envío no se amortiza con una matriz tan pequeña.

## 3. Contraste de GFLOP/s

Fórmula: `GFLOP/s = 2N³ / t_ns` (1 FLOP/ns = 1 GFLOP/s).

Caso FP64, N=1536: `2 × 1536³ = 7,247,757,312` FLOPs.

- Convencional: `7,247,757,312 / 108,967,208 ns = 66.51 GFLOP/s`
- aaplmx: `7,247,757,312 / 15,584,042 ns = 465.08 GFLOP/s`

## 4. Registros de atribución

| Prueba | Ruta |
|---|---|
| LLDB, FP64 N=1536 (instrucción AMX_FMA64) | `blis-amx-gQFmck/fp64-n1536-fma-iuHZ87/lldb.txt` |
| Secuencia de paso de instrucción | `blis-amx-gQFmck/fp64-n1536-fma-iuHZ87/pasos.lldb` |
| Puntos de parada, seis combinaciones | `blis-amx-gQFmck/resumen_lldb_amx.txt` |
| LLDB por tamaño y precisión | `blis-{cpu-QdRtIb,amx-gQFmck}/fp{32,64}_n{17,128,1536}-lldb.txt` |
| Símbolos y enlace | `blis-amx-gQFmck/simbolos.txt`, `build.log` |

Rutinas alcanzadas en la variante aaplmx:

- FP32 N=17 y 128: `bli_sgemmsup_rv_aaplmx_mac_32x32mn`
- FP32 N=1536: `bli_sgemm_aaplmx_mac_32x32`
- FP64 N=128: `bli_dgemmsup_rv_aaplmx_mac_16x32mn`
- FP64 N=1536: `bli_dgemm_aaplmx_mac_32x16` — LLDB siguió una instrucción aritmética de la familia AMX_FMA64 hasta el siguiente paso.

La instrucción AMX_FMA64 se observó directamente solo en FP64 N=1536. En el resto de combinaciones la evidencia es la llegada al punto de parada dentro del kernel aaplmx, no el seguimiento de una instrucción individual.
