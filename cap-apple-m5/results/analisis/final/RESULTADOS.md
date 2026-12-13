# Resultados finales de C5 y C6 · Apple M5 · 13 de diciembre de 2026

Producto de matrices cuadradas C = A × B, lote 1, entradas comunes del contrato C1. Todo se regenera con `bash tools/analisis_final.sh`.

| Sesión | Qué contiene | Validación |
|---|---|---|
| [Tiempos](../../campana/tiempos-sEWlVr/) | 12 rutas × 7 tamaños × 10 bloques × 5 repeticiones | 840 de 840 ejecuciones `PASS` |
| [Energía](../../campana/energia-K43nLI/) | 5 rutas FP32 × 2 tamaños × 3 bloques, unos 25 s por proceso | 30 de 30 `PASS`, ninguna N/D, cobertura del 92 % al 98 % |

## Tiempo en FP32 (mediana, µs)

| N | CPU 1 hilo (ikj) | OpenMP 10 hilos | BLIS convencional, 1 hilo pedido | BLIS aaplmx, 1 hilo pedido | Accelerate | GPU (Metal) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3,29 | 32,6 | 1,71 | 1,02 | **0,27** | 523 |
| 64 | 18,3 | 36,7 | 6,00 | 1,29 | **0,63** | 486 |
| 128 | 95,6 | 59,7 | 35,3 | 4,73 | **3,29** | 529 |
| 256 | 949 | 228 | 273 | 26,2 | **20,2** | 377 |
| 512 | 7471 | 1548 | 2072 | 173 | 170 | 689 |
| 1024 | 59 749 | 12 722 | 16 226 | 1281 | 1048 | 1747 |
| 2048 | 475 505 | 102 095 | 128 659 | 10 723 | 7996 | **4749** |

En negrita, la ruta que gana con claridad a todas las demás de la tabla. En N=512, Accelerate y aaplmx quedan a menos del 5 %. En N=1024, Accelerate y la GPU no se distinguen con 10 bloques.

## Cruces en FP32

| Comparación | Dictamen |
|---|---|
| CPU 1 hilo → OpenMP 10 hilos | Cruce estable entre N=64 y 128 |
| CPU 1 hilo → GPU | Cruce estable entre N=128 y 256 |
| BLIS convencional → OpenMP 10 hilos | Cruce estable entre N=128 y 256 |
| BLIS convencional → GPU | Cruce estable entre N=256 y 512 |
| OpenMP 10 hilos → GPU | Cruce estable entre N=256 y 512 |
| Accelerate → GPU | Sin cruce estable: la GPU solo gana en N=2048, el último tamaño medido (1,68×) |
| Accelerate frente a BLIS aaplmx | Sin cruce: Accelerate gana en todos los tamaños salvo N=512, indeterminado |

La GPU pierde en tamaños pequeños por el coste fijo de enviar el trabajo y esperar: en N=32 tarda unos 520 µs, de los que la GPU trabaja unos 15 µs (3 %). En N=2048 trabaja el 95 % del tiempo.

## FP64 y FP16

- **FP64.** Accelerate gana de N=32 a 128 y en 1024 y 2048. En N=256 no hay diferencia clara y en N=512 gana BLIS aaplmx (1,12×). En N=2048: Accelerate 523 GFLOP/s, aaplmx 472 y BLIS convencional 66,6.
- **FP16.** Solo está medida la GPU, así que no hay cruces. En N=2048 tarda 1,38 ms (12 454 GFLOP/s). No se compara con FP32 como si fuera el mismo trabajo, porque la precisión es distinta. Core ML no entró en la campaña.

## Energía (FP32, dominio CPU+GPU+ANE, mediana de 3 bloques)

| Ruta | J/producto, N=1024 | GFLOP/s/W | J/producto, N=2048 | GFLOP/s/W |
|---|---:|---:|---:|---:|
| GPU (Metal) | **0,0144** | 150 | **0,094** | 183 |
| Accelerate | 0,0187 | 115 | 0,155 | 111 |
| BLIS aaplmx | 0,0215 | 100 | 0,182 | 94 |
| BLIS convencional | 0,149 | 14,5 | 1,32 | 13,0 |
| OpenMP 10 hilos | 0,363 | 5,9 | 2,74 | 6,3 |

La GPU gasta menos que Accelerate en los tres bloques de ambos tamaños: un 23 % menos en N=1024 y un 39 % menos en N=2048. La potencia de las dos es parecida; la diferencia viene sobre todo de que la GPU acaba antes. El reposo consume 1,06 W y está incluido en estas cifras; sin él, ver `J_por_op_incremental` en [energia.csv](energia/energia.csv).

## Límites que hay que citar

1. **La GPU necesita calentar en N=1024.** En la sesión de tiempos, la primera repetición tarda 2,96 ms y la quinta 1,19 ms. Con carga sostenida, en la sesión de energía, baja a 0,80 ms y gana a Accelerate (1,06 ms). El punto en que conviene la GPU depende de si se lanza una petición suelta o muchas seguidas. La causa no se ha medido.
2. **Con batería y con mucho swap en uso.** El Mac estuvo a batería en las dos sesiones (del 74 % al 59 %) y tenía unos 8,6 GB de swap ocupados. No consta ningún aviso térmico.
3. **Qué hardware trabaja.** Accelerate no deja ver qué usa por dentro. La evidencia de la GPU y de BLIS viene de sesiones anteriores, no de esta campaña. El uso del Neural Engine sigue sin confirmar; en la sesión de energía marcó 0 W, pero ninguna de estas rutas lo pide.
4. **La energía es una estimación de `powermetrics`** para CPU, GPU y ANE. No es el consumo del portátil entero. En 1636 de 7984 muestras la GPU aparece dos veces con valores distintos; el agregado que se usa aquí cuadra siempre con la primera lectura (±1 mW).
5. **Los tres bloques de energía son pocos.** En N=2048 hay variación entre bloques: Accelerate va de 0,124 a 0,171 J y la GPU de 0,091 a 0,108 J.

## Contraste con Yide

BLIS en FP64 con N=1536 le dio 66,51 GFLOP/s (convencional) y 465,08 (aaplmx). En esta campaña, con N=2048, salen 66,56 y 472,14: coherentes, aunque el tamaño no es el mismo. Las dos cifras se recalcularon desde el CSV crudo sin usar `analisis.py`, y coinciden con [resumen.csv](fp64/resumen.csv).
