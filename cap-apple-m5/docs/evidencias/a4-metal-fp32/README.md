# A4 · Evidencia de ejecución en GPU con Metal/MPS

## Qué se comprobó

El piloto multiplica dos matrices de 256 × 256 en FP32 mediante el ejecutable `apple_mps`. En la grabación de Metal System Trace, la jerarquía de Metal muestra un comando de cómputo en el proceso `apple_mps` (PID 69846 en esta sesión). La pista de cómputo del dispositivo atribuye actividad de GPU al mismo proceso. En conjunto, estas observaciones documentan la ejecución en la GPU del Apple M5 durante el piloto.

## Cómo leer las capturas

1. En [la jerarquía del proceso](01-comando-metal.webp), desplegar `apple_mps → Frame 2003 → [0] Command Buffer 0` deja visible `[0] Compute Command 0`. La vista muestra 17,58 µs para esa entrada.
2. En [la pista Compute del dispositivo](02-compute-m5.webp), la tabla `GPU Channel Activity Summary (Frame)` contiene `Active → apple_mps (69846)`. La fila del proceso muestra los siguientes valores.

| Medida en Compute | Valor observado |
| --- | ---: |
| Recuento | 2003 |
| Duración activa acumulada | 43,79 ms |
| Duración mínima | 14,17 µs |
| Duración máxima | 358,04 µs |
| Latencia media CPU a GPU, según Instruments | 190,64 µs |

El recuento coincide con las 3 iteraciones de calentamiento y las 2000 repeticiones configuradas. La fila global incluye actividad de otros procesos. El valor de 43,79 ms agrega la actividad de cómputo atribuida a este proceso durante la grabación. Para comparar rendimiento entre implementaciones se usan las repeticiones individuales del protocolo con el mismo alcance de medida. Este piloto documenta la atribución a la GPU.

## Condiciones del registro

La sesión utilizó el ejecutable FP32 del piloto, tres calentamientos y 2000 repeticiones. La evidencia de esta carpeta procede de la grabación del 11 de diciembre. Para la campaña de tiempos se usa el [procedimiento del equipo](../../../investigacion_m5/CAMPANA.md) sin Instruments.
