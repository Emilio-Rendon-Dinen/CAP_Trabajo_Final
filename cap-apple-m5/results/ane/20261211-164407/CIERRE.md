# Cierre del piloto de Beatriz · Apple M5 · 11 de diciembre de 2026

**Resultado con el modelo de dos entradas variables.** Las 14 predicciones evaluadas satisfacen la política numérica del proyecto. Ambas políticas superan la prueba de cambiar B y volver a B1. La atribución del producto al Neural Engine en las ejecuciones de Python queda **sin confirmar**.

## Para revisar en casa

1. Abrir [la tabla anotada](tabla_ane_anotada.csv). Cada fila identifica la entrada y la política habilitada. La [tabla original](tabla_ane.csv), [sesion.json](sesion.json) y las [salidas binarias C](C/) conservan los resultados del script. Los 12 casos con PASS y los 2 con PASS_ACUM_FP16 forman parte de un mismo piloto. El segundo veredicto identifica la tolerancia satisfecha; la precisión interna del acumulador sigue indeterminada.
2. Comparar [el informe de Xcode de las 16:47](evidencia_m5/capturas/xcode-1647.webp) con [el de las 17:01](evidencia_m5/capturas/xcode-1701.webp). Ambos muestran el rombo relleno bajo CPU para la operación producto. En el segundo aparece, además, el rombo marcado sin relleno bajo Neural Engine. El campo de configuración de los informes queda fuera del encuadre. Cualquier exportación que identifique la política puede incorporarse como evidencia adicional.
3. Abrir [el recuento y los intervalos](evidencia_m5/resumen_trazas.json). Hay dos trazas para par_ane_1, FP16, 128×128 y lote 1. Se usó el mismo hash de modelo durante 2000 predicciones por política. Cada subcarpeta contiene el índice, los dos XML exportados, el intervalo de Python y la traza original comprimida:
   - [CPU_ONLY](evidencia_m5/CPU_ONLY/). CPU es la única unidad autorizada por esta configuración. En la tabla anotada, la columna hardware_observado se refiere exclusivamente a la observación directa en las trazas de Python.
   - [CPU_AND_NE](evidencia_m5/CPU_AND_NE/). CPU y ANE están permitidos. Las dos exportaciones contienen cero filas. La actividad global del sistema y la duración del bucle de Python son insuficientes para atribuir matmul a una unidad. [Vista de Instruments](evidencia_m5/capturas/instruments-cpu-and-ne.webp).
4. Consultar [el contrato C1](../../../investigacion_m5/CONTRATO.md), [las huellas de ANE](evidencia_m5/hashes_ane.txt), [la verificación de E0](evidencia_m5/hashes_e0.txt) y [los controles C2 ejecutados en el Mac](evidencia_m5/controles_c2.txt). El generador, el verificador y las tablas se pueden utilizar desde Windows con Python. Las trazas completas se abren con Instruments en macOS; los XML, capturas y JSON están disponibles en cualquier plataforma.

## Alcance del cierre

| Entregable | Estado de esta sesión |
|---|---|
| C1 y C2 | Contrato y manifiestos de entradas, hashes verificados y controles del verificador. |
| C3 · B variable | Ejecutado con ambas políticas. Las comprobaciones de corrección y cambio de B pasan; las dos trazas no contienen eventos exportados en coreml-os-signpost ni ane-hw-intervals. |
| C3 · Decisión sobre B fija | El equipo aplaza la serie con B fija. Si se realiza, se medirá como experimento independiente. |
| C4–C6 | Fuera de este cierre. El ejecutor, el cálculo de energía y el análisis se desarrollaron en la rama feat/c4-c6-campana. Estos intervalos no son mediciones de GFLOP/s ni de energía. |

Los ficheros coreml.trace.zip se pueden descomprimir en macOS para abrirlos en Instruments. Si un ZIP se dividió por tamaño, concatenar las partes en el orden de la lista partes de resumen_trazas.json y verificar el SHA-256 del ZIP reconstruido. El archivo comprimido contiene la carpeta coreml.trace.
