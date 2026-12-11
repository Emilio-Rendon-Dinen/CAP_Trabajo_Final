# C3 · Guion del piloto ANE (sesión en el M5)

Beatriz dirige la sesión y Emilio maneja el Mac. El objetivo es decidir, con evidencia, **en qué hardware se ejecuta de verdad el matmul** del modelo `gemm128.mlpackage` (FP16, n = 128, A y B como entradas). Para eso se compara la política `CPU_ONLY` con `CPU_AND_NE`. Que una política *pida* el Neural Engine no demuestra que se use: la tabla separa siempre lo **solicitado** de lo **observado**.

## Qué hay preparado

| Pieza | Para qué |
|---|---|
| Serie `ANE` de [`gen_entradas.py`](../tools/gen_entradas.py), manifiesto [`manifiesto_ANE.json`](../tests/entradas/manifiesto_ANE.json) | 7 entradas FP16 de 128×128. `par_ane_1` y `par_ane_2` tienen **la misma A y distinta B**; las demás son controles (identidad, permutación, cero, enteros con signo y aleatoria) |
| [`piloto_ane.py`](piloto_ane.py) `verificar` | Predice las 7 entradas con las dos políticas, guarda cada C, la comprueba con el verificador C2, comprueba que **cambiar B cambia C** y escribe la tabla y la ficha de la sesión |
| [`piloto_ane.py`](piloto_ane.py) `traza` | Repite predicciones de una entrada para capturarlas con Instruments y anota PID e instantes para enlazar la traza con su fila |

El flujo se ha probado en Windows con `--simular`, que sustituye Core ML por un cálculo en Python: 14 PASS y la comprobación de B en ambas políticas. Un modelo simulado que ignora B da `FALLO`, como debe. **Las llamadas reales a Core ML y a `MLComputePlan` no se han podido ejecutar fuera del Mac.** Si alguna falla, el script anota el error en la columna `plan_matmul` y sigue.

## Pasos de la sesión

Se trabaja desde `cap-apple-m5`, con el entorno `.venv-coreml` de [LEEME](LEEME.md).

1. **Datos de la sesión.** `python --version`, `pip show coremltools` y `sw_vers`. El script también los guarda en `sesion.json`.
2. **Entradas.** Hay que ver `OK: hashes idénticos`:
   `python tools/gen_entradas.py --serie ANE --out data/entradas --comparar tests/entradas/manifiesto_ANE.json`
3. **Corrección y cambio de B:** `python investigacion_m5/piloto_ane.py verificar`
   Hay que ver 14 líneas de corrección y 2 de «cambiar B cambia C», todas `PASS` (o `PASS_ACUM_FP16` en la aleatoria, que se anota pero no es un fallo). Si hay `FALLO`, se para aquí y se guarda la salida.
4. **Informe de Xcode.** Abrir el modelo en Xcode → pestaña *Performance* → crear un informe en el M5 con *All / CPU and Neural Engine* y otro con *CPU Only*. Hacer una captura o exportarlo a `results/ane/<sesión>/xcode_<politica>.*`. Apuntar en qué unidad aparece la operación `matmul`.
5. **Traza.** En Instruments, abrir la plantilla *Core ML*, añadir el instrumento *Neural Engine* si no está y adjuntarla al proceso o grabar todo el sistema. Lanzar:
   `python investigacion_m5/piloto_ane.py traza --politica CPU_AND_NE --repeticiones 2000`
   y grabar durante el intervalo que anuncia. Repetir con `--politica CPU_ONLY` como control. Guardar el `.trace` (o un extracto si es grande) y la línea JSON que imprime el script junto a la tabla.
6. **Rellenar la tabla** `results/ane/<sesión>/tabla_ane.csv`: las columnas `hardware_observado`, `evidencia_xcode` y `evidencia_traza`, según la regla siguiente.

## Regla para `hardware_observado`

| Valor | Cuándo |
|---|---|
| `ANE` | El informe de Xcode asigna `matmul` al Neural Engine **y** la traza muestra actividad del Neural Engine durante el intervalo de `CPU_AND_NE`, sin esa actividad en el control `CPU_ONLY` |
| `CPU` | El informe pone `matmul` en CPU, o la traza no muestra actividad del ANE con `CPU_AND_NE` |
| `mixto` | Parte del trabajo aparece en el ANE y parte en la CPU |
| `sin_confirmar` | Solo hay plan (`MLComputePlan` o el informe) **o** solo traza, pero no las dos cosas coherentes |

La columna `plan_matmul` (de `MLComputePlan`) es una **previsión** y no basta por sí sola. Un consumo agregado de energía tampoco basta.

## Decisión sobre la serie con B fija

- Si con `CPU_AND_NE` el `matmul` de dos entradas resulta `CPU` o `sin_confirmar`, se propone al equipo abrir la familia **B fija**, con el modelo y las entradas generadas con `--b-fija`. Se usa la misma B, la misma reutilización y la misma precarga en **todas** las rutas, en una serie aparte ([PROTOCOLO](PROTOCOLO.md#fase-1--qué-se-puede-atribuir-a-cada-unidad)). Exportar ese modelo lo puede hacer Yide en Linux.
- Si sale `ANE`, se sigue con la serie de B variable.
- Cualquier resultado, también «sin soporte demostrado», es un resultado válido y va a la tabla.

## Entrega

En `results/ane/<sesión>/` se guardan:
- `tabla_ane.csv`, rellenada.
- `sesion.json`, con versiones, commit y hash del modelo.
- Las C obtenidas.
- Los informes de Xcode.
- Las trazas o sus extractos, junto con la línea JSON de `traza`.
