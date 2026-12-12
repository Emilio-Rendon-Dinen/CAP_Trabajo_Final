# C4–C6 · Cómo se lanza, se mide y se analiza la campaña

El recorrido completo es: **entradas (C1) → ejecutor (C4) → verificador (C2) → energía (C5) → análisis (C6)**. Todo usa solo la biblioteca estándar de Python, así que funciona igual en el Mac, en Linux y en Windows. Las pruebas usan datos *fixture*, que están marcados y no pueden escribirse en `results/`. El recorrido ya se usó con binarios reales en el piloto del M5 del 11 de diciembre; falta la campaña completa.

## Requisito para cada ruta: la interfaz común

El ejecutor lanza cualquier ruta que acepte

```
<ejecutable> --impl I --n N --a A.bin --b B.bin --out C.bin --warmups W --reps R [--threads T]
```

Además, la ruta tiene que:
- escribir en stdout una línea `rep,t_ns,gpu_ns` por repetición (el tercer campo puede ir vacío);
- escribir en stderr sus diagnósticos como `clave=valor`;
- escribir C con el formato de [CONTRATO.md](CONTRATO.md).

`cpu_bench`, `blis_bench`, `apple_blas` y `apple_mps` cumplen todo esto. Core ML no tiene esa interfaz y no entra en la campaña.

## C4 · Ejecutor: [`tools/ejecutor.py`](../tools/ejecutor.py)

```bash
python tools/ejecutor.py --config tools/campana_m5.json    # tiempos, serie E1 completa
```

Los ejecutables se esperan en `build-m5/`: `cpu_bench`, `apple_blas` y `apple_mps` se compilan como en [`sesion.sh`](../results/yide-m5-20261211/sesion.sh), y los dos `blis_bench` de [`yide_blis.sh`](../results/yide-m5-20261211/yide_blis.sh) se copian como `blis_bench_cpu` y `blis_bench_aaplmx`. Si falta alguno, el ejecutor lo dice y no empieza; con `--omitir-ausentes` sigue sin esas rutas y lo anota en `sesion.json`.


- **Configuración** ([plantilla](../tools/campana_m5.json)). Indica serie, tamaños, bloques, warmups, repeticiones y rutas. Cada ruta lleva ejecutable, `impl`, hilos, dtype, acumulador y backend solicitado, observado y nivel de evidencia.
- **Orden de ejecución.** Para cada tamaño se ejecutan B bloques. En cada bloque, las rutas van en un orden aleatorio que se reproduce siempre igual (`semilla_orden`).
- **Validación de cada ejecución.** Se comprueban el código de salida, el formato y número de líneas de tiempo, que exista C y el veredicto del verificador C2. Las ejecuciones que fallan se quedan en el CSV con su motivo.
- **Hilos.** `hilos_solicitados` es la petición. `hilos_observados` solo se rellena con el equipo que mide OpenMP. En BLIS el ejecutor fija `BLIS_NUM_THREADS` y deja los observados vacíos, porque nadie los mide.
- **Qué se guarda** en `results/campana/<sesión>/`:
  - `mediciones.csv`: una fila por repetición, con los campos de la fase 4 del PROTOCOLO más los instantes de inicio y fin para la energía.
  - `sesion.json`: commit, si había cambios sin commit, versiones, hash de la configuración, del manifiesto y de cada ejecutable.
  - `crudos/`: el stdout y el stderr intactos de cada ejecución.
- **Pruebas sin Mac.** La campaña [`tests/fixtures/campana_fixture.json`](../tests/fixtures/campana_fixture.json) usa un programa falso con la misma interfaz. Las rutas correctas dan `PASS`, y las que transponen, fallan o imprimen mal los tiempos dan `FALLO` con su motivo.

## C5 · Energía: [`tools/energia.py`](../tools/energia.py)

1. En el Mac, en otra terminal, **antes** de lanzar el ejecutor:
   `sudo powermetrics -i 100 -s cpu_power,gpu_power,ane_power -o powermetrics.txt`
2. Lanzar la sesión de energía, separada de la de tiempos:
   `python tools/ejecutor.py --config tools/energia_m5.json`
   Primero calibra cuántas repeticiones hacen falta para que **cada proceso dure unos 25 s**, después espera 20 s de reposo y luego mide. El CSV lleva una fila por proceso con el tiempo medio.
3. Parar `powermetrics` con Ctrl+C, mover `powermetrics.txt` a `results/campana/<sesión>/` y calcular:
   `python tools/energia.py --mediciones .../mediciones.csv --powermetrics .../powermetrics.txt --dominio CPU+GPU+ANE`

Cómo calcula:
- **Ventana interior.** Las cabeceras de `powermetrics` solo tienen resolución de 1 s y no dicen si marcan el inicio o el fin de la muestra. El script usa solo las muestras que, en cualquiera de los dos casos, caen enteras dentro de la ejecución. Se pierde algo más de 1 s en cada extremo.
- **Fórmulas.** E = Σ P·Δt (mW pasados a W); J/producto = P̄ · t_medio; GFLOP/s/W.
- **Reposo.** Con las muestras de la ventana de reposo de `sesion.json` (o, si no está, las anteriores a la primera ejecución) calcula también la potencia y la energía incrementales, por separado, y avisa si el incremento queda dentro del ruido.
- **N/D con motivo.** La fila sale N/D si el dominio falta, si la cobertura es menor del 50 % o de 5 muestras, o si la validación falló. Si se pierden muestras, baja la cobertura.
- **Dominio.** Se elige uno solo (CPU, GPU, ANE o el agregado CPU+GPU+ANE) y nunca se suma el agregado a sus partes.

[`tests/test_energia.py`](../tests/test_energia.py): 15/15 pruebas. Entre ellas están el **ejemplo exacto 2 W × 10 s = 20 J** (con el log en mW y en W), el flujo completo con valores conocidos, los rechazos y la lectura del log real `env/powermetrics_piloto.txt` (126, 48, 49, 86 y 69 mW).

## C6 · Análisis: [`tools/analisis.py`](../tools/analisis.py)

```bash
python tools/analisis.py --mediciones results/campana/<sesión>/mediciones.csv \
    --energia results/campana/<sesión>/energia_CPU_GPU_ANE.csv --salida results/analisis/<nombre>
```

Genera estos ficheros:
- `cobertura.csv`: qué se midió, qué falló y por qué, y la evidencia de cada ruta.
- `resumen.csv`: mediana y Q1–Q3 por bloques, GFLOP/s, parte del tiempo que está la GPU trabajando y energía.
- `cocientes.csv`: T_ref/T_cand con IC 95 % bootstrap por bloques.
- `cruces.csv`: el dictamen de cruce de cada pareja.
- Las figuras SVG de latencia, GFLOP/s, cocientes y energía, y un `LEEME.md` con los cruces, la evidencia de cada ruta y la cobertura de energía.

La campaña tiene tres precisiones y más rutas que colores: conviene lanzar el análisis una vez por precisión, con `--dtype fp32` o `--dtype fp64`.

Reglas que aplica:
- Cada bloque cuenta una vez.
- Hay ganador si el IC queda fuera de ±5 % y hay al menos 3 bloques. Con menos de 4 tamaños no se dictamina ningún cruce.
- Un cruce es estable si el nuevo ganador se mantiene dos tamaños consecutivos. Se informa como intervalo [último tamaño del ganador anterior, primer tamaño del nuevo], o bien como «sin cruce», «censura inferior» o «varios cruces».
- No mezcla datos fixture con datos reales ni dominios de energía distintos.
- Es determinista: los mismos CSV dan ficheros idénticos.

[`tests/test_analisis.py`](../tests/test_analisis.py): 11/11 pruebas con una campaña sintética de cruce conocido (n ≈ 130). El análisis da el intervalo **[64, 256]**, deja N = 128 como indeterminado, detecta la censura inferior, excluye el bloque fallido y produce dos veces exactamente los mismos ficheros.

## Pruebas

```bash
python tests/controles_verificador.py     # C2: 25/25
python tests/test_ejecutor.py             # C4: 8/8
python tests/test_energia.py              # C5: 15/15
python tests/test_analisis.py             # C6: 11/11
python tools/ejecutor.py --config tests/fixtures/campana_fixture.json   # C4 de principio a fin
```

## Estado con datos del M5

| Parte | Hecho | Falta |
|---|---|---|
| C4 | 42 ejecuciones reales del piloto, todas `PASS` | Lanzar `campana_m5.json` completo (7 tamaños × 10 bloques) |
| C5 | [Tabla del piloto](../results/analisis/piloto-2fXKqw/energia.csv): 42 filas N/D, porque ningún registro de `powermetrics` publicado cubre esa sesión | Una sesión con `energia_m5.json` |
| C6 | [Análisis del piloto](../results/analisis/piloto-2fXKqw/LEEME.md) y [contraste con Yide](../results/analisis/piloto-2fXKqw/CONTRASTE.md) | Figuras y cruces con la campaña completa |

Sin probar en el Mac: las opciones añadidas después del piloto (calibración, reposo, BLIS dentro del ejecutor) solo se han probado con el programa falso, y `energia.py` no ha visto todavía un log real con carga sostenida. El análisis de GEMV y SAXPY no está hecho.

El análisis del piloto se regenera, desde `cap-apple-m5`, con:

```bash
python tools/energia.py --mediciones results/yide-m5-20261211/campana-2fXKqw/mediciones.csv --powermetrics env/powermetrics_piloto.txt --salida results/analisis/piloto-2fXKqw/energia.csv
python tools/analisis.py --mediciones results/yide-m5-20261211/campana-2fXKqw/mediciones.csv --energia results/analisis/piloto-2fXKqw/energia.csv --comparar cpu_ikj_1h cpu_omp_2h --comparar cpu_ikj_1h cpu_omp_4h --comparar cpu_ikj_1h cpu_omp_10h --comparar cpu_ikj_1h accelerate_sgemm --comparar cpu_ikj_1h metal_sgemm --comparar accelerate_sgemm metal_sgemm --salida results/analisis/piloto-2fXKqw
```
