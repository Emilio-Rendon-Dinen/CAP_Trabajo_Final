# C4–C6 · Cómo se lanza, se mide y se analiza la campaña

El recorrido completo es: **entradas (C1) → ejecutor (C4) → verificador (C2) → energía (C5) → análisis (C6)**. Todo usa solo la biblioteca estándar de Python, así que funciona igual en el Mac, en Linux y en Windows. Ninguna cifra de este documento procede del M5: las pruebas se han hecho con datos *fixture*, que están marcados y no pueden escribirse en `results/`.

## Requisito para cada ruta: la interfaz común

El ejecutor lanza cualquier ruta que acepte

```
<ejecutable> --impl I --n N --a A.bin --b B.bin --out C.bin --warmups W --reps R [--threads T]
```

Además, la ruta tiene que:
- escribir en stdout una línea `rep,t_ns,gpu_ns` por repetición (el tercer campo puede ir vacío);
- escribir en stderr sus diagnósticos como `clave=valor`;
- escribir C con el formato de [CONTRATO.md](CONTRATO.md).

`cpu_bench`, `blis_bench` y `apple_blas` ya cumplen todo esto. **La GPU (A4) y Core ML necesitan esa misma interfaz para entrar en la campaña**; Core ML puede hacerlo con un pequeño envoltorio en Python.

## C4 · Ejecutor: [`tools/ejecutor.py`](../tools/ejecutor.py)

```bash
python tools/ejecutor.py --config tools/campana_m5.json
```

- **Configuración** ([plantilla](../tools/campana_m5.json)). Indica serie, tamaños, bloques, warmups, repeticiones y rutas. Cada ruta lleva ejecutable, `impl`, hilos, dtype, acumulador y backend solicitado, observado y nivel de evidencia. La plantilla hay que revisarla con Emilio y Yide.
- **Orden de ejecución.** Para cada tamaño se ejecutan B bloques. En cada bloque, las rutas van en un orden aleatorio que se reproduce siempre igual (`semilla_orden`).
- **Validación de cada ejecución.** Se comprueban el código de salida, el formato y número de líneas de tiempo, que exista C y el veredicto del verificador C2. Las ejecuciones que fallan se quedan en el CSV con su motivo.
- **Qué se guarda** en `results/campana/<sesión>/`:
  - `mediciones.csv`: una fila por repetición, con los campos de la fase 4 del PROTOCOLO más los instantes de inicio y fin para la energía.
  - `sesion.json`: commit, si había cambios sin commit, versiones, hash de la configuración, del manifiesto y de cada ejecutable.
  - `crudos/`: el stdout y el stderr intactos de cada ejecución.
- **Pruebas sin Mac.** La campaña [`tests/fixtures/campana_fixture.json`](../tests/fixtures/campana_fixture.json) usa un programa falso con la misma interfaz. Las rutas correctas dan `PASS`, y las que transponen, fallan o imprimen mal los tiempos dan `FALLO` con su motivo.

## C5 · Energía: [`tools/energia.py`](../tools/energia.py)

1. En el Mac, en otra terminal, **antes** de lanzar el ejecutor y con al menos 10 s de reposo:
   `sudo powermetrics -i 100 -s cpu_power,gpu_power,ane_power -o results/campana/<sesión>/powermetrics.txt`
2. Lanzar el ejecutor con `reps_por_n` de modo que **cada proceso dure 20–30 s**. Las ejecuciones cortas salen N/D: es lo que pide el protocolo.
3. Calcular la energía:
   `python tools/energia.py --mediciones .../mediciones.csv --powermetrics .../powermetrics.txt --dominio CPU+GPU+ANE`

Cómo calcula:
- **Ventana interior.** Las cabeceras de `powermetrics` solo tienen resolución de 1 s y no dicen si marcan el inicio o el fin de la muestra. El script alinea las muestras con todas las cabeceras y usa solo las que quedan **enteramente** dentro de cada ejecución, con un margen igual a la incertidumbre del alineamiento.
- **Fórmulas.** E = Σ P·Δt (mW pasados a W); J/producto = P̄ · t_medio; GFLOP/s/W.
- **Reposo.** Con las muestras anteriores a la primera ejecución calcula también la potencia y la energía incrementales, por separado, y avisa si el incremento queda dentro del ruido.
- **N/D con motivo.** La fila sale N/D si el dominio falta, si la cobertura es menor del 50 % o de 5 muestras, o si la validación falló. Un hueco de muestras perdidas detiene el cálculo.
- **Dominio.** Se elige uno solo (CPU, GPU, ANE o el agregado CPU+GPU+ANE) y nunca se suma el agregado a sus partes.

[`tests/test_energia.py`](../tests/test_energia.py): 14/14 pruebas. Entre ellas están el **ejemplo exacto 2 W × 10 s = 20 J** (con el log en mW y en W), el flujo completo con valores conocidos, los rechazos y la lectura del log real `env/powermetrics_piloto.txt` (126, 48, 49, 86 y 69 mW).

## C6 · Análisis: [`tools/analisis.py`](../tools/analisis.py)

```bash
python tools/analisis.py --mediciones results/campana/<sesión>/mediciones.csv \
    --energia results/campana/<sesión>/energia_CPU_GPU_ANE.csv --salida results/analisis/<nombre>
```

Genera estos ficheros:
- `cobertura.csv`: qué se midió, qué falló y por qué, y la evidencia de cada ruta.
- `resumen.csv`: mediana y Q1–Q3 por bloques, GFLOP/s y energía.
- `cocientes.csv`: T_ref/T_cand con IC 95 % bootstrap por bloques.
- `cruces.csv`: el dictamen de cruce de cada pareja.
- Las figuras SVG de latencia, GFLOP/s, cocientes y energía, y un `LEEME.md` con el resumen.

Reglas que aplica:
- Cada bloque cuenta una vez.
- Hay ganador si el IC queda fuera de ±5 %.
- Un cruce es estable si el nuevo ganador se mantiene dos tamaños consecutivos. Se informa como intervalo [último tamaño del ganador anterior, primer tamaño del nuevo], o bien como «sin cruce», «censura inferior» o «varios cruces».
- No mezcla datos fixture con datos reales ni dominios de energía distintos.
- Es determinista: los mismos CSV dan ficheros idénticos.

[`tests/test_analisis.py`](../tests/test_analisis.py): 11/11 pruebas con una campaña sintética de cruce conocido (n ≈ 130). El análisis da el intervalo **[64, 256]**, deja N = 128 como indeterminado, detecta la censura inferior, excluye el bloque fallido y produce dos veces exactamente los mismos ficheros.

## Pruebas

```bash
python tests/controles_verificador.py     # C2: 25/25
python tests/test_energia.py              # C5: 14/14
python tests/test_analisis.py             # C6: 11/11
python tools/ejecutor.py --config tests/fixtures/campana_fixture.json   # C4 de principio a fin
```

## Lo que no se ha podido probar sin el Mac

- Ejecutar `cpu_bench` y `apple_blas` reales desde el ejecutor. El formato es el mismo que el del programa falso, pero no se ha comprobado con los binarios.
- Un log de `powermetrics` con `-i 100` y carga sostenida. El script lee el formato del piloto, pero solo tiene 5 muestras en reposo.
- Gráficas y cruces con datos reales: hasta la campaña, solo hay datos fixture.
- El análisis de GEMV y SAXPY (series E3 y E4) no está hecho: el generador aún no produce vectores.
