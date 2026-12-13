# Turno de Emilio en el M5

Preparado sobre `d63507a` (PR #7 integrado). Se reutilizan las entradas, rutas, protocolos y análisis de la campaña del equipo. Las capturas FP32 recuperadas del piloto de Metal están en [A4](../docs/evidencias/a4-metal-fp32/README.md).

## 1. Entrega para Yide · B5

Desde `cap-apple-m5` en la nueva copia y con un commit que identifique el código:

```bash
bash tools/emilio_m5.sh gemv
```

Calcula `y = A × x` en FP32. Usa el código C++ de Yide en el M5 con 1, 2 y 4 hilos y la operación [MPSMatrixVectorMultiplication de Apple](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixvectormultiplication) en Metal. Cada ejecución recibe los mismos archivos por tamaño. Hay un control 2×2 con salida [-4, -18], un caso N=17 con posible relleno de fila y los cuatro tamaños de Yide (128, 512, 2048 y 4096). La referencia independiente suma productos enteros y aplica el factor de escala al final. Las entradas usan valores con signo exactamente representables. El programa comprueba cada elemento de salida.

Se esperan 24 combinaciones válidas y 120 filas de tiempo si todas pasan. En `results/gemv-m5/gemv-…/` quedan CSV, registros, metadatos de entrada y huellas SHA-256. En CPU el tiempo cubre el producto. En Metal `host_ns` incluye codificar, enviar y esperar con recursos preparados; `gpu_command_buffer_ns` cubre el intervalo de dispositivo cuando está disponible. Este es un piloto de un bloque y cinco repeticiones. La evidencia de A4 procede de otra operación, GEMM. El valor teórico de bytes útiles para GEMV es `4N² + 8N`, y el recuento convencional es `2N²` FLOPs.

Cuando salga «0 combinaciones con FALLO», revisa la carpeta anunciada, marca B5 al revisarla con Yide y comparte la rama con los datos:

```bash
git add -- results/gemv-m5/
git commit -m "Añade validación y mediciones GEMV FP32 en CPU y GPU del M5"
git push -u origin HEAD
```

## 2. Preparar A6 para Beatriz

```bash
bash tools/emilio_m5.sh preparar-a6
```

Se compila el CPU corregido de Yide, Accelerate y Metal. Se recuperan ambos ejecutables BLIS del M5 comprobando sus hashes contra los build.log publicados. Si moviste la sesión del 11 de diciembre, indica su nueva ubicación con `export M5_SESION="/ruta/a/la/sesion"`. Si se eliminaron sus binarios, conserva el aviso: se pueden reconstruir desde las dos revisiones de BLIS registradas en [yide_blis.sh](../results/yide-m5-20261211/yide_blis.sh), con el SDK y opciones del [registro de compilación](../results/yide-m5-20261211/README.md). Una recompilación lleva su propia huella y evidencia de atribución.

El control usa la configuración de Beatriz con N=32, un bloque y dos repeticiones. Para seguir deben aparecer `12 rutas válidas; 24 filas`. El control queda en `build-m5/controles/`. Si falla una ruta, revisar el stderr concreto en `medida/crudos`.

## 3. Campaña de tiempos

Usar la misma alimentación y el mismo modo de energía durante la serie. Cerrar Instruments, powermetrics y las tareas intensivas. Esperar a que el equipo esté en reposo. Desde `cap-apple-m5`, en la misma terminal:

```bash
mkdir -p results/campana
T_M5="$(mktemp -d "$PWD/results/campana/tiempos-XXXXXX")"
{ date; pmset -g batt; pmset -g custom; pmset -g therm; sysctl vm.swapusage; } > "$T_M5/estado-antes.txt"
caffeinate -i python3 tools/ejecutor.py --config tools/campana_m5.json --datos "$PWD/data/a6-final" --salida "$T_M5"
```

Al terminar deben existir el mensaje final, `mediciones.csv` y `sesion.json`. Mantener las filas fallidas y sus motivos. Cerrar la ficha y compartir la carpeta de tiempos para que Beatriz pueda empezar C6 mientras Emilio prepara la sesión de energía:

```bash
{ date; pmset -g batt; pmset -g therm; sysctl vm.swapusage; } > "$T_M5/estado-despues.txt"
cp data/a6-final/manifiesto_E1.json "$T_M5/"
python3 - "$T_M5" <<'PY'
import csv, json, sys
from collections import Counter
from pathlib import Path
p = Path(sys.argv[1])
s = json.loads((p/"sesion.json").read_text())
with (p/"mediciones.csv").open() as f:
    filas = list(csv.DictReader(f))
runs = {r["run_id"]: r["validacion"] for r in filas}
print("Ejecuciones:", len(runs), "Filas:", len(filas), "Validación por ejecución:", Counter(runs.values()))
print("Rutas omitidas:", s["rutas_omitidas"], "Carpeta:", p)
PY
git add -- "$T_M5"
git commit -m "Publica la campaña GEMM de tiempos del M5"
git push -u origin HEAD
```

Con la configuración integrada se esperan 840 ejecuciones (7 tamaños × 12 rutas × 10 bloques). Si están todas y todas producen cinco tiempos, habrá 4200 filas. FP16 tiene una sola ruta y por sí sola no permite comparar un cruce. Las etiquetas LLDB registran evidencia previa en los tamaños indicados. Core ML cuenta con un piloto independiente de atribución.

## 4. Campaña de energía

Abrir dos terminales en la misma copia del proyecto. En la **primera**, desde `cap-apple-m5`:

```bash
mkdir -p results/campana
E_M5="$(mktemp -d "$PWD/results/campana/energia-XXXXXX")"
printf 'En la segunda terminal ejecuta:\nsudo powermetrics -i 100 -s cpu_power,gpu_power,ane_power -o "%s/powermetrics.txt"\n' "$E_M5"
```

Copiar el comando impreso en la **segunda** terminal. Cuando esté grabando, iniciar la carga en la **primera**:

```bash
{ date; pmset -g batt; pmset -g custom; pmset -g therm; sysctl vm.swapusage; } > "$E_M5/estado-antes.txt"
caffeinate -i python3 tools/ejecutor.py --config tools/energia_m5.json --datos "$PWD/data/a6-final" --salida "$E_M5"
```

Dejar el Mac sin otras cargas. El ejecutor calibra las repeticiones, marca 20 segundos de reposo y lanza 30 procesos medidos (dos tamaños × cinco rutas FP32 × tres bloques). Al terminar el ejecutor esperar unos segundos y detener powermetrics con Ctrl+C en la **segunda** terminal. En la **primera**:

```bash
{ date; pmset -g batt; pmset -g therm; sysctl vm.swapusage; } > "$E_M5/estado-despues.txt"
cp data/a6-final/manifiesto_E1.json "$E_M5/"
python3 tools/energia.py --mediciones "$E_M5/mediciones.csv" --powermetrics "$E_M5/powermetrics.txt" --dominio CPU+GPU+ANE --salida "$E_M5/energia.csv"
```

Revisar el motivo de N/D y el número de ventanas válidas antes de informar eficiencias. El dominio es la potencia agregada CPU+GPU+ANE. Comprobar el tamaño del log antes de subir. Si es grande, conservarlo comprimido sin pérdida en la carpeta de entrega:

```bash
gzip "$E_M5/powermetrics.txt"
git add -- "$E_M5"
git commit -m "Publica ventanas de potencia y energía del M5"
git push -u origin HEAD
```

Para Beatriz, entregar ambas carpetas de campaña. En la versión actual `analisis.py` empareja energía con mediciones por `run_id`. Para figuras de latencia usar el CSV de tiempos. Para las de energía usar juntos `mediciones.csv` y `energia.csv` de la misma sesión de potencia, con un directorio de análisis distinto. El resto del flujo y las opciones de comparación están en [CAMPANA.md](CAMPANA.md).
