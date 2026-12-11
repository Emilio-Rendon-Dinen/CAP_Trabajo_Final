# Sesión presencial en el Apple M5

## Abrir la sesión

Desde el directorio habitual `cap-apple-m5` del Mac, en una misma terminal:

```bash
export M5_SESION="$(mktemp -d "$HOME/Documents/CAP-M5-XXXXXX")"
unzip -n "$HOME/Downloads/Sesion_equipo_M5.zip" -d "$M5_SESION/kit"
export KIT_M5="$M5_SESION/kit"
bash "$KIT_M5/sesion.sh" inicio
```

Guardar la ruta impresa por `echo "$M5_SESION"`. Para reabrir la terminal, volver a exportar esa ruta y `KIT_M5="$M5_SESION/kit"`. El comando crea un worktree separado a partir de main en `148ebc7` y copia allí tres scripts de Beatriz desde `1e93f5d`. Los SHA completos y hashes quedan en `entrega/entorno.txt`. Conservar la copia de trabajo hasta terminar y el proyecto original para recuperar material local de A4. El primer control debe imprimir siete entradas y «OK: hashes idénticos». Si hay una discrepancia, guardar el error e identificar la versión del generador y del manifiesto.

## 1. Beatriz dirige la comprobación de Core ML

Emilio opera el Mac. Yide anota modelo, forma, tipos, política y resultado. Se usa el modelo publicado de dos entradas variables, lote 1, 128×128 FP16.

```bash
bash "$KIT_M5/sesion.sh" ane
```

Este paso requiere un Python arm64 con coremltools. Si ya hay un entorno funcional, exportar antes `PY_M5_COREML="$PWD/.venv-coreml/bin/python"` desde el proyecto original. Si no se indica uno, el guion crea un entorno con Python 3.12 y coremltools 9.0. Si falta Python 3.12, se puede instalar con `brew install python@3.12` y repetir. El mensaje de una biblioteca de conversión opcional solo requiere intervención si la predicción falla. Conservar el error exacto ante un fallo de carga o predicción.

Revisar 14 verificaciones (7 entradas × 2 políticas) y las dos comprobaciones B1 → B2 → B1. Un `PASS_ACUM_FP16` conserva su etiqueta: el error satisface la cota más amplia; no identifica físicamente el acumulador. El CSV, `sesion.json` y las matrices C se crean bajo `repo/cap-apple-m5/results/ane/<sesión>/`. Parar la interpretación de rendimiento ante un FALLO. Si el log conserva la corrección y falla solo la consulta de MLComputePlan, puede seguirse con Xcode e Instruments.

### Atribución por operación

1. Abrir la copia exacta del modelo con `open -a Xcode "$M5_SESION/repo/cap-apple-m5/investigacion_m5/gemm128.mlpackage"`. En Performance elegir el propio Mac, generar un informe para CPU Only y otro para CPU and Neural Engine. Guardar la captura o exportación de cada informe en la carpeta de la sesión ANE. Mostrar el nombre de la operación de multiplicación o de su operación compilada equivalente y la unidad indicada. Si Xcode solo ofrece otra política, anotar la diferencia y evitar usarla como evidencia equivalente.
2. Cerrar otras cargas de cómputo. En la terminal ejecutar una grabación por vez:
   ```bash
   bash "$KIT_M5/sesion.sh" traza CPU_ONLY
   bash "$KIT_M5/sesion.sh" traza CPU_AND_NE
   ```
   Abrir los dos `coreml.trace` cuya ruta imprime el guion. Localizar la predicción del proceso Python y el intervalo del JSON de su ejecución. Revisar la pista Core ML y la actividad Neural Engine. Si la plantilla de ese Xcode no contiene la pista necesaria, repetir desde Instruments con la plantilla Core ML y añadir Neural Engine si está disponible. Con el Python utilizado antes, ejecutar `investigacion_m5/piloto_ane.py traza --politica CPU_AND_NE --entrada par_ane_1 --espera 20 --repeticiones 2000` desde la carpeta del proyecto de sesión; repetir el control CPU_ONLY. El PID del intérprete cambia en cada grabación.
3. Guardar un extracto o captura identificable de cada política en la carpeta de la sesión ANE, con la línea de tiempo, el proceso y los nombres de las pistas. Las trazas completas se conservan junto a los originales en el Mac. Si hace falta compartirlas enteras, revisarlas primero y copiar las seleccionadas a entrega.
4. Beatriz completa `hardware_observado`, `evidencia_xcode` y `evidencia_traza` en la tabla. Etiquetar ANE cuando el mapa de la operación concuerde con actividad de ANE vinculada a la predicción en el contraste con CPU_ONLY. Una pista vacía, una política permitida, un porcentaje de uso o el plan por sí solos dejan la atribución sin confirmar. Identificar con precisión la entrada trazada (par_ane_1); para otras filas separar inferencia por mismo modelo/forma/política de observación directa. Un resultado negativo reproducible para B variable también es un entregable.

## 2. Yide y Beatriz recogen las primeras mediciones compatibles

```bash
bash "$KIT_M5/sesion.sh" cpu
```

El guion recompila en el Mac la CPU de Yide con LLVM y libomp de Homebrew, Accelerate y Metal con Xcode. Conserva los comandos de compilación. Primero prueba la CPU con ijk, ikj y OpenMP a 2×2 y 17×17. Después usa el ejecutor y el verificador de Beatriz con entradas idénticas en FP32 a 128 y 256. Compara ikj a un hilo, OpenMP a 1/2/4/10 hilos, Accelerate por defecto y Metal. Son tres bloques en orden aleatorio reproducible y tres repeticiones por ruta y tamaño. Deben revisarse las 126 filas, validación, hilos y tiempos positivos. El log de OpenMP registra los hilos observados en la región de comprobación de la aplicación. La observación de GPU con Instruments de A4 fue para N=256 en otra sesión.

El directorio `entrega/campana-…/` incluye `mediciones.csv`, manifiesto, `sesion.json`, los registros originales y `analisis/`. El campo `t_ns` es el tiempo de la aplicación definido por el ejecutable; `gpu_ns` corresponde al intervalo del command buffer cuando está disponible. Esta serie es un piloto para interoperabilidad y gráficos preliminares. Repetir el protocolo de A6 para presentar puntos de cruce. Revisar cualquier FALLO en `crudos/`. Las mediciones reales se ejecutan sin Instruments, fuera de compilaciones y con condiciones de alimentación registradas.

## 3. Yide dirige BLIS convencional y el port aaplmx

Usar una compilación y una sesión a la vez, especialmente durante el cronometraje.

```bash
bash "$KIT_M5/yide_blis.sh" cpu
bash "$KIT_M5/yide_blis.sh" amx
```

El primer guion invocado con `cpu` usa el BLIS oficial en el SHA de `env/pc-b.md` y la configuración explícita `firestorm`, que registra kernels ARMv8; se estudia como alternativa de CPU en este M5. La configuración es una selección de software y no identifica la microarquitectura del M5. El modo `amx` intenta compilar el port histórico en `ac36b825` con configuración `aaplmx`. Se instala cada variante en un prefijo privado, se enlaza un archivo estático específico con el mismo C++ de Yide y se guardan revisiones, símbolos, enlace y hashes. Cada variante produce una carpeta nueva. Un error de compilación debe conservarse incluso si la otra variante funciona. Puede llevar más tiempo que el piloto de Core ML.

La serie comienza con un hilo BLIS y SGEMM/DGEMM a N=17, 128 y 1536. N=17 cubre bordes. N=1536 supera los umbrales de 1201 (SGEMM) y 810 (DGEMM) que declara esta revisión del port para estos ejes. El despacho real se comprueba en cada caso. El verificador común comprueba toda C en 17 y 128; para 1536 usa la muestra reproducible del protocolo. En BLIS convencional, para N=128 se repite con peticiones de 1, 2, 4 y 10 hilos sobre el mismo binario y las mismas entradas. La variable de entorno fija la petición. Registrar como desconocido el número de trabajadores efectivamente activos si no se midió. El barrido OpenMP del paso 2 es otra ruta.

**Cómo leer B4.** Un `*_lldb.txt` debe mostrar una parada real, con backtrace dentro de un microkernel adecuado. `breakpoint set` o una mera lista de símbolos es insuficiente. Relacionar el PC y el desensamblado con el cuerpo del kernel y su rama ejecutada, incluyendo el bloque de operaciones matriciales. Si el primer PC cae en el prólogo, en LLDB avanzar hasta una de esas instrucciones y conservar PC, pila e instrucción alcanzada. Si solo se puede probar entrada a la rutina, documentar exactamente eso y dejar sin confirmar el uso efectivo de AMX. Los nombres del script original `amx_probe.sh` son abreviados. Por ejemplo, la revisión del port registra `bli_sgemm_aaplmx_mac_32x32` y también la ruta pequeña `bli_sgemmsup_rv_aaplmx_mac_32x32mn`. Para DGEMM deben usarse los ficheros FP64. El texto fijo `kernel_contract=...` del programa no demuestra ningún backend.

Para cada combinación, Yide entrega tamaño, precisión, variante, SHA de biblioteca/binario, validación, kernel alcanzado, archivo de evidencia y dictamen. Si hay error del port o del depurador, guardar la última línea de error y el log. La ficha de capacidades SME, Accelerate y los resultados de Linux sirven como contexto y no atribuyen AMX en el M5. Las tres repeticiones de tiempo se recogen en un proceso separado del depurador.

## 4. Si hay tiempo, dar a Beatriz un piloto de energía con carga sostenida

Usar una sola ruta conocida con validación positiva. La secuencia siguiente usa CPU ikj a N=256 y ajusta repeticiones a partir de los tiempos reales del paso 2. Hacerla sin Instruments ni otros ensayos concurrentes. Anotar alimentación, modo de energía y disposición térmica en un fichero de notas.

```bash
export M5_ENERGIA="$(mktemp -d "$M5_SESION/entrega/energia-XXXXXX")"
python3 - "$M5_SESION" "$M5_ENERGIA" <<'PY'
import csv, json, math, statistics, sys
from pathlib import Path
sesion, destino=map(Path,sys.argv[1:])
csvs=sorted((sesion/"entrega").glob("campana-*/mediciones.csv"),key=lambda p:p.stat().st_mtime)
with csvs[-1].open() as f:
    ns=[int(r["t_ns"]) for r in csv.DictReader(f) if r["ruta"]=="cpu_ikj_1h" and r["n"]=="256" and r["validacion"]=="PASS"]
cfg=json.loads((sesion/"kit/campana_piloto.json").read_text())
cfg.update(nombre="energia-piloto-cpu",tamanos=[256],bloques=1,reps=math.ceil(25e9/statistics.median(ns)))
cfg["rutas"]=[r for r in cfg["rutas"] if r["nombre"]=="cpu_ikj_1h"]
(destino/"config.json").write_text(json.dumps(cfg,indent=2))
PY
echo "$M5_ENERGIA"
```

Abrir una segunda terminal. En la orden siguiente, sustituir RUTA por la carpeta completa que acaba de mostrarse. Iniciar el muestreo y esperar al menos diez segundos de reposo antes de lanzar la carga.

```bash
sudo powermetrics -i 100 -s cpu_power,gpu_power,ane_power -o "RUTA/powermetrics.txt"
```

En la primera terminal:

```bash
cd "$M5_SESION/repo/cap-apple-m5"
python3 tools/ejecutor.py --config "$M5_ENERGIA/config.json" --datos "$M5_SESION/datos/comunes" --salida "$M5_ENERGIA/carga"
```

Esperar unos segundos y detener powermetrics con Ctrl+C en la segunda terminal. En la primera:

```bash
python3 tools/energia.py --mediciones "$M5_ENERGIA/carga/mediciones.csv" --powermetrics "$M5_ENERGIA/powermetrics.txt" --dominio CPU+GPU+ANE --salida "$M5_ENERGIA/energia.csv"
```

Verificar cobertura temporal, potencia de reposo y unidades. El dominio agregado es CPU+GPU+ANE; corresponde a esos raíles, no a la potencia del portátil completo. Una ventana sin cobertura suficiente queda N/D. Este piloto de CPU permite a Beatriz validar el análisis de energía; comparar las cuatro rutas requiere ventanas propias y equivalentes.

## 5. Qué se lleva cada persona

- **Yide**: cpu_m5.json, mediciones de hilos con stderr, compilación y hashes, y carpetas BLIS con resultados numéricos y notas del depurador.
- **Beatriz**: manifiestos, tabla ANE, JSON, salidas C, informes/capturas con PID e intervalos, CSV real de campaña, crudos y análisis inicial; si se hizo el paso 4, muestreo crudo y ventanas. Debe poder abrir el CSV y explicar una fila en su propio equipo.
- **Emilio**: conservar trazas completas, revisión del código y notas de alimentación/estado. Copiar a `entrega/` las capturas FP32 de A4 y el CSV local si vais a usarlos en la memoria. En la revisión de main inspeccionada sí está el documento FP16; la evidencia visual de GPU debe conservarse aparte si sigue local.

Completar la tabla y agregar capturas en `repo/cap-apple-m5/results/ane/<sesión>/` antes de empaquetar. Guardar en `entrega/NOTAS.md` las combinaciones con PASS, fallo o atribución sin confirmar, enlazando a la evidencia, y la próxima acción de cada persona.

```bash
bash "$KIT_M5/sesion.sh" empaquetar
```

El ZIP resultante se escribe en una carpeta `export-…` nueva bajo `M5_SESION`. Mostrad un CSV y una traza juntos antes de separaros. Compartid con los compañeros la versión revisada, retirando rutas personales o datos incidentales de las capturas cuando corresponda. Para GitHub, añadir la evidencia seleccionada y el guion reproducible. Los entornos Python y las compilaciones locales quedan fuera del paquete.

## Fuentes

- [Proyecto, instantánea de main](https://github.com/Emilio-Rendon-Dinen/CAP_Trabajo_Final/tree/148ebc71e696bc0258960cf4af94ddf2f884c52f/cap-apple-m5)
- [Ejecutor C4–C6](https://github.com/Emilio-Rendon-Dinen/CAP_Trabajo_Final/tree/1e93f5de456ac3f21ef6209cdb79045286ed2136/cap-apple-m5)
- [Informe de rendimiento Core ML por operación en Xcode](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode)
- [Configuración permitida de cómputo en Core ML](https://developer.apple.com/documentation/coreml/mlcomputeunits)
- [Configuración aaplmx del port comunitario](https://github.com/xrq-phys/blis_apple/blob/ac36b825a0c8c599761ff21af768d82a85698ede/config/aaplmx/bli_cntx_init_aaplmx.c)
