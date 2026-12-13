[CHECKLISTS.md](https://github.com/user-attachments/files/36234403/CHECKLISTS.md)
# Tres listas de trabajo · Entregar primero el experimento en GitHub

Revisión del 11 de diciembre de 2026 tras los PR #5 y #6, sobre `main` en `077b178`. Una casilla principal se marca cuando sus entregables se pueden localizar en el repositorio o hay una limitación reproducible documentada. Las subcasillas distinguen las pruebas terminadas de la publicación o el análisis pendientes. La sesión conjunta en el M5 ha terminado.

## Emilio · Mac M5, Accelerate, GPU e instrumentación

- [x] **A1. Equipo y CPU piloto.** Mac17,2, M5 arm64, 10 núcleos de CPU, 10 de GPU y 16 GiB. Las tres rutas CPU pasaron los controles en 2×2 y 17×17. [Ficha del Mac][mac] · [Resultados CPU][cpu-piloto].
- [x] **A2. Inventario del software de perfilado.** Guardar versión macOS/SDK/Xcode, compilador y fecha, `xcrun xctrace list templates`, ayuda de `powermetrics` y capacidades SME que se anuncien. Si no existen campos, conservar esa ausencia. Quitar identificadores personales de las trazas antes de publicar. Entregar ficha y catálogo de instrumentos. [Inventario y registros](../env/).
- [x] **A3. Accelerate.** Completar CLI de SGEMM FP32 y, después, DGEMM FP64. Usar la misma orientación de matrices, alpha=1 y beta=0. Añadir la diana CMake bajo condición Apple; compilar en Release. Verificar 2, 17 y 256 y registrar política de hilos. Entregar ejecutable reproducible, prueba y una traza. La traza FP32 identifica la llamada a SGEMM en libBLAS. La atribución interna a AMX o SME queda abierta. [Perfil de Accelerate](../results/profiling/accelerate-20261210-162251-yk748p4u/evidencia_A3.md).
- [x] **A4. Metal.** Implementar SGEMM con MPS en Swift; usar rowBytes correcto y buffers preparados. Registrar latencia hasta terminar y el intervalo de GPU de un command buffer. Probar FP32 y después una vía FP16 admitida; registrar contrato de acumulación y salida. Si MPS no acepta esa combinación, probar un kernel Metal half/float con semántica explícita y etiquetarlo por separado. Entregar outputs y traza Metal del proceso.
  - [x] Implementación, buffers y validación de FP32/FP16 en el M5. La precisión interna de acumulación queda indeterminada. Se observó el proceso `apple_mps` en el canal Compute con Instruments para FP32. [Piloto Metal][metal].
  - [x] Publicar la jerarquía del comando y la pista Compute de `apple_mps` en FP32. [Capturas de A4](../docs/evidencias/a4-metal-fp32/README.md).
- [x] **A5. Dos pilotos de atribución con Yide y Beatriz.** Ejecutar el mismo modelo con CPU_ONLY y CPU_AND_NE, conservar informe por operación y traza Neural Engine. Compilar la diana aaplmx preparada por Yide y verificar ruta del kernel más exactitud. Registrar un dictamen por tamaño/precisión y motivo de los casos no confirmados.
  - [x] Core ML con B variable, FP16, N=128. Pasaron los controles con ambas políticas. Xcode asignó `producto` a CPU en los informes disponibles. En las trazas de las ejecuciones de Python se exportaron cero eventos de Core ML y de ANE, por lo que su uso del ANE queda sin confirmar. [Tabla y trazas][ane].
  - [x] BLIS `aaplmx`. En N=17 y 128 se alcanzaron las rutinas `gemmsup` para FP32 y FP64. En N=1536 se alcanzaron las rutinas `sgemm` y `dgemm` de la misma variante. La verificación numérica pasó en las seis combinaciones, con muestreo para N=1536. Solo en FP64, N=1536, se siguió además una instrucción aritmética de la familia `AMX_FMA64`. [Seis paradas][kern-amx] · [Paso de instrucción][fma].
- [ ] **A6. Campaña M5.** Ejecutar el lote de condiciones acordadas; anotar energía, temperatura/estado térmico disponible, swap y orden de ejecución. Medir potencia en sesión separada y con trabajo suficiente. Entregar tiempos, telemetría y metadatos a Beatriz. Defender una decisión sobre el coste de utilizar GPU, ANE o Accelerate.
  - [x] Piloto FP32 en N=128 y 256. Hubo 42 ejecuciones válidas y 126 observaciones de tiempo entre CPU, OpenMP, Accelerate y Metal. [Mediciones y metadatos][camp].
  - [ ] Ejecutar el barrido final del protocolo y entregar los datos y condiciones de cada sesión. Para energía, capturar reposo y carga en ventanas comparables o documentar el motivo de N/D.

## Yide · Linux, CPU, BLIS y coprocesador matricial

- [x] **B1. Tres algoritmos.** El repo ya contiene ijk, ikj y OpenMP FP32. La prueba 2×2 se ha comunicado en el M5 y se ha reproducido también en Linux.
- [x] **B2. Instrumentación del ejecutable.** Sustituir ms con tres decimales por ns enteros o precisión suficiente; mover la escritura de C al final del bloque de energía y conservar un consumo de salida/barrera antioptimización por iteración fuera de la frontera medida si procede. Verificar tamaño exacto de archivos y distinguir hilos solicitados de hilos observados. Mantener compatibilidad con el parser, o versionar el esquema con Beatriz. Probar dos repeticiones con buffers reutilizados y las seis combinaciones del nuevo piloto.
  - [x] Salida en nanosegundos, escritura final y control con dos repeticiones por combinación. El piloto registra hilos solicitados y el tamaño del equipo OpenMP en la región de diagnóstico. [Código][cpu] · [Seis controles M5][cpu-piloto].
  - [x] Completar la comprobación de longitud exacta de A y B en `read_f32`. Para N=2 cada entrada FP32 ocupa 16 bytes. El lector exige la longitud exacta. Se publicaron las pruebas con 15, 16 y 17 bytes. [Controles de longitud](../results/pilot/length/).
- [x] **B3. CPU optimizada.** Compilar BLIS oficial con versión fijada, añadir una llamada SGEMM/DGEMM al mismo contrato y documentar selección real de kernel sin delegación en Accelerate o SME. En Linux validar corrección y probar el parser. En el M5 verificar binario enlazado y repetir con 1, 2, 4 y 10 hilos en los barridos elegidos. Entregar informe de vectorización y tiempos portátiles en una serie secundaria.
  - [x] BLIS oficial con versión fijada, compilación `firestorm`, enlace y microkernels registrados en el M5. SGEMM y DGEMM se validaron en N=17, 128 y 1536. En N=128 se probaron peticiones de 1, 2, 4 y 10 hilos. El número efectivo de trabajadores de BLIS queda sin medir. [Registros M5][blis-cpu] · [Parser, vectorización y tiempos portátiles en Linux][linux].
- [x] **B4. BLIS-AMX.** Revisar el commit y las rutas de kernels citados en el protocolo. Preparar instrucciones de compilación independiente, selector de kernel y contador o punto de parada diagnóstico. Entregar a Emilio un caso SGEMM que supere los umbrales de despacho y otro con borde; repetir para DGEMM si procede. Conectar por sesión compartida, verificar la ruta ejecutada, guardar evidencia separada del cronometraje y documentar cualquier incompatibilidad. No asignar resultados del PC Linux al M5.
  - [x] Port compilado por separado y validado en FP32 y FP64. N=17 cubre el borde y N=1536 el caso grande. El dictamen de A5 recoge la evidencia por combinación. Los tiempos se tomaron fuera de LLDB. [Compilación y resultados][yide] · [Evidencia FP64][fma].
- [ ] **B5. Segunda carga.** Programar GEMV FP32 o SAXPY y la referencia CPU. Calcular FLOPs y bytes útiles según la operación y revisar el equivalente GPU de Emilio. Si el tiempo es corto, priorizar exactamente una de las dos y dejar la otra como ampliación.
  - [x] Yide implementó GEMV FP32 en CPU y publicó errores numéricos, tiempos y ancho de banda para N=128, 512, 2048 y 4096. Se documentan el recuento convencional de `2N²` FLOPs y los `4N² + 8N` bytes útiles. [Código GEMV][gemv-src] · [Resultados de GEMV][gemv].
  - [ ] Revisar con Emilio la ruta GPU equivalente y documentar su alcance en el M5.
- [x] **B6. Validar la interpretación.** Revisar una cifra de GFLOP/s desde tiempo y dimensiones, explicar dónde se ejecuta la implementación CPU y preparar una comparación emparejada entre BLIS convencional y la vía matricial comparable.
  - [x] Yide comparó las seis parejas y calculó GFLOP/s para FP64 en N=1536. Beatriz reprodujo las cifras a partir de los CSV. [Comparación de Yide](../results/yide-m5-20261211/comparacion_blis_amx.md) · [Contraste de Beatriz](../results/analisis/piloto-2fXKqw/CONTRASTE.md).

## Beatriz · Validación, control Core ML y análisis, desde Windows o navegador

- [x] **C1. Contrato común y entradas.** Fijar semillas, forma, lote, layout, dtypes, simultaneidad de entradas y pesos fijos/variables. Generar en Python bytes canónicos little-endian y hashes. Guardar casos exactos (incluido uno con signo) y aleatorios; fijar política de error FP16/32/64 según acumulación y tamaño.
- [x] **C2. Verificador independiente.** Verificar shape, orientación, finitud, error máximo y relativo. Introducir deliberadamente una transposición y un NaN para comprobar que se rechazan. En FP64 añadir casos exactos o referencia de más precisión. Entregar script y salidas de controles positivos y negativos.
- [x] **C3. Encargarse del piloto ANE.** Leer el modelo y las dos políticas de LEEME. Preparar las parejas de entradas y la tabla CPU_ONLY/CPU_AND_NE; para modelos adicionales Yide puede exportarlos en Linux. Durante la sesión del M5, Beatriz dirige las pruebas y verifica que cambiar el segundo operando cambia el resultado. Vincular informe de Xcode y traza del intervalo con la entrada correspondiente. Decidir con el equipo si procede serie con B fija. Entregar tabla donde se distinga política solicitada de hardware observado. [Piloto M5 documentado; atribución por traza sin confirmar](../results/ane/20261211-164407/CIERRE.md).
  - [x] Sesión M5 con B variable: corrección, cambio de B e intervalos de ambas políticas. Atribución por traza sin confirmar.
  - [x] El equipo aplaza la serie de B fija como experimento independiente.
  - [x] Comprobación posterior en Windows: las 14 salidas C guardadas dan los mismos hashes, errores y veredictos, y el hash del modelo coincide con el del Mac.
- [x] **C4. Ejecutor y base experimental.** Escribir un ejecutor Python portable que valide procesos, alterne orden por bloque y guarde commit, parámetros, tiempos y evidencia. Los desarrollos del parser pueden utilizar CSV sintéticos marcados como fixtures; mantenerlos fuera de los resultados M5.
  - [x] Ejecutor implementado en la rama de campaña y utilizado con datos reales del M5. Se conservan el orden por bloques, los tiempos, los registros crudos y las huellas de código y ejecutables. [Versión utilizada][herramientas] · [Campaña piloto][camp].
  - [x] Ejecutor integrado. En BLIS, `BLIS_NUM_THREADS` se registra solo como petición y los hilos observados quedan vacíos. [Ejecutor](../tools/ejecutor.py) · [8 pruebas](../tests/test_ejecutor.py) · [Configuración de la campaña final](../tools/campana_m5.json) · [Cómo se lanza](CAMPANA.md).
- [x] **C5. Energía.** A partir de logs del Mac emparejar ventanas y trabajo, convertir unidades, calcular julios y GFLOP/s/W. Probar el script con un ejemplo exacto de 2 W durante 10 s = 20 J. Rechazar dominios distintos o bloques sin cobertura. Entregar script y una tabla rastreable o motivo de N/D.
  - [x] El script de energía pasa 16 controles, incluido 2 W durante 10 s = 20 J. [Pruebas de energía][test-energia].
  - [x] Script integrado y tabla del piloto publicada: las 42 ejecuciones salen N/D porque ningún registro de `powermetrics` publicado cubre esa sesión. [Tabla del piloto](../results/analisis/piloto-2fXKqw/energia.csv).
  - [x] Energía de la campaña final: 30 ejecuciones con potencia y tiempo alineados, ninguna N/D. [Tabla final](../results/analisis/final/energia/energia.csv). El muestreo preliminar del Mac permite comprobar la lectura de potencia. [Muestras del piloto][potencia].
- [x] **C6. Gráficas y cruces.** Regenerar las gráficas y los intervalos de cruce desde un clon limpio; contrastar una fila con Yide. Entregar tabla de cobertura y evidencia, tiempos, GFLOP/s, energía y cruces o ausencia de ellos, separados por precisión, lote y política de pesos.
  - [x] Hay figuras, tabla de cobertura y cocientes del piloto. Para CPU `ikj` de un hilo frente a Metal en FP32 no se identificó un cruce estable con N=128 y 256. [Análisis piloto][analisis].
  - [x] Analizador integrado. Figuras del piloto regeneradas desde una copia limpia, con cobertura de energía y de atribución. Las cifras de Yide coinciden al recalcularlas. [Análisis](../results/analisis/piloto-2fXKqw/LEEME.md) · [Contraste](../results/analisis/piloto-2fXKqw/CONTRASTE.md).
  - [x] Figuras, cruces y energía con la campaña final, separados por precisión, y contraste con las cifras de Yide. Incluye la evidencia de cada ruta y los límites de la medida. [Resultados finales](../results/analisis/final/RESULTADOS.md).

## Reuniones y cierre de GitHub

1. **Sesión conjunta del M5, realizada.** Yide dispone de las dos variantes de BLIS y de los tiempos del piloto. Beatriz dispone de las evidencias de Core ML y de los datos para el análisis. Registrar por separado la fecha que confirme el profesor para la exposición.
2. **Integración y campaña.** Dos turnos en el M5: uno para depurar y perfilar, otro para medir sin perfilado intensivo. Si ANE o AMX no se atribuyen, darles una fila con evidencia y seguir con las rutas confirmadas.
3. **Criterio de entrega.** Desde un clon limpio: reconstruir CPU y, en Mac, las rutas compatibles; reconstruir las entradas, ejecutar los tests y regenerar al menos la tabla de corrección y las curvas publicadas. Identificar con un tag el código medido, conservar el hash del modelo y el log de cada ejecución, y documentar resultados negativos. Redactar la memoria después.

[mac]: ../env/m5.md
[cpu-piloto]: ../results/yide-m5-20261211/cpu_m5.json
[metal]: ../docs/A4_Metal_FP16.md
[ane]: ../results/ane/20261211-164407/CIERRE.md
[yide]: ../results/yide-m5-20261211/README.md
[kern-amx]: ../results/yide-m5-20261211/blis-amx-gQFmck/resumen_lldb_amx.txt
[fma]: ../results/yide-m5-20261211/blis-amx-gQFmck/fp64-n1536-fma-iuHZ87/lldb.txt
[blis-cpu]: ../results/yide-m5-20261211/blis-cpu-QdRtIb/
[linux]: ../results/blis/
[cpu]: ../src/cpu/cpu_bench.cpp
[gemv-src]: ../src/cpu/gemv_bench.cpp
[gemv]: ../results/gemv/
[camp]: ../results/yide-m5-20261211/campana-2fXKqw/
[analisis]: ../results/yide-m5-20261211/campana-2fXKqw/analisis/LEEME.md
[herramientas]: https://github.com/Emilio-Rendon-Dinen/CAP_Trabajo_Final/tree/1e93f5de456ac3f21ef6209cdb79045286ed2136/cap-apple-m5/tools
[test-energia]: ../tests/test_energia.py
[potencia]: ../env/powermetrics_piloto.txt
