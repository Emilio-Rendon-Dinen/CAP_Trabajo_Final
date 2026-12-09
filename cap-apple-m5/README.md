# CAP · Apple M5

Guía de compilación y prueba inicial del trabajo de Emilio, Yide y Beatriz. El estudio compara rutas de multiplicación de matrices en la CPU, la GPU y los aceleradores especializados del M5. La descripción académica está en la [portada del repositorio](../README.md) y las preguntas, hipótesis y contribuciones están en la [definición del proyecto](investigacion_m5/CONTEXTO_DEL_PROYECTO.md#definición-del-proyecto).

Emilio ya obtuvo la matriz esperada en el ejemplo CPU de 2×2 con `ijk`, `ikj` y OpenMP. Los pasos siguientes permiten reproducir esa comprobación en el Mac.

## Primera sesión de Emilio

1. Abrir la carpeta raíz del proyecto en Terminal. Una forma es escribir `cd ` y arrastrar la carpeta descomprimida desde Finder a Terminal. Pulsar Intro. Comprobar que `ls` muestra el CMakeLists.txt.
2. Ejecutar `mkdir -p env` y luego `bash tools/comprobar_m5.sh | tee env/m5.md`. El script compila un programa Swift diminuto con Metal y CoreGraphics y consulta el dispositivo. Buscar `arm64`, el modelo, los núcleos, las versiones y la línea final `GPU Metal:`. Si no aparece el número de núcleos GPU, añadirlo desde el Informe del sistema → Gráficos/Pantallas. Si ya existe una ficha que queréis conservar, usar otro nombre al pasarla a tee.
3. Si faltan las herramientas de Apple, ejecutar `xcode-select --install`, terminar el instalador y repetir la comprobación. Si faltan CMake, el Clang de LLVM o libomp y ya hay Homebrew, instalar las fórmulas que falten con `brew install cmake llvm libomp`. Si el Mac ya cuenta con un entorno OpenMP que funciona, se puede usar y documentar. Para preparar Accelerate basta con el SDK y un compilador C++; LLVM/libomp se necesitan para esta integración con el destino de Yide.
4. Si el inventario es correcto, construir desde la raíz y comprobar la CPU. El siguiente ejemplo usa LLVM y libomp de Homebrew.

```bash
cmake -S . -B build-m5 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$(brew --prefix llvm)/bin/clang++" \
  -DCMAKE_PREFIX_PATH="$(brew --prefix libomp)"
cmake --build build-m5 --config Release
python3 tools/prueba_cpu_2x2.py ./build-m5/cpu_bench
```

La prueba crea sus archivos en una carpeta temporal. Esperad tres líneas PASS y dos hilos en la variante omp. Las tres deben devolver (19, 22, 43, 50). Si se observa un error, conservad el primer mensaje y el comando que lo produjo. Este ensayo comprueba la integración local, no es una medición de rendimiento.

## Cómo integrar el trabajo

Usad una rama por contribución y revisad los cambios antes de integrarlos en `main`. El piloto común y su documentación van en `investigacion_m5/`.

| Ruta | Responsable y uso |
|---|---|
| CMakeLists.txt | Raíz común; la ruta que requiere el fichero de Yide es src/cpu/cpu_bench.cpp. A añadirá el destino apple_blas dentro de if(APPLE). |
| src/cpu/ y docs/ | Implementación portable de Yide y su explicación original. |
| src/apple-blas/ y src/apple-gpu/ | Trabajo de Emilio. C++ con Accelerate y paquete Swift con Metal Performance Shaders. |
| tools/ y tests/ |Beatriz integra aquí generador, verificador y ejecutor. Las utilidades iniciales sirven de prueba hasta integrar la campaña. |
| env/ y results/ | Ficha del equipo y observaciones de piloto/campaña. Identificar las sesiones con equipo y revisión del código. |

El piloto CPU FP32 usa matrices cuadradas contiguas por filas y en formato little-endian. Cada serie comparativa fija las mismas entradas y el mismo contrato numérico para las rutas que participan. El código de Yide acepta --n, --a, --b, --out, --impl, --warmups y --reps; --threads sirve para OpenMP. Emite por stdout líneas de datos sin cabecera, con los campos rep,wall_ms,gpu_ms. CPU deja el tercer campo vacío. Los diagnósticos de hilos van a stderr. El ejecutor común puede escribir una sola cabecera al guardar su CSV final. Para las nuevas implementaciones se recomienda imprimir los milisegundos con más de tres decimales para poder distinguir tiempos muy pequeños; acordar con Yide el mismo formato antes de la campaña.

## Continuar el trabajo experimental

Las instrucciones del piloto ampliado incluyen los casos CPU de 2×2 y 17×17 y la comprobación del modelo Core ML. Las listas compartidas asignan responsables para Accelerate, GPU, BLIS, AMX, Core ML y análisis. [Pilotos](investigacion_m5/LEEME.md) · [Checklists del equipo](investigacion_m5/CHECKLISTS.md) · [Protocolo experimental](investigacion_m5/PROTOCOLO.md)
