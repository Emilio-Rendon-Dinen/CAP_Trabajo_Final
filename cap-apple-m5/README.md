# CAP · Apple M5

Proyecto de Emilio, Yide y el integrante C. Se compara la multiplicación de matrices FP32 en CPU y GPU. Esta base reúne los tres archivos enviados por Yide, más una comprobación del entorno Apple y una prueba de integración 2×2. Las implementaciones de Accelerate y MPS, el verificador de campaña y los resultados del M5 están pendientes.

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

Si ya existe un repositorio, usar su clon como raíz e incorporar estos archivos por módulo. Comprobar diferencias antes de combinar un README o un CMakeLists ya existentes. Si el equipo aún no tiene uno, esta carpeta sirve de base para un repositorio Git compartido. Usad una rama por contribución y revisad el cambio antes de integrarlo.

| Ruta | Responsable y uso |
|---|---|
| CMakeLists.txt | Raíz común; la ruta que requiere el fichero de Yide es src/cpu/cpu_bench.cpp. A añadirá el destino apple_blas dentro de if(APPLE). |
| src/cpu/ y docs/ | Implementación portable de Yide y su explicación original. |
| src/apple-blas/ y src/apple-gpu/ | Trabajo de Emilio. C++ con Accelerate y paquete Swift con Metal Performance Shaders. |
| tools/ y tests/ | El integrante C integra aquí generador, verificador y ejecutor. Las utilidades iniciales sirven de prueba hasta integrar la campaña. |
| env/ y results/ | Ficha del equipo y observaciones de piloto/campaña. Identificar las sesiones con equipo y revisión del código. |

Los cuatro métodos deben usar las mismas entradas y escribir matrices cuadradas FP32, contiguas por filas y little-endian. El código de Yide acepta --n, --a, --b, --out, --impl, --warmups y --reps; --threads sirve para OpenMP. Emite por stdout líneas de datos sin cabecera, con los campos rep,wall_ms,gpu_ms. CPU deja el tercer campo vacío. Los diagnósticos de hilos van a stderr. El ejecutor común puede escribir una sola cabecera al guardar su CSV final. Para las nuevas implementaciones se recomienda imprimir los milisegundos con más de tres decimales para poder distinguir tiempos muy pequeños; acordar con Yide el mismo formato antes de la campaña.

## Siguientes hitos de Emilio

- [ ] A1: anotar equipo y herramientas, compilar el ejemplo Swift y obtener el nombre de la GPU.
- [ ] A2: integrar apple_blas, cargar las matrices de C, llamar a cblas_sgemm y validar 2×2 y N=17.
- [ ] A3: implementar apple_mps con la misma interfaz. Crear buffers compartidos, respetar el espaciado de filas y medir hasta que el resultado esté listo.
- [ ] A4: ejecutar con los tres integrantes el piloto en el M5 para 2, 17 y 256.
- [ ] A5: ejecutar la campaña con los mismos datos, calentamientos y repeticiones, y conservar CSV y metadatos.
- [ ] A6: interpretar tiempos, tamaños y dispersión y preparar la explicación CPU/GPU.
