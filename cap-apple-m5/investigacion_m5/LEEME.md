# Apple M5 · Piloto de investigación para el repositorio de CAP

Copiad esta carpeta dentro de `cap-apple-m5/` en una rama de vuestro repositorio. Revisión de partida inspeccionada: `7c8e5e3bfdb78fdacc56e100221ca679a4d2c9cb`. Contiene dos pilotos, un modelo Core ML exportado, el protocolo y las tres listas de trabajo. Los pilotos comprueban viabilidad y exactitud, y no generan cifras publicables de rendimiento.

## Emilio · En el Mac M5

Desde la carpeta `cap-apple-m5` y con el ejecutable de Yide ya compilado:

```bash
mkdir -p results/pilot
python3 investigacion_m5/piloto_cpu.py ./build-m5/cpu_bench > results/pilot/cpu_mac.json
cat results/pilot/cpu_mac.json
```

Deben aparecer seis observaciones correctas, correspondientes a dos tamaños por tres algoritmos. Los diagnósticos de hilos proceden de una región de comprobación previa del programa de Yide. El segundo control usa enteros pequeños de ambos signos cuya evaluación es exacta en FP32.

Para probar el nuevo modelo sin instalar PyTorch, usad un entorno Python nativo arm64 compatible con coremltools. La exportación del paquete incluido se hizo en Linux x86_64 con Python 3.12 y `coremltools==9.0`. Si ya tenéis Python 3.12, esta es una forma de preparar el entorno en el Mac:

```bash
python3.12 -m venv .venv-coreml
source .venv-coreml/bin/activate
python -m pip install "coremltools==9.0"
python investigacion_m5/piloto_coreml.py verificar investigacion_m5/gemm128.mlpackage --politica CPU_ONLY
python investigacion_m5/piloto_coreml.py verificar investigacion_m5/gemm128.mlpackage --politica CPU_AND_NE
```

Cada prueba cambia B y comprueba la salida completa dos veces. Registrar `python --version`, versión de coremltools y de macOS. El portátil decide cómo distribuir el cálculo cuando la política admite CPU y ANE. Un PASS solo acredita corrección numérica. Para atribuir el cálculo, abrir el modelo en Xcode, obtener el informe por operación y capturar una ejecución repetida con Core ML y Neural Engine Instruments. El arranque del intérprete incluye costes ajenos a la operación; este piloto no se debe cronometrar desde la shell para obtener GFLOP/s.

## Yide · En Linux

Ejecutar el piloto CPU con la ruta al binario Linux. Para regenerar el modelo en una ruta nueva, usar Python 3.12 y el mismo entorno de coremltools:

```bash
python investigacion_m5/piloto_coreml.py exportar /tmp/gemm128-equipo.mlpackage --n 128
```

El grafo serializado del modelo incluido tiene dos entradas y una salida de 128×128 en FP16 y contiene una operación `matmul`. Los únicos valores constantes en el grafo corresponden a parámetros del operador. Cambiar N en el generador crea otro modelo de forma fija. En Linux se puede convertir e inspeccionar el paquete. La predicción nativa y la asignación al hardware se comprueban en el Mac.

## Beatriz · En Windows o en un cuaderno Python desde el navegador

Puede revisar el verificador, producir las entradas comunes, leer los JSON de prueba y construir el análisis con los CSV definitivos. Para una predicción de Core ML se comparte el paquete con Emilio. No necesita instalar macOS, Linux, WSL ni Core ML para hacer su parte.

## Qué se comprobó al preparar el paquete

- Clon de main con siete ficheros versionados. Compilación Linux con GCC 14.2, C++17, -O3 y OpenMP. Las tres rutas originales aprobaron el caso 2×2 y el piloto añadido aprobó también N=17. Emilio ya había comunicado el PASS 2×2 del M5.
- Exportación real del modelo en Linux con coremltools 9.0. Verificación de formas, tipos y operación del grafo. En esta revisión no se ejecutó el modelo en el M5 ni se midió potencia.
- La carpeta no incluye una implementación terminada de los cuatro backends. La prioridad de la primera sesión es comprobar que hay evidencia de ejecución disponible antes de ampliar tamaños o precisiones.

## GitHub

Si trabajáis en una rama, revisad primero `git status --short`. Incorporad esta carpeta con una revisión del equipo. No añadáis el entorno virtual o los directorios build. Guardad la ficha del Mac, los registros crudos y el commit del ejecutable medido. Si ya hay un resultado de una sesión anterior, elegid otro nombre de salida antes de redirigir los datos. El índice de la memoria queda al final del protocolo; empezad por las tres listas de trabajo.
