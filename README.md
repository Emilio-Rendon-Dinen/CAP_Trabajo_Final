# Rendimiento, energía y atribución de la ejecución en Apple M5: estudio experimental de GEMM en CPU, GPU y aceleradores especializados

Trabajo práctico de **Computación de Altas Prestaciones** de Emilio, Yide y Beatriz.

## Definición del proyecto

**Pregunta central.** Al multiplicar dos matrices en un Mac con Apple M5, ¿en qué condiciones conviene usar la CPU, la GPU, el coprocesador matricial AMX o el Neural Engine (ANE)? Una persona que necesita un único resultado puede elegir una ruta distinta de quien procesa cientos de productos con datos ya preparados.

**Objetivo.** Identificar qué ruta entrega un resultado correcto en menos tiempo según el tamaño de las matrices, la precisión, el paralelismo y la reutilización de datos. Cuando exista una medida de energía comparable, estudiaremos también qué ruta consume menos julios por producto.

**Aportación.** Ampliaremos el estudio de GEMM de Catalán y colaboradores al M5 base. Buscaremos los intervalos de tamaño en los que cambia la elección, mediremos cuánto cuesta preparar los datos y obtener la salida, y documentaremos qué unidad ejecutó realmente la multiplicación. La atribución a AMX o ANE requiere evidencia para el caso medido. [Artículo de referencia](https://doi.org/10.1016/j.future.2026.108393)

**Estado de partida.** El equipo ha validado en el M5 el ejemplo CPU de 2×2 con los tres algoritmos de Yide. La comparación de rendimiento, la atribución de los aceleradores y las mediciones de energía forman parte de la campaña pendiente.

## Documentación y ejecución

- [Definición completa, preguntas de investigación e hipótesis](cap-apple-m5/investigacion_m5/CONTEXTO_DEL_PROYECTO.md#definición-del-proyecto)
- [Compilación y prueba inicial de CPU](cap-apple-m5/README.md)
- [Cómo ejecutar los pilotos](cap-apple-m5/investigacion_m5/LEEME.md)
- [Protocolo de medición y criterios de comparación](cap-apple-m5/investigacion_m5/PROTOCOLO.md)
- [Checklists de Emilio, Yide y Beatriz](cap-apple-m5/investigacion_m5/CHECKLISTS.md)
