# A3 · Perfil de SGEMM con Accelerate en el Apple M5

El 10 de diciembre de 2026 se observó en el Mac M5 la llamada de `apple_blas` a `cblas_sgemm$NEWLAPACK` en `libBLAS.dylib`. El piloto usó matrices FP32 de 1024 × 1024, tres calentamientos y 4000 repeticiones configuradas. La política de hilos registrada fue `thread_policy=framework_default VECLIB_MAXIMUM_THREADS=unset`. El equipo dejó el reparto de trabajo en manos de la biblioteca.

## Evidencia del árbol de llamadas

![Time Profiler muestra main, cblas_sgemm y la entrada en libdispatch](call_tree_sgemm.webp)

En el hilo principal se observa la cadena `main` → `cblas_sgemm$NEWLAPACK` → `0x19c5e4e8c` (en `libBLAS.dylib`) → `dispatch_apply_with_attr` (en `libdispatch.dylib`). Instruments muestra una dirección para el punto interno de BLAS cuyo nombre de función no aparece. La cadena identifica la ruta de software de esta ejecución. La atribución del producto a AMX o a instrucciones SME queda abierta.

El proceso tiene 8,47 s de peso agregado y el hilo principal 4,23 s. La rama de SGEMM en ese hilo tiene 4,21 s de peso inclusivo, equivalentes al 49,7 % del peso del proceso, y 0 s de peso propio. Casi todo el peso del hilo principal pasó por esa rama. Los tiempos se solapan entre una función y sus descendientes. Son pesos de muestreo de la sesión y por sí solos no dan la latencia ni los GFLOP/s de una multiplicación.

## Qué se ha validado

- La interfaz de archivos de `apple_blas` pasó en el M5 las seis pruebas de CTest para FP32 y FP64 en 2×2, 17×17 y 256×256.
- Esta captura aporta evidencia de ejecución para SGEMM en FP32. La validación de FP64 procede de CTest.
- El primer verificador notificó una incidencia en el CSV de repeticiones perfiladas. Queda por documentar su recuento con `--revisar`. La revisión de la traza y el control del CSV son verificaciones independientes.

## Revisión local

Desde `cap-apple-m5`, se puede volver a abrir la traza guardada:

```bash
open results/profiling/accelerate-20261210-162251-yk748p4u/accelerate.trace
```

Para contar las filas del CSV original sin volver a grabar:

```bash
python3 tools/perfilar_accelerate.py --revisar results/profiling/accelerate-20261210-162251-yk748p4u
```

Referencias de Apple: [BLAS en Accelerate](https://developer.apple.com/documentation/accelerate/blas-library) y [cómo interpretar los perfiles de CPU](https://developer.apple.com/documentation/xcode/analyzing-cpu-profiles-with-call-tree-views).
