# Piloto de Yide en Apple M5 · 11 de diciembre de 2026

- [x] Validar BLIS convencional y BLIS aaplmx en FP32 y FP64 para N=17, 128 y 1536. Para N=1536 el verificador usa la muestra reproducible del protocolo.
- [x] Registrar con LLDB la función alcanzada en cada combinación de tamaño y precisión de ambas variantes.
- [x] Observar una instrucción de la familia AMX_FMA64 en FP64, N=1536. En bli_dgemm_aaplmx_mac_32x16, línea 107, LLDB leyó 0x0020115a en 0x100005f98. El mismo hilo avanzó a 0x100005f9c tras un paso de instrucción. El registro completo está en blis-amx-gQFmck/fp64-n1536-fma-*/lldb.txt.
- [x] Registrar el piloto OpenMP con 1, 2, 4 y 10 hilos en N=128 y 256. La tabla está en campana-2fXKqw/escalado_openmp.txt.
- [ ] Elaborar la comparación de tiempos de BLIS convencional y aaplmx por tamaño y precisión.

Para reproducir la compilación en este Mac se exportó SDKROOT con xcrun --sdk macosx --show-sdk-path y se añadió -isysroot con esa ruta a CFLAGS, CXXFLAGS y LDFLAGS antes de ejecutar yide_blis.sh.

Los CSV de rendimiento proceden de ejecuciones sin depurador. Los registros LLDB documentan la ruta ejecutada. La evidencia directa de la instrucción corresponde exclusivamente a FP64, N=1536, en el port aaplmx.
