#!/bin/bash
# Regenera las tablas y figuras de la campaña final del M5 (C5 y C6) desde los CSV publicados.
# Uso, desde cap-apple-m5:  bash tools/analisis_final.sh [carpeta de salida]
set -euo pipefail
PY="${PYTHON:-python3}"
T=results/campana/tiempos-sEWlVr/mediciones.csv
E=results/campana/energia-K43nLI
R="${1:-results/analisis/final}"
mkdir -p "$R/energia"

"$PY" tools/analisis.py --mediciones "$T" --dtype fp32 --salida "$R/fp32" \
  --comparar cpu_ikj_1h cpu_omp_2h --comparar cpu_ikj_1h cpu_omp_4h --comparar cpu_ikj_1h cpu_omp_10h \
  --comparar cpu_ikj_1h blis_cpu_sgemm --comparar cpu_ikj_1h blis_aaplmx_sgemm \
  --comparar cpu_ikj_1h accelerate_sgemm --comparar cpu_ikj_1h metal_sgemm \
  --comparar blis_cpu_sgemm cpu_omp_10h --comparar blis_cpu_sgemm blis_aaplmx_sgemm --comparar blis_cpu_sgemm metal_sgemm \
  --comparar cpu_omp_10h metal_sgemm \
  --comparar accelerate_sgemm blis_aaplmx_sgemm --comparar accelerate_sgemm metal_sgemm
"$PY" tools/analisis.py --mediciones "$T" --dtype fp64 --salida "$R/fp64" \
  --comparar blis_cpu_dgemm blis_aaplmx_dgemm --comparar blis_cpu_dgemm accelerate_dgemm \
  --comparar accelerate_dgemm blis_aaplmx_dgemm
"$PY" tools/analisis.py --mediciones "$T" --dtype fp16 --salida "$R/fp16"

"$PY" tools/energia.py --mediciones "$E/mediciones.csv" --powermetrics "$E/powermetrics.txt.gz" \
  --dominio CPU+GPU+ANE --salida "$R/energia/energia.csv"
"$PY" tools/analisis.py --mediciones "$E/mediciones.csv" --energia "$R/energia/energia.csv" --salida "$R/energia" \
  --comparar accelerate_sgemm blis_aaplmx_sgemm --comparar accelerate_sgemm blis_cpu_sgemm \
  --comparar accelerate_sgemm cpu_omp_10h --comparar accelerate_sgemm metal_sgemm
