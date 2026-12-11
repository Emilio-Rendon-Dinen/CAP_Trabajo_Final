#!/bin/bash
# Desde cap-apple-m5. Usar la misma terminal y exportar M5_SESION según GUIA.md.
set -euo pipefail
: "${M5_SESION:?Define M5_SESION como indica GUIA.md}"
kit="$(cd "$(dirname "$0")" && pwd)"
repo="$M5_SESION/repo"
proyecto="$repo/cap-apple-m5"
datos="$M5_SESION/datos"
entrega="$M5_SESION/entrega"
main_sha=148ebc71e696bc0258960cf4af94ddf2f884c52f
camp_sha=1e93f5de456ac3f21ef6209cdb79045286ed2136
accion="${1:-ayuda}"
case "$accion" in
  inicio)
    [[ "$(uname -s)/$(uname -m)" == Darwin/arm64 ]] || { echo "Ejecuta inicio en la terminal arm64 del Mac."; exit 1; }
    raiz="$(git rev-parse --show-toplevel)"
    git -C "$raiz" fetch origin
    git -C "$raiz" worktree add --detach "$repo" "$main_sha"
    mkdir -p "$entrega" "$datos"
    for herramienta in ejecutor energia analisis; do
      git -C "$repo" show "$camp_sha:cap-apple-m5/tools/$herramienta.py" > "$proyecto/tools/$herramienta.py"
    done
    {
      date
      sw_vers
      sysctl -n machdep.cpu.brand_string
      xcodebuild -version
      echo "codigo=$main_sha"
      echo "herramientas_C4_C6=$camp_sha"
      shasum -a 256 "$proyecto"/tools/{ejecutor,energia,analisis}.py
    } | tee "$entrega/entorno.txt"
    cp "$kit"/{GUIA.md,sesion.sh,yide_blis.sh,campana_piloto.json} "$entrega/"
    cd "$proyecto"
    python3 tools/gen_entradas.py --serie ANE --out data/entradas --comparar tests/entradas/manifiesto_ANE.json | tee "$entrega/hashes_ane.txt"
    cp data/entradas/manifiesto_ANE.json "$entrega/"
    ;;
  cpu)
    cd "$proyecto"
    mkdir -p build-m5
    llvm="$(brew --prefix llvm)"
    omp="$(brew --prefix libomp)"
    (
      set -x
      "$llvm/bin/clang++" --version
      "$llvm/bin/clang++" -std=c++17 -O3 -isysroot "$(xcrun --show-sdk-path)" -fopenmp -I"$omp/include" -L"$omp/lib" "-Wl,-rpath,$omp/lib" src/cpu/cpu_bench.cpp -o build-m5/cpu_bench
      xcrun clang++ -O3 -std=c++17 -DACCELERATE_NEW_LAPACK=1 src/apple-blas/apple_blas.cpp -framework Accelerate -o build-m5/apple_blas
      xcrun swiftc -O src/apple-gpu/apple_mps.swift -framework Metal -framework MetalPerformanceShaders -o build-m5/apple_mps
    ) 2>&1 | tee "$entrega/compilacion.txt"
    python3 investigacion_m5/piloto_cpu.py build-m5/cpu_bench > "$entrega/cpu_m5.json"
    dir="$(mktemp -d "$entrega/campana-XXXXXX")"
    python3 tools/ejecutor.py --config "$kit/campana_piloto.json" --datos "$datos/comunes" --salida "$dir"
    cp "$datos/comunes/manifiesto_E1.json" "$dir/"
    python3 - "$dir/mediciones.csv" <<'PY'
import csv, sys
from collections import Counter
with open(sys.argv[1]) as f:
    filas = list(csv.DictReader(f))
print("Filas y validación:", Counter(r["validacion"] for r in filas))
if len(filas) != 126 or any(r["validacion"] != "PASS" for r in filas):
    raise SystemExit("Revisad sesion.json y crudos antes de interpretar el piloto.")
PY
    python3 tools/analisis.py --mediciones "$dir/mediciones.csv" --comparar cpu_ikj_1h metal_sgemm --salida "$dir/analisis"
    ;;
  ane)
    cd "$proyecto"
    python_coreml="${PY_M5_COREML:-$M5_SESION/venv-coreml/bin/python}"
    if [[ ! -x "$python_coreml" ]]; then
      if [[ -n "${PY_M5_COREML:-}" ]]; then echo "Revisad la ruta de PY_M5_COREML."; exit 1; fi
      python3.12 -m venv "$M5_SESION/venv-coreml"
    fi
    if ! "$python_coreml" -c 'import coremltools, numpy' >/dev/null 2>&1; then
      "$python_coreml" -m pip install 'coremltools==9.0'
    fi
    "$python_coreml" -c 'import platform,coremltools as ct; print(platform.machine(), platform.python_version(), ct.__version__)' | tee "$entrega/python-coreml.txt"
    log="$(mktemp "$entrega/ane-verificar-XXXXXX")"
    "$python_coreml" -u investigacion_m5/piloto_ane.py verificar 2>&1 | tee "$log"
    ;;
  traza)
    politica="${2:?Indica CPU_ONLY o CPU_AND_NE}"
    case "$politica" in CPU_ONLY|CPU_AND_NE) ;; *) exit 2 ;; esac
    cd "$proyecto"
    dir="$(mktemp -d "$M5_SESION/traza-${politica}-XXXXXX")"
    mkdir -p "$entrega/atribucion"
    python_coreml="${PY_M5_COREML:-$M5_SESION/venv-coreml/bin/python}"
    xcrun xctrace record --template "Core ML" --output "$dir/coreml.trace" --target-stdout "$dir/intervalo.txt" --launch -- "$python_coreml" -u investigacion_m5/piloto_ane.py traza --politica "$politica" --entrada par_ane_1 --espera 2 --repeticiones 2000
    cat "$dir/intervalo.txt"
    python3 - "$dir/intervalo.txt" "$politica" <<'PY'
import json,sys
from pathlib import Path
lines=Path(sys.argv[1]).read_text().splitlines()
if not any((d:=json.loads(x)).get("politica")==sys.argv[2] and d.get("duracion_ns",0)>0 for x in lines if x.lstrip().startswith("{")):
    raise SystemExit("Falta el intervalo final. Revisad la grabación antes de usarla.")
PY
    cp "$dir/intervalo.txt" "$entrega/atribucion/$(basename "$dir").txt"
    echo "Abrir: $dir/coreml.trace"
    ;;
  empaquetar)
    cd "$proyecto"
    if [[ -d results/ane ]]; then mkdir -p "$entrega/ane"; cp -R results/ane/. "$entrega/ane/"; fi
    dest="$(mktemp -d "$M5_SESION/export-XXXXXX")"
    ditto -c -k --keepParent "$entrega" "$dest/reunion-M5.zip"
    echo "Para Yide y Beatriz: $dest/reunion-M5.zip"
    ;;
  *) echo "Usos: inicio | cpu | ane | traza CPU_ONLY | traza CPU_AND_NE | empaquetar"; exit 2 ;;
esac
