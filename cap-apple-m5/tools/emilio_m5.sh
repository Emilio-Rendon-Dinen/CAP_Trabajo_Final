#!/bin/bash
# Desde cualquier carpeta de la copia local del proyecto.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "$(uname -s)/$(uname -m)" == Darwin/arm64 ]] || { echo "Ejecuta este paso en la terminal arm64 del Mac."; exit 1; }
mkdir -p build-m5
compilar_cpu() {
  local llvm omp
  llvm="$(brew --prefix llvm)"
  omp="$(brew --prefix libomp)"
  "$llvm/bin/clang++" -std=c++17 -O3 -isysroot "$(xcrun --sdk macosx --show-sdk-path)" \
    -fopenmp -I"$omp/include" -L"$omp/lib" "-Wl,-rpath,$omp/lib" "$1" -o "$2"
}
case "${1:-}" in
  gemv)
    compilar_cpu src/cpu/gemv_bench.cpp build-m5/gemv_bench
    xcrun swiftc -O src/apple-gpu/gemv_mps.swift -framework Metal -framework MetalPerformanceShaders -o build-m5/gemv_mps
    python3 tools/piloto_gemv_m5.py
    ;;
  preparar-a6)
    compilar_cpu src/cpu/cpu_bench.cpp build-m5/cpu_bench
    xcrun clang++ -O3 -std=c++17 -DACCELERATE_NEW_LAPACK=1 src/apple-blas/apple_blas.cpp -framework Accelerate -o build-m5/apple_blas
    xcrun swiftc -O src/apple-gpu/apple_mps.swift -framework Metal -framework MetalPerformanceShaders -o build-m5/apple_mps
    anterior="${M5_SESION:-$HOME/Documents/CAP-M5-hhjOvS}"
    python3 - "$anterior" <<'PY'
import os, shutil, sys
from pathlib import Path
sys.path.insert(0,"tools")
from ejecutor import sha256_fichero
anterior=Path(sys.argv[1])
for nombre, registro in (("cpu","blis-cpu-QdRtIb"),("aaplmx","blis-amx-gQFmck")):
    log=Path("results/yide-m5-20261211")/registro/"build.log"
    lineas=[s.split(maxsplit=1) for s in log.read_text().splitlines() if s.endswith("/blis_bench")]
    sha, camino=next((v for v in reversed(lineas) if len(v)==2 and len(v[0])==64 and all(c in "0123456789abcdef" for c in v[0])))
    esperado=Path(camino.strip())
    destino=Path("build-m5")/("blis_bench_"+nombre)
    opciones=[destino, anterior/esperado.parent.name/"blis_bench", esperado]
    opciones.extend(anterior.glob("compilar-*/blis_bench"))
    origen=next((f for f in opciones if f.is_file() and sha256_fichero(f)==sha),None)
    if origen is None:
        sys.exit(f"Falta recuperar BLIS {nombre}. Se buscó {esperado} y en {anterior}. SHA esperado: {sha}.")
    if origen.resolve()!=destino.resolve():
        shutil.copy2(origen,destino)
    if not os.access(destino,os.X_OK):
        sys.exit(f"El archivo recuperado no es ejecutable: {destino}")
    print(f"BLIS {nombre}: SHA-256 verificado")
PY
    mkdir -p build-m5/controles
    ensayo="$(mktemp -d "$PWD/build-m5/controles/a6-XXXXXX")"
    python3 - "$ensayo" <<'PY'
import json,sys
from pathlib import Path
c=json.loads(Path("tools/campana_m5.json").read_text())
c.update(nombre="control-a6", tamanos=[32], bloques=1, warmups=1, reps=2)
(Path(sys.argv[1])/"config.json").write_text(json.dumps(c))
PY
    python3 tools/ejecutor.py --config "$ensayo/config.json" --datos "$ensayo/datos" --salida "$ensayo/medida"
    python3 - "$ensayo" <<'PY'
import csv,json,sys
from pathlib import Path
p=Path(sys.argv[1])
with (p/"medida/mediciones.csv").open() as f:
    filas=list(csv.DictReader(f))
rutas=json.loads((p/"config.json").read_text())["rutas"]
for r in rutas:
    caso=[v for v in filas if v["ruta"]==r["nombre"]]
    if len(caso)!=2 or not all(v["validacion"] in ("PASS","PASS_ACUM_FP16") for v in caso):
        sys.exit(f"Revisar {r['nombre']} en {p}/medida/crudos")
print(f"Control A6: {len(rutas)} rutas válidas; {len(filas)} filas. Carpeta: {p}")
PY
    ;;
  *) echo "Usos: bash tools/emilio_m5.sh gemv | preparar-a6"; exit 2 ;;
esac
