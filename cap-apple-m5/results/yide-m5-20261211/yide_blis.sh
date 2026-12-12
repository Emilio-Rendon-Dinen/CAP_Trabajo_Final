#!/bin/bash
# Ensayos nativos de B3/B4. Cada intento usa una carpeta distinta.
set -euo pipefail
: "${M5_SESION:?Define M5_SESION según GUIA.md}"
variante="${1:?Indica cpu o amx}"
case "$variante" in
  cpu) url=https://github.com/flame/blis.git; sha=190611518155446aea76e7306c98c999a1a5cfdd; config=firestorm;;
  amx) url=https://github.com/xrq-phys/blis_apple.git; sha=ac36b825a0c8c599761ff21af768d82a85698ede; config=aaplmx;;
  *) exit 2;;
esac
p="$M5_SESION/repo/cap-apple-m5"
r="$(mktemp -d "$M5_SESION/entrega/blis-${variante}-XXXXXX")"
w="$(mktemp -d "$M5_SESION/compilar-${variante}-XXXXXX")"
export BLIS_NUM_THREADS=1
(
  set -ex
  git init -q "$w/src"
  git -C "$w/src" fetch -q --depth=1 "$url" "$sha"
  git -C "$w/src" checkout -q --detach FETCH_HEAD
  cd "$w/src"
  git rev-parse HEAD
  CC="$(xcrun --find clang)" ./configure --prefix="$w/instalado" --disable-shared --enable-static --enable-debug=opt --enable-cblas --enable-threading=pthreads "$config"
  make -j4
  make install
  cab="$(find "$w/instalado/include" -name blis.h -print | head -1)"
  lib="$(find "$w/instalado" -name libblis.a -print | head -1)"
  test -n "$cab" && test -n "$lib"
  xcrun clang++ -O3 -g -std=c++17 -I"$(dirname "$cab")" -I"$w/instalado/include" "$p/src/cpu/blis_bench.cpp" "$lib" -lpthread -o "$w/blis_bench"
  file "$w/blis_bench"
  otool -L "$w/blis_bench"
  shasum -a 256 "$lib" "$w/blis_bench"
) 2>&1 | tee "$r/build.log"
cd "$p"
inputs="$w/entradas"
python3 tools/gen_entradas.py --serie E1 --tamanos 17 128 1536 --tipos fp32 fp64 --casos aleatorio --out "$inputs"
cp "$inputs/manifiesto_E1.json" "$r/"
nm "$w/blis_bench" > "$r/simbolos.txt"
for spec in 'fp32 blis_sgemm' 'fp64 blis_dgemm'; do
  read -r tipo impl <<< "$spec"
  for n in 17 128 1536; do
    ident="E1/aleatorio/n$n/$tipo/lote1"
    base="$inputs/$ident"
    tag="${tipo}_n${n}"
    if ! "$w/blis_bench" --impl "$impl" --n "$n" --a "$base/A.bin" --b "$base/B.bin" --out "$w/C.bin" --warmups 1 --reps 3 > "$r/$tag.csv" 2> "$r/$tag.err"; then
      echo "Falló $tag en $variante. Revisad $r/$tag.err. Se continúa con el siguiente caso."
      continue
    fi
    if ! python3 tools/verificar.py --manifiesto "$inputs/manifiesto_E1.json" --datos "$inputs" --id "$ident" --c "$w/C.bin" --dtype-c "$tipo" --acumulador "$tipo" > "$r/$tag.json"; then continue; fi
    if [[ "$variante" == cpu && "$n" == 128 ]]; then
      for h in 2 4 10; do
        htag="${tag}_t${h}"
        if BLIS_NUM_THREADS="$h" "$w/blis_bench" --impl "$impl" --n "$n" --threads "$h" --a "$base/A.bin" --b "$base/B.bin" --out "$w/C.bin" --warmups 1 --reps 3 > "$r/$htag.csv" 2> "$r/$htag.err"; then
          python3 tools/verificar.py --manifiesto "$inputs/manifiesto_E1.json" --datos "$inputs" --id "$ident" --c "$w/C.bin" --dtype-c "$tipo" --acumulador "$tipo" > "$r/$htag.json" || echo "Revisad validación de $htag."
        else
          echo "Revisad $r/$htag.err"
        fi
      done
    fi
    if [[ "$tipo" == fp32 ]]; then letra=s; else letra=d; fi
    if [[ "$variante" == amx ]]; then patron="^bli_${letra}gemm(sup)?_.*aaplmx.*"; else patron="^bli_${letra}gemm(sup)?_.*armv8a_asm.*"; fi
    # Sesión de diagnóstico independiente de los tiempos anteriores.
    xcrun lldb --batch -o "breakpoint set -r '$patron'" -o run -o "thread backtrace" -o "disassemble --pc --count 24" -- "$w/blis_bench" --impl "$impl" --n "$n" --a "$base/A.bin" --b "$base/B.bin" --out "$w/C_diag.bin" --warmups 0 --reps 1 > "$r/$tag-lldb.txt" 2>&1 || echo "Revisad atribución de $tag en el log de LLDB."
  done
done
echo "Datos de Yide: $r"
