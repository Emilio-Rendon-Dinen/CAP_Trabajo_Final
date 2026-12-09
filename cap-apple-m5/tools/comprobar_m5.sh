#!/bin/bash
set -eu
if [[ "$(uname -s)" != Darwin ]]; then
    echo "Ejecuta esta comprobación en tu Mac." >&2
    exit 1
fi
root="$(cd "$(dirname "$0")/.." && pwd)"
printf '# Entorno del Mac\n\n'
printf 'Arquitectura de la terminal: %s\n' "$(uname -m)"
printf 'Modelo: %s\n' "$(sysctl -n hw.model)"
printf 'Chip: %s\n' "$(sysctl -n machdep.cpu.brand_string)"
printf 'Núcleos físicos de CPU: %s\n' "$(sysctl -n hw.physicalcpu)"
printf 'RAM: %s GiB\n' "$(( $(sysctl -n hw.memsize) / 1073741824 ))"
LC_ALL=C system_profiler SPDisplaysDataType | awk -F': ' '/Total Number of Cores/ {print "Núcleos GPU: " $2}'
sw_vers
if [[ "$(uname -m)" != arm64 ]]; then
    echo "Abre una terminal nativa arm64 para la prueba." >&2
    exit 1
fi
if ! xcode-select -p >/dev/null 2>&1 || ! xcrun --find swiftc >/dev/null 2>&1; then
    echo "Pendiente: herramientas de Xcode. Ejecuta xcode-select --install y vuelve a probar." >&2
    exit 1
fi
printf 'SDK: %s\n' "$(xcrun --sdk macosx --show-sdk-path)"
xcrun swiftc --version
if command -v cmake >/dev/null 2>&1; then cmake --version | head -n 1; else echo 'CMake: pendiente'; fi
if command -v brew >/dev/null 2>&1; then
    for formula in llvm libomp; do
        if version="$(brew list --versions "$formula")" && [[ -n "$version" ]]; then echo "$version"; else echo "$formula: pendiente"; fi
    done
else
    echo 'Homebrew: no detectado; para OpenMP comprobar compilador y biblioteca.'
fi
tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT
xcrun --sdk macosx swiftc "$root/tools/dispositivo.swift" -framework Metal -framework CoreGraphics -o "$tmpdir/dispositivo"
"$tmpdir/dispositivo"
