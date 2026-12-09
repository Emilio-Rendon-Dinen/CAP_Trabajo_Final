"""Contrasta el binario existente con una referencia exacta; no produce benchmarks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory


def valores(n, salto, modulo, desplazamiento):
    return [((i * salto + i // n + desplazamiento) % modulo) - modulo // 2
            for i in range(n * n)]


def probar(binary, folder, n):
    if n == 2:
        a, b = [1, 2, 3, 4], [5, 6, 7, 8]
    else:
        a = valores(n, 5, 13, 1)
        b = valores(n, 7, 19, 3)
    ref = [sum(a[i*n+k] * b[k*n+j] for k in range(n))
           for i in range(n) for j in range(n)]
    fmt = f"<{n*n}f"
    paths = [folder / f"{label}_{n}.f32" for label in ("A", "B")]
    for arr, path in zip((a, b), paths):
        path.write_bytes(struct.pack(fmt, *arr))
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    registros = []
    for impl in ("ijk", "ikj", "omp"):
        out = folder / f"C_{n}_{impl}.f32"
        cmd = [str(binary), "--impl", impl, "--n", str(n), "--a", str(paths[0]),
               "--b", str(paths[1]), "--out", str(out), "--warmups", "1", "--reps", "2"]
        if impl == "omp":
            cmd.extend(["--threads", "2"])
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        measured = list(csv.reader(result.stdout.splitlines()))
        if (len(measured) != 2 or any(len(row) != 3 or row[0] != str(i) or row[2]
                                      for i, row in enumerate(measured, start=1))):
            raise ValueError(f"{impl}: salida de tiempos incompatible")
        values = struct.unpack(fmt, out.read_bytes())
        if list(values) != ref:
            raise ValueError(f"{impl}, N={n}: resultado incorrecto")
        registros.append(dict(n=n, impl=impl, passed=True, a_sha256=hashes[0],
                              b_sha256=hashes[1], diagnostic=result.stderr.strip()))
    return registros


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binario", type=Path)
    opt = parser.parse_args()
    with TemporaryDirectory() as tmp:
        records = []
        for n in (2, 17):
            records.extend(probar(opt.binario.resolve(strict=True), Path(tmp), n))
        print(json.dumps(records, indent=2))
