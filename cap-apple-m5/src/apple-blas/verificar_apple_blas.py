"""Comprueba la CLI de Accelerate con archivos en el formato del equipo."""
import argparse
import csv
import operator
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "investigacion_m5"))
from piloto_cpu import valores


def comprobar(ejecutable, carpeta, precision, n, a, b):
    fp32 = precision == "fp32"
    formato = struct.Struct(f"<{n * n}{'f' if fp32 else 'd'}")
    fichero_a, fichero_b, salida = [carpeta / nombre for nombre in ("A.bin", "B.bin", "C.bin")]
    fichero_a.write_bytes(formato.pack(*a))
    fichero_b.write_bytes(formato.pack(*b))
    if salida.exists():
        salida.unlink()
    comando = [str(ejecutable), "--impl", "accelerate_sgemm" if fp32 else "accelerate_dgemm",
               "--n", str(n), "--a", str(fichero_a), "--b", str(fichero_b),
               "--out", str(salida), "--warmups", "1", "--reps", "2"]
    resultado = subprocess.run(comando, check=True, stdout=subprocess.PIPE, text=True)
    tiempos = list(csv.reader(resultado.stdout.splitlines()))
    if len(tiempos) != 2 or any(len(f) != 3 or f[0] != str(i) or not f[1].isdigit() or f[2]
                                for i, f in enumerate(tiempos, start=1)):
        raise ValueError(f"CSV de tiempos inesperado: {tiempos}")
    calculada = formato.unpack(salida.read_bytes())
    columnas = [b[j::n] for j in range(n)]
    for i in range(n):
        fila = a[i * n:(i + 1) * n]
        for j, columna in enumerate(columnas):
            esperado = sum(map(operator.mul, fila, columna))
            if calculada[i * n + j] != esperado:
                raise ValueError(f"C[{i},{j}]: esperado {esperado}, obtenido {calculada[i * n + j]}")
    return calculada[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ejecutable", type=Path)
    parser.add_argument("precision", choices=("fp32", "fp64"))
    parser.add_argument("n", type=int, choices=(2, 17, 256))
    args = parser.parse_args()
    n = args.n
    a, b = ([1, 2, 3, 4], [5, 6, 7, 8]) if n == 2 else (
        valores(n, 5, 13, 1), valores(n, 7, 19, 3))
    with TemporaryDirectory() as tmp:
        carpeta = Path(tmp)
        binario = args.ejecutable.resolve(strict=True)
        comprobar(binario, carpeta, args.precision, n, a, b)
        print(f"{args.precision.upper()} {n}x{n}: PASS ({n*n} valores)")
        if args.precision == "fp64" and n == 2:
            primero = comprobar(binario, carpeta, "fp64", 2,
                                [2**24, 1, 3, 4], [1, 2, 1, 1])
            print(f"Control de precisión FP64: C[0,0] = {primero:.0f}")
