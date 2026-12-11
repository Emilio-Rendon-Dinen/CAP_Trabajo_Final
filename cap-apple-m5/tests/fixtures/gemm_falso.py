"""Programa FALSO con la interfaz común de las rutas, solo para probar el ejecutor sin Mac.

--impl elige el comportamiento:
  bueno_fp32 / bueno_fp64   producto correcto (bucle ijk en Python)
  transpuesto_fp32          escribe Cᵀ (debe salir FALLO en la validación)
  falla                     termina con código 3 sin escribir C
  formato                   imprime tiempos con formato incorrecto
Sus tiempos son los de Python y NO representan ninguna ruta real.
"""
import argparse
import struct
import sys
import time

p = argparse.ArgumentParser()
for opcion in ("--impl", "--a", "--b", "--out"):
    p.add_argument(opcion, required=True)
for opcion in ("--n", "--warmups", "--reps"):
    p.add_argument(opcion, type=int, required=True)
p.add_argument("--threads", type=int, default=1)
args = p.parse_args()
print(f"threads_requested={args.threads}", file=sys.stderr)
print(f"omp_threads={args.threads}", file=sys.stderr)

if args.impl == "falla":
    print("error simulado", file=sys.stderr)
    sys.exit(3)

fmt = "d" if args.impl.endswith("fp64") else "f"
n = args.n
a = struct.unpack(f"<{n * n}{fmt}", open(args.a, "rb").read())
b = struct.unpack(f"<{n * n}{fmt}", open(args.b, "rb").read())
columnas = [b[j::n] for j in range(n)]


def producto():
    return [sum(x * y for x, y in zip(a[i * n:(i + 1) * n], col)) for i in range(n) for col in columnas]


for _ in range(args.warmups):
    producto()
for r in range(1, args.reps + 1):
    t0 = time.perf_counter_ns()
    c = producto()
    t = time.perf_counter_ns() - t0
    print(f"{r};{t}" if args.impl == "formato" else f"{r},{t},")
if args.impl.startswith("transpuesto"):
    c = [c[j * n + i] for i in range(n) for j in range(n)]
open(args.out, "wb").write(struct.pack(f"<{n * n}{fmt}", *c))
