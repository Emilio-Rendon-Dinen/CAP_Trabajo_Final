"""Comprobar el resultado completo de GEMM con las mismas entradas en FP32 y FP16."""
import argparse
import operator
import random
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


RAIZ = Path(__file__).resolve().parents[1]


def comprobar(carpeta, binario, n):
    seed = 20261211
    rng = random.Random(seed)
    a = [rng.randint(-2, 2) for _ in range(n * n)]
    b = [rng.randint(-2, 2) for _ in range(n * n)]
    columnas = [b[j::n] for j in range(n)]
    referencia = []
    for i in range(n):
        fila = a[i*n:(i+1)*n]
        # A y B se escriben en mitades. Cada producto es un múltiplo de 1/4.
        referencia.extend(sum(map(operator.mul, fila, col)) / 4 for col in columnas)

    print(f"N={n} semilla={seed} referencia=producto_entero_escalado", flush=True)
    for impl, precision, codigo in (("metal_sgemm", "FP32", "f"), ("metal_gemm_fp16", "FP16", "e")):
        formato = struct.Struct(f"<{n*n}{codigo}")
        entrada_a = carpeta / f"A-{precision}.bin"
        entrada_b = carpeta / f"B-{precision}.bin"
        salida = carpeta / f"C-{precision}.bin"
        entrada_a.write_bytes(formato.pack(*(x / 2 for x in a)))
        entrada_b.write_bytes(formato.pack(*(x / 2 for x in b)))
        subprocess.run(
            [str(binario), "--impl", impl, "--n", str(n), "--a", str(entrada_a),
             "--b", str(entrada_b), "--out", str(salida), "--warmups", "0", "--reps", "1"],
            check=True, stdout=subprocess.DEVNULL,
        )
        datos = salida.read_bytes()
        if len(datos) != formato.size:
            raise SystemExit(f"{precision}: salida de {len(datos)} bytes, se esperaban {formato.size}")
        for indice, (valor, esperado) in enumerate(zip(formato.unpack(datos), referencia)):
            if valor != esperado:
                fila, columna = divmod(indice, n)
                raise SystemExit(f"{precision}: C[{fila},{columna}] esperado {esperado}, obtenido {valor}")
        print(f"Metal/MPS {precision} {n}x{n}: PASS ({n*n} valores verificados)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=[17, 256], default=17)
    args = parser.parse_args()
    binario = RAIZ / "build-m5/apple_mps"
    if not binario.is_file():
        parser.error(f"Compila primero {binario}")
    with TemporaryDirectory() as carpeta:
        comprobar(Path(carpeta), binario, args.n)


if __name__ == "__main__":
    main()
