"""Compara GEMV de Yide y MPS en el mismo Mac, con A y x idénticas."""
import csv
import hashlib
import json
import random
import struct
import subprocess
import tempfile
from pathlib import Path

from ejecutor import leer_tiempos, sha256_fichero

RAIZ = Path(__file__).resolve().parents[1]
RUTAS = [("cpu_1h", "gemv_bench", "gemv", 1), ("cpu_2h", "gemv_bench", "gemv", 2),
         ("cpu_4h", "gemv_bench", "gemv", 4), ("metal", "gemv_mps", "metal_gemv", None)]
SEMILLA = 20261213
TAMANOS = (2, 17, 128, 512, 2048, 4096)
REPS = 5
WARMUPS = 2


def entradas(n, carpeta):
    # A contiene enteros pequeños y x cuartos exactos. La suma cabe en FP32.
    rng = random.Random(SEMILLA + n)
    x4 = [8, -12] if n == 2 else [b % 9 - 4 for b in rng.randbytes(n)]
    fila = struct.Struct(f"<{n}f")
    (carpeta / "x.bin").write_bytes(fila.pack(*(v / 4 for v in x4)))
    ref = []
    with (carpeta / "A.bin").open("wb") as f:
        for i in range(n):
            a = ([1, 2], [-3, 4])[i] if n == 2 else [b % 9 - 4 for b in rng.randbytes(n)]
            f.write(fila.pack(*a))
            ref.append(sum(v * w for v, w in zip(a, x4)) / 4)
    return ref


def main():
    padre = RAIZ / "results/gemv-m5"
    padre.mkdir(parents=True, exist_ok=True)
    sesion = Path(tempfile.mkdtemp(prefix="gemv-", dir=padre))
    print("Sesión GEMV:", sesion, flush=True)
    metadatos = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=RAIZ, text=True).strip(),
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "semilla": SEMILLA, "warmups": WARMUPS, "reps": REPS, "bloques": 1,
        "operacion": "GEMV FP32, A por filas, alpha=1, beta=0",
        "sha256_script": sha256_fichero(__file__),
        "sha256_ejecutables": {b: sha256_fichero(RAIZ / "build-m5" / b) for b in {r[1] for r in RUTAS}},
        "entradas": {}
    }
    problemas = []
    with tempfile.TemporaryDirectory() as ruta, (sesion / "mediciones.csv").open("w", newline="") as f:
        datos = Path(ruta)
        tabla = csv.writer(f)
        tabla.writerow(["n", "ruta", "rep", "host_ns", "gpu_command_buffer_ns", "validacion", "elementos_verificados", "sha256_y"])
        for n in TAMANOS:
            ref = entradas(n, datos)
            resumen = {k: sha256_fichero(datos / k) for k in ("A.bin", "x.bin")}
            resumen["sha256_referencia"] = hashlib.sha256(struct.pack(f"<{n}f", *ref)).hexdigest()
            metadatos["entradas"][n] = resumen
            orden = list(RUTAS)
            random.Random(SEMILLA + n).shuffle(orden)
            for nombre, exe, impl, hilos in orden:
                y = datos / f"{n}-{nombre}.bin"
                cmd = [str(RAIZ / "build-m5" / exe), "--impl", impl, "--n", str(n),
                       "--a", str(datos / "A.bin"), "--b", str(datos / "x.bin"), "--out", str(y),
                       "--warmups", str(WARMUPS), "--reps", str(REPS)]
                if hilos is not None:
                    cmd += ["--threads", str(hilos)]
                p = subprocess.run(cmd, capture_output=True, text=True)
                for ext, texto in (("out", p.stdout), ("err", p.stderr)):
                    (sesion / f"{n}-{nombre}.{ext}").write_text(texto, encoding="utf-8")
                try:
                    p.check_returncode()
                    tiempos = leer_tiempos(p.stdout, REPS)
                    valores = struct.unpack(f"<{n}f", y.read_bytes())
                    if list(valores) != ref:
                        raise ValueError("El vector calculado difiere de la referencia exacta.")
                    huella = sha256_fichero(y)
                    for i, (host, gpu) in enumerate(tiempos, 1):
                        tabla.writerow([n, nombre, i, host, gpu, "PASS", n, huella])
                    print(f"N={n} {nombre}: PASS ({n} valores)", flush=True)
                except (ValueError, OSError, struct.error, subprocess.CalledProcessError) as e:
                    problemas.append(f"N={n} {nombre}: {e}")
                    tabla.writerow([n, nombre, "", "", "", "FALLO", "", ""])
                    print(problemas[-1], flush=True)
    metadatos["fallos"] = problemas
    (sesion / "sesion.json").write_text(json.dumps(metadatos, ensure_ascii=False, indent=2) + "\n")
    print("CSV:", sesion / "mediciones.csv")
    print(f"{len(problemas)} combinaciones con FALLO")
    return int(bool(problemas))


if __name__ == "__main__":
    raise SystemExit(main())
