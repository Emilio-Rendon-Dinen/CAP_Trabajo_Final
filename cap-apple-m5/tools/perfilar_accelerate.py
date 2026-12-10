"""Captura diagnóstica de SGEMM con Time Profiler en el M5 del proyecto."""
import csv
import filecmp
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from datetime import datetime


RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "investigacion_m5"))
from piloto_cpu import valores


def perfilar():
    candidatos = [RAIZ / "build-m5/src/apple-blas" / carpeta / "apple_blas"
                  for carpeta in ("Release", "")]
    binario = next((p for p in candidatos if p.is_file()), None)
    if binario is None:
        raise SystemExit("Compila el target apple_blas en build-m5 antes de perfilar.")

    base = RAIZ / "results/profiling"
    base.mkdir(parents=True, exist_ok=True)
    prefijo = datetime.now().strftime("accelerate-%Y%m%d-%H%M%S-")
    carpeta = Path(mkdtemp(prefix=prefijo, dir=base))
    traza = carpeta / "accelerate.trace"
    n, repeticiones = 1024, 4000
    print(f"Carpeta de la sesión: {carpeta.relative_to(RAIZ)}", flush=True)
    entorno = os.environ.copy()
    entorno.pop("VECLIB_MAXIMUM_THREADS", None)
    metadatos = dict(operacion="SGEMM", precision="FP32", n=n, warmups=3,
                     reps=repeticiones, plantilla="Time Profiler",
                     politica_hilos="predeterminada de Accelerate; sin límite solicitado",
                     sha256_binario=hashlib.sha256(binario.read_bytes()).hexdigest())

    with TemporaryDirectory() as temp:
        temporal = Path(temp)
        formato = struct.Struct(f"<{n*n}f")
        for nombre, parametros in (("A", (5, 13, 1)), ("B", (7, 19, 3))):
            datos = formato.pack(*valores(n, *parametros))
            (temporal / f"{nombre}.f32").write_bytes(datos)
            metadatos[f"sha256_{nombre}"] = hashlib.sha256(datos).hexdigest()
        (carpeta / "sesion.json").write_text(json.dumps(metadatos, indent=2) + "\n")

        args = [str(binario), "--impl", "accelerate_sgemm", "--n", str(n),
                "--a", str(temporal / "A.f32"), "--b", str(temporal / "B.f32"),
                "--warmups", "3"]
        control, perfilado = temporal / "control.f32", temporal / "perfilado.f32"
        hilos = carpeta / "politica_hilos.txt"
        with hilos.open("w") as log:
            subprocess.run([*args, "--reps", "1", "--out", str(control)],
                           env=entorno, check=True, stdout=subprocess.DEVNULL, stderr=log)
        print(hilos.read_text().strip(), flush=True)

        muestras = carpeta / "repeticiones_perfiladas.csv"
        subprocess.run(["xcrun", "xctrace", "record", "--template", "Time Profiler",
                        "--output", str(traza), "--target-stdout", str(muestras),
                        "--launch", "--", *args, "--reps", str(repeticiones),
                        "--out", str(perfilado)], env=entorno, check=True)
        if not perfilado.is_file() or not filecmp.cmp(control, perfilado, shallow=False):
            raise SystemExit("La ejecución perfilada no terminó con la misma matriz que el control.")
        with muestras.open() as archivo:
            filas = list(csv.reader(archivo))
        if len(filas) != repeticiones or any(
                len(f) != 3 or f[0] != str(i) or not f[1].isdigit() or f[2] != ""
                for i, f in enumerate(filas, 1)):
            raise SystemExit("El registro de repeticiones de la ejecución perfilada está incompleto.")

    subprocess.run(["xcrun", "xctrace", "export", "--input", str(traza),
                    "--toc", "--output", str(carpeta / "indice.xml")], check=True)
    print(f"Captura guardada: {traza.relative_to(RAIZ)}")
    print(f"Para abrirla desde cap-apple-m5: open '{traza.relative_to(RAIZ)}'")


if __name__ == "__main__":
    perfilar()
