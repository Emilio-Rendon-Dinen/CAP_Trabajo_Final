"""Prueba de integración de Yide. Ejecutar con la ruta al binario cpu_bench."""
import csv
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

def main():
    if len(sys.argv) != 2:
        raise SystemExit("Uso: python3 tools/prueba_cpu_2x2.py RUTA/AL/cpu_bench")
    binary = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        a, b = folder / "A.f32", folder / "B.f32"
        a.write_bytes(struct.pack("<4f", 1, 2, 3, 4))
        b.write_bytes(struct.pack("<4f", 5, 6, 7, 8))
        for impl in ("ijk", "ikj", "omp"):
            out = folder / (impl + ".f32")
            cmd = [str(binary), "--impl", impl, "--n", "2", "--a", str(a),
                   "--b", str(b), "--out", str(out), "--warmups", "1", "--reps", "2"]
            if impl == "omp":
                cmd.extend(["--threads", "2"])
            run = subprocess.run(cmd, capture_output=True, text=True)
            if run.returncode:
                raise SystemExit(f"{impl}: {run.stderr}")
            values = struct.unpack("<4f", out.read_bytes())
            rows = list(csv.reader(run.stdout.splitlines()))
            if values != (19, 22, 43, 50):
                raise SystemExit(f"{impl}: resultado inesperado {values}")
            if (len(rows) != 2 or any(len(row) != 3 or row[0] != str(i)
                                      or float(row[1]) < 0 or row[2] != ""
                                      for i, row in enumerate(rows, 1))):
                raise SystemExit(f"{impl}: salida de tiempos inesperada {rows}")
            if impl == "omp" and "omp_threads=2" not in run.stderr.splitlines():
                raise SystemExit(f"omp: revisar equipo de hilos: {run.stderr.strip()}")
            print(f"{impl}: PASS {values} | {run.stderr.strip()}")
if __name__ == "__main__":
    main()
