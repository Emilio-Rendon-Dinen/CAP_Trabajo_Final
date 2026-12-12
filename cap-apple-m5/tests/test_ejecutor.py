"""Pruebas del ejecutor (C4) con el programa falso: no mide nada del M5."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
FALSO = ["{python}", "tests/fixtures/gemm_falso.py"]
BASE = {"fixture": True, "serie": "E1", "tamanos": [17], "bloques": 2, "warmups": 1, "reps": 3}
resultados = []


def comprobar(nombre, ok, detalle=""):
    resultados.append(ok)
    print(("OK " if ok else "MAL"), nombre, f" [{detalle}]" if detalle != "" else "")


def ruta(nombre, impl, **extra):
    return {"nombre": nombre, "ejecutable": FALSO, "impl": impl, "dtype": "fp32", "acumulador": "fp64",
            "backend_solicitado": "fixture", **extra}


def lanzar(tmp, nombre, config, *opciones):
    fichero, salida = tmp / f"{nombre}.json", tmp / nombre
    fichero.write_text(json.dumps({**BASE, **config}), encoding="utf-8")
    r = subprocess.run([sys.executable, "tools/ejecutor.py", "--config", str(fichero), "--datos", str(tmp / "datos"),
                        "--salida", str(salida), *opciones], cwd=RAIZ, capture_output=True, text=True)
    filas, sesion = [], {}
    if (salida / "mediciones.csv").exists():
        with open(salida / "mediciones.csv", encoding="utf-8") as f:
            filas = list(csv.DictReader(f))
        sesion = json.loads((salida / "sesion.json").read_text(encoding="utf-8"))
    return r, filas, sesion


with tempfile.TemporaryDirectory() as carpeta:
    tmp = Path(carpeta)
    _, filas, _ = lanzar(tmp, "hilos", {"rutas": [ruta("blis", "blis_sgemm", hilos=4), ruta("omp", "bueno_fp32", hilos=2)]})
    blis = [f for f in filas if f["ruta"] == "blis"]
    omp = [f for f in filas if f["ruta"] == "omp"]
    comprobar("2 rutas × 2 bloques × 3 repeticiones, todas PASS",
              len(filas) == 12 and all(f["validacion"] == "PASS" for f in filas), f"{len(filas)} filas")
    comprobar("BLIS: 4 hilos pedidos y ninguno observado",
              bool(blis) and all((f["hilos_solicitados"], f["hilos_observados"]) == ("4", "") for f in blis))
    errores = list((tmp / "hilos" / "crudos").glob("*blis.err"))
    comprobar("BLIS_NUM_THREADS=4 llega al proceso",
              bool(errores) and all("blis_threads_env=4" in e.read_text(encoding="utf-8") for e in errores))
    comprobar("OpenMP: el equipo medido sí es una observación",
              bool(omp) and all((f["hilos_solicitados"], f["hilos_observados"]) == ("2", "2") for f in omp))

    ausente = {"rutas": [ruta("omp", "bueno_fp32"), {**ruta("no_esta", "x"), "ejecutable": ["build-m5/no_existe"]}]}
    r, filas, _ = lanzar(tmp, "ausente", ausente)
    comprobar("falta un ejecutable → no empieza", r.returncode != 0 and not filas and "no_esta" in r.stderr)
    r, filas, sesion = lanzar(tmp, "omitir", ausente, "--omitir-ausentes")
    comprobar("--omitir-ausentes sigue y lo deja anotado",
              r.returncode == 0 and len(filas) == 6 and sesion.get("rutas_omitidas") == ["no_esta"])

    r, filas, sesion = lanzar(tmp, "energia", {"segundos_objetivo": 0.2, "reps_max": 40, "reposo_s": 1,
                                               "rutas": [ruta("omp", "bueno_fp32")]})
    reps = sesion.get("reps_calibradas", {}).get("omp n=17")
    crudos = [len(c.read_text(encoding="utf-8").splitlines()) for c in (tmp / "energia" / "crudos").glob("*-b*.out")]
    comprobar("energía: una fila por proceso con todas sus repeticiones",
              len(filas) == 2 and all(int(f["reps_agregadas"]) == reps for f in filas) and crudos == [reps] * 2, f"{reps} repeticiones")
    desde, hasta = sesion.get("reposo_epoch_s", [0, 0])
    comprobar("energía: reposo anotado y anterior a las medidas",
              hasta - desde >= 1 and bool(filas) and hasta <= min(int(f["inicio_epoch_ns"]) for f in filas) / 1e9)

print(f"{sum(resultados)}/{len(resultados)} pruebas correctas")
sys.exit(0 if all(resultados) else 1)
