"""C6 · Pruebas del análisis con una campaña sintética (fixture) de cruce conocido.

Rutas sintéticas, 10 bloques × 5 repeticiones, ruido multiplicativo del 3 %:
  cpu_sintetica:  t = 1 µs + n³/10 ns       (poco coste fijo, crece rápido)
  gpu_sintetica:  t = 200 µs + n³/100 ns    (mucho coste fijo, crece despacio)
  doble_rapida:   t = la mitad que la CPU   (gana siempre a la CPU)
El cruce CPU→GPU teórico está en n ≈ 130, así que debe salir el intervalo [64, 256].
Uso, desde cap-apple-m5:  python tests/test_analisis.py
"""
import csv
import filecmp
import random
import subprocess
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "tools"))
from analisis import dictamen_cruce  # noqa: E402
from ejecutor import COLUMNAS  # noqa: E402

TAMANOS = [32, 64, 128, 256, 512, 1024]
RUTAS = {"cpu_sintetica": lambda n: 1e3 + n ** 3 / 10, "gpu_sintetica": lambda n: 2e5 + n ** 3 / 100,
         "doble_rapida": lambda n: (1e3 + n ** 3 / 10) / 2}


def campana(ruta_csv, es_fixture=1, con_fallo=True):
    rng = random.Random(7)
    filas = []
    for n in TAMANOS:
        for bloque in range(1, 11):
            for orden, (ruta, modelo) in enumerate(RUTAS.items(), start=1):
                run_id = f"s-n{n}-b{bloque}-{orden}-{ruta}"
                fallo = con_fallo and ruta == "gpu_sintetica" and n == 1024 and bloque == 3
                base = {c: "" for c in COLUMNAS} | {
                    "esquema": "c4-v1", "es_fixture": es_fixture, "run_id": run_id, "ruta": ruta, "n": n,
                    "m": n, "k": n, "lote": 1, "b_fija": 0, "bloque": bloque, "orden": orden, "dtype_a": "fp32",
                    "flops": 2 * n ** 3, "n_ops": 1, "validacion": "FALLO" if fallo else "PASS",
                    "error": "NaN simulado" if fallo else "", "backend_solicitado": ruta,
                    "backend_observado": "sintetico", "nivel_evidencia": "ninguna"}
                for rep in range(1, 6):
                    t = "NA" if fallo else int(modelo(n) * rng.lognormvariate(0, 0.03))
                    filas.append({**base, "repeticion": rep, "t_ns": t})
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(filas)


def analizar(mediciones, salida, *extra):
    return subprocess.run([sys.executable, str(RAIZ / "tools" / "analisis.py"), "--mediciones", *map(str, mediciones),
                           "--salida", str(salida), *extra], capture_output=True, text=True)


resultados = []


def comprobar(nombre, condicion, detalle=""):
    resultados.append(bool(condicion))
    print(f"{'OK ' if condicion else 'MAL'} {nombre}" + (f"  [{detalle}]" if detalle else ""))


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    campana(tmp / "m.csv")
    r = analizar([tmp / "m.csv"], tmp / "a1")
    comprobar("el análisis termina sin error", r.returncode == 0, r.stderr.strip()[-200:])
    cruces = {(c["referencia"], c["candidata"]): c for c in csv.DictReader(open(tmp / "a1" / "cruces.csv", encoding="utf-8"))}
    cpu_gpu = cruces.get(("cpu_sintetica", "gpu_sintetica"))
    comprobar("cruce CPU→GPU en el intervalo [64, 256]", cpu_gpu and "[64, 256] pasa a ganar gpu_sintetica"
              in cpu_gpu["dictamen"], cpu_gpu and cpu_gpu["dictamen"])
    comprobar("N=128 queda indeterminado (diferencia < 5 %)", cpu_gpu and "128:indeterminado" in cpu_gpu["ganador_por_tamano"],
              cpu_gpu and cpu_gpu["ganador_por_tamano"])
    rapida = cruces.get(("cpu_sintetica", "doble_rapida"))
    comprobar("ruta que gana siempre → sin cruce, censura inferior", rapida and "censura inferior" in rapida["dictamen"],
              rapida and rapida["dictamen"])
    def dictar(*ganan):
        return dictamen_cruce([{"n": 32 * 2 ** i, "gana": g, "dtype": "fp32"} for i, g in enumerate(ganan)], "a", "b")["dictamen"]
    texto = dictar("a", "a", "a", "indeterminado", "b")
    comprobar("victoria solo en el último tamaño → sin cruce, pero se dice", "sin cruce estable" in texto
              and "N=512 gana b" in texto and "último medido" in texto, texto)
    resumen = {(f["ruta"], f["n"]): f for f in csv.DictReader(open(tmp / "a1" / "resumen.csv", encoding="utf-8"))}
    f = resumen[("cpu_sintetica", "1024")]
    esperado = 2 * 1024 ** 3 / (1e3 + 1024 ** 3 / 10)
    comprobar("GFLOP/s = 2n³ / t (CPU, N=1024 ≈ 20)", abs(float(f["GFLOPs_mediana"]) / esperado - 1) < 0.03,
              f"{float(f['GFLOPs_mediana']):.3f} frente a {esperado:.3f}")
    comprobar("el bloque con FALLO se excluye (9 bloques en GPU N=1024)", resumen[("gpu_sintetica", "1024")]["bloques"] == "9")
    cob = {(f["ruta"], f["n"]): f for f in csv.DictReader(open(tmp / "a1" / "cobertura.csv", encoding="utf-8"))}
    comprobar("cobertura muestra el fallo y su motivo", cob[("gpu_sintetica", "1024")]["estado"] == "parcial"
              and "NaN simulado" in cob[("gpu_sintetica", "1024")]["motivos_fallo"])
    comprobar("se generan las figuras", all((tmp / "a1" / x).exists() for x in ("latencia.svg", "gflops.svg", "cocientes.svg")))
    analizar([tmp / "m.csv"], tmp / "a2")
    iguales = all(filecmp.cmp(tmp / "a1" / x, tmp / "a2" / x, shallow=False)
                  for x in ("resumen.csv", "cocientes.csv", "cruces.csv", "latencia.svg", "cocientes.svg"))
    comprobar("determinista: dos ejecuciones dan ficheros idénticos", iguales)
    campana(tmp / "real.csv", es_fixture=0)
    r = analizar([tmp / "m.csv", tmp / "real.csv"], tmp / "a3")
    comprobar("mezclar fixture y datos reales → error", r.returncode != 0 and "fixture" in r.stderr, r.stderr.strip()[-90:])
    r = analizar([tmp / "m.csv"], RAIZ / "results" / "no_debe_existir")
    comprobar("datos fixture en results/ → error", r.returncode != 0 and not (RAIZ / "results" / "no_debe_existir").exists())
    if len(sys.argv) > 1:  # guardar las figuras de ejemplo para revisarlas
        import shutil
        shutil.copytree(tmp / "a1", sys.argv[1], dirs_exist_ok=True)

print(f"{sum(resultados)}/{len(resultados)} pruebas correctas")
sys.exit(0 if all(resultados) else 1)
