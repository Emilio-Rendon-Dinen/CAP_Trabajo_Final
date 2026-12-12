"""C4 · Ejecutor portable de la campaña GEMM.

Lanza cada ruta con la interfaz común del equipo
  <ejecutable> --impl I --n N --a A --b B --out C --warmups W --reps R [--threads T]
(stdout: una línea `rep,t_ns,gpu_ns` por repetición; diagnósticos `clave=valor` en stderr),
valida el proceso y el resultado con el verificador C2, alterna el orden de las rutas en cada
bloque con una semilla reproducible y guarda un CSV por sesión con commit, parámetros,
tiempos, validación y evidencia, más los stdout/stderr crudos de cada ejecución.

Uso, desde cap-apple-m5:
  python tools/ejecutor.py --config tools/campana_m5.json
  python tools/ejecutor.py --config tests/fixtures/campana_fixture.json      # prueba sin Mac
Para energía, "segundos_objetivo": 25 calibra cada ruta y tamaño con una ejecución corta y
elige las repeticiones para que el proceso dure ese tiempo; "reposo_s" guarda en sesion.json
una ventana de reposo entre la calibración y las medidas. En ese modo el CSV lleva una fila por
proceso (t_ns = media, reps_agregadas = cuántas); los tiempos sueltos quedan en crudos/. Antes de empezar se comprueba que
existen todos los ejecutables; --omitir-ausentes quita las rutas que falten.
Las campañas marcadas "fixture": true se guardan en tests/fixtures/salidas/, nunca en results/.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import math
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "tools"))
from verificar import buscar_entrada, verificar  # noqa: E402

VERSION_ESQUEMA = "c4-v2"
COLUMNAS = [
    "esquema", "es_fixture", "maquina", "commit", "sesion", "run_id", "tamano_bloque", "bloque", "orden",
    "repeticion", "ruta", "operacion", "m", "n", "k", "lote", "b_fija", "dtype_a", "dtype_b", "dtype_acum",
    "dtype_c", "backend_solicitado", "backend_observado", "nivel_evidencia", "enlace_traza",
    "hilos_solicitados", "hilos_observados", "modo_tiempo", "t_ns", "gpu_ns", "n_ops", "reps_agregadas", "flops",
    "validacion", "error_abs_max", "error_rel_frobenius", "codigo_salida", "error",
    "inicio_epoch_ns", "fin_epoch_ns", "entrada_id", "sha256_a", "sha256_b", "sha256_c", "comando",
]
OBLIGATORIOS_RUTA = ["nombre", "ejecutable", "impl", "dtype", "backend_solicitado"]


def sha256_fichero(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def expandir(parte):
    return sys.executable if parte == "{python}" else parte


def resolver_ejecutable(ruta):
    """Ruta absoluta del ejecutable o del script, si existe, para guardar su hash."""
    for parte in ruta["ejecutable"]:
        p = Path(expandir(parte))
        p = p if p.is_absolute() else RAIZ / p
        if p.is_file() and p.resolve() != Path(sys.executable).resolve():
            return p
    return None


def cargar_config(ruta):
    config = json.loads(Path(ruta).read_text(encoding="utf-8"))
    for clave in ("serie", "tamanos", "bloques", "warmups", "reps", "rutas"):
        if clave not in config:
            sys.exit(f"Falta '{clave}' en {ruta}")
    nombres = [r.get("nombre") for r in config["rutas"]]
    if len(set(nombres)) != len(nombres):
        sys.exit("Hay rutas con el mismo nombre")
    for r in config["rutas"]:
        faltan = [c for c in OBLIGATORIOS_RUTA if c not in r]
        if faltan:
            sys.exit(f"A la ruta {r.get('nombre')} le falta: {', '.join(faltan)}")
    return config


def preparar_entradas(config, datos):
    """Genera (o reutiliza) las entradas de C1 y devuelve el manifiesto."""
    tipos = sorted({r["dtype"] for r in config["rutas"]})
    manifiesto = datos / f"manifiesto_{config['serie']}.json"
    necesarios = {(config.get("caso", "aleatorio"), n, t) for n in config["tamanos"] for t in tipos}
    if manifiesto.exists():
        m = json.loads(manifiesto.read_text(encoding="utf-8"))
        presentes = {(e["caso"], e["n"], e["dtype"]) for e in m["entradas"] if e["lote"] == 1}
        if necesarios <= presentes:
            return m, manifiesto
    comando = [sys.executable, str(RAIZ / "tools" / "gen_entradas.py"), "--serie", config["serie"],
               "--out", str(datos), "--tamanos", *map(str, config["tamanos"]), "--tipos", *tipos,
               "--casos", config.get("caso", "aleatorio"), "--lotes", "1"]
    subprocess.run(comando, check=True, stdout=subprocess.DEVNULL)
    return json.loads(manifiesto.read_text(encoding="utf-8")), manifiesto


def leer_tiempos(stdout, reps):
    """Valida el formato `rep,t_ns,gpu_ns` y devuelve [(t_ns, gpu_ns|'')]."""
    lineas = [l for l in stdout.splitlines() if l.strip()]
    if len(lineas) != reps:
        raise ValueError(f"{len(lineas)} líneas de tiempo, esperadas {reps}")
    tiempos = []
    for i, linea in enumerate(lineas, start=1):
        campos = linea.split(",")
        if len(campos) != 3 or campos[0] != str(i) or not campos[1].isdigit() or int(campos[1]) <= 0 \
                or (campos[2] and not campos[2].isdigit()):
            raise ValueError(f"línea de tiempo no válida: {linea!r}")
        tiempos.append((int(campos[1]), campos[2]))
    return tiempos


def leer_diagnostico(stderr):
    diag = {}
    for linea in stderr.splitlines():
        if "=" in linea:
            for trozo in linea.split():
                if "=" in trozo:
                    clave, valor = trozo.split("=", 1)
                    diag[clave] = valor
    return diag


def es_blis(ruta):
    return ruta["impl"].startswith("blis")


def hilos_solicitados(ruta):
    """En BLIS la petición real es BLIS_NUM_THREADS; en las demás rutas, --threads."""
    return ruta.get("hilos", ruta.get("entorno", {}).get("BLIS_NUM_THREADS", ""))


def repeticiones(config, n):
    return int(config.get("reps_por_n", {}).get(str(n), config["reps"]))


def ejecutar_ruta(ruta, entrada, datos, carpeta, run_id, config, reps):
    """Ejecuta una ruta una vez y devuelve (campos comunes, lista de tiempos)."""
    n = entrada["n"]
    salida_c = carpeta / "tmp" / f"{run_id}.bin"
    salida_c.parent.mkdir(exist_ok=True)
    salida_c.unlink(missing_ok=True)
    comando = [expandir(p) for p in ruta["ejecutable"]] + [
        "--impl", ruta["impl"], "--n", str(n), "--a", str(datos / entrada["A"]["ruta"]),
        "--b", str(datos / entrada["B"]["ruta"]), "--out", str(salida_c),
        "--warmups", str(config["warmups"]), "--reps", str(reps)]
    if "hilos" in ruta:
        comando += ["--threads", str(ruta["hilos"])]
    entorno = {**os.environ, **{k: str(v) for k, v in ruta.get("entorno", {}).items()}}
    if es_blis(ruta) and "hilos" in ruta:
        entorno["BLIS_NUM_THREADS"] = str(ruta["hilos"])  # blis_bench solo imprime --threads
    inicio = time.time_ns()
    try:
        proc = subprocess.run(comando, cwd=RAIZ, capture_output=True, text=True, env=entorno,
                              timeout=config.get("timeout_s", 600))
        codigo, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        codigo, out, err = "timeout", e.stdout or "", (e.stderr or "") + "\nTIMEOUT"
    except OSError as e:
        codigo, out, err = "no_ejecutable", "", str(e)
    fin = time.time_ns()
    (carpeta / "crudos" / f"{run_id}.out").write_text(out if isinstance(out, str) else out.decode(), encoding="utf-8")
    (carpeta / "crudos" / f"{run_id}.err").write_text(err if isinstance(err, str) else err.decode(), encoding="utf-8")

    informe = {"veredicto": "FALLO", "motivos": []}
    tiempos, sha_c = [], ""
    if codigo != 0:
        informe["motivos"].append(f"código de salida {codigo}")
    else:
        try:
            tiempos = leer_tiempos(out, reps)
        except ValueError as e:
            informe["motivos"].append(str(e))
        if not salida_c.exists():
            informe["motivos"].append("no se escribió C")
        elif not informe["motivos"]:
            datos_c = salida_c.read_bytes()
            sha_c = hashlib.sha256(datos_c).hexdigest()
            informe = verificar(entrada, datos, datos_c, ruta.get("dtype_c", ruta["dtype"]),
                                ruta.get("acumulador", "desconocido"))
    if not config.get("guardar_c", False):
        salida_c.unlink(missing_ok=True)

    diag = leer_diagnostico(err)
    base = {
        "codigo_salida": codigo, "inicio_epoch_ns": inicio, "fin_epoch_ns": fin,
        "hilos_solicitados": hilos_solicitados(ruta),
        # Solo cuenta el equipo OpenMP medido por el programa. blis_threads_env es una petición.
        "hilos_observados": "" if es_blis(ruta) else diag.get("omp_threads", ""),
        "validacion": informe["veredicto"], "error": "; ".join(informe.get("motivos", [])),
        "error_abs_max": informe.get("error_abs_max", ""),
        "error_rel_frobenius": informe.get("error_rel_frobenius", ""),
        "sha256_c": sha_c, "comando": " ".join(comando),
    }
    return base, tiempos


def calibrar(config, manifiesto, datos, carpeta, sesion):
    """Repeticiones por (ruta, n) para que cada proceso dure ~segundos_objetivo."""
    reps = {}
    for n in config["tamanos"]:
        for ruta in config["rutas"]:
            base, tiempos = ejecutar_ruta(ruta, entrada_de(config, manifiesto, n, ruta), datos, carpeta,
                                          f"{sesion}-calibracion-n{n}-{ruta['nombre']}", config, config["reps"])
            if not tiempos:
                sys.exit(f"Falla la calibración de {ruta['nombre']} n={n}: {base['error']}")
            pedidas = math.ceil(config["segundos_objetivo"] * 1e9 / statistics.median(tiempos_ns(tiempos)))
            reps[ruta["nombre"], n] = min(pedidas, config.get("reps_max", 50000))
            aviso = " (limitadas por reps_max: proceso más corto)" if reps[ruta["nombre"], n] < pedidas else ""
            print(f"calibración n={n} {ruta['nombre']}: {reps[ruta['nombre'], n]} repeticiones{aviso}", flush=True)
    return reps


def tiempos_ns(tiempos):
    return [t for t, _ in tiempos]


def entrada_de(config, manifiesto, n, ruta):
    return buscar_entrada(manifiesto, f"{config['serie']}/{config.get('caso', 'aleatorio')}"
                                      f"/n{n}/{ruta['dtype']}/lote1")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--datos", type=Path, default=RAIZ / "data" / "entradas")
    p.add_argument("--salida", type=Path, help="carpeta de la sesión (por defecto se calcula)")
    p.add_argument("--omitir-ausentes", action="store_true", help="seguir sin las rutas cuyo ejecutable no exista")
    args = p.parse_args()

    config = cargar_config(args.config)
    ausentes = [r["nombre"] for r in config["rutas"] if resolver_ejecutable(r) is None]
    if ausentes and not args.omitir_ausentes:
        sys.exit(f"Faltan los ejecutables de: {', '.join(ausentes)}. Compilarlos o usar --omitir-ausentes.")
    config["rutas"] = [r for r in config["rutas"] if r["nombre"] not in ausentes]
    if not config["rutas"]:
        sys.exit("No queda ninguna ruta que ejecutar")
    fixture = bool(config.get("fixture"))
    maquina = config.get("maquina") or platform.node() or "desconocida"
    sesion = datetime.now().strftime("%Y%m%d-%H%M%S")
    base_salida = RAIZ / ("tests/fixtures/salidas" if fixture else "results/campana")
    carpeta = args.salida or base_salida / f"{sesion}-{config.get('nombre', config['serie'])}"
    destino = carpeta.resolve()
    if fixture and (RAIZ / "results") in destino.parents:
        sys.exit("Una campaña fixture no puede escribir en results/: sus datos no son del M5")
    if not fixture and (RAIZ / "tests" / "fixtures") in destino.parents:
        sys.exit("Una campaña real no puede escribir en la carpeta de fixtures")
    (carpeta / "crudos").mkdir(parents=True, exist_ok=False)

    manifiesto, ruta_manifiesto = preparar_entradas(config, args.datos)
    commit = git("rev-parse", "HEAD") or "desconocido"
    sucio = bool(git("status", "--porcelain", "--untracked-files=no"))
    rutas = config["rutas"]
    sesion_info = {
        "esquema": VERSION_ESQUEMA, "sesion": sesion, "es_fixture": fixture, "maquina": maquina,
        "commit": commit, "arbol_con_cambios": sucio, "python": platform.python_version(),
        "sistema": platform.platform(), "procesador": platform.machine(), "inicio": datetime.now().isoformat(),
        "config": config, "rutas_omitidas": ausentes, "config_sha256": sha256_fichero(args.config),
        "manifiesto": str(ruta_manifiesto), "manifiesto_sha256": sha256_fichero(ruta_manifiesto),
        "ejecutables": {r["nombre"]: ({"ruta": str(e), "sha256": sha256_fichero(e)} if (e := resolver_ejecutable(r))
                                      else "no encontrado") for r in rutas},
        "comando": " ".join(sys.argv),
    }
    if sucio:
        print("AVISO: hay cambios sin commit; el commit anotado no identifica exactamente el código medido.")

    reps_calibradas = {}
    if "segundos_objetivo" in config:
        reps_calibradas = calibrar(config, manifiesto, args.datos, carpeta, sesion)
        sesion_info["reps_calibradas"] = {f"{r} n={n}": v for (r, n), v in reps_calibradas.items()}
    if config.get("reposo_s"):
        print(f"Reposo de {config['reposo_s']} s: no usar el equipo", flush=True)
        desde = time.time()
        time.sleep(config["reposo_s"])
        sesion_info["reposo_epoch_s"] = [desde, time.time()]

    ruta_csv = carpeta / "mediciones.csv"
    resumen = {}
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        for n in config["tamanos"]:
            for bloque in range(1, config["bloques"] + 1):
                orden = list(rutas)
                random.Random(f"{config.get('semilla_orden', 20261210)}:{n}:{bloque}").shuffle(orden)
                for pos, ruta in enumerate(orden, start=1):
                    entrada = entrada_de(config, manifiesto, n, ruta)
                    run_id = f"{sesion}-n{n}-b{bloque}-{pos}-{ruta['nombre']}"
                    reps = reps_calibradas.get((ruta["nombre"], n), repeticiones(config, n))
                    base, tiempos = ejecutar_ruta(ruta, entrada, args.datos, carpeta, run_id, config, reps)
                    comun = {
                        "esquema": VERSION_ESQUEMA, "es_fixture": int(fixture), "maquina": maquina,
                        "commit": commit, "sesion": sesion, "run_id": run_id, "tamano_bloque": n,
                        "bloque": bloque, "orden": pos, "ruta": ruta["nombre"],
                        "operacion": config.get("operacion", "gemm"), "m": n, "n": n, "k": n, "lote": 1,
                        "b_fija": int(entrada["b_fija"]), "dtype_a": ruta["dtype"], "dtype_b": ruta["dtype"],
                        "dtype_acum": ruta.get("acumulador", "desconocido"),
                        "dtype_c": ruta.get("dtype_c", ruta["dtype"]),
                        "backend_solicitado": ruta["backend_solicitado"],
                        "backend_observado": ruta.get("backend_observado", "sin_verificar"),
                        "nivel_evidencia": ruta.get("nivel_evidencia", "ninguna"),
                        "enlace_traza": ruta.get("enlace_traza", ""),
                        "modo_tiempo": ruta.get("modo_tiempo", "peticion_caliente"),
                        "n_ops": 1, "reps_agregadas": 1, "flops": 2 * n ** 3, "entrada_id": entrada["A"]["ruta"].rsplit("/", 1)[0],
                        "sha256_a": entrada["A"]["sha256"], "sha256_b": entrada["B"]["sha256"], **base,
                    }
                    if reps_calibradas and tiempos:
                        gpu = [int(g) for _, g in tiempos if g]
                        comun["reps_agregadas"] = len(tiempos)
                        tiempos = [(round(statistics.fmean(tiempos_ns(tiempos))),
                                    round(statistics.fmean(gpu)) if gpu else "")]
                    filas = [{**comun, "repeticion": i, "t_ns": t, "gpu_ns": g}
                             for i, (t, g) in enumerate(tiempos, start=1)] or \
                            [{**comun, "repeticion": "", "t_ns": "NA", "gpu_ns": ""}]
                    w.writerows(filas)
                    f.flush()
                    clave = (ruta["nombre"], n)
                    resumen.setdefault(clave, []).append(base["validacion"])
                    print(f"n={n:<5} bloque {bloque} #{pos} {ruta['nombre']:<22} {base['validacion']:<15}"
                          f"{(' ' + base['error']) if base['error'] else ''}", flush=True)

    shutil.rmtree(carpeta / "tmp", ignore_errors=True)
    sesion_info["fin"] = datetime.now().isoformat()
    sesion_info["validacion_por_ruta_y_n"] = {f"{r} n={n}": v for (r, n), v in resumen.items()}
    (carpeta / "sesion.json").write_text(json.dumps(sesion_info, indent=1, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    fallos = sum(v.count("FALLO") for v in resumen.values())
    print(f"CSV: {ruta_csv}\nSesión: {carpeta / 'sesion.json'}\n{fallos} ejecuciones con FALLO "
          "(quedan en el CSV y se excluyen del análisis)")


if __name__ == "__main__":
    main()
