"""C5 · Energía: empareja logs de powermetrics con las ejecuciones del ejecutor (C4).

Lee el log de texto de powermetrics (formato de env/powermetrics_piloto.txt), alinea sus
muestras en el tiempo, toma para cada ejecución solo las muestras COMPLETAMENTE dentro de
su ventana (ventana interior, con margen por la incertidumbre del reloj), y calcula:
  potencia media P̄ [W] (ponderada por duración), energía de la ventana E = Σ P·Δt [J],
  julios por producto = P̄ · t_medio_por_producto, GFLOP/s y GFLOP/s/W.
Con muestras de reposo también da la potencia y la energía incrementales, por separado.
Si el dominio no está, la cobertura es insuficiente o la validación falló, la fila es N/D con motivo.

Uso:
  python tools/energia.py --mediciones results/campana/<sesión>/mediciones.csv \\
      --powermetrics results/campana/<sesión>/powermetrics.txt --dominio CPU+GPU+ANE
Comando de captura recomendado (en el Mac, en otra terminal, antes de lanzar el ejecutor):
  sudo powermetrics -i 100 -s cpu_power,gpu_power,ane_power -o powermetrics.txt
"""
import argparse
import csv
import math
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

DOMINIOS = {"CPU": "CPU", "GPU": "GPU", "ANE": "ANE", "CPU+GPU+ANE": "Combined"}
RE_CABECERA = re.compile(r"^\*\*\* Sampled system activity \((.+?)\) \(([\d.]+)ms elapsed\) \*\*\*")
RE_POTENCIA = re.compile(r"^(CPU|GPU|ANE) Power: ([\d.]+) (mW|W)\s*$")
RE_COMBINADA = re.compile(r"^Combined Power \(CPU \+ GPU \+ ANE\): ([\d.]+) (mW|W)\s*$")


def a_vatios(valor, unidad):
    return float(valor) / 1000.0 if unidad == "mW" else float(valor)


def leer_powermetrics(texto):
    """Lista de muestras {cabecera_s, duracion_s, potencias{dominio: W}, avisos}."""
    muestras = []
    for linea in texto.splitlines():
        m = RE_CABECERA.match(linea)
        if m:
            fecha = datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y %z")
            muestras.append({"cabecera_s": fecha.timestamp(), "duracion_s": float(m.group(2)) / 1000.0,
                             "potencias": {}, "avisos": []})
            continue
        if not muestras:
            continue
        actual = muestras[-1]
        m = RE_POTENCIA.match(linea)
        if m:
            dominio, w = m.group(1), a_vatios(m.group(2), m.group(3))
        else:
            m = RE_COMBINADA.match(linea)
            if not m:
                continue
            dominio, w = "Combined", a_vatios(m.group(1), m.group(2))
        previo = actual["potencias"].get(dominio)
        if previo is not None and previo != w:
            actual["avisos"].append(f"{dominio} aparece dos veces con valores distintos ({previo} y {w} W)")
        actual["potencias"].setdefault(dominio, w)
    return muestras


def alinear(muestras):
    """Asigna [inicio, fin] en segundos epoch a cada muestra.

    Las muestras son consecutivas, así que inicio_k = t0 + Σ_{i<k} Δ_i. La cabecera solo tiene
    resolución de 1 s y no sabemos si marca el inicio o el fin de la muestra: se buscan los t0
    compatibles con TODAS las cabeceras bajo cada hipótesis y se toma la unión. Devuelve la
    incertidumbre (± s) del alineamiento; si ninguna hipótesis es compatible, hay muestras
    perdidas o no consecutivas y se lanza ValueError.
    """
    acumulado, inicios = 0.0, []
    for s in muestras:
        inicios.append(acumulado)
        acumulado += s["duracion_s"]
    intervalos = []
    for hipotesis in ("inicio", "fin"):
        bajo, alto = -math.inf, math.inf
        for s, ini in zip(muestras, inicios):
            desplazamiento = ini + (s["duracion_s"] if hipotesis == "fin" else 0.0)
            bajo = max(bajo, s["cabecera_s"] - desplazamiento)
            alto = min(alto, s["cabecera_s"] + 1.0 - desplazamiento)
        if bajo < alto:
            intervalos.append((bajo, alto))
    if not intervalos:
        raise ValueError("las cabeceras no son compatibles con muestras consecutivas: ¿muestras perdidas?")
    bajo, alto = min(i[0] for i in intervalos), max(i[1] for i in intervalos)
    t0, incertidumbre = (bajo + alto) / 2.0, (alto - bajo) / 2.0
    for s, ini in zip(muestras, inicios):
        s["inicio"], s["fin"] = t0 + ini, t0 + ini + s["duracion_s"]
    return incertidumbre


def ventana_interior(muestras, desde, hasta, dominio):
    """Muestras enteramente dentro de [desde, hasta]. Error si alguna no tiene el dominio."""
    dentro = [s for s in muestras if s["inicio"] >= desde and s["fin"] <= hasta]
    sin_dominio = [s for s in dentro if dominio not in s["potencias"]]
    if sin_dominio:
        raise ValueError(f"{len(sin_dominio)} muestras sin el dominio {dominio}")
    return dentro


def energia_julios(muestras, dominio):
    """E = Σ P_i · Δt_i  (W·s = J)."""
    return math.fsum(s["potencias"][dominio] * s["duracion_s"] for s in muestras)


def calcular(mediciones, muestras, incertidumbre, dominio_usuario, margen_s, min_muestras, min_cobertura,
             reposo):
    dominio = DOMINIOS[dominio_usuario]
    por_run = {}
    for f in mediciones:
        por_run.setdefault(f["run_id"], []).append(f)
    filas = []
    for run_id, reps in por_run.items():
        f0 = reps[0]
        inicio, fin = int(f0["inicio_epoch_ns"]) / 1e9, int(f0["fin_epoch_ns"]) / 1e9
        fila = {"run_id": run_id, "ruta": f0["ruta"], "n": f0["n"], "dtype_a": f0["dtype_a"],
                "lote": f0["lote"], "b_fija": f0["b_fija"], "bloque": f0["bloque"],
                "es_fixture": f0.get("es_fixture", ""), "dominio": dominio_usuario,
                "duracion_proceso_s": round(fin - inicio, 6), "incertidumbre_reloj_s": round(incertidumbre, 3)}
        motivo = ""
        if f0["validacion"] not in ("PASS", "PASS_ACUM_FP16"):
            motivo = f"validación {f0['validacion']}"
        tiempos = [int(r["t_ns"]) for r in reps if r["t_ns"] not in ("", "NA")]
        if not motivo and not tiempos:
            motivo = "sin tiempos"
        dentro = []
        if not motivo:
            desde, hasta = inicio + incertidumbre + margen_s, fin - incertidumbre - margen_s
            try:
                dentro = ventana_interior(muestras, desde, hasta, dominio) if hasta > desde else []
            except ValueError as e:
                motivo = f"dominio distinto o ausente: {e}"
        cubierto = math.fsum(s["duracion_s"] for s in dentro)
        if not motivo and (len(dentro) < min_muestras or cubierto < min_cobertura * (fin - inicio)):
            motivo = (f"sin cobertura: {len(dentro)} muestras interiores, {cubierto:.2f} s de "
                      f"{fin - inicio:.2f} s (mínimo {min_muestras} muestras y {min_cobertura:.0%})")
        fila.update({"n_muestras": len(dentro), "cubierto_s": round(cubierto, 6)})
        if motivo:
            fila["motivo_ND"] = motivo
            filas.append(fila)
            continue
        e_ventana = energia_julios(dentro, dominio)
        p_media = e_ventana / cubierto
        t_op = statistics.fmean(tiempos) / 1e9
        flops = float(f0["flops"]) * int(f0.get("n_ops") or 1)
        gflops = flops / t_op / 1e9
        fila.update({
            "P_media_W": p_media, "E_ventana_J": e_ventana, "t_medio_op_s": t_op,
            "J_por_op": p_media * t_op, "GFLOPs": gflops, "GFLOPs_por_W": gflops / p_media,
            "fraccion_tiempo_medido": math.fsum(tiempos) / 1e9 / (fin - inicio),
        })
        if reposo:
            p_reposo = statistics.fmean(s["potencias"][dominio] for s in reposo)
            ruido = statistics.pstdev(s["potencias"][dominio] for s in reposo)
            incremento = p_media - p_reposo
            fila.update({"P_reposo_W": p_reposo, "P_incremental_W": incremento,
                         "J_por_op_incremental": incremento * t_op,
                         "incremental_en_ruido": int(incremento < 2 * ruido)})
        filas.append(fila)
    return filas


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mediciones", type=Path, required=True, help="mediciones.csv del ejecutor")
    p.add_argument("--powermetrics", type=Path, required=True)
    p.add_argument("--dominio", choices=DOMINIOS, default="CPU+GPU+ANE")
    p.add_argument("--margen", type=float, default=0.0, help="segundos extra a recortar en cada extremo")
    p.add_argument("--min-muestras", type=int, default=5)
    p.add_argument("--min-cobertura", type=float, default=0.5, help="fracción mínima de la ventana cubierta")
    p.add_argument("--reposo", nargs=2, metavar=("INICIO_EPOCH_S", "FIN_EPOCH_S"), type=float,
                   help="ventana de reposo; por defecto, las muestras anteriores a la primera ejecución")
    p.add_argument("--salida", type=Path, help="CSV de salida (por defecto energia_<dominio>.csv junto a mediciones)")
    args = p.parse_args()

    muestras = leer_powermetrics(args.powermetrics.read_text(encoding="utf-8", errors="replace"))
    if not muestras:
        sys.exit("No hay muestras de powermetrics en el log")
    avisos = [a for s in muestras for a in s["avisos"]]
    incertidumbre = alinear(muestras)
    with open(args.mediciones, encoding="utf-8") as f:
        mediciones = list(csv.DictReader(f))
    dominio = DOMINIOS[args.dominio]
    if args.reposo:
        desde, hasta = args.reposo
    else:
        desde, hasta = -math.inf, min(int(f["inicio_epoch_ns"]) for f in mediciones) / 1e9 - incertidumbre
    reposo = [s for s in muestras if s["inicio"] >= desde and s["fin"] <= hasta and dominio in s["potencias"]]

    filas = calcular(mediciones, muestras, incertidumbre, args.dominio, args.margen, args.min_muestras,
                     args.min_cobertura, reposo)
    salida = args.salida or args.mediciones.with_name(f"energia_{args.dominio.replace('+', '_')}.csv")
    columnas = list(dict.fromkeys(k for fila in filas for k in fila))
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columnas, restval="NA")
        w.writeheader()
        w.writerows(filas)
    nd = sum("motivo_ND" in f for f in filas)
    print(f"{len(muestras)} muestras · alineamiento ±{incertidumbre:.3f} s · {len(reposo)} muestras de reposo · "
          f"{len(filas)} ejecuciones, {nd} N/D")
    for a in avisos[:5]:
        print("AVISO:", a)
    print(f"Tabla: {salida}")


if __name__ == "__main__":
    main()
