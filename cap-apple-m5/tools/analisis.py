"""C6 · Análisis: cobertura, resumen, cruces y gráficas a partir de los CSV del ejecutor (C4)
y, opcionalmente, de la tabla de energía (C5). Determinista (bootstrap con semilla fija):
desde un clon limpio, los mismos CSV regeneran exactamente las mismas tablas y figuras.

Uso, desde cap-apple-m5:
  python tools/analisis.py --mediciones results/campana/<sesión>/mediciones.csv \\
      [--energia results/campana/<sesión>/energia_CPU_GPU_ANE.csv] \\
      [--comparar cpu_omp_10h accelerate_sgemm] --salida results/analisis/<nombre>

Salidas: cobertura.csv, resumen.csv, cocientes.csv, cruces.csv, latencia.svg, gflops.svg,
cocientes.svg, energia.svg y eficiencia.svg (si hay energía) y LEEME.md con lo que se generó.

Reglas (PROTOCOLO, fase 4):
- Solo entran en tiempos y cruces las ejecuciones con validación PASS o PASS_ACUM_FP16;
  las demás aparecen en cobertura.csv con su motivo.
- Cada bloque aporta UNA cifra por ruta (mediana de sus repeticiones internas); los intervalos
  se calculan por bloques, nunca por repeticiones.
- Cociente T_ref/T_cand por bloque emparejado; mediana e IC 95 % bootstrap por bloques.
  Gana la candidata si el IC queda por encima de 1+margen; la referencia si queda por debajo
  de 1/(1+margen); si no, indeterminado. Un cruce es estable si el nuevo ganador se mantiene
  al menos dos tamaños consecutivos; se informa el intervalo [último tamaño del ganador
  anterior, primer tamaño del nuevo].
- No se mezclan datos fixture con datos reales, ni dominios de energía distintos.
"""
import argparse
import csv
import math
import random
import statistics
import sys
from html import escape
from itertools import combinations
from pathlib import Path

MIN_BLOQUES = 3   # con menos, no hay dispersión que justifique un ganador
MIN_TAMANOS = 4   # un cruce estable necesita dos tamaños a cada lado
VALIDOS = ("PASS", "PASS_ACUM_FP16")
# Paleta categórica de referencia (orden fijo; el color sigue a la ruta, no a su posición).
COLORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Cada familia de rutas conserva su color en todas las figuras; las demás toman los que queden.
FAMILIAS = ["accelerate", "blis_aaplmx", "blis_cpu", "cpu_ikj", "cpu_omp_10h", "cpu_omp_2h", "cpu_omp_4h", "metal"]
TEXTO, TEXTO_2, REJILLA, FONDO = "#191919", "#666666", "#e6e6e6", "#ffffff"


def leer_csv(rutas):
    filas = []
    for ruta in rutas:
        with open(ruta, encoding="utf-8") as f:
            filas += list(csv.DictReader(f))
    return filas


def escribir_csv(ruta, filas, columnas=None):
    columnas = columnas or list(dict.fromkeys(k for f in filas for k in f))
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columnas, restval="NA", lineterminator="\n")
        w.writeheader()
        w.writerows(filas)


def cuartiles(valores):
    v = sorted(valores)
    if len(v) == 1:
        return v[0], v[0]
    q = statistics.quantiles(v, n=4, method="inclusive")
    return q[0], q[2]


def grupo(f):
    return (f["ruta"], f["dtype_a"], f["lote"], f["b_fija"], int(f["n"]))


def por_bloque(filas):
    """{grupo: {bloque: mediana de t_ns de esa ejecución}} solo con ejecuciones válidas."""
    runs = {}
    for f in filas:
        if f["validacion"] in VALIDOS and f["t_ns"] not in ("", "NA"):
            runs.setdefault((grupo(f), f["bloque"], f["run_id"]), []).append(int(f["t_ns"]))
    resultado = {}
    for (g, bloque, _), tiempos in runs.items():
        resultado.setdefault(g, {})[bloque] = statistics.median(tiempos)
    return resultado


def cobertura(filas):
    runs = {}
    for f in filas:
        runs.setdefault((grupo(f), f["run_id"]), f)
    tabla = {}
    for (g, _), f in runs.items():
        t = tabla.setdefault(g, {"ruta": g[0], "dtype": g[1], "lote": g[2], "b_fija": g[3], "n": g[4],
                                 "ejecuciones": 0, "validas": 0, "pass_acum_fp16": 0, "fallos": 0,
                                 "motivos_fallo": set(), "backend_solicitado": f["backend_solicitado"],
                                 "backend_observado": f["backend_observado"],
                                 "nivel_evidencia": f["nivel_evidencia"], "enlace_traza": f["enlace_traza"]})
        t["ejecuciones"] += 1
        if f["validacion"] in VALIDOS:
            t["validas"] += 1
            t["pass_acum_fp16"] += f["validacion"] == "PASS_ACUM_FP16"
        else:
            t["fallos"] += 1
            t["motivos_fallo"].add(f["error"] or f["validacion"])
    salida = []
    for g in sorted(tabla):
        t = tabla[g]
        t["motivos_fallo"] = " | ".join(sorted(t["motivos_fallo"]))
        t["estado"] = "medido" if t["validas"] and not t["fallos"] else ("parcial" if t["validas"] else "sin_datos_validos")
        salida.append(t)
    return salida


def gpu_por_grupo(filas):
    """Mediana por ejecución de gpu_ns (intervalo del command buffer), si la ruta lo da."""
    runs = {}
    for f in filas:
        if f["validacion"] in VALIDOS and f["gpu_ns"] not in ("", "NA"):
            runs.setdefault(grupo(f), {}).setdefault(f["run_id"], []).append(int(f["gpu_ns"]))
    return {g: statistics.median(statistics.median(v) for v in r.values()) for g, r in runs.items()}


def resumen(bloques, flops_por_grupo, energia, gpu):
    filas = []
    for g in sorted(bloques):
        valores = list(bloques[g].values())
        med = statistics.median(valores)
        q1, q3 = cuartiles(valores)
        flops = flops_por_grupo[g]
        fila = {"ruta": g[0], "dtype": g[1], "lote": g[2], "b_fija": g[3], "n": g[4], "bloques": len(valores),
                "t_mediana_ns": med, "t_q1_ns": q1, "t_q3_ns": q3, "GFLOPs_mediana": flops / med,
                "GFLOPs_q1": flops / q3, "GFLOPs_q3": flops / q1,
                "gpu_mediana_ns": gpu.get(g, "NA"), "fraccion_en_gpu": gpu[g] / med if g in gpu else "NA"}
        if energia is not None:
            e = [x for x in energia.get(g, []) if "motivo_ND" not in x or x["motivo_ND"] in ("", "NA")]
            fila["energia_bloques"] = len(e)
            fila["J_por_op_mediana"] = statistics.median(float(x["J_por_op"]) for x in e) if e else "NA"
            fila["GFLOPs_por_W_mediana"] = statistics.median(float(x["GFLOPs_por_W"]) for x in e) if e else "NA"
            fila["energia_ND"] = len(energia.get(g, [])) - len(e)
        filas.append(fila)
    return filas


def bootstrap_mediana(valores, repeticiones, semilla):
    rng = random.Random(semilla)
    medianas = sorted(statistics.median(rng.choices(valores, k=len(valores))) for _ in range(repeticiones))
    return medianas[int(0.025 * repeticiones)], medianas[int(math.ceil(0.975 * repeticiones)) - 1]


def comparar(bloques, ref, cand, margen, repeticiones):
    """Cocientes por tamaño y dictamen de cruce para una pareja de grupos (sin n)."""
    filas = []
    tamanos = sorted({g[4] for g in bloques if g[:4] == ref} & {g[4] for g in bloques if g[:4] == cand})
    for n in tamanos:
        b_ref, b_cand = bloques[(*ref, n)], bloques[(*cand, n)]
        comunes = sorted(set(b_ref) & set(b_cand))
        if not comunes:
            continue
        cocientes = [b_ref[b] / b_cand[b] for b in comunes]
        bajo, alto = bootstrap_mediana(cocientes, repeticiones, f"{ref}:{cand}:{n}")
        if len(comunes) < MIN_BLOQUES:
            gana = "indeterminado"
        elif bajo > 1 + margen:
            gana = cand[0]
        elif alto < 1 / (1 + margen):
            gana = ref[0]
        else:
            gana = "indeterminado"
        filas.append({"referencia": ref[0], "candidata": cand[0], "dtype": ref[1], "lote": ref[2], "b_fija": ref[3],
                      "n": n, "bloques_emparejados": len(comunes), "cociente_mediana": statistics.median(cocientes),
                      "ic95_bajo": bajo, "ic95_alto": alto, "gana": gana})
    return filas, dictamen_cruce(filas, ref[0], cand[0])


def dictamen_cruce(filas, ref, cand):
    """Tramos de tamaños consecutivos con el mismo ganador; solo cuentan los de ≥ 2 tamaños."""
    tramos = []
    for f in filas:
        if tramos and tramos[-1][0] == f["gana"]:
            tramos[-1][1].append(f["n"])
        else:
            tramos.append((f["gana"], [f["n"]]))
    estables = [(g, ns) for g, ns in tramos if g != "indeterminado" and len(ns) >= 2]
    cruces = [f"[{a[1][-1]}, {b[1][0]}] pasa a ganar {b[0]}"
              for a, b in zip(estables, estables[1:]) if a[0] != b[0]]
    if cruces:
        texto = ("varios cruces: " if len(cruces) > 1 else "cruce estable ") + "; ".join(cruces)
    elif not estables:
        texto = "sin ganador sostenido dos tamaños: sin cruce estable"
    else:
        g = estables[0][0]
        texto = f"sin cruce estable: {g} es el único que gana de forma sostenida"
        if g == cand and filas and estables[0][1][0] == filas[0]["n"]:
            texto += " (censura inferior: la candidata ya gana en el primer tamaño)"
    sueltos = [(ns[0], g) for g, ns in tramos if g != "indeterminado" and len(ns) == 1
               and any(g != e for e, _ in estables)]
    if sueltos:
        texto += "; además, en un solo tamaño: " + ", ".join(f"N={n} gana {g}" for n, g in sueltos)
        if sueltos[-1][0] == filas[-1]["n"]:
            texto += " (último medido: haría falta uno mayor para saber si se mantiene)"
    if len(filas) < MIN_TAMANOS:
        texto = (f"solo {len(filas)} tamaños medidos (hacen falta al menos {MIN_TAMANOS}): "
                 "no se puede establecer ni descartar un cruce")
    return {"referencia": ref, "candidata": cand, "dtype": filas[0]["dtype"] if filas else "",
            "tamanos": " ".join(str(f["n"]) for f in filas),
            "ganador_por_tamano": " ".join(f"{f['n']}:{f['gana']}" for f in filas), "dictamen": texto}


# ---------------------------------------------------------------- figuras SVG (sin dependencias)

def figura(paneles, titulo, eje_y, archivo, colores, log_y=True, linea_1=False, nota=""):
    """paneles: [(título, {serie: [(x, y, y_bajo, y_alto, tooltip)]})]; eje x en log2."""
    ancho_p, alto_p, izq, der, arriba, abajo = 420, 280, 70, 120, 76, 54
    columnas = min(2, max(1, len(paneles)))  # los paneles van de dos en dos para que quepan en la página
    filas_p, alto_fila = math.ceil(len(paneles) / columnas) or 1, alto_p + abajo + 30
    W = columnas * (ancho_p + izq + der)
    por_fila = max(1, (W - 16) // 200)  # entradas de leyenda que caben en el ancho
    H = arriba + (filas_p - 1) * alto_fila + alto_p + abajo + 18 * math.ceil(len(colores) / por_fila) + 16
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="{FONDO}"/>',
         f'<text x="16" y="24" font-size="15" font-weight="600" fill="{TEXTO}">{escape(titulo)}</text>']
    if nota:
        s.append(f'<text x="16" y="42" fill="{TEXTO_2}">{escape(nota)}</text>')
    primera = arriba
    for p, (titulo_p, series) in enumerate(paneles):
        x0 = p % columnas * (ancho_p + izq + der) + izq
        arriba = primera + p // columnas * alto_fila
        puntos = [pt for serie in series.values() for pt in serie]
        if not puntos:
            continue
        xs = [pt[0] for pt in puntos]
        ys = [v for pt in puntos for v in (pt[1], pt[2], pt[3]) if v and v > 0] + ([1.0] if linea_1 else [])
        lx0, lx1 = math.log2(min(xs)), math.log2(max(xs))
        if lx0 == lx1:
            lx0, lx1 = lx0 - 1, lx1 + 1
        ty = (lambda v: math.log10(v)) if log_y else (lambda v: v)
        y0, y1 = ty(min(ys)), ty(max(ys))
        if y0 == y1:
            y0, y1 = y0 - 1, y1 + 1
        pad = (y1 - y0) * 0.06
        y0, y1 = y0 - pad, y1 + pad
        X = lambda x: x0 + (math.log2(x) - lx0) / (lx1 - lx0) * ancho_p
        Y = lambda y: arriba + alto_p - (ty(y) - y0) / (y1 - y0) * alto_p
        s.append(f'<text x="{x0}" y="{arriba - 8}" font-weight="600" fill="{TEXTO}">{escape(titulo_p)}</text>')
        # rejilla y ejes
        if log_y:
            marcas = [10 ** e for e in range(math.floor(y0), math.ceil(y1) + 1) if y0 <= e <= y1]
        else:
            paso = 10 ** math.floor(math.log10((y1 - y0) / 4 or 1))
            marcas = [k * paso for k in range(math.ceil(y0 / paso), math.floor(y1 / paso) + 1)]
        for m in marcas:
            yy = Y(m)
            s.append(f'<line x1="{x0}" x2="{x0 + ancho_p}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{REJILLA}"/>')
            s.append(f'<text x="{x0 - 6}" y="{yy + 4:.1f}" text-anchor="end" fill="{TEXTO_2}">{m:g}</text>')
        for x in sorted(set(xs)):
            s.append(f'<text x="{X(x):.1f}" y="{arriba + alto_p + 18}" text-anchor="middle" fill="{TEXTO_2}">{x}</text>')
        s.append(f'<line x1="{x0}" x2="{x0 + ancho_p}" y1="{arriba + alto_p}" y2="{arriba + alto_p}" stroke="{TEXTO_2}"/>')
        s.append(f'<text x="{x0 + ancho_p / 2}" y="{arriba + alto_p + 38}" text-anchor="middle" fill="{TEXTO_2}">N (escala log₂)</text>')
        s.append(f'<text transform="translate({x0 - 52},{arriba + alto_p / 2}) rotate(-90)" text-anchor="middle" '
                 f'fill="{TEXTO_2}">{escape(eje_y)}</text>')
        if linea_1:
            s.append(f'<line x1="{x0}" x2="{x0 + ancho_p}" y1="{Y(1):.1f}" y2="{Y(1):.1f}" stroke="{TEXTO_2}" '
                     f'stroke-dasharray="4 3"/>')
        etiquetas = []
        for nombre, serie in series.items():
            color = colores[nombre]
            serie = sorted(serie)
            camino = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y, *_r) in enumerate(serie))
            s.append(f'<path d="{camino}" fill="none" stroke="{color}" stroke-width="2"/>')
            for x, y, bajo, alto, tip in serie:
                if bajo and alto:
                    s.append(f'<line x1="{X(x):.1f}" x2="{X(x):.1f}" y1="{Y(bajo):.1f}" y2="{Y(alto):.1f}" '
                             f'stroke="{color}" stroke-width="2" stroke-linecap="round"/>')
                s.append(f'<g><title>{escape(tip)}</title><circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="8" '
                         f'fill="transparent"/><circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4" fill="{color}" '
                         f'stroke="{FONDO}" stroke-width="2"/></g>')
            etiquetas.append([Y(serie[-1][1]), nombre, X(serie[-1][0])])
        if len(series) <= 4:  # etiqueta directa al final de cada línea, sin solaparse
            etiquetas.sort()
            for i in range(1, len(etiquetas)):
                etiquetas[i][0] = max(etiquetas[i][0], etiquetas[i - 1][0] + 14)
            for yy, nombre, xx in etiquetas:
                s.append(f'<text x="{xx + 10:.1f}" y="{yy + 4:.1f}" fill="{TEXTO}">{escape(nombre)}</text>')
    # leyenda común (siempre que haya ≥ 2 series)
    presentes = {nombre for _, series in paneles for nombre in series}
    leyenda = [(nombre, color) for nombre, color in colores.items() if nombre in presentes]
    if len(leyenda) >= 2:
        ly = primera + (filas_p - 1) * alto_fila + alto_p + abajo + 4
        for i, (nombre, color) in enumerate(leyenda):
            lx = 16 + (i % por_fila) * 200
            yy = ly + 18 * (i // por_fila)
            s.append(f'<line x1="{lx}" x2="{lx + 18}" y1="{yy - 4}" y2="{yy - 4}" stroke="{color}" stroke-width="2"/>'
                     f'<circle cx="{lx + 9}" cy="{yy - 4}" r="4" fill="{color}"/>'
                     f'<text x="{lx + 24}" y="{yy}" fill="{TEXTO}">{escape(nombre)}</text>')
    s.append("</svg>")
    Path(archivo).write_text("\n".join(s) + "\n", encoding="utf-8", newline="\n")


def paneles_por_dtype(filas, campo, bajo, alto, formato):
    paneles = {}
    for f in filas:
        if f.get(campo) in (None, "NA"):
            continue
        tip = f"{f['ruta']} · {f['dtype']} · N={f['n']}: {formato(f)}"
        v_bajo = f.get(bajo) if bajo else None
        v_alto = f.get(alto) if alto else None
        paneles.setdefault(f"{f['dtype']} · lote {f['lote']}" + (" · B fija" if f["b_fija"] == "1" else ""), {}) \
            .setdefault(f["ruta"], []).append((f["n"], float(f[campo]), v_bajo and float(v_bajo),
                                               v_alto and float(v_alto), tip))
    return sorted(paneles.items())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mediciones", type=Path, nargs="+", required=True)
    p.add_argument("--energia", type=Path, nargs="*")
    p.add_argument("--comparar", nargs=2, action="append", metavar=("REFERENCIA", "CANDIDATA"),
                   help="pareja de rutas; por defecto, todas las parejas con el mismo dtype, lote y B")
    p.add_argument("--dtype", choices=("fp16", "fp32", "fp64"), help="analizar solo esa precisión")
    p.add_argument("--margen", type=float, default=0.05, help="ventaja mínima para declarar ganador (0.05 = 5 %%)")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--salida", type=Path, required=True)
    args = p.parse_args()

    filas = [f for f in leer_csv(args.mediciones) if args.dtype in (None, f["dtype_a"])]
    if not filas:
        sys.exit("Los CSV no tienen filas (con ese --dtype)")
    tipos = {f.get("es_fixture", "0") for f in filas}
    if len(tipos) > 1:
        sys.exit("Se mezclan datos fixture y datos reales: analizarlos por separado")
    es_fixture = tipos == {"1"}
    if es_fixture and "results" in args.salida.resolve().parts:
        sys.exit("Los datos fixture no se guardan en results/: elegir otra carpeta de salida")
    args.salida.mkdir(parents=True, exist_ok=True)

    energia = None
    if args.energia:
        filas_e = leer_csv(args.energia)
        dominios = {f["dominio"] for f in filas_e}
        if len(dominios) != 1:
            sys.exit(f"Dominios de energía distintos ({', '.join(sorted(dominios))}): no se comparan")
        energia = {}
        por_run = {f["run_id"]: f for f in filas if f["run_id"]}
        for f in filas_e:
            base = por_run.get(f["run_id"])
            if base:
                energia.setdefault(grupo(base), []).append(f)

    bloques = por_bloque(filas)
    flops = {grupo(f): float(f["flops"]) * int(f.get("n_ops") or 1) for f in filas}
    tabla_cobertura = cobertura(filas)
    tabla_resumen = resumen(bloques, flops, energia, gpu_por_grupo(filas))
    escribir_csv(args.salida / "cobertura.csv", tabla_cobertura)
    escribir_csv(args.salida / "resumen.csv", tabla_resumen)

    claves = sorted({g[:4] for g in bloques})
    if args.comparar:
        parejas = [(r, c) for ref, cand in args.comparar for r in claves if r[0] == ref
                   for c in claves if c[0] == cand and c[1:] == r[1:]]
        if not parejas:
            sys.exit("Ninguna pareja de --comparar tiene datos válidos con el mismo dtype, lote y B")
    else:
        parejas = [(a, b) for a, b in combinations(claves, 2) if a[1:] == b[1:]]
    cocientes, cruces = [], []
    for ref, cand in parejas:
        filas_c, dictamen = comparar(bloques, ref, cand, args.margen, args.bootstrap)
        cocientes += filas_c
        if filas_c:
            cruces.append(dictamen)
    if cocientes:
        escribir_csv(args.salida / "cocientes.csv", cocientes)
        escribir_csv(args.salida / "cruces.csv", cruces)

    rutas = sorted({f["ruta"] for f in tabla_resumen})
    if len(rutas) > len(COLORES):
        print(f"AVISO: {len(rutas)} rutas y solo {len(COLORES)} colores; las figuras usan las primeras "
              f"{len(COLORES)}: separar en varias figuras con --mediciones filtrados.")
    colores = {r: COLORES[i] for r in rutas for i, familia in enumerate(FAMILIAS) if r.startswith(familia)}
    libres = [c for c in COLORES if c not in colores.values()]
    colores.update(zip([r for r in rutas if r not in colores], libres))
    colores = {r: colores[r] for r in rutas if r in colores}
    visibles = [f for f in tabla_resumen if f["ruta"] in colores]
    nota = "DATOS FIXTURE: no son medidas del M5" if es_fixture else "Mediana por bloques; barra = Q1–Q3"
    figura(paneles_por_dtype([{**f, "t_ms": f["t_mediana_ns"] / 1e6, "q1": f["t_q1_ns"] / 1e6,
                               "q3": f["t_q3_ns"] / 1e6} for f in visibles], "t_ms", "q1", "q3",
                             lambda f: f"{f['t_ms']:.4g} ms ({f['bloques']} bloques)"),
           "Latencia de una petición caliente", "tiempo (ms, log)", args.salida / "latencia.svg", colores, nota=nota)
    figura(paneles_por_dtype(visibles, "GFLOPs_mediana", "GFLOPs_q1", "GFLOPs_q3",
                             lambda f: f"{f['GFLOPs_mediana']:.4g} GFLOP/s"),
           "Rendimiento", "GFLOP/s (log)", args.salida / "gflops.svg", colores, nota=nota)
    if cocientes:
        paneles = {}
        for f in cocientes:
            if f["candidata"] in colores:
                paneles.setdefault(f"T({f['referencia']}) / T(…) · {f['dtype']}", {}).setdefault(
                    f["candidata"], []).append((f["n"], f["cociente_mediana"], f["ic95_bajo"], f["ic95_alto"],
                                                f"{f['candidata']} N={f['n']}: {f['cociente_mediana']:.3g} "
                                                f"[{f['ic95_bajo']:.3g}, {f['ic95_alto']:.3g}] → {f['gana']}"))
        figura(sorted(paneles.items()), "Cociente de tiempos (>1: la candidata es más rápida)",
               "T_ref / T_cand (log)", args.salida / "cocientes.svg", colores, linea_1=True,
               nota=nota.replace("barra = Q1–Q3", "barra = IC 95 % bootstrap por bloques"))
    hay_energia = energia is not None and any(f.get("J_por_op_mediana") not in (None, "NA") for f in visibles)
    nota_energia = nota.replace("; barra = Q1–Q3", "")
    if hay_energia:
        figura(paneles_por_dtype(visibles, "J_por_op_mediana", None, None,
                                 lambda f: f"{f['J_por_op_mediana']:.4g} J/producto"),
               f"Energía por producto · dominio {next(iter(dominios))}", "julios por producto (log)",
               args.salida / "energia.svg", colores, nota=nota_energia)
        figura(paneles_por_dtype(visibles, "GFLOPs_por_W_mediana", None, None,
                                 lambda f: f"{float(f['GFLOPs_por_W_mediana']):.4g} GFLOP/s/W"),
               f"Eficiencia · dominio {next(iter(dominios))}", "GFLOP/s por vatio (log)",
               args.salida / "eficiencia.svg", colores, nota=nota_energia)

    validas = sum(t["validas"] for t in tabla_cobertura)
    total = sum(t["ejecuciones"] for t in tabla_cobertura)
    lineas = ["# Análisis" + (" (DATOS FIXTURE)" if es_fixture else ""), "",
              f"Entradas: {', '.join(m.as_posix() for m in args.mediciones)}",
              f"Ejecuciones válidas: {validas} de {total}. Margen de ventaja: {args.margen:.0%}. "
              f"Bootstrap: {args.bootstrap} remuestreos por bloques, semilla fija.", "",
              "| Fichero | Contenido |", "|---|---|",
              "| cobertura.csv | qué se midió, qué falló y por qué, y la evidencia de cada ruta |",
              "| resumen.csv | mediana y Q1–Q3 por bloques, GFLOP/s" + (", energía" if energia else "") + " |",
              *(["| cocientes.csv | T_ref/T_cand por tamaño con IC 95 % y ganador |",
                 "| cruces.csv | dictamen de cruce por pareja |"] if cocientes else []),
              "| latencia.svg, gflops.svg" + (", cocientes.svg" if cocientes else "") + (", energia.svg, eficiencia.svg" if hay_energia else "") + " | figuras |",
              "", "## Cruces", ""] + [f"- **{c['referencia']} vs {c['candidata']}** ({c['dtype']}): {c['dictamen']}"
                                     for c in cruces]
    if not cruces:
        lineas.append("Una sola ruta: no hay pareja que comparar.")
    lineas += ["", "## Evidencia de cada ruta", "", "| Ruta | N | Hardware observado | Evidencia |", "|---|---|---|---|"]
    evidencia = {}
    for t in tabla_cobertura:
        evidencia.setdefault((t["ruta"], t["dtype"], t["backend_observado"], t["nivel_evidencia"]), []).append(str(t["n"]))
    lineas += [f"| {r} ({d}) | {', '.join(ns)} | {obs} | {niv} |" for (r, d, obs, niv), ns in evidencia.items()]
    lineas += ["", "## Energía", ""]
    if energia is None:
        lineas.append("Sin tabla de energía: N/D en todas las rutas.")
    else:
        todas = [x for e in energia.values() for x in e]
        motivos = sorted({x["motivo_ND"] for x in todas if x.get("motivo_ND") not in (None, "", "NA")})
        n_nd = sum(x.get("motivo_ND") not in (None, "", "NA") for x in todas)
        lineas.append(f"Dominio {next(iter(dominios))}: {len(todas) - n_nd} de {len(todas)} ejecuciones con energía, {n_nd} N/D.")
        lineas += [f"- N/D: {m}" for m in motivos[:5]]
        if len(motivos) > 5:
            lineas.append(f"- … y {len(motivos) - 5} motivos más en la tabla de energía")
    (args.salida / "LEEME.md").write_text("\n".join(lineas) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lineas[2:4]))
    for c in cruces:
        print(f"  {c['referencia']} vs {c['candidata']} ({c['dtype']}): {c['dictamen']}")
    print(f"Salida: {args.salida}")


if __name__ == "__main__":
    main()
