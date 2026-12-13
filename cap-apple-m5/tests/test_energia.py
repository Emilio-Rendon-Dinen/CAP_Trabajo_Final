"""C5 · Pruebas del script de energía con logs sintéticos de valor conocido y el log real del piloto.

Uso, desde cap-apple-m5:  python tests/test_energia.py
"""
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "tools"))
from energia import acotar, calcular, energia_julios, leer_powermetrics  # noqa: E402

ZONA = timezone(timedelta(hours=1))
T0 = 1_796_900_000  # segundo entero, como las cabeceras de powermetrics


def log_sintetico(muestras, inicio=T0, unidad="mW", duplicar_gpu=None):
    """muestras: lista de (duración_s, {dominio: valor}). Cabecera = fin de la muestra, truncada a 1 s."""
    lineas, t = [], float(inicio)
    for duracion, potencias in muestras:
        t += duracion
        fecha = datetime.fromtimestamp(math.floor(t), tz=ZONA).strftime("%a %b %d %H:%M:%S %Y %z")
        lineas += ["", f"*** Sampled system activity ({fecha}) ({duracion * 1000:.2f}ms elapsed) ***", ""]
        for dominio in ("CPU", "GPU", "ANE"):
            if dominio in potencias:
                lineas.append(f"{dominio} Power: {potencias[dominio]:g} {unidad}")
        if "Combined" in potencias:
            lineas.append(f"Combined Power (CPU + GPU + ANE): {potencias['Combined']:g} {unidad}")
        if duplicar_gpu is not None:
            lineas.append(f"GPU Power: {duplicar_gpu:g} {unidad}")
    return "\n".join(lineas) + "\n"


def fila(run_id, inicio, fin, t_ns, reps=3, validacion="PASS", flops=2e9):
    return [{"run_id": run_id, "ruta": "prueba", "n": "1000", "dtype_a": "fp32", "lote": "1", "b_fija": "0",
             "bloque": "1", "es_fixture": "1", "inicio_epoch_ns": str(int(inicio * 1e9)),
             "fin_epoch_ns": str(int(fin * 1e9)), "t_ns": str(t_ns), "flops": str(flops), "n_ops": "1",
             "validacion": validacion} for _ in range(reps)]


def potencias(cpu, gpu=0, ane=0):
    return {"CPU": cpu, "GPU": gpu, "ANE": ane, "Combined": cpu + gpu + ane}


resultados = []


def comprobar(nombre, condicion, detalle=""):
    resultados.append(bool(condicion))
    print(f"{'OK ' if condicion else 'MAL'} {nombre}" + (f"  [{detalle}]" if detalle else ""))


# 1. Ejemplo exacto del checklist: 2 W durante 10 s = 20 J (en mW y en W).
for unidad, valor in (("mW", 2000), ("W", 2)):
    m = leer_powermetrics(log_sintetico([(1.0, potencias(valor))] * 10, unidad=unidad))
    e = energia_julios(m, "Combined")
    comprobar(f"2 W × 10 s = 20 J (log en {unidad})", e == 20.0, f"{e} J")

# 2. Flujo completo: 10 s de reposo a 0,5 W y 30 s de trabajo a 2 W.
reposo = [(1.0, potencias(500))] * 10
trabajo = [(1.0, potencias(1500, 400, 100))] * 30
muestras = leer_powermetrics(log_sintetico(reposo + trabajo))
acotar(muestras)
medidas = fila("r1", T0 + 10, T0 + 40, t_ns=500_000_000)
en_reposo = [s for s in muestras if s["fin"] <= T0 + 10]
f = calcular(medidas, muestras, "CPU+GPU+ANE", 0.0, 5, 0.5, en_reposo)[0]
comprobar("potencia media = 2 W", abs(f["P_media_W"] - 2.0) < 1e-12, f"{f['P_media_W']} W")
comprobar("julios por producto = 2 W × 0,5 s = 1 J", abs(f["J_por_op"] - 1.0) < 1e-12, f"{f['J_por_op']} J")
comprobar("GFLOP/s = 2e9 / 0,5 s = 4 y GFLOP/s/W = 2", abs(f["GFLOPs"] - 4) < 1e-9 and abs(f["GFLOPs_por_W"] - 2) < 1e-9)
comprobar("incremental sobre reposo = 1,5 W → 0,75 J", abs(f["J_por_op_incremental"] - 0.75) < 1e-12)
comprobar("las muestras de reposo no se cuelan en la ventana", f["n_muestras"] >= 15 and
          all(abs(s["potencias"]["Combined"] - 0.5) < 1e-12 for s in en_reposo), f"{f['n_muestras']} muestras")
comprobar("el dominio CPU solo es 1,5 W (no se suma al agregado)",
          abs(calcular(medidas, muestras, "CPU", 0.0, 5, 0.5, [])[0]["P_media_W"] - 1.5) < 1e-12)

# 3. Rechazos.
sin_ane = leer_powermetrics(log_sintetico([(1.0, {"CPU": 2000, "Combined": 2000})] * 40))
acotar(sin_ane)
sin_uso = leer_powermetrics(log_sintetico([(1.0, potencias(1500))] * 40))
acotar(sin_uso)
f = calcular(medidas, sin_uso, "ANE", 0.0, 5, 0.5, [])[0]
comprobar("ANE a 0 W → 0 J y sin eficiencia, no un error", f.get("J_por_op") == 0 and f.get("GFLOPs_por_W") == "NA")
f = calcular(medidas, sin_ane, "ANE", 0.0, 5, 0.5, [])[0]
comprobar("dominio ausente → N/D", "dominio" in f.get("motivo_ND", ""), f.get("motivo_ND"))
f = calcular(fila("r2", T0 + 12, T0 + 15, 1000), muestras, "CPU+GPU+ANE", 0.0, 5, 0.5, [])[0]
comprobar("bloque demasiado corto → N/D sin cobertura", "sin cobertura" in f.get("motivo_ND", ""), f.get("motivo_ND"))
f = calcular(fila("r3", T0 + 10, T0 + 40, 1000, validacion="FALLO"), muestras, "CPU+GPU+ANE", 0.0, 5, 0.5, [])[0]
comprobar("validación FALLO → N/D", "validación" in f.get("motivo_ND", ""))
con_hueco = muestras[:12] + muestras[30:]  # se pierden 18 de las 30 muestras de la carga
f = calcular(medidas, con_hueco, "CPU+GPU+ANE", 0.0, 5, 0.5, [])[0]
comprobar("muestras perdidas → N/D sin cobertura", "sin cobertura" in f.get("motivo_ND", ""), f.get("motivo_ND"))
# La cabecera puede marcar el inicio o el fin: en ambos casos solo entran muestras de la carga.
for s in muestras:
    s["cabecera_s"] -= 1
acotar(muestras)
f = calcular(medidas, muestras, "CPU+GPU+ANE", 0.0, 5, 0.5, [])[0]
comprobar("cabecera al inicio de la muestra → misma potencia", abs(f["P_media_W"] - 2.0) < 1e-12, f"{f['n_muestras']} muestras")
dup = leer_powermetrics(log_sintetico([(1.0, potencias(1000, 200))], duplicar_gpu=300))
comprobar("GPU duplicada con valores distintos → aviso", dup[0]["avisos"], dup[0]["avisos"][:1])

# 4. Log real del piloto de Emilio.
real = leer_powermetrics((RAIZ / "env" / "powermetrics_piloto.txt").read_text(encoding="utf-8"))
comprobar("log real: 5 muestras, 126/48/49/86/69 mW combinados",
          [round(s["potencias"]["Combined"] * 1000) for s in real] == [126, 48, 49, 86, 69],
          f"{len(real)} muestras")

print(f"{sum(resultados)}/{len(resultados)} pruebas correctas")
sys.exit(0 if all(resultados) else 1)
