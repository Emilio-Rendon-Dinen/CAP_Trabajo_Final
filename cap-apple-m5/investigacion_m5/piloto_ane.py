"""C3 · Piloto ANE: corrección y tabla CPU_ONLY / CPU_AND_NE con las entradas comunes de C1.

En el Mac (entorno de LEEME.md con coremltools), desde cap-apple-m5:
  python tools/gen_entradas.py --serie ANE --out data/entradas --comparar tests/entradas/manifiesto_ANE.json
  python investigacion_m5/piloto_ane.py verificar
  python investigacion_m5/piloto_ane.py traza --politica CPU_AND_NE --repeticiones 2000

`verificar` predice cada entrada con las dos políticas, guarda cada C, la comprueba con el
verificador C2, comprueba que cambiar B cambia el resultado y escribe la tabla en
results/ane/<sesión>/. La columna hardware_observado se rellena A MANO con el informe de
Xcode y la traza de Instruments: un PASS solo acredita corrección, no el dispositivo.
`traza` repite predicciones de una entrada para capturarlas con Instruments y anota
PID e instantes de inicio/fin para enlazar el intervalo de la traza con la fila.

`--simular` sustituye Core ML por un cálculo en Python para probar el flujo fuera del Mac.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "tools"))
from verificar import TIPOS, buscar_entrada, leer_entrada, verificar  # noqa: E402

POLITICAS = ["CPU_ONLY", "CPU_AND_NE"]
MODELO = RAIZ / "investigacion_m5" / "gemm128.mlpackage"
MANIFIESTO = RAIZ / "tests" / "entradas" / "manifiesto_ANE.json"
DATOS = RAIZ / "data" / "entradas"
COLUMNAS = ["entrada", "politica_solicitada", "veredicto", "error_abs_max", "error_rel_frobenius",
            "dtype_c", "sha256_c", "plan_matmul", "hardware_observado", "evidencia_xcode",
            "evidencia_traza", "notas"]


def hash_paquete(ruta):
    h = hashlib.sha256()
    for f in sorted(p for p in ruta.rglob("*") if p.is_file()):
        h.update(f.relative_to(ruta).as_posix().encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def commit_git():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=RAIZ, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


class CoreML:
    """Un modelo cargado con una política; predict(A, B) devuelve (bytes de C, dtype_c)."""

    def __init__(self, politica):
        import coremltools as ct
        import numpy as np
        self.np = np
        self.modelo = ct.models.MLModel(str(MODELO), compute_units=ct.ComputeUnit[politica])
        spec = self.modelo.get_spec()
        self.entradas = [i.name for i in spec.description.input]
        self.salida = spec.description.output[0].name
        self.n = int(spec.description.input[0].type.multiArrayType.shape[0])
        self.plan = self._plan(ct, politica)

    def _plan(self, ct, politica):
        """Dispositivo PREVISTO por MLComputePlan para cada operación (no es observación)."""
        try:
            from coremltools.models.compute_plan import MLComputePlan
            plan = MLComputePlan.load_from_path(path=self.modelo.get_compiled_model_path(),
                                                compute_units=ct.ComputeUnit[politica])
            partes = []
            for funcion in plan.model_structure.program.functions.values():
                for op in funcion.block.operations:
                    uso = plan.get_compute_device_usage_for_mlprogram_operation(op)
                    if uso is not None:
                        partes.append(f"{op.operator_name}:{type(uso.preferred_compute_device).__name__}")
            return "; ".join(partes) or "sin operaciones con dispositivo"
        except Exception as e:  # el piloto no debe pararse si la API no está disponible
            return f"no disponible ({type(e).__name__}: {e})"

    def predict(self, a, b):
        np = self.np
        forma = (self.n, self.n)
        entrada = {self.entradas[0]: np.array(a, dtype=np.float16).reshape(forma),
                   self.entradas[1]: np.array(b, dtype=np.float16).reshape(forma)}
        c = np.asarray(self.modelo.predict(entrada)[self.salida])
        dtype_c = {np.dtype(np.float16): "fp16", np.dtype(np.float32): "fp32",
                   np.dtype(np.float64): "fp64"}[c.dtype]
        return c.astype(c.dtype.newbyteorder("<")).tobytes(), dtype_c


class Simulado:
    """Producto en Python acumulando en FP32 y salida FP16, para probar el flujo sin Mac."""

    def __init__(self, politica):
        self.n, self.plan = 128, "simulado"

    def predict(self, a, b):
        n, f32, f16 = self.n, struct.Struct("<f"), struct.Struct("<e")
        r = lambda x: f32.unpack(f32.pack(x))[0]
        c = []
        for i in range(n):
            fila = a[i * n:(i + 1) * n]
            for j in range(n):
                s = 0.0
                for k in range(n):
                    s = r(s + fila[k] * b[k * n + j])
                c.append(f16.unpack(f16.pack(s))[0])
        return struct.pack(f"<{n * n}e", *c), "fp16"


def sesion_info(args, motor):
    info = {"fecha": datetime.now().isoformat(timespec="seconds"), "pid": os.getpid(),
            "commit": commit_git(), "modelo": str(MODELO.relative_to(RAIZ)),
            "modelo_sha256": hash_paquete(MODELO), "python": platform.python_version(),
            "sistema": platform.platform(), "macos": platform.mac_ver()[0] or "no es macOS",
            "maquina": platform.machine(), "simulado": args.simular, "comando": " ".join(sys.argv)}
    if not args.simular:
        import coremltools
        info["coremltools"] = coremltools.__version__
    return info


def preparar():
    manifiesto = json.loads(MANIFIESTO.read_text(encoding="utf-8"))
    return manifiesto, [e["A"]["ruta"].rsplit("/", 1)[0] for e in manifiesto["entradas"]]


def cmd_verificar(args):
    motor_cls = Simulado if args.simular else CoreML
    if not args.simular and sys.platform != "darwin":
        sys.exit("Core ML solo predice en macOS. Fuera del Mac usa --simular para probar el flujo.")
    manifiesto, ids = preparar()
    if args.entradas:
        ids = [i for i in ids if any(sel in i for sel in args.entradas)]
    carpeta = RAIZ / "results" / "ane" / (datetime.now().strftime("%Y%m%d-%H%M%S") + ("-simulado" if args.simular else ""))
    (carpeta / "C").mkdir(parents=True)
    sesion = sesion_info(args, motor_cls)
    filas, comprobaciones, fallos = [], [], 0

    for politica in POLITICAS:
        motor = motor_cls(politica)
        sesion.setdefault("plan_por_politica", {})[politica] = motor.plan
        resultados = {}
        for ident in ids:
            entrada = buscar_entrada(manifiesto, ident)
            a, b = (leer_entrada(entrada[x], DATOS) for x in ("A", "B"))
            datos_c, dtype_c = motor.predict(a, b)
            resultados[ident] = datos_c
            ruta_c = carpeta / "C" / f"{politica}__{ident.replace('/', '_')}.bin"
            ruta_c.write_bytes(datos_c)
            inf = verificar(entrada, DATOS, datos_c, dtype_c, "desconocido")
            fallos += inf["veredicto"] == "FALLO"
            filas.append({
                "entrada": ident, "politica_solicitada": politica, "veredicto": inf["veredicto"],
                "error_abs_max": inf.get("error_abs_max", ""), "error_rel_frobenius": inf.get("error_rel_frobenius", ""),
                "dtype_c": dtype_c, "sha256_c": hashlib.sha256(datos_c).hexdigest(), "plan_matmul": motor.plan,
                "hardware_observado": "simulado" if args.simular else "", "evidencia_xcode": "",
                "evidencia_traza": "", "notas": "; ".join(inf["motivos"])})
            print(f"{politica:<11} {inf['veredicto']:<15} {ident}", flush=True)

        # Cambiar B debe cambiar C, y volver a la primera B debe devolver la primera C.
        p1, p2 = (i for i in ids if "par_ane_1" in i), (i for i in ids if "par_ane_2" in i)
        p1, p2 = next(p1, None), next(p2, None)
        if p1 and p2:
            e1 = buscar_entrada(manifiesto, p1)
            a, b1 = (leer_entrada(e1[x], DATOS) for x in ("A", "B"))
            b2 = leer_entrada(buscar_entrada(manifiesto, p2)["B"], DATOS)
            c1, _ = motor.predict(a, b1)
            c2, _ = motor.predict(a, b2)
            c1_otra_vez, _ = motor.predict(a, b1)
            ok = c1 != c2 and c1 == c1_otra_vez and c1 == resultados[p1] and c2 == resultados[p2]
            fallos += not ok
            comprobaciones.append({"politica": politica, "cambiar_B_cambia_C": c1 != c2,
                                   "volver_a_B1_repite_C1": c1 == c1_otra_vez,
                                   "coincide_con_la_tabla": c1 == resultados[p1] and c2 == resultados[p2],
                                   "resultado": "PASS" if ok else "FALLO"})
            print(f"{politica:<11} {'PASS' if ok else 'FALLO':<15} cambiar B cambia C (misma A, B1 → B2 → B1)")

    # Misma entrada, distinta política: ¿salen los mismos bytes? (dato, no criterio)
    por_entrada = {}
    for f in filas:
        por_entrada.setdefault(f["entrada"], set()).add(f["sha256_c"])
    sesion["comprobacion_cambio_B"] = comprobaciones
    sesion["entradas_con_C_distinta_entre_politicas"] = sorted(e for e, h in por_entrada.items() if len(h) > 1)

    with open(carpeta / "tabla_ane.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(filas)
    (carpeta / "sesion.json").write_text(json.dumps(sesion, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Tabla: {carpeta / 'tabla_ane.csv'}\nSesión: {carpeta / 'sesion.json'}")
    print("Rellenar hardware_observado, evidencia_xcode y evidencia_traza con el informe de Xcode y la traza.")
    sys.exit(1 if fallos else 0)


def cmd_traza(args):
    if not args.simular and sys.platform != "darwin":
        sys.exit("La traza se captura en el Mac.")
    manifiesto, ids = preparar()
    ident = next((i for i in ids if args.entrada in i), None) or sys.exit(f"Sin entrada '{args.entrada}'")
    entrada = buscar_entrada(manifiesto, ident)
    a, b = (leer_entrada(entrada[x], DATOS) for x in ("A", "B"))
    motor = (Simulado if args.simular else CoreML)(args.politica)
    motor.predict(a, b)  # carga y primera predicción, fuera del intervalo marcado
    print(f"PID {os.getpid()} · {args.politica} · {ident}. Iniciar ahora la captura en Instruments; "
          f"empieza en {args.espera} s.", flush=True)
    time.sleep(args.espera)
    inicio_ns, inicio = time.monotonic_ns(), datetime.now().isoformat(timespec="milliseconds")
    for _ in range(args.repeticiones):
        motor.predict(a, b)
    fin_ns, fin = time.monotonic_ns(), datetime.now().isoformat(timespec="milliseconds")
    registro = {"pid": os.getpid(), "politica": args.politica, "entrada": ident,
                "repeticiones": args.repeticiones, "inicio": inicio, "fin": fin,
                "duracion_ns": fin_ns - inicio_ns, "modelo_sha256": hash_paquete(MODELO),
                "aviso": "intervalo para localizar la traza; no es una medida de rendimiento"}
    print(json.dumps(registro, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--simular", action="store_true", help="sin Core ML, para probar el flujo")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verificar")
    v.add_argument("--entradas", nargs="+", help="filtrar por parte del id, p. ej. par_ane cero")
    t = sub.add_parser("traza")
    t.add_argument("--politica", choices=POLITICAS, required=True)
    t.add_argument("--entrada", default="par_ane_1")
    t.add_argument("--repeticiones", type=int, default=2000)
    t.add_argument("--espera", type=int, default=10, help="segundos para arrancar Instruments")
    args = p.parse_args()
    cmd_verificar(args) if args.cmd == "verificar" else cmd_traza(args)


if __name__ == "__main__":
    main()
