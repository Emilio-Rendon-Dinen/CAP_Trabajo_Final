"""C2 · Controles positivos y negativos del verificador.

Fabrica resultados correctos (simulando acumulación FP16/FP32/FP64) y resultados
estropeados a propósito (transposición, NaN, Inf, forma, bajada a FP32, beta≠0...)
y comprueba que tools/verificar.py acepta los primeros y rechaza los segundos.

Uso, desde cap-apple-m5:
  python tests/controles_verificador.py                 # imprime la tabla
  python tests/controles_verificador.py --guardar results/verificador/controles_E0.txt
Sale con código 1 si algún control no da el veredicto esperado.
"""
import argparse
import json
import platform
import struct
import subprocess
import sys
from datetime import date
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "tools"))
from verificar import TIPOS, buscar_entrada, leer_entrada, verificar  # noqa: E402

MANIFIESTO = RAIZ / "tests" / "entradas" / "manifiesto_E0.json"
DATOS = RAIZ / "data" / "entradas"
PASA = {"PASS"}
FALLA = {"FALLO"}


def empaquetar(valores, tipo):
    return struct.pack(f"<{len(valores)}{TIPOS[tipo][0]}", *valores)


def redondeador(tipo):
    if tipo == "fp64":
        return lambda x: x
    s = struct.Struct("<" + TIPOS[tipo][0])
    return lambda x: s.unpack(s.pack(x))[0]


def gemm_simulado(a, b, n, acumulador, salida):
    """Bucle ijk clásico redondeando cada producto y cada suma al tipo del acumulador."""
    r, r_out = redondeador(acumulador), redondeador(salida)
    columnas = [b[j::n] for j in range(n)]
    c = []
    for i in range(n):
        fila = a[i * n:(i + 1) * n]
        for col in columnas:
            s = 0.0
            for x, y in zip(fila, col):
                s = r(s + r(x * y))
            c.append(r_out(s))
    return c


def transponer(v, n):
    return [v[j * n + i] for i in range(n) for j in range(n)]


class Datos:
    def __init__(self, manifiesto):
        self.manifiesto = manifiesto
        self._cache = {}

    def entrada(self, ident):
        return buscar_entrada(self.manifiesto, ident)

    def abc(self, ident):
        if ident not in self._cache:
            e = self.entrada(ident)
            self._cache[ident] = tuple(leer_entrada(e[x], DATOS) for x in ("A", "B", "C_ref"))
        return self._cache[ident]

    def simulado(self, ident, acumulador, salida):
        clave = (ident, acumulador, salida)
        if clave not in self._cache:
            a, b, _ = self.abc(ident)
            self._cache[clave] = gemm_simulado(a, b, self.entrada(ident)["n"], acumulador, salida)
        return self._cache[clave]


def controles(d):
    """(tipo, descripción, id, función que da (C, dtype_c), acumulador, veredictos esperados, sin C_ref)."""
    E = "E0/{}/n{}/{}/lote1".format
    def ref(ident, tipo):
        return lambda: ([redondeador(tipo)(v) for v in d.abc(ident)[2]], tipo)

    def con_valor(ident, tipo, posicion, valor):
        def f():
            c = list(d.simulado(ident, tipo, tipo))
            c[posicion] = valor
            return c, tipo
        return f

    def perturbado(ident, factor_ulps):
        def f():
            c = list(d.abc(ident)[2])
            c[77] += factor_ulps * abs(c[77]) * 2.0**-52
            return c, "fp64"
        return f

    def producto_con_bt(ident, tipo):
        def f():
            a, b, _ = d.abc(ident)
            n = d.entrada(ident)["n"]
            return gemm_simulado(a, transponer(b, n), n, tipo, tipo), tipo
        return f

    def bajada_fp32(ident):
        def f():
            a, b, _ = d.abc(ident)
            r32 = redondeador("fp32")
            return gemm_simulado([r32(x) for x in a], [r32(x) for x in b], d.entrada(ident)["n"],
                                 "fp64", "fp64"), "fp64"
        return f

    sig17, ale128 = E("ent_signo", 17, "fp32"), E("aleatorio", 128, "fp32")
    ale128_64, ale128_16 = E("aleatorio", 128, "fp64"), E("aleatorio", 128, "fp16")
    man17, perm256 = E("mantisa_fp64", 17, "fp64"), E("permutacion", 256, "fp16")
    cero17 = E("cero", 17, "fp32")
    return [
        # --- Positivos: resultados correctos que deben aceptarse ---
        ("+", "2×2 clásico, C exacta", E("clasico_2x2", 2, "fp32"),
         ref(E("clasico_2x2", 2, "fp32"), "fp32"), "fp32", PASA, False),
        ("+", "enteros con signo n=17, C exacta", sig17, ref(sig17, "fp32"), "fp32", PASA, False),
        ("+", "enteros con signo n=17, ijk acumulando en FP32", sig17,
         lambda: (d.simulado(sig17, "fp32", "fp32"), "fp32"), "fp32", PASA, False),
        ("+", "permutación n=256 FP16, C exacta en FP16", perm256, ref(perm256, "fp16"), "desconocido", PASA, False),
        ("+", "FP64 exacto que no cabe en FP32 (n=17)", man17, ref(man17, "fp64"), "fp64", PASA, False),
        ("+", "aleatorio n=128 FP32, ijk acumulando en FP32", ale128,
         lambda: (d.simulado(ale128, "fp32", "fp32"), "fp32"), "fp32", PASA, False),
        ("+", "ídem, acumulador desconocido", ale128,
         lambda: (d.simulado(ale128, "fp32", "fp32"), "fp32"), "desconocido", PASA, False),
        ("+", "ídem, sin C_ref: referencia propia por muestreo", ale128,
         lambda: (d.simulado(ale128, "fp32", "fp32"), "fp32"), "fp32", PASA, True),
        ("+", "aleatorio n=128 FP64, ijk en FP64", ale128_64,
         lambda: (d.simulado(ale128_64, "fp64", "fp64"), "fp64"), "fp64", PASA, False),
        ("+", "ídem, sin C_ref: referencia propia (productos sin error)", ale128_64,
         lambda: (d.simulado(ale128_64, "fp64", "fp64"), "fp64"), "fp64", PASA, True),
        ("+", "aleatorio n=128 FP64, C_ref desplazada 4 ulps", ale128_64, perturbado(ale128_64, 4), "fp64", PASA, False),
        ("+", "aleatorio n=128 FP16, acumula FP32 y sale FP16", ale128_16,
         lambda: (d.simulado(ale128_16, "fp32", "fp16"), "fp16"), "desconocido", PASA, False),
        ("+", "aleatorio n=128 FP16, acumula en FP16 (etiqueta aparte)", ale128_16,
         lambda: (d.simulado(ale128_16, "fp16", "fp16"), "fp16"), "desconocido", {"PASS_ACUM_FP16"}, False),
        # --- Negativos: resultados erróneos que deben rechazarse ---
        ("−", "C transpuesta (enteros con signo n=17)", sig17,
         lambda: (transponer(d.abc(sig17)[2], 17), "fp32"), "fp32", FALLA, False),
        ("−", "A·Bᵀ en vez de A·B (permutación n=256)", perm256, producto_con_bt(perm256, "fp16"), "desconocido", FALLA, False),
        ("−", "A·Bᵀ en vez de A·B (aleatorio n=128 FP32)", ale128, producto_con_bt(ale128, "fp32"), "fp32", FALLA, False),
        ("−", "ídem, sin C_ref (muestreo)", ale128, producto_con_bt(ale128, "fp32"), "fp32", FALLA, True),
        ("−", "un NaN en C (aleatorio n=128 FP32)", ale128, con_valor(ale128, "fp32", 4242, float("nan")), "fp32", FALLA, False),
        ("−", "un +Inf en C (aleatorio n=128 FP32)", ale128, con_valor(ale128, "fp32", 4242, float("inf")), "fp32", FALLA, False),
        ("−", "falta la última fila (forma)", ale128,
         lambda: (d.simulado(ale128, "fp32", "fp32")[:-128], "fp32"), "fp32", FALLA, False),
        ("−", "C en FP32 declarada como FP64 (tipo)", ale128_64,
         lambda: (d.simulado(ale128, "fp32", "fp32"), "fp32-como-fp64"), "fp64", FALLA, False),
        ("−", "FP64 calculado tras bajar las entradas a FP32", man17, bajada_fp32(man17), "fp64", FALLA, False),
        ("−", "beta≠0: C = A·0 + A (caso cero)", cero17,
         lambda: (list(d.abc(cero17)[0]), "fp32"), "fp32", FALLA, False),
        ("−", "un elemento desviado 1e-9 (aleatorio n=128 FP64)", ale128_64,
         perturbado(ale128_64, 1e-9 * 2.0**52), "fp64", FALLA, False),
        ("−", "aleatorio FP16 acumulado en FP16 declarado como FP32", ale128_16,
         lambda: (d.simulado(ale128_16, "fp16", "fp16"), "fp16"), "fp32", FALLA, False),
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--guardar", type=Path, help="fichero donde guardar la tabla y los informes JSON")
    args = p.parse_args()

    if not (DATOS / "E0").is_dir():
        subprocess.run([sys.executable, str(RAIZ / "tools" / "gen_entradas.py"), "--serie", "E0",
                        "--out", str(DATOS), "--comparar", str(MANIFIESTO)], check=True)
    d = Datos(json.loads(MANIFIESTO.read_text(encoding="utf-8")))
    lineas, informes, errores = [], [], 0
    for tipo, desc, ident, fabricar, acumulador, esperado, sin_ref in controles(d):
        c, dtype_c = fabricar()
        entrada = dict(d.entrada(ident))
        if sin_ref:
            entrada.pop("C_ref")
        if dtype_c == "fp32-como-fp64":  # bytes FP32 que la ruta dice que son FP64
            datos, dtype_c = empaquetar(c, "fp32"), "fp64"
        else:
            datos = empaquetar(c, dtype_c)
        informe = verificar(entrada, DATOS, datos, dtype_c, acumulador)
        ok = informe["veredicto"] in esperado
        errores += not ok
        motivo = "; ".join(informe["motivos"])
        lineas.append(f"{'OK ' if ok else 'MAL'} {tipo} {informe['veredicto']:<15} {desc}"
                      + (f"  [{motivo}]" if motivo else ""))
        informes.append({"control": desc, "tipo": tipo, "esperado": sorted(esperado), **informe})
        print(lineas[-1], flush=True)

    resumen = (f"{len(lineas) - errores}/{len(lineas)} controles con el veredicto esperado "
               f"({sum(i['tipo'] == '+' for i in informes)} positivos, "
               f"{sum(i['tipo'] == '−' for i in informes)} negativos)")
    print(resumen)
    if args.guardar:
        args.guardar.parent.mkdir(parents=True, exist_ok=True)
        cabecera = (f"# Controles del verificador C2 · {date.today().isoformat()} · Python "
                    f"{platform.python_version()} · {platform.system()}\n"
                    f"# Comando: python tests/controles_verificador.py --guardar {args.guardar.as_posix()}\n")
        args.guardar.write_text(cabecera + "\n".join(lineas) + "\n" + resumen + "\n\n# Informes JSON\n"
                                + "\n".join(json.dumps(i, ensure_ascii=False) for i in informes) + "\n",
                                encoding="utf-8")
        print(f"Guardado en {args.guardar}")
    sys.exit(1 if errores else 0)


if __name__ == "__main__":
    main()
