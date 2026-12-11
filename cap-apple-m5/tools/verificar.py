"""C2 · Verificador independiente de resultados GEMM (contrato c1-v1).

Comprueba un fichero C producido por cualquier ruta (CPU, BLIS, Accelerate, GPU,
Core ML...) contra una entrada del manifiesto de C1, aplicando la política de
error de investigacion_m5/CONTRATO.md §6: tamaño/forma, finitud, igualdad exacta
en los casos exactos y cota γ_K en los aleatorios. Solo biblioteca estándar.

Uso:
  python tools/verificar.py --manifiesto tests/entradas/manifiesto_E0.json --datos data/entradas \\
      --id E0/aleatorio/n128/fp32/lote1 --c resultado.bin --dtype-c fp32 --acumulador desconocido

Veredictos: PASS · PASS_ACUM_FP16 (solo cumple la cota con acumulación FP16) ·
NO_INFORMATIVO (K·u ≥ 1, la cota no dice nada) · FALLO. Código de salida 1 solo en FALLO.
"""
import argparse
import hashlib
import json
import math
import random
import struct
import sys
from operator import mul
from pathlib import Path

TIPOS = {"fp16": ("e", 2, 2.0**-11), "fp32": ("f", 4, 2.0**-24), "fp64": ("d", 8, 2.0**-53)}
N_MUESTRA = 4096  # elementos comprobados cuando no hay C_ref (n > 256)


def leer_valores(datos, tipo):
    fmt, tam, _ = TIPOS[tipo]
    return struct.unpack(f"<{len(datos) // tam}{fmt}", datos)


def leer_entrada(fichero, raiz):
    """Lee A, B o C_ref y comprueba que su hash es el del manifiesto."""
    datos = (raiz / fichero["ruta"]).read_bytes()
    if hashlib.sha256(datos).hexdigest() != fichero["sha256"]:
        raise SystemExit(f"La entrada {fichero['ruta']} no coincide con el manifiesto; regenerarla con gen_entradas.py")
    return leer_valores(datos, fichero["dtype"])


def buscar_entrada(manifiesto, ident):
    ident = ident.strip("/")
    for e in manifiesto["entradas"]:
        if e["A"]["ruta"].rsplit("/", 1)[0] == ident:
            return e
    raise SystemExit(f"No hay ninguna entrada '{ident}' en el manifiesto")


def gamma(k, u):
    return None if k * u >= 1 else k * u / (1 - k * u)


def elementos_a_comprobar(n, completo):
    if completo or n * n <= N_MUESTRA:
        return range(n * n)
    esquinas = {0, n - 1, (n - 1) * n, n * n - 1}
    return sorted(esquinas | set(random.Random(n).sample(range(n * n), N_MUESTRA)))


def referencia_elemento(fila, columna, tipo_entrada):
    """C_ij exacto redondeado una vez a FP64 (productos sin error + fsum)."""
    if tipo_entrada != "fp64":
        return math.fsum(map(mul, fila, columna))
    terminos = []
    for x, y in zip(fila, columna):
        terminos += producto_sin_error(x, y)
    return math.fsum(terminos)


def producto_sin_error(x, y):
    """(p, e) con p + e = x·y exactamente (FMA en Python ≥ 3.13; si no, Dekker)."""
    p = x * y
    if hasattr(math, "fma"):
        return p, math.fma(x, y, -p)
    def partir(v):
        t = 134217729.0 * v
        alto = t - (t - v)
        return alto, v - alto
    xa, xb = partir(x)
    ya, yb = partir(y)
    return p, ((xa * ya - p) + xa * yb + xb * ya) + xb * yb


def verificar(entrada, raiz, datos_c, dtype_c, acumulador="desconocido"):
    n, k, lote, dtype_in = entrada["n"], entrada["k"], entrada["lote"], entrada["dtype"]
    informe = {"id": entrada["A"]["ruta"].rsplit("/", 1)[0], "dtype_entrada": dtype_in,
               "dtype_c": dtype_c, "acumulador": acumulador, "exacto": entrada["exacto"], "motivos": []}

    # 1. Forma: el tamaño en bytes debe ser exactamente lote·n·n·bytes.
    esperado = lote * n * n * TIPOS[dtype_c][1]
    if len(datos_c) != esperado:
        informe["motivos"].append(f"forma: {len(datos_c)} bytes, esperados {esperado} "
                                  f"({lote}×{n}×{n} {dtype_c})")
        informe["veredicto"] = "FALLO"
        return informe
    c = leer_valores(datos_c, dtype_c)

    # 2. Finitud.
    no_finitos = sum(1 for v in c if not math.isfinite(v))
    informe["no_finitos"] = no_finitos
    if no_finitos:
        informe["motivos"].append(f"{no_finitos} valores NaN/Inf")
        informe["veredicto"] = "FALLO"
        return informe

    a = leer_entrada(entrada["A"], raiz)
    b = leer_entrada(entrada["B"], raiz)
    c_ref = leer_entrada(entrada["C_ref"], raiz) if "C_ref" in entrada else None
    indices = elementos_a_comprobar(n, c_ref is not None)
    u_c = TIPOS[dtype_c][2]
    if acumulador != "desconocido":
        candidatos = [acumulador]
    else:
        candidatos = ["fp32" if dtype_in == "fp16" else dtype_in]
        if dtype_in == "fp16":
            candidatos.append("fp16")
    gammas = {acc: gamma(k, TIPOS[acc][2]) for acc in candidatos}
    violaciones = {acc: 0 for acc in candidatos}
    distintos = transpuesta = 0
    err_max = suma_err2 = suma_ref2 = 0.0

    for p in range(lote):
        base_a = p * n * n
        base_b = 0 if entrada["b_fija"] else p * n * n
        columnas = [b[base_b + j:base_b + n * n:n] for j in range(n)]
        abs_columnas = [list(map(abs, col)) for col in columnas]
        fila_actual, fila, abs_fila = None, None, None
        for idx in indices:
            i, j = divmod(idx, n)
            if i != fila_actual:
                fila_actual = i
                fila = a[base_a + i * n:base_a + (i + 1) * n]
                abs_fila = list(map(abs, fila))
            ref = c_ref[p * n * n + idx] if c_ref else referencia_elemento(fila, columnas[j], dtype_in)
            valor = c[p * n * n + idx]
            err = abs(valor - ref)
            err_max = max(err_max, err)
            suma_err2 += err * err
            suma_ref2 += ref * ref
            if entrada["exacto"]:
                if valor != ref:
                    distintos += 1
                    if c_ref and valor == c_ref[p * n * n + j * n + i]:
                        transpuesta += 1
                continue
            abs_ab = math.fsum(map(mul, abs_fila, abs_columnas[j]))
            for acc, g in gammas.items():
                # 2^-52·|ref|: holgura por el redondeo de la propia referencia a FP64.
                if g is not None and err > g * abs_ab + (u_c + 2.0**-52) * abs(ref):
                    violaciones[acc] += 1

    comprobados = len(indices) * lote
    informe.update({
        "elementos_comprobados": comprobados,
        "muestreo": c_ref is None and n * n > N_MUESTRA,
        "error_abs_max": err_max,
        "error_rel_frobenius": math.sqrt(suma_err2 / suma_ref2) if suma_ref2 else math.sqrt(suma_err2),
    })

    if entrada["exacto"]:
        if distintos:
            informe["motivos"].append(f"caso exacto: {distintos}/{comprobados} elementos distintos de C_ref")
            if transpuesta == distintos:
                informe["motivos"].append("todos coinciden con C_ref transpuesta: orientación equivocada")
        informe["veredicto"] = "FALLO" if distintos else "PASS"
        return informe

    principal = candidatos[0]
    informe["cota"] = {acc: {"gamma_K": g, "violaciones": violaciones[acc]} for acc, g in gammas.items()}
    if gammas[principal] is None:
        informe["motivos"].append(f"K·u_acc ≥ 1 con acumulación {principal}: la cota no informa")
        informe["veredicto"] = "NO_INFORMATIVO"
    elif violaciones[principal] == 0:
        informe["veredicto"] = "PASS"
    elif len(candidatos) > 1 and gammas["fp16"] is not None and violaciones["fp16"] == 0:
        informe["motivos"].append("incumple la cota FP32 pero cumple la de acumulación FP16")
        informe["veredicto"] = "PASS_ACUM_FP16"
    else:
        informe["motivos"].append(f"{violaciones[principal]}/{comprobados} elementos fuera de la cota "
                                  f"(acumulación {principal})")
        informe["veredicto"] = "FALLO"
    return informe


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifiesto", type=Path, required=True)
    p.add_argument("--datos", type=Path, help="carpeta de las entradas (por defecto, la del manifiesto)")
    p.add_argument("--id", required=True, help="p. ej. E0/aleatorio/n128/fp32/lote1")
    p.add_argument("--c", type=Path, required=True, help="resultado a comprobar")
    p.add_argument("--dtype-c", choices=TIPOS, required=True)
    p.add_argument("--acumulador", choices=[*TIPOS, "desconocido"], default="desconocido")
    args = p.parse_args()

    manifiesto = json.loads(args.manifiesto.read_text(encoding="utf-8"))
    entrada = buscar_entrada(manifiesto, args.id)
    informe = verificar(entrada, args.datos or args.manifiesto.parent, args.c.read_bytes(),
                        args.dtype_c, args.acumulador)
    print(json.dumps(informe, ensure_ascii=False))
    print(f"{informe['veredicto']}: {informe['id']}" +
          (f" · {'; '.join(informe['motivos'])}" if informe["motivos"] else ""), file=sys.stderr)
    sys.exit(1 if informe["veredicto"] == "FALLO" else 0)


if __name__ == "__main__":
    main()
