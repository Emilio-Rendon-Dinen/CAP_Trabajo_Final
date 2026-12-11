"""C1 · Generador de las entradas comunes del experimento (contrato c1-v1).

Escribe A, B y la referencia C_ref en bytes canónicos (little-endian, por filas,
sin relleno) y un manifiesto JSON con el SHA-256 de cada fichero. Solo usa la
biblioteca estándar de Python, así que funciona igual en Windows, Linux y el Mac.
El contrato completo está en investigacion_m5/CONTRATO.md.

Uso:
  python tools/gen_entradas.py --serie E0 --out data/entradas
  python tools/gen_entradas.py --serie E0 --out data/entradas --comparar tests/entradas/manifiesto_E0.json
  python tools/gen_entradas.py --serie E1 --tipos fp32 --out data/e1
  python tools/gen_entradas.py --serie ANE --out data/entradas --comparar tests/entradas/manifiesto_ANE.json
"""
import argparse
import hashlib
import json
import math
import struct
import sys
from operator import mul
from pathlib import Path

VERSION = "c1-v1"
SEMILLA_BASE = 20261210
MASCARA = 2**64 - 1

# formato struct, bytes por elemento, u (unidad de redondeo), mayor entero M tal que
# todos los enteros de [-M, M] son exactos en ese tipo.
TIPOS = {
    "fp16": ("e", 2, 2.0**-11, 2**11),
    "fp32": ("f", 4, 2.0**-24, 2**24),
    "fp64": ("d", 8, 2.0**-53, 2**53),
}

SERIES = {
    # serie: (tamaños, casos, lotes, n máximo con referencia)
    "E0": ([2, 17, 128, 256],
           ["clasico_2x2", "identidad", "permutacion", "cero", "ent_signo", "mantisa_fp64", "aleatorio"],
           [1], 256),
    "E1": ([32, 64, 128, 256, 512, 1024, 2048], ["aleatorio"], [1], 256),
    "E2": ([128, 512], ["aleatorio"], [1, 4, 16], 128),
    # C3 · piloto ANE: forma fija del modelo gemm128 (FP16, n=128). par_ane_1 y par_ane_2
    # comparten A y solo cambian B, para comprobar que cambiar B cambia el resultado.
    "ANE": ([128], ["par_ane_1", "par_ane_2", "identidad", "permutacion", "cero", "ent_signo", "aleatorio"],
            [1], 128),
}
TIPOS_POR_SERIE = {"ANE": ["fp16"]}


class SplitMix64:
    """Generador SplitMix64: fácil de reimplementar en C++, Swift o Julia."""

    def __init__(self, semilla):
        self.estado = semilla & MASCARA

    def siguiente(self):
        self.estado = (self.estado + 0x9E3779B97F4A7C15) & MASCARA
        z = self.estado
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASCARA
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASCARA
        return z ^ (z >> 31)

    def uniforme(self):
        """Real en [-1, 1) con 53 bits aleatorios."""
        return (self.siguiente() >> 11) * 2.0**-52 - 1.0

    def entero(self, m):
        """Entero en [-m, m]."""
        return self.siguiente() % (2 * m + 1) - m

    def permutacion(self, n):
        p = list(range(n))
        for i in range(n - 1, 0, -1):
            j = self.siguiente() % (i + 1)
            p[i], p[j] = p[j], p[i]
        return p


def semilla(*partes):
    """Semilla derivada de (semilla base, caso, n, matriz, índice de lote)."""
    texto = ":".join(str(p) for p in (SEMILLA_BASE, *partes))
    return int.from_bytes(hashlib.sha256(texto.encode()).digest()[:8], "little")


def redondear(valores, tipo):
    fmt = f"<{len(valores)}{TIPOS[tipo][0]}"
    return list(struct.unpack(fmt, struct.pack(fmt, *valores)))


def magnitud_entera(n):
    """Mayor m <= 8 tal que n·m² <= 2048: el producto es exacto incluso en FP16."""
    return max(1, min(8, math.isqrt(2048 // n) if n <= 2048 else 1))


def generar_par(caso, n, tipo, indice):
    """Devuelve (A, B, exacto) como listas de n·n valores ya representables en `tipo`."""
    # Los casos par_ane_* comparten la misma A.
    ra = SplitMix64(semilla("par_ane" if caso.startswith("par_ane") else caso, n, "A", indice))
    rb = SplitMix64(semilla(caso, n, "B", indice))
    m = magnitud_entera(n)
    enteros_a = lambda: [float(ra.entero(m)) for _ in range(n * n)]
    if caso == "clasico_2x2":
        a, b = [1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]
    elif caso == "identidad":
        a, b = enteros_a(), [1.0 if i == j else 0.0 for i in range(n) for j in range(n)]
    elif caso == "permutacion":
        p = rb.permutacion(n)
        a, b = enteros_a(), [1.0 if j == p[i] else 0.0 for i in range(n) for j in range(n)]
    elif caso == "cero":
        a, b = enteros_a(), [0.0] * (n * n)
    elif caso == "ent_signo" or caso.startswith("par_ane"):
        a, b = enteros_a(), [float(rb.entero(m)) for _ in range(n * n)]
    elif caso == "mantisa_fp64":
        # 2^26 + r con r impar no cabe en FP32: detecta una bajada silenciosa a FP32.
        a = [2.0**26 + ra.entero(4) for _ in range(n * n)]
        b = [float(rb.entero(1)) for _ in range(n * n)]
    elif caso == "aleatorio":
        escala = 1.0 / math.sqrt(n)
        a = [ra.uniforme() * escala for _ in range(n * n)]
        b = [rb.uniforme() for _ in range(n * n)]
    else:
        raise ValueError(f"Caso desconocido: {caso}")
    a, b = redondear(a, tipo), redondear(b, tipo)
    if caso == "aleatorio":
        exacto = False
    elif caso == "mantisa_fp64":
        exacto = True
    else:
        exacto = n * max(map(abs, a), default=0) * max(map(abs, b), default=0) <= TIPOS[tipo][3]
    return a, b, exacto


def _producto_exacto_fma(x, y):
    p = x * y
    return p, math.fma(x, y, -p)


def _producto_exacto_dekker(x, y):
    def partir(v):
        c = 134217729.0 * v
        alto = c - (c - v)
        return alto, v - alto
    p = x * y
    xa, xb = partir(x)
    ya, yb = partir(y)
    return p, ((xa * ya - p) + xa * yb + xb * ya) + xb * yb


producto_exacto = _producto_exacto_fma if hasattr(math, "fma") else _producto_exacto_dekker


def referencia(a, b, n, tipo):
    """C = A·B redondeado una sola vez a FP64 a partir de las entradas ya redondeadas."""
    columnas = [b[j::n] for j in range(n)]
    c = []
    for i in range(n):
        fila = a[i * n:(i + 1) * n]
        if tipo == "fp64":
            for col in columnas:
                terminos = []
                for x, y in zip(fila, col):
                    terminos.extend(producto_exacto(x, y))
                c.append(math.fsum(terminos))
        else:
            # Producto de dos FP16/FP32 es exacto en FP64; fsum redondea una vez.
            c.extend(math.fsum(map(mul, fila, col)) for col in columnas)
    return c


def escribir(ruta, valores, tipo, raiz):
    fmt = f"<{len(valores)}{TIPOS[tipo][0]}"
    datos = struct.pack(fmt, *valores)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(datos)
    return {"ruta": ruta.relative_to(raiz).as_posix(), "dtype": tipo, "bytes": len(datos),
            "sha256": hashlib.sha256(datos).hexdigest()}


def casos_aplicables(casos, n, tipo):
    for caso in casos:
        if caso == "clasico_2x2" and n != 2:
            continue
        if caso == "mantisa_fp64" and tipo != "fp64":
            continue
        yield caso


def generar(serie, tamanos, tipos, casos, lotes, b_fija, n_ref, raiz):
    entradas = []
    for n in tamanos:
        for tipo in tipos:
            for caso in casos_aplicables(casos, n, tipo):
                for lote in lotes:
                    carpeta = raiz / serie / caso / f"n{n}" / tipo / (f"lote{lote}" + ("_bfija" if b_fija else ""))
                    pares = [generar_par(caso, n, tipo, 0 if b_fija else i) for i in range(lote)]
                    if b_fija:
                        pares = [(generar_par(caso, n, tipo, i)[0], pares[0][1], pares[0][2])
                                 for i in range(lote)]
                    todos_a = [v for a, _, _ in pares for v in a]
                    todos_b = pares[0][1] if b_fija else [v for _, b, _ in pares for v in b]
                    registro = {
                        "serie": serie, "caso": caso, "m": n, "n": n, "k": n, "dtype": tipo,
                        "lote": lote, "b_fija": b_fija, "exacto": all(p[2] for p in pares),
                        "A": escribir(carpeta / "A.bin", todos_a, tipo, raiz),
                        "B": escribir(carpeta / "B.bin", todos_b, tipo, raiz),
                    }
                    if n <= n_ref:
                        ref = [v for a, b, _ in pares for v in referencia(a, b, n, tipo)]
                        registro["C_ref"] = escribir(carpeta / "C_ref.bin", ref, "fp64", raiz)
                    entradas.append(registro)
                    print(f"{serie} {caso:<13} n={n:<5} {tipo} lote={lote}"
                          f"{' B fija' if b_fija else ''} exacto={registro['exacto']}", flush=True)
    return entradas


def comparar(entradas, ruta_manifiesto):
    esperado = json.loads(Path(ruta_manifiesto).read_text(encoding="utf-8"))
    huellas = lambda lista: {(f["ruta"], f["sha256"]) for e in lista
                             for f in (e.get("A"), e.get("B"), e.get("C_ref")) if f}
    actual, previo = huellas(entradas), huellas(esperado["entradas"])
    diferencias = sorted(actual ^ previo)
    for ruta, sha in diferencias:
        origen = "nuevo" if (ruta, sha) in actual else "manifiesto"
        print(f"DIFERENCIA ({origen}): {ruta} {sha}")
    return not diferencias


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--serie", choices=SERIES, default="E0")
    p.add_argument("--out", type=Path, default=Path("data/entradas"))
    p.add_argument("--tamanos", type=int, nargs="+", help="sustituye los tamaños de la serie")
    p.add_argument("--tipos", nargs="+", choices=TIPOS, help="por defecto los tres (en ANE, solo fp16)")
    p.add_argument("--casos", nargs="+", help="sustituye los casos de la serie")
    p.add_argument("--lotes", type=int, nargs="+", help="sustituye los lotes de la serie")
    p.add_argument("--b-fija", action="store_true", help="familia con B compartida por todo el lote")
    p.add_argument("--n-ref", type=int, help="n máximo para escribir C_ref")
    p.add_argument("--comparar", type=Path, help="manifiesto con el que deben coincidir los hashes")
    args = p.parse_args()

    tamanos, casos, lotes, n_ref = SERIES[args.serie]
    tipos = args.tipos or TIPOS_POR_SERIE.get(args.serie, list(TIPOS))
    entradas = generar(args.serie, args.tamanos or tamanos, tipos, args.casos or casos,
                       args.lotes or lotes, args.b_fija,
                       args.n_ref if args.n_ref is not None else n_ref, args.out)
    manifiesto = {
        "contrato": VERSION,
        "semilla_base": SEMILLA_BASE,
        "generador": "tools/gen_entradas.py (SplitMix64, semilla = sha256(base:caso:n:matriz:indice)[:8] LE)",
        "formato": "little-endian, por filas (row-major), sin relleno; lote = matrices consecutivas",
        "operacion": "C = A·B, alpha=1, beta=0, sin transponer; C_ref en fp64 redondeado una vez",
        "unidad_redondeo": {t: v[2] for t, v in TIPOS.items()},
        "entradas": entradas,
    }
    destino = args.out / f"manifiesto_{args.serie}{'_bfija' if args.b_fija else ''}.json"
    destino.write_text(json.dumps(manifiesto, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Manifiesto: {destino} ({len(entradas)} entradas)")
    if args.comparar:
        if not comparar(entradas, args.comparar):
            sys.exit("FALLO: los hashes no coinciden con el manifiesto de referencia")
        print(f"OK: hashes idénticos a {args.comparar}")


if __name__ == "__main__":
    main()
