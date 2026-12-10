# C1 · Contrato común de entradas y política de error (c1-v1)

Todas las rutas (CPU C++/OpenMP, BLIS, Accelerate, GPU MPS, Core ML y AMX) leen las mismas entradas y se juzgan con la misma regla. Las entradas no se versionan: se regeneran con [`tools/gen_entradas.py`](../tools/gen_entradas.py) y se comprueban contra el manifiesto [`tests/entradas/manifiesto_E0.json`](../tests/entradas/manifiesto_E0.json). Para cambiar algo de este documento hay que subir la versión (`c1-v2`) y regenerar el manifiesto. Los umbrales nunca se ajustan mirando qué implementación gana.

## 1. Operación y formato

| Campo | Valor fijado |
|---|---|
| Operación | `C = A·B`, con alpha = 1, beta = 0 y sin transponer. Matrices cuadradas: M = N = K = n. |
| Layout | Por filas (row-major), contiguo y sin relleno. El elemento `(i, j)` está en la posición `i·n + j`. |
| Bytes | Little-endian. FP16 = IEEE binary16 (`<f2`), FP32 = binary32 (`<f4`), FP64 = binary64 (`<f8`). |
| Ficheros | `A.bin`, `B.bin` y `C_ref.bin` en `serie/caso/n<N>/<dtype>/lote<L>/`. `C_ref` siempre es FP64. |
| Tamaño esperado | `lote · n · n · bytes_por_elemento`. Si no coincide, la entrada se rechaza. |
| Lote | Las `L` matrices se guardan seguidas en el mismo fichero. Lote 1 en E0 y E1; lotes 1, 4 y 16 en E2. |
| Entradas simultáneas | En la serie principal **A y B son entradas variables**: las dos se entregan en cada llamada y cada producto del lote tiene su propio par. No se precarga ni se reutiliza B. |
| Pesos fijos | La familia **B fija** (`--b-fija`, carpeta `lote<L>_bfija`) solo se abre si el ANE no acepta un matmul de dos entradas (ver [PROTOCOLO](PROTOCOLO.md#fase-1--qué-se-puede-atribuir-a-cada-unidad)). En ese caso usan la misma B, la misma reutilización y la misma precarga **todas** las rutas, y se publica como una serie separada. |

## 2. Semillas y generación

- Semilla base `20261210`, la misma que usa `tools/gen_blis_cases.py` de Yide.
- Cada matriz tiene su propia semilla: los 8 primeros bytes (little-endian) de `sha256("20261210:<caso>:<n>:<A|B>:<índice de lote>")`. Así, añadir un tamaño o un caso no altera los demás.
- Generador SplitMix64, que es fácil de portar si alguien necesita las entradas desde C++ o Swift. Solo usa la biblioteca estándar de Python (sin numpy).
- Los valores se generan en FP64 y se redondean una vez a cada tipo. La referencia se calcula a partir de las entradas **ya redondeadas**, como pide el protocolo.

## 3. Casos

| Caso | A | B | Qué detecta | ¿Exacto? |
|---|---|---|---|---|
| `clasico_2x2` (n = 2) | (1, 2, 3, 4) | (5, 6, 7, 8) | Continuidad con las pruebas ya hechas: C = (19, 22, 43, 50) | Sí |
| `identidad` | enteros con signo | I | C = A; lectura y escritura correctas | Sí |
| `permutacion` | enteros con signo | permutación no simétrica | Una **transposición** u orientación equivocada de B | Sí |
| `cero` | enteros con signo | 0 | C sin inicializar o beta ≠ 0 | Sí |
| `ent_signo` | enteros en [−m, m] | enteros en [−m, m] | Caso exacto **con signo** y denso, no simétrico | Sí |
| `mantisa_fp64` (solo FP64) | 2²⁶ + r, con r ∈ [−4, 4] | enteros en [−1, 1] | Una bajada silenciosa a FP32: 2²⁶ + r con r impar no cabe en FP32 | Sí |
| `aleatorio` | uniforme [−1, 1) / √K | uniforme [−1, 1) | Caso general; la escala evita el desbordamiento en FP16 | No |

En los enteros, m = min(8, ⌊√(2048 / n)⌋) (como mínimo 1). Como n·m² ≤ 2048, todas las sumas parciales son enteros exactos **incluso en FP16** hasta n = 2048, así que los casos exactos valen para todas las rutas. El manifiesto marca `exacto: true/false` en cada entrada.

Para FP16/FP32, cada producto de dos entradas es exacto en FP64 y `math.fsum` redondea la suma una sola vez. Para FP64, cada producto se descompone sin error (FMA o Dekker) antes del `fsum`. Por eso `C_ref` es el producto exacto redondeado **una vez** a FP64. Se escribe hasta n = 256; en tamaños mayores el verificador (C2) calcula su propia referencia.

## 4. Series

| Serie | Tamaños | Tipos | Casos | Lote |
|---|---|---|---|---|
| E0, exactitud | 2, 17, 128, 256 | FP16, FP32, FP64 | todos | 1 |
| E1, una petición | 32 … 2048 (4096 con `--tamanos`) | según la ruta | `aleatorio` | 1 |
| E2, lote | 128, 512 | según la ruta | `aleatorio` | 1, 4, 16 |
| ANE, piloto C3 | 128 | FP16 | `par_ane_1`/`par_ane_2` (misma A, distinta B) y controles de E0 | 1 |

```bash
python tools/gen_entradas.py --serie E0 --out data/entradas --comparar tests/entradas/manifiesto_E0.json
python tools/gen_entradas.py --serie E1 --tipos fp32 fp64 --out data/entradas
python tools/gen_entradas.py --serie E2 --tipos fp16 --out data/entradas            # B variable
python tools/gen_entradas.py --serie E2 --tipos fp16 --b-fija --out data/entradas   # solo si hace falta
```

En Windows se usa `py` en lugar de `python`. La E0 tarda unos 20 s y debe terminar en `OK: hashes idénticos`.

## 5. Tipos por ruta

Cada fila del CSV anota los dtypes de A/B, del acumulador y de C. Si el acumulador no es observable, se escribe `desconocido` y **no** se rellena con un supuesto.

| Ruta | A, B | Acumulación | C |
|---|---|---|---|
| CPU C++ ijk / ikj / OpenMP | FP32 | FP32 (código propio) | FP32 |
| CPU BLIS | FP32 / FP64 | la del tipo | FP32 / FP64 |
| Accelerate SGEMM / DGEMM | FP32 / FP64 | desconocido | FP32 / FP64 |
| GPU MPS | FP32; FP16 si se valida | desconocido en FP16 | FP32 / FP16 |
| Core ML (ANE candidato) | FP16 | desconocido | FP16 |
| BLIS-AMX | FP32 / FP64 | la del tipo | FP32 / FP64 |

## 6. Política de error

Un resultado se **rechaza** si ocurre alguna de estas cosas:

1. Su tamaño en bytes no es `lote·n·n·bytes` (forma u orientación equivocada).
2. Contiene NaN o ±Inf.
3. **Caso exacto:** al convertirlo a FP64, algún elemento es distinto de `C_ref`. Es igualdad bit a bit; también vale para salidas FP16, porque los resultados exactos son enteros de valor absoluto ≤ 2048.
4. **Caso aleatorio:** algún elemento incumple la cota

   |Ĉᵢⱼ − Cᵢⱼ| ≤ γ_K · (|A|·|B|)ᵢⱼ + u_C · |Cᵢⱼ|,  con γ_K = K·u_acc / (1 − K·u_acc).

   Aquí u_acc es la unidad de redondeo del acumulador y u_C la del tipo de salida: FP16 = 2⁻¹¹, FP32 = 2⁻²⁴, FP64 = 2⁻⁵³. Es la cota clásica del producto escalar en coma flotante (Higham, *Accuracy and Stability of Numerical Algorithms*, §3.1). Cualquier orden de suma, por bloques o con FMA, la cumple, así que no rechaza implementaciones correctas y no depende de quién gane.
5. **Acumulador desconocido:** primero se aplica la cota con u_acc del tipo de entrada en FP32/FP64, o de FP32 en el caso FP16. Si la incumple pero cumple la cota con acumulación FP16, se publica como «consistente con acumulación FP16» y se analiza aparte. Si K·u_acc ≥ 1 (FP16 con K ≥ 2048), la cota no informa: se publica la cifra con esa limitación declarada.

En todos los casos se **registran**, sin usarlos como criterio, el error absoluto máximo, el error relativo de Frobenius ‖Ĉ − C‖_F / ‖C‖_F y el número de elementos no finitos. Un resultado rechazado queda en el registro y se excluye del ranking.

## 7. Verificador (C2)

[`tools/verificar.py`](../tools/verificar.py) aplica la política del §6 a cualquier resultado. No importa nada del generador ni de las implementaciones que comprueba. Antes de usar A, B y `C_ref`, comprueba sus hashes contra el manifiesto. Si no hay `C_ref` (n > 256), calcula su propia referencia exacta sobre 4096 elementos elegidos al azar, más las cuatro esquinas.

```bash
python tools/verificar.py --manifiesto tests/entradas/manifiesto_E0.json --datos data/entradas \
    --id E0/aleatorio/n128/fp32/lote1 --c C_obtenida.bin --dtype-c fp32 --acumulador desconocido
```

Imprime un informe JSON en stdout (veredicto, motivos, error absoluto máximo, error relativo de Frobenius, valores no finitos y número de elementos comprobados) y un resumen en stderr. Los veredictos son `PASS`, `PASS_ACUM_FP16`, `NO_INFORMATIVO` o `FALLO`; solo `FALLO` sale con código 1. Si un caso exacto coincide con la C transpuesta, el informe lo señala como orientación equivocada.

[`tests/controles_verificador.py`](../tests/controles_verificador.py) fabrica 13 resultados correctos (simulando acumulación en FP16, FP32 y FP64, con y sin `C_ref`) y 12 erróneos. Los erróneos son: C transpuesta, A·Bᵀ, NaN, +Inf, una fila de menos, un tipo mal declarado, FP64 calculado con entradas bajadas a FP32, beta ≠ 0, un elemento desviado 1e-9 y acumulación FP16 declarada como FP32. Su salida se guarda en [`results/verificador/controles_E0.txt`](../results/verificador/controles_E0.txt).

## 8. Comprobaciones hechas (10/12/2026, Windows, Python 3.15)

- Dos generaciones de E0 (67 entradas) dieron hashes idénticos.
- Una comprobación independiente con `fractions.Fraction` confirmó que `C_ref` es el producto exacto redondeado en todos los elementos hasta n = 17 y en una muestra para n = 128 y n = 256, sin ningún error. También confirmó que los casos marcados como exactos lo son.
- `clasico_2x2` da (19, 22, 43, 50). En `mantisa_fp64`, 226 de 289 valores de A (n = 17) cambian al convertirlos a FP32, como se pretendía.
