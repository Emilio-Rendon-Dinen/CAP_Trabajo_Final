"""Piloto de corrección: matmul con A y B como entradas, forma fija, FP16 y lote 1."""
import argparse
from pathlib import Path
import sys


def exportar(path, n):
    import coremltools as ct
    from coremltools.converters.mil.mil import Builder as mb, types

    if n < 1:
        raise ValueError("N debe ser positivo")
    if path.exists():
        raise FileExistsError(f"El destino ya existe: {path}")
    if path.suffix != ".mlpackage":
        raise ValueError("Usa un nombre terminado en .mlpackage")
    specs = [mb.TensorSpec(shape=(n, n), dtype=types.fp16) for _ in range(2)]

    @mb.program(input_specs=specs, opset_version=ct.target.macOS13)
    def producto(a, b):
        return mb.matmul(x=a, y=b, name="producto")

    modelo = ct.convert(producto, convert_to="mlprogram",
                        minimum_deployment_target=ct.target.macOS13,
                        compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    modelo.save(str(path))
    # El manifiesto de Core ML referencia incluso la carpeta vacía de pesos.
    weights = path / "Data" / "com.apple.CoreML" / "weights"
    if weights.is_dir() and not any(weights.iterdir()):
        (weights / ".gitkeep").touch()
    print(f"Modelo guardado: {path} (dos entradas FP16, N={n}, lote 1)")


def verificar(path, policy):
    if sys.platform != "darwin":
        raise SystemExit("La predicción de Core ML requiere macOS; en Linux usa exportar.")
    import coremltools as ct
    import numpy as np

    modelo = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit[policy])
    spec = modelo.get_spec()
    inputs = spec.description.input
    output = spec.description.output[0].name
    shape = tuple(inputs[0].type.multiArrayType.shape)
    # Enteros pequeños y una matriz de permutación: resultados FP16 exactos.
    rng = np.random.default_rng(42)
    a = rng.integers(-4, 5, size=shape).astype(np.float16)
    b = np.eye(shape[0], dtype=np.float16)[rng.permutation(shape[0])]
    for current in (b, -b):
        pred = modelo.predict({inputs[0].name: a, inputs[1].name: current})
        ref = a.astype(np.float64) @ current.astype(np.float64)
        actual = np.asarray(pred[output])
        if actual.shape != ref.shape or not np.array_equal(actual, ref):
            raise ValueError(f"Resultado incorrecto: {policy}, forma {actual.shape}")
    print(f"PASS: {policy}, dos predicciones; dispositivo efectivo pendiente de traza.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    export = cmds.add_parser("exportar")
    export.add_argument("modelo", type=Path)
    export.add_argument("--n", type=int, default=128)
    test = cmds.add_parser("verificar")
    test.add_argument("modelo", type=Path)
    test.add_argument("--politica", choices=["CPU_ONLY", "CPU_AND_NE"], required=True)
    args = parser.parse_args()
    if args.cmd == "exportar":
        exportar(args.modelo, args.n)
    else:
        verificar(args.modelo, args.politica)
