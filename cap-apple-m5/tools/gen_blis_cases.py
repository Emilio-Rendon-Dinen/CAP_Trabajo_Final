"""生成 BLIS/BLAS 验证与 AMX kernel 阈值探测用例（B3/B4）。

输出 FP32/FP64 的 A/B 矩阵，行优先 little-endian，无填充。
用法:
  python3 tools/gen_blis_cases.py --out data --sizes 17 64 128 512
  python3 tools/gen_blis_cases.py --out data --sizes 64 512 --f64
"""
import argparse
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data')
    ap.add_argument('--sizes', nargs='+', type=int, default=[17, 64, 128, 512])
    ap.add_argument('--f64', action='store_true')
    ap.add_argument('--seed', type=int, default=20261210)
    args = ap.parse_args()

    dtype = '<f8' if args.f64 else '<f4'
    np_dtype = np.float64 if args.f64 else np.float32
    rng = np.random.default_rng(args.seed)
    root = Path(args.out)

    for n in args.sizes:
        d = root / str(n)
        d.mkdir(parents=True, exist_ok=True)
        # 与验证器一致：A 用 [-1,1]/sqrt(K)，B 用 [-1,1]，避免 FP16 溢出（这里 FP32/64 更安全）
        a = (rng.random((n, n)) * 2 - 1) / np.sqrt(n)
        b = rng.random((n, n)) * 2 - 1
        np.ascontiguousarray(a, dtype=np_dtype).astype(dtype).tofile(d / 'A.f32' if not args.f64 else d / 'A.f64')
        np.ascontiguousarray(b, dtype=np_dtype).astype(dtype).tofile(d / 'B.f32' if not args.f64 else d / 'B.f64')
        ref = a.astype(np.float64) @ b.astype(np.float64)
        np.ascontiguousarray(ref, dtype=np.float64).tofile(d / 'REF.f64')
        print(f'N={n}  bytes_each={a.nbytes}  dtype={dtype}')


if __name__ == '__main__':
    main()
