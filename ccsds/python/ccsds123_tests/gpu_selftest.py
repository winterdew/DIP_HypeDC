"""Run this ONCE on a machine with an NVIDIA GPU (a free Google Colab / Kaggle GPU runtime works).

    pip install cupy-cuda12x numpy        # Colab already has cupy
    python -m ccsds123_tests.gpu_selftest [--cube moffett_96.npy]

It checks that the CUDA kernels compile (nvrtc) and that gpu.compress produces EXACTLY the same bytes
as the CPU encoder, for lossless and near-lossless settings, on synthetic data and (optionally) on a
real cube, then prints timings.  Everything it prints is PASS / FAIL; send the full output back.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback

import numpy as np

from ccsds123 import gpu
from ccsds123_tests.test_ccsds123 import synthetic
from ccsds123 import Params, cpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", help="optional real cube (.npy, shape X,Y,B) for the timing test")
    ap.add_argument("--emulate", action="store_true",
                    help="(for the author) run the script itself against the CPU emulation instead of a GPU")
    a = ap.parse_args()

    if a.emulate:
        from ccsds123_tests import fake_cupy
        cp = fake_cupy.cp
        print("EMULATION mode (no GPU)")
    else:
        try:
            import cupy as cp
        except ImportError:
            print("FAIL: cupy is not installed (pip install cupy-cuda12x)")
            return 2
        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
        print(f"GPU: {name}, compute capability {props['major']}.{props['minor']}, "
              f"{props['totalGlobalMem'] / 2**30:.1f} GiB, CuPy {cp.__version__}, "
              f"CUDA runtime {cp.cuda.runtime.runtimeGetVersion()}")

    cases = []
    for shape in [(9, 8, 6), (1, 6, 4), (7, 1, 5), (24, 20, 16), (30, 28, 40)]:
        arr = synthetic(*shape, bits=12, noise=30, seed=sum(shape))
        for cfg in (dict(), dict(P=0), dict(mode="reduced", local_sum="column"), dict(order="BSQ"),
                    dict(order="BI", M=2), dict(abs_limit=2), dict(abs_limit=9, P=7), dict(rel_limit=200),
                    dict(abs_limit=3, rel_limit=500, mode="reduced"), dict(abs_limit=2, order="BSQ")):
            if cfg.get("order") == "BI" and cfg.get("M", 1) > shape[2]:
                continue
            cases.append((f"synthetic {shape}", arr, cfg))
    rng = np.random.default_rng(1)
    cases.append(("full-range noise (16-bit)", rng.integers(0, 65536, (6, 5, 4)).astype(np.uint16), dict()))
    cases.append(("full-range noise (16-bit)", rng.integers(0, 65536, (6, 5, 4)).astype(np.uint16), dict(abs_limit=5)))
    cases.append(("signed 14-bit", synthetic(8, 7, 6, bits=14, noise=50, seed=3, signed=True), dict(abs_limit=3)))

    ok = bad = 0
    for label, arr, cfg in cases:
        try:
            ref = cpu.compress(arr, Params(**cfg))
            got = gpu.compress(arr, Params(**cfg), cp=cp)
            same = got == ref
        except Exception:                                    # compile error, launch error, ...
            print(f"FAIL (exception) {label} {cfg}")
            traceback.print_exc()
            bad += 1
            continue
        ok += same
        bad += not same
        if not same:
            print(f"FAIL (bytes differ) {label} {cfg}: gpu={len(got)}B cpu={len(ref)}B")
    print(f"{'PASS' if not bad else 'FAIL'}: {ok} identical, {bad} failing, of {len(cases)} cases")

    if a.cube:
        arr = np.load(a.cube)
        print(f"\ntiming on {a.cube} {arr.shape} {arr.dtype}")
        for cfg in (dict(), dict(abs_limit=4)):
            t0 = time.perf_counter()
            ref = cpu.compress(arr, Params(**cfg))
            t_cpu = time.perf_counter() - t0
            gpu.compress(arr, Params(**cfg), cp=cp)                       # warm-up (kernel compilation)
            if not a.emulate:
                cp.cuda.Device().synchronize()
            t0 = time.perf_counter()
            got = gpu.compress(arr, Params(**cfg), cp=cp)
            if not a.emulate:
                cp.cuda.Device().synchronize()
            t_gpu = time.perf_counter() - t0
            print(f"  {str(cfg):22s} bytes identical: {got == ref}   CPU {t_cpu:7.2f} s   GPU {t_gpu:7.2f} s   speed-up x{t_cpu / t_gpu:.1f}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
