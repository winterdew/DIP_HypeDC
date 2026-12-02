"""End-to-end check of near-lossless coding on a real cube.

    python -m ccsds123_tests.real_data_check cube.npy --abs 4 [--rel 64] [--crop X Y]

encode (CPU) -> decode (CPU) -> decoder output == encoder reconstruction -> every sample within its limit
-> emulated-GPU stream == CPU stream (needs g++).
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from ccsds123 import gpu
from ccsds123.metrics import summarize
from ccsds123_tests import fake_cupy
from ccsds123 import Params, common as C, cpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--abs", type=int, default=None)
    ap.add_argument("--rel", type=int, default=None)
    ap.add_argument("--crop", type=int, nargs=2)
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args()
    arr = np.load(a.input)
    if a.crop:
        arr = np.ascontiguousarray(arr[: a.crop[0], : a.crop[1]])
    p = Params(abs_limit=a.abs, rel_limit=a.rel)
    D = C.prepare(arr, p)[1].D
    print(f"{a.input} {arr.shape} {arr.dtype} D={D}  abs={a.abs} rel={a.rel}", flush=True)

    t0 = time.perf_counter()
    blob, rec = cpu.compress(arr, p, return_recon=True)
    print(f"encode {time.perf_counter() - t0:.1f}s  {len(blob)} bytes  {8 * len(blob) / arr.size:.3f} bits/sample", flush=True)

    t0 = time.perf_counter()
    dec = cpu.decompress(blob)
    print(f"decode {time.perf_counter() - t0:.1f}s", flush=True)
    print("decoder output == encoder reconstruction :", bool(np.array_equal(dec, rec)), flush=True)

    err = np.abs(dec.astype(np.int64) - arr.astype(np.int64))
    if a.abs is not None and a.rel is None:
        print(f"max error {int(err.max())} <= limit {a.abs} :", bool(err.max() <= a.abs), flush=True)
    else:
        print("max error", int(err.max()), flush=True)
    print({k: round(v, 4) for k, v in summarize(arr, dec, len(blob), D).items()}, flush=True)

    if not a.no_gpu and fake_cupy.have_compiler():
        t0 = time.perf_counter()
        g = gpu.compress(arr, p, cp=fake_cupy.cp)
        print(f"emulated GPU stream == CPU stream : {g == blob}  ({time.perf_counter() - t0:.1f}s, single-threaded emulation)", flush=True)


if __name__ == "__main__":
    main()
