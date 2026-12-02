"""Command line:

    python -m ccsds123 compress   in.npy out.c123 [--backend cpu|gpu] [--abs-err m] [--rel-err r] [options]
    python -m ccsds123 decompress in.c123 out.npy
    python -m ccsds123 info       in.c123

The input .npy holds an integer array of shape (X, Y, B): X = width, Y = height, B = bands.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from . import common as C
from .common import Params


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ccsds123")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compress")
    c.add_argument("input")
    c.add_argument("output")
    c.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    c.add_argument("-D", "--dynamic-range", type=int, default=None)
    c.add_argument("-P", type=int, default=3, help="number of previous bands")
    c.add_argument("--mode", choices=["full", "reduced"], default="full")
    c.add_argument("--local-sum", choices=["neighbor", "column"], default="neighbor")
    c.add_argument("--omega", type=int, default=13)
    c.add_argument("--nu-min", type=int, default=-1)
    c.add_argument("--nu-max", type=int, default=3)
    c.add_argument("--t-inc-log2", type=int, default=6)
    c.add_argument("--gamma0", type=int, default=1)
    c.add_argument("--gamma-star", type=int, default=6)
    c.add_argument("-K", type=int, default=None)
    c.add_argument("--u-max", type=int, default=18)
    c.add_argument("--order", choices=["BI", "BSQ"], default="BI")
    c.add_argument("-M", type=int, default=None, help="BI sub-frame depth (default: all bands = BIP)")
    c.add_argument("--out-word", type=int, default=1)
    c.add_argument("--abs-err", type=int, default=None, help="near-lossless: absolute error limit m (0 = lossless)")
    c.add_argument("--rel-err", type=int, default=None, help="near-lossless: relative error limit r (m = r*|prediction|/2^D)")

    d = sub.add_parser("decompress")
    d.add_argument("input")
    d.add_argument("output")

    i = sub.add_parser("info")
    i.add_argument("input")

    a = ap.parse_args(argv)

    if a.cmd == "compress":
        arr = np.load(a.input)
        p = Params(
            dynamic_range=a.dynamic_range, P=a.P, mode=a.mode, local_sum=a.local_sum,
            omega=a.omega, nu_min=a.nu_min, nu_max=a.nu_max, t_inc_log2=a.t_inc_log2,
            gamma0=a.gamma0, gamma_star=a.gamma_star, K=a.K, u_max=a.u_max,
            order=a.order, M=a.M, out_word=a.out_word,
            abs_limit=a.abs_err or None, rel_limit=a.rel_err or None,
        )
        if a.backend == "gpu":
            from . import gpu as impl
        else:
            from . import cpu as impl
        t0 = time.perf_counter()
        blob = impl.compress(arr, p)
        dt = time.perf_counter() - t0
        with open(a.output, "wb") as f:
            f.write(blob)
        raw_bits = arr.size * (p.dynamic_range or arr.dtype.itemsize * 8)
        bps = 8 * len(blob) / arr.size
        print(f"{a.backend}: {arr.shape} -> {len(blob)} bytes, {bps:.3f} bits/sample, {dt:.2f} s")
        if p.dynamic_range:
            print(f"ratio vs {p.dynamic_range}-bit samples: {raw_bits / (8 * len(blob)):.3f}")
    elif a.cmd == "decompress":
        from . import cpu
        with open(a.input, "rb") as f:
            blob = f.read()
        t0 = time.perf_counter()
        out = cpu.decompress(blob)
        np.save(a.output, out)
        print(f"decoded {out.shape} {out.dtype} in {time.perf_counter() - t0:.2f} s")
    else:
        with open(a.input, "rb") as f:
            blob = f.read()
        p, nx, ny, nz, hl = C.unpack_header(blob)
        print(f"X={nx} Y={ny} Z={nz}  {p}\nheader {hl} B, body {len(blob) - hl} B")


if __name__ == "__main__":
    main()
