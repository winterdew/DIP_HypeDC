"""Rate / distortion sweep over error limits.

    python -m ccsds123.sweep cube.npy --abs 0 1 2 4 8 16 [--rel 8 64 512] [-P 3] [--crop X Y]

For each setting the cube is compressed (CPU encoder) and the encoder-side reconstruction --
bit-identical to what the decoder outputs -- is compared with the original.
Prints bits/sample, compression ratio, maximum error (must be <= the limit), mean / worst per-band
PSNR and mean / worst Spectral Angle.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from dataclasses import replace

from . import common as C
from . import cpu
from .common import Params
from .metrics import summarize


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ccsds123.sweep")
    ap.add_argument("input")
    ap.add_argument("--abs", type=int, nargs="*", default=[], help="absolute error limits to try")
    ap.add_argument("--rel", type=int, nargs="*", default=[], help="relative error limits to try")
    ap.add_argument("-P", type=int, default=3)
    ap.add_argument("--mode", choices=["full", "reduced"], default="full")
    ap.add_argument("--local-sum", choices=["neighbor", "column"], default="neighbor")
    ap.add_argument("--crop", type=int, nargs=2, metavar=("X", "Y"), help="use only the first X x Y pixels")
    ap.add_argument("--csv", help="also write the table to this csv file")
    a = ap.parse_args(argv)

    arr = np.load(a.input)
    if a.crop:
        arr = np.ascontiguousarray(arr[: a.crop[0], : a.crop[1]])
    base = Params(P=a.P, mode=a.mode, local_sum=a.local_sum)
    D = C.prepare(arr, base)[1].D
    settings = [("lossless", base)]
    settings += [(f"abs={m}", replace(base, abs_limit=m)) for m in a.abs if m > 0]
    settings += [(f"rel={r}", replace(base, rel_limit=r)) for r in a.rel]

    header = f"{'setting':>10} {'bytes':>10} {'bps':>7} {'ratio':>7} {'maxerr':>7} {'PSNRmean':>9} {'PSNRmin':>8} {'SAMmean':>8} {'SAMmax':>7} {'sec':>7}"
    print(f"{a.input}  shape={arr.shape} D={D}  P={a.P} {a.mode} {a.local_sum}")
    print(header)
    rows = []
    for name, p in settings:
        t0 = time.perf_counter()
        blob, rec = cpu.compress(arr, p, return_recon=True)
        dt = time.perf_counter() - t0
        r = summarize(arr, rec, len(blob), D)
        rows.append((name, r, dt))
        print(f"{name:>10} {r['bytes']:>10d} {r['bps']:>7.3f} {r['ratio']:>7.2f} {r['max_err']:>7d} "
              f"{r['psnr_mean']:>9.2f} {r['psnr_min']:>8.2f} {r['sam_mean']:>8.4f} {r['sam_max']:>7.3f} {dt:>7.1f}", flush=True)
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("setting,bytes,bps,ratio,max_err,psnr_mean,psnr_min,sam_mean,sam_max,seconds\n")
            for name, r, dt in rows:
                f.write(f"{name},{r['bytes']},{r['bps']:.4f},{r['ratio']:.4f},{r['max_err']},"
                        f"{r['psnr_mean']:.3f},{r['psnr_min']:.3f},{r['sam_mean']:.5f},{r['sam_max']:.4f},{dt:.1f}\n")


if __name__ == "__main__":
    main()
