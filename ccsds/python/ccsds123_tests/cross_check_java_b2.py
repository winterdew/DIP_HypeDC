"""Compare the body of our streams with the independent software implementation of
CCSDS 123.0-B-1/B-2 by Daniel-BG (github.com/Daniel-BG/CCSDS123, Java).

That implementation writes only the body (no header), BIP order, unsigned samples, and supports
absolute / relative error limits, so it is a reference for the quantizer, the prediction with
sample representatives, and the entropy coder.  We run it with theta = phi = psi = 0 and R = 64.

Two defects of that code had to be worked around (found by reading it): its t = 0 prediction passes
`diffBlock` instead of the sample block (patch line 306 of core/Compressor.java: `diffBlock` -> `block`),
and its modR() uses the 32-bit expression `1 << r` (so only R = 64, where it returns early, works).

    python -m ccsds123_tests.cross_check_java_b2 --java <java> --classes <dir with Drv.class>
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile

import numpy as np

from ccsds123 import Params, compress
from ccsds123 import common as C
from ccsds123 import gpu
from ccsds123_tests import fake_cupy
from ccsds123_tests.test_ccsds123 import synthetic


def java_body(java, classes, arr, p: Params, tmp) -> bytes:
    nx, ny, nz = arr.shape
    inp, outp = os.path.join(tmp, "in.bin"), os.path.join(tmp, "out.bin")
    arr.transpose(2, 1, 0).astype(">i4").tofile(inp)          # [band][line][sample], big-endian int32
    a = p.abs_limit if p.abs_limit is not None else -1
    r = p.rel_limit if p.rel_limit is not None else -1
    args = [java, "-cp", classes, "Drv", inp, outp, nz, ny, nx, p.D, p.P, 1 if p.full else 0,
            2 if p.column else 0, p.omega, p.R, p.t_inc_log2, p.nu_min, p.nu_max, p.u_max,
            p.gamma0, p.gamma_star, p.K, a, r]
    res = subprocess.run([str(x) for x in args], capture_output=True, text=True)
    if res.returncode:
        raise RuntimeError(res.stdout[-500:] + res.stderr[-1500:])
    with open(outp, "rb") as f:
        return f.read()


CASES = [
    # (shape, bits, noise, Params kwargs)
    ((9, 8, 6), 12, 30, dict()),
    ((9, 8, 6), 12, 30, dict(abs_limit=0)),
    ((9, 8, 6), 12, 30, dict(abs_limit=1)),
    ((9, 8, 6), 12, 30, dict(abs_limit=2)),
    ((9, 8, 6), 12, 30, dict(abs_limit=7)),
    ((9, 8, 6), 12, 30, dict(abs_limit=100)),
    ((9, 8, 6), 12, 30, dict(abs_limit=1000)),
    ((9, 8, 6), 12, 30, dict(rel_limit=1)),
    ((9, 8, 6), 12, 30, dict(rel_limit=40)),
    ((9, 8, 6), 12, 30, dict(rel_limit=1000)),
    ((9, 8, 6), 12, 30, dict(abs_limit=3, rel_limit=500)),
    ((9, 8, 6), 12, 30, dict(abs_limit=50, rel_limit=60)),
    ((9, 8, 8), 12, 30, dict(abs_limit=2, P=7)),
    ((9, 8, 6), 12, 30, dict(abs_limit=2, P=0)),
    ((9, 8, 6), 12, 30, dict(abs_limit=2, P=1)),
    ((9, 8, 6), 12, 30, dict(abs_limit=2, mode="reduced")),
    ((9, 8, 6), 12, 30, dict(abs_limit=2, local_sum="column")),
    ((9, 8, 6), 12, 30, dict(abs_limit=2, mode="reduced", local_sum="column")),
    ((9, 8, 6), 12, 30, dict(abs_limit=4, omega=8, nu_min=-3, nu_max=5, t_inc_log2=4)),
    ((9, 8, 6), 12, 30, dict(abs_limit=4, omega=19, dynamic_range=16)),
    ((9, 8, 6), 12, 30, dict(abs_limit=4, gamma0=3, gamma_star=8, K=0)),
    ((9, 8, 6), 12, 30, dict(abs_limit=4, gamma0=2, gamma_star=11, K=9)),
    ((9, 8, 6), 12, 30, dict(abs_limit=4, u_max=8)),
    ((2, 3, 4), 12, 30, dict(abs_limit=3)),
    ((5, 4, 3), 12, 30, dict(abs_limit=3, rel_limit=100)),
    ((40, 30, 12), 12, 5, dict(abs_limit=5)),
    ((40, 30, 12), 16, 200, dict(abs_limit=20, dynamic_range=16)),
    ((40, 30, 12), 16, 200, dict(abs_limit=1000, dynamic_range=16)),
    ((6, 5, 4), 8, 6, dict(abs_limit=2)),
    ((6, 5, 4), 8, 6, dict(rel_limit=30)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--java", required=True)
    ap.add_argument("--classes", required=True)
    a = ap.parse_args()
    ok = 0
    with tempfile.TemporaryDirectory() as tmp:
        for shape, bits, noise, cfg in CASES:
            cfg = {"R": 64, **cfg}      # the reference's modR() overflows (1 << r is a 32-bit shift) for R < 64
            arr = synthetic(*shape, bits=bits, noise=noise, seed=sum(shape) + bits).astype(np.uint16)
            p = C.prepare(arr, Params(**cfg))[1]
            mine = compress(arr, Params(**cfg))
            hlen = C.unpack_header(mine)[4]
            body = mine[hlen:]
            ref = java_body(a.java, a.classes, arr, p, tmp)
            ref = ref + bytes(len(body) - len(ref)) if len(ref) < len(body) else ref
            same = body == ref
            g = gpu.compress(arr, Params(**cfg), cp=fake_cupy.cp) if (fake_cupy.have_compiler() and not p.lossy) else mine
            ok += same and g == mine
            print(f"{'MATCH   ' if same and g == mine else 'MISMATCH'} {shape} D={p.D} {cfg}  body={len(body)}B "
                  f"java={len(ref)}B  gpu==cpu:{g == mine}")
            if not same:
                n = next((i for i, (x, y) in enumerate(zip(body, ref)) if x != y), min(len(body), len(ref)))
                print("   first differing body byte:", n)
    print(f"{ok}/{len(CASES)} identical")


if __name__ == "__main__":
    main()
