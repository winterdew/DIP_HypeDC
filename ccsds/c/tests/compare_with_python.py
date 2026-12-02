"""Byte-exact comparison of the C encoder (ccsds123.exe) with the Python golden model.

    python compare_with_python.py [--exe ../ccsds123.exe] [--real file.npy ...] [--real-settings]

For every case: compress with ccsds123.cpu.compress (Python) and with the C program, require identical
bytes; then decode the C stream with the C decoder and require the original (lossless) or exactly the
golden model's reconstruction (near-lossless).

Cases: a fixed list covering every parameter and edge shape, 60 random parameter combinations, and
optionally real cubes (--real), each run lossless and with max error 2, 4, 8, 16, 32.
"""
from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
from ccsds123 import Params, cpu  # noqa: E402
from ccsds123_tests.test_ccsds123 import synthetic  # noqa: E402

FLAG = {"dynamic_range": "-D", "P": "-P", "mode": "--mode", "local_sum": "--local-sum", "R": "-R",
        "omega": "--omega", "nu_min": "--nu-min", "nu_max": "--nu-max", "t_inc_log2": "--t-inc-log2",
        "gamma0": "--gamma0", "gamma_star": "--gamma-star", "K": "-K", "u_max": "--u-max",
        "order": "--order", "M": "-M", "out_word": "--out-word", "user_data": "--user-data",
        "abs_limit": "--abs-err", "rel_limit": "--rel-err"}


def c_args(kw: dict) -> list[str]:
    out = []
    for k, v in kw.items():
        if k == "signed":
            out += ["--signed", "1" if v else "0"]
        else:
            out += [FLAG[k], str(v)]
    return out


def run_case(exe, tmp, name, arr, kw):
    p = Params(**kw)
    t0 = time.perf_counter()
    py_bytes, recon = cpu.compress(arr, p, return_recon=True)
    t_py = time.perf_counter() - t0
    npy = os.path.join(tmp, "in.npy")
    c123 = os.path.join(tmp, "out.c123")
    dec = os.path.join(tmp, "dec.npy")
    np.save(npy, arr)
    t0 = time.perf_counter()
    r = subprocess.run([exe, "compress", npy, c123] + c_args(kw), capture_output=True, text=True)
    t_c = time.perf_counter() - t0
    if r.returncode:
        return False, f"C compress failed: {r.stderr.strip()}", t_py, t_c
    with open(c123, "rb") as f:
        c_bytes = f.read()
    if c_bytes != py_bytes:
        n = next((i for i in range(min(len(c_bytes), len(py_bytes))) if c_bytes[i] != py_bytes[i]),
                 min(len(c_bytes), len(py_bytes)))
        return False, f"bytes differ (C {len(c_bytes)} B, Python {len(py_bytes)} B, first difference at byte {n})", t_py, t_c
    r = subprocess.run([exe, "decompress", c123, dec], capture_output=True, text=True)
    if r.returncode:
        return False, f"C decompress failed: {r.stderr.strip()}", t_py, t_c
    back = np.load(dec).astype(np.int64)
    if not np.array_equal(back, np.asarray(recon).astype(np.int64)):
        return False, "C decoder output differs from golden reconstruction", t_py, t_c
    return True, f"{len(c_bytes)} B", t_py, t_c


def fixed_cases():
    base = dict(nx=17, ny=13, nz=9, bits=12)
    cases = [
        ("default", base, {}),
        ("P=0", base, dict(P=0)),
        ("P=15", dict(nx=12, ny=10, nz=40, bits=12), dict(P=15)),
        ("reduced", base, dict(mode="reduced")),
        ("column", base, dict(local_sum="column")),
        ("reduced+column", base, dict(mode="reduced", local_sum="column")),
        ("BSQ", base, dict(order="BSQ")),
        ("BIL M=1", base, dict(M=1)),
        ("BI M=4", base, dict(M=4)),
        ("out_word=3", base, dict(out_word=3)),
        ("out_word=8", base, dict(out_word=8)),
        ("omega=4", base, dict(omega=4)),
        ("omega=19", base, dict(omega=19)),
        ("R=64", base, dict(R=64)),
        ("R=minimum wrap", dict(nx=17, ny=13, nz=9, bits=16, noise=200.0), dict(R=34, omega=16)),
        ("nu -6..9", base, dict(nu_min=-6, nu_max=9)),
        ("nu 2..2", base, dict(nu_min=2, nu_max=2)),
        ("t_inc 2^4", base, dict(t_inc_log2=4)),
        ("t_inc 2^11", base, dict(t_inc_log2=11)),
        ("gamma0=8, gamma*=11", base, dict(gamma0=8, gamma_star=11)),
        ("gamma*=4", base, dict(gamma_star=4)),
        ("K=0", base, dict(K=0)),
        ("u_max=8", dict(nx=17, ny=13, nz=9, bits=16, noise=3000.0), dict(u_max=8)),
        ("u_max=32", base, dict(u_max=32)),
        ("user_data=77", base, dict(user_data=77)),
        ("D=16", dict(nx=17, ny=13, nz=9, bits=16, noise=40.0), {}),
        ("D=2", dict(nx=17, ny=13, nz=9, bits=2, noise=0.3), {}),
        ("signed 12-bit", dict(nx=17, ny=13, nz=9, bits=12, signed=True), {}),
        ("signed 16-bit", dict(nx=17, ny=13, nz=9, bits=16, noise=40.0, signed=True), {}),
        ("NX=1", dict(nx=1, ny=20, nz=6, bits=12), {}),
        ("NY=1", dict(nx=20, ny=1, nz=6, bits=12), {}),
        ("NZ=1", dict(nx=8, ny=8, nz=1, bits=12), {}),
        ("NX=2", dict(nx=2, ny=9, nz=5, bits=12), {}),
        ("abs=1", base, dict(abs_limit=1)),
        ("abs=4", base, dict(abs_limit=4)),
        ("abs=31", base, dict(abs_limit=31)),
        ("rel=16", base, dict(rel_limit=16)),
        ("rel=256", base, dict(rel_limit=256)),
        ("abs=4 + rel=64", base, dict(abs_limit=4, rel_limit=64)),
        ("abs=4 BSQ", base, dict(abs_limit=4, order="BSQ")),
        ("abs=4 M=3", base, dict(abs_limit=4, M=3)),
        ("abs=4 reduced column", base, dict(abs_limit=4, mode="reduced", local_sum="column")),
        ("abs=3 NX=1", dict(nx=1, ny=20, nz=6, bits=12), dict(abs_limit=3)),
        ("abs=8 signed 16-bit", dict(nx=17, ny=13, nz=9, bits=16, noise=40.0, signed=True), dict(abs_limit=8)),
        ("abs=8 D=16 out_word=5", dict(nx=17, ny=13, nz=9, bits=16, noise=40.0), dict(abs_limit=8, out_word=5)),
    ]
    for name, shape, kw in cases:
        yield name, synthetic(**shape), kw


def random_cases(n, seed=1):
    rng = random.Random(seed)
    for i in range(n):
        nx, ny, nz = rng.randint(1, 20), rng.randint(1, 12), rng.randint(1, 20)
        bits = rng.choice([4, 8, 12, 14, 16])
        signed = rng.random() < 0.3
        arr = synthetic(nx, ny, nz, bits=bits, noise=rng.choice([0.5, 3.0, 30.0]) * (1 << max(0, bits - 12)),
                        seed=i, signed=signed)
        D = bits + rng.choice([0, 0, 1])
        if D > 16:
            D = 16
        omega = rng.randint(4, 19)
        gamma0 = rng.randint(1, 8)
        nu_min = rng.randint(-6, 9)
        kw = dict(dynamic_range=D, signed=signed, P=rng.randint(0, 15), mode=rng.choice(["full", "reduced"]),
                  local_sum=rng.choice(["neighbor", "column"]), omega=omega,
                  R=rng.choice([None, 64, max(32, D + omega + 2)]), nu_min=nu_min,
                  nu_max=rng.randint(nu_min, 9), t_inc_log2=rng.randint(4, 11), gamma0=gamma0,
                  gamma_star=rng.randint(max(4, gamma0 + 1), 11), K=rng.randint(0, min(D - 2, 14)),
                  u_max=rng.randint(8, 32), order=rng.choice(["BI", "BI", "BSQ"]), out_word=rng.randint(1, 8))
        if kw["order"] == "BI":
            kw["M"] = rng.randint(1, nz)
        if rng.random() < 0.4:
            kw["abs_limit"] = rng.randint(1, min(63, (1 << (D - 1)) - 1))
        if rng.random() < 0.2:
            kw["rel_limit"] = rng.randint(1, min(1023, (1 << (D - 1)) - 1))
        kw = {k: v for k, v in kw.items() if v is not None}
        yield f"random #{i} {arr.shape} D={D}", arr, kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=os.path.join(HERE, "..", "ccsds123.exe" if os.name == "nt" else "ccsds123"))
    ap.add_argument("--real", nargs="*", default=[], help=".npy cubes (X, Y, B) to test with 6 settings each")
    ap.add_argument("--random", type=int, default=60)
    args = ap.parse_args()

    cases = list(fixed_cases()) + list(random_cases(args.random))
    for path in args.real:
        arr = np.load(path)
        for m in (None, 2, 4, 8, 16, 32):
            cases.append((f"{os.path.basename(path)} {'lossless' if m is None else f'abs={m}'}", arr,
                          {} if m is None else dict(abs_limit=m)))

    ok = 0
    t_py = t_c = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for name, arr, kw in cases:
            good, msg, tp, tc = run_case(args.exe, tmp, name, arr, kw)
            t_py += tp
            t_c += tc
            ok += good
            print(f"{'PASS' if good else 'FAIL'}  {name:42s} {msg}", flush=True)
    print(f"\n{ok}/{len(cases)} cases byte-identical and round-trip exact "
          f"(Python {t_py:.1f} s, C incl. process start {t_c:.1f} s)")
    sys.exit(0 if ok == len(cases) else 1)


if __name__ == "__main__":
    main()
