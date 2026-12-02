"""Check the dual-core A3 pipeline (host build, producer and consumer on two threads) against hsc2.exe.

    python check_dual.py chunk.npy [...] [--full capture.npy ...]

Chunks: warm resets every 32 / 7 lines, cold resets every 7, no resets; lossless and max error 8 (or --abs ...).
Full captures: warm resets every 32 lines (30 segments), lossless and max error 8.
"""
import argparse
import itertools
import os
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "..", "..", "custom_coder", "experiments", "hsc_v2", "hsc2" + (".exe" if os.name == "nt" else ""))
ESP = os.path.join(HERE, "host_hsc" + (".exe" if os.name == "nt" else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chunks", nargs="*")
    ap.add_argument("--full", nargs="*", default=[])
    ap.add_argument("--variants", nargs="*", default=["A3D"], help="A3D, A3S<k> and/or C3S<k>")
    ap.add_argument("--abs", nargs="*", type=int, default=[-1, 8], help="max errors to test (-1 = lossless)")
    a = ap.parse_args()
    ok = n = 0
    with tempfile.TemporaryDirectory() as t:
        jobs = [(c, [(32, 1), (7, 1), (7, 0), (0, 0)]) for c in a.chunks] + [(c, [(32, 1)]) for c in a.full]
        for cube, resets in jobs:
            arr = np.load(cube)
            nx, ny, nz = arr.shape
            bip = os.path.join(t, "in.bip")
            np.ascontiguousarray(arr.transpose(1, 0, 2)).astype("<u2").tofile(bip)
            for var, (reset, warm), m in itertools.product(a.variants, resets, [None if m < 0 else m for m in a.abs]):
                extra_ref = [] if m is None else ["--abs-err", str(m)]
                extra_esp = [] if m is None else ["--abs", str(m)]
                r1 = subprocess.run([REF, "compress", cube, f"{t}/r.hsc", "-D", "16", "--signed", "0"] +
                                    (["--coder", "range2"] if var.startswith("C3") else ["--coder", "golomb", "--k-rule", "ccsds"]) +
                                    ["--reset", str(reset), "--warm", str(warm)] + extra_ref,
                                    capture_output=True, text=True)
                r2 = subprocess.run([ESP, bip, str(nx), str(ny), str(nz), "16", "0", f"{t}/e.hsc", var,
                                     "--reset", str(reset), "--warm", str(warm)] + extra_esp, capture_output=True, text=True)
                same = (r1.returncode == 0 and r2.returncode == 0 and
                        open(f"{t}/r.hsc", "rb").read() == open(f"{t}/e.hsc", "rb").read())
                n += 1
                ok += same
                if not same:
                    print("FAIL", var, os.path.basename(cube), reset, warm, m, r1.stderr.strip(), r2.stderr.strip())
            print(f"     {os.path.basename(cube)} done", flush=True)
    print(f"\n{' '.join(a.variants)} (two threads) vs hsc2.exe: {ok}/{n} byte-identical")


if __name__ == "__main__":
    main()
