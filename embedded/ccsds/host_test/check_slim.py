"""Check the slim CCSDS encoder (host build) against the verified reference ccsds/c/ccsds123.exe.

    python check_slim.py cube.npy [cube2.npy ...] [--seg 32]

Reference = ccsds123.exe run separately on each seg-line chunk, outputs concatenated.  Both must be
byte-identical for every setting tested (lossless, max error 2/8/32, relative 64, P = 0/1/15,
reduced mode, column local sums).
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXE = ".exe" if os.name == "nt" else ""
REF = os.path.join(ROOT, "ccsds", "c", "ccsds123" + EXE)
SLIM = os.path.join(HERE, "host_slim" + EXE)

SETTINGS = [
    ("lossless", [], []),
    ("abs=2", ["--abs-err", "2"], ["--abs", "2"]),
    ("abs=8", ["--abs-err", "8"], ["--abs", "8"]),
    ("abs=4", ["--abs-err", "4"], ["--abs", "4"]),
    ("abs=16", ["--abs-err", "16"], ["--abs", "16"]),
    ("abs=32", ["--abs-err", "32"], ["--abs", "32"]),
    ("rel=64", ["--rel-err", "64"], ["--rel", "64"]),
    ("abs=4 rel=64", ["--abs-err", "4", "--rel-err", "64"], ["--abs", "4", "--rel", "64"]),
    ("P=0", ["-P", "0"], ["-P", "0"]),
    ("P=1", ["-P", "1"], ["-P", "1"]),
    ("P=15", ["-P", "15"], ["-P", "15"]),
    ("reduced", ["--mode", "reduced"], ["--mode", "reduced"]),
    ("column", ["--local-sum", "column"], ["--local-sum", "column"]),
    ("reduced column abs=8", ["--mode", "reduced", "--local-sum", "column", "--abs-err", "8"],
     ["--mode", "reduced", "--local-sum", "column", "--abs", "8"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cubes", nargs="+")
    ap.add_argument("--seg", type=int, default=32)
    ap.add_argument("--impls", nargs="+", default=["1"], help="host_slim --impl values: 1, 2, S<k>")
    a = ap.parse_args()
    ok = total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for path in a.cubes:
            arr = np.load(path)                                # (X, Y, B)
            nx, ny, nz = arr.shape
            signed = arr.dtype.kind == "i"
            lo, hi = int(arr.min()), int(arr.max())
            D = 2                                              # as ccsds123.common.prepare
            if signed:
                while lo < -(1 << (D - 1)) or hi > (1 << (D - 1)) - 1:
                    D += 1
            else:
                while hi > (1 << D) - 1:
                    D += 1
            bip = os.path.join(tmp, "in.bip")
            np.ascontiguousarray(arr.transpose(1, 0, 2)).astype("<i2" if signed else "<u2").tofile(bip)
            chunks = []
            for y0 in range(0, ny, a.seg):
                c = os.path.join(tmp, f"chunk{y0}.npy")
                np.save(c, arr[:, y0:y0 + a.seg, :])
                chunks.append(c)
            for label, ref_args, slim_args in SETTINGS:
                ref = bytearray()
                for c in chunks:
                    out = os.path.join(tmp, "ref.c123")
                    r = subprocess.run([REF, "compress", c, out, "-D", str(D), "--signed", str(int(signed))] + ref_args,
                                       capture_output=True, text=True)
                    if r.returncode:
                        sys.exit(r.stderr)
                    ref += open(out, "rb").read()
                for impl in a.impls:
                    out = os.path.join(tmp, "slim.bin")
                    r = subprocess.run([SLIM, bip, str(nx), str(ny), str(nz), str(D), str(int(signed)), out, str(a.seg)] +
                                       slim_args + ["--impl", impl], capture_output=True, text=True)
                    if r.returncode:
                        sys.exit(r.stderr)
                    same = open(out, "rb").read() == bytes(ref)
                    total += 1
                    ok += same
                    print(f"{'PASS' if same else 'FAIL'}  {os.path.basename(path):24s} {label:22s} impl={impl:5s} {len(ref)} B   "
                          f"{r.stdout.strip()}", flush=True)
    print(f"\n{ok}/{total} byte-identical")
    sys.exit(0 if ok == total else 1)


if __name__ == "__main__":
    main()
