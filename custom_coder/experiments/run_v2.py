"""Experiments 1-5 with HSC v2, against CCSDS.

    python run_v2.py cube.npy [...] --out results.csv [--jobs 5]

 1. segment resets (range coder C): cold / warm, every 1, 8, 32 lines
 2. number of previous bands P = 1, 5, 8, 15 for C and for CCSDS (P = 3 is the existing baseline)
 3. hybrid coder (Golomb when k >= 2 or 3, else range coding), CCSDS k rule
 4. range coder with the cheaper binarisation (range2)
 5. Golomb with the CCSDS k rule (A2)
plus C and CCSDS at P = 3 as anchors.  Each at lossless and max error 8 (coder experiments also 32).
Metrics as in run_comparison.py.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from run_comparison import CCSDS, metrics  # noqa: E402  (same folder)

HERE = os.path.dirname(os.path.abspath(__file__))
HSC2 = os.path.join(HERE, "hsc_v2", "hsc2" + (".exe" if os.name == "nt" else ""))

M2 = (None, 8)          # lossless and max error 8
M3 = (None, 8, 32)


def settings():
    out = []

    def add(exp, codec, exe, args, modes):
        for m in modes:
            label = "lossless" if m is None else f"abs={m}"
            out.append((exp, codec, label, exe, list(args) + ([] if m is None else ["--abs-err", str(m)]), 0 if m is None else m))

    add("anchor", "CCSDS P=3", CCSDS, [], M3)
    add("anchor", "C range P=3", HSC2, ["--coder", "range"], M3)
    for n in (1, 8, 32):
        add("1 reset", f"C cold reset N={n}", HSC2, ["--coder", "range", "--reset", str(n)], M2)
        add("1 reset", f"C warm reset N={n}", HSC2, ["--coder", "range", "--reset", str(n), "--warm", "1"], M2)
    for p in (1, 5, 8, 15):
        add("2 P sweep", f"C range P={p}", HSC2, ["--coder", "range", "-P", str(p)], M2)
        add("2 P sweep", f"CCSDS P={p}", CCSDS, ["-P", str(p)], M2)
    for k in (2, 3):
        add("3 hybrid", f"hybrid k>={k}", HSC2, ["--coder", "hybrid", "--hybrid-k", str(k), "--k-rule", "ccsds"], M3)
    add("4 range2", "C range2", HSC2, ["--coder", "range2"], M3)
    add("5 golomb rule", "A2 golomb ccsds-k", HSC2, ["--coder", "golomb", "--k-rule", "ccsds"], M3)
    return out


def run_cube(path):
    name = os.path.splitext(os.path.basename(path))[0]
    D = max(2, int(np.load(path, mmap_mode="r").max()).bit_length())
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        comp, rec = os.path.join(tmp, "c.bin"), os.path.join(tmp, "r.npy")
        for exp, codec, label, exe, args, bound in settings():
            r = subprocess.run([exe, "compress", path, comp] + args, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"{name} {codec} {label}: {r.stderr}")
            speed = re.search(r"\(([\d.]+) M samples/s\)", r.stdout)
            state = re.search(r"state (\d+) B", r.stdout)
            r = subprocess.run([exe, "decompress", comp, rec], capture_output=True, text=True)
            if r.returncode or "damaged" in r.stdout:
                raise RuntimeError(f"{name} {codec} {label} decode: {r.stdout} {r.stderr}")
            m = metrics(path, rec, os.path.getsize(comp), D)
            ok = "yes" if m["max_err"] <= bound else "NO"
            rows.append(dict(experiment=exp, cube=name, codec=codec, setting=label, **m, bound_ok=ok,
                             enc_msamples_s=float(speed.group(1)) if speed else "",
                             state_bytes=int(state.group(1)) if state else ""))
            print(f"{name:16s} {codec:22s} {label:9s} {m['bps']:7.3f} b/s  maxerr {m['max_err']:3d} {ok}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cubes", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        results = list(ex.map(run_cube, a.cubes))
    rows = [r for rs in results for r in rs]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
