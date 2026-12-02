"""Compression cost of the tier-2 speed options (HSC v3) on full HYPSO-1 captures.

    python tier2_eval.py cube.npy [...] --out results.csv [--jobs 5]

Bases: A2 (Golomb, CCSDS k rule) and C2 (range coder, length relative to k), warm resets every 32 lines.
Variants: base | P=2 | weights updated every 2nd pixel | k fixed per line | all three.
Modes: lossless and max error 8.  Every run is decoded and checked (exact / within the bound).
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

HERE = os.path.dirname(os.path.abspath(__file__))
HSC3 = os.path.join(HERE, "hsc_v3", "hsc3" + (".exe" if os.name == "nt" else ""))
BASES = {"A2": ["--coder", "golomb", "--k-rule", "ccsds"], "C2": ["--coder", "range2"]}
VARIANTS = {"base": [], "P=2": ["-P", "2"], "update every 2": ["--update-every", "2"], "k per line": ["--k-line", "1"],
            "all three": ["-P", "2", "--update-every", "2", "--k-line", "1"]}
MODES = {"lossless": [], "abs=8": ["--abs-err", "8"]}


def run_cube(path):
    name = os.path.splitext(os.path.basename(path))[0]
    orig = np.load(path, mmap_mode="r")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        comp, rec = os.path.join(tmp, "c.hsc"), os.path.join(tmp, "r.npy")
        for base, bargs in BASES.items():
            for var, vargs in VARIANTS.items():
                for mode, margs in MODES.items():
                    r = subprocess.run([HSC3, "compress", path, comp] + bargs + vargs + margs + ["--reset", "32", "--warm", "1"],
                                       capture_output=True, text=True)
                    if r.returncode:
                        raise RuntimeError(r.stderr)
                    speed = re.search(r"\(([\d.]+) M samples/s\)", r.stdout)
                    r = subprocess.run([HSC3, "decompress", comp, rec], capture_output=True, text=True)
                    if r.returncode or "damaged" in r.stdout:
                        raise RuntimeError(f"{name} {base} {var} {mode}: decode failed {r.stdout} {r.stderr}")
                    back = np.load(rec)          # not memory-mapped: Windows keeps mapped files locked
                    bound = 0 if mode == "lossless" else 8
                    maxerr = 0
                    for y0 in range(0, orig.shape[1], 64):
                        maxerr = max(maxerr, int(np.abs(np.asarray(orig[:, y0:y0 + 64], np.int32) -
                                                        back[:, y0:y0 + 64].astype(np.int32)).max()))
                    del back
                    nbytes = os.path.getsize(comp)
                    bps = 8.0 * nbytes / orig.size
                    rows.append(dict(cube=name, base=base, variant=var, mode=mode, bytes=nbytes, bps=round(bps, 4),
                                     max_err=maxerr, bound_ok="yes" if maxerr <= bound else "NO",
                                     laptop_msps=float(speed.group(1)) if speed else ""))
                    print(f"{name:16s} {base} {var:16s} {mode:9s} {bps:.4f} b/s  maxerr {maxerr}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cubes", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        rows = [r for rs in ex.map(run_cube, a.cubes) for r in rs]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # summary: mean bps over cubes, % vs the base of the same codec and mode
    print("\nmean bits/sample over captures (% vs base)")
    for base in BASES:
        for mode in MODES:
            ref = np.mean([r["bps"] for r in rows if r["base"] == base and r["mode"] == mode and r["variant"] == "base"])
            cells = []
            for var in VARIANTS:
                v = np.mean([r["bps"] for r in rows if r["base"] == base and r["mode"] == mode and r["variant"] == var])
                cells.append(f"{var}: {v:.4f} ({100 * (v - ref) / ref:+.2f}%)")
            print(f"{base} {mode:9s} " + " | ".join(cells))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
