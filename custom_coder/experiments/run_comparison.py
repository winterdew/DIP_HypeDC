"""Compare the custom line-free compressor (variants A, B, C, B+C) with the CCSDS-123 C reference.

    python run_comparison.py cube1.npy [cube2.npy ...] --out results.csv [--jobs 3]

For every cube and setting: compress, decompress, check the error bound, and compute the metrics of
ccsds/python/ccsds123/metrics.py (bits/sample, ratio, max error, PSNR per band (mean/min), SAM (mean/max)),
in chunks of lines so full HYPSO-1 captures fit in memory.  Encoder speed is parsed from the programs'
output (laptop, single thread; with --jobs > 1 the runs share the CPU, so use --jobs 1 for timing).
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
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXE = ".exe" if os.name == "nt" else ""
CCSDS = os.path.join(ROOT, "ccsds", "c", "ccsds123" + EXE)
WEST = os.path.join(HERE, "ccsds_west_only", "ccsds_west" + EXE)
HSC = os.path.join(ROOT, "custom_coder", "hsc" + EXE)

ABS = (2, 4, 8, 16, 32)
NOISE = (2, 4, 8, 16, 32)


def settings():
    """(codec, setting label, encoder exe, encoder args, decoder extra args, error bound or None)"""
    out = [("CCSDS", "lossless", CCSDS, [], [], 0)]
    out += [("CCSDS", f"abs={m}", CCSDS, ["--abs-err", str(m)], [], m) for m in ABS]
    out += [("CCSDS", f"rel={r}", CCSDS, ["--rel-err", str(r)], [], None) for r in (16, 32, 64, 128)]
    out += [("CCSDS-west-only", "lossless", WEST, ["--west-only"], ["--west-only"], 0),
            ("CCSDS-west-only", "abs=8", WEST, ["--west-only", "--abs-err", "8"], ["--west-only"], 8)]
    out += [("A golomb", "lossless", HSC, ["--coder", "golomb"], [], 0)]
    out += [("A golomb", f"abs={m}", HSC, ["--coder", "golomb", "--abs-err", str(m)], [], m) for m in ABS]
    out += [("B golomb+noise", f"noise={c}", HSC, ["--coder", "golomb", "--noise", str(c)], [], None) for c in NOISE]
    out += [("C range", "lossless", HSC, ["--coder", "range"], [], 0)]
    out += [("C range", f"abs={m}", HSC, ["--coder", "range", "--abs-err", str(m)], [], m) for m in ABS]
    out += [("B+C range+noise", f"noise={c}", HSC, ["--coder", "range", "--noise", str(c)], [], None) for c in NOISE]
    return out


def metrics(orig_path, rec_path, n_bytes, D, chunk=64):
    """Same definitions as ccsds123.metrics.summarize, computed in chunks of lines."""
    a = np.load(orig_path, mmap_mode="r")
    b = np.load(rec_path, mmap_mode="r")
    nx, ny, nz = a.shape
    sse = np.zeros(nz)
    max_err = 0
    sam_sum = 0.0
    sam_max = 0.0
    for y0 in range(0, ny, chunk):
        x = np.asarray(a[:, y0:y0 + chunk, :], dtype=np.float64)
        r = np.asarray(b[:, y0:y0 + chunk, :], dtype=np.float64)
        d = x - r
        sse += (d ** 2).reshape(-1, nz).sum(axis=0)
        max_err = max(max_err, int(np.abs(d).max()))
        xa, ra = x.reshape(-1, nz), r.reshape(-1, nz)
        dot = (xa * ra).sum(axis=1)
        norm = np.linalg.norm(xa, axis=1) * np.linalg.norm(ra, axis=1)
        cos = np.where(norm > 0, dot / np.where(norm > 0, norm, 1.0), 1.0)
        ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        sam_sum += float(ang.sum())
        sam_max = max(sam_max, float(ang.max()))
    peak = float(2 ** D - 1)
    mse = sse / (nx * ny)
    with np.errstate(divide="ignore"):
        psnr = 10.0 * np.log10(peak ** 2 / mse)
    fin = psnr[np.isfinite(psnr)]
    bps = 8.0 * n_bytes / a.size
    return dict(bytes=n_bytes, bps=round(bps, 4), ratio=round(D / bps, 4), max_err=max_err,
                psnr_mean=round(float(fin.mean()), 3) if fin.size else float("inf"),
                psnr_min=round(float(fin.min()), 3) if fin.size else float("inf"),
                sam_mean=round(sam_sum / (nx * ny), 5), sam_max=round(sam_max, 4))


def run_cube(path):
    name = os.path.splitext(os.path.basename(path))[0]
    hi = int(np.load(path, mmap_mode="r").max())
    D = max(2, hi.bit_length())
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        comp, rec = os.path.join(tmp, "c.bin"), os.path.join(tmp, "r.npy")
        for codec, label, exe, enc_args, dec_args, bound in settings():
            r = subprocess.run([exe, "compress", path, comp] + enc_args, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"{name} {codec} {label}: {r.stderr}")
            speed = re.search(r"\(([\d.]+) M samples/s\)", r.stdout)
            r = subprocess.run([exe, "decompress", comp, rec] + dec_args, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"{name} {codec} {label} decode: {r.stderr}")
            m = metrics(path, rec, os.path.getsize(comp), D)
            ok = "" if bound is None else ("yes" if m["max_err"] <= bound else "NO")
            row = dict(cube=name, codec=codec, setting=label, **m, bound_ok=ok,
                       enc_msamples_s=float(speed.group(1)) if speed else "")
            rows.append(row)
            print(f"{name:16s} {codec:16s} {label:9s} {m['bps']:7.3f} b/s  maxerr {m['max_err']:4d}  "
                  f"PSNR {m['psnr_mean']:7.2f}  SAM {m['sam_mean']:.4f}  {ok}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cubes", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(run_cube, args.cubes))
    rows = [r for rs in results for r in rs]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
