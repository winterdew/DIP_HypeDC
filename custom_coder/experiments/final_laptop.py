"""Final laptop evaluation: compression and quality of the three codecs in the configuration the ESP32 runs.

    python final_laptop.py --cubes <dir with doha.npy ...> --out results/final_laptop/final.csv [--jobs 3]

Codecs (P = 3, segments of 32 lines):
  CCSDS  ccsds/c/ccsds123.exe on every 32-line segment, each a separate CCSDS-123 image (cold reset)
  A3     hsc2.exe --coder golomb --k-rule ccsds --reset 32 --warm 1   (A3 on the ESP = A2 bitstream)
  C3     hsc2.exe --coder range2               --reset 32 --warm 1   (C3 on the ESP = C2 bitstream)
Settings: lossless, max error 2, 4, 8, 16, 32.  Data: 5 HYPSO-1 captures + the Moffett crop.

Every stream is decoded and compared with the input (lossless exact, max error within the bound).
Metrics as custom_coder/experiments/run_comparison.py: bits/sample, ratio (16-bit samples / bits per
sample), max error, PSNR per band (peak 2^D - 1; mean and min over bands), SAM in degrees (mean, max);
plus the output rate at 22 fps for HYPSO-1 (684 x 120 samples per frame) and the laptop encode time.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXE = ".exe" if os.name == "nt" else ""
CCSDS = os.path.join(ROOT, "ccsds", "c", "ccsds123" + EXE)
HSC2 = os.path.join(HERE, "hsc_v2", "hsc2" + EXE)

CUBES = ["doha", "palliserIslands", "erie", "santarem", "finnmark"]
SETTINGS = [-1, 2, 4, 8, 16, 32]            # -1 = lossless
CODECS = {"CCSDS": None,
          "A3": ["--coder", "golomb", "--k-rule", "ccsds"],
          "C3": ["--coder", "range2"]}
SEG = 32
P = 3
HYPSO_SAMPLES_PER_S = 684 * 120 * 22


def derive_D(arr):                          # as embedded/tools/run_bench.py (D of the whole capture)
    lo, hi = int(arr.min()), int(arr.max())
    signed = arr.dtype.kind == "i"
    D = 2
    if signed:
        while lo < -(1 << (D - 1)) or hi > (1 << (D - 1)) - 1:
            D += 1
    else:
        while hi > (1 << D) - 1:
            D += 1
    return D, signed


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout}\n{r.stderr}")


def metrics(x_all, rec, D, chunk=64):
    nx, ny, nz = x_all.shape
    sse = np.zeros(nz)
    max_err = 0
    sam_sum = sam_max = 0.0
    for y0 in range(0, ny, chunk):
        x = x_all[:, y0:y0 + chunk, :].astype(np.float64)
        r = rec[:, y0:y0 + chunk, :].astype(np.float64)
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
    with np.errstate(divide="ignore"):
        psnr = 10.0 * np.log10(peak ** 2 / (sse / (nx * ny)))
    fin = psnr[np.isfinite(psnr)]
    return dict(max_err=max_err,
                psnr_mean=round(float(fin.mean()), 3) if fin.size else float("inf"),
                psnr_min=round(float(fin.min()), 3) if fin.size else float("inf"),
                sam_mean=round(sam_sum / (nx * ny), 5), sam_max=round(sam_max, 4))


def job(name, path, codec, m):
    arr = np.load(path)
    nx, ny, nz = arr.shape
    D, signed = derive_D(arr)
    err = ["--abs-err", str(m)] if m >= 0 else []
    with tempfile.TemporaryDirectory() as t:
        if codec == "CCSDS":
            n_bytes = 0
            enc_s = 0.0
            parts = []
            for y0 in range(0, ny, SEG):
                c, o, d = os.path.join(t, "c.npy"), os.path.join(t, "c.c123"), os.path.join(t, "d.npy")
                np.save(c, arr[:, y0:y0 + SEG, :])
                t0 = time.perf_counter()
                run([CCSDS, "compress", c, o, "-D", str(D), "--signed", str(int(signed)), "-P", str(P)] + err)
                enc_s += time.perf_counter() - t0
                n_bytes += os.path.getsize(o)
                run([CCSDS, "decompress", o, d])
                parts.append(np.load(d))
            rec = np.concatenate(parts, axis=1)
        else:
            o, d = os.path.join(t, "o.hsc"), os.path.join(t, "d.npy")
            t0 = time.perf_counter()
            run([HSC2, "compress", path, o, "-D", str(D), "--signed", str(int(signed)), "-P", str(P),
                 "--reset", str(SEG), "--warm", "1"] + CODECS[codec] + err)
            enc_s = time.perf_counter() - t0
            n_bytes = os.path.getsize(o)
            run([HSC2, "decompress", o, d])
            rec = np.load(d)
    if rec.shape != arr.shape:
        raise RuntimeError(f"{name} {codec} {m}: decoded shape {rec.shape} != {arr.shape}")
    met = metrics(arr, rec, D)
    bound = 0 if m < 0 else m
    bps = 8.0 * n_bytes / arr.size
    return dict(cube=name, codec=codec, setting="lossless" if m < 0 else f"abs{m}", D=D, signed=int(signed),
                nx=nx, ny=ny, nz=nz, bytes=n_bytes, bps=round(bps, 4), ratio=round(16.0 / bps, 4),
                mbit_s_22fps=round(bps * HYPSO_SAMPLES_PER_S / 1e6, 3) if nz == 120 and nx == 684 else "",
                **met, bound_ok="yes" if met["max_err"] <= bound else "NO",
                enc_s=round(enc_s, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubes", required=True)
    ap.add_argument("--moffett", default=os.path.join(ROOT, "dataset", "moffett", "moffett_96.npy"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    data = [(c, os.path.join(a.cubes, f"{c}.npy")) for c in CUBES] + [("moffett", a.moffett)]
    jobs = [(n, p, codec, m) for n, p in data for codec in CODECS for m in SETTINGS]
    done = set()
    if os.path.exists(a.out):                               # resume: skip finished rows
        for r in csv.DictReader(open(a.out)):
            done.add((r["cube"], r["codec"], r["setting"]))
    jobs = [j for j in jobs if (j[0], j[2], "lossless" if j[3] < 0 else f"abs{j[3]}") not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already in {a.out})", flush=True)
    bad = 0
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(job, *j): j for j in jobs}
        for f in as_completed(futs):
            row = f.result()
            new = not os.path.exists(a.out)
            with open(a.out, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row.keys()))
                if new:
                    w.writeheader()
                w.writerow(row)
            bad += row["bound_ok"] != "yes"
            print(f"{row['cube']:16s} {row['codec']:5s} {row['setting']:8s} {row['bps']:7.4f} b/s  max err {row['max_err']:2d}  "
                  f"PSNR {row['psnr_mean']}  SAM {row['sam_mean']}  {row['bound_ok']}", flush=True)
    print(f"done; bound violations: {bad}")


if __name__ == "__main__":
    main()
