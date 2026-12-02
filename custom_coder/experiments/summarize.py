"""Summary tables from run_comparison.py output.

    python summarize.py results.csv [--md out.md]

1. Lossless bits/sample per cube and codec (and % vs CCSDS).
2. Fixed error bound m: bits/sample averaged over cubes (and % vs CCSDS).
3. Equal-quality comparison: bits/sample each codec needs to reach a target mean SAM or mean PSNR,
   interpolated (in log rate) between its near-lossless points; lets B (noise-adaptive bound) be compared
   fairly with fixed-bound codecs.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict

import numpy as np

ORDER = ["CCSDS", "CCSDS-west-only", "A golomb", "C range", "B golomb+noise", "B+C range+noise"]


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("bps", "psnr_mean", "sam_mean", "max_err"):
            r[k] = float(r[k])
    return rows


def pct(x, ref):
    return f"{100.0 * (x - ref) / ref:+.1f}%"


def interp_rate(points, target, key, higher_is_better):
    """points: list of (bps, quality).  Rate needed to reach `target` quality (None if out of range)."""
    pts = sorted(points, key=lambda p: p[0])
    q = np.array([p[1] for p in pts])
    r = np.log(np.array([p[0] for p in pts]))
    if higher_is_better:
        q = -q
        target = -target
    order = np.argsort(q)
    q, r = q[order], r[order]
    if target < q.min() or target > q.max():
        return None
    return float(np.exp(np.interp(target, q, r)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--md")
    ap.add_argument("--sam", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2], help="target mean SAM (degrees)")
    ap.add_argument("--psnr", type=float, nargs="+", default=[95, 90, 85, 80], help="target mean PSNR (dB)")
    a = ap.parse_args()
    rows = load(a.csv)
    cubes = sorted({r["cube"] for r in rows})
    out = []
    P = out.append

    P("## 1. Lossless (bits/sample; % vs CCSDS)\n")
    P("| cube | " + " | ".join(c for c in ORDER[:4]) + " |")
    P("|---|" + "---|" * 4)
    agg = defaultdict(list)
    for cube in cubes:
        d = {r["codec"]: r["bps"] for r in rows if r["cube"] == cube and r["setting"] == "lossless"}
        ref = d["CCSDS"]
        cells = []
        for c in ORDER[:4]:
            agg[c].append(d[c])
            cells.append(f"{d[c]:.3f}" + ("" if c == "CCSDS" else f" ({pct(d[c], ref)})"))
        P(f"| {cube} | " + " | ".join(cells) + " |")
    ref = np.mean(agg["CCSDS"])
    P("| **mean** | " + " | ".join(f"**{np.mean(agg[c]):.3f}**" + ("" if c == "CCSDS" else f" ({pct(np.mean(agg[c]), ref)})")
                                     for c in ORDER[:4]) + " |\n")

    P("## 2. Fixed max error m: bits/sample, mean over cubes (% vs CCSDS)\n")
    P("| m | CCSDS | CCSDS-west-only | A golomb | C range |")
    P("|---|---|---|---|---|")
    for m in (2, 4, 8, 16, 32):
        cells = []
        vals = {}
        for c in ORDER[:4]:
            v = [r["bps"] for r in rows if r["codec"] == c and r["setting"] == f"abs={m}"]
            vals[c] = np.mean(v) if len(v) == len(cubes) else None
        for c in ORDER[:4]:
            if vals[c] is None:
                cells.append("-")
            else:
                cells.append(f"{vals[c]:.3f}" + ("" if c == "CCSDS" else f" ({pct(vals[c], vals['CCSDS'])})"))
        P(f"| {m} | " + " | ".join(cells) + " |")
    P("")

    P("## 3. Bits/sample needed for equal quality, mean over cubes (% vs CCSDS abs)\n")
    families = {
        "CCSDS abs": lambda r: r["codec"] == "CCSDS" and r["setting"].startswith("abs"),
        "CCSDS rel": lambda r: r["codec"] == "CCSDS" and r["setting"].startswith("rel"),
        "A golomb abs": lambda r: r["codec"] == "A golomb" and r["setting"].startswith("abs"),
        "C range abs": lambda r: r["codec"] == "C range" and r["setting"].startswith("abs"),
        "B golomb+noise": lambda r: r["codec"] == "B golomb+noise",
        "B+C range+noise": lambda r: r["codec"] == "B+C range+noise",
    }
    for key, targets, better in (("sam_mean", a.sam, False), ("psnr_mean", a.psnr, True)):
        label = "mean SAM (degrees)" if key == "sam_mean" else "mean PSNR (dB)"
        P(f"Target {label}:\n")
        P("| target | " + " | ".join(families) + " |")
        P("|---|" + "---|" * len(families))
        for t in targets:
            res = {}
            for fam, sel in families.items():
                rates = []
                for cube in cubes:
                    pts = [(r["bps"], r[key]) for r in rows if r["cube"] == cube and sel(r)]
                    v = interp_rate(pts, t, key, better)
                    rates.append(v)
                res[fam] = None if any(v is None for v in rates) else float(np.mean(rates))
            base = res["CCSDS abs"]
            cells = []
            for fam in families:
                v = res[fam]
                if v is None:
                    cells.append("out of range")
                else:
                    cells.append(f"{v:.3f}" + ("" if fam == "CCSDS abs" or base is None else f" ({pct(v, base)})"))
            P(f"| {t} | " + " | ".join(cells) + " |")
        P("")

    text = "\n".join(out)
    print(text)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
