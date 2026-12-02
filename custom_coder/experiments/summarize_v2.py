"""Tables for run_v2.py results.

    python summarize_v2.py v2.csv [--v1 ../../results/custom_vs_ccsds/hypso1.csv] [--speed speed.txt] [--md out.md]
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict

import numpy as np


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["bps"] = float(r["bps"])
    return rows


def mean_bps(rows, codec, setting):
    v = [r["bps"] for r in rows if r["codec"] == codec and r["setting"] == setting]
    return float(np.mean(v)) if v else None, len(v)


def pct(x, ref):
    return f"{100.0 * (x - ref) / ref:+.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--v1")
    ap.add_argument("--speed")
    ap.add_argument("--md")
    a = ap.parse_args()
    rows = load(a.csv)
    if a.v1:   # bring in v1 A (LOCO-I Golomb) for comparison
        for r in load(a.v1):
            if r["codec"] == "A golomb" and r["setting"] in ("lossless", "abs=8", "abs=32"):
                rows.append(dict(r, codec="A golomb (v1)"))
    cubes = sorted({r["cube"] for r in rows})
    out = []
    P = out.append
    n = len(cubes)

    P(f"Mean bits/sample over {n} captures ({', '.join(cubes)}).\n")

    P("## 1. Segment resets (range coder C); overhead vs no reset\n")
    P("| segment length | cold: lossless | cold: max err 8 | warm: lossless | warm: max err 8 |")
    P("|---|---|---|---|---|")
    base = {s: mean_bps(rows, "C range P=3", s)[0] for s in ("lossless", "abs=8")}
    P(f"| no reset | {base['lossless']:.3f} | {base['abs=8']:.3f} | {base['lossless']:.3f} | {base['abs=8']:.3f} |")
    for N in (32, 8, 1):
        cells = []
        for kind in ("cold", "warm"):
            for s in ("lossless", "abs=8"):
                v, _ = mean_bps(rows, f"C {kind} reset N={N}", s)
                cells.append(f"{v:.3f} ({pct(v, base[s])})")
        P(f"| {N} line{'s' if N > 1 else ''} | " + " | ".join(cells) + " |")
    P("")

    P("## 2. Previous bands P (% vs CCSDS P=3)\n")
    P("| P | CCSDS lossless | CCSDS max err 8 | C lossless | C max err 8 |")
    P("|---|---|---|---|---|")
    ref = {s: mean_bps(rows, "CCSDS P=3", s)[0] for s in ("lossless", "abs=8")}
    for p in (1, 3, 5, 8, 15):
        cells = []
        for codec in (f"CCSDS P={p}", f"C range P={p}"):
            for s in ("lossless", "abs=8"):
                v, _ = mean_bps(rows, codec, s)
                cells.append("-" if v is None else f"{v:.3f} ({pct(v, ref[s])})")
        P(f"| {p} | " + " | ".join(cells) + " |")
    P("")

    speeds = defaultdict(dict)
    if a.speed:
        with open(a.speed) as f:
            for line in f:
                m = re.match(r"(.+?) \| (\w+=?\d*|lossless) \| ([\d.]+)", line.strip())
                if m:
                    speeds[m.group(1)].setdefault(m.group(2), []).append(float(m.group(3)))

    P("## 3-5. Entropy coder variants, P = 3 (% vs CCSDS)\n")
    hdr = "| codec | lossless | max err 8 | max err 32 |" + (" encoder M samples/s (lossless / 8 / 32) |" if a.speed else "")
    P(hdr)
    P("|---|---|---|---|" + ("---|" if a.speed else ""))
    ref3 = {s: mean_bps(rows, "CCSDS P=3", s)[0] for s in ("lossless", "abs=8", "abs=32")}
    for codec in ("CCSDS P=3", "A golomb (v1)", "A2 golomb ccsds-k", "C range P=3", "C range2", "hybrid k>=2", "hybrid k>=3"):
        cells = []
        for s in ("lossless", "abs=8", "abs=32"):
            v, k = mean_bps(rows, codec, s)
            cells.append("-" if v is None else f"{v:.3f}" + ("" if codec == "CCSDS P=3" else f" ({pct(v, ref3[s])})"))
        line = f"| {codec} | " + " | ".join(cells) + " |"
        if a.speed:
            sp = speeds.get(codec, {})
            line += " " + " / ".join(f"{np.mean(sp[s]):.1f}" if s in sp else "-" for s in ("lossless", "abs=8", "abs=32")) + " |"
        P(line)
    P("")

    P("Per capture, max error 8 (bits/sample):\n")
    codecs = ("CCSDS P=3", "A2 golomb ccsds-k", "C range P=3", "C range2", "hybrid k>=2", "hybrid k>=3")
    P("| capture | " + " | ".join(codecs) + " |")
    P("|---|" + "---|" * len(codecs))
    for cube in cubes:
        vals = {c: next((r["bps"] for r in rows if r["cube"] == cube and r["codec"] == c and r["setting"] == "abs=8"), None) for c in codecs}
        P(f"| {cube} | " + " | ".join("-" if vals[c] is None else f"{vals[c]:.3f}" for c in codecs) + " |")

    text = "\n".join(out)
    print(text)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
