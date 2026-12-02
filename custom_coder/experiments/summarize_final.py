"""Tables for the report from the final evaluation runs.

    python summarize_final.py --out results/final_summary.md

Reads results/final_laptop/final.csv (final_laptop.py), results/final_esp/*.csv (embedded/tools/run_bench.py)
and, for the cost of resets, the single-image CCSDS runs in results/custom_vs_ccsds/.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results")

CUBES = ["doha", "palliserIslands", "erie", "santarem", "finnmark"]
SHORT = {"doha": "Doha", "palliserIslands": "Palliser", "erie": "Erie", "santarem": "Santarem", "finnmark": "Finnmark",
         "moffett": "Moffett"}
SETTINGS = ["lossless", "abs2", "abs4", "abs8", "abs16", "abs32"]
LABEL = {"lossless": "lossless", **{f"abs{m}": f"max err {m}" for m in (2, 4, 8, 16, 32)}}
CODECS = ["CCSDS", "A3", "C3"]
RT_CPS = 240e6 / (684 * 120 * 22)           # cycles per sample available at 22 fps (132.9)


def read(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def f(v, nd=3):
    return "" if v is None or v == "" else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def pct(a, b):
    return "" if a is None or b is None else f"{100.0 * (a / b - 1):+.1f}%"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def laptop(lap):
    out = []
    g = {(r["cube"], r["codec"], r["setting"]): r for r in lap}

    def val(cube, codec, s, key):
        r = g.get((cube, codec, s))
        return float(r[key]) if r and r[key] not in ("", "inf") else None

    n_ok = sum(r["bound_ok"] == "yes" for r in lap)
    out.append(f"All {len(lap)} laptop runs decoded and checked: {n_ok}/{len(lap)} within the bound "
               f"(lossless = exact).\n")

    out.append("### Bits/sample, mean over the 5 HYPSO-1 captures (% vs CCSDS)\n")
    rows = []
    for s in SETTINGS:
        b = {c: mean([val(cb, c, s, "bps") for cb in CUBES]) for c in CODECS}
        rows.append([LABEL[s], f(b["CCSDS"]), f(b["A3"]) + f" ({pct(b['A3'], b['CCSDS'])})",
                     f(b["C3"]) + f" ({pct(b['C3'], b['CCSDS'])})",
                     f(16 / b["CCSDS"], 2) if b["CCSDS"] else "", f(16 / b["A3"], 2) if b["A3"] else "",
                     f(16 / b["C3"], 2) if b["C3"] else ""])
    out.append(table(["setting", "CCSDS", "A3", "C3", "ratio CCSDS", "ratio A3", "ratio C3"], rows))

    out.append("### Bits/sample per capture\n")
    for s in SETTINGS:
        rows = [[SHORT[cb]] + [f(val(cb, c, s, "bps")) for c in CODECS] +
                [pct(val(cb, "A3", s, "bps"), val(cb, "CCSDS", s, "bps")),
                 pct(val(cb, "C3", s, "bps"), val(cb, "CCSDS", s, "bps"))] for cb in CUBES + ["moffett"]]
        out.append(f"**{LABEL[s]}**\n\n" + table(["capture", "CCSDS", "A3", "C3", "A3 vs CCSDS", "C3 vs CCSDS"], rows))

    out.append("### Output rate at 22 fps (Mbit/s), mean / worst capture\n")
    rows = []
    for s in SETTINGS:
        row = [LABEL[s]]
        for c in CODECS:
            v = [val(cb, c, s, "mbit_s_22fps") for cb in CUBES]
            row.append(f"{mean(v):.2f} / {max(v):.2f}" if None not in v else "")
        rows.append(row)
    out.append(table(["setting", "CCSDS", "A3", "C3"], rows))
    out.append("Whole-capture means; short bright stretches are higher (section 2 of choices.md).\n")

    out.append("### Quality, mean over the 5 HYPSO-1 captures (PSNR peak 2^16 - 1; SAM in degrees)\n")
    rows = []
    for s in SETTINGS[1:]:
        row = [LABEL[s]]
        for c in CODECS:
            row += [f(mean([val(cb, c, s, "psnr_mean") for cb in CUBES]), 2),
                    f(mean([val(cb, c, s, "sam_mean") for cb in CUBES]), 4),
                    str(max(int(g[(cb, c, s)]["max_err"]) for cb in CUBES if (cb, c, s) in g))]
        rows.append(row)
    out.append(table(["setting"] + [f"{c} {k}" for c in CODECS for k in ("PSNR", "SAM", "max err")], rows))

    old = read(os.path.join(RES, "custom_vs_ccsds", "hypso1.csv")) + read(os.path.join(RES, "custom_vs_ccsds", "moffett_96.csv"))
    oldg = {(r["cube"].replace("moffett_96", "moffett"), r["setting"].replace("abs=", "abs")): float(r["bps"])
            for r in old if r["codec"] == "CCSDS"}
    if oldg:
        out.append("### Cost of 32-line segments for CCSDS (one image per capture vs one image per 32 lines)\n")
        rows = []
        for s in SETTINGS:
            one = mean([oldg.get((cb, s)) for cb in CUBES])
            seg = mean([val(cb, "CCSDS", s, "bps") for cb in CUBES])
            mo1, mos = oldg.get(("moffett", s)), val("moffett", "CCSDS", s, "bps")
            rows.append([LABEL[s], f(one), f(seg), pct(seg, one), f(mo1), f(mos), pct(mos, mo1)])
        out.append(table(["setting", "HYPSO 1 image", "HYPSO 32-line", "cost", "Moffett 1 image", "Moffett 32-line", "cost"], rows))
    return "\n".join(out)


def esp(rows_all):
    out = []
    n_ok = sum(r["byte_exact"] == "yes" for r in rows_all)
    out.append(f"All {len(rows_all)} board runs: {n_ok}/{len(rows_all)} byte-exact (CRC32 of every 64 KB block "
               f"and the byte count equal the laptop reference).\n")

    def eff(r):
        return float(r["effective_cps"] or r["cycles_per_sample"])

    groups = [("CCSDS-123, ccsdsS80 / Moffett ccsdsS150 (dual core), unpaced", lambda r: r["codec"].startswith("ccsdsS")),
              ("C3, C3S120R (dual core), unpaced", lambda r: r["codec"].startswith("C3S")),
              ("Moffett, A2 / C2 (one core; same streams as A3 / C3), unpaced",
               lambda r: r["codec"] in ("A2", "C2"))]
    for title, sel in groups:
        rows = [r for r in rows_all if sel(r) and r["paced"] == "0"]
        if not rows:
            continue
        out.append(f"### {title}\n")
        t = []
        for r in sorted(rows, key=lambda r: ((CUBES + ["moffett"]).index(r["cube"]), r["codec"], SETTINGS.index(r["setting"]))):
            e = eff(r)
            t.append([SHORT[r["cube"]], r["codec"], LABEL[r["setting"]], r["byte_exact"], r["bps"], f(e, 1),
                      f(240 / e, 3), f"{100 * RT_CPS / e:.0f}%" if r["cube"] != "moffett" else "",
                      r["max_line_ms"], r["internal_min_free"]])
        out.append(table(["capture", "variant", "setting", "byte-exact", "bits/sample", "cycles/sample", "M samples/s",
                          "% of 22 fps", "max line ms (core 1)", "min free internal B"], t))

    rows = [r for r in rows_all if r["codec"].startswith("A3S") and r["paced"] == "1"]
    if rows:
        out.append("### A3S110 paced at 22 fps (real-time runs)\n")
        t = []
        for r in sorted(rows, key=lambda r: (CUBES.index(r["cube"]), SETTINGS.index(r["setting"]))):
            t.append([SHORT[r["cube"]], LABEL[r["setting"]], r["byte_exact"], r["bps"], r["producer_work_cps"],
                      r["wall_s"], r["late_lines"], r["max_backlog"], r["max_line_ms"], r["internal_min_free"]])
        out.append(table(["capture", "setting", "byte-exact", "bits/sample", "core 1 work cycles/sample", "wall s",
                          "late lines", "max backlog", "max line ms (core 1)", "min free internal B"], t))
        out.append("Line period 45.45 ms; a capture lasts 956 / 22 = 43.45 s. Late = finished after the next line "
                   "arrived; backlog = lines arrived but not finished (8 input buffers).\n")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RES, "final_summary.md"))
    a = ap.parse_args()
    lap = read(os.path.join(RES, "final_laptop", "final.csv"))
    esp_rows = []
    for p in sorted(glob.glob(os.path.join(RES, "final_esp", "*.csv"))):
        if "sweep" not in os.path.basename(p):
            esp_rows += read(p)
    text = ["# Final evaluation results\n",
            "Generated by `custom_coder/experiments/summarize_final.py`. Settings: P = 3, segments of 32 lines "
            "(CCSDS: each segment a separate image; A3 / C3: warm reset). A3 = A2 bitstream, C3 = C2 bitstream.\n",
            "## Laptop: compression and quality\n", laptop(lap) if lap else "(no data yet)\n",
            "## ESP32-S3\n", esp(esp_rows) if esp_rows else "(no data yet)\n"]
    open(a.out, "w", encoding="utf-8").write("\n".join(text))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
