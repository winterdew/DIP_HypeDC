"""Report figures from the final evaluation (PNG, light background for print).

    python plot_final.py            -> results/final_figures/*.png

  rd_curves.png        bits/sample vs PSNR and vs SAM, mean over the 5 HYPSO-1 captures (max error 2..32)
  bps_per_capture.png  bits/sample per capture, lossless and max error 8
  esp_speed.png        ESP32-S3 cycles/sample, one core vs two cores, with the 22 fps real-time line
"""
from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "final_figures")

# validated categorical slots 1-3 (blue, orange, aqua) + neutral inks
COL = {"CCSDS": "#257de0", "A3": "#f47230", "C3": "#00b894"}
MARK = {"CCSDS": "o", "A3": "s", "C3": "^"}          # secondary encoding: shape as well as colour
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CUBES = ["doha", "palliserIslands", "erie", "santarem", "finnmark"]
SHORT = ["Doha", "Palliser", "Erie", "Santarem", "Finnmark", "Moffett"]
LOSSY = [2, 4, 8, 16, 32]

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})


def load():
    rows = list(csv.DictReader(open(os.path.join(RES, "final_laptop", "final.csv"))))
    return {(r["cube"], r["codec"], r["setting"]): r for r in rows}


def mean_of(g, codec, setting, key):
    return sum(float(g[(c, codec, setting)][key]) for c in CUBES) / len(CUBES)


def rd(g):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, ylab, better in [(axes[0], "psnr_mean", "PSNR, mean over bands (dB)", "higher is better"),
                                  (axes[1], "sam_mean", "SAM, mean (degrees)", "lower is better")]:
        for codec in COL:
            x = [mean_of(g, codec, f"abs{m}", "bps") for m in LOSSY]
            y = [mean_of(g, codec, f"abs{m}", key) for m in LOSSY]
            ax.plot(x, y, color=COL[codec], lw=2, marker=MARK[codec], ms=7, mec="white", mew=1.2, label=codec)
        # label the max-error values once, on the CCSDS curve
        for m in LOSSY:
            x, y = mean_of(g, "CCSDS", f"abs{m}", "bps"), mean_of(g, "CCSDS", f"abs{m}", key)
            ax.annotate(f"m={m}", (x, y), textcoords="offset points", xytext=(-9, 0), ha="right", va="center",
                        fontsize=8, color=INK2)
        ax.set_xlim(1.35, 5.3)
        ax.set_xlabel("bits/sample (mean over 5 HYPSO-1 captures)")
        ax.set_ylabel(ylab)
        ax.set_title(f"{'PSNR' if key == 'psnr_mean' else 'SAM'} vs rate ({better})", loc="left", fontsize=10, color=INK)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Rate-distortion, near-lossless (max error m = 2 ... 32), 32-line segments", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "rd_curves.png"))
    plt.close(fig)


def per_capture(g):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), sharey=False)
    names = CUBES + ["moffett"]
    w = 0.26
    for ax, setting, title in [(axes[0], "lossless", "Lossless"), (axes[1], "abs8", "Max error 8")]:
        for i, codec in enumerate(COL):
            xs = [j + (i - 1) * (w + 0.02) for j in range(len(names))]
            ys = [float(g[(c, codec, setting)]["bps"]) for c in names]
            ax.bar(xs, ys, width=w, color=COL[codec], label=codec, edgecolor="white", linewidth=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(SHORT, fontsize=9)
        ax.set_ylabel("bits/sample")
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Bits/sample per capture (lower is better)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(OUT, "bps_per_capture.png"))
    plt.close(fig)


def esp_speed():
    # first 128 lines of Doha, lossless, effective cycles/sample (results/esp32_speed_compare, results/esp32_dual)
    data = [("CCSDS-123", 514, 262.8), ("C3 (range coder)", 433, 315.2), ("A3 (Golomb)", 229, 131.9)]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    h = 0.34
    for i, (name, one, two) in enumerate(data):
        ax.barh(i + h / 2 + 0.02, one, height=h, color="#257de0", label="1 core" if i == 0 else None)
        ax.barh(i - h / 2 - 0.02, two, height=h, color="#f47230", label="2 cores" if i == 0 else None)
        ax.text(one + 6, i + h / 2 + 0.02, f"{one}", va="center", fontsize=8, color=INK)
        ax.text(two + 6, i - h / 2 - 0.02, f"{two:.0f}  ({one / two:.2f}x faster)", va="center", fontsize=8, color=INK)
    ax.axvline(133, color=INK2, lw=1.2, ls="--")
    ax.text(137, -0.62, "real time at 22 fps = 133", fontsize=8, color=INK2, va="center")
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels([d[0] for d in data])
    ax.set_xlabel("CPU cycles per sample, lossless (lower is faster)")
    ax.set_xlim(0, 640)
    ax.set_ylim(-0.8, len(data) - 0.45)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("ESP32-S3 encoder speed, one vs two cores (HYPSO-1 Doha, 240 MHz)", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "esp_speed.png"))
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    g = load()
    rd(g)
    per_capture(g)
    esp_speed()
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
