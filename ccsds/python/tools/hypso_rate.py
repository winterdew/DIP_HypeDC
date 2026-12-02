"""Compressed output rate of real HYPSO-1 raw (L1a) cubes with the golden-model CCSDS-123 encoder.
Usage: python hypso_rate.py <prev-folder> <l1a.nc> [--abs m] [--chunks N] [--frames-per-chunk F]
Splits the cube along-track into chunks of F frames (default 44 = 2 s at 22 fps), compresses each
independently, and reports bits/sample and the output rate at 22 fps per chunk.
"""
import sys, time
import numpy as np
import h5py

prev, path = sys.argv[1], sys.argv[2]
sys.path.insert(0, prev)
from ccsds123 import cpu, Params  # noqa: E402

abs_m = int(sys.argv[sys.argv.index("--abs") + 1]) if "--abs" in sys.argv else None
max_chunks = int(sys.argv[sys.argv.index("--chunks") + 1]) if "--chunks" in sys.argv else None
F = int(sys.argv[sys.argv.index("--frames-per-chunk") + 1]) if "--frames-per-chunk" in sys.argv else 44
FPS = 22
LIMIT_MBPS = 1.023   # measured TinyUSB throughput under load

cubes = []
with h5py.File(path, "r") as f:
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.ndim == 3 and obj.dtype.kind in "iu":
            cubes.append((name, obj.shape, obj.dtype))
    f.visititems(visit)
    print("3-D integer datasets:", cubes)
    name = max(cubes, key=lambda c: np.prod(c[1]))[0]
    raw = f[name][()]

# Expect (lines, samples, bands) = (Y, X, B); golden model wants (X, Y, B)
print(f"using {name}: shape {raw.shape} dtype {raw.dtype} min {raw.min()} max {raw.max()}")
arr = np.ascontiguousarray(np.transpose(raw, (1, 0, 2))).astype(np.uint16)
X, Y, B = arr.shape
D = max(2, int(arr.max()).bit_length())
print(f"cube X={X} Y={Y} B={B}, D={D} bits, abs_limit={abs_m}")

rows = []
total_bytes = total_samples = 0
starts = list(range(0, Y - F + 1, F))
if max_chunks:
    # spread the chunks over the whole capture
    idx = np.linspace(0, len(starts) - 1, max_chunks).round().astype(int)
    starts = [starts[i] for i in sorted(set(idx))]
for y0 in starts:
    chunk = arr[:, y0:y0 + F, :]
    t0 = time.perf_counter()
    blob = cpu.compress(chunk, Params(dynamic_range=D, abs_limit=abs_m))
    dt = time.perf_counter() - t0
    bps = 8 * len(blob) / chunk.size
    mbps = len(blob) / (F / FPS) / 1e6
    rows.append((y0, bps, mbps))
    total_bytes += len(blob)
    total_samples += chunk.size
    print(f"  frames {y0:4d}-{y0 + F - 1:4d}: {bps:.3f} bits/sample -> {mbps:.3f} MB/s at 22 fps"
          f"{'  OVER USB' if mbps > LIMIT_MBPS else ''}  ({dt:.0f} s)", flush=True)

bps_all = 8 * total_bytes / total_samples
mb_all = bps_all * X * B * FPS / 8 / 1e6
peak = max(r[2] for r in rows)
# output queue needed: integrate (rate - USB limit) over time, in bytes
q = qmax = 0.0
for _, _, mbps in rows:
    q = max(0.0, q + (mbps - LIMIT_MBPS) * 1e6 * F / FPS)
    qmax = max(qmax, q)
print(f"SUMMARY {path.split('/')[-1].split(chr(92))[-1]} abs={abs_m}: mean {bps_all:.3f} bits/sample = "
      f"{mb_all:.3f} MB/s at 22 fps (USB {LIMIT_MBPS} MB/s, {100 * mb_all / LIMIT_MBPS:.0f}% used); "
      f"worst 2 s chunk {peak:.3f} MB/s; output queue needed {qmax / 1e6:.2f} MB")
