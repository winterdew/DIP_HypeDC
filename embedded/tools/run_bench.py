"""Run the static benchmarks on the ESP32-S3 and verify every output byte against the laptop references.

    python run_bench.py --cubes <dir with doha.npy ...> --out results.csv --runs ccsds:doha:lossless:1 C:doha:abs8:1 ...
                        [--ny 128] [--seg 32] [--fps 22] [-P 3] [--port COM11] [--refs-only]

A run is  codec:cube:setting:paced
  codec   : ccsds | ccsds2 | ccsdsS<k>[R] (need embedded/ccsds firmware; 2 = two passes per pixel, S<k> = dual-core
            band split at band k, R = SD reader on core 1) | C | C2 | A2 | C3 | A3 | A3D1 | A3D0 (need embedded/custom_coder firmware)
            (A3D1 / A3D0: A3 on two cores, pass 1 on core 1 / core 0; A3S<k> / C3S<k>: band split at band k)
            (A3 / C3 produce the same bitstreams as A2 / C2 with the faster implementation)
  cube    : doha, palliserIslands, erie, santarem, finnmark (from --cubes) or moffett
  setting : lossless | absN | relN (rel only for ccsds)
  paced   : 1 = lines arrive at --fps, 0 = as fast as the SD card delivers
--ny N compresses only the first N lines (quick speed measurements).
The board must already run the firmware for the codecs requested (the script checks the boot banner).

References (CRC32 per 64 KB block of the full output stream):
  ccsds : ccsds/c/ccsds123.exe on each --seg-line chunk, outputs concatenated (independent images)
  C, C2, A2 : custom_coder/experiments/hsc_v2/hsc2.exe (--coder range | range2 | golomb --k-rule ccsds) with --reset seg --warm 1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np
import serial

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXE = ".exe" if os.name == "nt" else ""
CCSDS = os.path.join(ROOT, "ccsds", "c", "ccsds123" + EXE)
HSC2 = os.path.join(ROOT, "custom_coder", "experiments", "hsc_v2", "hsc2" + EXE)
BLOCK = 65536
FILE_NAMES = {"palliserIslands": "palliser"}
BANNER = {"ccsds": "CCSDS static bench", **{v: "HSC static bench" for v in ("C", "C2", "A2", "C3", "A3", "A3D1", "A3D0")}}


def banner_for(codec):
    if codec.startswith("ccsds"):
        return BANNER["ccsds"]
    return BANNER["A3"] if codec[:3] in ("A3S", "C3S") else BANNER[codec]


def derive_D(arr):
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


def parse_setting(s):
    if s == "lossless":
        return -1, -1
    m = re.fullmatch(r"(abs|rel)(\d+)", s)
    if not m:
        sys.exit(f"bad setting {s}")
    v = int(m.group(2))
    return (v, -1) if m.group(1) == "abs" else (-1, v)


def reference(codec, cube_path, setting, ny, seg, P, cache):
    if codec.startswith("ccsds"):
        codec = "ccsds"                                   # every CCSDS implementation has the same output
    key = f"{codec}|{os.path.abspath(cube_path)}|{setting}|{ny}|{seg}|{P}"
    if key in cache:
        return cache[key]
    arr = np.load(cube_path)
    if ny:
        arr = arr[:, :ny, :]
    nx, nyy, nz = arr.shape
    D, signed = derive_D(np.load(cube_path, mmap_mode="r"))       # D of the whole capture
    abs_l, rel_l = parse_setting(setting)
    stream = bytearray()
    with tempfile.TemporaryDirectory() as tmp:
        c, o = os.path.join(tmp, "c.npy"), os.path.join(tmp, "c.out")
        if codec == "ccsds":
            args = ["-D", str(D), "--signed", str(int(signed)), "-P", str(P)]
            args += ["--abs-err", str(abs_l)] if abs_l >= 0 else []
            args += ["--rel-err", str(rel_l)] if rel_l >= 0 else []
            for y0 in range(0, nyy, seg):
                np.save(c, arr[:, y0:y0 + seg, :])
                r = subprocess.run([CCSDS, "compress", c, o] + args, capture_output=True, text=True)
                if r.returncode:
                    sys.exit(r.stderr)
                stream += open(o, "rb").read()
        else:
            if rel_l >= 0:
                sys.exit("relative limits are only supported for ccsds")
            np.save(c, arr)
            args = ["-D", str(D), "--signed", str(int(signed)), "-P", str(P), "--reset", str(seg), "--warm", "1"]
            args += {"C": ["--coder", "range"], "C2": ["--coder", "range2"], "C3": ["--coder", "range2"],
                     "A2": ["--coder", "golomb", "--k-rule", "ccsds"], "A3": ["--coder", "golomb", "--k-rule", "ccsds"],
                     "A3D1": ["--coder", "golomb", "--k-rule", "ccsds"], "A3D0": ["--coder", "golomb", "--k-rule", "ccsds"]}[
                         "A3" if codec.startswith("A3S") else "C3" if codec.startswith("C3S") else codec]
            args += ["--abs-err", str(abs_l)] if abs_l >= 0 else []
            r = subprocess.run([HSC2, "compress", c, o] + args, capture_output=True, text=True)
            if r.returncode:
                sys.exit(r.stderr)
            stream += open(o, "rb").read()
    crcs = [zlib.crc32(bytes(stream[i:i + BLOCK])) for i in range(0, len(stream), BLOCK)]
    res = dict(bytes=len(stream), crcs=crcs, nx=nx, ny=nyy, nz=nz, D=D, signed=int(signed))
    cache[key] = res
    return res


class Board:
    def __init__(self, port):
        self.s = serial.Serial(port, 115200, timeout=0.5)
        self.s.dtr = False
        self.s.rts = False

    def reset(self):
        self.s.rts = True
        time.sleep(0.1)
        self.s.rts = False

    def read_until(self, token, seconds):
        out = b""
        end = time.time() + seconds
        while time.time() < end:
            out += self.s.read(65536)
            if token in out:
                break
        return out.decode("ascii", "replace")

    def command(self, cmd, seconds):
        self.s.reset_input_buffer()
        self.s.write((cmd + "\n").encode())
        return self.read_until(b"\nEND", seconds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM11")
    ap.add_argument("--cubes", required=True)
    ap.add_argument("--moffett", default=os.path.join(ROOT, "dataset", "moffett", "moffett_96.npy"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ny", type=int, default=0)
    ap.add_argument("--seg", type=int, default=32)
    ap.add_argument("--fps", type=int, default=22)
    ap.add_argument("-P", type=int, default=3)
    ap.add_argument("--refs-only", action="store_true")
    a = ap.parse_args()
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, "ref_cache.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}

    specs = [s.split(":") for s in a.runs]
    for codec, name, setting, paced in specs:
        path = a.moffett if name == "moffett" else os.path.join(a.cubes, f"{name}.npy")
        t = time.time()
        ref = reference(codec, path, setting, a.ny, a.seg, a.P, cache)
        json.dump(cache, open(cache_path, "w"))
        print(f"reference {codec} {name} {setting}: {ref['bytes']} bytes, {len(ref['crcs'])} blocks ({time.time() - t:.0f} s)", flush=True)
    if a.refs_only:
        return

    b = Board(a.port)
    b.reset()
    boot = b.read_until(b"READY", 15)
    m = re.search(r"CRCTEST ([0-9a-f]+)", boot)
    if not m or int(m.group(1), 16) != zlib.crc32(b"123456789"):
        sys.exit("board not ready or CRC32 not zlib-compatible:\n" + boot[-800:])
    banner = next((v for v in set(BANNER.values()) if v in boot), None)
    print(f"board firmware: {banner}")

    rows = []
    for codec, name, setting, paced in specs:
        if banner_for(codec) != banner:
            print(f"skipping {codec}: board runs '{banner}'")
            continue
        path = a.moffett if name == "moffett" else os.path.join(a.cubes, f"{name}.npy")
        ref = reference(codec, path, setting, a.ny, a.seg, a.P, cache)
        abs_l, rel_l = parse_setting(setting)
        fname = FILE_NAMES.get(name, name) + ".bip"
        args = f"{fname} {ref['nx']} {ref['ny']} {ref['nz']} {ref['D']} {ref['signed']} {a.seg} {paced} {abs_l} {rel_l} {a.P} {a.fps}"
        if codec.startswith("ccsds"):
            cmd = "run " + args + ("" if codec == "ccsds" else " " + codec[5:])
        else:
            cmd = f"run {codec} " + args
        print(f"\n=== {codec} {name} {setting} paced={paced}: {cmd}", flush=True)
        out = b.command(cmd, 3600)
        if "ERR" in out or "\nEND" not in out:
            print(out[-2000:])
            sys.exit("board run failed")
        summ = {}
        for line in out.splitlines():
            if line.startswith("SUM "):
                for kv in line[4:].split():
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        summ[k] = v
        crcs = [int(x, 16) for x in re.findall(r"^CRC \d+ ([0-9a-f]+)", out, re.M)]
        lines = [tuple(int(v) for v in l.split()[1:]) for l in out.splitlines() if l.startswith("LINE ")]
        ok_blocks = sum(1 for i, c in enumerate(crcs) if i < len(ref["crcs"]) and c == ref["crcs"][i])
        exact = int(summ["bytes"]) == ref["bytes"] and crcs == ref["crcs"]
        cyc = np.array([l[1] for l in lines], dtype=float)
        row = dict(codec=codec, cube=name, setting=setting, paced=paced, ny=ref["ny"], fps=a.fps, seg=a.seg, P=a.P,
                   bytes=summ["bytes"], bps=summ["bps"], ref_bytes=ref["bytes"], byte_exact="yes" if exact else "NO",
                   crc_blocks_ok=f"{ok_blocks}/{len(ref['crcs'])}",
                   cycles_per_sample=summ["cycles_per_sample"], compute_msps=summ["compute_msps"],
                   mean_line_ms=summ["mean_line_ms"], max_line_ms=summ["max_line_ms"],
                   p99_line_ms=round(float(np.percentile(cyc, 99)) / float(summ["cpu_mhz"]) / 1e3, 3),
                   line_budget_ms=summ["line_budget_ms"], late_lines=summ["late_lines"],
                   input_late_lines=summ["input_late_lines"], max_backlog=summ["max_backlog"],
                   wall_s=summ["wall_s"], sd_read_MBps=summ["sd_read_MBps"],
                   internal_free_before=summ["internal_free_before"], internal_min_free=summ["internal_min_free"],
                   codec_state_bytes=summ["codec_state_bytes"],
                   prof_predict=summ.get("prof_predict", ""), prof_quant_weights=summ.get("prof_quant_weights", ""),
                   prof_entropy=summ.get("prof_entropy", ""),
                   producer_core=summ.get("producer_core", ""), producer_work_cps=summ.get("producer_work_cps", ""),
                   consumer_work_cps=summ.get("consumer_work_cps", ""), effective_cps=summ.get("effective_cps", ""),
                   effective_msps=summ.get("effective_msps", ""), reader_cps=summ.get("reader_cps", ""),
                   compress_cps=summ.get("compress_cps", ""), consume_cps=summ.get("consume_cps", ""))
        rows.append(row)
        print("    " + "  ".join(f"{k}={v}" for k, v in row.items()
                                 if k in ("byte_exact", "crc_blocks_ok", "bps", "cycles_per_sample", "compute_msps",
                                          "late_lines", "max_backlog", "prof_predict", "prof_quant_weights",
                                          "prof_entropy", "producer_work_cps", "consumer_work_cps",
                                          "effective_cps", "effective_msps", "reader_cps", "compress_cps",
                                          "consume_cps") and v != ""), flush=True)
        open(os.path.join(out_dir, f"{codec}_{name}_{setting}_paced{paced}_ny{ref['ny']}.log"), "w").write(out)

    if rows:
        new = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"\nappended {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
