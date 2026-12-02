"""Write the capture files the firmware reads from the SD card.

    python npy_to_bip.py <cube folder> <SD card root> [--moffett dataset/moffett/moffett_96.npy]

Reads <cube folder>/{doha,palliserIslands,erie,santarem,finnmark}.npy (shape (X, Y, B) = (684, 956, 120), from
ccsds/python/tools/nc_to_npy.py) and writes <SD card root>/hsi/<name>.bip: raw little-endian 16-bit samples in
band-interleaved-by-pixel order (line, pixel, band), the order a push-broom sensor delivers.  The firmware is
built without long file names, so the names are 8.3: palliserIslands -> palliser.bip.  The Moffett crop is signed
and is written as int16.
"""
import argparse
import os

import numpy as np

CAPTURES = {"doha": "doha", "palliserIslands": "palliser", "erie": "erie", "santarem": "santarem",
            "finnmark": "finnmark"}


def write_bip(cube_path, out_path):
    arr = np.load(cube_path)                                       # (X, Y, B)
    dtype = "<i2" if arr.dtype.kind == "i" else "<u2"
    np.ascontiguousarray(arr.transpose(1, 0, 2)).astype(dtype).tofile(out_path)
    print(f"{cube_path} {arr.shape} -> {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cubes")
    ap.add_argument("sd_root")
    ap.add_argument("--moffett", default=None, help="also write moffett.bip from this .npy")
    a = ap.parse_args()
    out_dir = os.path.join(a.sd_root, "hsi")
    os.makedirs(out_dir, exist_ok=True)
    for name, short in CAPTURES.items():
        src = os.path.join(a.cubes, f"{name}.npy")
        if os.path.exists(src):
            write_bip(src, os.path.join(out_dir, f"{short}.bip"))
        else:
            print(f"skipping {name}: {src} not found")
    if a.moffett:
        write_bip(a.moffett, os.path.join(out_dir, "moffett.bip"))


if __name__ == "__main__":
    main()
