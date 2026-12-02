"""Export frames of a HYPSO-1 raw L1a capture (.nc) to a .npy cube of shape (X, Y, B) = (684, frames, 120).

    python nc_to_npy.py capture-l1a.nc out.npy [--start 0] [--frames 956]

Needs h5py.  The raw counts are the HDF5 dataset products/dn, stored as (lines, pixels, bands) uint16.
"""
import argparse

import h5py
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("nc")
ap.add_argument("out")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--frames", type=int, default=None)
a = ap.parse_args()

with h5py.File(a.nc, "r") as f:
    dn = f["products/dn"]
    end = dn.shape[0] if a.frames is None else min(dn.shape[0], a.start + a.frames)
    raw = dn[a.start:end]
cube = np.ascontiguousarray(np.transpose(raw, (1, 0, 2))).astype(np.uint16)
np.save(a.out, cube)
print(f"{a.nc}: frames {a.start}..{end - 1} -> {a.out} shape {cube.shape}, max {cube.max()}")
