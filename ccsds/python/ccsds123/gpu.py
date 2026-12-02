"""GPU (CuPy) implementation of the CCSDS 123 encoder (B-1 lossless + B-2 near-lossless quantizer).

Lossless -- all samples are known, so the bands are independent:
  * local sums / central differences : one vectorised CuPy expression over the whole cube
  * weight adaptation + entropy coder: one CUDA thread per spectral band (sequential recurrence over pixels)
  * codeword offsets                 : prefix sum (cumsum) over the encoded order
  * bit packing                      : one CUDA thread per sample (atomicOr)

Near-lossless -- prediction uses reconstructed sample representatives, so band z at pixel t depends
on bands z-1..z-P at pixel t and on its own earlier pixels.  The (z, t) grid is processed as a
wavefront along the anti-diagonals k = z + t: one kernel launch per step, every band in parallel.
The entropy coder and packing then run exactly as in the lossless path.

Produces exactly the same bytes as ccsds123.cpu.compress.  Decoding is inherently sequential and is
done by ccsds123.cpu.decompress.
"""
from __future__ import annotations

import numpy as np

from . import common as C
from .common import Params
from .kernels import KERNELS

_MAX_C = 18          # 3 directional + 15 previous bands


def _param_vector(p: Params, nx: int, ny: int, nz: int) -> np.ndarray:
    return np.array([
        ny, nx, nz, p.D, p.smin, p.smax, p.smid, p.P, 1 if p.full else 0,
        p.omega, p.R, p.nu_min, p.nu_max, p.t_inc_log2, p.gamma0, p.gamma_star,
        p.K, p.u_max,
        1 if p.column else 0, 1 if p.abs_limit is not None else 0, 1 if p.rel_limit is not None else 0,
    ], dtype=np.int64)


def _limit_vector(p: Params, nz: int, which: str) -> np.ndarray:
    get = p.abs_at if which == "abs" else p.rel_at
    return np.array([get(z) or 0 for z in range(nz)], dtype=np.int64)


def _initial_weight_matrix(p: Params, nz: int) -> np.ndarray:
    w = np.zeros((nz, _MAX_C), dtype=np.int32)
    for z in range(nz):
        v = C.initial_weights(p, min(z, p.P))
        w[z, : len(v)] = v
    return w


def compress(arr: np.ndarray, params: Params | None = None, cp=None) -> bytes:
    """arr: (X, Y, B) integer array (numpy, or anything numpy can convert)."""
    if cp is None:
        import cupy as cp                                  # noqa: PLC0415
    arr = np.asarray(arr)
    s_host, p, (nx, ny, nz) = C.prepare(arr, params)
    n = nx * ny
    total = n * nz

    s = cp.asarray(s_host)                                 # (Y, X, Z) int32, contiguous
    vals = cp.zeros(total, dtype=cp.uint32)
    lens = cp.zeros(total, dtype=cp.uint8)
    prm = cp.asarray(_param_vector(p, nx, ny, nz))

    if not p.lossy:
        sig = C.local_sums(s, p.column, xp=cp)
        d = 4 * s - sig
        d[0, 0, :] = 0                                     # undefined at t = 0
        del sig
        k_predict = cp.RawKernel(KERNELS, "predict_encode")
        threads = 128
        k_predict(((nz + threads - 1) // threads,), (threads,), (s, d, vals, lens, prm))
        del d
    else:
        k_step = cp.RawKernel(KERNELS, "predict_quantize_step")
        k_entropy = cp.RawKernel(KERNELS, "entropy_codes")
        rep = cp.zeros(total, dtype=cp.int32)
        dcen = cp.zeros(total, dtype=cp.int32)
        delta = cp.zeros(total, dtype=cp.uint32)
        wgt = cp.asarray(_initial_weight_matrix(p, nz))
        abs_lim = cp.asarray(_limit_vector(p, nz, "abs"))
        rel_lim = cp.asarray(_limit_vector(p, nz, "rel"))
        threads = 128
        blocks = (nz + threads - 1) // threads
        for k in range(n + nz - 1):                        # wavefront: thread z works on pixel t = k - z
            k_step((blocks,), (threads,), (np.int64(k), s, rep, dcen, wgt, delta, abs_lim, rel_lim, prm))
        k_entropy((blocks,), (threads,), (delta, vals, lens, prm))
        del rep, dcen, delta, wgt

    # position of each codeword in the encoded order, then exclusive prefix sum
    rank = C.encode_rank(ny, nx, nz, p, xp=cp).ravel()
    lens64 = lens.astype(cp.int64)
    ordered = cp.empty_like(lens64)
    ordered[rank] = lens64
    ends = cp.cumsum(ordered)
    total_bits = int(ends[-1])
    offs = (ends - ordered)[rank]
    del ordered, ends, rank, lens64

    k_pack = cp.RawKernel(KERNELS, "pack_bits")
    out = cp.zeros((total_bits + 31) // 32 + 1, dtype=cp.uint32)
    nptr = cp.asarray(np.array([total], dtype=np.int64))
    threads = 256
    k_pack(((total + threads - 1) // threads,), (threads,), (vals, lens, offs, out, nptr))

    # 32-bit words hold the stream MSB first -> big-endian bytes
    be = out.view(cp.uint8).reshape(-1, 4)[:, ::-1].ravel()
    body = cp.asnumpy(be).tobytes()[: (total_bits + 7) // 8]
    return C.finish_stream(C.pack_header(p, nx, ny, nz), body, p.out_word)
