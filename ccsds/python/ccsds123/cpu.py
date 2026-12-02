"""Single-threaded CPU implementation of CCSDS 123.0-B-1 (lossless) with the
near-lossless quantizer of CCSDS 123.0-B-2.

compress()   : numpy array (X, Y, B)  ->  bytes (header + body, CCSDS layout)
decompress() : bytes                  ->  numpy array (X, Y, B)
Lossless when no abs_limit / rel_limit is given (the stream is then also a valid B-1 stream).

Pure python/numpy, one thread.  The encoder exploits that in lossless mode the
whole image is known: local sums / differences are computed up-front with
vectorised numpy, leaving only the genuinely sequential part (weight
adaptation and the adaptive entropy coder) as a python loop per band.  The
decoder cannot do this and therefore works sample by sample.
"""
from __future__ import annotations

import numpy as np

from . import common as C
from .common import Params


# --------------------------------------------------------------------------
# Encoder
# --------------------------------------------------------------------------


def predict(s: np.ndarray, p: Params) -> np.ndarray:
    """Mapped prediction residuals delta, array (N, Z) (row t = y*NX + x)."""
    ny, nx, nz = s.shape
    n = nx * ny
    sig = C.local_sums(s, p.column)
    d = 4 * s - sig
    d[0, 0, :] = 0                                      # undefined at t = 0
    out = np.empty((n, nz), dtype=np.int64)
    for z in range(nz):
        out[:, z] = _predict_band(s, d, sig, z, p, nx, n)
    return out


def _predict_band(s, d, sig, z, p: Params, nx: int, n: int) -> list[int]:
    pz = min(z, p.P)                                    # P*_z (eq. 13)
    cols = []
    if p.full:
        cols.extend(C.directional_diffs(s[:, :, z], sig[:, :, z]))
    for i in range(1, pz + 1):
        cols.append(d[:, :, z - i])
    n_comp = len(cols)
    U = np.stack([c.reshape(-1) for c in cols], axis=1) if n_comp else None
    sb = s[:, :, z].reshape(-1).tolist()
    sigb = sig[:, :, z].reshape(-1).tolist()
    w = C.initial_weights(p, pz)
    out = [0] * n
    for t in range(n):
        sv = sb[t]
        if t == 0:
            prev = int(s[0, 0, z - 1]) if (p.P > 0 and z > 0) else None
            out[0] = C.map_residual(sv, C.first_sample_prediction(prev, p), p)
            continue
        if n_comp:
            u = U[t].tolist()
            dhat = sum(a * b for a, b in zip(w, u))
        else:                                           # reduced mode, z = 0
            dhat = 0
        st = C.scaled_prediction(dhat, sigb[t], p)
        out[t] = C.map_residual(sv, st, p)
        if n_comp:
            w = C.weight_update(w, u, 2 * sv - st, t, nx, p)
    return out


def predict_quantized(s: np.ndarray, p: Params):
    """Predictor + quantizer for near-lossless coding (B-2 4.7-4.11).

    Prediction uses the sample representatives of already-coded samples, which depend
    on the quantizer decisions, so nothing can be precomputed: strictly sample by sample
    (band by band; band z needs the central differences of bands z-1 .. z-P).
    Returns (mapped quantizer indices (N, Z), reconstruction (Y, X, Z))."""
    ny, nx, nz = s.shape
    n = nx * ny
    full, column = p.full, p.column
    deltas = np.empty((n, nz), dtype=np.int64)
    recon = np.empty((n, nz), dtype=np.int64)
    dstore = [None] * nz                                  # central local differences per band
    rstore = [None] * nz                                  # sample representatives per band
    for z in range(nz):
        pz = min(z, p.P)
        sb = s[:, :, z].reshape(-1).tolist()
        rb = [0] * n
        db = [0] * n
        w = C.initial_weights(p, pz)
        prev_d = [dstore[z - i] for i in range(1, pz + 1)]
        col = [0] * n
        for t in range(n):
            sv = sb[t]
            if t == 0:
                prev = rstore[z - 1][0] if (p.P > 0 and z > 0) else None
                st = C.first_sample_prediction(prev, p)
                shat = st >> 1
                col[0] = C.map_index(sv - shat, st, shat - p.smin, p.smax - shat)   # q(0) = residual
                rb[0] = sv
                continue
            y, x = divmod(t, nx)
            sigma = C.sigma_flat(rb, t, y, x, nx, column)
            u = C.directional_flat(rb, t, y, x, nx, sigma) if full else []
            u.extend(d[t] for d in prev_d)
            dhat = sum(a * b for a, b in zip(w, u)) if u else 0
            st = C.scaled_prediction(dhat, sigma, p)
            shat = st >> 1
            m = C.max_error(p, z, shat)
            q = C.quantize(sv - shat, m)
            lo, hi = C.quant_range(shat, m, p)
            col[t] = C.map_index(q, st, lo, hi)
            sp = C.bin_center(shat, q, m, p)
            rb[t] = sp
            db[t] = 4 * sp - sigma
            if u:
                w = C.weight_update(w, u, 2 * sp - st, t, nx, p)   # e = 2 s' - s~  (4.10.1)
        deltas[:, z] = col
        recon[:, z] = rb
        rstore[z], dstore[z] = rb, db
    return deltas, recon.reshape(ny, nx, nz)


def entropy_encode(deltas: np.ndarray, p: Params):
    """Sample-adaptive coder.  Returns (values, lengths), each (N, Z) int64."""
    n, nz = deltas.shape
    vals = np.empty((n, nz), dtype=np.int64)
    lens = np.empty((n, nz), dtype=np.int64)
    for z in range(nz):
        col = deltas[:, z].tolist()
        v = [0] * n
        l = [0] * n
        v[0], l[0] = col[0], p.D                        # first sample is uncoded (5.4.3.2.3.2)
        gam, acc = C.init_stats(p)
        for t in range(1, n):
            k = C.code_parameter(gam, acc, p)
            v[t], l[t] = C.make_codeword(col[t], k, p)
            gam, acc = C.update_stats(gam, acc, col[t], p)
        vals[:, z] = v
        lens[:, z] = l
    return vals, lens


def compress(arr: np.ndarray, params: Params | None = None, return_recon: bool = False):
    """Compress; with return_recon=True also return what the decoder will output (X, Y, Z)."""
    s, p, (nx, ny, nz) = C.prepare(arr, params)
    if p.lossy:
        deltas, recon = predict_quantized(s, p)
    else:
        deltas, recon = predict(s, p), s
    if deltas.max() >= (1 << p.D) or deltas.min() < 0:
        raise AssertionError("mapped residual out of D-bit range (bug)")
    vals, lens = entropy_encode(deltas, p)
    rank = C.encode_rank(ny, nx, nz, p).ravel()
    ov = np.empty(rank.size, dtype=np.int64)
    ol = np.empty(rank.size, dtype=np.int64)
    ov[rank] = vals.ravel()
    ol[rank] = lens.ravel()
    body = C.pack_bits(ov, ol)
    blob = C.finish_stream(C.pack_header(p, nx, ny, nz), body, p.out_word)
    if return_recon:
        return blob, np.ascontiguousarray(np.asarray(recon).transpose(1, 0, 2))
    return blob


# --------------------------------------------------------------------------
# Decoder
# --------------------------------------------------------------------------


class _BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.nbits = 8 * len(data)

    def read(self, n: int) -> int:
        if n == 0:
            return 0
        end = self.pos + n
        if end > self.nbits:
            raise ValueError("compressed stream is truncated")
        b0, b1 = self.pos >> 3, (end + 7) >> 3
        v = int.from_bytes(self.data[b0:b1], "big")
        v = (v >> (8 * b1 - end)) & ((1 << n) - 1)
        self.pos = end
        return v


def _encoding_order(nx, ny, nz, p: Params):
    if p.order == "BSQ":
        for z in range(nz):
            for y in range(ny):
                for x in range(nx):
                    yield y, x, z
    else:
        m = p.M
        for y in range(ny):
            for i0 in range(0, nz, m):
                for x in range(nx):
                    for z in range(i0, min(i0 + m, nz)):
                        yield y, x, z


def decompress(data: bytes) -> np.ndarray:
    """Decode a stream.  Lossless streams give back the input exactly; near-lossless
    streams give the sample representatives (every sample within its error limit)."""
    p, nx, ny, nz, hlen = C.unpack_header(bytes(data))
    rd = _BitReader(bytes(data[hlen:]))
    n = nx * ny
    rep = [[0] * n for _ in range(nz)]                    # sample representatives per band
    dc = [[0] * n for _ in range(nz)]                     # central local differences per band
    weights = [None] * nz
    stats = [None] * nz
    full, column, D, u_max = p.full, p.column, p.D, p.u_max

    for y, x, z in _encoding_order(nx, ny, nz, p):
        t = y * nx + x
        pz = min(z, p.P)
        rb = rep[z]
        if t == 0:
            prev = rep[z - 1][0] if (p.P > 0 and z > 0) else None
            st = C.first_sample_prediction(prev, p)
            mapped = rd.read(D)
            weights[z] = C.initial_weights(p, pz)
            stats[z] = C.init_stats(p)
            shat = st >> 1
            sv = shat + C.unmap_index(mapped, st, shat - p.smin, p.smax - shat)
            if not p.smin <= sv <= p.smax:
                raise ValueError("corrupt stream: sample out of range")
            rb[0] = sv
            continue

        sigma = C.sigma_flat(rb, t, y, x, nx, column)
        u = C.directional_flat(rb, t, y, x, nx, sigma) if full else []
        u.extend(dc[z - i][t] for i in range(1, pz + 1))
        w = weights[z]
        dhat = sum(a * b for a, b in zip(w, u)) if u else 0
        st = C.scaled_prediction(dhat, sigma, p)

        gam, acc = stats[z]
        k = C.code_parameter(gam, acc, p)
        q = 0
        while q < u_max and rd.read(1) == 0:
            q += 1
        mapped = ((q << k) | rd.read(k)) if q < u_max else rd.read(D)
        stats[z] = C.update_stats(gam, acc, mapped, p)

        shat = st >> 1
        m = C.max_error(p, z, shat)
        lo, hi = C.quant_range(shat, m, p)
        qi = C.unmap_index(mapped, st, lo, hi)
        if m == 0 and not p.smin <= shat + qi <= p.smax:
            raise ValueError("corrupt stream: sample out of range")
        sp = C.bin_center(shat, qi, m, p)
        rb[t] = sp
        dc[z][t] = 4 * sp - sigma
        if u:
            weights[z] = C.weight_update(w, u, 2 * sp - st, t, nx, p)

    out = np.array(rep, dtype=np.int32).reshape(nz, ny, nx).transpose(2, 1, 0)
    out = np.ascontiguousarray(out)
    if p.signed:
        dt = np.int8 if D <= 8 else np.int16
    else:
        dt = np.uint8 if D <= 8 else np.uint16
    return out.astype(dt)
