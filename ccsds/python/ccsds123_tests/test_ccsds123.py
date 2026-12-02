"""Tests for the CCSDS 123.0-B-1 implementation.

Run from the project folder:   python -m unittest ccsds123_tests.test_ccsds123 -v
"""
from __future__ import annotations

import math
import unittest
from dataclasses import replace
from fractions import Fraction

import numpy as np

from ccsds123 import Params, compress, cpu, decompress
from ccsds123 import common as C
from ccsds123 import gpu
from ccsds123_tests import fake_cupy


def synthetic(nx, ny, nz, bits=12, noise=3.0, seed=0, signed=False):
    """Smooth spectra x smooth spatial field + noise (hyperspectral-ish)."""
    rng = np.random.default_rng(seed)
    spec = np.cumsum(rng.normal(0, 0.15, nz)) + 1.0
    field = np.cumsum(np.cumsum(rng.normal(0, 0.1, (nx, ny)), 0), 1)
    base = (spec[None, None, :] * (2 + np.tanh(field))[:, :, None])
    base = (base - base.min()) / (np.ptp(base) + 1e-9)
    top = (1 << bits) - 1
    a = np.rint(base * top * 0.8 + 0.1 * top + rng.normal(0, noise, base.shape))
    a = np.clip(a, 0, top).astype(np.int64)
    if signed:
        a = a - (1 << (bits - 1))
    return a.astype(np.int16 if signed else np.uint16)


# ----------------------------------------------------------------------------
# A literal, slow transcription of section 4 of the standard, written
# independently of the optimised code (exact Fractions, dict-style lookups).
# ----------------------------------------------------------------------------
def reference_deltas(arr_xyz, p: Params):
    a = np.asarray(arr_xyz).transpose(1, 0, 2)          # (Y, X, Z)
    ny, nx, nz = a.shape
    S = lambda z, y, x: int(a[y, x, z])
    D, om = p.D, p.omega
    smin, smax, smid = p.smin, p.smax, p.smid

    def sigma(z, y, x):
        if p.column:
            return 4 * S(z, y - 1, x) if y > 0 else 4 * S(z, y, x - 1)
        if y > 0 and 0 < x < nx - 1:
            return S(z, y, x - 1) + S(z, y - 1, x - 1) + S(z, y - 1, x) + S(z, y - 1, x + 1)
        if y == 0:
            return 4 * S(z, y, x - 1)
        if x == 0:
            return 2 * (S(z, y - 1, x) + S(z, y - 1, x + 1))
        return S(z, y, x - 1) + S(z, y - 1, x - 1) + 2 * S(z, y - 1, x)

    def d(z, y, x):
        return 4 * S(z, y, x) - sigma(z, y, x)

    def dN(z, y, x):
        return 4 * S(z, y - 1, x) - sigma(z, y, x) if y > 0 else 0

    def dW(z, y, x):
        if y == 0:
            return 0
        return (4 * S(z, y, x - 1) if x > 0 else 4 * S(z, y - 1, x)) - sigma(z, y, x)

    def dNW(z, y, x):
        if y == 0:
            return 0
        return (4 * S(z, y - 1, x - 1) if x > 0 else 4 * S(z, y - 1, x)) - sigma(z, y, x)

    def clip(v, lo, hi):
        return max(lo, min(hi, v))

    out = np.zeros((nx * ny, nz), dtype=np.int64)
    for z in range(nz):
        pz = min(z, p.P)
        w = []
        if p.full:
            w += [0, 0, 0]
        w1 = (7 * 2 ** om) // 8
        ws = [w1]
        for _ in range(2, pz + 1):
            ws.append(ws[-1] // 8)
        w += ws[:pz]
        for t in range(nx * ny):
            y, x = divmod(t, nx)
            if t == 0:
                st = 2 * S(z - 1, 0, 0) if (p.P > 0 and z > 0) else 2 * smid
            else:
                U = []
                if p.full:
                    U += [dN(z, y, x), dW(z, y, x), dNW(z, y, x)]
                U += [d(z - i, y, x) for i in range(1, pz + 1)]
                dhat = sum(wi * ui for wi, ui in zip(w, U))
                m = 2 ** p.R
                arg = dhat + 2 ** om * (sigma(z, y, x) - 4 * smid)
                arg = (arg + m // 2) % m - m // 2                     # mod*_R
                st = clip(arg // 2 ** (om + 1) + 2 * smid + 1, 2 * smin, 2 * smax + 1)
            shat = st // 2
            delta = S(z, y, x) - shat
            theta = min(shat - smin, smax - shat)
            if abs(delta) > theta:
                mapped = abs(delta) + theta
            elif 0 <= (-1) ** st * delta <= theta:
                mapped = 2 * abs(delta)
            else:
                mapped = 2 * abs(delta) - 1
            out[t, z] = mapped
            if t > 0 and w:
                e = 2 * S(z, y, x) - st
                sg = 1 if e >= 0 else -1
                rho = clip(p.nu_min + math.floor(Fraction(t - nx, p.t_inc)), p.nu_min, p.nu_max) + D - om
                for j in range(len(w)):
                    inc = math.floor(Fraction(1, 2) * (sg * Fraction(U[j]) * Fraction(2) ** (-rho) + 1))
                    w[j] = clip(w[j] + inc, -2 ** (om + 2), 2 ** (om + 2) - 1)
    return out


SHAPES = [(5, 4, 3), (1, 6, 4), (7, 1, 5), (1, 1, 6), (2, 3, 4), (9, 8, 7), (3, 2, 1), (4, 4, 20)]

CONFIGS = [
    dict(),
    dict(mode="reduced"),
    dict(local_sum="column"),
    dict(mode="reduced", local_sum="column", P=1),
    dict(P=0),
    dict(P=1),
    dict(P=15),
    dict(omega=4),
    dict(omega=19),
    dict(omega=19, dynamic_range=16),
    dict(nu_min=-6, nu_max=9),
    dict(nu_min=9, nu_max=9, t_inc_log2=4),
    dict(t_inc_log2=11),
    dict(gamma0=8, gamma_star=9),
    dict(gamma0=1, gamma_star=4),
    dict(K=0),
    dict(u_max=8),
    dict(u_max=32),
    dict(order="BSQ"),
    dict(order="BI", M=2),
    dict(order="BI", M=1),
    dict(out_word=8),
    dict(out_word=3, order="BSQ"),
]


class TestBuildingBlocks(unittest.TestCase):
    def test_residual_mapping_is_a_bijection(self):
        for signed in (False, True):
            for D in (2, 3, 4, 5):
                p = Params(dynamic_range=D, signed=signed)
                for st in range(2 * p.smin, 2 * p.smax + 2):
                    seen = set()
                    for sv in range(p.smin, p.smax + 1):
                        m = C.map_residual(sv, st, p)
                        self.assertTrue(0 <= m < (1 << D), (D, signed, st, sv, m))
                        self.assertEqual(C.unmap_residual(m, st, p), sv, (D, signed, st, sv, m))
                        seen.add(m)
                    self.assertEqual(len(seen), 1 << D)       # onto 0..2^D-1

    def test_initial_k_equals_K(self):                         # NOTE under eq. 41
        for D in (4, 8, 16):
            for K in range(0, D - 1):
                for g0 in (1, 3, 8):
                    p = Params(dynamic_range=D, signed=False, K=K, gamma0=g0, gamma_star=9)
                    self.assertEqual(C.code_parameter(*C.init_stats(p), p), K)

    def test_header_roundtrip(self):
        p = Params(dynamic_range=16, signed=True, P=7, mode="reduced", local_sum="column",
                   omega=19, nu_min=-6, nu_max=9, t_inc_log2=11, gamma0=8, gamma_star=9,
                   K=14, u_max=32, order="BI", M=5, out_word=8, user_data=77)
        p = p.resolve(65536, 3, 9)
        blob = C.pack_header(p, 65536, 3, 9)
        self.assertEqual(len(blob), 19)
        q, nx, ny, nz, hl = C.unpack_header(blob)
        self.assertEqual((nx, ny, nz, hl), (65536, 3, 9, 19))
        self.assertEqual(q, replace(p, local_sum="column"))

    def test_weight_update_matches_exact_formula(self):
        rng = np.random.default_rng(1)
        p = Params(dynamic_range=12, signed=False, omega=10).resolve(8, 8, 4)
        for _ in range(200):
            w = [int(v) for v in rng.integers(-2000, 2000, 5)]
            u = [int(v) for v in rng.integers(-30000, 30000, 5)]
            e = int(rng.integers(-50, 50))
            t = int(rng.integers(1, 5000))
            got = C.weight_update(w, u, e, t, 8, p)
            rho = min(max(p.nu_min + math.floor(Fraction(t - 8, p.t_inc)), p.nu_min), p.nu_max) + p.D - p.omega
            sg = 1 if e >= 0 else -1
            exp = [min(max(wi + math.floor(Fraction(1, 2) * (sg * Fraction(ui) * Fraction(2) ** (-rho) + 1)),
                           -2 ** (p.omega + 2)), 2 ** (p.omega + 2) - 1) for wi, ui in zip(w, u)]
            self.assertEqual(got, exp)


class TestPredictorAgainstLiteralSpec(unittest.TestCase):
    def test_deltas_match_literal_transcription(self):
        for shape in [(5, 4, 3), (2, 3, 4), (1, 4, 3), (6, 1, 3), (9, 6, 5)]:
            arr = synthetic(*shape, bits=12, noise=40, seed=sum(shape))
            for cfg in (dict(), dict(mode="reduced"), dict(local_sum="column"),
                        dict(P=0), dict(omega=6, nu_min=-3, nu_max=2, t_inc_log2=4)):
                s, p, _ = C.prepare(arr, Params(**cfg))
                got = cpu.predict(s, p)
                ref = reference_deltas(arr, p)
                np.testing.assert_array_equal(got, ref, err_msg=f"{shape} {cfg}")


class TestRoundTrip(unittest.TestCase):
    def check(self, arr, **cfg):
        blob = compress(arr, Params(**cfg))
        back = decompress(blob)
        np.testing.assert_array_equal(back, arr, err_msg=f"{arr.shape} {cfg}")
        return blob

    def test_configs_and_shapes(self):
        for shape in SHAPES:
            arr = synthetic(*shape, bits=12, noise=30, seed=shape[0] * 7 + shape[2])
            for cfg in CONFIGS:
                if cfg.get("order") == "BI" and cfg.get("M", 1) > shape[2]:
                    continue
                self.check(arr, **cfg)

    def test_full_range_noise_exercises_escape_codes(self):
        rng = np.random.default_rng(5)
        arr = rng.integers(0, 65536, (6, 5, 4)).astype(np.uint16)
        for cfg in (dict(), dict(u_max=8), dict(dynamic_range=16, P=2, mode="reduced")):
            self.check(arr, **cfg)

    def test_extremes(self):
        arr = np.zeros((5, 4, 3), np.uint16)
        arr[::2] = 65535
        arr[:, :, 1] = 65535 - arr[:, :, 1]
        self.check(arr)
        self.check(np.zeros((4, 4, 4), np.uint8))
        self.check(np.full((4, 4, 4), 255, np.uint8))
        self.check(np.full((4, 4, 4), 2**16 - 1, np.uint16), dynamic_range=16)

    def test_signed(self):
        arr = synthetic(6, 5, 4, bits=14, noise=50, seed=3, signed=True)
        self.check(arr)
        self.check(arr, order="BSQ", mode="reduced")
        rng = np.random.default_rng(2)
        self.check(rng.integers(-32768, 32768, (5, 5, 3)).astype(np.int16))
        self.check(rng.integers(-2, 2, (5, 5, 3)).astype(np.int8), dynamic_range=2)

    def test_small_dynamic_ranges(self):
        rng = np.random.default_rng(9)
        for D in (2, 3, 4, 8):
            arr = rng.integers(0, 1 << D, (5, 4, 3)).astype(np.uint8)
            self.check(arr, dynamic_range=D)

    def test_order_does_not_change_size_of_sample_adaptive_stream(self):   # 5.1
        arr = synthetic(7, 6, 5, seed=11)
        sizes = {len(compress(arr, Params(order=o, M=m))) for o, m in
                 [("BSQ", None), ("BI", 1), ("BI", 2), ("BI", None)]}
        self.assertEqual(len(sizes), 1)

    def test_compresses_smooth_data(self):
        arr = synthetic(24, 20, 16, bits=12, noise=2, seed=4)
        blob = compress(arr)
        bps = 8 * len(blob) / arr.size
        self.assertLess(bps, 8.0)                      # 12-bit source, smooth -> well below
        self.assertTrue((decompress(blob) == arr).all())

    def test_truncated_stream_is_rejected(self):
        blob = compress(synthetic(6, 5, 4))
        with self.assertRaises(Exception):
            decompress(blob[:-30])


@unittest.skipUnless(fake_cupy.have_compiler(), "g++ not available")
class TestGpuPathEmulated(unittest.TestCase):
    """Same CUDA source, compiled as C++ and run thread-by-thread (no GPU needed)."""

    def test_gpu_bytes_equal_cpu_bytes(self):
        cases = 0
        for shape in [(5, 4, 3), (1, 6, 4), (7, 1, 5), (1, 1, 6), (9, 8, 7), (4, 4, 20)]:
            arr = synthetic(*shape, bits=12, noise=30, seed=shape[0] + 3 * shape[2])
            for cfg in CONFIGS + [dict(dynamic_range=16, omega=19)]:
                if cfg.get("order") == "BI" and cfg.get("M", 1) > shape[2]:
                    continue
                p = Params(**cfg)
                self.assertEqual(gpu.compress(arr, p, cp=fake_cupy.cp), compress(arr, p),
                                 msg=f"{shape} {cfg}")
                cases += 1
        self.assertGreater(cases, 100)

    def test_gpu_bytes_equal_cpu_bytes_noise_and_signed(self):
        rng = np.random.default_rng(8)
        for arr in (rng.integers(0, 65536, (6, 5, 4)).astype(np.uint16),
                    synthetic(6, 5, 4, bits=14, noise=50, seed=3, signed=True),
                    np.zeros((4, 4, 4), np.uint8)):
            for cfg in (dict(), dict(u_max=8), dict(mode="reduced", order="BSQ")):
                p = Params(**cfg)
                self.assertEqual(gpu.compress(arr, p, cp=fake_cupy.cp), compress(arr, p))

    def test_gpu_stream_decodes(self):
        arr = synthetic(8, 7, 6, seed=21)
        np.testing.assert_array_equal(decompress(gpu.compress(arr, cp=fake_cupy.cp)), arr)


# ----------------------------------------------------------------------------
# Near-lossless (CCSDS 123.0-B-2): literal transcription of 4.7 - 4.11
# ----------------------------------------------------------------------------
def reference_quantized(arr_xyz, p: Params):
    """Slow, literal implementation of the B-2 predictor with quantizer.  Written independently of
    ccsds123.common: uses the high-resolution predicted sample (eq. 37), exact Fractions for the
    weight update and mod*_R, and explicit sgn / floor definitions.  Returns (mapped indices (N, Z),
    sample representatives (Y, X, Z))."""
    a = np.asarray(arr_xyz).transpose(1, 0, 2)
    ny, nx, nz = a.shape
    D, om = p.D, p.omega
    smin, smax, smid = p.smin, p.smax, p.smid
    rep = [[[0] * nz for _ in range(nx)] for _ in range(ny)]          # s''[y][x][z]
    dif = [[[0] * nz for _ in range(nx)] for _ in range(ny)]          # central local differences

    def sigma(z, y, x):
        r = lambda yy, xx: rep[yy][xx][z]
        if p.column:
            return 4 * r(y - 1, x) if y > 0 else 4 * r(y, x - 1)
        if y > 0 and 0 < x < nx - 1:
            return r(y, x - 1) + r(y - 1, x - 1) + r(y - 1, x) + r(y - 1, x + 1)
        if y == 0:
            return 4 * r(y, x - 1)
        if x == 0:
            return 2 * (r(y - 1, x) + r(y - 1, x + 1))
        return r(y, x - 1) + r(y - 1, x - 1) + 2 * r(y - 1, x)

    def sgn(v):
        return (v > 0) - (v < 0)

    def clip(v, lo, hi):
        return max(lo, min(hi, v))

    mapped = np.zeros((nx * ny, nz), dtype=np.int64)
    for z in range(nz):
        pz = min(z, p.P)
        w = ([0, 0, 0] if p.full else [])
        ws = [(7 * 2 ** om) // 8]
        for _ in range(2, pz + 1):
            ws.append(ws[-1] // 8)
        w += ws[:pz]
        for t in range(nx * ny):
            y, x = divmod(t, nx)
            s = int(a[y, x, z])
            if t == 0:
                st = 2 * rep[0][0][z - 1] if (p.P > 0 and z > 0) else 2 * smid
                shat = st // 2
                m = 0
                q = s - shat                                           # q(0) = Delta(0)
                theta = min(shat - smin, smax - shat)
                sprime = s
                sig = U = None
            else:
                sig = sigma(z, y, x)
                U = []
                if p.full:
                    if y > 0:
                        up = rep[y - 1][x][z]
                        left = rep[y][x - 1][z] if x > 0 else up
                        upl = rep[y - 1][x - 1][z] if x > 0 else up
                        U += [4 * up - sig, 4 * left - sig, 4 * upl - sig]
                    else:
                        U += [0, 0, 0]
                U += [dif[y][x][z - i] for i in range(1, pz + 1)]
                dhat = sum(wi * ui for wi, ui in zip(w, U))
                mod = 2 ** p.R
                arg = (dhat + 2 ** om * (sig - 4 * smid) + mod // 2) % mod - mod // 2    # mod*_R
                hr = clip(arg + 2 ** (om + 2) * smid + 2 ** (om + 1),                    # eq. 37 (high resolution)
                          2 ** (om + 2) * smin, 2 ** (om + 2) * smax + 2 ** (om + 1))
                st = hr // 2 ** (om + 1)                                                 # eq. 38 (double resolution)
                shat = st // 2                                                           # eq. 39
                aa, rr = p.abs_at(z), p.rel_at(z)
                if aa is None and rr is None:
                    m = 0
                elif rr is None:
                    m = aa
                else:
                    mrel = math.floor(Fraction(rr * abs(shat), 2 ** D))
                    m = mrel if aa is None else min(aa, mrel)
                delta = s - shat
                q = sgn(delta) * math.floor(Fraction(abs(delta) + m, 2 * m + 1))         # eq. 43
                theta = min(math.floor(Fraction(shat - smin + m, 2 * m + 1)),
                            math.floor(Fraction(smax - shat + m, 2 * m + 1)))            # eq. 56
                sprime = clip(shat + q * (2 * m + 1), smin, smax)                        # eq. 48 (clipped bin centre)
            if abs(q) > theta:                                                           # eq. 54
                mp = abs(q) + theta
            elif 0 <= (-1) ** st * q <= theta:
                mp = 2 * abs(q)
            else:
                mp = 2 * abs(q) - 1
            mapped[t, z] = mp
            rep[y][x][z] = sprime                                                        # phi = psi = 0: s'' = s'
            if t > 0:
                dif[y][x][z] = 4 * sprime - sig
                if w:
                    e = 2 * sprime - st                                                  # eq. 50 (double-resolution error)
                    sg = 1 if e >= 0 else -1
                    rho = clip(p.nu_min + math.floor(Fraction(t - nx, p.t_inc)), p.nu_min, p.nu_max) + D - om
                    for j in range(len(w)):
                        inc = math.floor(Fraction(1, 2) * (sg * Fraction(U[j]) * Fraction(2) ** (-rho) + 1))
                        w[j] = clip(w[j] + inc, -2 ** (om + 2), 2 ** (om + 2) - 1)
    return mapped, np.array(rep, dtype=np.int64)


NL_CONFIGS = [
    dict(abs_limit=0), dict(abs_limit=1), dict(abs_limit=3), dict(abs_limit=40),
    dict(rel_limit=1), dict(rel_limit=64), dict(rel_limit=2000),
    dict(abs_limit=5, rel_limit=300), dict(abs_limit=2, mode="reduced"),
    dict(abs_limit=2, local_sum="column"), dict(abs_limit=2, P=0), dict(abs_limit=2, P=15),
    dict(abs_limit=4, omega=7, nu_min=-3, nu_max=4, t_inc_log2=4),
    dict(abs_limit=4, order="BSQ"), dict(abs_limit=4, order="BI", M=2),
    dict(abs_limit=4, gamma0=3, gamma_star=11, K=1, u_max=8),
    dict(abs_limit=(0, 1, 2, 3, 4, 5, 6)),
]


class TestNearLossless(unittest.TestCase):
    def test_predictor_matches_literal_spec(self):
        for shape in [(5, 4, 3), (2, 3, 4), (6, 5, 7), (3, 7, 2)]:
            arr = synthetic(*shape, bits=12, noise=60, seed=sum(shape))
            for cfg in NL_CONFIGS:
                if isinstance(cfg.get("abs_limit"), tuple) and len(cfg["abs_limit"]) != shape[2]:
                    continue
                if cfg.get("order") == "BI" and cfg.get("M", 1) > shape[2]:
                    continue
                s, p, _ = C.prepare(arr, Params(**cfg))
                got, rec = cpu.predict_quantized(s, p)
                ref, ref_rec = reference_quantized(arr, p)
                np.testing.assert_array_equal(got, ref, err_msg=f"{shape} {cfg}")
                np.testing.assert_array_equal(rec, ref_rec, err_msg=f"{shape} {cfg} (representatives)")

    def test_zero_limit_is_lossless_stream_body(self):
        arr = synthetic(9, 8, 5, seed=2)
        plain = compress(arr)
        zero = compress(arr, Params(abs_limit=0))
        hl_plain, hl_zero = C.unpack_header(plain)[4], C.unpack_header(zero)[4]
        self.assertEqual(hl_zero - hl_plain, 3)                    # update-period byte + abs block + value
        self.assertEqual(plain[hl_plain:], zero[hl_zero:])
        np.testing.assert_array_equal(decompress(zero), arr)

    def test_roundtrip_decoder_equals_encoder_reconstruction_and_error_bound(self):
        for shape in [(7, 6, 5), (1, 6, 4), (6, 1, 3), (2, 2, 6), (9, 8, 7)]:
            arr = synthetic(*shape, bits=12, noise=40, seed=shape[0] + 11 * shape[2])
            for cfg in NL_CONFIGS:
                if isinstance(cfg.get("abs_limit"), tuple) and len(cfg["abs_limit"]) != shape[2]:
                    continue
                if cfg.get("order") == "BI" and cfg.get("M", 1) > shape[2]:
                    continue
                blob, rec = cpu.compress(arr, Params(**cfg), return_recon=True)
                dec = decompress(blob)
                np.testing.assert_array_equal(dec, rec, err_msg=f"{shape} {cfg}")
                p = C.unpack_header(blob)[0]
                err = np.abs(dec.astype(np.int64) - arr.astype(np.int64))
                for z in range(shape[2]):
                    a, r = p.abs_at(z), p.rel_at(z)
                    if a is not None and r is None:
                        self.assertLessEqual(int(err[:, :, z].max()), a, msg=f"{shape} {cfg} band {z}")
                if p.rel_limit is not None:                       # error <= m <= r*|s^|/2^D <= r * smax / 2^D
                    bound = max(p.rel_at(z) for z in range(shape[2])) * p.smax >> p.D
                    self.assertLessEqual(int(err.max()), max(bound, p.abs_limit if isinstance(p.abs_limit, int) else 0))

    def test_larger_limit_gives_smaller_stream(self):
        arr = synthetic(24, 20, 8, bits=12, noise=15, seed=3)
        sizes = [len(compress(arr, Params(abs_limit=m))) for m in (0, 1, 2, 4, 8, 16)]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        self.assertLess(sizes[-1], 0.6 * sizes[0])

    def test_signed_near_lossless(self):
        arr = synthetic(7, 6, 4, bits=14, noise=50, seed=9, signed=True)
        for cfg in (dict(abs_limit=3), dict(rel_limit=500), dict(abs_limit=2, order="BSQ")):
            blob, rec = cpu.compress(arr, Params(**cfg), return_recon=True)
            dec = decompress(blob)
            np.testing.assert_array_equal(dec, rec)
            if "abs_limit" in cfg:
                self.assertLessEqual(int(np.abs(dec.astype(int) - arr.astype(int)).max()), cfg["abs_limit"])

    def test_invalid_limits_rejected(self):
        arr = synthetic(5, 4, 3, bits=8, seed=1).astype(np.uint8)
        with self.assertRaises(ValueError):
            compress(arr, Params(abs_limit=1 << 20))                # does not fit DA <= D-1
        with self.assertRaises(ValueError):
            compress(arr, Params(abs_limit=(1, 2)))                 # wrong number of band values
        with self.assertRaises(ValueError):
            compress(arr, Params(abs_limit=-1))

    def test_header_roundtrip_with_limits(self):
        p = Params(dynamic_range=14, signed=False, abs_limit=(3, 1, 4, 1), rel_limit=77, order="BI", M=2).resolve(5, 4, 4)
        q, nx, ny, nz, hl = C.unpack_header(C.pack_header(p, 5, 4, 4) + b"\x00" * 10)
        self.assertEqual((nx, ny, nz), (5, 4, 4))
        self.assertEqual((q.abs_limit, q.rel_limit), ((3, 1, 4, 1), 77))
        self.assertEqual(hl, len(C.pack_header(p, 5, 4, 4)))


@unittest.skipUnless(fake_cupy.have_compiler(), "g++ not available")
class TestGpuNearLosslessEmulated(unittest.TestCase):
    def test_gpu_bytes_equal_cpu_bytes(self):
        cases = 0
        for shape in [(5, 4, 3), (1, 6, 4), (7, 1, 5), (9, 8, 7), (4, 4, 20)]:
            arr = synthetic(*shape, bits=12, noise=40, seed=shape[0] + 5 * shape[2])
            for cfg in NL_CONFIGS:
                if isinstance(cfg.get("abs_limit"), tuple) and len(cfg["abs_limit"]) != shape[2]:
                    continue
                if cfg.get("order") == "BI" and cfg.get("M", 1) > shape[2]:
                    continue
                p = Params(**cfg)
                self.assertEqual(gpu.compress(arr, p, cp=fake_cupy.cp), compress(arr, p), msg=f"{shape} {cfg}")
                cases += 1
        self.assertGreater(cases, 60)

    def test_gpu_signed_and_noise(self):
        rng = np.random.default_rng(4)
        for arr in (synthetic(6, 5, 4, bits=14, noise=50, seed=3, signed=True),
                    rng.integers(0, 65536, (6, 5, 4)).astype(np.uint16)):
            for cfg in (dict(abs_limit=3), dict(rel_limit=800), dict(abs_limit=1, order="BSQ", mode="reduced")):
                p = Params(**cfg)
                self.assertEqual(gpu.compress(arr, p, cp=fake_cupy.cp), compress(arr, p))


class TestMetrics(unittest.TestCase):
    def test_metrics_basic(self):
        from ccsds123 import metrics
        a = synthetic(6, 5, 4, seed=1).astype(np.int64)
        self.assertEqual(metrics.max_abs_error(a, a), 0)
        self.assertTrue(np.isinf(metrics.psnr_per_band(a, a, 4095.0)).all())
        mean0, max0 = metrics.sam_degrees(a, a)
        self.assertAlmostEqual(mean0, 0.0, places=4)
        self.assertAlmostEqual(max0, 0.0, places=4)
        b = a.copy()
        b[0, 0, 0] += 3
        self.assertEqual(metrics.max_abs_error(a, b), 3)
        psnr = metrics.psnr_per_band(a, b, 4095.0)
        self.assertAlmostEqual(psnr[0], 10 * math.log10(4095.0 ** 2 / (9 / (6 * 5))), places=6)
        self.assertTrue(np.isinf(psnr[1:]).all())
        mean, mx = metrics.sam_degrees(a, 2 * a)                    # scaling does not change the angle
        self.assertAlmostEqual(mx, 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
