"""Shared pieces of the CCSDS 123.0-B-1 implementation.

Everything here follows CCSDS 123.0-B-1 (May 2012), "Lossless Multispectral &
Hyperspectral Image Compression".  Equation / section numbers in comments
refer to that document.

Internal sample layout is (Y, X, Z) = (line, pixel, band), i.e. BIP.  The public
API takes a numpy array of shape (X, Y, Z) (X = width, Y = height, Z = bands).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Params:
    """User-selectable parameters.  ``None`` means "derive it" (see resolve)."""

    dynamic_range: int | None = None   # D, 2..16 (derived from the data)
    signed: bool | None = None         # derived from the dtype
    P: int = 3                         # number of previous bands, 0..15
    mode: str = "full"                 # "full" | "reduced"             (4.3)
    local_sum: str = "neighbor"        # "neighbor" | "column"          (4.4)
    R: int | None = None               # register size                  (4.7.1)
    omega: int = 13                    # weight resolution, 4..19       (4.6.1)
    nu_min: int = -1                   # -6..9                          (4.8.2)
    nu_max: int = 3
    t_inc_log2: int = 6                # log2(t_inc), 4..11
    gamma0: int = 1                    # initial count exponent, 1..8   (5.4.3.2.2.2)
    gamma_star: int = 6                # rescaling counter size         (5.4.3.2.2.4)
    K: int | None = None               # accumulator init constant      (5.4.3.2.2.3); None -> min(3, D-2)
    u_max: int = 18                    # unary length limit, 8..32      (5.4.3.2.3.1)
    order: str = "BI"                  # "BI" | "BSQ"                   (5.4.2)
    M: int | None = None               # BI sub-frame depth (None -> Z, i.e. BIP)
    out_word: int = 1                  # output word size B in bytes, 1..8
    user_data: int = 0                 # header user-defined byte
    # Near-lossless (CCSDS 123.0-B-2, 4.8): maximum error m_z(t).  An int applies to all bands
    # (band-independent), a sequence gives one value per band (band-dependent).  None = unused.
    abs_limit: int | tuple | None = None   # a_z
    rel_limit: int | tuple | None = None   # r_z  (m = floor(r * |s^| / 2^D))

    # ---- derived quantities (valid after resolve()) ----
    @property
    def D(self) -> int:
        return self.dynamic_range

    @property
    def lossy(self) -> bool:
        return self.abs_limit is not None or self.rel_limit is not None

    @property
    def fidelity(self) -> int:
        """Quantizer fidelity control method field: 0 lossless, 1 abs, 2 rel, 3 both."""
        return (1 if self.abs_limit is not None else 0) | (2 if self.rel_limit is not None else 0)

    def abs_at(self, z: int):
        a = self.abs_limit
        return None if a is None else (a if isinstance(a, int) else a[z])

    def rel_at(self, z: int):
        r = self.rel_limit
        return None if r is None else (r if isinstance(r, int) else r[z])

    @staticmethod
    def _bit_depth(limit) -> int:
        return max(1, (limit if isinstance(limit, int) else max(limit)).bit_length())

    @property
    def DA(self) -> int:
        return self._bit_depth(self.abs_limit)

    @property
    def DR(self) -> int:
        return self._bit_depth(self.rel_limit)

    @property
    def smin(self) -> int:
        return -(1 << (self.D - 1)) if self.signed else 0

    @property
    def smax(self) -> int:
        return (1 << (self.D - 1)) - 1 if self.signed else (1 << self.D) - 1

    @property
    def smid(self) -> int:
        return 0 if self.signed else 1 << (self.D - 1)

    @property
    def full(self) -> bool:
        return self.mode == "full"

    @property
    def column(self) -> bool:
        return self.local_sum == "column"

    @property
    def t_inc(self) -> int:
        return 1 << self.t_inc_log2

    def resolve(self, nx: int, ny: int, nz: int) -> "Params":
        """Fill in derived values and validate against the ranges of the standard."""
        p = self
        if not (1 <= nx <= 65536 and 1 <= ny <= 65536 and 1 <= nz <= 65536):
            raise ValueError("each image dimension must be in 1..65536 (3.2)")
        if p.dynamic_range is None or p.signed is None:
            raise ValueError("dynamic_range and signed must be set")
        if not 2 <= p.D <= 16:
            raise ValueError("dynamic range D must be in 2..16 (3.3.1)")
        if p.mode not in ("full", "reduced"):
            raise ValueError("mode must be 'full' or 'reduced'")
        if p.local_sum not in ("neighbor", "column"):
            raise ValueError("local_sum must be 'neighbor' or 'column'")
        for name in ("abs_limit", "rel_limit"):
            v = getattr(p, name)
            if v is None:
                continue
            if not isinstance(v, int):
                v = tuple(int(i) for i in v)
                if len(v) != nz:
                    raise ValueError(f"{name}: expected {nz} band-dependent values, got {len(v)}")
                p = replace(p, **{name: v})
            vals = [v] if isinstance(v, int) else v
            depth_max = min(p.D - 1, 16)
            if min(vals) < 0 or max(vals).bit_length() > depth_max:
                raise ValueError(f"{name} values must be in 0..{(1 << depth_max) - 1} for D={p.D} (4.8.2.2)")
        if nx == 1:
            p = replace(p, local_sum="column")        # mandatory for NX = 1 (4.4.1)
            if p.lossy:
                p = replace(p, mode="reduced")        # B-2 4.3.1: reduced mode when NX = 1
        if not 0 <= p.P <= 15:
            raise ValueError("P must be in 0..15 (4.2)")
        if not 4 <= p.omega <= 19:
            raise ValueError("omega must be in 4..19 (4.6.1.2)")
        r_min = max(32, p.D + p.omega + 2)
        if p.R is None:
            p = replace(p, R=r_min)
        if not r_min <= p.R <= 64:
            raise ValueError(f"R must be in {r_min}..64 (4.7.1b)")
        if not -6 <= p.nu_min <= p.nu_max <= 9:
            raise ValueError("need -6 <= nu_min <= nu_max <= 9 (4.8.2a)")
        if not 4 <= p.t_inc_log2 <= 11:
            raise ValueError("t_inc must be a power of two in 2^4..2^11 (4.8.2b)")
        if not 1 <= p.gamma0 <= 8:
            raise ValueError("gamma0 must be in 1..8 (5.4.3.2.2.2)")
        if not max(4, p.gamma0 + 1) <= p.gamma_star <= 11:
            raise ValueError("gamma* must be in max(4, gamma0+1)..11 (B-2 5.4.3.2.3.4; B-1 allows only up to 9)")
        if p.K is None:
            p = replace(p, K=min(3, p.D - 2))
        if not 0 <= p.K <= min(p.D - 2, 14):
            raise ValueError("K must be in 0..min(D-2, 14) (5.4.3.2.3.3)")
        if not 8 <= p.u_max <= 32:
            raise ValueError("u_max must be in 8..32 (5.4.3.2.3.1)")
        if p.order not in ("BI", "BSQ"):
            raise ValueError("order must be 'BI' or 'BSQ'")
        if p.order == "BI":
            if p.M is None:
                p = replace(p, M=nz)
            if not 1 <= p.M <= nz:
                raise ValueError("sub-frame depth M must be in 1..NZ (5.4.2.2.2)")
        if not 1 <= p.out_word <= 8:
            raise ValueError("output word size must be in 1..8 bytes (5.2.2)")
        if not 0 <= p.user_data <= 255:
            raise ValueError("user_data must fit in one byte")
        return p


def prepare(arr: np.ndarray, params: Params | None):
    """Validate the input array, derive D / sample type, and reorder to (Y, X, Z).

    Returns (s, resolved_params, (nx, ny, nz)) with s a contiguous int32 array.
    """
    params = params or Params()
    if arr.ndim != 3:
        raise ValueError("expected an array of shape (X, Y, B)")
    if arr.dtype.kind not in "iu":
        raise ValueError(f"integer samples required, got dtype {arr.dtype}")
    nx, ny, nz = arr.shape
    lo, hi = int(arr.min()), int(arr.max())
    signed = params.signed if params.signed is not None else arr.dtype.kind == "i"
    if not signed and lo < 0:
        raise ValueError("negative samples but signed=False")
    D = params.dynamic_range
    if D is None:
        D = 2
        if signed:
            while lo < -(1 << (D - 1)) or hi > (1 << (D - 1)) - 1:
                D += 1
        else:
            while hi > (1 << D) - 1:
                D += 1
    p = replace(params, dynamic_range=D, signed=signed).resolve(nx, ny, nz)
    if lo < p.smin or hi > p.smax:
        raise ValueError(f"samples [{lo}, {hi}] do not fit in D={D} bits")
    s = np.ascontiguousarray(arr.transpose(1, 0, 2)).astype(np.int32)   # (Y, X, Z)
    return s, p, (nx, ny, nz)


# --------------------------------------------------------------------------
# Header.  Layout of CCSDS 123.0-B-2, section 5.3.  For lossless streams with wide
# local sums it is bit-identical to the 19-byte B-1 header, so B-1 decoders read it.
#   essential image metadata 12 B | predictor primary 5 B | [quantization] | entropy coder 2 B
# --------------------------------------------------------------------------

HEADER_BYTES = 19            # lossless header length


class _BitWriter:
    def __init__(self):
        self.v, self.n = 0, 0

    def put(self, value: int, width: int):
        assert 0 <= value < (1 << width), (value, width)
        self.v = (self.v << width) | value
        self.n += width

    def align(self):
        pad = (-self.n) % 8
        self.v <<= pad
        self.n += pad

    def to_bytes(self) -> bytes:
        assert self.n % 8 == 0
        return self.v.to_bytes(self.n // 8, "big")


class _BitReader:
    def __init__(self, data: bytes):
        self.v, self.n, self.pos = int.from_bytes(data, "big"), 8 * len(data), 0

    def get(self, width: int) -> int:
        if self.pos + width > self.n:
            raise ValueError("truncated header")
        self.pos += width
        return (self.v >> (self.n - self.pos)) & ((1 << width) - 1)

    def align(self):
        self.pos += (-self.pos) % 8


def _put_limits(w: _BitWriter, limit, depth: int):
    """Absolute / relative error limit block (tables 5-10, 5-11) + values subblock."""
    w.put(0, 1)
    w.put(0 if isinstance(limit, int) else 1, 1)
    w.put(0, 2)
    w.put(depth % 16, 4)
    for v in ([limit] if isinstance(limit, int) else limit):
        w.put(v, depth)
    w.align()


def _get_limits(r: _BitReader, nz: int):
    r.get(1)
    dependent = r.get(1)
    r.get(2)
    depth = r.get(4) or 16
    vals = tuple(r.get(depth) for _ in range(nz if dependent else 1))
    r.align()
    return vals if dependent else vals[0]


def pack_header(p: Params, nx: int, ny: int, nz: int) -> bytes:
    w = _BitWriter()
    # ---- image metadata, essential subpart (table 5-3) ----
    w.put(p.user_data, 8)
    w.put(nx % 65536, 16); w.put(ny % 65536, 16); w.put(nz % 65536, 16)
    w.put(1 if p.signed else 0, 1)
    w.put(0, 1)                                   # reserved
    w.put(0, 1)                                   # large dynamic range flag (D <= 16)
    w.put(p.D % 16, 4)
    w.put(1 if p.order == "BSQ" else 0, 1)
    w.put((p.M if p.order == "BI" else 0) % 65536, 16)
    w.put(0, 2)
    w.put(p.out_word % 8, 3)
    w.put(0, 2)                                   # entropy coder: sample-adaptive
    w.put(0, 1)
    w.put(p.fidelity, 2)                          # quantizer fidelity control method
    w.put(0, 2)
    w.put(0, 4)                                   # no supplementary information tables
    # ---- predictor metadata, primary subpart (table 5-6) ----
    w.put(0, 1)
    w.put(0, 1)                                   # sample representative flag: phi = psi = 0
    w.put(p.P, 4)
    w.put(0 if p.full else 1, 1)
    w.put(0, 1)                                   # weight exponent offset flag: all zero
    w.put((2 if p.column else 0) | 0, 2)          # wide local sums
    w.put(p.R % 64, 6)
    w.put(p.omega - 4, 4); w.put(p.t_inc_log2 - 4, 4)
    w.put(p.nu_min + 6, 4); w.put(p.nu_max + 6, 4)
    w.put(0, 1); w.put(0, 1); w.put(0, 1); w.put(0, 5)   # default weight init, no tables
    # ---- quantization subpart (5.3.3.4) ----
    if p.lossy:
        if p.order != "BSQ":
            w.put(0, 8)                           # error limit update period: not periodic
        if p.abs_limit is not None:
            _put_limits(w, p.abs_limit, p.DA)
        if p.rel_limit is not None:
            _put_limits(w, p.rel_limit, p.DR)
    # ---- entropy coder metadata, sample-adaptive (table 5-13) ----
    w.put(p.u_max % 32, 5); w.put(p.gamma_star - 4, 3); w.put(p.gamma0 % 8, 3)
    w.put(p.K, 4); w.put(0, 1)
    out = w.to_bytes()
    assert p.lossy or len(out) == HEADER_BYTES
    return out


def unpack_header(data: bytes):
    """Parse a header.  Returns (resolved Params, nx, ny, nz, header_length)."""
    r = _BitReader(bytes(data))
    user = r.get(8)
    nx = r.get(16) or 65536; ny = r.get(16) or 65536; nz = r.get(16) or 65536
    signed = bool(r.get(1))
    r.get(1)
    if r.get(1):
        raise NotImplementedError("dynamic range > 16 is not implemented")
    D = r.get(4) or 16
    bsq = bool(r.get(1))
    M = r.get(16)
    r.get(2)
    out_word = r.get(3) or 8
    if r.get(2) != 0:
        raise NotImplementedError("hybrid / block-adaptive entropy coders are not implemented")
    r.get(1)
    fidelity = r.get(2)
    r.get(2)
    if r.get(4):
        raise NotImplementedError("supplementary information tables are not implemented")
    r.get(1)
    if r.get(1):
        raise NotImplementedError("sample representative parameters (phi, psi) are not implemented")
    P = r.get(4)
    reduced = bool(r.get(1))
    if r.get(1):
        raise NotImplementedError("weight exponent offsets are not implemented")
    ls = r.get(2)
    if ls & 1:
        raise NotImplementedError("narrow local sums are not implemented")
    column = bool(ls & 2)
    R = r.get(6) or 64
    omega = r.get(4) + 4
    t_inc_log2 = r.get(4) + 4
    nu_min = r.get(4) - 6
    nu_max = r.get(4) - 6
    r.get(1)
    if r.get(1) or r.get(1):
        raise NotImplementedError("custom weight initialization is not implemented")
    r.get(5)
    abs_limit = rel_limit = None
    if fidelity:
        if not bsq:
            r.get(1)
            if r.get(1):
                raise NotImplementedError("periodic error limit updating is not implemented")
            r.get(2); r.get(4)
        if fidelity & 1:
            abs_limit = _get_limits(r, nz)
        if fidelity & 2:
            rel_limit = _get_limits(r, nz)
    u_max = r.get(5) or 32
    gamma_star = r.get(3) + 4
    gamma0 = r.get(3) or 8
    K = r.get(4)
    acc_table = r.get(1)
    if K == 15 or acc_table:
        raise NotImplementedError("accumulator initialization tables are not implemented")
    r.align()
    p = Params(
        dynamic_range=D, signed=signed, P=P, mode="reduced" if reduced else "full",
        local_sum="column" if column else "neighbor", R=R, omega=omega,
        nu_min=nu_min, nu_max=nu_max, t_inc_log2=t_inc_log2, gamma0=gamma0,
        gamma_star=gamma_star, K=K, u_max=u_max, order="BSQ" if bsq else "BI",
        M=None if bsq else M, out_word=out_word, user_data=user,
        abs_limit=abs_limit, rel_limit=rel_limit,
    ).resolve(nx, ny, nz)
    return p, nx, ny, nz, r.pos // 8


def finish_stream(header: bytes, body: bytes, out_word: int) -> bytes:
    """Concatenate and append zero fill bytes so the total is a multiple of B (5.4.3.2.3.5)."""
    total = len(header) + len(body)
    return header + body + bytes((-total) % out_word)


# --------------------------------------------------------------------------
# Local sums and differences (4.4, 4.5) -- vectorised, array layout (Y, X, Z)
# --------------------------------------------------------------------------


def local_sums(s, column: bool, xp=np):
    """sigma_{z,y,x} for every sample (eq. 16 / 17).  sigma at (0,0) is undefined -> 0."""
    ny, nx, nz = s.shape
    sig = xp.zeros_like(s)
    if ny > 1:
        up = s[:-1]          # sample (y-1, .) for y = 1..ny-1
        cur = s[1:]
        if column:
            sig[1:] = 4 * up
        else:
            sig[1:, 1:nx - 1] = cur[:, 0:nx - 2] + up[:, 0:nx - 2] + up[:, 1:nx - 1] + up[:, 2:nx]
            sig[1:, 0] = 2 * (up[:, 0] + up[:, 1])
            sig[1:, nx - 1] = cur[:, nx - 2] + up[:, nx - 2] + 2 * up[:, nx - 1]
    if nx > 1:
        sig[0, 1:] = 4 * s[0, :-1]
    return sig


def directional_diffs(sb, sigb):
    """d^N, d^W, d^NW for one band; sb, sigb have shape (Y, X).  (eq. 18-20)"""
    dN = np.zeros_like(sb)
    dW = np.zeros_like(sb)
    dNW = np.zeros_like(sb)
    if sb.shape[0] > 1:
        dN[1:] = 4 * sb[:-1] - sigb[1:]
        dW[1:, 1:] = 4 * sb[1:, :-1] - sigb[1:, 1:]
        dW[1:, 0] = 4 * sb[:-1, 0] - sigb[1:, 0]
        dNW[1:, 1:] = 4 * sb[:-1, :-1] - sigb[1:, 1:]
        dNW[1:, 0] = 4 * sb[:-1, 0] - sigb[1:, 0]
    return dN, dW, dNW


# --------------------------------------------------------------------------
# Scalar building blocks (pure python ints) shared by encoder and decoder
# --------------------------------------------------------------------------


def initial_weights(p: Params, pz: int) -> list[int]:
    """Default weight initialization (4.6.3.2, eq. 26 / 27)."""
    w = [0, 0, 0] if p.full else []
    wi = (7 << p.omega) >> 3            # 7/8 * 2^omega
    for _ in range(pz):
        w.append(wi)
        wi >>= 3                        # floor(w / 8)
    return w


def mod_star(x: int, r: int) -> int:
    """mod*_R[x]: R-bit two's complement wrap (eq. 3)."""
    m = 1 << r
    return ((x + (m >> 1)) & (m - 1)) - (m >> 1)


def scaled_prediction(dhat: int, sigma: int, p: Params) -> int:
    """Double-resolution predicted sample, t > 0 branch of eq. 29."""
    v = mod_star(dhat + ((sigma - 4 * p.smid) << p.omega), p.R)
    st = (v >> (p.omega + 1)) + 2 * p.smid + 1
    return min(max(st, 2 * p.smin), 2 * p.smax + 1)


def first_sample_prediction(prev_band_first: int | None, p: Params) -> int:
    """Double-resolution prediction for t = 0 (eq. 29, lower branches)."""
    return 2 * prev_band_first if prev_band_first is not None else 2 * p.smid


def map_index(q: int, st: int, lo: int, hi: int) -> int:
    """Mapped quantizer index delta from the quantizer index q (B-2 eq. 54-56; B-1 eq. 35-37
    for q = residual).  lo / hi: how many quantizer bins fit below / above the prediction."""
    theta = min(lo, hi)
    aq = abs(q)
    if aq > theta:
        return aq + theta
    signed_q = -q if (st & 1) else q                  # (-1)^{s~} * q
    if 0 <= signed_q <= theta:
        return 2 * aq
    return 2 * aq - 1


def unmap_index(mapped: int, st: int, lo: int, hi: int) -> int:
    """Inverse of map_index; returns the quantizer index q."""
    theta = min(lo, hi)
    if mapped > 2 * theta:
        aq = mapped - theta
        return aq if lo <= hi else -aq               # only one side can exceed theta
    sgn = -1 if (st & 1) else 1
    if mapped % 2 == 0:
        return sgn * (mapped // 2)
    return -sgn * ((mapped + 1) // 2)


def map_residual(sv: int, st: int, p: Params) -> int:
    """Lossless mapped prediction residual (B-1 eq. 35-37)."""
    shat = st >> 1
    return map_index(sv - shat, st, shat - p.smin, p.smax - shat)


def unmap_residual(mapped: int, st: int, p: Params) -> int:
    """Inverse of map_residual; returns the sample value."""
    shat = st >> 1
    return shat + unmap_index(mapped, st, shat - p.smin, p.smax - shat)


# ---- quantizer (B-2 4.8) and sample representative (4.9, with phi = psi = 0) ----


def max_error(p: Params, z: int, shat: int) -> int:
    """Maximum error value m_z(t), t > 0  (eq. 41-45)."""
    a, r = p.abs_at(z), p.rel_at(z)
    if a is None and r is None:
        return 0
    if r is None:
        return a
    rr = (r * abs(shat)) >> p.D                       # floor(r * |s^| / 2^D)
    return rr if a is None else min(a, rr)


def quantize(delta: int, m: int) -> int:
    """Quantizer index q for prediction residual delta, step 2m+1 (eq. 43)."""
    if m == 0 or delta == 0:
        return delta
    q = (abs(delta) + m) // (2 * m + 1)
    return q if delta > 0 else -q


def quant_range(shat: int, m: int, p: Params) -> tuple[int, int]:
    """(lo, hi): largest |q| below / above the prediction (eq. 56, t > 0)."""
    step = 2 * m + 1
    return (shat - p.smin + m) // step, (p.smax - shat + m) // step


def bin_center(shat: int, q: int, m: int, p: Params) -> int:
    """Clipped quantizer bin centre s'; equals the sample representative s'' when phi = psi = 0 (eq. 46-48)."""
    return min(max(shat + q * (2 * m + 1), p.smin), p.smax)


# ---- scalar neighbours on a flat per-band list rb[t], t = y * NX + x (t > 0) ----


def sigma_flat(rb, t: int, y: int, x: int, nx: int, column: bool) -> int:
    """Local sum (eq. 16 / 17 of B-1, 4.4.2 of B-2, wide)."""
    if column:
        return 4 * rb[t - nx] if y > 0 else 4 * rb[t - 1]
    if y == 0:
        return 4 * rb[t - 1]
    if x == 0:
        return 2 * (rb[t - nx] + rb[t - nx + 1])
    if x == nx - 1:
        return rb[t - 1] + rb[t - nx - 1] + 2 * rb[t - nx]
    return rb[t - 1] + rb[t - nx - 1] + rb[t - nx] + rb[t - nx + 1]


def directional_flat(rb, t: int, y: int, x: int, nx: int, sigma: int) -> list[int]:
    """[d^N, d^W, d^NW] (eq. 18-20)."""
    if y == 0:
        return [0, 0, 0]
    up = rb[t - nx]
    left = rb[t - 1] if x > 0 else up
    upleft = rb[t - nx - 1] if x > 0 else up
    return [4 * up - sigma, 4 * left - sigma, 4 * upleft - sigma]


def weight_update(w: list[int], u: list[int], e: int, t: int, nx: int, p: Params) -> list[int]:
    """W(t+1) from W(t), eq. 33-34.  Exact integer form of
    floor(1/2 * (sgn+(e) * 2^-rho * U + 1)) for every component."""
    rho = min(max(p.nu_min + ((t - nx) >> p.t_inc_log2), p.nu_min), p.nu_max) + p.D - p.omega
    sg = 1 if e >= 0 else -1
    lo = -(1 << (p.omega + 2))
    hi = (1 << (p.omega + 2)) - 1
    out = []
    if rho >= 0:
        half = 1 << rho
        sh = rho + 1
        for wi, ui in zip(w, u):
            v = wi + ((sg * ui + half) >> sh)
            out.append(lo if v < lo else hi if v > hi else v)
    else:
        mul = sg * (1 << -rho)
        for wi, ui in zip(w, u):
            v = wi + ((ui * mul + 1) >> 1)
            out.append(lo if v < lo else hi if v > hi else v)
    return out


# ---- adaptive Golomb-power-of-2 coder state (5.4.3.2) ----


def init_stats(p: Params) -> tuple[int, int]:
    """(counter, accumulator) for t = 1 (eq. 40-42)."""
    gam = 1 << p.gamma0
    acc = (((3 << (p.K + 6)) - 49) * gam) >> 7
    return gam, acc


def code_parameter(gam: int, acc: int, p: Params) -> int:
    """k_z(t), 5.4.3.2.3.3."""
    thr = acc + ((49 * gam) >> 7)
    kmax = p.D - 2
    if 2 * gam > thr or kmax < 1:
        return 0
    k = 1
    while k < kmax and (gam << (k + 1)) <= thr:
        k += 1
    return k


def update_stats(gam: int, acc: int, mapped: int, p: Params) -> tuple[int, int]:
    """Counter/accumulator for t+1 given delta(t)  (eq. 43 / 44)."""
    if gam < (1 << p.gamma_star) - 1:
        return gam + 1, acc + mapped
    return (gam + 1) >> 1, (acc + mapped + 1) >> 1


def make_codeword(mapped: int, k: int, p: Params) -> tuple[int, int]:
    """(value, length): the codeword is `length` bits long and equals `value`
    written right-aligned (leading zeros implicit).  5.4.3.2.3.4."""
    u = mapped >> k
    if u < p.u_max:
        return (1 << k) | (mapped & ((1 << k) - 1)), u + 1 + k
    return mapped, p.u_max + p.D


# --------------------------------------------------------------------------
# Encoding order (5.4.2): rank of each sample in the compressed body
# --------------------------------------------------------------------------


def encode_rank(ny: int, nx: int, nz: int, p: Params, xp=np):
    """int64 array (N, Z), N = NY*NX, row t = y*NX+x: position of sample (t, z)
    in the sequence of encoded codewords."""
    n = nx * ny
    t = xp.arange(n, dtype=xp.int64)[:, None]
    z = xp.arange(nz, dtype=xp.int64)[None, :]
    if p.order == "BSQ":
        return z * n + t
    M = p.M
    y = t // nx
    x = t % nx
    i = z // M                              # sub-frame index
    m = xp.minimum(M, nz - i * M)           # bands in that sub-frame
    return y * (nz * nx) + i * M * nx + x * m + (z - i * M)


def pack_bits(vals: np.ndarray, lens: np.ndarray) -> bytes:
    """Concatenate codewords (value, length) MSB-first and zero-pad to a byte."""
    total = int(lens.sum())
    chunks = []
    step = 1 << 19
    for a in range(0, len(lens), step):
        l = lens[a:a + step]
        v = vals[a:a + step]
        idx = np.repeat(np.arange(len(l)), l)
        start = np.cumsum(l) - l
        pos = np.arange(int(l.sum())) - start[idx]
        chunks.append(((v[idx] >> (l[idx] - 1 - pos)) & 1).astype(np.uint8))
    bits = np.concatenate(chunks) if chunks else np.zeros(0, np.uint8)
    assert bits.size == total
    return np.packbits(bits).tobytes()
