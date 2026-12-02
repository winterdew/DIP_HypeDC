"""CUDA C source for the GPU encoder (compiled at run time by CuPy's RawKernel).

Layout: samples are stored BIP, s[t * Z + z] with t = y * X + x, so that the
threads of a warp (consecutive bands z) read consecutive addresses.

predict_encode : one thread per band.  The adaptive weights and the adaptive
                 entropy-coder statistics of a band are a recurrence over t,
                 so each band is sequential -- but the bands are independent
                 (lossless mode: every s is known to the encoder).
pack_bits      : one thread per sample; writes its codeword into the output
                 words with atomicOr at a bit offset obtained by a prefix sum.

Near-lossless (quantizer on): prediction uses the reconstructed sample representatives, so
band z at pixel t needs bands z-1..z-P at the same pixel t plus its own earlier pixels.  The
dependency (z, t) <- (z-i, t), (z, t-1), ... is parallel along the anti-diagonals k = z + t:
predict_quantize_step : one launch per wavefront step k; thread z handles pixel t = k - z
                        (the launch boundary is the barrier between steps).
entropy_codes         : one thread per band; codeword value / length from the mapped indices.

Every formula below mirrors ccsds123/common.py line by line.
"""

KERNELS = r"""
__device__ inline long long clipll(long long v, long long lo, long long hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* prm: 0 Y, 1 X, 2 Z, 3 D, 4 smin, 5 smax, 6 smid, 7 P, 8 full, 9 omega, 10 R,
 *      11 nu_min, 12 nu_max, 13 log2(t_inc), 14 gamma0, 15 gamma*, 16 K, 17 u_max */
extern "C" __global__ void predict_encode(
    const int* __restrict__ s,            /* (Y*X, Z) samples                      */
    const int* __restrict__ d,            /* (Y*X, Z) central local differences    */
    unsigned int* __restrict__ code_val,  /* (Y*X, Z) codeword value               */
    unsigned char* __restrict__ code_len, /* (Y*X, Z) codeword length in bits      */
    const long long* __restrict__ prm)
{
    const int z = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const long long Y = prm[0], X = prm[1], Z = prm[2];
    const int D = (int)prm[3];
    const long long smin = prm[4], smax = prm[5], smid = prm[6];
    const int P = (int)prm[7], full = (int)prm[8], omega = (int)prm[9], R = (int)prm[10];
    const long long nu_min = prm[11], nu_max = prm[12];
    const int tinc_log2 = (int)prm[13], g0 = (int)prm[14], gstar = (int)prm[15];
    const int K = (int)prm[16], umax = (int)prm[17];
    if (z >= Z) return;

    const long long N = Y * X;
    const int Pz = P < z ? P : z;
    const int C = (full ? 3 : 0) + Pz;
    int w[18];
    int u[18];

    /* default weight initialisation, 4.6.3.2 */
    int c = 0;
    if (full) { w[0] = 0; w[1] = 0; w[2] = 0; c = 3; }
    long long wi = ((long long)7 << omega) >> 3;
    for (int i = 0; i < Pz; ++i) { w[c + i] = (int)wi; wi >>= 3; }
    const long long wmin = -(1LL << (omega + 2)), wmax = (1LL << (omega + 2)) - 1;

    /* entropy coder statistics for t = 1, 5.4.3.2.2 */
    long long gam = 1LL << g0;
    long long acc = (((3LL << (K + 6)) - 49) * gam) >> 7;
    const long long glim = (1LL << gstar) - 1;

    long long x = 0, y = 0;
    for (long long t = 0; t < N; ++t) {
        const long long idx = t * Z + z;
        const long long sv = s[idx];
        long long st, sigma = 0;

        if (t == 0) {
            st = (P > 0 && z > 0) ? 2LL * s[z - 1] : 2LL * smid;          /* eq. 29 */
        } else {
            sigma = 4 * sv - d[idx];
            int n = 0;
            if (full) {                                                   /* eq. 18-20 */
                long long dN = 0, dW = 0, dNW = 0;
                if (y > 0) {
                    const long long up = s[(t - X) * Z + z];
                    const long long left = x > 0 ? s[(t - 1) * Z + z] : up;
                    const long long upleft = x > 0 ? s[(t - X - 1) * Z + z] : up;
                    dN = 4 * up - sigma;
                    dW = 4 * left - sigma;
                    dNW = 4 * upleft - sigma;
                }
                u[n++] = (int)dN; u[n++] = (int)dW; u[n++] = (int)dNW;
            }
            for (int i = 1; i <= Pz; ++i) u[n++] = d[idx - i];
            long long dhat = 0;
            for (int j = 0; j < C; ++j) dhat += (long long)w[j] * (long long)u[j];
            long long v = dhat + (sigma - 4 * smid) * (1LL << omega);
            if (R < 62) {                                                 /* mod*_R, eq. 3 */
                const long long m = 1LL << R;
                v = ((v + (m >> 1)) & (m - 1)) - (m >> 1);
            }
            st = clipll((v >> (omega + 1)) + 2 * smid + 1, 2 * smin, 2 * smax + 1);
        }

        /* mapped prediction residual, eq. 35-37 */
        const long long shat = st >> 1;
        const long long delta = sv - shat;
        const long long ad = delta < 0 ? -delta : delta;
        const long long th1 = shat - smin, th2 = smax - shat;
        const long long theta = th1 < th2 ? th1 : th2;
        const long long sd = (st & 1) ? -delta : delta;
        long long mapped;
        if (ad > theta) mapped = ad + theta;
        else if (sd >= 0 && sd <= theta) mapped = 2 * ad;
        else mapped = 2 * ad - 1;

        /* weight update, eq. 33-34 */
        if (t > 0 && C > 0) {
            const long long e = 2 * sv - st;
            const long long sg = e >= 0 ? 1 : -1;
            long long rho = clipll(nu_min + ((t - X) >> tinc_log2), nu_min, nu_max) + D - omega;
            for (int j = 0; j < C; ++j) {
                const long long uu = sg * (long long)u[j];
                long long inc;
                if (rho >= 0) inc = (uu + (1LL << rho)) >> (rho + 1);
                else inc = (uu * (1LL << (-rho)) + 1) >> 1;
                w[j] = (int)clipll((long long)w[j] + inc, wmin, wmax);
            }
        }

        /* entropy coding, 5.4.3.2.3 */
        if (t == 0) {
            code_val[idx] = (unsigned int)mapped;
            code_len[idx] = (unsigned char)D;
        } else {
            const long long thr = acc + ((49 * gam) >> 7);
            int k = 0;
            if (2 * gam <= thr && D - 2 >= 1) {
                k = 1;
                while (k < D - 2 && (gam << (k + 1)) <= thr) ++k;
            }
            const long long uq = mapped >> k;
            if (uq < umax) {
                code_val[idx] = (unsigned int)((1LL << k) | (mapped & ((1LL << k) - 1)));
                code_len[idx] = (unsigned char)(uq + 1 + k);
            } else {
                code_val[idx] = (unsigned int)mapped;
                code_len[idx] = (unsigned char)(umax + D);
            }
            if (gam < glim) { acc += mapped; gam += 1; }
            else { acc = (acc + mapped + 1) >> 1; gam = (gam + 1) >> 1; }
        }

        if (++x == X) { x = 0; ++y; }
    }
}

/* nptr[0] = number of samples.  offs[i] = bit offset (from the start of the body)
 * of the codeword of sample i; the stream is MSB first inside 32-bit words. */
extern "C" __global__ void pack_bits(
    const unsigned int* __restrict__ code_val,
    const unsigned char* __restrict__ code_len,
    const long long* __restrict__ offs,
    unsigned int* __restrict__ out,
    const long long* __restrict__ nptr)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nptr[0]) return;
    const unsigned long long v = code_val[i];
    const long long last = offs[i] + (long long)code_len[i] - 1;   /* stream index of the LSB */
    const long long word = last >> 5;
    const int pos = 31 - (int)(last & 31);                          /* bit position of LSB in word */
    const unsigned long long sh = v << pos;
    atomicOr(&out[word], (unsigned int)(sh & 0xFFFFFFFFULL));
    const unsigned int hi = (unsigned int)(sh >> 32);
    if (hi) atomicOr(&out[word - 1], hi);
}

/* prm (extra for the near-lossless kernels): 18 column-oriented local sums, 19 use absolute limit,
 * 20 use relative limit */
extern "C" __global__ void predict_quantize_step(
    const long long k,
    const int* __restrict__ s,           /* (N, Z) original samples                          */
    int* __restrict__ rep,               /* (N, Z) sample representatives (output, fed back) */
    int* __restrict__ dcen,              /* (N, Z) central local differences                 */
    int* __restrict__ wgt,               /* (Z, 18) weight vectors, persistent between steps */
    unsigned int* __restrict__ delta,    /* (N, Z) mapped quantizer indices (output)         */
    const long long* __restrict__ abs_lim,
    const long long* __restrict__ rel_lim,
    const long long* __restrict__ prm)
{
    const int z = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const long long Y = prm[0], X = prm[1], Z = prm[2];
    if (z >= Z) return;
    const long long N = Y * X;
    const long long t = k - z;
    if (t < 0 || t >= N) return;

    const int D = (int)prm[3];
    const long long smin = prm[4], smax = prm[5], smid = prm[6];
    const int P = (int)prm[7], full = (int)prm[8], omega = (int)prm[9], R = (int)prm[10];
    const long long nu_min = prm[11], nu_max = prm[12];
    const int tinc_log2 = (int)prm[13];
    const int column = (int)prm[18], use_abs = (int)prm[19], use_rel = (int)prm[20];

    const long long idx = t * Z + z;
    const long long sv = s[idx];
    const int Pz = P < z ? P : z;
    const int C = (full ? 3 : 0) + Pz;
    int* w = wgt + (long long)z * 18;
    int u[18];

    long long st, shat, lo, hi, q, mapped, sp, sigma = 0;
    const long long y = t / X, x = t - y * X;

    if (t == 0) {
        st = (P > 0 && z > 0) ? 2LL * rep[z - 1] : 2LL * smid;                 /* eq. 29 */
        shat = st >> 1;
        q = sv - shat;                                                         /* q(0) = residual */
        lo = shat - smin; hi = smax - shat;
        sp = sv;
        dcen[idx] = 0;
    } else {
        const long long a1 = (t - 1) * Z + z;          /* W  */
        const long long a2 = (t - X) * Z + z;          /* N  */
        if (column) sigma = y > 0 ? 4LL * rep[a2] : 4LL * rep[a1];
        else if (y == 0) sigma = 4LL * rep[a1];
        else if (x == 0) sigma = 2LL * (rep[a2] + rep[a2 + Z]);
        else if (x == X - 1) sigma = (long long)rep[a1] + rep[a2 - Z] + 2LL * rep[a2];
        else sigma = (long long)rep[a1] + rep[a2 - Z] + rep[a2] + rep[a2 + Z];
        int n = 0;
        if (full) {
            long long dN = 0, dW = 0, dNW = 0;
            if (y > 0) {
                const long long up = rep[a2];
                const long long left = x > 0 ? rep[a1] : up;
                const long long upleft = x > 0 ? rep[a2 - Z] : up;
                dN = 4 * up - sigma; dW = 4 * left - sigma; dNW = 4 * upleft - sigma;
            }
            u[n++] = (int)dN; u[n++] = (int)dW; u[n++] = (int)dNW;
        }
        for (int i = 1; i <= Pz; ++i) u[n++] = dcen[idx - i];                 /* bands z-i at pixel t */
        long long dhat = 0;
        for (int j = 0; j < C; ++j) dhat += (long long)w[j] * (long long)u[j];
        long long v = dhat + (sigma - 4 * smid) * (1LL << omega);
        if (R < 62) { const long long mm = 1LL << R; v = ((v + (mm >> 1)) & (mm - 1)) - (mm >> 1); }
        st = clipll((v >> (omega + 1)) + 2 * smid + 1, 2 * smin, 2 * smax + 1);
        shat = st >> 1;

        long long m = 0;                                                       /* eq. 41-45 */
        if (use_abs && !use_rel) m = abs_lim[z];
        else if (use_rel) {
            const long long rr = (rel_lim[z] * (shat < 0 ? -shat : shat)) >> D;
            m = use_abs ? (abs_lim[z] < rr ? abs_lim[z] : rr) : rr;
        }
        const long long dres = sv - shat;
        if (m == 0 || dres == 0) q = dres;                                     /* eq. 43 */
        else {
            const long long mag = ((dres < 0 ? -dres : dres) + m) / (2 * m + 1);
            q = dres > 0 ? mag : -mag;
        }
        lo = (shat - smin + m) / (2 * m + 1);                                  /* eq. 56 */
        hi = (smax - shat + m) / (2 * m + 1);
        sp = clipll(shat + q * (2 * m + 1), smin, smax);                       /* eq. 48 */
        dcen[idx] = (int)(4 * sp - sigma);
    }

    const long long theta = lo < hi ? lo : hi;                                 /* eq. 54-55 */
    const long long aq = q < 0 ? -q : q;
    const long long sq = (st & 1) ? -q : q;
    if (aq > theta) mapped = aq + theta;
    else if (sq >= 0 && sq <= theta) mapped = 2 * aq;
    else mapped = 2 * aq - 1;
    delta[idx] = (unsigned int)mapped;
    rep[idx] = (int)sp;

    if (t > 0 && C > 0) {                                                      /* weight update, eq. 49-51 */
        const long long e = 2 * sp - st;                                       /* 2 s' - s~ */
        const long long sg = e >= 0 ? 1 : -1;
        const long long wmin = -(1LL << (omega + 2)), wmax = (1LL << (omega + 2)) - 1;
        const long long rho = clipll(nu_min + ((t - X) >> tinc_log2), nu_min, nu_max) + D - omega;
        for (int j = 0; j < C; ++j) {
            const long long uu = sg * (long long)u[j];
            long long inc;
            if (rho >= 0) inc = (uu + (1LL << rho)) >> (rho + 1);
            else inc = (uu * (1LL << (-rho)) + 1) >> 1;
            w[j] = (int)clipll((long long)w[j] + inc, wmin, wmax);
        }
    }
}

/* Adaptive Golomb-power-of-2 coder (5.4.3.2) for every band: thread z walks over t. */
extern "C" __global__ void entropy_codes(
    const unsigned int* __restrict__ delta,
    unsigned int* __restrict__ code_val,
    unsigned char* __restrict__ code_len,
    const long long* __restrict__ prm)
{
    const int z = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const long long Y = prm[0], X = prm[1], Z = prm[2];
    const int D = (int)prm[3];
    const int g0 = (int)prm[14], gstar = (int)prm[15], K = (int)prm[16], umax = (int)prm[17];
    if (z >= Z) return;
    const long long N = Y * X;
    long long gam = 1LL << g0;
    long long acc = (((3LL << (K + 6)) - 49) * gam) >> 7;
    const long long glim = (1LL << gstar) - 1;
    for (long long t = 0; t < N; ++t) {
        const long long idx = t * Z + z;
        const long long mapped = delta[idx];
        if (t == 0) {
            code_val[idx] = (unsigned int)mapped;
            code_len[idx] = (unsigned char)D;
            continue;
        }
        const long long thr = acc + ((49 * gam) >> 7);
        int kk = 0;
        if (2 * gam <= thr && D - 2 >= 1) {
            kk = 1;
            while (kk < D - 2 && (gam << (kk + 1)) <= thr) ++kk;
        }
        const long long uq = mapped >> kk;
        if (uq < umax) {
            code_val[idx] = (unsigned int)((1LL << kk) | (mapped & ((1LL << kk) - 1)));
            code_len[idx] = (unsigned char)(uq + 1 + kk);
        } else {
            code_val[idx] = (unsigned int)mapped;
            code_len[idx] = (unsigned char)(umax + D);
        }
        if (gam < glim) { acc += mapped; gam += 1; }
        else { acc = (acc + mapped + 1) >> 1; gam = (gam + 1) >> 1; }
    }
}
"""
