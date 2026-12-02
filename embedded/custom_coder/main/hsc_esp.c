/*
 * HSC encoder for the ESP32-S3.  Same bitstream as custom_coder/experiments/hsc_v2/hsc.c (encoder
 * side, options used by variants C, C2 and A2), written for a 32-bit MCU:
 *   - the line loop is specialised per entropy coder (compile-time constant), with parameters,
 *     statistics and coder state in locals so they stay in registers;
 *   - for the usual case of 3 previous bands the prediction and weight update are unrolled and the
 *     three band differences are computed once and reused by the update;
 *   - 32-bit arithmetic wherever values provably fit (D <= 16); 64-bit only for the 3-term
 *     weighted sum (|w| < 2^15, |difference| < 2^16) and rare paths;
 *   - Golomb parameter with count-leading-zeros; 32-bit Golomb bit writer;
 *   - LZMA-style binary range coder; C2 codes the bit length relative to the Golomb k (2-3 adaptive
 *     decisions per sample instead of ~9).
 */
#include "hsc_esp.h"

#include <stdlib.h>
#include <string.h>

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#endif

#define NCLASS 17
#define UNARY_CTX 20
#define MANT_CTX 20
#define GR_RESET 64
#define HEADER_BYTES 34
#define OUTBUF 4096

#ifdef HSC_PROFILE
#include "esp_cpu.h"
uint64_t hsc_prof[3];          /* cycles: prediction, quantizer + weights, entropy coding */
#define PROF_T(v) uint32_t v = esp_cpu_get_cycle_count()
#define PROF_ADD(i, a, b) hsc_prof[i] += (uint32_t)((b) - (a))
#else
#define PROF_T(v)
#define PROF_ADD(i, a, b)
#endif

#define ALWAYS_INLINE static inline __attribute__((always_inline))

/* Hot loops of the two-core pipelines run from internal RAM (IRAM): with both cores busy, code
 * executed from flash competes for the shared instruction cache.  Set -DHSC_NO_IRAM to disable. */
#if defined(ESP_PLATFORM) && !defined(HSC_NO_IRAM)
#include "esp_attr.h"
#define HOT IRAM_ATTR
#else
#define HOT
#endif
/* Producer side (core A / pass 1) placement: -DHSC_A_FLASH keeps it in flash (cache), which measured
 * faster for some pipeline layouts because both cores then do not fetch instructions from SRAM. */
#ifdef HSC_A_FLASH
#define HOT_A __attribute__((noinline))
#else
#define HOT_A HOT
#endif

ALWAYS_INLINE int32_t clip32(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : (v > hi ? hi : v); }
ALWAYS_INLINE int bitlen32(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }
ALWAYS_INLINE int imin(int a, int b) { return a < b ? a : b; }

void hsc_params_default(hsc_params *p)
{
    memset(p, 0, sizeof *p);
    p->is_signed = -1;
    p->P = 3;
    p->omega = 13;
    p->nu_min = -1;
    p->nu_max = 3;
    p->t_inc_log2 = 6;
    p->u_max = 18;
    p->abs_limit = -1;
}

/* ------------------------------------------------------------------ output */
typedef struct {
    uint8_t buf[OUTBUF];
    size_t n;
    uint64_t flushed;        /* bytes handed to fn so far; total = flushed + n */
    hsc_write_fn fn;
    void *user;
} sink_t;

static HOT void sink_flush(sink_t *s)
{
    if (s->n) s->fn(s->user, s->buf, s->n);
    s->flushed += s->n;
    s->n = 0;
}

ALWAYS_INLINE uint64_t sink_total(const sink_t *s) { return s->flushed + s->n; }

ALWAYS_INLINE void sink_put(sink_t *s, uint8_t v)
{
    s->buf[s->n++] = v;
    if (s->n == OUTBUF) sink_flush(s);
}

/* Golomb bit writer, 32-bit accumulator, width <= 24 per call */
typedef struct { uint32_t acc; int nbits; } bitw_t;

ALWAYS_INLINE void bw_put24(bitw_t *b, sink_t *s, uint32_t v, int width)
{
    b->acc = (b->acc << width) | (v & ((1u << width) - 1));
    b->nbits += width;
    while (b->nbits >= 8) {
        b->nbits -= 8;
        sink_put(s, (uint8_t)(b->acc >> b->nbits));
    }
}

static void bw_put(bitw_t *b, sink_t *s, uint64_t v, int width)     /* width <= 50 */
{
    while (width > 24) {
        int hi = width - 24 > 24 ? 24 : width - 24;
        bw_put24(b, s, (uint32_t)(v >> (width - hi)), hi);
        width -= hi;
    }
    if (width) bw_put24(b, s, (uint32_t)v, width);
}

static void bw_align(bitw_t *b, sink_t *s)
{
    if (b->nbits) bw_put24(b, s, 0, 8 - b->nbits);
}

/* binary range coder (LZMA style), identical to hsc_v2 */
typedef struct { uint64_t low; uint32_t range; uint8_t cache; uint32_t cache_size; } rce_t;

static void rce_init(rce_t *r) { r->low = 0; r->range = 0xFFFFFFFFu; r->cache = 0; r->cache_size = 1; }

static void rce_shift_low(rce_t *r, sink_t *s)
{
    if ((uint32_t)r->low < 0xFF000000u || (r->low >> 32) != 0) {
        uint8_t carry = (uint8_t)(r->low >> 32);
        uint8_t temp = r->cache;
        do {
            sink_put(s, (uint8_t)(temp + carry));
            temp = 0xFF;
        } while (--r->cache_size != 0);
        r->cache = (uint8_t)(r->low >> 24);
    }
    r->cache_size++;
    r->low = (r->low & 0x00FFFFFFu) << 8;
}

ALWAYS_INLINE void rce_bit(rce_t *r, sink_t *s, uint16_t *prob, int bit)
{
    uint32_t p = *prob;
    uint32_t bound = (r->range >> 11) * p;
    if (!bit) { r->range = bound; *prob = (uint16_t)(p + ((2048 - p) >> 5)); }
    else { r->low += bound; r->range -= bound; *prob = (uint16_t)(p - (p >> 5)); }
    if (r->range < (1u << 24)) {
        r->range <<= 8;
        rce_shift_low(r, s);
        if (r->range < (1u << 24)) { r->range <<= 8; rce_shift_low(r, s); }
    }
}

ALWAYS_INLINE void rce_direct(rce_t *r, sink_t *s, uint32_t v, int n)
{
    while (n-- > 0) {
        r->range >>= 1;
        if ((v >> n) & 1u) r->low += r->range;
        if (r->range < (1u << 24)) { r->range <<= 8; rce_shift_low(r, s); }
    }
}

static void rce_flush(rce_t *r, sink_t *s)
{
    for (int i = 0; i < 5; i++) rce_shift_low(r, s);
}

/* ------------------------------------------------------------------ encoder state */
struct hsc_enc {
    hsc_params p;
    int nx, ny, nz, y;
    int32_t smin, smax, smid;
    int32_t *first, *last, *cur;
    int32_t *w;            /* nz x P */
    uint32_t *N, *A;       /* Golomb statistics; A < 2^24 */
    uint32_t *dbuf;        /* v3: mapped values of one pixel */
    int64_t t0;
    int seg_line0;
    uint32_t *seg_off;
    int nseg;
    sink_t s;
    bitw_t bw;
    rce_t rc;
    uint16_t ctx_unary[NCLASS][UNARY_CTX];
    uint16_t ctx_mant[NCLASS][MANT_CTX];
    uint16_t ctx_dir[NCLASS];
    uint16_t ctx_up[NCLASS][UNARY_CTX];
    uint16_t ctx_down[NCLASS][UNARY_CTX];
    /* dual-core pipeline (A3): producer = pass 1, consumer = pass 2 */
    uint32_t *ring;            /* RING slots x nz mapped values */
    int32_t ring_kind[64], ring_y[64], ring_x[64];
    uint32_t head, tail;       /* slots published / consumed (atomic) */
    int16_t *wsnap;            /* weights at a warm segment start */
    uint32_t snap_pending;     /* 1 while the consumer has not written wsnap (atomic) */
    uint64_t wait_prod, wait_cons;   /* cycles spent waiting for the other side */
    /* band-split pipeline (A3S): core A = pass 1 bands 0..k-1, core B = pass 1 bands k..nz-1 + pass 2 */
    int split_k;
    int32_t *curB, *lastB, *firstB;  /* core B's reconstructed pixels (bands >= k, plus boundary k-3..k-1) */
    int64_t t0B;
    int segB;
    int32_t ring_bc[64][3], ring_br[64][3];   /* boundary bands k-3..k-1: reconstructed and reference */
    const uint16_t *ring_src[64];             /* (unused since v2 of the split) */
    uint16_t *ring_in;                        /* RING x nz input samples, bands >= k copied by core A */
    int32_t *wB;                              /* core B's weights (rows >= k), own allocation */
};

size_t hsc_state_bytes(const hsc_params *p, int nz)
{
    return 3 * (size_t)nz * 4 + (size_t)nz * p->P * 4 + (size_t)nz * 8 + sizeof(struct hsc_enc) - OUTBUF;
}

static void reset_weights(hsc_enc *e)
{
    const int P = e->p.P;
    for (int z = 0; z < e->nz; z++) {
        int pz = z < P ? z : P;
        int32_t wi = (7 << e->p.omega) >> 3;
        for (int i = 0; i < pz; i++) { e->w[(size_t)z * P + i] = wi; wi >>= 3; }
    }
}

static void reset_stats(hsc_enc *e)
{
    for (int z = 0; z < e->nz; z++) { e->N[z] = 2; e->A[z] = 16; }
}

static void reset_contexts(hsc_enc *e)
{
    for (int i = 0; i < NCLASS; i++) {
        e->ctx_dir[i] = 1024;
        for (int j = 0; j < UNARY_CTX; j++) e->ctx_unary[i][j] = e->ctx_up[i][j] = e->ctx_down[i][j] = 1024;
        for (int j = 0; j < MANT_CTX; j++) e->ctx_mant[i][j] = 1024;
    }
}

/* LOCO-I: smallest k with N 2^k >= A (capped at D); CCSDS: largest k <= D with N 2^(k+1) <= A + 49N/128 */
ALWAYS_INLINE int golomb_k(uint32_t N, uint32_t A, int D, int k_rule)
{
    if (k_rule == 0) {
        int k = bitlen32(A) - bitlen32(N);
        if (k < 0) k = 0;
        if ((N << k) < A) k++;
        return k < D ? k : D;
    }
    uint32_t thr = A + ((49 * N) >> 7);
    if (2 * N > thr) return 0;
    int j = bitlen32(thr) - bitlen32(N);
    if ((N << j) > thr) j--;
    return j < D ? j : D;
}

static void set_stats_from_k(hsc_enc *e, int z, int k)
{
    e->N[z] = 2;
    if (e->p.k_rule == 0) e->A[z] = 2u << k;
    else e->A[z] = k == 0 ? 2 : 4u << k;
}

static void put_u32(uint8_t *b, uint32_t v) { b[0] = (uint8_t)v; b[1] = (uint8_t)(v >> 8); b[2] = (uint8_t)(v >> 16); b[3] = (uint8_t)(v >> 24); }

static void write_header(hsc_enc *e)
{
    const hsc_params *p = &e->p;
    uint8_t h[HEADER_BYTES];
    memcpy(h, "HSC2", 4);
    put_u32(h + 4, (uint32_t)e->nx); put_u32(h + 8, (uint32_t)e->ny); put_u32(h + 12, (uint32_t)e->nz);
    h[16] = (uint8_t)p->D; h[17] = (uint8_t)p->is_signed; h[18] = (uint8_t)p->P; h[19] = (uint8_t)p->omega;
    h[20] = (uint8_t)(p->nu_min + 8); h[21] = (uint8_t)(p->nu_max + 8); h[22] = (uint8_t)p->t_inc_log2;
    h[23] = (uint8_t)p->u_max; h[24] = (uint8_t)p->coder;
    uint16_t a = p->abs_limit < 0 ? 0xFFFF : (uint16_t)p->abs_limit;
    h[25] = (uint8_t)a; h[26] = (uint8_t)(a >> 8);
    h[27] = 0xFF; h[28] = 0xFF;                                     /* no noise-adaptive bound */
    h[29] = (uint8_t)p->reset_lines; h[30] = (uint8_t)(p->reset_lines >> 8);
    h[31] = (uint8_t)p->reset_warm; h[32] = (uint8_t)p->k_rule; h[33] = 3;   /* hybrid_k (unused) */
    for (int i = 0; i < HEADER_BYTES; i++) sink_put(&e->s, h[i]);
}

hsc_enc *hsc_create(const hsc_params *p, int nx, int ny, int nz, hsc_write_fn fn, void *user)
{
    if (p->D < 2 || p->D > 16 || p->P < 0 || p->P > 15 || p->omega < 4 || p->omega > 13) return NULL;
    if (p->coder != HSC_GOLOMB && p->coder != HSC_RANGE && p->coder != HSC_RANGE2) return NULL;
    hsc_enc *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->p = *p;
    e->nx = nx; e->ny = ny; e->nz = nz;
    e->smin = p->is_signed ? -(1 << (p->D - 1)) : 0;
    e->smax = p->is_signed ? (1 << (p->D - 1)) - 1 : (int32_t)((1u << p->D) - 1);
    e->smid = p->is_signed ? 0 : 1 << (p->D - 1);
    e->first = calloc((size_t)nz, 4);
    e->last = calloc((size_t)nz, 4);
    e->cur = calloc((size_t)nz, 4);
    e->w = calloc((size_t)nz * (p->P ? p->P : 1), 4);
    e->N = calloc((size_t)nz, 4);
    e->A = calloc((size_t)nz, 4);
    e->dbuf = calloc((size_t)nz, 4);
    if (p->reset_lines) e->seg_off = calloc((size_t)(ny + p->reset_lines - 1) / p->reset_lines, 4);
    if (!e->first || !e->last || !e->cur || !e->w || !e->N || !e->A || !e->dbuf || (p->reset_lines && !e->seg_off)) {
        hsc_destroy(e);
        return NULL;
    }
    e->s.fn = fn;
    e->s.user = user;
    reset_weights(e);
    reset_stats(e);
    reset_contexts(e);
    rce_init(&e->rc);
    write_header(e);
    if (p->reset_lines) e->seg_off[e->nseg++] = (uint32_t)sink_total(&e->s);
    return e;
}

void hsc_destroy(hsc_enc *e)
{
    if (!e) return;
    free(e->first); free(e->last); free(e->cur); free(e->w); free(e->N); free(e->A); free(e->seg_off); free(e->dbuf);
    free(e->ring); free(e->wsnap); free(e->curB); free(e->lastB); free(e->firstB); free(e->ring_in); free(e->wB);
    free(e);
}

static void segment_start(hsc_enc *e, int y)
{
    if (e->p.coder != HSC_GOLOMB) { rce_flush(&e->rc, &e->s); rce_init(&e->rc); }
    else bw_align(&e->bw, &e->s);
    e->seg_off[e->nseg++] = (uint32_t)sink_total(&e->s);
    e->seg_line0 = y;
    reset_contexts(e);
    if (e->p.reset_warm) {
        for (size_t i = 0; i < (size_t)e->nz * e->p.P; i++) {
            uint16_t v = (uint16_t)(int16_t)e->w[i];
            sink_put(&e->s, (uint8_t)v);
            sink_put(&e->s, (uint8_t)(v >> 8));
        }
        for (int z = 0; z < e->nz; z++) {
            int k = golomb_k(e->N[z], e->A[z], e->p.D, e->p.k_rule);
            sink_put(&e->s, (uint8_t)k);
            set_stats_from_k(e, z, k);
        }
    } else {
        reset_weights(e);
        reset_stats(e);
        e->t0 = (int64_t)y * e->nx;
    }
}

/* ------------------------------------------------------------------ entropy coders for one delta */
ALWAYS_INLINE void code_golomb(bitw_t *bw, sink_t *s, uint32_t delta, int k, int u_max, int D)
{
    uint32_t uq = delta >> k;
    if (uq < (uint32_t)u_max) {
        uint32_t word = (1u << k) | (delta & ((1u << k) - 1));
        int len = (int)uq + 1 + k;
        if (len <= 24) bw_put24(bw, s, word, len);
        else { bw_put24(bw, s, 0, len - 24); bw_put24(bw, s, word, 24); }
    } else {
        bw_put(bw, s, delta, u_max + D + 1);
    }
}

ALWAYS_INLINE void code_range1(hsc_enc *e, rce_t *rc, sink_t *s, uint32_t delta, int cls, int nbmax)
{
    uint32_t v = delta + 1;
    int nb = bitlen32(v);
    uint16_t *cu = e->ctx_unary[cls];
    for (int i = 0; i < nb - 1; i++) rce_bit(rc, s, &cu[imin(i, UNARY_CTX - 1)], 1);
    if (nb - 1 < nbmax - 1) rce_bit(rc, s, &cu[imin(nb - 1, UNARY_CTX - 1)], 0);
    if (nb >= 2) {
        rce_bit(rc, s, &e->ctx_mant[cls][imin(nb, MANT_CTX - 1)], (int)((v >> (nb - 2)) & 1));
        rce_direct(rc, s, v & ((1u << (nb - 2)) - 1), nb - 2);
    }
}

ALWAYS_INLINE void code_range2(hsc_enc *e, rce_t *rc, sink_t *s, uint32_t delta, int cls, int nbmax)
{
    uint32_t v = delta + 1;
    int nb = bitlen32(v);
    if (nb > cls) {
        rce_bit(rc, s, &e->ctx_dir[cls], 1);
        uint16_t *cu = e->ctx_up[cls];
        int n = cls + 1;
        for (; n < nb; n++) rce_bit(rc, s, &cu[imin(n - cls - 1, UNARY_CTX - 1)], 1);
        if (n < nbmax) rce_bit(rc, s, &cu[imin(n - cls - 1, UNARY_CTX - 1)], 0);
    } else {
        rce_bit(rc, s, &e->ctx_dir[cls], 0);
        uint16_t *cd = e->ctx_down[cls];
        int n = cls;
        for (; n > nb; n--) rce_bit(rc, s, &cd[imin(cls - n, UNARY_CTX - 1)], 1);
        if (n > 1) rce_bit(rc, s, &cd[imin(cls - n, UNARY_CTX - 1)], 0);
    }
    if (nb >= 2) {
        rce_bit(rc, s, &e->ctx_mant[cls][imin(nb, MANT_CTX - 1)], (int)((v >> (nb - 2)) & 1));
        rce_direct(rc, s, v & ((1u << (nb - 2)) - 1), nb - 2);
    }
}

/* ------------------------------------------------------------------ line encoder */
/* Entropy-code one mapped value and update the Golomb statistics of band z. */
ALWAYS_INLINE void code_delta(hsc_enc *e, bitw_t *bw, rce_t *rc, uint32_t *restrict Nst, uint32_t *restrict Ast,
                              int z, uint32_t delta, int D, int k_rule, int u_max, int nbmax, const int coder)
{
    uint32_t Nz = Nst[z], Az = Ast[z];
    const int k = golomb_k(Nz, Az, D, k_rule);
    if (coder == HSC_GOLOMB) code_golomb(bw, &e->s, delta, k, u_max, D);
    else if (coder == HSC_RANGE) code_range1(e, rc, &e->s, delta, k < NCLASS ? k : NCLASS - 1, nbmax);
    else code_range2(e, rc, &e->s, delta, k < NCLASS ? k : NCLASS - 1, nbmax);
    Az += delta;
    if (++Nz >= GR_RESET) { Az = (Az + 1) >> 1; Nz >>= 1; }
    Nst[z] = Nz;
    Ast[z] = Az;
}

/* Straight-line path for bands z >= 3 of a pixel with a west reference, P = 3 and a positive
 * weight-update shift (always the case for D - omega + nu_min >= 2, e.g. HYPSO-1: D = 16, omega = 13). */
ALWAYS_INLINE int fast3_bands(hsc_enc *e, const uint16_t *restrict src, int32_t *restrict cur, const int32_t *restrict ref,
                              int32_t *restrict wall, uint32_t *restrict Nst, uint32_t *restrict Ast,
                              bitw_t *bw, rce_t *rc, const int nz, const int omega, const int s_shift,
                              const int need_check, const int is_signed, const int32_t smin, const int32_t smax,
                              const int32_t m, const int32_t step, const int32_t wlo, const int32_t whi,
                              const int D, const int k_rule, const int u_max, const int nbmax, const int coder)
{
    const int32_t round = 1 << (omega - 1), half = 1 << (s_shift - 1);
    for (int z = 3; z < nz; z++) {
        PROF_T(c0);
        const int32_t sv = is_signed ? (int32_t)(int16_t)src[z] : (int32_t)src[z];
        if (need_check && (sv < smin || sv > smax)) return -1;
        int32_t *restrict w = wall + (size_t)z * 3;
        const int32_t d0 = cur[z - 1] - ref[z - 1], d1 = cur[z - 2] - ref[z - 2], d2 = cur[z - 3] - ref[z - 3];
        int32_t corr;
        /* |d| < 2^14 and |w| <= 2^15: each product < 2^29, the sum and rounding fit 32 bits exactly */
        if ((((uint32_t)(d0 + 0x4000)) | ((uint32_t)(d1 + 0x4000)) | ((uint32_t)(d2 + 0x4000))) < 0x8000u)
            corr = (w[0] * d0 + w[1] * d1 + w[2] * d2 + round) >> omega;
        else
            corr = (int32_t)(((int64_t)w[0] * d0 + (int64_t)w[1] * d1 + (int64_t)w[2] * d2 + round) >> omega);
        const int32_t pred = clip32(ref[z] + corr, smin, smax);
        PROF_T(c1);
        int32_t q, rec;
        if (m == 0) {
            q = sv - pred;
            rec = sv;
        } else {
            const int32_t d = sv - pred;
            q = d == 0 ? 0 : (d > 0 ? (d + m) / step : -((-d + m) / step));
            rec = clip32(pred + q * step, smin, smax);
        }
        cur[z] = rec;
        if (rec - pred >= 0) {
            w[0] = clip32(w[0] + ((d0 + half) >> s_shift), wlo, whi);
            w[1] = clip32(w[1] + ((d1 + half) >> s_shift), wlo, whi);
            w[2] = clip32(w[2] + ((d2 + half) >> s_shift), wlo, whi);
        } else {
            w[0] = clip32(w[0] + ((half - d0) >> s_shift), wlo, whi);
            w[1] = clip32(w[1] + ((half - d1) >> s_shift), wlo, whi);
            w[2] = clip32(w[2] + ((half - d2) >> s_shift), wlo, whi);
        }
        PROF_T(c2);
        const uint32_t delta = q >= 0 ? (uint32_t)q << 1 : ((uint32_t)(-q) << 1) - 1;
        code_delta(e, bw, rc, Nst, Ast, z, delta, D, k_rule, u_max, nbmax, coder);
        PROF_T(c3);
        PROF_ADD(0, c0, c1);
        PROF_ADD(1, c1, c2);
        PROF_ADD(2, c2, c3);
    }
    return 0;
}

ALWAYS_INLINE int line_impl(hsc_enc *e, const uint16_t *restrict line, const int y, const int coder)
{
    const hsc_params *p = &e->p;
    const int nx = e->nx, nz = e->nz, P = p->P, omega = p->omega, D = p->D, u_max = p->u_max;
    const int k_rule = p->k_rule, is_signed = p->is_signed, nbmax = D + 1;
    const int32_t smin = e->smin, smax = e->smax, smid = e->smid;
    const int32_t m = p->abs_limit > 0 ? p->abs_limit : 0, step = 2 * m + 1;
    const int32_t wlo = -(1 << (omega + 2)), whi = (1 << (omega + 2)) - 1;
    const int32_t round = 1 << (omega - 1);
    const int need_check = !(D == 16 && !is_signed);   /* 16-bit unsigned input always fits */
    uint32_t *restrict Nst = e->N;
    uint32_t *restrict Ast = e->A;
    int32_t *restrict wall = e->w;
    /* coder state in locals; written back at the end of the line */
    bitw_t bw = e->bw;
    rce_t rc = e->rc;

    for (int x = 0; x < nx; x++) {
        const int32_t *restrict ref = x > 0 ? e->last : (y > e->seg_line0 ? e->first : NULL);
        const uint16_t *restrict src = line + (size_t)x * nz;
        int32_t *restrict cur = e->cur;
        const int64_t t = (int64_t)y * nx + x;
        int64_t tt = t - e->t0 - nx;
        int64_t rho = p->nu_min + (tt >= 0 ? (tt >> p->t_inc_log2) : ~((~tt) >> p->t_inc_log2));
        rho = rho < p->nu_min ? p->nu_min : (rho > p->nu_max ? p->nu_max : rho);
        const int s_shift = (int)(rho + D - omega) - 1;
        const int32_t half = s_shift > 0 ? 1 << (s_shift - 1) : 0;
        const int use_fast = ref && P == 3 && s_shift > 0 && nz > 3;
        const int zend = use_fast ? 3 : nz;

        for (int z = 0; z < zend; z++) {
            PROF_T(c0);
            const int32_t sv = is_signed ? (int32_t)(int16_t)src[z] : (int32_t)src[z];
            if (need_check && (sv < smin || sv > smax)) return -1;
            const int pz = z < P ? z : P;
            int32_t *restrict w = wall + (size_t)z * P;
            int32_t pred, d0 = 0, d1 = 0, d2 = 0;
            int32_t dv[15];
            const int fast3 = ref && pz == 3;
            if (!ref) {
                pred = z > 0 ? cur[z - 1] : smid;
            } else {
                int64_t dhat;
                if (fast3) {
                    d0 = cur[z - 1] - ref[z - 1];
                    d1 = cur[z - 2] - ref[z - 2];
                    d2 = cur[z - 3] - ref[z - 3];
                    dhat = (int64_t)w[0] * d0 + (int64_t)w[1] * d1 + (int64_t)w[2] * d2;
                } else {
                    dhat = 0;
                    for (int i = 0; i < pz; i++) {
                        dv[i] = cur[z - 1 - i] - ref[z - 1 - i];
                        dhat += (int64_t)w[i] * dv[i];
                    }
                }
                pred = clip32(ref[z] + (int32_t)((dhat + round) >> omega), smin, smax);
            }
            PROF_T(c1);
            int32_t q, rec;
            if (m == 0) {
                q = sv - pred;
                rec = sv;
            } else {
                const int32_t d = sv - pred;
                q = d == 0 ? 0 : (d > 0 ? (d + m) / step : -((-d + m) / step));
                rec = clip32(pred + q * step, smin, smax);
            }
            cur[z] = rec;
            if (ref && pz) {
                const int pos = rec - pred >= 0;
                if (fast3 && s_shift > 0) {
                    if (pos) {
                        w[0] = clip32(w[0] + ((d0 + half) >> s_shift), wlo, whi);
                        w[1] = clip32(w[1] + ((d1 + half) >> s_shift), wlo, whi);
                        w[2] = clip32(w[2] + ((d2 + half) >> s_shift), wlo, whi);
                    } else {
                        w[0] = clip32(w[0] + ((half - d0) >> s_shift), wlo, whi);
                        w[1] = clip32(w[1] + ((half - d1) >> s_shift), wlo, whi);
                        w[2] = clip32(w[2] + ((half - d2) >> s_shift), wlo, whi);
                    }
                } else {
                    if (fast3) { dv[0] = d0; dv[1] = d1; dv[2] = d2; }
                    for (int i = 0; i < pz; i++) {
                        int32_t u = pos ? dv[i] : -dv[i];
                        if (s_shift > 0) {
                            w[i] = clip32(w[i] + ((u + half) >> s_shift), wlo, whi);
                        } else {
                            int64_t nv = (int64_t)w[i] + (int64_t)u * ((int64_t)1 << (-s_shift));
                            w[i] = (int32_t)(nv < wlo ? wlo : (nv > whi ? whi : nv));
                        }
                    }
                }
            }
            PROF_T(c2);
            const uint32_t delta = q >= 0 ? (uint32_t)q << 1 : ((uint32_t)(-q) << 1) - 1;
            code_delta(e, &bw, &rc, Nst, Ast, z, delta, D, k_rule, u_max, nbmax, coder);
            PROF_T(c3);
            PROF_ADD(0, c0, c1);
            PROF_ADD(1, c1, c2);
            PROF_ADD(2, c2, c3);
        }
        if (use_fast && fast3_bands(e, src, cur, ref, wall, Nst, Ast, &bw, &rc, nz, omega, s_shift, need_check,
                                    is_signed, smin, smax, m, step, wlo, whi, D, k_rule, u_max, nbmax, coder)) return -1;
        if (x == 0) memcpy(e->first, cur, (size_t)nz * 4);
        e->cur = e->last;
        e->last = cur;
    }
    e->bw = bw;
    e->rc = rc;
    return 0;
}

/* ------------------------------------------------------------------ v3 implementation (A3 / C3)
 * Same bitstream as line_impl() for D = 16 unsigned, omega = 13, P = 3, u_max = 18, nu_min >= -1.
 * Each pixel is coded in two passes so that each loop keeps few live values (the single-pass loop
 * spilled heavily to the stack on the 16-register Xtensa window):
 *   pass 1: prediction, quantizer, reconstruction and weight update of all bands -> mapped values
 *   pass 2: entropy coding of the mapped values in band order (word-based writer for Golomb).    */
#define V3_OMEGA 13
#define V3_SMAX 65535
#define V3_SMID 32768
#define V3_ROUND (1 << (V3_OMEGA - 1))
#define V3_WLO (-(1 << (V3_OMEGA + 2)))
#define V3_WHI ((1 << (V3_OMEGA + 2)) - 1)

#define V3_QUANT(sv, pred, q, rec)                                                               \
    do {                                                                                         \
        if (lossless) { q = (sv) - (pred); rec = (sv); }                                         \
        else {                                                                                   \
            const int32_t d_ = (sv) - (pred);                                                    \
            q = d_ == 0 ? 0 : (d_ > 0 ? (d_ + m) / step : -((-d_ + m) / step));                 \
            rec = clip32((pred) + q * step, 0, V3_SMAX);                                         \
        }                                                                                        \
    } while (0)
#define V3_ZZ(q) ((q) >= 0 ? (uint32_t)(q) << 1 : ((uint32_t)(-(q)) << 1) - 1)

/* pass 1 for bands z0 .. z1-1 of one pixel (cur / ref must hold bands z0-3 .. z0-1 when z0 > 0) */
ALWAYS_INLINE void v3_pass1_range(const uint16_t *restrict src, int32_t *restrict cur, const int32_t *restrict ref,
                                  int32_t *restrict wall, uint32_t *restrict delta, const int z0, const int z1,
                                  const int s_shift, const int lossless, const int32_t m, const int32_t step)
{
    if (!ref) {                                          /* first pixel of a segment: previous band only */
        for (int z = z0; z < z1; z++) {
            const int32_t sv = src[z], pred = z > 0 ? cur[z - 1] : V3_SMID;
            int32_t q, rec;
            V3_QUANT(sv, pred, q, rec);
            cur[z] = rec;
            delta[z] = V3_ZZ(q);
        }
        return;
    }
    const int32_t half = 1 << (s_shift - 1);
    const int zfirst = z1 < 3 ? z1 : 3;
    for (int z = z0; z < zfirst; z++) {                  /* bands 0..2: z previous bands */
        const int32_t sv = src[z];
        int32_t *restrict w = wall + (size_t)z * 3;
        int64_t dhat = 0;
        for (int i = 0; i < z; i++) dhat += (int64_t)w[i] * (cur[z - 1 - i] - ref[z - 1 - i]);
        const int32_t pred = clip32(ref[z] + (int32_t)((dhat + V3_ROUND) >> V3_OMEGA), 0, V3_SMAX);
        int32_t q, rec;
        V3_QUANT(sv, pred, q, rec);
        cur[z] = rec;
        const int pos = rec - pred >= 0;
        for (int i = 0; i < z; i++) {
            int32_t u = cur[z - 1 - i] - ref[z - 1 - i];
            if (!pos) u = -u;
            w[i] = clip32(w[i] + ((u + half) >> s_shift), V3_WLO, V3_WHI);
        }
        delta[z] = V3_ZZ(q);
    }
    for (int z = z0 > 3 ? z0 : 3; z < z1; z++) {         /* bands 3..: unrolled 3-band predictor */
        const int32_t sv = src[z];
        int32_t *restrict w = wall + (size_t)z * 3;
        const int32_t d0 = cur[z - 1] - ref[z - 1], d1 = cur[z - 2] - ref[z - 2], d2 = cur[z - 3] - ref[z - 3];
        int32_t corr;
        if ((((uint32_t)(d0 + 0x4000)) | ((uint32_t)(d1 + 0x4000)) | ((uint32_t)(d2 + 0x4000))) < 0x8000u)
            corr = (w[0] * d0 + w[1] * d1 + w[2] * d2 + V3_ROUND) >> V3_OMEGA;
        else
            corr = (int32_t)(((int64_t)w[0] * d0 + (int64_t)w[1] * d1 + (int64_t)w[2] * d2 + V3_ROUND) >> V3_OMEGA);
        const int32_t pred = clip32(ref[z] + corr, 0, V3_SMAX);
        int32_t q, rec;
        V3_QUANT(sv, pred, q, rec);
        cur[z] = rec;
        if (rec - pred >= 0) {
            w[0] = clip32(w[0] + ((d0 + half) >> s_shift), V3_WLO, V3_WHI);
            w[1] = clip32(w[1] + ((d1 + half) >> s_shift), V3_WLO, V3_WHI);
            w[2] = clip32(w[2] + ((d2 + half) >> s_shift), V3_WLO, V3_WHI);
        } else {
            w[0] = clip32(w[0] + ((half - d0) >> s_shift), V3_WLO, V3_WHI);
            w[1] = clip32(w[1] + ((half - d1) >> s_shift), V3_WLO, V3_WHI);
            w[2] = clip32(w[2] + ((half - d2) >> s_shift), V3_WLO, V3_WHI);
        }
        delta[z] = V3_ZZ(q);
    }
}

ALWAYS_INLINE void v3_pass1(const uint16_t *restrict src, int32_t *restrict cur, const int32_t *restrict ref,
                            int32_t *restrict wall, uint32_t *restrict delta, const int nz, const int s_shift,
                            const int lossless, const int32_t m, const int32_t step)
{
    v3_pass1_range(src, cur, ref, wall, delta, 0, nz, s_shift, lossless, m, step);
}

/* word-based MSB-first bit writer: bb holds 32 - nfree pending bits at the top */
typedef struct { uint32_t bb; int nfree; uint8_t *op; } ww_t;

ALWAYS_INLINE void ww_room(hsc_enc *e, ww_t *w, int bytes)
{
    if (e->s.buf + OUTBUF - w->op < bytes) {
        e->s.n = (size_t)(w->op - e->s.buf);
        sink_flush(&e->s);
        w->op = e->s.buf;
    }
}

ALWAYS_INLINE void ww_put(hsc_enc *e, ww_t *w, uint32_t v, int len)       /* 1 <= len <= 32, v < 2^len */
{
    if (len < w->nfree) {
        w->nfree -= len;
        w->bb |= v << w->nfree;
    } else {
        const int r = len - w->nfree;
        const uint32_t word = w->bb | (v >> r);
        ww_room(e, w, 4);
        w->op[0] = (uint8_t)(word >> 24); w->op[1] = (uint8_t)(word >> 16);
        w->op[2] = (uint8_t)(word >> 8);  w->op[3] = (uint8_t)word;
        w->op += 4;
        w->nfree = 32 - r;
        w->bb = r ? v << w->nfree : 0;
    }
}

ALWAYS_INLINE void v3_pass2_golomb(hsc_enc *e, ww_t *w, const uint32_t *restrict delta, uint32_t *restrict Nst,
                                   uint32_t *restrict Ast, const int nz)
{
    for (int z = 0; z < nz; z++) {
        const uint32_t d = delta[z];
        uint32_t Nz = Nst[z], Az = Ast[z];
        const int k = golomb_k(Nz, Az, 16, 1);                        /* CCSDS rule, D = 16 */
        const uint32_t uq = d >> k;
        if (uq < 18) {
            const uint32_t word = (1u << k) | (d & ((1u << k) - 1));
            const int len = (int)uq + 1 + k;
            if (len <= 24) ww_put(e, w, word, len);
            else { ww_put(e, w, 0, len - 24); ww_put(e, w, word, 24); }   /* word < 2^17 */
        } else {
            ww_put(e, w, 0, 18);                                       /* escape: u_max zeros + D + 1 bits */
            ww_put(e, w, d, 17);
        }
        Az += d;
        if (++Nz >= GR_RESET) { Az = (Az + 1) >> 1; Nz >>= 1; }
        Nst[z] = Nz;
        Ast[z] = Az;
    }
}

ALWAYS_INLINE void v3_pass2_range2(hsc_enc *e, rce_t *rc, const uint32_t *restrict delta, uint32_t *restrict Nst,
                                   uint32_t *restrict Ast, const int nz)
{
    for (int z = 0; z < nz; z++) {
        const uint32_t d = delta[z];
        uint32_t Nz = Nst[z], Az = Ast[z];
        const int k = golomb_k(Nz, Az, 16, 0);                        /* LOCO-I rule, D = 16 */
        code_range2(e, rc, &e->s, d, k < NCLASS ? k : NCLASS - 1, 17);
        Az += d;
        if (++Nz >= GR_RESET) { Az = (Az + 1) >> 1; Nz >>= 1; }
        Nst[z] = Nz;
        Ast[z] = Az;
    }
}

ALWAYS_INLINE int line_v3(hsc_enc *e, const uint16_t *restrict line, const int y, const int coder, const int lossless)
{
    const hsc_params *p = &e->p;
    const int nx = e->nx, nz = e->nz;
    const int32_t m = lossless ? 0 : p->abs_limit, step = 2 * m + 1;
    uint32_t *restrict delta = e->dbuf;
    ww_t w;
    rce_t rc;
    if (coder == HSC_GOLOMB) {
        const int nb = e->bw.nbits;
        w.bb = nb ? (e->bw.acc & ((1u << nb) - 1)) << (32 - nb) : 0;
        w.nfree = 32 - nb;
        w.op = e->s.buf + e->s.n;
    } else {
        rc = e->rc;
    }
    for (int x = 0; x < nx; x++) {
        const int32_t *ref = x > 0 ? e->last : (y > e->seg_line0 ? e->first : NULL);
        int32_t *cur = e->cur;
        const int64_t tt = (int64_t)y * nx + x - e->t0 - nx;
        int64_t rho = p->nu_min + (tt >= 0 ? (tt >> p->t_inc_log2) : ~((~tt) >> p->t_inc_log2));
        rho = rho < p->nu_min ? p->nu_min : (rho > p->nu_max ? p->nu_max : rho);
        const int s_shift = (int)(rho + 16 - V3_OMEGA) - 1;            /* >= 1 since nu_min >= -1 */
        v3_pass1(line + (size_t)x * nz, cur, ref, e->w, delta, nz, s_shift, lossless, m, step);
        if (coder == HSC_GOLOMB) v3_pass2_golomb(e, &w, delta, e->N, e->A, nz);
        else v3_pass2_range2(e, &rc, delta, e->N, e->A, nz);
        if (x == 0) memcpy(e->first, cur, (size_t)nz * 4);
        e->cur = e->last;
        e->last = cur;
    }
    if (coder == HSC_GOLOMB) {                         /* back to the byte-level writer state */
        int pending = 32 - w.nfree;
        while (pending >= 8) {
            ww_room(e, &w, 1);
            *w.op++ = (uint8_t)(w.bb >> 24);
            w.bb <<= 8;
            pending -= 8;
        }
        e->s.n = (size_t)(w.op - e->s.buf);
        e->bw.acc = pending ? w.bb >> (32 - pending) : 0;
        e->bw.nbits = pending;
    } else {
        e->rc = rc;
    }
    return 0;
}

static int v3_applicable(const hsc_params *p)
{
    return p->impl3 && p->D == 16 && !p->is_signed && p->omega == 13 && p->P == 3 && p->u_max == 18 &&
           p->nu_min >= -1 && ((p->coder == HSC_GOLOMB && p->k_rule == 1) || (p->coder == HSC_RANGE2 && p->k_rule == 0));
}

static HOT int line_v3_golomb_ll(hsc_enc *e, const uint16_t *l, int y) { return line_v3(e, l, y, HSC_GOLOMB, 1); }
static HOT int line_v3_golomb_nl(hsc_enc *e, const uint16_t *l, int y) { return line_v3(e, l, y, HSC_GOLOMB, 0); }
static HOT int line_v3_range2_ll(hsc_enc *e, const uint16_t *l, int y) { return line_v3(e, l, y, HSC_RANGE2, 1); }
static HOT int line_v3_range2_nl(hsc_enc *e, const uint16_t *l, int y) { return line_v3(e, l, y, HSC_RANGE2, 0); }

/* ------------------------------------------------------------------ dual-core pipeline (A3)
 * Producer (one core) runs pass 1 for every pixel and publishes the pixel's mapped values in a ring;
 * the consumer (other core) runs pass 2 (Golomb coding) in the same pixel order.  The passes share no
 * state (pass 1: weights, reconstructed pixels; pass 2: statistics, bit writer, output), so the
 * output is exactly the single-core bitstream.  Segment starts travel through the ring as markers; for
 * a warm start the producer snapshots the weights, the consumer writes them and the k values.  */
#define RING 64
enum { SLOT_PIXEL = 0, SLOT_SEGMENT = 1, SLOT_END = 2 };

#ifdef ESP_PLATFORM
#include "esp_cpu.h"
#define CYC() esp_cpu_get_cycle_count()
#else
#define CYC() 0u
#endif

ALWAYS_INLINE uint32_t ld_acq(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
ALWAYS_INLINE void st_rel(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

uint64_t hsc_dual_wait_cycles(const hsc_enc *e, int consumer) { return consumer ? e->wait_cons : e->wait_prod; }

int hsc_dual_supported(const hsc_enc *e) { return v3_applicable(&e->p) && e->p.coder == HSC_GOLOMB; }

int hsc_dual_begin(hsc_enc *e)
{
    if (!hsc_dual_supported(e)) return -1;
#ifdef ESP_PLATFORM
    e->ring = heap_caps_malloc((size_t)RING * e->nz * 4, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#else
    e->ring = malloc((size_t)RING * e->nz * 4);
#endif
    e->wsnap = calloc((size_t)e->nz * e->p.P, sizeof(int16_t));
    e->head = e->tail = 0;
    e->snap_pending = 0;
    e->wait_prod = e->wait_cons = 0;
    return e->ring && e->wsnap ? 0 : -1;
}

ALWAYS_INLINE uint32_t *producer_slot(hsc_enc *e)          /* wait for a free slot */
{
    const uint32_t h = e->head;
    if (h - ld_acq(&e->tail) >= RING) {
        const uint32_t c0 = CYC();
        while (h - ld_acq(&e->tail) >= RING) { }
        e->wait_prod += (uint32_t)(CYC() - c0);
    }
    return e->ring + (size_t)(h % RING) * e->nz;
}

ALWAYS_INLINE void producer_publish(hsc_enc *e, int kind, int y, int x)
{
    const uint32_t h = e->head, i = h % RING;
    e->ring_kind[i] = kind; e->ring_y[i] = y; e->ring_x[i] = x;
    st_rel(&e->head, h + 1);
}

ALWAYS_INLINE int dual_line_impl(hsc_enc *e, const uint16_t *restrict line, const int lossless)
{
    const hsc_params *p = &e->p;
    if (e->y >= e->ny) return -1;
    const int y = e->y++;
    const int nx = e->nx, nz = e->nz;
    if (p->reset_lines && y > 0 && y % p->reset_lines == 0) {
        if (ld_acq(&e->snap_pending)) {                    /* previous snapshot written? */
            const uint32_t c0 = CYC();
            while (ld_acq(&e->snap_pending)) { }
            e->wait_prod += (uint32_t)(CYC() - c0);
        }
        if (p->reset_warm) {
            for (size_t i = 0; i < (size_t)nz * p->P; i++) e->wsnap[i] = (int16_t)e->w[i];
        } else {
            reset_weights(e);
            e->t0 = (int64_t)y * nx;
        }
        e->seg_line0 = y;
        st_rel(&e->snap_pending, 1);
        producer_slot(e);
        producer_publish(e, SLOT_SEGMENT, y, 0);
    }
    const int32_t m = lossless ? 0 : p->abs_limit, step = 2 * m + 1;
    for (int x = 0; x < nx; x++) {
        const int32_t *ref = x > 0 ? e->last : (y > e->seg_line0 ? e->first : NULL);
        int32_t *cur = e->cur;
        const int64_t tt = (int64_t)y * nx + x - e->t0 - nx;
        int64_t rho = p->nu_min + (tt >= 0 ? (tt >> p->t_inc_log2) : ~((~tt) >> p->t_inc_log2));
        rho = rho < p->nu_min ? p->nu_min : (rho > p->nu_max ? p->nu_max : rho);
        const int s_shift = (int)(rho + 16 - V3_OMEGA) - 1;
        uint32_t *slot = producer_slot(e);
        v3_pass1(line + (size_t)x * nz, cur, ref, e->w, slot, nz, s_shift, lossless, m, step);
        producer_publish(e, SLOT_PIXEL, y, x);
        if (x == 0) memcpy(e->first, cur, (size_t)nz * 4);
        e->cur = e->last;
        e->last = cur;
    }
    return 0;
}

static HOT_A int dual_line_ll(hsc_enc *e, const uint16_t *l) { return dual_line_impl(e, l, 1); }
static HOT_A int dual_line_nl(hsc_enc *e, const uint16_t *l) { return dual_line_impl(e, l, 0); }

HOT_A int hsc_dual_line(hsc_enc *e, const uint16_t *line)
{
    return e->p.abs_limit <= 0 ? dual_line_ll(e, line) : dual_line_nl(e, line);
}

void hsc_dual_end(hsc_enc *e)
{
    producer_slot(e);
    producer_publish(e, SLOT_END, e->y, 0);
}

/* pad the word writer to a byte boundary and move all whole bytes to the sink */
static HOT void ww_align_flush(hsc_enc *e, ww_t *w)
{
    int pending = 32 - w->nfree;
    if (pending & 7) {
        ww_put(e, w, 0, 8 - (pending & 7));
        pending = 32 - w->nfree;
    }
    while (pending >= 8) {
        ww_room(e, w, 1);
        *w->op++ = (uint8_t)(w->bb >> 24);
        w->bb <<= 8;
        pending -= 8;
    }
    w->bb = 0;
    w->nfree = 32;
    e->s.n = (size_t)(w->op - e->s.buf);
}

HOT int hsc_dual_consume(hsc_enc *e, hsc_line_cb cb, void *user)
{
    const int nx = e->nx, nz = e->nz;
    ww_t w;
    const int nb = e->bw.nbits;
    w.bb = nb ? (e->bw.acc & ((1u << nb) - 1)) << (32 - nb) : 0;
    w.nfree = 32 - nb;
    w.op = e->s.buf + e->s.n;
    for (;;) {
        const uint32_t t = e->tail;
        if (ld_acq(&e->head) == t) {
            const uint32_t c0 = CYC();
            while (ld_acq(&e->head) == t) { }
            e->wait_cons += (uint32_t)(CYC() - c0);
        }
        const uint32_t i = t % RING;
        const int kind = e->ring_kind[i];
        if (kind == SLOT_PIXEL) {
            v3_pass2_golomb(e, &w, e->ring + (size_t)i * nz, e->N, e->A, nz);
            const int x = e->ring_x[i], y = e->ring_y[i];
            st_rel(&e->tail, t + 1);
            if (x == nx - 1 && cb) cb(y, e->s.flushed + (uint64_t)(w.op - e->s.buf), user);
            continue;
        }
        ww_align_flush(e, &w);
        if (kind == SLOT_END) {
            st_rel(&e->tail, t + 1);
            break;
        }
        /* SLOT_SEGMENT: as segment_start(), consumer side */
        e->seg_off[e->nseg++] = (uint32_t)sink_total(&e->s);
        if (e->p.reset_warm) {
            for (size_t j = 0; j < (size_t)nz * e->p.P; j++) {
                const uint16_t v = (uint16_t)e->wsnap[j];
                sink_put(&e->s, (uint8_t)v);
                sink_put(&e->s, (uint8_t)(v >> 8));
            }
            for (int z = 0; z < nz; z++) {
                const int k = golomb_k(e->N[z], e->A[z], e->p.D, e->p.k_rule);
                sink_put(&e->s, (uint8_t)k);
                set_stats_from_k(e, z, k);
            }
        } else {
            reset_stats(e);
        }
        st_rel(&e->snap_pending, 0);
        w.op = e->s.buf + e->s.n;
        st_rel(&e->tail, t + 1);
    }
    e->bw.acc = 0;
    e->bw.nbits = 0;
    return 0;
}

/* ------------------------------------------------------------------ band-split pipeline (A3S)
 * Core A: pass 1 for bands 0..k-1 of each pixel.  Core B: pass 1 for bands k..nz-1, then pass 2 for all
 * bands.  Per pixel, A hands over the mapped values of its bands, the input pointer, and the
 * reconstructed and reference values of bands k-3..k-1 (B's first bands predict from them).  Every
 * band's weights and reconstructed values belong to one core, so the bitstream equals hsc_line()'s.
 * The input line must stay valid until core B has finished it (line callback).                      */
static void reset_weights_range(const hsc_enc *e, int32_t *wa, int z0, int z1)
{
    const int P = e->p.P;
    for (int z = z0; z < z1; z++) {
        int pz = z < P ? z : P;
        int32_t wi = (7 << e->p.omega) >> 3;
        for (int i = 0; i < pz; i++) { wa[(size_t)z * P + i] = wi; wi >>= 3; }
    }
}

int hsc_split_begin(hsc_enc *e, int k)
{
    if (!v3_applicable(&e->p) || k < 3 || k > e->nz) return -1;
#ifdef ESP_PLATFORM
    e->ring = heap_caps_malloc((size_t)RING * e->nz * 4, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#else
    e->ring = malloc((size_t)RING * e->nz * 4);
#endif
    e->wsnap = calloc((size_t)e->nz * e->p.P, sizeof(int16_t));
    e->head = e->tail = 0;
    e->snap_pending = 0;
    e->wait_prod = e->wait_cons = 0;
    if (!e->ring || !e->wsnap) return -1;
    e->split_k = k;
    e->curB = calloc((size_t)e->nz, 4);
#ifdef ESP_PLATFORM
    e->ring_in = heap_caps_malloc((size_t)RING * e->nz * 2, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    e->wB = heap_caps_malloc((size_t)e->nz * e->p.P * 4, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#else
    e->ring_in = malloc((size_t)RING * e->nz * 2);
    e->wB = malloc((size_t)e->nz * e->p.P * 4);
#endif
    if (e->wB) memcpy(e->wB, e->w, (size_t)e->nz * e->p.P * 4);
    e->lastB = calloc((size_t)e->nz, 4);
    e->firstB = calloc((size_t)e->nz, 4);
    e->t0B = 0;
    e->segB = 0;
    return e->curB && e->lastB && e->firstB && e->ring_in && e->wB ? 0 : -1;
}

ALWAYS_INLINE int s_shift_at(const hsc_params *p, int64_t t, int64_t t0, int nx)
{
    const int64_t tt = t - t0 - nx;
    int64_t rho = p->nu_min + (tt >= 0 ? (tt >> p->t_inc_log2) : ~((~tt) >> p->t_inc_log2));
    rho = rho < p->nu_min ? p->nu_min : (rho > p->nu_max ? p->nu_max : rho);
    return (int)(rho + 16 - V3_OMEGA) - 1;
}

ALWAYS_INLINE int split_line_impl(hsc_enc *e, const uint16_t *restrict line, const int lossless)
{
    const hsc_params *p = &e->p;
    if (e->y >= e->ny) return -1;
    const int y = e->y++;
    const int nx = e->nx, nz = e->nz, k = e->split_k;
    if (p->reset_lines && y > 0 && y % p->reset_lines == 0) {
        if (ld_acq(&e->snap_pending)) {
            const uint32_t c0 = CYC();
            while (ld_acq(&e->snap_pending)) { }
            e->wait_prod += (uint32_t)(CYC() - c0);
        }
        if (p->reset_warm) {
            for (size_t i = 0; i < (size_t)k * p->P; i++) e->wsnap[i] = (int16_t)e->w[i];   /* A's bands */
        } else {
            reset_weights_range(e, e->w, 0, k);
            e->t0 = (int64_t)y * nx;
        }
        e->seg_line0 = y;
        st_rel(&e->snap_pending, 1);
        producer_slot(e);
        producer_publish(e, SLOT_SEGMENT, y, 0);
    }
    const int32_t m = lossless ? 0 : p->abs_limit, step = 2 * m + 1;
    for (int x = 0; x < nx; x++) {
        const int32_t *ref = x > 0 ? e->last : (y > e->seg_line0 ? e->first : NULL);
        int32_t *cur = e->cur;
        const int s_shift = s_shift_at(p, (int64_t)y * nx + x, e->t0, nx);
        const uint16_t *src = line + (size_t)x * nz;
        uint32_t *slot = producer_slot(e);
        v3_pass1_range(src, cur, ref, e->w, slot, 0, k, s_shift, lossless, m, step);
        const uint32_t i = e->head % RING;
        for (int j = 0; j < 3; j++) {
            e->ring_bc[i][j] = cur[k - 3 + j];
            e->ring_br[i][j] = ref ? ref[k - 3 + j] : 0;
        }
        if (k < nz) memcpy(e->ring_in + (size_t)i * nz + k, src + k, (size_t)(nz - k) * 2);
        producer_publish(e, SLOT_PIXEL, y, x);
        if (x == 0) memcpy(e->first, cur, (size_t)k * 4);
        e->cur = e->last;
        e->last = cur;
    }
    return 0;
}

static HOT_A int split_line_ll(hsc_enc *e, const uint16_t *l) { return split_line_impl(e, l, 1); }
static HOT_A int split_line_nl(hsc_enc *e, const uint16_t *l) { return split_line_impl(e, l, 0); }

HOT_A int hsc_split_line(hsc_enc *e, const uint16_t *line)
{
    return e->p.abs_limit <= 0 ? split_line_ll(e, line) : split_line_nl(e, line);
}

ALWAYS_INLINE int split_consume_impl(hsc_enc *e, hsc_line_cb cb, void *user, const int lossless, const int coder)
{
    const hsc_params *p = &e->p;
    const int nx = e->nx, nz = e->nz, k = e->split_k;
    const int32_t m = lossless ? 0 : p->abs_limit, step = 2 * m + 1;
    ww_t w;
    rce_t rc = e->rc;
    const int nb = e->bw.nbits;
    w.bb = nb ? (e->bw.acc & ((1u << nb) - 1)) << (32 - nb) : 0;
    w.nfree = 32 - nb;
    w.op = e->s.buf + e->s.n;
    for (;;) {
        const uint32_t t = e->tail;
        if (ld_acq(&e->head) == t) {
            const uint32_t c0 = CYC();
            while (ld_acq(&e->head) == t) { }
            e->wait_cons += (uint32_t)(CYC() - c0);
        }
        const uint32_t i = t % RING;
        const int kind = e->ring_kind[i];
        if (kind == SLOT_PIXEL) {
            const int x = e->ring_x[i], y = e->ring_y[i];
            uint32_t *slot = e->ring + (size_t)i * nz;
            int32_t *ref = x > 0 ? e->lastB : (y > e->segB ? e->firstB : NULL);
            int32_t *cur = e->curB;
            for (int j = 0; j < 3; j++) {
                cur[k - 3 + j] = e->ring_bc[i][j];
                if (ref) ref[k - 3 + j] = e->ring_br[i][j];
            }
            if (k < nz) {
                const int s_shift = s_shift_at(p, (int64_t)y * nx + x, e->t0B, nx);
                v3_pass1_range(e->ring_in + (size_t)i * nz, cur, ref, e->wB, slot, k, nz, s_shift, lossless, m, step);
            }
            if (coder == HSC_GOLOMB) v3_pass2_golomb(e, &w, slot, e->N, e->A, nz);
            else v3_pass2_range2(e, &rc, slot, e->N, e->A, nz);
            if (x == 0) memcpy(e->firstB, cur, (size_t)nz * 4);
            e->curB = e->lastB;
            e->lastB = cur;
            st_rel(&e->tail, t + 1);
            if (x == nx - 1 && cb)
                cb(y, coder == HSC_GOLOMB ? e->s.flushed + (uint64_t)(w.op - e->s.buf) : sink_total(&e->s), user);
            continue;
        }
        if (coder == HSC_GOLOMB) ww_align_flush(e, &w);
        if (kind == SLOT_END) {
            st_rel(&e->tail, t + 1);
            break;
        }
        if (coder != HSC_GOLOMB) { rce_flush(&rc, &e->s); rce_init(&rc); }
        /* SLOT_SEGMENT: B's half of the reset, then the consumer side of segment_start() */
        const int y = e->ring_y[i];
        if (p->reset_warm) {
            for (size_t j = (size_t)k * p->P; j < (size_t)nz * p->P; j++) e->wsnap[j] = (int16_t)e->wB[j];
        } else {
            reset_weights_range(e, e->wB, k, nz);
            e->t0B = (int64_t)y * nx;
        }
        e->segB = y;
        e->seg_off[e->nseg++] = (uint32_t)sink_total(&e->s);
        reset_contexts(e);
        if (p->reset_warm) {
            for (size_t j = 0; j < (size_t)nz * p->P; j++) {
                const uint16_t v = (uint16_t)e->wsnap[j];
                sink_put(&e->s, (uint8_t)v);
                sink_put(&e->s, (uint8_t)(v >> 8));
            }
            for (int z = 0; z < nz; z++) {
                const int kk = golomb_k(e->N[z], e->A[z], p->D, p->k_rule);
                sink_put(&e->s, (uint8_t)kk);
                set_stats_from_k(e, z, kk);
            }
        } else {
            reset_stats(e);
        }
        st_rel(&e->snap_pending, 0);
        w.op = e->s.buf + e->s.n;
        st_rel(&e->tail, t + 1);
    }
    if (coder == HSC_GOLOMB) { e->bw.acc = 0; e->bw.nbits = 0; }
    else e->rc = rc;                      /* hsc_finish() flushes the range coder */
    return 0;
}

static HOT int split_consume_ll(hsc_enc *e, hsc_line_cb cb, void *u) { return split_consume_impl(e, cb, u, 1, HSC_GOLOMB); }
static HOT int split_consume_nl(hsc_enc *e, hsc_line_cb cb, void *u) { return split_consume_impl(e, cb, u, 0, HSC_GOLOMB); }
static HOT int split_consume_r_ll(hsc_enc *e, hsc_line_cb cb, void *u) { return split_consume_impl(e, cb, u, 1, HSC_RANGE2); }
static HOT int split_consume_r_nl(hsc_enc *e, hsc_line_cb cb, void *u) { return split_consume_impl(e, cb, u, 0, HSC_RANGE2); }

HOT int hsc_split_consume(hsc_enc *e, hsc_line_cb cb, void *user)
{
    const int ll = e->p.abs_limit <= 0;
    if (e->p.coder == HSC_GOLOMB) return ll ? split_consume_ll(e, cb, user) : split_consume_nl(e, cb, user);
    return ll ? split_consume_r_ll(e, cb, user) : split_consume_r_nl(e, cb, user);
}

static int line_golomb(hsc_enc *e, const uint16_t *line, int y) { return line_impl(e, line, y, HSC_GOLOMB); }
static int line_range1(hsc_enc *e, const uint16_t *line, int y) { return line_impl(e, line, y, HSC_RANGE); }
static int line_range2(hsc_enc *e, const uint16_t *line, int y) { return line_impl(e, line, y, HSC_RANGE2); }

HOT int hsc_line(hsc_enc *e, const uint16_t *line)
{
    if (e->y >= e->ny) return -1;
    const int y = e->y++;
    if (e->p.reset_lines && y > 0 && y % e->p.reset_lines == 0) segment_start(e, y);
    if (v3_applicable(&e->p)) {
        const int ll = e->p.abs_limit <= 0;
        if (e->p.coder == HSC_GOLOMB) return ll ? line_v3_golomb_ll(e, line, y) : line_v3_golomb_nl(e, line, y);
        return ll ? line_v3_range2_ll(e, line, y) : line_v3_range2_nl(e, line, y);
    }
    switch (e->p.coder) {
    case HSC_GOLOMB: return line_golomb(e, line, y);
    case HSC_RANGE: return line_range1(e, line, y);
    default: return line_range2(e, line, y);
    }
}

uint64_t hsc_finish(hsc_enc *e)
{
    if (e->p.coder != HSC_GOLOMB) rce_flush(&e->rc, &e->s);
    else bw_align(&e->bw, &e->s);
    if (e->seg_off) {
        uint8_t b[4];
        for (int i = 0; i <= e->nseg; i++) {
            put_u32(b, i < e->nseg ? e->seg_off[i] : (uint32_t)e->nseg);
            for (int j = 0; j < 4; j++) sink_put(&e->s, b[j]);
        }
    }
    sink_flush(&e->s);
    return e->s.flushed;
}
