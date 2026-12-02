/* HSC v3 (EXPERIMENT, tier-2 options on top of v2).  See hsc.h for the options. */
#include "hsc.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NCLASS 17
#define UNARY_CTX 20
#define MANT_CTX 20
#define GR_RESET 64
#define NOISE_SHIFT 4

static int64_t fshr(int64_t v, int s) { return v >= 0 ? (v >> s) : ~((~v) >> s); }
static int64_t iclip(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }
static int64_t iabs(int64_t v) { return v < 0 ? -v : v; }
static int imin(int a, int b) { return a < b ? a : b; }

static void set_err(char *err, size_t n, const char *fmt, ...)
{
    if (!err || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, n, fmt, ap);
    va_end(ap);
}

static int bit_length(uint64_t v)
{
    int n = 0;
    while (v) { n++; v >>= 1; }
    return n;
}

static uint32_t isqrt(uint32_t v)
{
    uint32_t r = 0, b = 1u << 30;
    while (b > v) b >>= 2;
    while (b) {
        if (v >= r + b) { v -= r + b; r = (r >> 1) + b; }
        else r >>= 1;
        b >>= 2;
    }
    return r;
}

/* ------------------------------------------------------------------ parameters */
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
    p->coder = HSC_GOLOMB;
    p->abs_limit = -1;
    p->noise_c = -1;
    p->hybrid_k = 3;
    p->update_every = 1;
}

int hsc_params_check(const hsc_params *p, char *err, size_t errlen)
{
    if (p->D < 2 || p->D > 16) return set_err(err, errlen, "D must be in 2..16"), -1;
    if (p->is_signed != 0 && p->is_signed != 1) return set_err(err, errlen, "is_signed must be set"), -1;
    if (p->P < 0 || p->P > 15) return set_err(err, errlen, "P must be in 0..15"), -1;
    if (p->omega < 4 || p->omega > 13) return set_err(err, errlen, "omega must be in 4..13 (weights stored as int16)"), -1;
    if (!(-6 <= p->nu_min && p->nu_min <= p->nu_max && p->nu_max <= 9)) return set_err(err, errlen, "need -6 <= nu_min <= nu_max <= 9"), -1;
    if (p->t_inc_log2 < 4 || p->t_inc_log2 > 11) return set_err(err, errlen, "t_inc_log2 must be in 4..11"), -1;
    if (p->u_max < 8 || p->u_max > 32) return set_err(err, errlen, "u_max must be in 8..32"), -1;
    if (p->coder < HSC_GOLOMB || p->coder > HSC_RANGE2) return set_err(err, errlen, "unknown coder"), -1;
    if (p->abs_limit >= 0 && p->noise_c >= 0) return set_err(err, errlen, "use either abs_limit or noise_c"), -1;
    if (p->abs_limit > (1 << (p->D - 1)) - 1) return set_err(err, errlen, "abs_limit too large for D"), -1;
    if (p->noise_c > 4095) return set_err(err, errlen, "noise_c must be in 0..4095"), -1;
    if (p->reset_lines < 0 || p->reset_lines > 65535) return set_err(err, errlen, "reset_lines must be in 0..65535"), -1;
    if (p->k_rule != 0 && p->k_rule != 1) return set_err(err, errlen, "k_rule must be 0 or 1"), -1;
    if (p->hybrid_k < 0 || p->hybrid_k > 17) return set_err(err, errlen, "hybrid_k must be in 0..17"), -1;
    if (p->update_every < 1 || p->update_every > 255) return set_err(err, errlen, "update_every must be in 1..255"), -1;
    if (p->k_line != 0 && p->k_line != 1) return set_err(err, errlen, "k_line must be 0 or 1"), -1;
    return 0;
}

/* ------------------------------------------------------------------ byte sink */
typedef struct {
    uint8_t buf[1 << 16];
    size_t n;
    uint64_t total;
    hsc_write_fn fn;
    void *user;
} sink_t;

static void sink_flush(sink_t *s)
{
    if (s->n) s->fn(s->user, s->buf, s->n);
    s->n = 0;
}

static void sink_put(sink_t *s, uint8_t v)
{
    s->buf[s->n++] = v;
    s->total++;
    if (s->n == sizeof s->buf) sink_flush(s);
}

/* ------------------------------------------------------------------ Golomb bits */
typedef struct { uint64_t acc; int nbits; } bitw_t;

static void bw_put(bitw_t *b, sink_t *s, uint64_t v, int width)
{
    if (!width) return;
    b->acc = (b->acc << width) | (v & ((UINT64_C(1) << width) - 1));
    b->nbits += width;
    while (b->nbits >= 8) {
        b->nbits -= 8;
        sink_put(s, (uint8_t)(b->acc >> b->nbits));
    }
}

static void bw_align(bitw_t *b, sink_t *s)
{
    if (b->nbits) bw_put(b, s, 0, 8 - b->nbits);
}

typedef struct { const uint8_t *d; uint64_t nbits, pos; int err; } bitr_t;

static uint64_t br_get(bitr_t *r, int width)
{
    uint64_t v = 0;
    if (r->pos + (uint64_t)width > r->nbits) { r->err = 1; r->pos = r->nbits; return 0; }
    for (int i = 0; i < width; i++, r->pos++)
        v = (v << 1) | ((r->d[r->pos >> 3] >> (7 - (r->pos & 7))) & 1u);
    return v;
}

static void br_align(bitr_t *r) { r->pos = (r->pos + 7) & ~(uint64_t)7; }

/* ------------------------------------------------------------------ range coder (LZMA style) */
typedef struct { uint64_t low; uint32_t range; uint8_t cache; uint64_t cache_size; } rce_t;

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

static void rce_bit(rce_t *r, sink_t *s, uint16_t *prob, int bit)
{
    uint32_t bound = (r->range >> 11) * (*prob);
    if (!bit) { r->range = bound; *prob += (uint16_t)((2048 - *prob) >> 5); }
    else { r->low += bound; r->range -= bound; *prob -= (uint16_t)(*prob >> 5); }
    while (r->range < (1u << 24)) { r->range <<= 8; rce_shift_low(r, s); }
}

static void rce_direct(rce_t *r, sink_t *s, uint64_t v, int n)
{
    while (n-- > 0) {
        r->range >>= 1;
        if ((v >> n) & 1u) r->low += r->range;
        while (r->range < (1u << 24)) { r->range <<= 8; rce_shift_low(r, s); }
    }
}

static void rce_flush(rce_t *r, sink_t *s)
{
    for (int i = 0; i < 5; i++) rce_shift_low(r, s);
}

typedef struct { const uint8_t *d; size_t n, pos; uint32_t range, code; } rcd_t;

static uint8_t rcd_byte(rcd_t *r) { return r->pos < r->n ? r->d[r->pos++] : 0; }

/* starts decoding at byte offset `pos` of d */
static void rcd_init(rcd_t *r, const uint8_t *d, size_t n, size_t pos)
{
    r->d = d; r->n = n; r->pos = pos; r->range = 0xFFFFFFFFu; r->code = 0;
    for (int i = 0; i < 5; i++) r->code = (r->code << 8) | rcd_byte(r);
}

static int rcd_bit(rcd_t *r, uint16_t *prob)
{
    uint32_t bound = (r->range >> 11) * (*prob);
    int bit;
    if (r->code < bound) { r->range = bound; *prob += (uint16_t)((2048 - *prob) >> 5); bit = 0; }
    else { r->code -= bound; r->range -= bound; *prob -= (uint16_t)(*prob >> 5); bit = 1; }
    while (r->range < (1u << 24)) { r->range <<= 8; r->code = (r->code << 8) | rcd_byte(r); }
    return bit;
}

static uint64_t rcd_direct(rcd_t *r, int n)
{
    uint64_t v = 0;
    while (n-- > 0) {
        r->range >>= 1;
        int bit = r->code >= r->range;
        if (bit) r->code -= r->range;
        v = (v << 1) | (uint64_t)bit;
        while (r->range < (1u << 24)) { r->range <<= 8; r->code = (r->code << 8) | rcd_byte(r); }
    }
    return v;
}

/* ------------------------------------------------------------------ state */
typedef struct {
    hsc_params p;
    int nx, ny, nz;
    int64_t smin, smax, smid;
    int32_t *first, *last, *cur;
    int32_t *w;
    uint32_t *N;
    uint64_t *A;
    int32_t *mtab;
    int64_t t0;          /* pixel index where the weight step schedule (re)started */
    int seg_line0;       /* first line of the current segment */
    uint16_t ctx_unary[NCLASS][UNARY_CTX];
    uint16_t ctx_mant[NCLASS][MANT_CTX];
    uint16_t ctx_dir[NCLASS];
    uint16_t ctx_up[NCLASS][UNARY_CTX];
    uint16_t ctx_down[NCLASS][UNARY_CTX];
    int *kl;           /* v3 k_line: k per band for the current line */
    uint64_t *S;       /* v3 k_line: sum of mapped values per band in the current line */
} core_t;

static void reset_weights(core_t *c)
{
    const hsc_params *p = &c->p;
    for (int z = 0; z < c->nz; z++) {
        int pz = z < p->P ? z : p->P;
        int64_t wi = ((int64_t)7 << p->omega) >> 3;
        for (int i = 0; i < pz; i++) { c->w[(size_t)z * p->P + i] = (int32_t)wi; wi >>= 3; }
    }
}

static int golomb_k_raw(uint64_t N, uint64_t A, int kmax, int k_rule);

static void reset_stats(core_t *c)
{
    for (int z = 0; z < c->nz; z++) {
        c->N[z] = 2; c->A[z] = 16;
        if (c->kl) { c->kl[z] = golomb_k_raw(2, 16, c->p.D, c->p.k_rule); c->S[z] = 0; }
    }
}

static void reset_contexts(core_t *c)
{
    for (int i = 0; i < NCLASS; i++) {
        c->ctx_dir[i] = 1024;
        for (int j = 0; j < UNARY_CTX; j++) c->ctx_unary[i][j] = c->ctx_up[i][j] = c->ctx_down[i][j] = 1024;
        for (int j = 0; j < MANT_CTX; j++) c->ctx_mant[i][j] = 1024;
    }
}

static int core_init(core_t *c, const hsc_params *p, int nx, int ny, int nz)
{
    memset(c, 0, sizeof *c);
    c->p = *p;
    c->nx = nx; c->ny = ny; c->nz = nz;
    c->smin = p->is_signed ? -((int64_t)1 << (p->D - 1)) : 0;
    c->smax = p->is_signed ? ((int64_t)1 << (p->D - 1)) - 1 : ((int64_t)1 << p->D) - 1;
    c->smid = p->is_signed ? 0 : ((int64_t)1 << (p->D - 1));
    c->first = calloc((size_t)nz, sizeof(int32_t));
    c->last = calloc((size_t)nz, sizeof(int32_t));
    c->cur = calloc((size_t)nz, sizeof(int32_t));
    c->w = calloc((size_t)nz * (p->P ? p->P : 1), sizeof(int32_t));
    c->N = calloc((size_t)nz, sizeof(uint32_t));
    c->A = calloc((size_t)nz, sizeof(uint64_t));
    c->kl = calloc((size_t)nz, sizeof(int));
    c->S = calloc((size_t)nz, sizeof(uint64_t));
    if (!c->first || !c->last || !c->cur || !c->w || !c->N || !c->A || !c->kl || !c->S) return -1;
    reset_weights(c);
    reset_stats(c);
    reset_contexts(c);
    if (p->noise_c >= 0) {
        size_t n = (size_t)((c->smax - c->smin) >> NOISE_SHIFT) + 1;
        c->mtab = malloc(n * sizeof(int32_t));
        if (!c->mtab) return -1;
        int64_t mmax = ((int64_t)1 << (p->D - 1)) - 1;
        for (size_t i = 0; i < n; i++) {
            int64_t centre = c->smin + ((int64_t)i << NOISE_SHIFT) + (1 << (NOISE_SHIFT - 1));
            if (centre < 0) centre = 0;
            int64_t m = ((int64_t)p->noise_c * isqrt((uint32_t)centre)) >> 6;
            c->mtab[i] = (int32_t)(m > mmax ? mmax : m);
        }
    }
    return 0;
}

static void core_free(core_t *c)
{
    free(c->first); free(c->last); free(c->cur); free(c->w); free(c->N); free(c->A); free(c->mtab); free(c->kl); free(c->S);
    memset(c, 0, sizeof *c);
}

size_t hsc_state_bytes(const hsc_params *p, int nz)
{
    size_t b = 3 * (size_t)nz * 4 + (size_t)nz * p->P * 4 + (size_t)nz * (4 + 8);
    if (p->coder == HSC_RANGE || p->coder == HSC_HYBRID) b += sizeof(uint16_t) * NCLASS * (UNARY_CTX + MANT_CTX);
    if (p->coder == HSC_RANGE2) b += sizeof(uint16_t) * NCLASS * (1 + 2 * UNARY_CTX + MANT_CTX);
    if (p->noise_c >= 0) b += (size_t)((((int64_t)1 << p->D) >> NOISE_SHIFT) + 1) * 4;
    return b;
}

static int64_t predict(const core_t *c, const int32_t *ref, int z)
{
    const hsc_params *p = &c->p;
    if (!ref) return z > 0 ? c->cur[z - 1] : c->smid;
    int pz = z < p->P ? z : p->P;
    const int32_t *w = c->w + (size_t)z * p->P;
    int64_t dhat = 0;
    for (int i = 1; i <= pz; i++) dhat += (int64_t)w[i - 1] * ((int64_t)c->cur[z - i] - ref[z - i]);
    return iclip(ref[z] + fshr(dhat + ((int64_t)1 << (p->omega - 1)), p->omega), c->smin, c->smax);
}

static int64_t max_err(const core_t *c, int64_t pred)
{
    if (c->mtab) return c->mtab[(pred - c->smin) >> NOISE_SHIFT];
    return c->p.abs_limit > 0 ? c->p.abs_limit : 0;
}

static void update_weights(core_t *c, const int32_t *ref, int z, int64_t t, int64_t e)
{
    const hsc_params *p = &c->p;
    int pz = z < p->P ? z : p->P;
    if (!ref || !pz) return;
    int64_t rho = iclip(p->nu_min + fshr(t - c->t0 - c->nx, p->t_inc_log2), p->nu_min, p->nu_max) + p->D - p->omega;
    int64_t s = rho - 1, sg = e >= 0 ? 1 : -1;
    int64_t lo = -((int64_t)1 << (p->omega + 2)), hi = ((int64_t)1 << (p->omega + 2)) - 1;
    int32_t *w = c->w + (size_t)z * p->P;
    for (int i = 1; i <= pz; i++) {
        int64_t u = sg * ((int64_t)c->cur[z - i] - ref[z - i]);
        int64_t d = s <= 0 ? u * ((int64_t)1 << (-s)) : fshr(u + ((int64_t)1 << (s - 1)), (int)s);
        w[i - 1] = (int32_t)iclip(w[i - 1] + d, lo, hi);
    }
}

static int golomb_k_raw(uint64_t N, uint64_t A, int kmax, int k_rule)
{
    if (k_rule == 0) {
        int k = 0;
        while ((N << k) < A && k < kmax) k++;
        return k;
    }
    uint64_t thr = A + ((49 * N) >> 7);              /* CCSDS-123 5.4.3.2.3.3 */
    if (2 * N > thr) return 0;
    int k = 1;
    while (k < kmax && (N << (k + 1)) <= thr) k++;
    return k;
}

static int golomb_k(const core_t *c, int z)
{
    if (c->p.k_line) return c->kl[z];
    return golomb_k_raw(c->N[z], c->A[z], c->p.D, c->p.k_rule);
}

/* v3 k_line: at the end of a line, the next line's k from this line's mean */
static void line_end_k(core_t *c)
{
    if (!c->p.k_line) return;
    for (int z = 0; z < c->nz; z++) {
        c->kl[z] = golomb_k_raw((uint64_t)c->nx, c->S[z], c->p.D, c->p.k_rule);
        c->S[z] = 0;
    }
}

static void update_stats(core_t *c, int z, uint64_t delta)
{
    if (c->p.k_line) c->S[z] += delta;
    c->A[z] += delta;
    if (++c->N[z] >= GR_RESET) {
        c->A[z] = (c->A[z] + 1) >> 1;
        c->N[z] >>= 1;
    }
}

static int64_t quantize(int64_t d, int64_t m)
{
    if (m == 0 || d == 0) return d;
    int64_t q = (iabs(d) + m) / (2 * m + 1);
    return d > 0 ? q : -q;
}

/* reference pixel for (x, y): west, or the first pixel of the previous line inside the segment */
static const int32_t *ref_for(const core_t *c, int x, int y)
{
    if (x > 0) return c->last;
    return y > c->seg_line0 ? c->first : NULL;
}

/* ------------------------------------------------------------------ header */
#define HEADER_BYTES 36

static void put_u32(uint8_t *b, uint32_t v) { b[0] = (uint8_t)v; b[1] = (uint8_t)(v >> 8); b[2] = (uint8_t)(v >> 16); b[3] = (uint8_t)(v >> 24); }
static uint32_t get_u32(const uint8_t *b) { return b[0] | (b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24); }

static void write_header(sink_t *s, const hsc_params *p, int nx, int ny, int nz)
{
    uint8_t h[HEADER_BYTES];
    memcpy(h, "HSC3", 4);
    put_u32(h + 4, (uint32_t)nx); put_u32(h + 8, (uint32_t)ny); put_u32(h + 12, (uint32_t)nz);
    h[16] = (uint8_t)p->D; h[17] = (uint8_t)p->is_signed; h[18] = (uint8_t)p->P; h[19] = (uint8_t)p->omega;
    h[20] = (uint8_t)(p->nu_min + 8); h[21] = (uint8_t)(p->nu_max + 8); h[22] = (uint8_t)p->t_inc_log2;
    h[23] = (uint8_t)p->u_max; h[24] = (uint8_t)p->coder;
    uint16_t a = p->abs_limit < 0 ? 0xFFFF : (uint16_t)p->abs_limit;
    uint16_t nc = p->noise_c < 0 ? 0xFFFF : (uint16_t)p->noise_c;
    h[25] = (uint8_t)a; h[26] = (uint8_t)(a >> 8); h[27] = (uint8_t)nc; h[28] = (uint8_t)(nc >> 8);
    h[29] = (uint8_t)p->reset_lines; h[30] = (uint8_t)(p->reset_lines >> 8);
    h[31] = (uint8_t)p->reset_warm; h[32] = (uint8_t)p->k_rule; h[33] = (uint8_t)p->hybrid_k;
    h[34] = (uint8_t)p->update_every; h[35] = (uint8_t)p->k_line;
    for (int i = 0; i < HEADER_BYTES; i++) sink_put(s, h[i]);
}

static int read_header(const uint8_t *h, size_t len, hsc_params *p, int *nx, int *ny, int *nz, char *err, size_t errlen)
{
    if (len < HEADER_BYTES || memcmp(h, "HSC3", 4)) return set_err(err, errlen, "not an HSC3 stream"), -1;
    hsc_params_default(p);
    *nx = (int)get_u32(h + 4); *ny = (int)get_u32(h + 8); *nz = (int)get_u32(h + 12);
    p->D = h[16]; p->is_signed = h[17]; p->P = h[18]; p->omega = h[19];
    p->nu_min = h[20] - 8; p->nu_max = h[21] - 8; p->t_inc_log2 = h[22]; p->u_max = h[23]; p->coder = h[24];
    uint16_t a = (uint16_t)(h[25] | (h[26] << 8)), nc = (uint16_t)(h[27] | (h[28] << 8));
    p->abs_limit = a == 0xFFFF ? -1 : a;
    p->noise_c = nc == 0xFFFF ? -1 : nc;
    p->reset_lines = h[29] | (h[30] << 8);
    p->reset_warm = h[31]; p->k_rule = h[32]; p->hybrid_k = h[33];
    p->update_every = h[34]; p->k_line = h[35];
    return hsc_params_check(p, err, errlen);
}

/* ------------------------------------------------------------------ entropy coding of one delta */
typedef struct {
    sink_t *s; bitw_t *bw; rce_t *rc;       /* encoder side */
    bitr_t *br; rcd_t *rd;                   /* decoder side */
} io_t;

/* v1 binarisation: bit length in unary from 1, first mantissa bit adaptive, rest raw */
static void enc_range1(core_t *c, io_t *io, int cls, uint64_t delta)
{
    uint64_t v = delta + 1;
    int nb = bit_length(v), nbmax = c->p.D + 1;
    for (int i = 0; i < nb - 1; i++) rce_bit(io->rc, io->s, &c->ctx_unary[cls][imin(i, UNARY_CTX - 1)], 1);
    if (nb - 1 < nbmax - 1) rce_bit(io->rc, io->s, &c->ctx_unary[cls][imin(nb - 1, UNARY_CTX - 1)], 0);
    if (nb >= 2) {
        rce_bit(io->rc, io->s, &c->ctx_mant[cls][imin(nb, MANT_CTX - 1)], (int)((v >> (nb - 2)) & 1));
        rce_direct(io->rc, io->s, v & ((UINT64_C(1) << (nb - 2)) - 1), nb - 2);
    }
}

static uint64_t dec_range1(core_t *c, io_t *io, int cls)
{
    int n = 0, nbmax = c->p.D + 1;
    while (n < nbmax - 1 && rcd_bit(io->rd, &c->ctx_unary[cls][imin(n, UNARY_CTX - 1)])) n++;
    int nb = n + 1;
    uint64_t v = 1;
    if (nb >= 2) {
        v = (v << 1) | (uint64_t)rcd_bit(io->rd, &c->ctx_mant[cls][imin(nb, MANT_CTX - 1)]);
        v = (v << (nb - 2)) | rcd_direct(io->rd, nb - 2);
    }
    return v - 1;
}

/* v2 binarisation: bit length relative to the expected length cls + 1 */
static void enc_range2(core_t *c, io_t *io, int cls, uint64_t delta)
{
    uint64_t v = delta + 1;
    int nb = bit_length(v), nbmax = c->p.D + 1;
    if (nb > cls) {
        rce_bit(io->rc, io->s, &c->ctx_dir[cls], 1);
        int n = cls + 1;
        for (; n < nb; n++) rce_bit(io->rc, io->s, &c->ctx_up[cls][imin(n - cls - 1, UNARY_CTX - 1)], 1);
        if (n < nbmax) rce_bit(io->rc, io->s, &c->ctx_up[cls][imin(n - cls - 1, UNARY_CTX - 1)], 0);
    } else {
        rce_bit(io->rc, io->s, &c->ctx_dir[cls], 0);
        int n = cls;
        for (; n > nb; n--) rce_bit(io->rc, io->s, &c->ctx_down[cls][imin(cls - n, UNARY_CTX - 1)], 1);
        if (n > 1) rce_bit(io->rc, io->s, &c->ctx_down[cls][imin(cls - n, UNARY_CTX - 1)], 0);
    }
    if (nb >= 2) {
        rce_bit(io->rc, io->s, &c->ctx_mant[cls][imin(nb, MANT_CTX - 1)], (int)((v >> (nb - 2)) & 1));
        rce_direct(io->rc, io->s, v & ((UINT64_C(1) << (nb - 2)) - 1), nb - 2);
    }
}

static uint64_t dec_range2(core_t *c, io_t *io, int cls)
{
    int nbmax = c->p.D + 1, nb;
    if (rcd_bit(io->rd, &c->ctx_dir[cls])) {
        nb = cls + 1;
        while (nb < nbmax && rcd_bit(io->rd, &c->ctx_up[cls][imin(nb - cls - 1, UNARY_CTX - 1)])) nb++;
    } else {
        nb = cls;
        while (nb > 1 && rcd_bit(io->rd, &c->ctx_down[cls][imin(cls - nb, UNARY_CTX - 1)])) nb--;
    }
    uint64_t v = 1;
    if (nb >= 2) {
        v = (v << 1) | (uint64_t)rcd_bit(io->rd, &c->ctx_mant[cls][imin(nb, MANT_CTX - 1)]);
        v = (v << (nb - 2)) | rcd_direct(io->rd, nb - 2);
    }
    return v - 1;
}

static void encode_delta(core_t *c, io_t *io, int z, uint64_t delta)
{
    int k = golomb_k(c, z);
    int cls = k < NCLASS ? k : NCLASS - 1;
    const hsc_params *p = &c->p;
    if (p->coder == HSC_GOLOMB || (p->coder == HSC_HYBRID && k >= p->hybrid_k)) {
        uint64_t uq = delta >> k, word;
        int len;
        if (uq < (uint64_t)p->u_max) { word = (UINT64_C(1) << k) | (delta & ((UINT64_C(1) << k) - 1)); len = (int)uq + 1 + k; }
        else { word = delta; len = p->u_max + p->D + 1; }
        if (p->coder == HSC_GOLOMB) bw_put(io->bw, io->s, word, len);
        else rce_direct(io->rc, io->s, word, len);
    } else if (p->coder == HSC_RANGE2) {
        enc_range2(c, io, cls, delta);
    } else {
        enc_range1(c, io, cls, delta);
    }
    update_stats(c, z, delta);
}

static uint64_t decode_delta(core_t *c, io_t *io, int z)
{
    int k = golomb_k(c, z);
    int cls = k < NCLASS ? k : NCLASS - 1;
    const hsc_params *p = &c->p;
    uint64_t delta;
    if (p->coder == HSC_GOLOMB) {
        int uq = 0;
        while (uq < p->u_max && br_get(io->br, 1) == 0 && !io->br->err) uq++;
        delta = uq < p->u_max ? (((uint64_t)uq << k) | br_get(io->br, k)) : br_get(io->br, p->D + 1);
    } else if (p->coder == HSC_HYBRID && k >= p->hybrid_k) {
        int uq = 0;
        while (uq < p->u_max && rcd_direct(io->rd, 1) == 0) uq++;
        delta = uq < p->u_max ? (((uint64_t)uq << k) | rcd_direct(io->rd, k)) : rcd_direct(io->rd, p->D + 1);
    } else if (p->coder == HSC_RANGE2) {
        delta = dec_range2(c, io, cls);
    } else {
        delta = dec_range1(c, io, cls);
    }
    update_stats(c, z, delta);
    return delta;
}

/* ------------------------------------------------------------------ segments */
static int uses_range(const hsc_params *p) { return p->coder != HSC_GOLOMB; }

/* statistics (N = 2) for which golomb_k() returns exactly k, under either rule */
static void set_stats_from_k(core_t *c, int z, int k)
{
    c->kl[z] = k;
    c->S[z] = 0;
    c->N[z] = 2;
    if (c->p.k_rule == 0) c->A[z] = (uint64_t)2 << k;
    else c->A[z] = k == 0 ? 2 : (uint64_t)4 << k;
}

/* encoder: called at the start of every segment except the first */
static void enc_segment_start(core_t *c, io_t *io, int y)
{
    c->seg_line0 = y;
    reset_contexts(c);
    if (c->p.reset_warm) {
        for (size_t i = 0; i < (size_t)c->nz * c->p.P; i++) {
            uint16_t v = (uint16_t)(int16_t)c->w[i];
            sink_put(io->s, (uint8_t)v);
            sink_put(io->s, (uint8_t)(v >> 8));
        }
        for (int z = 0; z < c->nz; z++) {
            int k = golomb_k(c, z);
            sink_put(io->s, (uint8_t)k);
            set_stats_from_k(c, z, k);
        }
    } else {
        reset_weights(c);
        reset_stats(c);
        c->t0 = (int64_t)y * c->nx;
    }
}

/* decoder: returns the byte offset where entropy-coded data of the segment starts */
static size_t dec_segment_start(core_t *c, size_t pos, const uint8_t *data, size_t len, int y)
{
    c->seg_line0 = y;
    reset_contexts(c);
    if (c->p.reset_warm) {
        for (size_t i = 0; i < (size_t)c->nz * c->p.P; i++, pos += 2) {
            uint16_t v = pos + 1 < len ? (uint16_t)(data[pos] | (data[pos + 1] << 8)) : 0;
            c->w[i] = (int16_t)v;
        }
        for (int z = 0; z < c->nz; z++, pos++) {
            set_stats_from_k(c, z, pos < len ? data[pos] : 0);
        }
    } else {
        reset_weights(c);
        reset_stats(c);
        c->t0 = (int64_t)y * c->nx;
    }
    return pos;
}

/* ------------------------------------------------------------------ encoder */
/* With resets the stream ends with a segment index: one u32 byte offset per segment, then the
 * segment count (u32), so a decoder can restart at any segment even after a damaged one. */
struct hsc_enc {
    core_t c;
    sink_t s;
    bitw_t bw;
    rce_t rc;
    int y, finished;
    uint32_t *seg_off;
    int nseg;
};

hsc_enc *hsc_enc_create(const hsc_params *p, int nx, int ny, int nz, hsc_write_fn fn, void *user)
{
    hsc_enc *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    if (core_init(&e->c, p, nx, ny, nz)) { core_free(&e->c); free(e); return NULL; }
    e->s.fn = fn;
    e->s.user = user;
    rce_init(&e->rc);
    write_header(&e->s, p, nx, ny, nz);
    if (p->reset_lines) {
        e->seg_off = malloc(sizeof(uint32_t) * (size_t)((ny + p->reset_lines - 1) / p->reset_lines));
        if (!e->seg_off) { core_free(&e->c); free(e); return NULL; }
        e->seg_off[e->nseg++] = (uint32_t)e->s.total;
    }
    return e;
}

int hsc_enc_line(hsc_enc *e, const int32_t *line)
{
    core_t *c = &e->c;
    io_t io = {&e->s, &e->bw, &e->rc, NULL, NULL};
    if (e->y >= c->ny) return -1;
    int y = e->y++;
    if (c->p.reset_lines && y > 0 && y % c->p.reset_lines == 0) {
        if (uses_range(&c->p)) { rce_flush(io.rc, io.s); rce_init(io.rc); }
        else bw_align(io.bw, io.s);
        e->seg_off[e->nseg++] = (uint32_t)e->s.total;
        enc_segment_start(c, &io, y);
    }
    for (int x = 0; x < c->nx; x++) {
        const int32_t *ref = ref_for(c, x, y);
        int64_t t = (int64_t)y * c->nx + x;
        for (int z = 0; z < c->nz; z++) {
            int64_t s = line[(size_t)x * c->nz + z];
            if (s < c->smin || s > c->smax) return -1;
            int64_t pred = predict(c, ref, z);
            int64_t m = max_err(c, pred);
            int64_t q = quantize(s - pred, m);
            int64_t rec = iclip(pred + q * (2 * m + 1), c->smin, c->smax);
            c->cur[z] = (int32_t)rec;
            if (x % c->p.update_every == 0) update_weights(c, ref, z, t, rec - pred);
            encode_delta(c, &io, z, q >= 0 ? (uint64_t)(2 * q) : (uint64_t)(-2 * q - 1));
        }
        if (x == 0) memcpy(c->first, c->cur, (size_t)c->nz * sizeof(int32_t));
        int32_t *tmp = c->last; c->last = c->cur; c->cur = tmp;
    }
    line_end_k(c);
    return 0;
}

uint64_t hsc_enc_finish(hsc_enc *e)
{
    if (!e->finished) {
        if (uses_range(&e->c.p)) rce_flush(&e->rc, &e->s);
        else bw_align(&e->bw, &e->s);
        if (e->seg_off) {
            uint8_t b[4];
            for (int i = 0; i <= e->nseg; i++) {
                put_u32(b, i < e->nseg ? e->seg_off[i] : (uint32_t)e->nseg);
                for (int j = 0; j < 4; j++) sink_put(&e->s, b[j]);
            }
        }
        sink_flush(&e->s);
        e->finished = 1;
    }
    return e->s.total;
}

void hsc_enc_destroy(hsc_enc *e)
{
    if (!e) return;
    core_free(&e->c);
    free(e->seg_off);
    free(e);
}

/* ------------------------------------------------------------------ decoder */
int hsc_decode(const uint8_t *data, size_t len, hsc_params *p, int *nx, int *ny, int *nz,
               int32_t **cube, int *damaged, char *err, size_t errlen)
{
    *cube = NULL;
    *damaged = 0;
    if (read_header(data, len, p, nx, ny, nz, err, errlen)) return -1;
    /* segment index */
    int nseg = 1;
    const uint8_t *index = NULL;
    size_t body_end = len;
    if (p->reset_lines) {
        nseg = (*ny + p->reset_lines - 1) / p->reset_lines;
        size_t need = 4 * ((size_t)nseg + 1);
        if (len < HEADER_BYTES + need || get_u32(data + len - 4) != (uint32_t)nseg)
            return set_err(err, errlen, "missing or corrupt segment index"), -1;
        body_end = len - need;
        index = data + body_end;
    }
    core_t c;
    if (core_init(&c, p, *nx, *ny, *nz)) { core_free(&c); return set_err(err, errlen, "out of memory"), -1; }
    int32_t *out = calloc((size_t)*nx * *ny * *nz, sizeof *out);
    if (!out) { core_free(&c); return set_err(err, errlen, "out of memory"), -1; }
    bitr_t br = {data, (uint64_t)body_end * 8, (uint64_t)HEADER_BYTES * 8, 0};
    rcd_t rd;
    if (uses_range(p)) rcd_init(&rd, data, body_end, HEADER_BYTES);
    io_t io = {NULL, NULL, NULL, &br, &rd};
    int bad = 0;

    for (int y = 0; y < *ny; y++) {
        if (p->reset_lines && y % p->reset_lines == 0) {
            int seg = y / p->reset_lines;
            if (bad) { (*damaged)++; bad = 0; }
            size_t pos = get_u32(index + 4 * (size_t)seg);
            if (pos < HEADER_BYTES || pos > body_end) { bad = 1; continue; }
            if (y > 0) pos = dec_segment_start(&c, pos, data, body_end, y);
            br.err = 0;
            if (uses_range(p)) rcd_init(&rd, data, body_end, pos);
            else br.pos = (uint64_t)pos * 8;
        }
        if (bad) continue;              /* rest of a damaged segment: skip to the next one */
        for (int x = 0; x < *nx && !bad; x++) {
            const int32_t *ref = ref_for(&c, x, y);
            int64_t t = (int64_t)y * *nx + x;
            for (int z = 0; z < *nz; z++) {
                uint64_t delta = decode_delta(&c, &io, z);
                if (br.err) { bad = 1; break; }
                int64_t q = (delta & 1) ? -(int64_t)((delta + 1) >> 1) : (int64_t)(delta >> 1);
                int64_t pred = predict(&c, ref, z);
                int64_t m = max_err(&c, pred);
                if (m == 0 && (pred + q < c.smin || pred + q > c.smax)) { bad = 1; break; }
                int64_t rec = iclip(pred + q * (2 * m + 1), c.smin, c.smax);
                c.cur[z] = (int32_t)rec;
                if (x % p->update_every == 0) update_weights(&c, ref, z, t, rec - pred);
                out[((size_t)y * *nx + x) * *nz + z] = (int32_t)rec;
            }
            if (x == 0) memcpy(c.first, c.cur, (size_t)*nz * sizeof(int32_t));
            int32_t *tmp = c.last; c.last = c.cur; c.cur = tmp;
        }
        if (!bad) line_end_k(&c);
    }
    core_free(&c);
    if (bad) {
        if (!p->reset_lines) { free(out); return set_err(err, errlen, "corrupt or truncated stream"), -1; }
        (*damaged)++;
    }
    *cube = out;     /* with segments: damaged segments are reported, their lines may be wrong or 0 */
    return 0;
}
