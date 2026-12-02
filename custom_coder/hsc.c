/* HSC line-free hyperspectral compressor.  See hsc.h for the design. */
#include "hsc.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NCLASS 17      /* range-coder context classes = Golomb k estimate, 0..16 */
#define UNARY_CTX 20   /* adaptive contexts per class for the bit-length unary code */
#define MANT_CTX 20
#define GR_RESET 64    /* Golomb statistics halved when the count reaches this */
#define NOISE_SHIFT 4  /* noise table indexed by prediction >> 4 */

static int64_t fshr(int64_t v, int s) { return v >= 0 ? (v >> s) : ~((~v) >> s); }
static int64_t iclip(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }
static int64_t iabs(int64_t v) { return v < 0 ? -v : v; }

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
}

int hsc_params_check(const hsc_params *p, char *err, size_t errlen)
{
    if (p->D < 2 || p->D > 16) return set_err(err, errlen, "D must be in 2..16"), -1;
    if (p->is_signed != 0 && p->is_signed != 1) return set_err(err, errlen, "is_signed must be set"), -1;
    if (p->P < 0 || p->P > 15) return set_err(err, errlen, "P must be in 0..15"), -1;
    if (p->omega < 4 || p->omega > 19) return set_err(err, errlen, "omega must be in 4..19"), -1;
    if (!(-6 <= p->nu_min && p->nu_min <= p->nu_max && p->nu_max <= 9)) return set_err(err, errlen, "need -6 <= nu_min <= nu_max <= 9"), -1;
    if (p->t_inc_log2 < 4 || p->t_inc_log2 > 11) return set_err(err, errlen, "t_inc_log2 must be in 4..11"), -1;
    if (p->u_max < 8 || p->u_max > 32) return set_err(err, errlen, "u_max must be in 8..32"), -1;
    if (p->coder != HSC_GOLOMB && p->coder != HSC_RANGE) return set_err(err, errlen, "unknown coder"), -1;
    if (p->abs_limit >= 0 && p->noise_c >= 0) return set_err(err, errlen, "use either abs_limit or noise_c"), -1;
    if (p->abs_limit > (1 << (p->D - 1)) - 1) return set_err(err, errlen, "abs_limit too large for D"), -1;
    if (p->noise_c > 4095) return set_err(err, errlen, "noise_c must be in 0..4095"), -1;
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

/* ------------------------------------------------------------------ Golomb bit writer / reader */
typedef struct { uint64_t acc; int nbits; } bitw_t;

static void bw_put(bitw_t *b, sink_t *s, uint64_t v, int width)   /* width <= 50 */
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

/* ------------------------------------------------------------------ binary range coder (LZMA style) */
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

static void rce_direct(rce_t *r, sink_t *s, uint32_t v, int n)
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

static void rcd_init(rcd_t *r, const uint8_t *d, size_t n)
{
    r->d = d; r->n = n; r->pos = 0; r->range = 0xFFFFFFFFu; r->code = 0;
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

static uint32_t rcd_direct(rcd_t *r, int n)
{
    uint32_t v = 0;
    while (n-- > 0) {
        r->range >>= 1;
        int bit = r->code >= r->range;
        if (bit) r->code -= r->range;
        v = (v << 1) | (uint32_t)bit;
        while (r->range < (1u << 24)) { r->range <<= 8; r->code = (r->code << 8) | rcd_byte(r); }
    }
    return v;
}

/* ------------------------------------------------------------------ shared predictor / coder state */
typedef struct {
    hsc_params p;
    int nx, ny, nz;
    int64_t smin, smax, smid;
    int32_t *first;    /* reconstructed first pixel of the previous line (west neighbour for x = 0) */
    int32_t *last;     /* reconstructed previous pixel */
    int32_t *cur;      /* reconstructed current pixel */
    int32_t *w;        /* weights nz x P */
    uint32_t *N;       /* Golomb statistics per band */
    uint64_t *A;
    int32_t *mtab;     /* noise-adaptive max error by prediction >> NOISE_SHIFT */
    uint16_t ctx_unary[NCLASS][UNARY_CTX];
    uint16_t ctx_mant[NCLASS][MANT_CTX];
} core_t;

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
    if (!c->first || !c->last || !c->cur || !c->w || !c->N || !c->A) return -1;
    for (int z = 0; z < nz; z++) {
        int pz = z < p->P ? z : p->P;
        int64_t wi = ((int64_t)7 << p->omega) >> 3;      /* 7/8, 7/64, ... as CCSDS */
        for (int i = 0; i < pz; i++) { c->w[(size_t)z * p->P + i] = (int32_t)wi; wi >>= 3; }
        c->N[z] = 2;
        c->A[z] = 16;
    }
    for (int i = 0; i < NCLASS; i++) {
        for (int j = 0; j < UNARY_CTX; j++) c->ctx_unary[i][j] = 1024;
        for (int j = 0; j < MANT_CTX; j++) c->ctx_mant[i][j] = 1024;
    }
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
    free(c->first); free(c->last); free(c->cur); free(c->w); free(c->N); free(c->A); free(c->mtab);
    memset(c, 0, sizeof *c);
}

size_t hsc_state_bytes(const hsc_params *p, int nz)
{
    size_t b = 3 * (size_t)nz * 4 + (size_t)nz * p->P * 4 + (size_t)nz * (4 + 8);
    if (p->coder == HSC_RANGE) b += sizeof(uint16_t) * NCLASS * (UNARY_CTX + MANT_CTX);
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

/* sign-error LMS, same step schedule as CCSDS-123 (u is not scaled by 4 here, hence rho - 1) */
static void update_weights(core_t *c, const int32_t *ref, int z, int64_t t, int64_t e)
{
    const hsc_params *p = &c->p;
    int pz = z < p->P ? z : p->P;
    if (!ref || !pz) return;
    int64_t rho = iclip(p->nu_min + fshr(t - c->nx, p->t_inc_log2), p->nu_min, p->nu_max) + p->D - p->omega;
    int64_t s = rho - 1, sg = e >= 0 ? 1 : -1;
    int64_t lo = -((int64_t)1 << (p->omega + 2)), hi = ((int64_t)1 << (p->omega + 2)) - 1;
    int32_t *w = c->w + (size_t)z * p->P;
    for (int i = 1; i <= pz; i++) {
        int64_t u = sg * ((int64_t)c->cur[z - i] - ref[z - i]);
        int64_t d = s <= 0 ? u * ((int64_t)1 << (-s)) : fshr(u + ((int64_t)1 << (s - 1)), (int)s);
        w[i - 1] = (int32_t)iclip(w[i - 1] + d, lo, hi);
    }
}

static int golomb_k(const core_t *c, int z)
{
    int k = 0;
    while (((uint64_t)c->N[z] << k) < c->A[z] && k < c->p.D) k++;
    return k;
}

static void update_stats(core_t *c, int z, uint64_t delta)
{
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

/* ------------------------------------------------------------------ header */
#define HEADER_BYTES 29

static void put_u32(uint8_t *b, uint32_t v) { b[0] = (uint8_t)v; b[1] = (uint8_t)(v >> 8); b[2] = (uint8_t)(v >> 16); b[3] = (uint8_t)(v >> 24); }
static uint32_t get_u32(const uint8_t *b) { return b[0] | (b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24); }

static void write_header(sink_t *s, const hsc_params *p, int nx, int ny, int nz)
{
    uint8_t h[HEADER_BYTES];
    memcpy(h, "HSC1", 4);
    put_u32(h + 4, (uint32_t)nx); put_u32(h + 8, (uint32_t)ny); put_u32(h + 12, (uint32_t)nz);
    h[16] = (uint8_t)p->D; h[17] = (uint8_t)p->is_signed; h[18] = (uint8_t)p->P; h[19] = (uint8_t)p->omega;
    h[20] = (uint8_t)(p->nu_min + 8); h[21] = (uint8_t)(p->nu_max + 8); h[22] = (uint8_t)p->t_inc_log2;
    h[23] = (uint8_t)p->u_max; h[24] = (uint8_t)p->coder;
    uint16_t a = p->abs_limit < 0 ? 0xFFFF : (uint16_t)p->abs_limit;
    uint16_t nc = p->noise_c < 0 ? 0xFFFF : (uint16_t)p->noise_c;
    h[25] = (uint8_t)a; h[26] = (uint8_t)(a >> 8); h[27] = (uint8_t)nc; h[28] = (uint8_t)(nc >> 8);
    for (int i = 0; i < HEADER_BYTES; i++) sink_put(s, h[i]);
}

static int read_header(const uint8_t *h, size_t len, hsc_params *p, int *nx, int *ny, int *nz, char *err, size_t errlen)
{
    if (len < HEADER_BYTES || memcmp(h, "HSC1", 4)) return set_err(err, errlen, "not an HSC stream"), -1;
    hsc_params_default(p);
    *nx = (int)get_u32(h + 4); *ny = (int)get_u32(h + 8); *nz = (int)get_u32(h + 12);
    p->D = h[16]; p->is_signed = h[17]; p->P = h[18]; p->omega = h[19];
    p->nu_min = h[20] - 8; p->nu_max = h[21] - 8; p->t_inc_log2 = h[22]; p->u_max = h[23]; p->coder = h[24];
    uint16_t a = (uint16_t)(h[25] | (h[26] << 8)), nc = (uint16_t)(h[27] | (h[28] << 8));
    p->abs_limit = a == 0xFFFF ? -1 : a;
    p->noise_c = nc == 0xFFFF ? -1 : nc;
    return hsc_params_check(p, err, errlen);
}

/* ------------------------------------------------------------------ encoder */
struct hsc_enc {
    core_t c;
    sink_t s;
    bitw_t bw;
    rce_t rc;
    int y, finished;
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
    return e;
}

static void code_delta(hsc_enc *e, int z, uint64_t delta)
{
    core_t *c = &e->c;
    int k = golomb_k(c, z);
    if (c->p.coder == HSC_GOLOMB) {
        uint64_t uq = delta >> k;
        if (uq < (uint64_t)c->p.u_max)
            bw_put(&e->bw, &e->s, (UINT64_C(1) << k) | (delta & ((UINT64_C(1) << k) - 1)), (int)uq + 1 + k);
        else
            bw_put(&e->bw, &e->s, delta, c->p.u_max + c->p.D + 1);
    } else {
        int cls = k < NCLASS ? k : NCLASS - 1;
        uint64_t v = delta + 1;
        int nb = bit_length(v), nbmax = c->p.D + 1;
        for (int i = 0; i < nb - 1; i++) rce_bit(&e->rc, &e->s, &c->ctx_unary[cls][i < UNARY_CTX ? i : UNARY_CTX - 1], 1);
        if (nb - 1 < nbmax - 1) rce_bit(&e->rc, &e->s, &c->ctx_unary[cls][nb - 1 < UNARY_CTX ? nb - 1 : UNARY_CTX - 1], 0);
        if (nb >= 2) {
            rce_bit(&e->rc, &e->s, &c->ctx_mant[cls][nb < MANT_CTX ? nb : MANT_CTX - 1], (int)((v >> (nb - 2)) & 1));
            rce_direct(&e->rc, &e->s, (uint32_t)(v & ((UINT64_C(1) << (nb - 2)) - 1)), nb - 2);
        }
    }
    update_stats(c, z, delta);
}

int hsc_enc_line(hsc_enc *e, const int32_t *line)
{
    core_t *c = &e->c;
    if (e->y >= c->ny) return -1;
    int y = e->y++;
    for (int x = 0; x < c->nx; x++) {
        const int32_t *ref = x > 0 ? c->last : (y > 0 ? c->first : NULL);
        int64_t t = (int64_t)y * c->nx + x;
        for (int z = 0; z < c->nz; z++) {
            int64_t s = line[(size_t)x * c->nz + z];
            if (s < c->smin || s > c->smax) return -1;
            int64_t pred = predict(c, ref, z);
            int64_t m = max_err(c, pred);
            int64_t q = quantize(s - pred, m);
            int64_t rec = iclip(pred + q * (2 * m + 1), c->smin, c->smax);
            c->cur[z] = (int32_t)rec;
            update_weights(c, ref, z, t, rec - pred);
            code_delta(e, z, q >= 0 ? (uint64_t)(2 * q) : (uint64_t)(-2 * q - 1));
        }
        if (x == 0) memcpy(c->first, c->cur, (size_t)c->nz * sizeof(int32_t));
        int32_t *tmp = c->last; c->last = c->cur; c->cur = tmp;
    }
    return 0;
}

uint64_t hsc_enc_finish(hsc_enc *e)
{
    if (!e->finished) {
        if (e->c.p.coder == HSC_GOLOMB) bw_align(&e->bw, &e->s);
        else rce_flush(&e->rc, &e->s);
        sink_flush(&e->s);
        e->finished = 1;
    }
    return e->s.total;
}

void hsc_enc_destroy(hsc_enc *e)
{
    if (!e) return;
    core_free(&e->c);
    free(e);
}

/* ------------------------------------------------------------------ decoder */
int hsc_decode(const uint8_t *data, size_t len, hsc_params *p, int *nx, int *ny, int *nz,
               int32_t **cube, char *err, size_t errlen)
{
    *cube = NULL;
    if (read_header(data, len, p, nx, ny, nz, err, errlen)) return -1;
    core_t c;
    if (core_init(&c, p, *nx, *ny, *nz)) { core_free(&c); return set_err(err, errlen, "out of memory"), -1; }
    int32_t *out = malloc((size_t)*nx * *ny * *nz * sizeof *out);
    if (!out) { core_free(&c); return set_err(err, errlen, "out of memory"), -1; }
    bitr_t br = {data + HEADER_BYTES, (uint64_t)(len - HEADER_BYTES) * 8, 0, 0};
    rcd_t rd;
    if (p->coder == HSC_RANGE) rcd_init(&rd, data + HEADER_BYTES, len - HEADER_BYTES);
    int bad = 0;

    for (int y = 0; y < *ny && !bad; y++)
        for (int x = 0; x < *nx && !bad; x++) {
            const int32_t *ref = x > 0 ? c.last : (y > 0 ? c.first : NULL);
            int64_t t = (int64_t)y * *nx + x;
            for (int z = 0; z < *nz; z++) {
                int k = golomb_k(&c, z);
                uint64_t delta;
                if (p->coder == HSC_GOLOMB) {
                    int uq = 0;
                    while (uq < p->u_max && br_get(&br, 1) == 0 && !br.err) uq++;
                    delta = uq < p->u_max ? (((uint64_t)uq << k) | br_get(&br, k)) : br_get(&br, p->D + 1);
                    if (br.err) { bad = 1; break; }
                } else {
                    int cls = k < NCLASS ? k : NCLASS - 1;
                    int n = 0, nbmax = p->D + 1;
                    while (n < nbmax - 1 && rcd_bit(&rd, &c.ctx_unary[cls][n < UNARY_CTX ? n : UNARY_CTX - 1])) n++;
                    int nb = n + 1;
                    uint64_t v = 1;
                    if (nb >= 2) {
                        v = (v << 1) | (uint64_t)rcd_bit(&rd, &c.ctx_mant[cls][nb < MANT_CTX ? nb : MANT_CTX - 1]);
                        v = (v << (nb - 2)) | rcd_direct(&rd, nb - 2);
                    }
                    delta = v - 1;
                }
                update_stats(&c, z, delta);
                int64_t q = (delta & 1) ? -(int64_t)((delta + 1) >> 1) : (int64_t)(delta >> 1);
                int64_t pred = predict(&c, ref, z);
                int64_t m = max_err(&c, pred);
                if (m == 0 && (pred + q < c.smin || pred + q > c.smax)) { bad = 1; break; }
                int64_t rec = iclip(pred + q * (2 * m + 1), c.smin, c.smax);
                c.cur[z] = (int32_t)rec;
                update_weights(&c, ref, z, t, rec - pred);
                out[((size_t)y * *nx + x) * *nz + z] = (int32_t)rec;
            }
            if (x == 0) memcpy(c.first, c.cur, (size_t)*nz * sizeof(int32_t));
            int32_t *tmp = c.last; c.last = c.cur; c.cur = tmp;
        }
    core_free(&c);
    if (bad) { free(out); return set_err(err, errlen, "corrupt or truncated stream"), -1; }
    *cube = out;
    return 0;
}
