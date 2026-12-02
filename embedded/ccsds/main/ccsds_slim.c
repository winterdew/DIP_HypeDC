/*
 * Slim CCSDS-123 encoder (BIP).  See ccsds_slim.h.
 * Arithmetic copied from ccsds/c/ccsds123.c (names kept), only the storage differs:
 *   line[x * nz + z]  uint16  reconstructed sample - smin; x < current pixel: current line,
 *                              x >= current pixel: previous line
 *   nw[z]             uint16  previous-line value of pixel x - 1 (saved before it is overwritten)
 *   cur[z], dd[z]     int32   reconstruction and central local difference of the current pixel
 */
#include "ccsds_slim.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ESP_PLATFORM
#include "esp_attr.h"
#ifdef CS_IRAM
#define CS_HOT IRAM_ATTR      /* hot encoder loop in internal RAM (measured slower on the S3, see results) */
#else
#define CS_HOT
#endif
#include "esp_heap_caps.h"
#include "esp_cpu.h"
#define CS_ALLOC_FAST(n) heap_caps_malloc((n), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)   /* line buffer in SRAM */
#define CYC() esp_cpu_get_cycle_count()
#ifdef CS_NO_IRAM
#define CS_HOT_B
#else
#define CS_HOT_B IRAM_ATTR    /* dual-core consumer: own code in IRAM, away from core A's flash cache use */
#endif
#else
#define CS_ALLOC_FAST(n) malloc(n)
#define CS_HOT
#define CS_HOT_B
#define CYC() 0u
#endif
#define ALWAYS_INLINE static inline __attribute__((always_inline))

#define MAX_COMP 18

#ifdef CS_PROFILE
#include "esp_cpu.h"
uint64_t cs_prof[3];                       /* cycles: prediction, quantizer + weights, entropy coding */
#define PROF_T(v) uint32_t v = esp_cpu_get_cycle_count()
#define PROF_ADD(i, a, b) cs_prof[i] += (uint32_t)((b) - (a))
#else
#define PROF_T(v)
#define PROF_ADD(i, a, b)
#endif

static int64_t fshr(int64_t v, int s) { return v >= 0 ? (v >> s) : ~((~v) >> s); }
static int64_t imin(int64_t a, int64_t b) { return a < b ? a : b; }
static int64_t iclip(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : (v > hi ? hi : v); }
static int64_t iabs(int64_t v) { return v < 0 ? -v : v; }

static int bit_length(uint32_t v)
{
    int n = 0;
    while (v) { n++; v >>= 1; }
    return n;
}

static void set_err(char *err, size_t n, const char *fmt, ...)
{
    if (!err || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, n, fmt, ap);
    va_end(ap);
}

/* ------------------------------------------------------------------ parameters (as ccsds123.c) */
void cs_params_default(cs_params *p)
{
    memset(p, 0, sizeof *p);
    p->is_signed = -1;
    p->P = 3;
    p->omega = 13;
    p->nu_min = -1;
    p->nu_max = 3;
    p->t_inc_log2 = 6;
    p->gamma0 = 1;
    p->gamma_star = 6;
    p->K = -1;
    p->u_max = 18;
    p->out_word = 1;
    p->abs_limit = -1;
    p->rel_limit = -1;
}

static int lossy(const cs_params *p) { return p->abs_limit >= 0 || p->rel_limit >= 0; }

int cs_params_resolve(cs_params *p, int nx, int ny, int nz, char *err, size_t errlen)
{
    if (nx < 1 || nx > 65536 || ny < 1 || ny > 65536 || nz < 1 || nz > 65536)
        return set_err(err, errlen, "each image dimension must be in 1..65536"), -1;
    if (p->D < 2 || p->D > 16) return set_err(err, errlen, "D must be in 2..16"), -1;
    if (p->is_signed != 0 && p->is_signed != 1) return set_err(err, errlen, "is_signed must be set"), -1;
    {
        int depth_max = p->D - 1 < 16 ? p->D - 1 : 16;
        if (p->abs_limit >= 0 && bit_length((uint32_t)p->abs_limit) > depth_max) return set_err(err, errlen, "abs_limit too large"), -1;
        if (p->rel_limit >= 0 && bit_length((uint32_t)p->rel_limit) > depth_max) return set_err(err, errlen, "rel_limit too large"), -1;
    }
    if (nx == 1) {
        p->column = 1;
        if (lossy(p)) p->reduced = 1;
    }
    if (p->P < 0 || p->P > 15) return set_err(err, errlen, "P must be in 0..15"), -1;
    if (p->omega < 4 || p->omega > 19) return set_err(err, errlen, "omega must be in 4..19"), -1;
    {
        int r_min = p->D + p->omega + 2 > 32 ? p->D + p->omega + 2 : 32;
        if (p->R == 0) p->R = r_min;
        if (p->R < r_min || p->R > 64) return set_err(err, errlen, "R must be in %d..64", r_min), -1;
    }
    if (!(-6 <= p->nu_min && p->nu_min <= p->nu_max && p->nu_max <= 9)) return set_err(err, errlen, "bad nu range"), -1;
    if (p->t_inc_log2 < 4 || p->t_inc_log2 > 11) return set_err(err, errlen, "bad t_inc"), -1;
    if (p->gamma0 < 1 || p->gamma0 > 8) return set_err(err, errlen, "bad gamma0"), -1;
    {
        int gmin = p->gamma0 + 1 > 4 ? p->gamma0 + 1 : 4;
        if (p->gamma_star < gmin || p->gamma_star > 11) return set_err(err, errlen, "bad gamma*"), -1;
    }
    if (p->K < 0) p->K = p->D - 2 < 3 ? p->D - 2 : 3;
    {
        int kmax = p->D - 2 < 14 ? p->D - 2 : 14;
        if (p->K > kmax) return set_err(err, errlen, "bad K"), -1;
    }
    if (p->u_max < 8 || p->u_max > 32) return set_err(err, errlen, "bad u_max"), -1;
    if (p->bsq) return set_err(err, errlen, "slim encoder supports BIP order only"), -1;
    if (p->M == 0) p->M = nz;
    if (p->M != nz) return set_err(err, errlen, "slim encoder supports BIP order only (M = NZ)"), -1;
    if (p->out_word < 1 || p->out_word > 8) return set_err(err, errlen, "bad out_word"), -1;
    if (p->user_data < 0 || p->user_data > 255) return set_err(err, errlen, "bad user_data"), -1;
    return 0;
}

/* ------------------------------------------------------------------ bit writer */
#define OUTBUF 4096

typedef struct {
    uint8_t buf[OUTBUF];
    size_t n;
    uint32_t acc;      /* pending bits are the low `nbits` (< 8) bits */
    int nbits;
    uint64_t total;
    cs_write_fn fn;
    void *user;
} bit_writer;

CS_HOT static void bw_flush(bit_writer *b)
{
    if (b->n) b->fn(b->user, b->buf, b->n);
    b->n = 0;
}

static inline void bw_byte(bit_writer *b, uint8_t v)
{
    b->buf[b->n++] = v;
    b->total++;
    if (b->n == OUTBUF) bw_flush(b);
}

/* width <= 24: fits a 32-bit accumulator together with < 8 pending bits */
static inline void bw_put24(bit_writer *b, uint32_t v, int width)
{
    if (width == 0) return;
    b->acc = (b->acc << width) | (v & ((1u << width) - 1));
    b->nbits += width;
    while (b->nbits >= 8) {
        b->nbits -= 8;
        bw_byte(b, (uint8_t)(b->acc >> b->nbits));
    }
}

/* width <= 48 */
static inline void bw_put(bit_writer *b, uint64_t v, int width)
{
    while (width > 24) {
        int hi = width - 24 > 24 ? 24 : width - 24;
        bw_put24(b, (uint32_t)(v >> (width - hi)), hi);
        width -= hi;
    }
    bw_put24(b, (uint32_t)v, width);
}

static void bw_align(bit_writer *b)
{
    if (b->nbits) bw_put(b, 0, 8 - b->nbits);
}

/* ------------------------------------------------------------------ header (as ccsds123.c) */
static int fidelity(const cs_params *p) { return (p->abs_limit >= 0 ? 1 : 0) | (p->rel_limit >= 0 ? 2 : 0); }

static void put_limit(bit_writer *w, int limit)
{
    int depth = bit_length((uint32_t)limit);
    if (depth < 1) depth = 1;
    bw_put(w, 0, 1); bw_put(w, 0, 1); bw_put(w, 0, 2);
    bw_put(w, (uint64_t)(depth % 16), 4);
    bw_put(w, (uint64_t)limit, depth);
    bw_align(w);
}

static void pack_header(bit_writer *w, const cs_params *p, int nx, int ny, int nz)
{
    bw_put(w, (uint64_t)p->user_data, 8);
    bw_put(w, (uint64_t)(nx % 65536), 16);
    bw_put(w, (uint64_t)(ny % 65536), 16);
    bw_put(w, (uint64_t)(nz % 65536), 16);
    bw_put(w, p->is_signed ? 1 : 0, 1);
    bw_put(w, 0, 1);
    bw_put(w, 0, 1);
    bw_put(w, (uint64_t)(p->D % 16), 4);
    bw_put(w, 0, 1);                                  /* BI order */
    bw_put(w, (uint64_t)(p->M % 65536), 16);
    bw_put(w, 0, 2);
    bw_put(w, (uint64_t)(p->out_word % 8), 3);
    bw_put(w, 0, 2);
    bw_put(w, 0, 1);
    bw_put(w, (uint64_t)fidelity(p), 2);
    bw_put(w, 0, 2);
    bw_put(w, 0, 4);
    bw_put(w, 0, 1);
    bw_put(w, 0, 1);
    bw_put(w, (uint64_t)p->P, 4);
    bw_put(w, p->reduced ? 1 : 0, 1);
    bw_put(w, 0, 1);
    bw_put(w, p->column ? 2 : 0, 2);
    bw_put(w, (uint64_t)(p->R % 64), 6);
    bw_put(w, (uint64_t)(p->omega - 4), 4);
    bw_put(w, (uint64_t)(p->t_inc_log2 - 4), 4);
    bw_put(w, (uint64_t)(p->nu_min + 6), 4);
    bw_put(w, (uint64_t)(p->nu_max + 6), 4);
    bw_put(w, 0, 1); bw_put(w, 0, 1); bw_put(w, 0, 1); bw_put(w, 0, 5);
    if (lossy(p)) {
        bw_put(w, 0, 8);
        if (p->abs_limit >= 0) put_limit(w, p->abs_limit);
        if (p->rel_limit >= 0) put_limit(w, p->rel_limit);
    }
    bw_put(w, (uint64_t)(p->u_max % 32), 5);
    bw_put(w, (uint64_t)(p->gamma_star - 4), 3);
    bw_put(w, (uint64_t)(p->gamma0 % 8), 3);
    bw_put(w, (uint64_t)p->K, 4);
    bw_put(w, 0, 1);
}

/* ------------------------------------------------------------------ encoder state */
struct cs_enc {
    cs_params p;
    int nx, nz, ny, y, P_max, ncomp_max;
    int64_t smin, smax, smid;
    uint16_t *line;    /* nx * nz */
    uint16_t *nw;      /* nz */
    int32_t *cur;      /* nz */
    int32_t *dd;       /* nz */
    int32_t *w;        /* nz * ncomp_max */
    uint32_t *gam;
    uint32_t *acc;     /* < 2^28: at most 2047 values < 2^17 before halving */
    uint64_t seg_start;
    bit_writer bw;
    uint16_t *mbuf;    /* nz mapped indices of one pixel (cs_line2) */
    /* dual-core pipeline (cs_split_*): core A = pass 1 of bands 0..k-1; core B = pass 1 of bands
     * k..nz-1 + pass 2.  Core B has its own copies of the per-band pass-1 state for its bands. */
    int split_k, split_started, errB;
    uint16_t *ring_m;  /* RING x nz mapped indices */
    uint16_t *ring_in; /* RING x nz input samples (bands >= k, copied by core A) */
    int32_t *ring_bd;  /* RING x (P_max + 1): dd[k-1], ..., dd[k-P_max], cur[k-1] */
    uint8_t ring_kind[64];
    int ring_x[64], ring_y[64];
    uint32_t head, tail;
    uint64_t wait_prod, wait_cons;
    uint16_t *nwB;
    int32_t *curB, *ddB, *wB;
};

size_t cs_state_bytes(int nx, int nz, int P)
{
    return (size_t)nx * nz * 2 + (size_t)nz * (2 + 4 + 4 + 4 * (3 + P) + 4 + 4) + sizeof(struct cs_enc);
}

cs_enc *cs_create(int nx, int nz, int P_max, cs_write_fn fn, void *user)
{
    cs_enc *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    e->nx = nx; e->nz = nz; e->P_max = P_max; e->ncomp_max = 3 + P_max;
    e->line = CS_ALLOC_FAST((size_t)nx * nz * sizeof(uint16_t));
    e->nw = calloc((size_t)nz, sizeof(uint16_t));
    e->cur = calloc((size_t)nz, sizeof(int32_t));
    e->dd = calloc((size_t)nz, sizeof(int32_t));
    e->w = calloc((size_t)nz * e->ncomp_max, sizeof(int32_t));
    e->gam = calloc((size_t)nz, sizeof(uint32_t));
    e->acc = calloc((size_t)nz, sizeof(uint32_t));
    e->mbuf = calloc((size_t)nz, sizeof(uint16_t));
    if (!e->line || !e->nw || !e->cur || !e->dd || !e->w || !e->gam || !e->acc || !e->mbuf) { cs_destroy(e); return NULL; }
    e->bw.fn = fn;
    e->bw.user = user;
    return e;
}

void cs_destroy(cs_enc *e)
{
    if (!e) return;
    free(e->line); free(e->nw); free(e->cur); free(e->dd); free(e->w); free(e->gam); free(e->acc); free(e->mbuf);
    free(e->ring_m); free(e->ring_in); free(e->ring_bd); free(e->nwB); free(e->curB); free(e->ddB); free(e->wB);
    free(e);
}

static void set_params(cs_enc *e, const cs_params *p, int ny)
{
    e->p = *p;
    e->ny = ny;
    e->y = 0;
    e->smin = p->is_signed ? -((int64_t)1 << (p->D - 1)) : 0;
    e->smax = p->is_signed ? ((int64_t)1 << (p->D - 1)) - 1 : ((int64_t)1 << p->D) - 1;
    e->smid = p->is_signed ? 0 : ((int64_t)1 << (p->D - 1));
}

int cs_begin(cs_enc *e, const cs_params *p, int ny)
{
    if (p->P > e->P_max) return -1;
    set_params(e, p, ny);
    e->seg_start = e->bw.total;
    e->bw.acc = 0;
    e->bw.nbits = 0;
    pack_header(&e->bw, &e->p, e->nx, ny, e->nz);
    return 0;
}

static void init_weights(const cs_enc *e, int32_t *wbase, int z)     /* pass 1 part of the band start */
{
    const cs_params *p = &e->p;
    int32_t *w = wbase + (size_t)z * e->ncomp_max;
    int pz = z < p->P ? z : p->P;
    int j = 0;
    if (!p->reduced) { w[0] = w[1] = w[2] = 0; j = 3; }
    int64_t wi = ((int64_t)7 << p->omega) >> 3;
    for (int i = 0; i < pz; i++) { w[j++] = (int32_t)wi; wi >>= 3; }
}

static inline void init_stats(cs_enc *e, int z)                      /* pass 2 part */
{
    const cs_params *p = &e->p;
    uint32_t g = 1u << p->gamma0;
    e->gam[z] = g;
    e->acc[z] = (uint32_t)(((((uint64_t)3 << (p->K + 6)) - 49) * g) >> 7);
}

static void init_band(cs_enc *e, int z)
{
    init_weights(e, e->w, z);
    init_stats(e, z);
}

static int64_t mod_star(int64_t x, int r)
{
    if (r >= 64) return x;
    uint64_t m = UINT64_C(1) << r, half = m >> 1;
    return (int64_t)(((uint64_t)x + half) & (m - 1)) - (int64_t)half;
}

static int64_t map_index(int64_t q, int64_t st, int64_t lo, int64_t hi)
{
    int64_t theta = imin(lo, hi), aq = iabs(q);
    if (aq > theta) return aq + theta;
    int64_t signed_q = (st & 1) ? -q : q;
    if (0 <= signed_q && signed_q <= theta) return 2 * aq;
    return 2 * aq - 1;
}

static int64_t max_error(const cs_params *p, int64_t shat)
{
    if (p->abs_limit < 0 && p->rel_limit < 0) return 0;
    if (p->rel_limit < 0) return p->abs_limit;
    int64_t rr = ((int64_t)p->rel_limit * iabs(shat)) >> p->D;
    return p->abs_limit < 0 ? rr : imin(p->abs_limit, rr);
}

static int64_t quantize(int64_t delta, int64_t m)
{
    if (m == 0 || delta == 0) return delta;
    int64_t q = (iabs(delta) + m) / (2 * m + 1);
    return delta > 0 ? q : -q;
}

static void weight_update(const cs_enc *e, int32_t *w, const int64_t *u, int n, int64_t err, int64_t t)
{
    const cs_params *p = &e->p;
    int64_t rho = iclip(p->nu_min + fshr(t - e->nx, p->t_inc_log2), p->nu_min, p->nu_max) + p->D - p->omega;
    int64_t sg = err >= 0 ? 1 : -1;
    int64_t lo = -((int64_t)1 << (p->omega + 2)), hi = ((int64_t)1 << (p->omega + 2)) - 1;
    if (rho >= 0) {
        int64_t half = (int64_t)1 << rho;
        int sh = (int)rho + 1;
        for (int i = 0; i < n; i++) w[i] = (int32_t)iclip(w[i] + fshr(sg * u[i] + half, sh), lo, hi);
    } else {
        int64_t mul = sg * ((int64_t)1 << (-rho));
        for (int i = 0; i < n; i++) w[i] = (int32_t)iclip(w[i] + fshr(u[i] * mul + 1, 1), lo, hi);
    }
}

__attribute__((unused)) static int code_parameter(const cs_enc *e, int z)   /* reference for code_parameter_fast */
{
    uint64_t gam = e->gam[z], acc = e->acc[z];
    uint64_t thr = acc + ((49 * gam) >> 7);
    int kmax = e->p.D - 2;
    if (2 * gam > thr || kmax < 1) return 0;
    int k = 1;
    while (k < kmax && (gam << (k + 1)) <= thr) k++;
    return k;
}

/* code_parameter() without the loop: largest k <= D-2 with gam << (k+1) <= thr, at least 1 */
static inline int code_parameter_fast(const cs_enc *e, int z)
{
    uint32_t gam = e->gam[z];
    uint32_t thr = (uint32_t)e->acc[z] + ((49 * gam) >> 7);
    int kmax = e->p.D - 2;
    if (2 * gam > thr || kmax < 1) return 0;
    int j = (31 - __builtin_clz(thr)) - (31 - __builtin_clz(gam));   /* floor(log2 thr) - floor(log2 gam) */
    if ((gam << j) > thr) j--;                                         /* now the largest j with gam << j <= thr */
    return j < kmax ? j : kmax;
}

/* mapped < 2^D <= 2^16, k <= 14: everything fits 32 bits */
static inline void write_codeword(cs_enc *e, int z, uint32_t mapped)
{
    int k = code_parameter_fast(e, z);
    uint32_t uq = mapped >> k;
    if (uq < (uint32_t)e->p.u_max) {
        uint32_t word = (1u << k) | (mapped & ((1u << k) - 1));
        int len = (int)uq + 1 + k;                           /* <= 32 */
        if (len <= 24) bw_put24(&e->bw, word, len);
        else { bw_put24(&e->bw, 0, len - 24); bw_put24(&e->bw, word, 24); }   /* leading zeros, then 24 bits */
    } else {
        bw_put(&e->bw, mapped, e->p.u_max + e->p.D);
    }
    if (e->gam[z] < (1u << e->p.gamma_star) - 1) { e->gam[z] += 1; e->acc[z] += (uint32_t)mapped; }
    else { e->gam[z] = (e->gam[z] + 1) >> 1; e->acc[z] = (e->acc[z] + (uint32_t)mapped + 1) >> 1; }
}

static inline int32_t fshr32(int32_t v, int s) { return v >= 0 ? (v >> s) : ~((~v) >> s); }
static inline int32_t clip32(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : (v > hi ? hi : v); }

static inline int32_t map_index32(int32_t q, int32_t st, int32_t lo, int32_t hi)
{
    int32_t theta = lo < hi ? lo : hi, aq = q < 0 ? -q : q;
    if (aq > theta) return aq + theta;
    int32_t signed_q = (st & 1) ? -q : q;
    return (0 <= signed_q && signed_q <= theta) ? 2 * aq : 2 * aq - 1;
}

/* Fast line encoder: identical results to cs_line_ref() for R == 32 (D + omega <= 30), using 32-bit
 * arithmetic where the values provably fit (D <= 16: samples < 2^16, local sums and differences
 * < 2^18, weights < 2^21) and 64-bit only for the weighted sum. */
static int cs_line_ref(cs_enc *e, const uint16_t *in);

CS_HOT int cs_line(cs_enc *e, const uint16_t *in)
{
    const cs_params *p = &e->p;
    if (p->R != 32 || e->y == 0) return cs_line_ref(e, in);       /* first line: rare paths, keep reference */
    const int nx = e->nx, nz = e->nz, y = e->y;
    if (y >= e->ny) return -1;
    const int32_t smin = (int32_t)e->smin, smax = (int32_t)e->smax, smid = (int32_t)e->smid;
    const int omega = p->omega, full = !p->reduced, column = p->column, P = p->P;
    const int32_t wlo = -(1 << (omega + 2)), whi = (1 << (omega + 2)) - 1;
    const int nl_abs = p->abs_limit >= 0 && p->rel_limit < 0;           /* constant max error */
    const int32_t m_const = nl_abs ? p->abs_limit : 0;
    const int lossless = p->abs_limit < 0 && p->rel_limit < 0;
    const int32_t smid4 = 4 * smid;

    for (int x = 0; x < nx; x++) {
        uint16_t *Lx = e->line + (size_t)x * nz;
        const uint16_t *Lw = x > 0 ? Lx - nz : NULL;
        const uint16_t *Lne = x < nx - 1 ? Lx + nz : NULL;
        const uint16_t *src = in + (size_t)x * nz;
        const int64_t t = (int64_t)y * nx + x;
        /* weight step exponent depends only on t */
        int64_t rho64 = iclip(p->nu_min + fshr(t - nx, p->t_inc_log2), p->nu_min, p->nu_max) + p->D - omega;
        const int rho = (int)rho64;
        for (int z = 0; z < nz; z++) {
            PROF_T(c0);
            int32_t s = p->is_signed ? (int32_t)(int16_t)src[z] : (int32_t)src[z];
            if (s < smin || s > smax) return -1;
            const int pz = z < P ? z : P;
            const int32_t N = (int32_t)Lx[z] + smin;
            int32_t sigma;
            if (column) sigma = 4 * N;
            else if (x == 0) sigma = 2 * (N + (int32_t)Lne[z] + smin);
            else if (x == nx - 1) sigma = ((int32_t)Lw[z] + smin) + ((int32_t)e->nw[z] + smin) + 2 * N;
            else sigma = ((int32_t)Lw[z] + smin) + ((int32_t)e->nw[z] + smin) + N + ((int32_t)Lne[z] + smin);

            int32_t u[MAX_COMP];
            int n = 0;
            if (full) {
                int32_t left = x > 0 ? (int32_t)Lw[z] + smin : N;
                int32_t upleft = x > 0 ? (int32_t)e->nw[z] + smin : N;
                u[0] = 4 * N - sigma;
                u[1] = 4 * left - sigma;
                u[2] = 4 * upleft - sigma;
                n = 3;
            }
            for (int i = 1; i <= pz; i++) u[n++] = e->dd[z - i];
            int32_t *w = e->w + (size_t)z * e->ncomp_max;
            /* With R = 32 the standard reduces dhat + (sigma - 4 s_mid) 2^omega modulo 2^32 (mod*_32),
             * and two's-complement arithmetic is exact modulo 2^32, so 32-bit wrap-around multiplies
             * and adds give exactly the same value as the 64-bit reference. */
            uint32_t uacc = 0;
            for (int i = 0; i < n; i++) uacc += (uint32_t)w[i] * (uint32_t)u[i];
            PROF_T(c1);

            int32_t v = (int32_t)(uacc + ((uint32_t)(sigma - smid4) << omega));
            /* gcc's >> on signed values is an arithmetic shift, i.e. the floor shift the standard uses */
            int32_t st = clip32((v >> (omega + 1)) + 2 * smid + 1, 2 * smin, 2 * smax + 1);
            int32_t shat = st >> 1;
            int32_t q, lo, hi, sp;
            if (lossless) {
                q = s - shat; lo = shat - smin; hi = smax - shat; sp = s;
            } else {
                int32_t m = nl_abs ? m_const : (int32_t)max_error(p, shat);
                if (m == 0) {
                    q = s - shat; lo = shat - smin; hi = smax - shat; sp = s;
                } else {
                    int32_t step = 2 * m + 1, d = s - shat;
                    q = d == 0 ? 0 : (d > 0 ? (d + m) / step : -((-d + m) / step));
                    lo = (shat - smin + m) / step;
                    hi = (smax - shat + m) / step;
                    sp = clip32(shat + q * step, smin, smax);
                }
            }
            int32_t mapped = map_index32(q, st, lo, hi);
            e->cur[z] = sp;
            e->dd[z] = 4 * sp - sigma;
            if (n) {
                const int pos = (2 * sp - st) >= 0;
                if (rho >= 0) {
                    const int32_t half = 1 << rho;
                    const int sh = rho + 1;
                    if (pos) for (int i = 0; i < n; i++) w[i] = clip32(w[i] + ((u[i] + half) >> sh), wlo, whi);
                    else     for (int i = 0; i < n; i++) w[i] = clip32(w[i] + ((half - u[i]) >> sh), wlo, whi);
                } else {
                    const int32_t sg = pos ? 1 : -1;
                    int64_t mul = (int64_t)sg << (-rho);
                    for (int i = 0; i < n; i++) w[i] = (int32_t)iclip(w[i] + fshr((int64_t)u[i] * mul + 1, 1), wlo, whi);
                }
            }
            PROF_T(c2);
            write_codeword(e, z, (uint32_t)mapped);
            PROF_T(c3);
            PROF_ADD(0, c0, c1);
            PROF_ADD(1, c1, c2);
            PROF_ADD(2, c2, c3);
        }
        memcpy(e->nw, Lx, (size_t)nz * sizeof(uint16_t));
        for (int z = 0; z < nz; z++) Lx[z] = (uint16_t)(e->cur[z] - smin);
    }
    e->y++;
    return 0;
}

static int cs_line_ref(cs_enc *e, const uint16_t *in)
{
    const cs_params *p = &e->p;
    const int nx = e->nx, nz = e->nz, y = e->y;
    if (y >= e->ny) return -1;
    const int64_t smin = e->smin, smax = e->smax;

    for (int x = 0; x < nx; x++) {
        uint16_t *Lx = e->line + (size_t)x * nz;                       /* N (prev line) */
        const uint16_t *Lw = x > 0 ? e->line + (size_t)(x - 1) * nz : NULL;          /* W (cur line) */
        const uint16_t *Lne = x < nx - 1 ? e->line + (size_t)(x + 1) * nz : NULL;   /* NE (prev) */
        const int64_t t = (int64_t)y * nx + x;
        for (int z = 0; z < nz; z++) {
            int64_t s = p->is_signed ? (int64_t)(int16_t)in[(size_t)x * nz + z] : (int64_t)in[(size_t)x * nz + z];
            if (s < smin || s > smax) return -1;
            const int pz = z < p->P ? z : p->P;
            int64_t mapped, sp;

            if (t == 0) {
                int64_t st = (p->P > 0 && z > 0) ? 2 * (int64_t)e->cur[z - 1] : 2 * e->smid;
                int64_t shat = fshr(st, 1);
                mapped = map_index(s - shat, st, shat - smin, smax - shat);
                e->cur[z] = (int32_t)s;
                e->dd[z] = 0;
                init_band(e, z);
                bw_put(&e->bw, (uint64_t)mapped, p->D);
                continue;
            }
#define N_  ((int64_t)Lx[z] + smin)
#define NE_ ((int64_t)Lne[z] + smin)
#define W_  ((int64_t)Lw[z] + smin)
#define NW_ ((int64_t)e->nw[z] + smin)
            int64_t sigma;
            if (p->column) sigma = y > 0 ? 4 * N_ : 4 * W_;
            else if (y == 0) sigma = 4 * W_;
            else if (x == 0) sigma = 2 * (N_ + NE_);
            else if (x == nx - 1) sigma = W_ + NW_ + 2 * N_;
            else sigma = W_ + NW_ + N_ + NE_;

            int64_t u[MAX_COMP];
            int n = 0;
            if (!p->reduced) {
                if (y == 0) { u[0] = u[1] = u[2] = 0; }
                else {
                    int64_t up = N_;
                    int64_t left = x > 0 ? W_ : up;
                    int64_t upleft = x > 0 ? NW_ : up;
                    u[0] = 4 * up - sigma;
                    u[1] = 4 * left - sigma;
                    u[2] = 4 * upleft - sigma;
                }
                n = 3;
            }
#undef N_
#undef NE_
#undef W_
#undef NW_
            for (int i = 1; i <= pz; i++) u[n++] = e->dd[z - i];
            int32_t *w = e->w + (size_t)z * e->ncomp_max;
            int64_t dhat = 0;
            for (int i = 0; i < n; i++) dhat += (int64_t)w[i] * u[i];

            int64_t v = mod_star(dhat + (sigma - 4 * e->smid) * ((int64_t)1 << p->omega), p->R);
            int64_t st = iclip(fshr(v, p->omega + 1) + 2 * e->smid + 1, 2 * smin, 2 * smax + 1);
            int64_t shat = fshr(st, 1);
            int64_t m = max_error(p, shat);
            int64_t step = 2 * m + 1;
            int64_t q = quantize(s - shat, m);
            mapped = map_index(q, st, (shat - smin + m) / step, (smax - shat + m) / step);
            sp = iclip(shat + q * step, smin, smax);
            e->cur[z] = (int32_t)sp;
            e->dd[z] = (int32_t)(4 * sp - sigma);
            if (n) weight_update(e, w, u, n, 2 * sp - st, t);
            write_codeword(e, z, (uint32_t)mapped);
        }
        /* commit pixel x: keep its previous-line values as NW for pixel x + 1, then overwrite */
        memcpy(e->nw, Lx, (size_t)nz * sizeof(uint16_t));
        for (int z = 0; z < nz; z++) Lx[z] = (uint16_t)((int64_t)e->cur[z] - smin);
    }
    e->y++;
    return 0;
}

/* ------------------------------------------------------------------ two-pass form
 * Pass 1 (prediction, quantizer, mapping, weight update) of bands z0..z1-1 of one pixel writes the
 * mapped indices; pass 2 (adaptive Golomb coding) codes the pixel.  Pass 2 is the only user of gam/acc
 * and the bit writer, so the passes can run on different cores.  Bands z0..z1-1 need from the bands
 * below only dd[z0-P..z0-1] (and cur[z0-1] at the first pixel of an image) of the same pixel, so the
 * bands can also be split between cores.  Same arithmetic as cs_line() / cs_line_ref(). */
typedef struct {
    uint16_t *nw;
    int32_t *cur, *dd, *w;
} p1_state;

/* y > 0 and R == 32 (as cs_line) */
ALWAYS_INLINE int p1_fast(const cs_enc *e, const p1_state *ps, const uint16_t *src, int x, int y, int z0, int z1,
                          uint16_t *out)
{
    const cs_params *p = &e->p;
    const int nx = e->nx, nz = e->nz;
    const int32_t smin = (int32_t)e->smin, smax = (int32_t)e->smax, smid = (int32_t)e->smid;
    const int omega = p->omega, full = !p->reduced, column = p->column, P = p->P;
    const int32_t wlo = -(1 << (omega + 2)), whi = (1 << (omega + 2)) - 1;
    const int nl_abs = p->abs_limit >= 0 && p->rel_limit < 0;
    const int32_t m_const = nl_abs ? p->abs_limit : 0;
    const int lossless = p->abs_limit < 0 && p->rel_limit < 0;
    const int32_t smid4 = 4 * smid;
    uint16_t *Lx = e->line + (size_t)x * nz;
    const uint16_t *Lw = x > 0 ? Lx - nz : NULL;
    const uint16_t *Lne = x < nx - 1 ? Lx + nz : NULL;
    uint16_t *nw = ps->nw;
    int32_t *cur = ps->cur, *dd = ps->dd, *wbase = ps->w;
    const int64_t t = (int64_t)y * nx + x;
    const int rho = (int)(iclip(p->nu_min + fshr(t - nx, p->t_inc_log2), p->nu_min, p->nu_max) + p->D - omega);
    for (int z = z0; z < z1; z++) {
        int32_t s = p->is_signed ? (int32_t)(int16_t)src[z] : (int32_t)src[z];
        if (s < smin || s > smax) return -1;
        const int pz = z < P ? z : P;
        const int32_t N = (int32_t)Lx[z] + smin;
        int32_t sigma;
        if (column) sigma = 4 * N;
        else if (x == 0) sigma = 2 * (N + (int32_t)Lne[z] + smin);
        else if (x == nx - 1) sigma = ((int32_t)Lw[z] + smin) + ((int32_t)nw[z] + smin) + 2 * N;
        else sigma = ((int32_t)Lw[z] + smin) + ((int32_t)nw[z] + smin) + N + ((int32_t)Lne[z] + smin);
        int32_t u[MAX_COMP];
        int n = 0;
        if (full) {
            int32_t left = x > 0 ? (int32_t)Lw[z] + smin : N;
            int32_t upleft = x > 0 ? (int32_t)nw[z] + smin : N;
            u[0] = 4 * N - sigma;
            u[1] = 4 * left - sigma;
            u[2] = 4 * upleft - sigma;
            n = 3;
        }
        for (int i = 1; i <= pz; i++) u[n++] = dd[z - i];
        int32_t *w = wbase + (size_t)z * e->ncomp_max;
        uint32_t uacc = 0;
        for (int i = 0; i < n; i++) uacc += (uint32_t)w[i] * (uint32_t)u[i];
        int32_t v = (int32_t)(uacc + ((uint32_t)(sigma - smid4) << omega));
        int32_t st = clip32((v >> (omega + 1)) + 2 * smid + 1, 2 * smin, 2 * smax + 1);
        int32_t shat = st >> 1;
        int32_t q, lo, hi, sp;
        if (lossless) {
            q = s - shat; lo = shat - smin; hi = smax - shat; sp = s;
        } else {
            int32_t m = nl_abs ? m_const : (int32_t)max_error(p, shat);
            if (m == 0) {
                q = s - shat; lo = shat - smin; hi = smax - shat; sp = s;
            } else {
                int32_t step = 2 * m + 1, d = s - shat;
                q = d == 0 ? 0 : (d > 0 ? (d + m) / step : -((-d + m) / step));
                lo = (shat - smin + m) / step;
                hi = (smax - shat + m) / step;
                sp = clip32(shat + q * step, smin, smax);
            }
        }
        out[z] = (uint16_t)map_index32(q, st, lo, hi);
        cur[z] = sp;
        dd[z] = 4 * sp - sigma;
        if (n) {
            const int pos = (2 * sp - st) >= 0;
            if (rho >= 0) {
                const int32_t half = 1 << rho;
                const int sh = rho + 1;
                if (pos) for (int i = 0; i < n; i++) w[i] = clip32(w[i] + ((u[i] + half) >> sh), wlo, whi);
                else     for (int i = 0; i < n; i++) w[i] = clip32(w[i] + ((half - u[i]) >> sh), wlo, whi);
            } else {
                const int32_t sg = pos ? 1 : -1;
                int64_t mul = (int64_t)sg << (-rho);
                for (int i = 0; i < n; i++) w[i] = (int32_t)iclip(w[i] + fshr((int64_t)u[i] * mul + 1, 1), wlo, whi);
            }
        }
    }
    memcpy(nw + z0, Lx + z0, (size_t)(z1 - z0) * sizeof(uint16_t));
    for (int z = z0; z < z1; z++) Lx[z] = (uint16_t)(cur[z] - smin);
    return 0;
}

/* any line (as cs_line_ref); used for the first line of each image and R != 32 */
static __attribute__((noinline)) int p1_ref(const cs_enc *e, const p1_state *ps, const uint16_t *src, int x, int y,
                                            int z0, int z1, uint16_t *out)
{
    const cs_params *p = &e->p;
    const int nx = e->nx, nz = e->nz;
    const int64_t smin = e->smin, smax = e->smax;
    uint16_t *Lx = e->line + (size_t)x * nz;
    const uint16_t *Lw = x > 0 ? Lx - nz : NULL;
    const uint16_t *Lne = x < nx - 1 ? Lx + nz : NULL;
    uint16_t *nw = ps->nw;
    int32_t *cur = ps->cur, *dd = ps->dd;
    const int64_t t = (int64_t)y * nx + x;
    for (int z = z0; z < z1; z++) {
        int64_t s = p->is_signed ? (int64_t)(int16_t)src[z] : (int64_t)src[z];
        if (s < smin || s > smax) return -1;
        const int pz = z < p->P ? z : p->P;
        if (t == 0) {
            int64_t st = (p->P > 0 && z > 0) ? 2 * (int64_t)cur[z - 1] : 2 * e->smid;
            int64_t shat = fshr(st, 1);
            out[z] = (uint16_t)map_index(s - shat, st, shat - smin, smax - shat);
            cur[z] = (int32_t)s;
            dd[z] = 0;
            init_weights(e, ps->w, z);
            continue;
        }
#define N_  ((int64_t)Lx[z] + smin)
#define NE_ ((int64_t)Lne[z] + smin)
#define W_  ((int64_t)Lw[z] + smin)
#define NW_ ((int64_t)nw[z] + smin)
        int64_t sigma;
        if (p->column) sigma = y > 0 ? 4 * N_ : 4 * W_;
        else if (y == 0) sigma = 4 * W_;
        else if (x == 0) sigma = 2 * (N_ + NE_);
        else if (x == nx - 1) sigma = W_ + NW_ + 2 * N_;
        else sigma = W_ + NW_ + N_ + NE_;
        int64_t u[MAX_COMP];
        int n = 0;
        if (!p->reduced) {
            if (y == 0) { u[0] = u[1] = u[2] = 0; }
            else {
                int64_t up = N_;
                int64_t left = x > 0 ? W_ : up;
                int64_t upleft = x > 0 ? NW_ : up;
                u[0] = 4 * up - sigma;
                u[1] = 4 * left - sigma;
                u[2] = 4 * upleft - sigma;
            }
            n = 3;
        }
#undef N_
#undef NE_
#undef W_
#undef NW_
        for (int i = 1; i <= pz; i++) u[n++] = dd[z - i];
        int32_t *w = ps->w + (size_t)z * e->ncomp_max;
        int64_t dhat = 0;
        for (int i = 0; i < n; i++) dhat += (int64_t)w[i] * u[i];
        int64_t v = mod_star(dhat + (sigma - 4 * e->smid) * ((int64_t)1 << p->omega), p->R);
        int64_t st = iclip(fshr(v, p->omega + 1) + 2 * e->smid + 1, 2 * smin, 2 * smax + 1);
        int64_t shat = fshr(st, 1);
        int64_t m = max_error(p, shat);
        int64_t step = 2 * m + 1;
        int64_t q = quantize(s - shat, m);
        out[z] = (uint16_t)map_index(q, st, (shat - smin + m) / step, (smax - shat + m) / step);
        int64_t sp = iclip(shat + q * step, smin, smax);
        cur[z] = (int32_t)sp;
        dd[z] = (int32_t)(4 * sp - sigma);
        if (n) weight_update(e, w, u, n, 2 * sp - st, t);
    }
    memcpy(nw + z0, Lx + z0, (size_t)(z1 - z0) * sizeof(uint16_t));
    for (int z = z0; z < z1; z++) Lx[z] = (uint16_t)((int64_t)cur[z] - smin);
    return 0;
}

/* pass 2 of one pixel; first = first pixel of the image (samples coded raw, statistics start) */
ALWAYS_INLINE void p2(cs_enc *e, const uint16_t *m, int first)
{
    const int nz = e->nz;
    if (first) {
        for (int z = 0; z < nz; z++) { init_stats(e, z); bw_put(&e->bw, m[z], e->p.D); }
        return;
    }
    for (int z = 0; z < nz; z++) write_codeword(e, z, m[z]);
}

/* Word-based MSB-first bit writer over e->bw, kept in locals by pass 2: bb holds 32 - nfree pending
 * bits at the top; base = bytes flushed before e->bw.buf.  Byte-wise stores through uint8_t* would
 * otherwise make the compiler reload the whole coder state after every output byte. */
typedef struct { uint32_t bb; int nfree; uint8_t *op; uint64_t base; } cs_ww;

ALWAYS_INLINE void ww_load(cs_enc *e, cs_ww *w)
{
    const int nb = e->bw.nbits;
    w->bb = nb ? (e->bw.acc & ((1u << nb) - 1)) << (32 - nb) : 0;   /* acc keeps old bits above nbits */
    w->nfree = 32 - nb;
    w->op = e->bw.buf + e->bw.n;
    w->base = e->bw.total - e->bw.n;
}

ALWAYS_INLINE void ww_room(cs_enc *e, cs_ww *w, int bytes)
{
    if (e->bw.buf + OUTBUF - w->op < bytes) {
        e->bw.n = (size_t)(w->op - e->bw.buf);
        w->base += e->bw.n;
        bw_flush(&e->bw);
        w->op = e->bw.buf;
    }
}

ALWAYS_INLINE void ww_store(cs_enc *e, cs_ww *w)          /* back to the byte-level writer state */
{
    int pending = 32 - w->nfree;
    while (pending >= 8) {
        ww_room(e, w, 1);
        *w->op++ = (uint8_t)(w->bb >> 24);
        w->bb <<= 8;
        pending -= 8;
    }
    e->bw.n = (size_t)(w->op - e->bw.buf);
    e->bw.total = w->base + e->bw.n;
    e->bw.acc = pending ? w->bb >> (32 - pending) : 0;
    e->bw.nbits = pending;
}

ALWAYS_INLINE uint64_t ww_bytes(const cs_enc *e, const cs_ww *w) { return w->base + (uint64_t)(w->op - e->bw.buf); }

ALWAYS_INLINE void ww_put(cs_enc *e, cs_ww *w, uint32_t v, int len)       /* 1 <= len <= 32, v < 2^len */
{
    if (len < w->nfree) {
        w->nfree -= len;
        w->bb |= v << w->nfree;
    } else {
        const int r = len - w->nfree;
        const uint32_t word = w->bb | (r < 32 ? v >> r : 0);
        ww_room(e, w, 4);
        w->op[0] = (uint8_t)(word >> 24); w->op[1] = (uint8_t)(word >> 16);
        w->op[2] = (uint8_t)(word >> 8);  w->op[3] = (uint8_t)word;
        w->op += 4;
        w->nfree = 32 - r;
        w->bb = r ? v << w->nfree : 0;
    }
}

/* pass 2 of one pixel (not the first of an image): as write_codeword() for every band */
ALWAYS_INLINE void p2w(cs_enc *e, cs_ww *w, const uint16_t *restrict m)
{
    const int nz = e->nz, D = e->p.D, u_max = e->p.u_max, kmax = e->p.D - 2;
    const uint32_t gmax = (1u << e->p.gamma_star) - 1;
    uint32_t *restrict gam = e->gam, *restrict acc = e->acc;
    for (int z = 0; z < nz; z++) {
        const uint32_t mapped = m[z];
        uint32_t g = gam[z], a = acc[z];
        const uint32_t thr = a + ((49 * g) >> 7);
        int k = 0;
        if (2 * g <= thr && kmax >= 1) {
            int j = __builtin_clz(g) - __builtin_clz(thr);
            if ((g << j) > thr) j--;
            k = j < kmax ? j : kmax;
        }
        const uint32_t uq = mapped >> k;
        if (uq < (uint32_t)u_max) {
            const uint32_t word = (1u << k) | (mapped & ((1u << k) - 1));
            const int len = (int)uq + 1 + k;
            if (len <= 24) ww_put(e, w, word, len);
            else { ww_put(e, w, 0, len - 24); ww_put(e, w, word, 24); }
        } else {
            ww_put(e, w, 0, u_max);                                    /* escape: u_max zeros, D bits */
            ww_put(e, w, mapped, D);
        }
        if (g < gmax) { g += 1; a += mapped; }
        else { g = (g + 1) >> 1; a = (a + mapped + 1) >> 1; }
        gam[z] = g;
        acc[z] = a;
    }
}

CS_HOT int cs_line2(cs_enc *e, const uint16_t *in)
{
    const int y = e->y, nx = e->nx, nz = e->nz;
    if (y >= e->ny) return -1;
    const int fast = e->p.R == 32 && y > 0;
    const p1_state ps = {e->nw, e->cur, e->dd, e->w};
    cs_ww w;
    ww_load(e, &w);
    for (int x = 0; x < nx; x++) {
        const uint16_t *src = in + (size_t)x * nz;
        if (fast ? p1_fast(e, &ps, src, x, y, 0, nz, e->mbuf) : p1_ref(e, &ps, src, x, y, 0, nz, e->mbuf)) {
            ww_store(e, &w);
            return -1;
        }
        if (y == 0 && x == 0) {
            ww_store(e, &w);
            p2(e, e->mbuf, 1);
            ww_load(e, &w);
        } else {
            p2w(e, &w, e->mbuf);
        }
    }
    ww_store(e, &w);
    e->y++;
    return 0;
}

/* ------------------------------------------------------------------ dual-core pipeline
 * Core A (cs_split_image / cs_split_line / cs_split_end) runs pass 1 for bands 0..k-1 and publishes
 * each pixel in a ring: its mapped indices, the input samples of bands k..nz-1 and the boundary
 * values dd[k-P..k-1], cur[k-1].  Core B (cs_split_consume) runs pass 1 for bands k..nz-1 with its
 * own state, then pass 2 for the whole pixel, and writes the image headers and padding (image
 * markers travel through the ring).  k = nz: plain pass pipeline (B = entropy coding only). */
#define RING 64
enum { SLOT_PIXEL = 0, SLOT_IMAGE = 1, SLOT_END = 2 };

ALWAYS_INLINE uint32_t ld_acq(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
ALWAYS_INLINE void st_rel(uint32_t *p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

uint64_t cs_split_wait_cycles(const cs_enc *e, int consumer) { return consumer ? e->wait_cons : e->wait_prod; }

int cs_split_begin(cs_enc *e, int k)
{
    const int nz = e->nz;
    if (k < 1 || k > nz) return -1;
    e->split_k = k;
    e->split_started = 0;
    e->errB = 0;
    e->head = e->tail = 0;
    e->wait_prod = e->wait_cons = 0;
    e->ring_m = CS_ALLOC_FAST((size_t)RING * nz * sizeof(uint16_t));
    e->ring_in = CS_ALLOC_FAST((size_t)RING * nz * sizeof(uint16_t));
    e->ring_bd = CS_ALLOC_FAST((size_t)RING * (e->P_max + 1) * sizeof(int32_t));
    e->nwB = CS_ALLOC_FAST((size_t)nz * sizeof(uint16_t));
    e->curB = CS_ALLOC_FAST((size_t)nz * sizeof(int32_t));
    e->ddB = CS_ALLOC_FAST((size_t)nz * sizeof(int32_t));
    e->wB = CS_ALLOC_FAST((size_t)nz * e->ncomp_max * sizeof(int32_t));
    if (!e->ring_m || !e->ring_in || !e->ring_bd || !e->nwB || !e->curB || !e->ddB || !e->wB) return -1;
    memset(e->curB, 0, (size_t)nz * sizeof(int32_t));
    memset(e->ddB, 0, (size_t)nz * sizeof(int32_t));
    return 0;
}

ALWAYS_INLINE uint32_t producer_slot(cs_enc *e)          /* wait for a free slot */
{
    const uint32_t h = e->head;
    if (h - ld_acq(&e->tail) >= RING) {
        const uint32_t c0 = CYC();
        while (h - ld_acq(&e->tail) >= RING) { }
        e->wait_prod += (uint32_t)(CYC() - c0);
    }
    return h % RING;
}

int cs_split_image(cs_enc *e, const cs_params *p, int ny)
{
    if (p->P > e->P_max) return -1;
    if (!e->split_started) { set_params(e, p, ny); e->split_started = 1; }   /* core B reads e->p from now on */
    else if (memcmp(&e->p, p, sizeof *p)) return -1;
    e->ny = ny;
    e->y = 0;
    const uint32_t i = producer_slot(e);
    e->ring_kind[i] = SLOT_IMAGE;
    e->ring_y[i] = ny;
    st_rel(&e->head, e->head + 1);
    return 0;
}

int cs_split_line(cs_enc *e, const uint16_t *in)
{
    const int y = e->y, nx = e->nx, nz = e->nz, k = e->split_k, Pm = e->P_max;
    if (y >= e->ny) return -1;
    const int fast = e->p.R == 32 && y > 0;
    const p1_state ps = {e->nw, e->cur, e->dd, e->w};
    int bad = 0;
    for (int x = 0; x < nx; x++) {
        const uint16_t *src = in + (size_t)x * nz;
        const uint32_t i = producer_slot(e);
        uint16_t *m = e->ring_m + (size_t)i * nz;
        bad |= fast ? p1_fast(e, &ps, src, x, y, 0, k, m) : p1_ref(e, &ps, src, x, y, 0, k, m);
        if (k < nz) {
            memcpy(e->ring_in + (size_t)i * nz + k, src + k, (size_t)(nz - k) * sizeof(uint16_t));
            int32_t *bd = e->ring_bd + (size_t)i * (Pm + 1);
            for (int j = 1; j <= Pm && j <= k; j++) bd[j - 1] = e->dd[k - j];
            bd[Pm] = e->cur[k - 1];
        }
        e->ring_kind[i] = SLOT_PIXEL;
        e->ring_x[i] = x;
        e->ring_y[i] = y;
        st_rel(&e->head, e->head + 1);
    }
    e->y++;
    return bad ? -1 : 0;
}

void cs_split_end(cs_enc *e)
{
    const uint32_t i = producer_slot(e);
    e->ring_kind[i] = SLOT_END;
    st_rel(&e->head, e->head + 1);
}

static void image_finish(cs_enc *e)
{
    bw_align(&e->bw);
    while ((e->bw.total - e->seg_start) % (uint64_t)e->p.out_word) bw_byte(&e->bw, 0);
}

CS_HOT_B int cs_split_consume(cs_enc *e, cs_line_cb cb, void *user)
{
    const int nx = e->nx, nz = e->nz, k = e->split_k, Pm = e->P_max;
    const p1_state ps = {e->nwB, e->curB, e->ddB, e->wB};
    int started = 0, line = 0;
    cs_ww w;
    ww_load(e, &w);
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
            uint16_t *m = e->ring_m + (size_t)i * nz;
            if (k < nz) {
                const int32_t *bd = e->ring_bd + (size_t)i * (Pm + 1);
                for (int j = 1; j <= Pm && j <= k; j++) e->ddB[k - j] = bd[j - 1];
                e->curB[k - 1] = bd[Pm];
                const uint16_t *src = e->ring_in + (size_t)i * nz;
                if (e->p.R == 32 && y > 0) e->errB |= p1_fast(e, &ps, src, x, y, k, nz, m);
                else e->errB |= p1_ref(e, &ps, src, x, y, k, nz, m);
            }
            if (y == 0 && x == 0) {
                ww_store(e, &w);
                p2(e, m, 1);
                ww_load(e, &w);
            } else {
                p2w(e, &w, m);
            }
            st_rel(&e->tail, t + 1);
            if (x == nx - 1 && cb) cb(line++, ww_bytes(e, &w), user);
            continue;
        }
        ww_store(e, &w);
        if (started) image_finish(e);
        if (kind == SLOT_END) {
            st_rel(&e->tail, t + 1);
            break;
        }
        e->seg_start = e->bw.total;                       /* SLOT_IMAGE: header of the next image */
        e->bw.acc = 0;
        e->bw.nbits = 0;
        pack_header(&e->bw, &e->p, nx, e->ring_y[i], nz);
        started = 1;
        ww_load(e, &w);
        st_rel(&e->tail, t + 1);
    }
    bw_flush(&e->bw);
    return e->errB ? -1 : 0;
}

uint64_t cs_end(cs_enc *e)
{
    bw_align(&e->bw);
    while ((e->bw.total - e->seg_start) % (uint64_t)e->p.out_word) bw_byte(&e->bw, 0);
    bw_flush(&e->bw);
    return e->bw.total - e->seg_start;
}
