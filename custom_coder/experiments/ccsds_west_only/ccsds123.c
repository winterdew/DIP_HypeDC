/* EXPERIMENT copy of ccsds/c/ccsds123.c with a non-standard --west-only option (see ccsds123.h). Do not use as the reference. */
/*
 * CCSDS 123.0-B-1 / B-2 (near-lossless) encoder and decoder.  See ccsds123.h.
 * Function names follow ../python/ccsds123/common.py; equation numbers refer to the standard.
 */
#include "ccsds123.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_COMP 18 /* 3 directional + up to 15 spectral components */

/* ---------------------------------------------------------------------------------------
 * Small integer helpers.  Python's >> and // floor towards -inf; C's >> on negative values
 * is implementation-defined, so floor shifts are done explicitly.
 * ------------------------------------------------------------------------------------- */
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

/* ---------------------------------------------------------------------------------------
 * Parameters
 * ------------------------------------------------------------------------------------- */
void ccsds_params_default(ccsds_params *p)
{
    memset(p, 0, sizeof *p);
    p->D = 0;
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

static int lossy(const ccsds_params *p) { return p->abs_limit >= 0 || p->rel_limit >= 0; }

int ccsds_params_resolve(ccsds_params *p, int nx, int ny, int nz, char *err, size_t errlen)
{
    if (nx < 1 || nx > 65536 || ny < 1 || ny > 65536 || nz < 1 || nz > 65536)
        return set_err(err, errlen, "each image dimension must be in 1..65536 (3.2)"), -1;
    if (p->D < 2 || p->D > 16) return set_err(err, errlen, "dynamic range D must be in 2..16 (3.3.1)"), -1;
    if (p->is_signed != 0 && p->is_signed != 1) return set_err(err, errlen, "is_signed must be set"), -1;
    {
        int depth_max = p->D - 1 < 16 ? p->D - 1 : 16;
        if (p->abs_limit >= 0 && bit_length((uint32_t)p->abs_limit) > depth_max)
            return set_err(err, errlen, "abs_limit must be in 0..%d for D=%d (4.8.2.2)", (1 << depth_max) - 1, p->D), -1;
        if (p->rel_limit >= 0 && bit_length((uint32_t)p->rel_limit) > depth_max)
            return set_err(err, errlen, "rel_limit must be in 0..%d for D=%d (4.8.2.2)", (1 << depth_max) - 1, p->D), -1;
    }
    if (p->west_only) p->reduced = 1;  /* experiment: no directional (north) components */
    if (nx == 1) {
        p->column = 1;                 /* mandatory for NX = 1 (4.4.1) */
        if (lossy(p)) p->reduced = 1;  /* B-2 4.3.1 */
    }
    if (p->P < 0 || p->P > 15) return set_err(err, errlen, "P must be in 0..15 (4.2)"), -1;
    if (p->omega < 4 || p->omega > 19) return set_err(err, errlen, "omega must be in 4..19 (4.6.1.2)"), -1;
    {
        int r_min = p->D + p->omega + 2 > 32 ? p->D + p->omega + 2 : 32;
        if (p->R == 0) p->R = r_min;
        if (p->R < r_min || p->R > 64) return set_err(err, errlen, "R must be in %d..64 (4.7.1b)", r_min), -1;
    }
    if (!(-6 <= p->nu_min && p->nu_min <= p->nu_max && p->nu_max <= 9))
        return set_err(err, errlen, "need -6 <= nu_min <= nu_max <= 9 (4.8.2a)"), -1;
    if (p->t_inc_log2 < 4 || p->t_inc_log2 > 11)
        return set_err(err, errlen, "t_inc must be a power of two in 2^4..2^11 (4.8.2b)"), -1;
    if (p->gamma0 < 1 || p->gamma0 > 8) return set_err(err, errlen, "gamma0 must be in 1..8 (5.4.3.2.2.2)"), -1;
    {
        int gmin = p->gamma0 + 1 > 4 ? p->gamma0 + 1 : 4;
        if (p->gamma_star < gmin || p->gamma_star > 11)
            return set_err(err, errlen, "gamma* must be in max(4, gamma0+1)..11"), -1;
    }
    if (p->K < 0) p->K = p->D - 2 < 3 ? p->D - 2 : 3;
    {
        int kmax = p->D - 2 < 14 ? p->D - 2 : 14;
        if (p->K > kmax) return set_err(err, errlen, "K must be in 0..min(D-2, 14) (5.4.3.2.3.3)"), -1;
    }
    if (p->u_max < 8 || p->u_max > 32) return set_err(err, errlen, "u_max must be in 8..32 (5.4.3.2.3.1)"), -1;
    if (!p->bsq) {
        if (p->M == 0) p->M = nz;
        if (p->M < 1 || p->M > nz) return set_err(err, errlen, "sub-frame depth M must be in 1..NZ (5.4.2.2.2)"), -1;
    } else {
        p->M = 0;
    }
    if (p->out_word < 1 || p->out_word > 8) return set_err(err, errlen, "output word size must be in 1..8 bytes (5.2.2)"), -1;
    if (p->user_data < 0 || p->user_data > 255) return set_err(err, errlen, "user_data must fit in one byte"), -1;
    return 0;
}

/* ---------------------------------------------------------------------------------------
 * Bit writer (MSB first) with a buffered output callback
 * ------------------------------------------------------------------------------------- */
typedef struct {
    uint8_t buf[1 << 16];
    size_t n;
    uint64_t acc;   /* pending bits are the low `nbits` bits */
    int nbits;
    uint64_t total; /* bytes emitted so far */
    ccsds_write_fn fn;
    void *user;
} bit_writer;

static void bw_flush(bit_writer *b)
{
    if (b->n) b->fn(b->user, b->buf, b->n);
    b->n = 0;
}

static void bw_byte(bit_writer *b, uint8_t v)
{
    b->buf[b->n++] = v;
    b->total++;
    if (b->n == sizeof b->buf) bw_flush(b);
}

/* width <= 48 */
static void bw_put(bit_writer *b, uint64_t v, int width)
{
    if (width == 0) return;
    b->acc = (b->acc << width) | (v & ((UINT64_C(1) << width) - 1));
    b->nbits += width;
    while (b->nbits >= 8) {
        b->nbits -= 8;
        bw_byte(b, (uint8_t)(b->acc >> b->nbits));
    }
}

static void bw_align(bit_writer *b)
{
    if (b->nbits) bw_put(b, 0, 8 - b->nbits);
}

/* ---------------------------------------------------------------------------------------
 * Bit reader (decoder)
 * ------------------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *data;
    uint64_t nbits, pos;
    int error;
} bit_reader;

static uint64_t br_get(bit_reader *r, int width)
{
    uint64_t v = 0;
    if (r->pos + (uint64_t)width > r->nbits) {
        r->error = 1;
        r->pos = r->nbits;
        return 0;
    }
    for (int i = 0; i < width; i++) {
        uint64_t pos = r->pos++;
        v = (v << 1) | ((r->data[pos >> 3] >> (7 - (pos & 7))) & 1u);
    }
    return v;
}

static void br_align(bit_reader *r) { r->pos += (8 - (r->pos & 7)) & 7; }

/* ---------------------------------------------------------------------------------------
 * Header (CCSDS 123.0-B-2 5.3); identical to the Python pack_header / unpack_header
 * ------------------------------------------------------------------------------------- */
static int fidelity(const ccsds_params *p)
{
    return (p->abs_limit >= 0 ? 1 : 0) | (p->rel_limit >= 0 ? 2 : 0);
}

static int limit_depth(int limit)
{
    int d = bit_length((uint32_t)limit);
    return d < 1 ? 1 : d;
}

static void put_limit(bit_writer *w, int limit)
{
    int depth = limit_depth(limit);
    bw_put(w, 0, 1);
    bw_put(w, 0, 1);              /* band-independent */
    bw_put(w, 0, 2);
    bw_put(w, (uint64_t)(depth % 16), 4);
    bw_put(w, (uint64_t)limit, depth);
    bw_align(w);
}

static void pack_header(bit_writer *w, const ccsds_params *p, int nx, int ny, int nz)
{
    /* image metadata, essential subpart (table 5-3) */
    bw_put(w, (uint64_t)p->user_data, 8);
    bw_put(w, (uint64_t)(nx % 65536), 16);
    bw_put(w, (uint64_t)(ny % 65536), 16);
    bw_put(w, (uint64_t)(nz % 65536), 16);
    bw_put(w, p->is_signed ? 1 : 0, 1);
    bw_put(w, 0, 1);                         /* reserved */
    bw_put(w, 0, 1);                         /* large dynamic range flag */
    bw_put(w, (uint64_t)(p->D % 16), 4);
    bw_put(w, p->bsq ? 1 : 0, 1);
    bw_put(w, (uint64_t)((p->bsq ? 0 : p->M) % 65536), 16);
    bw_put(w, 0, 2);
    bw_put(w, (uint64_t)(p->out_word % 8), 3);
    bw_put(w, 0, 2);                         /* entropy coder: sample-adaptive */
    bw_put(w, 0, 1);
    bw_put(w, (uint64_t)fidelity(p), 2);
    bw_put(w, 0, 2);
    bw_put(w, 0, 4);                         /* no supplementary information tables */
    /* predictor metadata, primary subpart (table 5-6) */
    bw_put(w, 0, 1);
    bw_put(w, 0, 1);                         /* sample representative flag */
    bw_put(w, (uint64_t)p->P, 4);
    bw_put(w, p->reduced ? 1 : 0, 1);
    bw_put(w, 0, 1);                         /* weight exponent offset flag */
    bw_put(w, p->column ? 2 : 0, 2);         /* wide local sums */
    bw_put(w, (uint64_t)(p->R % 64), 6);
    bw_put(w, (uint64_t)(p->omega - 4), 4);
    bw_put(w, (uint64_t)(p->t_inc_log2 - 4), 4);
    bw_put(w, (uint64_t)(p->nu_min + 6), 4);
    bw_put(w, (uint64_t)(p->nu_max + 6), 4);
    bw_put(w, 0, 1); bw_put(w, 0, 1); bw_put(w, 0, 1); bw_put(w, 0, 5);
    /* quantization subpart (5.3.3.4) */
    if (lossy(p)) {
        if (!p->bsq) bw_put(w, 0, 8);        /* error limit update period: not periodic */
        if (p->abs_limit >= 0) put_limit(w, p->abs_limit);
        if (p->rel_limit >= 0) put_limit(w, p->rel_limit);
    }
    /* entropy coder metadata, sample-adaptive (table 5-13) */
    bw_put(w, (uint64_t)(p->u_max % 32), 5);
    bw_put(w, (uint64_t)(p->gamma_star - 4), 3);
    bw_put(w, (uint64_t)(p->gamma0 % 8), 3);
    bw_put(w, (uint64_t)p->K, 4);
    bw_put(w, 0, 1);
}

static int get_limit(bit_reader *r, int *limit, char *err, size_t errlen)
{
    br_get(r, 1);
    if (br_get(r, 1)) return set_err(err, errlen, "band-dependent error limits are not implemented in C"), -1;
    br_get(r, 2);
    int depth = (int)br_get(r, 4);
    if (depth == 0) depth = 16;
    *limit = (int)br_get(r, depth);
    br_align(r);
    return 0;
}

static int unpack_header(bit_reader *r, ccsds_params *p, int *nx, int *ny, int *nz, char *err, size_t errlen)
{
    ccsds_params_default(p);
    p->user_data = (int)br_get(r, 8);
    *nx = (int)br_get(r, 16); if (!*nx) *nx = 65536;
    *ny = (int)br_get(r, 16); if (!*ny) *ny = 65536;
    *nz = (int)br_get(r, 16); if (!*nz) *nz = 65536;
    p->is_signed = (int)br_get(r, 1);
    br_get(r, 1);
    if (br_get(r, 1)) return set_err(err, errlen, "dynamic range > 16 is not implemented"), -1;
    p->D = (int)br_get(r, 4); if (!p->D) p->D = 16;
    p->bsq = (int)br_get(r, 1);
    p->M = (int)br_get(r, 16);
    br_get(r, 2);
    p->out_word = (int)br_get(r, 3); if (!p->out_word) p->out_word = 8;
    if (br_get(r, 2)) return set_err(err, errlen, "hybrid / block-adaptive entropy coders are not implemented"), -1;
    br_get(r, 1);
    int fid = (int)br_get(r, 2);
    br_get(r, 2);
    if (br_get(r, 4)) return set_err(err, errlen, "supplementary information tables are not implemented"), -1;
    br_get(r, 1);
    if (br_get(r, 1)) return set_err(err, errlen, "sample representative parameters are not implemented"), -1;
    p->P = (int)br_get(r, 4);
    p->reduced = (int)br_get(r, 1);
    if (br_get(r, 1)) return set_err(err, errlen, "weight exponent offsets are not implemented"), -1;
    int ls = (int)br_get(r, 2);
    if (ls & 1) return set_err(err, errlen, "narrow local sums are not implemented"), -1;
    p->column = (ls & 2) ? 1 : 0;
    p->R = (int)br_get(r, 6); if (!p->R) p->R = 64;
    p->omega = (int)br_get(r, 4) + 4;
    p->t_inc_log2 = (int)br_get(r, 4) + 4;
    p->nu_min = (int)br_get(r, 4) - 6;
    p->nu_max = (int)br_get(r, 4) - 6;
    br_get(r, 1);
    if (br_get(r, 1) | br_get(r, 1)) return set_err(err, errlen, "custom weight initialization is not implemented"), -1;
    br_get(r, 5);
    if (fid) {
        if (!p->bsq) {
            br_get(r, 1);
            if (br_get(r, 1)) return set_err(err, errlen, "periodic error limit updating is not implemented"), -1;
            br_get(r, 2); br_get(r, 4);
        }
        if ((fid & 1) && get_limit(r, &p->abs_limit, err, errlen)) return -1;
        if ((fid & 2) && get_limit(r, &p->rel_limit, err, errlen)) return -1;
    }
    p->u_max = (int)br_get(r, 5); if (!p->u_max) p->u_max = 32;
    p->gamma_star = (int)br_get(r, 3) + 4;
    p->gamma0 = (int)br_get(r, 3); if (!p->gamma0) p->gamma0 = 8;
    p->K = (int)br_get(r, 4);
    int acc_table = (int)br_get(r, 1);
    if (p->K == 15 || acc_table) return set_err(err, errlen, "accumulator initialization tables are not implemented"), -1;
    br_align(r);
    if (r->error) return set_err(err, errlen, "truncated header"), -1;
    if (p->bsq) p->M = 0;
    return ccsds_params_resolve(p, *nx, *ny, *nz, err, errlen);
}

/* ---------------------------------------------------------------------------------------
 * Predictor + quantizer state shared by encoder and decoder
 * ------------------------------------------------------------------------------------- */
typedef struct {
    ccsds_params p;
    int nx, ny, nz, rows, ncomp_max;
    int64_t smin, smax, smid;
    int32_t *rec;      /* sample representatives (= samples when lossless), rows x nx x nz */
    int32_t *dd;       /* central local differences, same layout */
    int32_t *w;        /* weights, nz x ncomp_max */
    uint32_t *gam;     /* coder counters, per band */
    uint64_t *acc;     /* coder accumulators, per band */
} core_t;

#define IDX(c, y, x, z) ((((size_t)((y) % (c)->rows) * (size_t)(c)->nx + (size_t)(x)) * (size_t)(c)->nz) + (size_t)(z))

static int core_init(core_t *c, const ccsds_params *p, int nx, int ny, int nz)
{
    memset(c, 0, sizeof *c);
    c->p = *p;
    c->nx = nx; c->ny = ny; c->nz = nz;
    c->rows = p->bsq ? ny : 2;
    c->ncomp_max = 3 + p->P;
    c->smin = p->is_signed ? -((int64_t)1 << (p->D - 1)) : 0;
    c->smax = p->is_signed ? ((int64_t)1 << (p->D - 1)) - 1 : ((int64_t)1 << p->D) - 1;
    c->smid = p->is_signed ? 0 : ((int64_t)1 << (p->D - 1));
    size_t n = (size_t)c->rows * nx * nz;
    c->rec = calloc(n, sizeof *c->rec);
    c->dd = calloc(n, sizeof *c->dd);
    c->w = calloc((size_t)nz * c->ncomp_max, sizeof *c->w);
    c->gam = calloc((size_t)nz, sizeof *c->gam);
    c->acc = calloc((size_t)nz, sizeof *c->acc);
    return (c->rec && c->dd && c->w && c->gam && c->acc) ? 0 : -1;
}

static void core_free(core_t *c)
{
    free(c->rec); free(c->dd); free(c->w); free(c->gam); free(c->acc);
    memset(c, 0, sizeof *c);
}

/* initial_weights (4.6.3.2, eq. 26/27) and init_stats (eq. 40-42), at t = 0 of band z */
static void init_band(core_t *c, int z)
{
    const ccsds_params *p = &c->p;
    int32_t *w = c->w + (size_t)z * c->ncomp_max;
    int pz = z < p->P ? z : p->P;
    int j = 0;
    if (!p->reduced) { w[0] = w[1] = w[2] = 0; j = 3; }
    int64_t wi = ((int64_t)7 << p->omega) >> 3;
    for (int i = 0; i < pz; i++) {
        w[j++] = (int32_t)wi;
        wi >>= 3;
    }
    uint32_t g = 1u << p->gamma0;
    c->gam[z] = g;
    c->acc[z] = ((((uint64_t)3 << (p->K + 6)) - 49) * g) >> 7;
}

static int64_t mod_star(int64_t x, int r)
{
    if (r >= 64) return x;
    uint64_t m = UINT64_C(1) << r, half = m >> 1;
    uint64_t v = ((uint64_t)x + half) & (m - 1);
    return (int64_t)v - (int64_t)half;
}

/* scaled_prediction, t > 0 branch of eq. 29 */
static int64_t scaled_prediction(const core_t *c, int64_t dhat, int64_t sigma)
{
    const ccsds_params *p = &c->p;
    int64_t v = mod_star(dhat + (sigma - 4 * c->smid) * ((int64_t)1 << p->omega), p->R);
    int64_t st = fshr(v, p->omega + 1) + 2 * c->smid + 1;
    return iclip(st, 2 * c->smin, 2 * c->smax + 1);
}

/* map_index (B-2 eq. 54-56) */
static int64_t map_index(int64_t q, int64_t st, int64_t lo, int64_t hi)
{
    int64_t theta = imin(lo, hi), aq = iabs(q);
    if (aq > theta) return aq + theta;
    int64_t signed_q = (st & 1) ? -q : q;
    if (0 <= signed_q && signed_q <= theta) return 2 * aq;
    return 2 * aq - 1;
}

static int64_t unmap_index(int64_t mapped, int64_t st, int64_t lo, int64_t hi)
{
    int64_t theta = imin(lo, hi);
    if (mapped > 2 * theta) {
        int64_t aq = mapped - theta;
        return lo <= hi ? aq : -aq;
    }
    int64_t sgn = (st & 1) ? -1 : 1;
    if (mapped % 2 == 0) return sgn * (mapped / 2);
    return -sgn * ((mapped + 1) / 2);
}

/* max_error (eq. 41-45), band-independent limits */
static int64_t max_error(const ccsds_params *p, int64_t shat)
{
    if (p->abs_limit < 0 && p->rel_limit < 0) return 0;
    if (p->rel_limit < 0) return p->abs_limit;
    int64_t rr = ((int64_t)p->rel_limit * iabs(shat)) >> p->D;
    return p->abs_limit < 0 ? rr : imin(p->abs_limit, rr);
}

/* quantize (eq. 43), step 2m+1 */
static int64_t quantize(int64_t delta, int64_t m)
{
    if (m == 0 || delta == 0) return delta;
    int64_t q = (iabs(delta) + m) / (2 * m + 1);
    return delta > 0 ? q : -q;
}

/* weight_update (eq. 33-34) */
static void weight_update(const core_t *c, int32_t *w, const int64_t *u, int n, int64_t e, int64_t t)
{
    const ccsds_params *p = &c->p;
    int64_t rho = iclip(p->nu_min + fshr(t - c->nx, p->t_inc_log2), p->nu_min, p->nu_max) + p->D - p->omega;
    int64_t sg = e >= 0 ? 1 : -1;
    int64_t lo = -((int64_t)1 << (p->omega + 2));
    int64_t hi = ((int64_t)1 << (p->omega + 2)) - 1;
    if (rho >= 0) {
        int64_t half = (int64_t)1 << rho;
        int sh = (int)rho + 1;
        for (int i = 0; i < n; i++)
            w[i] = (int32_t)iclip(w[i] + fshr(sg * u[i] + half, sh), lo, hi);
    } else {
        int64_t mul = sg * ((int64_t)1 << (-rho));
        for (int i = 0; i < n; i++)
            w[i] = (int32_t)iclip(w[i] + fshr(u[i] * mul + 1, 1), lo, hi);
    }
}

/* Predict / quantize / reconstruct one sample.
 * encode = 1: *s is the input sample, *mapped receives the mapped quantizer index.
 * encode = 0: *mapped is the decoded index, *s receives the sample representative.
 * Returns 0, or -1 if a decoded lossless sample falls out of range (corrupt stream). */
static int core_sample(core_t *c, int y, int x, int z, int encode, int64_t *s, int64_t *mapped)
{
    const ccsds_params *p = &c->p;
    const int nx = c->nx;
    const int64_t t = (int64_t)y * nx + x;
    const int pz = z < p->P ? z : p->P;
    const size_t i0 = IDX(c, y, x, z);

    if (t == 0) {
        int64_t st = (p->P > 0 && z > 0) ? 2 * (int64_t)c->rec[IDX(c, 0, 0, z - 1)] : 2 * c->smid;
        int64_t shat = fshr(st, 1);
        int64_t lo = shat - c->smin, hi = c->smax - shat;
        if (encode) {
            *mapped = map_index(*s - shat, st, lo, hi);
        } else {
            *s = shat + unmap_index(*mapped, st, lo, hi);
            if (*s < c->smin || *s > c->smax) return -1;
        }
        c->rec[i0] = (int32_t)*s;
        c->dd[i0] = 0;
        init_band(c, z);
        return 0;
    }

#define REC(yy, xx) ((int64_t)c->rec[IDX(c, (yy), (xx), z)])
    int64_t sigma;
    if (p->west_only)
        sigma = x > 0 ? 4 * REC(y, x - 1) : 4 * REC(y - 1, x);
    else if (p->column)
        sigma = y > 0 ? 4 * REC(y - 1, x) : 4 * REC(y, x - 1);
    else if (y == 0)
        sigma = 4 * REC(0, x - 1);
    else if (x == 0)
        sigma = 2 * (REC(y - 1, 0) + REC(y - 1, 1));
    else if (x == nx - 1)
        sigma = REC(y, x - 1) + REC(y - 1, x - 1) + 2 * REC(y - 1, x);
    else
        sigma = REC(y, x - 1) + REC(y - 1, x - 1) + REC(y - 1, x) + REC(y - 1, x + 1);

    int64_t u[MAX_COMP];
    int n = 0;
    if (!p->reduced) {
        if (y == 0) {
            u[0] = u[1] = u[2] = 0;
        } else {
            int64_t up = REC(y - 1, x);
            int64_t left = x > 0 ? REC(y, x - 1) : up;
            int64_t upleft = x > 0 ? REC(y - 1, x - 1) : up;
            u[0] = 4 * up - sigma;
            u[1] = 4 * left - sigma;
            u[2] = 4 * upleft - sigma;
        }
        n = 3;
    }
#undef REC
    for (int i = 1; i <= pz; i++) u[n++] = c->dd[IDX(c, y, x, z - i)];

    int32_t *w = c->w + (size_t)z * c->ncomp_max;
    int64_t dhat = 0;
    for (int i = 0; i < n; i++) dhat += (int64_t)w[i] * u[i];

    int64_t st = scaled_prediction(c, dhat, sigma);
    int64_t shat = fshr(st, 1);
    int64_t m = max_error(p, shat);
    int64_t step = 2 * m + 1;
    int64_t lo = (shat - c->smin + m) / step, hi = (c->smax - shat + m) / step;
    int64_t q;
    if (encode) {
        q = quantize(*s - shat, m);
        *mapped = map_index(q, st, lo, hi);
    } else {
        q = unmap_index(*mapped, st, lo, hi);
        if (m == 0 && (shat + q < c->smin || shat + q > c->smax)) return -1;
    }
    int64_t sp = iclip(shat + q * step, c->smin, c->smax);   /* bin_center */
    if (!encode) *s = sp;
    c->rec[i0] = (int32_t)sp;
    c->dd[i0] = (int32_t)(4 * sp - sigma);
    if (n) weight_update(c, w, u, n, 2 * sp - st, t);
    return 0;
}

/* code_parameter (5.4.3.2.3.3) */
static int code_parameter(const core_t *c, int z)
{
    uint64_t gam = c->gam[z], acc = c->acc[z];
    uint64_t thr = acc + ((49 * gam) >> 7);
    int kmax = c->p.D - 2;
    if (2 * gam > thr || kmax < 1) return 0;
    int k = 1;
    while (k < kmax && (gam << (k + 1)) <= thr) k++;
    return k;
}

/* update_stats (eq. 43/44) */
static void update_stats(core_t *c, int z, uint64_t mapped)
{
    if (c->gam[z] < (1u << c->p.gamma_star) - 1) {
        c->gam[z] += 1;
        c->acc[z] += mapped;
    } else {
        c->gam[z] = (c->gam[z] + 1) >> 1;
        c->acc[z] = (c->acc[z] + mapped + 1) >> 1;
    }
}

/* ---------------------------------------------------------------------------------------
 * Encoder
 * ------------------------------------------------------------------------------------- */
struct ccsds_enc {
    core_t c;
    bit_writer bw;
    int y;          /* next line (BI) */
    int finished;
};

ccsds_enc *ccsds_enc_create(const ccsds_params *p, int nx, int ny, int nz, ccsds_write_fn fn, void *user)
{
    ccsds_enc *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    if (core_init(&e->c, p, nx, ny, nz)) {
        core_free(&e->c);
        free(e);
        return NULL;
    }
    e->bw.fn = fn;
    e->bw.user = user;
    pack_header(&e->bw, &e->c.p, nx, ny, nz);
    return e;
}

static int encode_sample(ccsds_enc *e, int y, int x, int z, int32_t sv)
{
    core_t *c = &e->c;
    if (sv < c->smin || sv > c->smax) return -1;
    int64_t s = sv, mapped;
    core_sample(c, y, x, z, 1, &s, &mapped);
    if (y == 0 && x == 0) {
        bw_put(&e->bw, (uint64_t)mapped, c->p.D);          /* first sample of a band: uncoded */
        return 0;
    }
    int k = code_parameter(c, z);
    uint64_t um = (uint64_t)mapped, uq = um >> k;
    if (uq < (uint64_t)c->p.u_max)
        bw_put(&e->bw, (UINT64_C(1) << k) | (um & ((UINT64_C(1) << k) - 1)), (int)uq + 1 + k);
    else
        bw_put(&e->bw, um, c->p.u_max + c->p.D);
    update_stats(c, z, um);
    return 0;
}

int ccsds_enc_line(ccsds_enc *e, const int32_t *line)
{
    core_t *c = &e->c;
    if (c->p.bsq || e->y >= c->ny) return -1;
    int y = e->y++;
    int M = c->p.M;
    for (int i0 = 0; i0 < c->nz; i0 += M) {
        int i1 = i0 + M < c->nz ? i0 + M : c->nz;
        for (int x = 0; x < c->nx; x++)
            for (int z = i0; z < i1; z++)
                if (encode_sample(e, y, x, z, line[(size_t)x * c->nz + z])) return -1;
    }
    return 0;
}

int ccsds_enc_bsq(ccsds_enc *e, const int32_t *cube)
{
    core_t *c = &e->c;
    if (!c->p.bsq) return -1;
    for (int z = 0; z < c->nz; z++)
        for (int y = 0; y < c->ny; y++)
            for (int x = 0; x < c->nx; x++)
                if (encode_sample(e, y, x, z, cube[((size_t)y * c->nx + x) * c->nz + z])) return -1;
    return 0;
}

uint64_t ccsds_enc_finish(ccsds_enc *e)
{
    if (!e->finished) {
        bw_align(&e->bw);                                   /* body padded to a byte */
        while (e->bw.total % (uint64_t)e->c.p.out_word) bw_byte(&e->bw, 0);   /* fill to word */
        bw_flush(&e->bw);
        e->finished = 1;
    }
    return e->bw.total;
}

void ccsds_enc_destroy(ccsds_enc *e)
{
    if (!e) return;
    core_free(&e->c);
    free(e);
}

/* ---------------------------------------------------------------------------------------
 * Decoder (whole stream)
 * ------------------------------------------------------------------------------------- */
static int decode_sample(core_t *c, bit_reader *r, int y, int x, int z, int32_t *out)
{
    int64_t mapped, s;
    if (y == 0 && x == 0) {
        mapped = (int64_t)br_get(r, c->p.D);
    } else {
        int k = code_parameter(c, z);
        int q = 0;
        while (q < c->p.u_max && br_get(r, 1) == 0 && !r->error) q++;
        if (q < c->p.u_max)
            mapped = (int64_t)(((uint64_t)q << k) | br_get(r, k));
        else
            mapped = (int64_t)br_get(r, c->p.D);
        update_stats(c, z, (uint64_t)mapped);
    }
    if (r->error) return -1;
    if (core_sample(c, y, x, z, 0, &s, &mapped)) return -1;
    out[((size_t)y * c->nx + x) * c->nz + z] = (int32_t)s;
    return 0;
}

int ccsds_decode(const uint8_t *data, size_t len, ccsds_params *p, int *nx, int *ny, int *nz,
                 int32_t **cube, int west_only, char *err, size_t errlen)
{
    bit_reader r = {data, (uint64_t)len * 8, 0, 0};
    *cube = NULL;
    if (unpack_header(&r, p, nx, ny, nz, err, errlen)) return -1;
    if (west_only) p->west_only = 1;
    core_t c;
    if (core_init(&c, p, *nx, *ny, *nz)) {
        core_free(&c);
        return set_err(err, errlen, "out of memory"), -1;
    }
    int32_t *out = malloc((size_t)*nx * *ny * *nz * sizeof *out);
    if (!out) {
        core_free(&c);
        return set_err(err, errlen, "out of memory"), -1;
    }
    int bad = 0;
    if (p->bsq) {
        for (int z = 0; z < *nz && !bad; z++)
            for (int y = 0; y < *ny && !bad; y++)
                for (int x = 0; x < *nx && !bad; x++)
                    bad = decode_sample(&c, &r, y, x, z, out);
    } else {
        for (int y = 0; y < *ny && !bad; y++)
            for (int i0 = 0; i0 < *nz && !bad; i0 += p->M) {
                int i1 = i0 + p->M < *nz ? i0 + p->M : *nz;
                for (int x = 0; x < *nx && !bad; x++)
                    for (int z = i0; z < i1 && !bad; z++)
                        bad = decode_sample(&c, &r, y, x, z, out);
            }
    }
    core_free(&c);
    if (bad) {
        free(out);
        return set_err(err, errlen, r.error ? "compressed stream is truncated" : "corrupt stream: sample out of range"), -1;
    }
    *cube = out;
    return 0;
}
