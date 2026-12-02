/*
 * CCSDS 123.0-B-1 (lossless) + CCSDS 123.0-B-2 near-lossless quantizer, in portable C99.
 *
 * C port of the Python golden model in ../python/ccsds123.  Every function mirrors one in
 * common.py / cpu.py, and the output must be byte-identical to ccsds123.cpu.compress
 * (checked by tests/compare_with_python.py).
 *
 * Supported: sample-adaptive entropy coder, full / reduced prediction, wide neighbour- or
 * column-oriented local sums, BI (any sub-frame depth M, M = NZ is BIP) and BSQ order,
 * band-independent absolute and/or relative error limits, D = 2..16, signed / unsigned.
 * Not supported (same as the Python model, plus band-dependent error limits): hybrid and
 * block-adaptive coders, narrow local sums, phi/psi/Theta, weight exponent offsets,
 * custom weight or accumulator tables, periodic error limit updating, D > 16.
 *
 * Encoder memory for BI order: 2 image lines of reconstructed samples and 2 lines of
 * central local differences (int32 each) + per-band weights and coder statistics.
 */
#ifndef CCSDS123_H
#define CCSDS123_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int D;            /* dynamic range, 2..16 */
    int is_signed;    /* 0 / 1 */
    int P;            /* number of previous bands, 0..15 (default 3) */
    int reduced;      /* 0 = full prediction mode, 1 = reduced */
    int column;       /* 0 = wide neighbour-oriented local sums, 1 = wide column-oriented */
    int R;            /* register size; 0 = derive max(32, D + omega + 2) */
    int omega;        /* weight resolution, 4..19 (default 13) */
    int nu_min;       /* -6..9 (default -1) */
    int nu_max;       /* (default 3) */
    int t_inc_log2;   /* 4..11 (default 6) */
    int gamma0;       /* initial count exponent 1..8 (default 1) */
    int gamma_star;   /* rescaling counter size (default 6) */
    int K;            /* accumulator init constant; -1 = derive min(3, D - 2) */
    int u_max;        /* unary length limit 8..32 (default 18) */
    int bsq;          /* 0 = BI order, 1 = BSQ */
    int M;            /* BI sub-frame depth; 0 = NZ (BIP) */
    int out_word;     /* output word size in bytes, 1..8 */
    int user_data;    /* header user byte */
    int abs_limit;    /* near-lossless absolute error limit; -1 = not used */
    int rel_limit;    /* near-lossless relative error limit; -1 = not used */
    int west_only;    /* NON-STANDARD experiment: local sum = 4 x west neighbour (north at x = 0),
                         forces reduced mode; not recorded in the header, the decoder must be told */
} ccsds_params;

/* Defaults identical to the Python Params(); D and is_signed are left at 0 / -1 and must be set. */
void ccsds_params_default(ccsds_params *p);

/* Fill derived values and validate (mirrors Params.resolve).  Returns 0, or -1 with a message. */
int ccsds_params_resolve(ccsds_params *p, int nx, int ny, int nz, char *err, size_t errlen);

/* Output sink for the compressed stream. */
typedef void (*ccsds_write_fn)(void *user, const uint8_t *data, size_t n);

typedef struct ccsds_enc ccsds_enc;

/* p must be resolved.  Writes the header immediately.  Returns NULL on allocation failure. */
ccsds_enc *ccsds_enc_create(const ccsds_params *p, int nx, int ny, int nz,
                            ccsds_write_fn fn, void *user);
/* BI order: encode the next image line; line[x * nz + z], x = 0..nx-1.  0 ok, -1 bad sample. */
int ccsds_enc_line(ccsds_enc *e, const int32_t *line);
/* BSQ order: encode the whole image at once; cube[(y * nx + x) * nz + z].  0 ok, -1 bad sample. */
int ccsds_enc_bsq(ccsds_enc *e, const int32_t *cube);
/* Flush, pad to a byte and to a multiple of the output word.  Returns total stream bytes. */
uint64_t ccsds_enc_finish(ccsds_enc *e);
void ccsds_enc_destroy(ccsds_enc *e);

/* Decode a whole stream.  On success returns 0 and a malloc'ed cube[(y * nx + x) * nz + z]
 * (caller frees) plus the parameters and dimensions read from the header. */
int ccsds_decode(const uint8_t *data, size_t len, ccsds_params *p, int *nx, int *ny, int *nz,
                 int32_t **cube, int west_only, char *err, size_t errlen);

#ifdef __cplusplus
}
#endif
#endif
