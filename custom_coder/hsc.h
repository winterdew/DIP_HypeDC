/*
 * HSC: line-free hyperspectral streaming compressor (custom design, BIP order).
 *
 * Prediction uses only the current pixel's earlier bands and the pixel to the west
 * (for x = 0: the first pixel of the previous line), so the state is a few pixel
 * spectra + per-band weights and coder statistics, independent of the image width:
 *
 *   pred_z = W_z + round( sum_{i=1..P} w_{z,i} * (s_{z-i} - W_{z-i}) / 2^omega )
 *
 * Weights adapt by sign-error LMS with the CCSDS-123 step schedule.
 * Near-lossless: uniform quantizer of step 2m+1 on the prediction error, prediction from
 * reconstructed values, so |error| <= m for every sample, where m is either
 *   - fixed (abs_limit), or
 *   - noise-adaptive: m = (noise_c * isqrt(pred)) >> 6, following shot noise ~ sqrt(signal).
 * Entropy coder: zigzag mapping, then either
 *   - adaptive Golomb-Rice per band (LOCO-I style: running sum A and count N), or
 *   - adaptive binary range coder on an Elias-gamma style binarisation, with context
 *     classes taken from the same A/N statistic.
 *
 * Variants used in the comparison:  A = Golomb + fixed m,  B = Golomb + noise-adaptive m,
 *                                    C = range + fixed m,   B+C = range + noise-adaptive m.
 */
#ifndef HSC_H
#define HSC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { HSC_GOLOMB = 0, HSC_RANGE = 1 };

typedef struct {
    int D;            /* dynamic range 2..16 */
    int is_signed;
    int P;            /* previous bands used, 0..15 (default 3) */
    int omega;        /* weight resolution (default 13) */
    int nu_min, nu_max, t_inc_log2;   /* weight step schedule (defaults -1, 3, 6, as CCSDS) */
    int u_max;        /* Golomb unary limit before escape (default 18) */
    int coder;        /* HSC_GOLOMB or HSC_RANGE */
    int abs_limit;    /* fixed max error m; -1 = not used */
    int noise_c;      /* noise-adaptive: m = (noise_c * isqrt(pred)) >> 6; -1 = not used */
} hsc_params;

void hsc_params_default(hsc_params *p);           /* D and is_signed must still be set */
int hsc_params_check(const hsc_params *p, char *err, size_t errlen);

typedef void (*hsc_write_fn)(void *user, const uint8_t *data, size_t n);
typedef struct hsc_enc hsc_enc;

hsc_enc *hsc_enc_create(const hsc_params *p, int nx, int ny, int nz, hsc_write_fn fn, void *user);
int hsc_enc_line(hsc_enc *e, const int32_t *line);   /* line[x * nz + z]; 0 ok, -1 bad sample */
uint64_t hsc_enc_finish(hsc_enc *e);                  /* total bytes written */
void hsc_enc_destroy(hsc_enc *e);
size_t hsc_state_bytes(const hsc_params *p, int nz);  /* working memory of the coder state */

int hsc_decode(const uint8_t *data, size_t len, hsc_params *p, int *nx, int *ny, int *nz,
               int32_t **cube, char *err, size_t errlen);   /* cube[(y * nx + x) * nz + z] */

#ifdef __cplusplus
}
#endif
#endif
