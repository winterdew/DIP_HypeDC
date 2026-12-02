/*
 * HSC v3 (EXPERIMENT): HSC v2 plus two speed-oriented format options (tier 2):
 *   update_every n : weights are updated only on pixels with x % n == 0 (1 = every pixel, as v2)
 *   k_line         : Golomb k per band fixed for a whole line, from the previous line's mean
 *                    (k_rule applied to N = pixels per line, A = sum of mapped values); 0 = per sample
 * With update_every = 1 and k_line = 0 the body is identical to v2 (header is "HSC3", 36 bytes).
 *
 * HSC v2 (EXPERIMENT copy of ../../hsc.h): line-free hyperspectral compressor with extra options.
 *
 * Same predictor and quantizer as v1.  New options:
 *   reset_lines / reset_warm : split the stream into independent segments of N lines.  At every
 *       segment start the entropy coder is flushed and restarted, the west neighbour of x = 0 is
 *       dropped, and the adaptive state is reset:
 *         cold (reset_warm = 0): weights, Golomb statistics and range-coder probabilities go back
 *                                to their initial values (weight step schedule restarts too);
 *         warm (reset_warm = 1): the current weights (int16) and each band's Golomb k (1 byte)
 *                                are written into the stream, so the decoder starts the segment
 *                                with trained weights; coder probabilities restart.
 *   k_rule      : Golomb parameter rule, 0 = LOCO-I (smallest k with N 2^k >= A, v1),
 *                 1 = CCSDS-123 (largest k with N 2^(k+1) <= A + 49N/128).
 *   coder       : HSC_GOLOMB, HSC_RANGE (v1 binarisation: bit length in unary from 1),
 *                 HSC_HYBRID (Golomb codeword sent as raw range-coder bits when k >= hybrid_k,
 *                 adaptive range coding when k < hybrid_k),
 *                 HSC_RANGE2 (bit length coded relative to the expected length k+1:
 *                 one up/down decision, then unary steps away from k+1).
 * With all options at their defaults the output is identical to v1 except the header ("HSC2").
 */
#ifndef HSC_H
#define HSC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { HSC_GOLOMB = 0, HSC_RANGE = 1, HSC_HYBRID = 2, HSC_RANGE2 = 3 };

typedef struct {
    int D;
    int is_signed;
    int P;
    int omega;
    int nu_min, nu_max, t_inc_log2;
    int u_max;
    int coder;
    int abs_limit;    /* fixed max error; -1 = not used */
    int noise_c;      /* noise-adaptive max error; -1 = not used */
    int reset_lines;  /* 0 = never; else lines per independent segment */
    int reset_warm;   /* 0 = cold reset, 1 = warm start (weights + k in the stream) */
    int k_rule;       /* 0 = LOCO-I, 1 = CCSDS */
    int hybrid_k;     /* HSC_HYBRID: Golomb when k >= hybrid_k */
    int update_every; /* v3: update weights every n-th pixel of a line (1 = always) */
    int k_line;       /* v3: 1 = Golomb k fixed per band per line */
} hsc_params;

void hsc_params_default(hsc_params *p);
int hsc_params_check(const hsc_params *p, char *err, size_t errlen);

typedef void (*hsc_write_fn)(void *user, const uint8_t *data, size_t n);
typedef struct hsc_enc hsc_enc;

hsc_enc *hsc_enc_create(const hsc_params *p, int nx, int ny, int nz, hsc_write_fn fn, void *user);
int hsc_enc_line(hsc_enc *e, const int32_t *line);
uint64_t hsc_enc_finish(hsc_enc *e);
void hsc_enc_destroy(hsc_enc *e);
size_t hsc_state_bytes(const hsc_params *p, int nz);

int hsc_decode(const uint8_t *data, size_t len, hsc_params *p, int *nx, int *ny, int *nz,
               int32_t **cube, int *damaged, char *err, size_t errlen);   /* damaged: segments that failed to decode */

#ifdef __cplusplus
}
#endif
#endif
