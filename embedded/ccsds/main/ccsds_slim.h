/*
 * Slim CCSDS-123 encoder for the ESP32-S3 (BIP order only).
 *
 * Same algorithm and parameters as ccsds/c/ccsds123.c, and byte-identical output, but with the
 * memory layout an MCU needs: one image line of reconstructed samples as uint16 (updated in place
 * while the line is coded), plus a few pixel-sized buffers.  For HYPSO-1 (684 x 120): ~164 KB line
 * + ~4 KB, versus 1.3 MB in the desktop version.
 *
 * Segments: every call to cs_begin() starts a new, independent CCSDS-123 image (own header), so a
 * capture coded as 32-line segments is a concatenation of standard streams (= cold reset).
 *
 * Input lines are uint16 BIP: line[x * nz + z]; for signed data the values are int16 bit patterns.
 */
#ifndef CCSDS_SLIM_H
#define CCSDS_SLIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int D, is_signed, P, reduced, column, R, omega, nu_min, nu_max, t_inc_log2;
    int gamma0, gamma_star, K, u_max, bsq, M, out_word, user_data, abs_limit, rel_limit;
} cs_params;   /* same fields and defaults as ccsds_params in ccsds/c/ccsds123.h */

void cs_params_default(cs_params *p);
int cs_params_resolve(cs_params *p, int nx, int ny, int nz, char *err, size_t errlen);

typedef void (*cs_write_fn)(void *user, const uint8_t *data, size_t n);
typedef struct cs_enc cs_enc;

/* Allocates all buffers once for images of width nx and nz bands with up to P_max previous bands.
 * The line buffer is allocated with CS_ALLOC_FAST (internal RAM on the ESP32). */
cs_enc *cs_create(int nx, int nz, int P_max, cs_write_fn fn, void *user);
int cs_begin(cs_enc *e, const cs_params *p, int ny);   /* p resolved for (nx, ny, nz); writes header */
int cs_line(cs_enc *e, const uint16_t *line);          /* 0 ok, -1 sample out of range */
uint64_t cs_end(cs_enc *e);                             /* pad; returns bytes of this image */
void cs_destroy(cs_enc *e);
size_t cs_state_bytes(int nx, int nz, int P);

/* Same output as cs_line, computed in two passes per pixel (pass 1: prediction, quantizer, mapping,
 * weights for all bands; pass 2: Golomb coding of the pixel). */
int cs_line2(cs_enc *e, const uint16_t *line);

/* Dual-core pipeline, same output as cs_begin / cs_line / cs_end.  Core A calls cs_split_image()
 * at every image (segment) start instead of cs_begin/cs_end, cs_split_line() per line and
 * cs_split_end() at the end; core B runs cs_split_consume() concurrently, which returns after the
 * last image is padded and flushed.  Core A does pass 1 of bands 0..k-1, core B pass 1 of bands
 * k..nz-1 and pass 2; k = nz is a plain pass pipeline.  cb(line, bytes so far) after each line. */
typedef void (*cs_line_cb)(int line, uint64_t bytes, void *user);
int cs_split_begin(cs_enc *e, int k);                   /* after cs_create, 1 <= k <= nz */
int cs_split_image(cs_enc *e, const cs_params *p, int ny);
int cs_split_line(cs_enc *e, const uint16_t *line);
void cs_split_end(cs_enc *e);
int cs_split_consume(cs_enc *e, cs_line_cb cb, void *user);
uint64_t cs_split_wait_cycles(const cs_enc *e, int consumer);   /* busy-wait cycles (ESP only) */

#ifdef __cplusplus
}
#endif
#endif
