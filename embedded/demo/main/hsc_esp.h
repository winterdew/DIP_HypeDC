/*
 * HSC encoder for the ESP32-S3, byte-identical to the laptop experiment
 * custom_coder/experiments/hsc_v2 (hsc2.exe) with the same options.
 *
 *   C  : coder = HSC_RANGE,  k_rule = 0 (LOCO-I)   ==  hsc2 --coder range
 *   C2 : coder = HSC_RANGE2, k_rule = 0 (LOCO-I)   ==  hsc2 --coder range2   (bit length coded relative to k)
 *   A2 : coder = HSC_GOLOMB, k_rule = 1 (CCSDS)    ==  hsc2 --coder golomb --k-rule ccsds
 *   A3 / C3 : same bitstreams as A2 / C2, faster implementation (impl3 = 1)
 * plus --reset N --warm 1 (warm segment resets) and --abs-err m (or lossless).
 *
 * State (HYPSO-1, 120 bands): ~5-6 KB, independent of image width.  Input lines: uint16 BIP.
 */
#ifndef HSC_ESP_H
#define HSC_ESP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { HSC_GOLOMB = 0, HSC_RANGE = 1, HSC_RANGE2 = 3 };   /* values as in hsc_v2 (2 = hybrid, unused) */

typedef struct {
    int D, is_signed, P, omega, nu_min, nu_max, t_inc_log2, u_max;
    int coder;        /* HSC_GOLOMB, HSC_RANGE or HSC_RANGE2 */
    int abs_limit;    /* -1 = lossless */
    int reset_lines;  /* 0 = no segments */
    int reset_warm;   /* 1 = warm start (weights + k stored at each segment start) */
    int k_rule;       /* 0 = LOCO-I, 1 = CCSDS */
    int impl3;        /* 1 = use the v3 implementation (A3 / C3): two passes per pixel, word bit writer,
                         specialised for D = 16 unsigned, omega = 13, P = 3, u_max = 18 (other settings
                         fall back to the v2 code).  Same bitstream as A2 / C2. */
} hsc_params;

void hsc_params_default(hsc_params *p);   /* P=3, omega=13, nu -1..3, t_inc 2^6, u_max 18 */

typedef void (*hsc_write_fn)(void *user, const uint8_t *data, size_t n);
typedef struct hsc_enc hsc_enc;

hsc_enc *hsc_create(const hsc_params *p, int nx, int ny, int nz, hsc_write_fn fn, void *user);
int hsc_line(hsc_enc *e, const uint16_t *line);   /* 0 ok, -1 sample out of range */
uint64_t hsc_finish(hsc_enc *e);                   /* total bytes */
void hsc_destroy(hsc_enc *e);
size_t hsc_state_bytes(const hsc_params *p, int nz);

/* Dual-core pipeline for A3 (Golomb, impl3): one task calls hsc_dual_line() for every line and then
 * hsc_dual_end() (pass 1: prediction, quantizer, weights); another task, on the other core, runs
 * hsc_dual_consume() (pass 2: entropy coding) and then hsc_finish().  Same bitstream as hsc_line(). */
typedef void (*hsc_line_cb)(int y, uint64_t bytes_so_far, void *user);   /* called when line y is coded */
int hsc_dual_supported(const hsc_enc *e);
int hsc_dual_begin(hsc_enc *e);                                  /* allocate the ring; 0 ok */
int hsc_dual_line(hsc_enc *e, const uint16_t *line);             /* producer */
void hsc_dual_end(hsc_enc *e);                                   /* producer: no more lines */
int hsc_dual_consume(hsc_enc *e, hsc_line_cb cb, void *user);    /* consumer: runs until the end */
uint64_t hsc_dual_wait_cycles(const hsc_enc *e, int consumer);   /* cycles spent waiting (ESP only) */

/* Band-split pipeline for A3: core A runs hsc_split_line() (pass 1 for bands 0..k-1), core B runs
 * hsc_split_consume() (pass 1 for bands k..nz-1 and pass 2 for all bands), then hsc_finish().
 * Each input line must stay valid until the line callback for it has been called.  Same bitstream. */
int hsc_split_begin(hsc_enc *e, int k);                          /* 3 <= k <= nz; 0 ok */
int hsc_split_line(hsc_enc *e, const uint16_t *line);            /* core A */
int hsc_split_consume(hsc_enc *e, hsc_line_cb cb, void *user);   /* core B; finish with hsc_dual_end() on A */

#ifdef __cplusplus
}
#endif
#endif
