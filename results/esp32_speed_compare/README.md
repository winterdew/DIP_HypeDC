# ESP32-S3 single-core encoder speed (2026-12-02)

Board: ESP32-S3 (240 MHz, one core for the encoder), input from SD card (1-bit SDMMC, FAT32) into PSRAM.
Data: first 128 lines of HYPSO-1 Doha (684 x 128 x 120 = 10.5 M samples), warm/segment resets every 32 lines.
Every run is byte-exact: CRC32 of every 64 KB output block equals the laptop reference
(ccsds123.exe per 32-line segment for CCSDS; hsc2.exe --reset 32 --warm 1 for C / C2 / A2).
Real-time target for HYPSO-1 at 22 fps: 1.81 M samples/s = 133 cycles/sample on one core.

## Cycles per sample (lower is better)

| Codec | first port | after optimisation | lossless M samples/s | bits/sample (lossless / +-8) | state |
|---|---|---|---|---|---|
| CCSDS-123 (slim) | 1435 / - | **548 / 572** | 0.44 | 6.94 / 2.93 | 173 KB |
| C (range coder) | 728 / 540 | **514 / 384** | 0.47 | 7.24 / 3.15 | 6.8 KB |
| C2 (range coder, length relative to k) | - | **451 / 382** | 0.53 | 7.21 / 3.15 | 6.8 KB |
| A2 (Golomb, CCSDS k rule) | 417 / 421 | **284 / 293** | 0.85 | 7.22 / 3.22 | 6.8 KB |

(lossless / max error 8)

### Tier 1 (same bitstreams, faster implementation): A3 = A2, C3 = C2

| Codec | cycles/sample lossless | max err 8 | M samples/s lossless / max err 8 |
|---|---|---|---|
| A2 | 284 | 293 | 0.85 / 0.82 |
| **A3** | **231** | **201** | **1.04 / 1.20** |
| C2 | 450 | 382 | 0.53 / 0.63 |
| **C3** | **430** | **320** | **0.56 / 0.75** |

A3/C3: two passes per pixel (prediction/quantizer/weights for all bands, then entropy coding) so each
loop fits the 16-register window without stack spills; word-based Golomb writer; code specialised for
D = 16 unsigned, omega = 13, P = 3 (other settings fall back to the A2/C2 code). Verified byte-identical to
hsc2.exe (480/480 laptop cases) and on the board (CRC of every block).

## What helped / what did not

Helped (all verified byte-exact against the laptop references after every change):
- 32-bit arithmetic where values provably fit; for CCSDS the weighted sum is reduced mod 2^32 by the
  standard (R = 32), so 32-bit wrap-around arithmetic is exact.
- No 64-bit divisions (lossless fast path), Golomb k / CCSDS k by count-leading-zeros, 32-bit bit writer.
- HSC: line loop specialised per coder, state in locals, unrolled 3-band predictor and weight update for
  bands 4..120, 32-bit weighted sum when all band differences are < 2^14 (64-bit fallback otherwise).
- C2: bit length coded relative to k (2-3 adaptive decisions per sample instead of ~9).

Did not help:
- `-O3 -funroll-loops` for the encoder: ~16% slower than -O2.
- Encoder code in IRAM (IRAM_ATTR): no gain.
- Copying each input line from PSRAM to internal RAM first: encoder 284 -> 279 cycles but the copy costs
  9 cycles/sample, i.e. no net gain; the encoders are compute-bound, not PSRAM-bound.

Files: `speed*.csv` (one row per run), `*.log` (raw board output: SUM, per-line cycles, CRCs).
