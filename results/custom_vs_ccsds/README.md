# Custom line-free compressor (A, B, C, B+C) vs CCSDS-123 (2026-12-02)

Produced by `custom_coder/experiments/run_comparison.py` and `summarize.py` on the laptop (C code, gcc -O2).

| File | Contents |
|---|---|
| `hypso1.csv` | 5 full HYPSO-1 captures x 34 codec settings: bits/sample, ratio (vs 16 bits), max error, PSNR mean/min over bands (peak 2^16-1), SAM mean/max, error bound check, encoder speed (runs shared the CPU, 3 in parallel) |
| `hypso1_summary.md` | Summary tables (lossless, fixed max error, bits/sample at equal SAM and equal PSNR); generated with `--sam 0.01 0.015 0.02 0.025 --psnr 88 84 80 76` |
| `hypso1_run.log` | Per-run log |
| `moffett_96.csv` | Same 34 settings on the Moffett 96x96x224 crop |
| `doha_encoder_speed.txt` | Encoder speed, one run at a time, full Doha capture, 2 repetitions |

Every lossless run decoded back exactly; every fixed-bound run stayed within its bound (170/170 + 34/34).

## Codecs

- **CCSDS**: reference C implementation (byte-identical to the Python golden model), P = 3, full mode, neighbour local sums.
- **CCSDS-west-only**: experiment copy, local sum = 4 x west neighbour, reduced mode. Isolates the cost of dropping the previous line.
- **A**: line-free predictor (west pixel + 3 previous bands, sign-LMS) + LOCO-I-style Golomb-Rice coder.
- **B**: A + noise-adaptive error bound m = (c x isqrt(prediction)) >> 6.
- **C**: line-free predictor + adaptive binary range coder.
- **B+C**: C + noise-adaptive bound.

## Main numbers (mean over the 5 HYPSO-1 captures; % vs CCSDS)

| | Lossless | Max error 8 | Equal SAM 0.02 deg | Equal PSNR 80 dB |
|---|---|---|---|---|
| CCSDS | 6.871 b/s | 3.298 b/s | 3.482 b/s | 2.905 b/s |
| CCSDS-west-only | +3.9% | +8.1% | | |
| A | +8.0% | +14.5% | +14.4% | +16.5% |
| B | | | +15.7% | +16.4% |
| C | +1.4% | +3.4% | +3.8% | +4.2% |
| B+C | | | +6.0% | +5.4% |

- C per capture, lossless: Doha +4.5%, Palliser +1.3%, Santarem +4.9%, Finnmark +4.5%, **Erie -17.0%** (dark lake: low-entropy residuals, where Golomb codes waste up to ~1 bit/sample and the range coder does not).
- Noise-adaptive bounds (B, B+C) and CCSDS relative bounds both need more bits than a fixed bound at equal mean SAM or PSNR.

Encoder speed, Doha, one at a time (M samples/s): CCSDS 18.4 lossless / 12.8 max error 8; A 29 / 24.5; C 12.0 / 17.4; B 25.6; B+C 18.2.

Coder state for HYPSO-1 (120 bands, int32): A 4.3 KB, C 5.7 KB, B and B+C +16 KB noise table. CCSDS needs a previous line: ~164 KB at 16 bits per sample (the desktop C code keeps 2 lines of samples and differences as int32, ~1.3 MB).
