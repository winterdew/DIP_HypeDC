# Dual-core compression on the ESP32-S3 (2026-12-02)

Board: ESP32-S3 at 240 MHz, input read from SD (SDMMC 1-bit, 40 MHz) into PSRAM by a reader task. Output is
verified by CRC32 of every 64 KB block against the laptop reference (A3*: `hsc2.exe --coder golomb --k-rule ccsds
--reset 32 --warm 1`; C3*: `hsc2.exe --coder range2 --reset 32 --warm 1`; CCSDS: `ccsds123.exe` on each 32-line
segment). **Every run below is byte-exact.** Laptop checks with real threads: A3S/C3S 200/200
(`custom_coder/host_test/check_dual.py`); CCSDS two-pass and split 624/624 (12 parameter sets incl. lossy,
P = 0/1/15, reduced and column modes, split points 1..nz, signed Moffett; `ccsds/host_test/check_slim.py --impls ...`).

"Effective cycles/sample" = 240 MHz x wall time / samples, i.e. throughput with both cores and the SD reader
running. Real-time target (HYPSO-1, 684 x 120 at 22 fps) = 1.81 M samples/s = **133 cycles/sample**.

## How the work is split

Every codec is restructured into two passes per pixel: pass 1 = prediction, quantizer, mapping, weight update;
pass 2 = entropy coding (the only user of the coding statistics and the bit writer). The passes share no state,
so they can run on different cores, linked by a 64-pixel ring in internal RAM.

- **Pass pipeline** (`A3D1`, `ccsdsS120`): core 1 = pass 1 for all bands, core 0 = pass 2 + SD reader.
  Limited by pass 1.
- **Band split** (`A3S<k>`, `C3S<k>`, `ccsdsS<k>`): core 1 = pass 1 for bands 0..k-1; core 0 = pass 1 for bands
  k..nz-1 + pass 2 + SD reader. Band k depends on the bands below it only through 3 values of the same pixel
  (P = 3 previous-band differences), which travel in the ring with the pixel; each core keeps its own weights
  and state for its bands. k balances the two cores. Suffix `R` puts the SD reader on core 1 instead.
- Code placement: core 0's function in IRAM, core 1's in flash (both in IRAM was slower: the two cores share
  the instruction cache / flash bus).

## Results, first 128 lines of Doha (unpaced)

| Codec | 1 core | best dual-core | speed-up | M samples/s | real time? |
|---|---|---|---|---|---|
| A3 lossless | 229 | **131.9** (A3S110) | 1.74x | 1.82 | **yes** |
| A3 max error 8 | 201 | **125.2** (A3S100) | 1.61x | 1.92 | **yes** (SD-limited) |
| C3 lossless | 433 | 315.2 (C3S120R) | 1.37x | 0.76 | no (42% of 22 fps) |
| C3 max error 8 | 321 | 211.0 (C3S120R) | 1.52x | 1.14 | no (63%) |
| CCSDS lossless | 514 | 262.8 (ccsdsS80) | 1.96x | 0.91 | no (50%) |
| CCSDS max error 8 | 538 | 280.8 (ccsdsS78) | 1.92x | 0.85 | no (47%) |

Notes per codec:

- **A3**: the pass pipeline A3D1 gives 146 (pass 1 is the bottleneck); the band split balances at k = 110
  (sweep 100..115: 139.8, 135.4, 132.9, 132.1, **131.9**, 133.1, 134.1, 137.4).
- **C3**: pass 2 (adaptive binary range coder) alone costs ~300 cycles/sample on core 0. Pass 1 is only ~150
  cycles, so the split helps at most by moving all of pass 1 to core 1 (k = 120), then the SD reader too (R):
  C3S40/60/80/100/120 lossless = 422/399/377/355/332, C3S110R/C3S120R = 327/315. The range coder is serial,
  so pass 2 cannot be split without changing the bitstream (e.g. two independent streams for two band halves).
- **CCSDS**: two passes per pixel on one core (`ccsds2`) is already faster than the original loop (472 vs 514
  lossless, 510 vs 538 max error 8), mainly because the new pass 2 keeps the bit writer in registers (word
  writer). Before that change core 0 needed ~190 cycles/sample for pass 2 and the best split was 364; after it
  pass 2 costs ~85 and the split balances at k = 80 (sweep lossless S70/S77/S80/S83/S90 = 291/271/**263**/268/289;
  max error 8 S74/S78/S80/S82/S86 = 284/**281**/287/294/307). The pass pipeline ccsdsS120 = 378.

## Real-time run: A3S110, full captures, paced at 22 fps

All 5 HYPSO-1 captures (956 lines each), line y released at y / 22 s, as from the sensor
(`realtime_full.csv`). Every run is byte-exact and finishes 43.45 s after the start, exactly when the
last line arrives.

| Capture | lossless bps | max error 8 bps | core 1 work, lossless / abs 8 (cycles/sample) | max backlog |
|---|---|---|---|---|
| Doha | 7.934 | 3.887 | 130.8 / 118.7 | 2 lines |
| Palliser Islands | 7.823 | 3.789 | 130.8 / 118.6 | 1 |
| Erie | 4.013 | 2.349 | 127.3 / 118.2 | 1 |
| Santarem | 7.641 | 3.601 | 130.8 / 118.5 | 1 |
| Finnmark | 8.309 | 4.247 | 131.1 / 118.9 | 2 |

"Max backlog" = lines that had arrived but were not yet fully coded when a line finished. It never exceeds 2
of the 8 input buffers, so no input is lost and the latency stays below ~3 line periods (~140 ms). Some lines
finish after the next line arrives ("late_lines" in the CSV: 68-317 lossless, 12-19 max error 8), because
core 0 completes a line a little after core 1. The worst single line on core 1 takes 45.9 ms, against a
45.45 ms line period.

## Files

- `split_aflash_ny128.csv`, `split*_ny128.csv`, `dual_ny128.csv`, `iram_ny128.csv`: A3 sweeps (the final
  placement is `split_aflash`).
- `c3split_ny128.csv`: C3 sweeps. `ccsds_split_ny128.csv`: CCSDS (the first 6 rows are before the pass 2 word
  writer).
- `realtime_full.csv`, `realtime_full_run.log`: paced full-capture runs.
- `*.log`: raw board output of each run.
- In CSVs written before 2026-12-02 evening, `consumer_work_cps` is wrong for runs longer than 17.9 s (32-bit
  cycle counter wrap; fixed in both firmwares since). Effective cycles/sample and all other columns are unaffected.
