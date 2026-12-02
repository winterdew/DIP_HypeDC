# Project choices and results (running log for the report)

Last updated 2026-12-02. Each section says what was decided or measured, why, and where the data is.

Contents:
1. Datasets
2. First measurements on HYPSO-1 (golden model)
3. Implementations and the verification chain
4. Hardware: ESP32-S3, SD card, USB, Wi-Fi
5. Test plan on the ESP32-S3
6. The custom compressor (HSC): design and laptop results
7. ESP32-S3 firmware and measurement method
8. ESP32-S3 speed, one core
9. ESP32-S3 speed, two cores, and the real-time run
10. Current codec choice
11. Final evaluation: plan and results
12. Open items

---

## 1. Datasets (decided 2026-12-02)

### Main test data: HYPSO-1, 5 raw captures

Source: *HYPSO-1 Sea-Land-Cloud-Labeled Dataset*, NTNU SmallSat Lab (Justo et al., "An Open Hyperspectral Dataset with Sea-Land-Cloud Ground-Truth from the HYPSO-1 Satellite", WHISPERS 2023, arXiv:2308.13679).
Download: DataverseNO, DOI 10.18710/ZR0MVS (`https://dataverse.no/api/access/datafile/<id>`). Local copies: `dataset/hypso1/`.

| Capture (file `<name>-l1a.nc`) | Dataverse file id | Scene type | Why it is in the set |
|---|---|---|---|
| doha_2022-09-12T06-38-31Z | 276032 | desert + sea | bright, hard to compress |
| palliserIslands_2022-10-22T19-19-15Z | 275875 | open ocean + islands | ocean scene |
| erie_2022-09-21T15-52-04Z | 275814 | lake + land | output rate changes strongly within one capture (dark lake to bright land) |
| santarem_2022-09-24T13-52-04Z | 275842 | Amazon river + forest | vegetation |
| finnmark_2022-09-25T08-35-15Z | 275930 | Arctic coast | cold / high-latitude scene |

All five are from the labelled subset (pixel-level sea / land / cloud masks, `-slc-labels.bin`), so compressed bits can also be reported per class.

Why HYPSO-1:
- It is the real CubeSat sensor our real-time target is based on (684 x 120 per frame, up to ~22 fps in orbit), and it already flies a CCSDS-123 compressor on an FPGA.
- The L1a files hold the **raw integer counts**, which is exactly what an on-board compressor sees (not calibrated radiance).

Why 5 captures and not more or fewer:
- Compressed size depends strongly on the scene: lossless output ranged from ~3 to ~8 bits/sample between and within captures. One capture would be misleading.
- Doha and Palliser behaved almost identically (7.6 bits/sample), so adding more captures of the same kind adds little. Five captures covering different scene types is enough; three (Doha, Erie, Santarem) would be the minimum.
- The full dataset (179 raw captures, ~17 GB) is not needed for the report.

Data format notes (needed by every tool that reads the files):
- NetCDF4/HDF5; the raw cube is the dataset `products/dn`, shape (956 lines, 684 pixels, 120 bands), `uint16`. Read with `h5py`.
- Values reach ~36,855, more than 12 bits; this looks like 9 binned 12-bit readings summed on board. Use dynamic range **D = 16**.
- Our compressor input is (X, Y, B) = (684 pixels, 956 lines, 120 bands): transpose axes (1, 0, 2).
- One capture = 78.5 M samples = 157 MB uncompressed.
- Real-time rate at 22 fps: 684 x 120 x 22 = **1.81 M samples/s** = 3.61 MB/s = 28.9 Mbit/s of raw input.

### Small test data: AVIRIS Moffett Field crop

- File: `dataset/moffett/moffett_96.npy` (copied from `prev/data/`), 96 x 96 x 224, real AVIRIS Moffett Field crop, int16 (signed).
- Used for fast development checks and byte-exact comparisons (golden model vs C vs ESP32).
- Moffett Field is also a classic lossless-compression test scene. Earlier golden-model sweep on a 256 x 256 x 224 crop: `results/moffett/sweep_moffett256.csv` (lossless 4.42 bits/sample, ratio 3.62).

### Not used, and why

- **AVIRIS Indian Pines** (named in the proposal): a classification benchmark. The common public version has water-absorption bands removed and is processed, so it is not raw sensor data and compares poorly with compression literature.
- **CCSDS MHDC test corpus** (AVIRIS Yellowstone, Hyperion, AIRS, IASI, ...): the usual benchmark in CCSDS-123 papers (tabulated in Blanes et al. 2019, Remote Sensing 11:1390). A working download location could not be confirmed (historically JPL / CCSDS working-group pages). Optional for literature comparison if it can be obtained.

### Files on the SD card (for the ESP32 runs)

`D:\hsi\{doha,palliser,erie,santarem,finnmark,moffett}.bip` + `INDEX.TXT`: raw uint16 little-endian, BIP order (line, pixel, band). On the ESP: `/sd/hsi/DOHA.BIP` etc.

---

## 2. First measurements on HYPSO-1 (golden model, 2026-11-30)

Method: each capture split along-track into 2 s chunks (44 frames at 22 fps), each chunk compressed independently with the Python golden model (defaults: P = 3, full mode, neighbour local sums, BIP, D = 16). Output rate assumes 22 fps. Logs: `results/hypso1_golden/`.

| Capture | Lossless bits/sample | Lossless MB/s | Max error 8: bits/sample (3 chunks) | Max error 8: worst 2 s chunk |
|---|---|---|---|---|
| Doha | 7.60 | 1.72 | 3.54 | 0.87 MB/s |
| Palliser Islands | 7.64 | 1.72 (worst 1.82) | 3.64 | 0.87 MB/s |
| Lake Erie | 3.78 (2.9 dark lake to 8.0 bright end) | 0.85 (worst 1.82) | 2.57 | 0.90 MB/s |
| Doha, max error 32 | | | 1.89 | 0.47 MB/s |

Max-error-8 numbers cover 3 of 21 chunks per capture (start, middle, end); full-capture numbers are in section 6.

---

## 3. Implementations and the verification chain (decided 2026-12-02)

| Implementation | Where | Role |
|---|---|---|
| CCSDS-123 golden model, Python | `ccsds/python/` | correctness reference (26 tests pass) |
| CCSDS-123, C | `ccsds/c/` | fast laptop reference, **never modified** |
| CCSDS-123 "slim", C for the ESP32 | `embedded/ccsds/main/ccsds_slim.c` | same output, MCU memory layout |
| HSC (custom), C, laptop | `custom_coder/` (v1), `custom_coder/experiments/hsc_v2/` (`hsc2.exe`, reference for all ESP HSC runs), `hsc_v3/` (tier-2 options) | design experiments |
| HSC for the ESP32 | `embedded/custom_coder/main/hsc_esp.c` | same output as `hsc2.exe` |

Rule: experiments are made on copies (`custom_coder/experiments/`), never in `ccsds/`.

- The Python golden model stays the correctness reference: it was checked byte-for-byte against two independent Java implementations (emporda for lossless; Daniel-BG's B-2 code for near-lossless).
- The C port produces byte-identical output: 105/105 synthetic cases (every parameter and edge shape, plus random combinations) and all real cases (Moffett + 16-frame chunks of all 5 HYPSO-1 captures, lossless and max error 2/4/8/16/32). Logs: `results/c_vs_python/`.
- Because the bytes are identical, numbers from the C version are the golden model's numbers. C is ~120x faster on the laptop (full Doha capture: 5.1 s vs ~10.5 min), so all full-capture runs use C; Python is only used for spot checks.
- The slim ESP32 CCSDS encoder is checked on the laptop against `ccsds123.exe` run on each 32-line segment (`embedded/ccsds/host_test/check_slim.py`): 48/48 for the first port; 624/624 for the two-pass and dual-core versions (12 parameter sets incl. lossy, relative error, P = 0/1/15, reduced and column modes, split points 1..nz, signed Moffett).
- The ESP32 HSC encoder is checked against `hsc2.exe`: 480/480 (`embedded/custom_coder/host_test/check_hsc.py`), dual-core 200/200 (`check_dual.py`).
- On the board, every run is checked by CRC32 of each 64 KB block of output against the laptop reference (section 7).
- **Chain for the report:** Python (= 2 independent Java implementations) = C on the laptop = C on the ESP32-S3.
- Limitation of the C ports: band-dependent error limits are not implemented (not needed for our settings).

---

## 4. Hardware: ESP32-S3, SD card, USB, Wi-Fi

Board: ESP32-S3 (2 cores, 240 MHz, 512 KB internal SRAM, 8 MB octal PSRAM, 16 MB flash), ESP-IDF v6.1.1. Real time at 22 fps = 1.81 M samples/s = **133 CPU cycles per sample** on one core.

**Memory.** CCSDS-123 needs the previous image line: 684 x 120 x 16 bit = 164 KB (slim encoder state 173 KB). The Wi-Fi stack takes 75-99 KB of internal SRAM; with it running, 204-230 KB were left, and a 168 KB line buffer fit only with the default (small, slower) Wi-Fi buffers, leaving 62 KB. So CCSDS + Wi-Fi is tight. This is the main motivation for a line-free custom compressor (state ~7 KB, section 6).

**SD card (input).** The available reader is a bare SPI-pinout breakout with pull-ups only (no DAT1-3). It is driven in SDMMC **1-bit** mode at 40 MHz (CS/DAT3 = GPIO10 held high, CMD = 11, CLK = 12, DAT0 = 13). Measured raw reads: 4.73 MB/s (64 KB chunks), more than the 3.61 MB/s HYPSO-1 needs at 22 fps; 20 MHz gives only 2.42 MB/s. In the benchmark the reader task costs ~17-20 cycles per sample of CPU time. The card's FAT32 volume sits in an extended partition, which FatFs cannot mount, so the firmware has its own disk driver with a sector offset. The S3's SD controller cannot DMA into PSRAM; the read chunk size had to be raised to 64 sectors.

**USB (output, measured 2026-11-30).** Native USB with TinyUSB CDC and a 4 KB endpoint: 1.03 MB/s (8.2 Mbit/s), ~0% CPU; USB-Serial-JTAG 0.75 MB/s (and system prints get mixed into the stream); UART ~0.5 MB/s. Lossless output of bright scenes at 22 fps (~1.7-1.8 MB/s) does **not** fit USB; max error 8 (~0.9 MB/s worst chunk) fits. A combined stress test (SD in at 22 fps + USB out at full speed + a compute kernel on the other core) showed no slow-down of the kernel and no missed SD deadlines.

**Wi-Fi (measured 2026-11-17, iperf).** ESP-hosted access point, laptop joined directly: TCP to the ESP 29.3 Mbit/s, TCP from the ESP 38.8 Mbit/s. Through the laptop's own Mobile Hotspot: unusable (1.6 Mbit/s out with stalls). Since input now comes from the SD card, Wi-Fi only has to carry the *compressed* output (A3 at 22 fps: ~14 Mbit/s lossless on bright scenes, ~7 Mbit/s at max error 8).

---

## 5. Test plan on the ESP32-S3 (decided 2026-12-02)

1. **Static test, CCSDS-123** (and the custom codecs for comparison): read the capture from SD, compress on the ESP, verify the output by CRC32 per 64 KB block against the laptop reference instead of sending it, and record speed and memory. Not real-time streaming; not used for the demo. "It's fine if CCSDS is not real time, that's still a result."
2. **Demo, custom coder**: data read from SD, compressed in real time, output sent over **Wi-Fi via a phone hotspot** that the laptop also joins (to be built). Not the ESP's own access point: the laptop must keep its internet connection.
- **Resets every 32 lines in all tests**: limits the damage of a transmission error to one segment.
  - CCSDS-123 itself has **no** reset mechanism: predictor weights and coder statistics run on to the end of an image. We get resets by coding each 32-line segment as a separate, complete CCSDS-123 image with its own header. Each segment is still a standard stream, but the reset is a system-level choice outside the standard, and it is always a cold reset (the standard cannot carry adapted weights into the next image).
  - HSC uses its own warm resets every 32 lines (section 6).
  - The standard single-image CCSDS numbers (`results/custom_vs_ccsds/`) are kept as the "standard CCSDS" baseline; the difference to the segmented runs is the cost of the resets.

### Demo design (decided 2026-12-02; link changed from Wi-Fi to wired USB the same day)

Code: firmware `embedded/demo` (copy of the custom_coder bench + output links), web app `demo_webapp/`.

Flow:
1. The ESP32 is connected to the laptop by **native USB** (TinyUSB CDC, the compressed stream) and by the UART port (CH343: commands, status text; also used for flashing). The web app is served **by the laptop**, not the ESP, and talks to the board over the serial ports.
2. The user picks:
   - a HYPSO-1 capture (the 5 captures only, no Moffett);
   - lossless or a max error m = 2, 4, 8, 16, 32;
   - **22, 18 or 12 fps** (18 fps = HYPSO-1's design rate; 12 fps is the lossless rate, see below).
   On Run, the ESP reads the capture from SD and compresses it with **A3 only** (A3S110, two cores), sending running statistics and the compressed stream over USB. The laptop loads the same capture from disk as the reference.
3. The laptop decodes the stream as it arrives and shows two panels:
   - reference on the left, decoded image on the right, filling line by line;
   - an optional heatmap overlay of the per-pixel error.

Why wired USB (measured 2026-12-02, `results/wifi_test/`, `results/wired_test/`):
- Phone hotspot, both devices clients: 11.1 Mbit/s idle, 6.1 Mbit/s during a run (every packet crosses the air twice).
- ESP as access point, laptop internet via USB tethering:
  - 15.4 Mbit/s (40 MHz, channel 1, Wi-Fi buffers in internal RAM; in PSRAM only 4-6 Mbit/s).
  - But ESP-IDF's TCP path costs **~110 CPU cycles per byte** during a run, so lossless only reached ~13 fps and 22 fps does not fit even lossy.
- Native USB (TinyUSB, 4 KB endpoint, its task above the encoder's priority): **1.10 MB/s at ~18 cycles/byte**.
- UART as a second data link is counterproductive:
  - The ESP-IDF UART send path busy-waits, 780-1170 cycles/byte.
  - Only 0.2-0.3 MB/s, with occasional lost frames.
  - Together with USB: 0.46-0.64 MB/s, less than USB alone.
  - 5 Mbaud hung the CH343 driver.

What runs in real time over USB (all byte-exact on the laptop):
- **Lossless at 12 fps**, verified on Finnmark, the largest output: 79.63 s for a 79.67 s capture, backlog <= 1 line, send buffer <= 53 KB.
  - The limit is the USB link: Finnmark 12.9 fps, Doha 13.5, Palliser 13.7, Santarem 14.0, Erie 22.
- **Max error 8 at 22 fps**: the USB keeps up, but the encoder ends 1-3% behind (Doha 44.0 s, Finnmark 44.65 s for 43.45 s) because USB servicing takes the last CPU cycles. Tuning possible.
- **18 fps**: max error >= 4 comfortably; max error 2 at the USB limit.

Planned implementation:
- A small local Python server on the laptop serves the page.
- It reads the ESP's USB port (frames `A5 5A len seq payload`) and the UART (commands, statistics), and feeds the stream to a streaming version of the C decoder.
- It sends the browser display rows and statistics over a WebSocket, and can confirm live that the stream is byte-exact.

Display of the 120-band data (wavelengths 387.8-802.5 nm, 3.48 nm steps, from `metadata/corrections/wavelengths` in the L1a files):
- **True colour** (default): R = band 72 (640.8 nm), G = band 46 (550.2 nm), B = band 22 (465.8 nm), each averaged over ~5 neighbouring bands.
- Optional: **NIR false colour** (NIR / red / green: vegetation bright red) and **single band** (greyscale, band slider).
- Raw counts, so each channel is stretched to its 2nd-98th percentile. The stretch is computed from the reference and applied identically to both panels.
- **Error heatmap**: per pixel, the maximum absolute error over all 120 bands, scale 0..m, single-hue ramp, toggle on/off. RGB shows only 3 bands and errors <= 32 on values up to ~36,000 are invisible, so the heatmap is what shows the near-lossless error.

If a setting is faster than the link or CPU allows, no data is lost (the SD reader waits); the statistics show how far behind real time the run is.

---

## 6. The custom compressor (HSC): design and laptop results

### Design (`custom_coder/hsc.h`)

- **Line-free predictor**: `pred_z = W_z + round(sum_{i=1..3} w_{z,i} (s_{z-i} - W_{z-i}) / 2^13)`: the west pixel plus a weighted sum of the current pixel's differences in the 3 previous bands; sign-error LMS weight update with the CCSDS step schedule. No previous image line, so the state is a few pixel spectra + weights + coder statistics: ~7 KB for HYPSO-1, independent of image width (CCSDS: 164 KB).
- Near-lossless: uniform quantizer with fixed maximum error m, as CCSDS.
- Variants (same predictor):
  - **A**: adaptive Golomb-Rice per band (LOCO-I-style k).
  - **B**: A + noise-adaptive error bound m = (c x isqrt(prediction)) >> 6.
  - **C**: adaptive binary range coder.
  - **B+C**.
- **Segments and resets**: every 32 lines a new segment starts, byte-aligned, listed in a segment index at the end of the stream (4 bytes per segment), so one corrupted byte damages only its own segment (tested). *Warm reset*: the encoder writes its current weights (int16) and the Golomb k of every band at the segment start (840 bytes for 120 bands), so a segment decodes on its own but starts from adapted state instead of from scratch. *Cold reset*: start from the default state.
- Refined variants (v2):
  - **A2** = Golomb with the CCSDS k rule.
  - **C2** = range coder with "range2" binarisation (the bit length of the value is coded relative to k: 2-3 adaptive decisions per sample instead of ~9).
- Faster implementations with identical output (section 8):
  - **A3** (same output as A2).
  - **C3** (same output as C2).

### v1 vs CCSDS-123 (laptop, 5 full captures, no resets; `results/custom_vs_ccsds/`)

Mean bits/sample over the 5 captures, % vs CCSDS:

| | Lossless | Max error 8 | Equal SAM 0.02 deg | Equal PSNR 80 dB |
|---|---|---|---|---|
| CCSDS | 6.871 | 3.298 | 3.482 | 2.905 |
| CCSDS-west-only (ablation: no previous line) | +3.9% | +8.1% | | |
| A | +8.0% | +14.5% | +14.4% | +16.5% |
| B | | | +15.7% | +16.4% |
| C | +1.4% | +3.4% | +3.8% | +4.2% |
| B+C | | | +6.0% | +5.4% |

- C per capture, lossless: Doha +4.5%, Palliser +1.3%, Santarem +4.9%, Finnmark +4.5%, **Erie -17.0%** (dark lake: low-entropy residuals, where Golomb codes waste up to ~1 bit/sample and the range coder does not).
- Noise-adaptive bounds (B, B+C), and CCSDS relative bounds, need more bits than a fixed bound at equal mean SAM or PSNR. **Dropped.**
- Every lossless run decoded exactly; every bounded run stayed within its bound (170/170 + 34/34).

### v2 experiments (`results/custom_v2/`)

1. **Segment resets are nearly free.** C, vs no reset (lossless / max error 8): warm every 32 lines +0.0% / +0.0%; every 8 lines +0.2% / +0.3%; cold every 8 lines +0.5% / +1.1%; every line +1.5-2.1% / +2.8-4.2%. Chosen: **warm reset every 32 lines**.
2. **More previous bands do not recover the line-free loss.** CCSDS is flat from P = 3 to 8; C with P = 5 or 8 is 0.2% better lossless but worse near-lossless (Erie at max error 8, P = 8: +26%). **Keep P = 3.**
3. **Hybrid coder** (Golomb words as raw range-coder bits when k is large): +0.8% vs C and only ~15% faster. Dropped.
4. **range2 binarisation**: same compression as C (-0.3% lossless), much faster on the ESP (section 8). Kept as **C2**.
5. **CCSDS k rule for Golomb (A2)**: halves A's gap (lossless +8.0% -> +3.9%, max error 8 +14.5% -> +8.3%), at 1.6-2x the speed of CCSDS. Kept as **A2**.

| codec (P = 3) | lossless | max err 8 | max err 32 | laptop encoder M samples/s (lossless / 8 / 32) |
|---|---|---|---|---|
| CCSDS | 6.871 | 3.298 | 1.826 | 18.3 / 12.8 / 14.2 |
| A2 | +3.9% | +8.3% | +14.0% | 28.7 / 25.3 / 27.4 |
| C | +1.4% | +3.4% | +2.6% | 12.0 / 16.4 / 20.6 |
| C2 (range2) | +1.1% | +3.3% | +3.2% | 11.8 / 16.9 / 21.4 |

At max error 8 the range coder beats Golomb (A2) by 0.8-2.8% on bright captures and by 32% on Erie.

### Tier-2 speed options: compression cost (laptop, `results/tier2/`)

Measured but **not implemented** on the ESP (they change the bitstream). Mean bits/sample change vs the same codec, 5 captures, warm resets every 32 lines; 100/100 runs decoded correctly:

| Codec | mode | P = 2 | weights updated every 2nd pixel | Golomb k fixed per line | all three |
|---|---|---|---|---|---|
| A2 | lossless | +0.45% | +0.05% | +1.05% | +1.55% |
| A2 | max err 8 | +0.83% | +0.21% | +0.75% | +1.69% |
| C2 | lossless | +0.44% | +0.07% | +0.09% | +0.58% |
| C2 | max err 8 | +0.68% | +0.56% | +0.18% | +1.10% |

Coder state for HYPSO-1: A 4.3 KB, C 5.7 KB (6.8 KB in the ESP version); CCSDS ~164 KB line buffer.

---

## 7. ESP32-S3 firmware and measurement method

Code: `embedded/ccsds/` (CCSDS static bench) and `embedded/custom_coder/` (HSC bench), built with `embedded/idf_build.ps1` (mirrors the project to a path without spaces, builds, flashes). Runs are driven from the laptop by `embedded/tools/run_bench.py`, which also computes the laptop reference and writes CSV rows and raw logs.

- A reader task streams the capture from SD into 8 line buffers in PSRAM; the encoder works line by line.
- **Verification**: the firmware computes CRC32 of every 64 KB output block and prints the CRCs; the laptop computes the same from the reference encoder's output. Run = byte-exact when the byte count and all CRCs match. (Sending the full output over the UART would be far too slow.)
- **Paced mode**: line y "arrives" at y / 22 s, as from the sensor; it cannot be compressed earlier. Recorded: lines finished after the next line arrived ("late"), the largest number of lines waiting ("backlog"), per-line time. **Unpaced**: as fast as possible (speed measurement).
- Speed in **cycles per sample** (CPU clock cycles / samples); real time needs <= 133 at 22 fps. Dual-core runs report the "effective" figure = 240 MHz x wall time / samples.
- Also recorded: internal RAM free / minimum free, codec state, SD read rate, per-task CPU time.

---

## 8. ESP32-S3 speed, one core (first 128 lines of Doha; `results/esp32_speed_compare/`)

All runs byte-exact. Cycles per sample (lossless / max error 8):

| Codec | first port | optimised | bits/sample (lossless / max err 8) | state |
|---|---|---|---|---|
| CCSDS-123 slim | 1435 / - | 548 / 572 (later 514 / 538) | 6.94 / 2.93 | 173 KB |
| C | 728 / 540 | 514 / 384 | 7.24 / 3.15 | 6.8 KB |
| C2 | - | 451 / 382 | 7.21 / 3.15 | 6.8 KB |
| A2 | 417 / 421 | 284 / 293 | 7.22 / 3.22 | 6.8 KB |
| **C3** (= C2 output) | | **430 / 320** | same as C2 | |
| **A3** (= A2 output) | | **231 / 201** | same as A2 | |
| CCSDS two-pass (`ccsds2`) | | **472 / 510** | same as CCSDS | |

What helped (each change re-verified byte-exact):
- 32-bit arithmetic where the values provably fit. For CCSDS the standard reduces the weighted sum mod 2^32 (R = 32), so 32-bit wrap-around arithmetic is exact.
- No 64-bit divisions, k by count-leading-zeros, 32-bit bit writer.
- Code specialised per coder, unrolled 3-band predictor.
- **Two passes per pixel** (A3/C3, CCSDS two-pass):
  - Pass 1 = prediction, quantizer, weights for all bands.
  - Pass 2 = entropy coding.
  - Each loop then fits the 16-register window without stack spills.
- A word-based bit writer kept in registers. For CCSDS this alone cut entropy coding from ~190 to ~85 cycles/sample.

What did not help: `-O3 -funroll-loops` (16% slower), code in IRAM on one core (no gain), copying input lines from PSRAM to internal RAM first (no net gain: the encoders are compute-bound).

Single core, nothing is real time: best is A3 at 1.04 / 1.20 M samples/s (58% / 66% of 22 fps).

---

## 9. ESP32-S3 speed, two cores, and the real-time run (`results/esp32_dual/`)

Method: pass 1 and pass 2 share no state, so they can run on different cores, linked by a 64-pixel ring in internal RAM.
- **Pass pipeline**: core 1 = pass 1 for all bands, core 0 = pass 2 + SD reader.
- **Band split**: core 1 = pass 1 for bands 0..k-1; core 0 = pass 1 for bands k..nz-1 + pass 2 + SD reader.
  - Band k depends on the bands below it only through 3 values of the same pixel, which travel with the pixel in the ring.
  - Each core keeps its own weights.
  - k is chosen to balance the two cores.
- Code placement: core 0's loop in IRAM, core 1's in flash. With both in IRAM it was slower: the cores compete for the shared instruction cache.
- **Output unchanged** (byte-exact on the board; 200/200 and 624/624 on the laptop with real threads).

Best results, first 128 lines of Doha, effective cycles/sample (real time = 133):

| Codec | 1 core | 2 cores (variant) | speed-up | real time at 22 fps? |
|---|---|---|---|---|
| A3 lossless | 229 | **131.9** (A3S110) | 1.74x | **yes** |
| A3 max error 8 | 201 | **125.2** (A3S100; SD-limited) | 1.61x | **yes** |
| C3 lossless | 433 | 315 (C3S120R) | 1.37x | no (42%) |
| C3 max error 8 | 321 | 211 (C3S120R) | 1.52x | no (63%) |
| CCSDS lossless | 514 | 263 (ccsdsS80) | 1.96x | no (50%) |
| CCSDS max error 8 | 538 | 281 (ccsdsS78) | 1.92x | no (47%) |

- A3: the pass pipeline alone gives 146 (pass 1 is the bottleneck); the band split balances at k = 110.
- C3: its range coder is serial and costs ~300 cycles/sample by itself. The best is all of pass 1 + the SD reader on core 1 (`C3S120R`). Splitting the range coder would change the bitstream.
- CCSDS: balances at k = 80. This is the static test-1 result; CCSDS does not need to be real time.

**Real-time run: A3S110 paced at 22 fps on all 5 full captures** (956 lines each, lossless and max error 8, `results/esp32_dual/realtime_full.csv`):
- All 10 runs byte-exact. Each finishes 43.45 s after the start, when the last line arrives.
- Core 1 work: 127-131 cycles/sample lossless, ~118.5 at max error 8.
- At most 2 lines waiting (of 8 buffers), so no input is lost and latency stays below ~3 line periods.
- Bits/sample, lossless / max error 8:

| Capture | lossless | max error 8 |
|---|---|---|
| Doha | 7.934 | 3.887 |
| Palliser Islands | 7.823 | 3.789 |
| Erie | 4.013 | 2.349 |
| Santarem | 7.641 | 3.601 |
| Finnmark | 8.309 | 4.247 |

---

## 10. Current codec choice

- **Demo codec: A3** (output = A2), split over two cores at k = 110. It is the only codec that keeps up with 22 fps on the ESP32-S3, with ~7 KB of codec state, leaving room for Wi-Fi. Cost: +3.9% bits lossless, +8.3% at max error 8 vs CCSDS (whole-capture laptop numbers).
- **C3** (output = C2) compresses better (+1.1% / +3.3% vs CCSDS, and much better than A2 on dark scenes such as Erie), but reaches only 39-60% of real time on the ESP over full captures (up to 72% on dark Erie). It stays in the comparison.
- **CCSDS-123** is the baseline: static test on the ESP (~2x faster with two cores, about half of real time).
- Not pursued: B / B+C (noise-adaptive bounds), hybrid coder, tier-2 options (bitstream changes; costs measured above).

---

## 11. Final evaluation: plan and results

Common settings:
- 5 HYPSO-1 captures + the Moffett crop.
- Lossless and max error m = 2, 4, 8, 16, 32.
- P = 3, segments of 32 lines (CCSDS cold, HSC warm).

0. **Pre-check (laptop, ~5 min)**: dual-core code byte-exact at m = 2, 4, 16, 32 (so far tested lossless and 8 for A3/C3).
1. **Laptop compression and quality (~25 min, runs alongside the board)**:
   - Runs: CCSDS segmented, A3 (= A2), C3 (= C2), each 6 datasets x 6 settings = 108 runs, all decoded and checked.
   - Metrics: bits/sample, compression ratio, output Mbit/s at 22 fps, max error / bound check, PSNR (mean, min), SAM (mean, max).
   - The old whole-capture CCSDS numbers (`results/custom_vs_ccsds/`) are reused as the no-reset baseline, which gives the cost of 32-line resets.
2. **ESP, CCSDS firmware, static (~55 min)**:
   - ccsdsS80 unpaced, 5 captures x 6 settings = 30 runs.
   - Moffett: a short sweep for its 224-band split point, then 6 settings.
   - Metrics: byte-exact, bits/sample, cycles/sample, M samples/s, % of real time, max / 99th-percentile line time, SD rate, internal RAM.
3. **ESP, custom_coder firmware (~45 min)**:
   - **A3S110 paced at 22 fps**, 5 x 6 = 30 runs: the main real-time result (late lines, backlog, worst line time).
   - C3S120R unpaced, 5 captures x {lossless, 8} = 10 runs.
   - Moffett: A2 and C2 single core x 6 settings. Moffett is signed, and the A3/C3 fast code assumes unsigned 16-bit; the output is the same.
4. **Reused, not re-run**: single-core and dual-core speeds on 128 lines of Doha (sections 8-9). The single-core ESP CCSDS baseline is quoted from these: cycles/sample barely changes along a capture.

Report tables:
- bits/sample and ratio per codec and setting (mean, per capture, Moffett);
- rate-distortion curves (bits/sample vs PSNR and SAM);
- cost of resets;
- 1 core vs 2 cores speed;
- real-time results;
- ESP memory use.

Results are in `results/final_laptop/`, `results/final_esp/`, tables in `results/final_summary.md`
(`custom_coder/experiments/summarize_final.py`), figures in `results/final_figures/` (`plot_final.py`).

### Results (run 2026-12-02)

**Verification.**
- Laptop: 108/108 runs decoded correctly (lossless exact, every near-lossless run within its bound).
- ESP: **88/88 board runs byte-exact** (36 CCSDS, 30 A3 paced, 10 C3, 12 Moffett A2/C2).

**Compression, mean bits/sample over the 5 HYPSO-1 captures** (32-line segments; % vs CCSDS):

| setting | CCSDS | A3 | C3 |
|---|---|---|---|
| lossless | 6.900 | 7.144 (+3.5%) | 6.952 (+0.7%) |
| max err 2 | 4.848 | 5.097 (+5.1%) | 4.931 (+1.7%) |
| max err 4 | 4.108 | 4.358 (+6.1%) | 4.192 (+2.1%) |
| max err 8 | 3.324 | 3.575 (+7.6%) | 3.409 (+2.6%) |
| max err 16 | 2.545 | 2.790 (+9.6%) | 2.604 (+2.3%) |
| max err 32 | 1.848 | 2.085 (+12.9%) | 1.886 (+2.1%) |

- Per capture:
  - C3 is 17-26% *better* than CCSDS on Erie (dark lake) and 6-13% better on Moffett.
  - On the bright captures CCSDS leads C3 by 4-10% and A3 by 4-13%.
  - A3's gap grows with the error limit.
- Quality:
  - A3 and C3 reconstruct identically (same predictor and quantizer).
  - Mean PSNR is 0.15-0.35 dB below CCSDS at the same max error, e.g. 82.55 vs 82.90 dB at max error 8.
  - Mean SAM is almost equal: 0.0231 vs 0.0227 degrees at max error 8.
- Cost of 32-line segments for CCSDS (vs one image per capture): +0.4% lossless to +1.2% at max error 32 on HYPSO-1; about +2% on the small Moffett crop.
- Output at 22 fps:
  - Lossless: 12.5-12.9 Mbit/s mean, up to 15.0 Mbit/s on the brightest capture.
  - Max error 8: 6.0-6.5 Mbit/s mean.

**ESP32-S3, CCSDS-123 static test** (ccsdsS80, Moffett ccsdsS150, unpaced):
- Speed:
  - Lossless: 260-264 cycles/sample = 0.91 M samples/s = 50% of 22 fps.
  - Max error 2-32: 285-288 cycles/sample = 0.84 M samples/s = 46%.
  - Moffett: 260 / 288-290.
- One core: 514 / 538 (128-line measurement).
- Internal RAM left: 92.6 KB.

**ESP32-S3, A3S110 paced at 22 fps** (30 runs = 5 captures x 6 settings): **real time in every run**.
- Every capture is finished 43.45 s after the start, i.e. as the last line arrives.
- Core 1 work:
  - Lossless: 128-132 cycles/sample (budget 133).
  - Max error 2-32: 117-119.
- Worst line on core 1: 45.3 ms lossless, 40-43 ms lossy (line period 45.45 ms).
- Late lines (finished after the next line arrived):
  - Lossless: 155-170 on the bright captures, 25 on Erie.
  - Lossy: 10-18 per capture.
- Backlog never above 2 lines (8 buffers), so no input is lost.
- Internal RAM left: 219.7 KB. That is enough for the Wi-Fi stack (75-99 KB).

**ESP32-S3, C3S120R** (unpaced, full captures):
- Lossless: 324-341 cycles/sample on the bright captures (39-41% of 22 fps), 224 on Erie (59%).
- Max error 8: 220-238 (56-60%), 184 on Erie (72%).
- Slower than the 315 / 211 measured on the first 128 lines of Doha: the range coder's cost depends on the content.

**ESP32-S3, Moffett, one core** (signed data, so the A2/C2 code):
- A2: 281-296 cycles/sample.
- C2: 352-412 cycles/sample.

---

## 12. Open items

- Demo firmware: A3S110 + Wi-Fi via the phone hotspot. First measure the hotspot's throughput with iperf and check that it lets two clients talk to each other (client isolation).
- Report per-class (sea / land / cloud) bit rates using the label masks (optional).
- Literature comparison on the CCSDS MHDC corpus, if it can be obtained (optional).
