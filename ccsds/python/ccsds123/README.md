# CCSDS 123 hyperspectral compression — CPU and GPU encoders, lossless + near-lossless

Implemented from the standards themselves:
* **CCSDS 123.0-B-1** (May 2012) — predictor (section 4) and sample-adaptive entropy coder (section 5), lossless.
* **CCSDS 123.0-B-2** (Feb. 2019) — the **near-lossless quantizer** (4.8), sample representatives (4.9, with φ = ψ = 0),
  mapped quantizer index (4.11), and the B-2 header with the quantization subpart (5.3).

Input: `.npy` integer array of shape **(X, Y, B)** (X = width, Y = height, B = bands); signed or unsigned, D = 2..16.

```
python -m ccsds123 compress   cube.npy cube.c123 [--backend cpu|gpu] [--abs-err m] [--rel-err r] [-P 3] [--mode full|reduced]
                              [--local-sum neighbor|column] [--order BI|BSQ] [-M n] [-D bits] ...
python -m ccsds123 decompress cube.c123 cube_out.npy
python -m ccsds123 info       cube.c123
python -m ccsds123.sweep      cube.npy --abs 1 2 4 8 16 [--rel 16 64] [--crop X Y] [--csv out.csv]
```
Python: `from ccsds123 import compress, decompress, Params`; `compress(arr, Params(abs_limit=4))`;
`compress(..., return_recon=True)` also returns what the decoder will output; GPU: `from ccsds123 import gpu; gpu.compress(arr, Params(...))`
(needs `pip install cupy-cuda12x`). Metrics (max error, PSNR per band, Spectral Angle): `ccsds123.metrics`.

## Near-lossless
`Params(abs_limit=m)` bounds the error of every sample by `m` (|s − ŝ'| ≤ m); an int is band-independent, a sequence gives one limit per band.
`Params(rel_limit=r)` bounds it by `m = floor(r·|prediction| / 2^D)` (so bright samples may deviate more); with both, the smaller `m` applies.
The quantizer step is `2m + 1` and prediction runs on the reconstructed values, so errors never accumulate. The first sample of every band is
always coded losslessly (standard, eq. 43). The decoder returns the sample representatives (bin centres), which satisfy the bound.
`abs_limit=0` gives a lossless stream whose body is identical to the plain lossless stream.

## Files
| file | content |
|---|---|
| `common.py` | parameters + validation, B-2 header (identical to the B-1 header for lossless), local sums/differences, quantizer, residual mapping, weight update, Golomb code selection |
| `cpu.py` | single-threaded encoder and decoder (lossless path vectorised; near-lossless path sample by sample) |
| `kernels.py`, `gpu.py` | CUDA kernels and CuPy host code |
| `metrics.py`, `sweep.py` | PSNR / SAM / max error; rate-distortion sweeps |

## How the GPU path is parallelised
* **Lossless:** all samples are known, so bands are independent → local sums vectorised over the cube, one CUDA thread per band for the sequential weight/entropy recurrences, prefix sum for codeword offsets, one thread per sample for bit packing (`atomicOr`).
* **Near-lossless:** band z at pixel t needs the reconstruction of bands z−1…z−P at pixel t and of its own earlier pixels. The grid (z, t) is processed as a **wavefront along k = z + t**: one kernel launch per step, thread z handles pixel t = k − z (launch boundaries are the barriers). Then entropy coding + packing as above.
* Parallelism is bounded by the number of bands (the adaptive weights and coder statistics of one band are an inherent recurrence over pixels). Expect a speed-up on many-band cubes and big images, not on tiny ones.

## Supported / not supported
Supported: sample-adaptive entropy coder, wide local sums (neighbor/column), full/reduced prediction, BSQ and BI/BIP/BIL order, absolute and/or relative limits (band-independent or band-dependent), 19-byte-or-longer standard header.
Not supported (decoder rejects such streams): hybrid and block-adaptive entropy coders, narrow local sums, sample-representative parameters (φ, ψ, Θ), weight-exponent offsets, custom weight / accumulator tables, periodic error-limit updating, supplementary tables, D > 16. For N_X = 1 near-lossless uses reduced mode + column sums as B-2 4.3.1 requires.

## Tests
`python -m unittest ccsds123_tests.test_ccsds123 -v` (from the project folder, 26 tests, ~2 s):
round trips over many parameter combinations; an independent, slow, literal transcription of the standard (exact fractions, high-resolution prediction eq. 37) that must give identical mapped indices and reconstruction for lossless and near-lossless; error-bound checks; and the GPU kernels, compiled as C++ with g++ and run thread by thread (`ccsds123_tests/fake_cupy.py`) so the bytes must equal the CPU encoder's. That checks the kernel logic and host orchestration, **not** nvrtc compilation or real GPU execution.

## Independent cross-checks (need Java; not part of the unit tests)
* `ccsds123_tests/cross_check_emporda.py` — lossless streams, byte for byte, against **emporda** (gici-uab/emporda, B-1): 19/19 identical, plus emporda decodes our file back to the original.
* `ccsds123_tests/cross_check_java_b2.py` — **near-lossless** bodies against the Java implementation of B-1/B-2 by Daniel-BG (github.com/Daniel-BG/CCSDS123): 30/30 synthetic cases and 6/6 real-AVIRIS cases identical (absolute, relative and combined limits, several P / modes / local sums / Omega / nu / gamma / D).
  That code has two defects, found by reading it, that must be worked around: its t = 0 prediction uses `diffBlock` instead of the sample block (patch `Compressor.java` line 306 to pass `block`), and `modR()` computes `1 << r` with a 32-bit shift, so only R = 64 works (the script uses R = 64 on both sides). Without these workarounds it does not even agree with emporda for lossless data, so the unpatched code is not a usable reference.

## GPU
`ccsds123_tests/gpu_selftest.py` checks that the CUDA kernels compile (nvrtc) and that `gpu.compress` gives exactly the bytes of `cpu.compress`.
**Run on real hardware on 2026-11-04** (IIIT-H Ada cluster, NVIDIA GeForce GTX 1080 Ti, compute capability 6.1, CuPy 14.2.0, CUDA runtime 12.9):
`PASS: 53 identical, 0 failing, of 53 cases` (lossless and near-lossless, signed and unsigned, BSQ / BI orders), and byte-identical streams on a
real 96x96x224 AVIRIS crop. Timings on that crop (CPU = the pure-Python reference encoder, so the ratio below is vs. a slow reference, not vs. optimised C):
lossless CPU 19.8 s vs GPU 0.04 s, near-lossless (abs=4) CPU 27.9 s vs GPU 0.09 s. Not yet tested: larger images, other GPU models.
