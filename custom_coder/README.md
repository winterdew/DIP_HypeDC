# Custom compressor experiments (HSC, line-free)

Candidate designs for the project's own compressor, compared against the CCSDS-123 C reference in `../ccsds/c` (which is not modified).

## Files

| File | What |
|---|---|
| `hsc.c`, `hsc.h` | The line-free compressor: encoder (streaming, one image line at a time, BIP) and decoder. Design in the header comment of `hsc.h`. |
| `main.c`, `npy_io.h`, `Makefile` | Command-line tool `hsc.exe` (`compress` / `decompress`, `.npy` in and out). |
| `experiments/ccsds_west_only/` | **Experiment copy** of the CCSDS C code with a non-standard `--west-only` option (local sum = 4 x west neighbour, reduced mode). Isolates the cost of dropping the previous line. Not a reference. |
| `experiments/run_comparison.py` | Runs every codec and setting on `.npy` cubes, decodes, checks error bounds, writes a CSV with bits/sample, ratio, max error, PSNR (mean/min over bands), SAM (mean/max). |

## Variants

All share the predictor; they differ only in the entropy coder and the error bound:

| Variant | Command | Entropy coder | Error bound |
|---|---|---|---|
| A | `hsc compress in.npy out.hsc --coder golomb [--abs-err m]` | adaptive Golomb-Rice per band | fixed m (or lossless) |
| B | `--coder golomb --noise c` | Golomb-Rice | noise-adaptive m = (c x isqrt(prediction)) >> 6 |
| C | `--coder range [--abs-err m]` | adaptive binary range coder | fixed m (or lossless) |
| B+C | `--coder range --noise c` | range coder | noise-adaptive |

Predictor (all variants): `pred_z = W_z + round(sum_i w_{z,i} (s_{z-i} - W_{z-i}) / 2^13)`, P = 3 previous bands, W = west pixel (first pixel of the previous line at x = 0), sign-error LMS weights with the CCSDS step schedule. State: a few pixel spectra + weights + coder statistics, about 8 KB for HYPSO-1 (120 bands) with int32, independent of image width (CCSDS needs a full previous line, ~164 KB as int16 for HYPSO-1).

## Build and run

```
mingw32-make CC=gcc                      (in custom_coder/ and in experiments/ccsds_west_only/)
python experiments/run_comparison.py cube.npy [...] --out results.csv [--jobs 3]
```

Results: `../results/custom_vs_ccsds/`.
