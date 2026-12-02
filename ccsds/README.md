# CCSDS-123 reference implementations

Two implementations of the same compressor: CCSDS 123.0-B-1 (lossless) with the near-lossless quantizer of CCSDS 123.0-B-2. Both produce **byte-identical** output.

| Folder | What | Role |
|---|---|---|
| `python/` | Python golden model (`ccsds123`), tests, tools. Copied from `prev/` on 2026-12-02 (imports changed from `prev.ccsds123` to `ccsds123`). | Reference. Checked byte-for-byte against two independent Java implementations (see `python/ccsds123/README.md`). |
| `c/` | Portable C99 port (`ccsds123.c/.h`, command-line tool `main.c`). | Fast desktop runs; base for the ESP32-S3 port. |

## Python golden model

Run from `ccsds/python`:

```
python -m unittest ccsds123_tests.test_ccsds123          # 26 tests, ~3 s
python -m ccsds123 compress cube.npy out.c123 [--abs-err m] [options]
python -m ccsds123 decompress out.c123 back.npy
```

Tools (`python/tools/`):
- `nc_to_npy.py`: export frames of a HYPSO-1 L1a `.nc` capture to a `.npy` cube (X, Y, B). Needs `h5py`.
- `hypso_rate.py`: compressed output rate of a HYPSO-1 capture in 2 s chunks at 22 fps (golden model).

## C implementation

Build (MinGW on Windows; `make` elsewhere), from `ccsds/c`:

```
mingw32-make CC=gcc
ccsds123.exe compress cube.npy out.c123 [--abs-err m] [same options as Python]
ccsds123.exe decompress out.c123 back.npy
```

- Same command-line options and defaults as the Python CLI; reads and writes `.npy` directly.
- The encoder is streaming: in BI/BIP order it is fed one image line at a time (`ccsds_enc_line`) and keeps only 2 lines of state. BSQ needs the whole image (`ccsds_enc_bsq`). The output goes to a callback, so it can feed a file, a buffer or a USB queue.
- Each function mirrors one in `python/ccsds123/common.py` (names kept).
- Supports everything the Python model supports **except band-dependent error limits** (one limit per band); band-independent absolute and relative limits are supported.

### Verification against the golden model

```
python c/tests/compare_with_python.py [--real cube.npy ...]
```

Compresses every case with both implementations and requires identical bytes, then decodes the C stream with the C decoder and requires the original (lossless) or exactly the golden model's reconstruction (near-lossless). Cases: 45 fixed (every parameter at its limits, NX/NY/NZ = 1, signed, D = 2 and 16, BSQ, BI with any M, absolute / relative / combined limits), 60 random parameter combinations, and optional real cubes with 6 settings each (lossless, max error 2, 4, 8, 16, 32).

Results (2026-12-02): see `results/c_vs_python/`.
