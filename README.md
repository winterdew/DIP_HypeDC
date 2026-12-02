# HypeDC

Hyperspectral satellites produce far more data than a small satellite can send
down, so the data has to be compressed on board. The standard for this, CCSDS
123.0-B-2, is normally built on FPGAs or ASICs, and it keeps a full previous
image line as state, 164 KB for HYPSO-1. HypeDC asks what a low-cost
microcontroller can do instead. It implements CCSDS-123 as a verified
reference, then replaces it with HSC, a line-free compressor that predicts from
the west pixel and the previous three bands and needs about 7 KB of state. Both
run as streaming pipelines on an ESP32-S3 with raw HYPSO-1 captures, and
evaluation measures compression, memory, and whether the chip keeps up with the
sensor at 22 frames/s.

## Github Link: https://github.com/winterdew/DIP_HypeDC

## Results

The Golomb-Rice version of HSC runs in real time on both cores of the ESP32-S3,
at 3.5% more bits lossless and 7.6% more at a maximum error of 8 than
CCSDS-123, which reaches only about half of real time on the same chip. The
range-coder version is within 0.7% and 2.6% but is too slow for real time. All
numbers are in [`results/final_summary.md`](results/final_summary.md), and the
decisions behind the design are in [`choices.md`](choices.md).

## Data

The captures come from the
[HYPSO-1 Sea-Land-Cloud Labeled Dataset](https://doi.org/10.18710/ZR0MVS)
(DataverseNO, NTNU SmallSat Lab, DOI 10.18710/ZR0MVS), described in
[arXiv:2308.13679](https://arxiv.org/abs/2308.13679). We use five raw L1A
captures:

| Capture | Download |
| --- | --- |
| Doha | [doha_2022-09-12T06-38-31Z-l1a.nc](https://dataverse.no/api/access/datafile/276032) |
| Palliser Islands | [palliserIslands_2022-10-22T19-19-15Z-l1a.nc](https://dataverse.no/api/access/datafile/275875) |
| Erie | [erie_2022-09-21T15-52-04Z-l1a.nc](https://dataverse.no/api/access/datafile/275814) |
| Santarem | [santarem_2022-09-24T13-52-04Z-l1a.nc](https://dataverse.no/api/access/datafile/275842) |
| Finnmark | [finnmark_2022-09-25T08-35-15Z-l1a.nc](https://dataverse.no/api/access/datafile/275930) |

The raw cube is the dataset `products/dn` of each `.nc` file. Export it as a
`.npy` cube of shape (684, 956, 120) and put the five cubes (`doha.npy`,
`palliserIslands.npy`, `erie.npy`, `santarem.npy`, `finnmark.npy`) in one
folder:

```
python ccsds/python/tools/nc_to_npy.py <capture>-l1a.nc <name>.npy
```

The second dataset is a 96 x 96 x 224 crop of the AVIRIS Moffett Field scene
(signed 16-bit), `dataset/moffett/moffett_96.npy`. It is part of the final
evaluation, not only of the quick checks: `final_laptop.py` and `run_bench.py`
read it from that path by default (option `--moffett`). The `dataset/` folder
is not in the repository. The crop was carried over from the earlier
golden-model work (`prev/data/moffett_96.npy`, also not in the repository), and
its crop coordinates are not recorded, so the Moffett numbers can only be
reproduced with that file.

## Layout

```
ccsds/           CCSDS-123 in Python and in C, the verified reference
custom_coder/    HSC, the line-free compressor, its experiments (hsc_v2, hsc_v3) and the evaluation scripts
embedded/        ESP-IDF firmware and board tools:
  ccsds/           CCSDS-123 benchmark firmware
  custom_coder/    HSC benchmark firmware (all HSC variants, one and two cores)
  demo/            live demo firmware (A3 on two cores, output over native USB)
  link_tests/      Wi-Fi / USB / UART link tests (results/wifi_test, results/wired_test)
  tools/           benchmark runner, SD card export, link test tools
  idf_build.ps1    builds and flashes a firmware project
demo_webapp/     the laptop side of the live demo (server, streaming decoder, web page)
results/         the tables, the logs, and the figures of every experiment
choices.md       the decisions and measurements behind the design
```

The readmes in `ccsds/`, `custom_coder/` and `demo_webapp/` list the commands
for each step. The `custom_coder/` readme covers the first HSC version; the
reference for the board is the experiment copy `hsc2` in
`custom_coder/experiments/hsc_v2`, which adds the final coders and restarts:

```
hsc2 compress cube.npy out.hsc -D 16 --signed 0 --reset 32 --warm 1 --coder golomb --k-rule ccsds [--abs-err m]   # A (A2 / A3)
hsc2 compress cube.npy out.hsc -D 16 --signed 0 --reset 32 --warm 1 --coder range2 [--abs-err m]                 # C (C2 / C3)
hsc2 decompress out.hsc back.npy
```

## Build

The laptop code needs Python 3 with NumPy, `h5py` and `pyserial`, plus
`matplotlib` for the figures and `aiohttp` for the demo, and a C compiler (on
Windows `mingw32-make CC=gcc` replaces `make CC=gcc`). The firmware needs
ESP-IDF v6.1.1 and an ESP32-S3 board with 16 MB flash, 8 MB PSRAM and an SD card
reader. The executables are not in the repository (`*.exe` is ignored), so build
them first:

```
cd ccsds/c && make CC=gcc                                # ccsds123
cd custom_coder && make CC=gcc                           # hsc
cd custom_coder/experiments/hsc_v2 && make CC=gcc        # hsc2, the reference for the board
cd demo_webapp/decoder && make                           # hsc_stream_dec, the demo's streaming decoder
```

The firmware checks run the firmware code on the laptop. Build the two host
programs in their `host_test` folders:

```
cd embedded/custom_coder/host_test && gcc -O2 -std=c99 -pthread -o host_hsc host_main.c ../main/hsc_esp.c
cd embedded/ccsds/host_test && gcc -O2 -std=c99 -pthread -o host_slim host_main.c ../main/ccsds_slim.c
```

(On Windows the programs are `host_hsc.exe` and `host_slim.exe`.)

## Tests

```
cd ccsds/python && python -m unittest ccsds123_tests.test_ccsds123       # 26 tests
python ccsds/c/tests/compare_with_python.py                              # C against Python
python embedded/custom_coder/host_test/check_hsc.py cube.npy             # firmware code against hsc2
python embedded/custom_coder/host_test/check_dual.py cube.npy --variants A3S110 C3S120   # two-core versions
python embedded/ccsds/host_test/check_slim.py cube.npy                   # firmware code against ccsds123
```

Use small cubes (for example 16-line chunks) for the firmware checks; they run
many settings per cube.

## Reproducing the results

Laptop evaluation, which decodes every stream and checks the error bound:

```
python custom_coder/experiments/final_laptop.py --cubes <cube folder> --out results/final_laptop/final.csv --jobs 3
```

ESP32-S3 runs. The board reads the captures from its SD card. Write them as raw
16-bit files in band-interleaved-by-pixel order to the folder `hsi/` on the card
(the firmware has no long file names, so Palliser Islands becomes
`palliser.bip`):

```
python embedded/tools/npy_to_bip.py <cube folder> <SD card root> --moffett dataset/moffett/moffett_96.npy
```

Build and flash from a PowerShell with ESP-IDF activated, then run the
benchmark script, which compares the CRC32 of every 64 KB block of the board's
output with the laptop reference. `HSC_A_FLASH=1` keeps the code of the first
core in flash and the second core's code in IRAM; the final two-core HSC results
(the A3S110 and C3S120R runs) were measured with it:

```
$env:HSC_A_FLASH = "1"; .\embedded\idf_build.ps1 custom_coder -Flash COM11
python embedded/tools/run_bench.py --cubes <cube folder> --out results.csv --runs A3S110:doha:lossless:1 A3S110:doha:abs8:1 --port COM11
```

A run is `codec:cube:setting:paced`. With `paced` 1 the lines arrive at
22 frames/s as the sensor would deliver them, with 0 they are compressed as fast
as the board can. The header of `embedded/tools/run_bench.py` lists all codec
names. The `ccsds` firmware is built the same way with `ccsds` in place of
`custom_coder` (without `HSC_A_FLASH`).

The summary table and the figures come from:

```
python custom_coder/experiments/summarize_final.py --out results/final_summary.md
python custom_coder/experiments/plot_final.py
```

## Live demo

The board streams a capture over native USB at a chosen frame rate, and a page
on the laptop decodes it live and shows it next to the reference, with an error
heatmap and the board's statistics (CPU per core and task, memory, real-time
status, byte-exact check). Flash `embedded/demo`, connect both USB ports of the
board, and start the server:

```
.\embedded\idf_build.ps1 demo -Flash COM11
python demo_webapp/server.py          # then open http://localhost:8080
```

Details are in [`demo_webapp/README.md`](demo_webapp/README.md).
