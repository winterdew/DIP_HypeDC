# Live compression demo (ESP32-S3 + laptop)

The ESP32-S3 reads a HYPSO-1 capture from its SD card at 12 frames per second, compresses it in real time with
the line-free coder A3 on both cores (A3S110), and streams the compressed bytes over native USB. This laptop
app decodes the stream as it arrives and shows it next to the reference, with an error heatmap and the
board's live statistics.

## Setup

1. Flash the demo firmware (`embedded/demo`):

   ```powershell
   . C:\Espressif\tools\Microsoft.v6.1.1.PowerShell_profile.ps1
   cd embedded
   .\idf_build.ps1 demo -BuildRoot C:\idf_build -Flash COM11
   ```

2. Connect **both** USB ports of the board to the laptop:
   - UART: commands and status, via the CH343 chip;
   - native USB: the compressed stream.

   The SD card must hold `hsi/doha.bip`, `palliser.bip`, `erie.bip`, `santarem.bip`, `finnmark.bip`.

3. Build the streaming decoder (gcc / MinGW): `cd demo_webapp/decoder && mingw32-make`.
   The byte-exact check also needs `custom_coder/experiments/hsc_v2/hsc2.exe`.

4. `pip install -r requirements.txt`, then:

   ```
   python server.py                      # reference captures from ../dataset/hypso1/*-l1a.nc
   ```

   Open http://localhost:8080. The server finds the two ports by USB vendor ID and does not reset the board.

## Using it

- Pick a capture, an error bound (lossless, or max error 2-32) and a frame rate (1-30 fps, default 12), then press
  **Run**. **Stop** ends the run cleanly at the current line. The stream decoded so far is still checked against
  the laptop encoder.
- What keeps real time over USB (the page shows a hint next to the frame rate):

  | Frame rate | Real time for |
  |---|---|
  | up to 12 fps | everything; lossless output, up to 1.05 MB/s on the brightest capture, fits the ~1.1 MB/s USB link up to ~12.9 fps |
  | 18 fps | max error >= 4 |
  | 22 fps | max error >= 8 (HYPSO-1's in-orbit rate) |

  Faster than that, the run falls behind; the statistics show by how much. No data is lost.
- **Left:** the reference, i.e. the laptop's copy of the capture. **Right:** the image decoded from the ESP32
  stream, filling line by line.
- **View:** true colour (640.8 / 550.2 / 465.8 nm) or NIR false colour (vegetation bright red). Both images use
  the same stretch, from the reference.
- **Error heatmap**, per pixel, computed from all 120 bands. Lossless shows no overlay at all. Metrics:
  - **Spectral angle (SAM)**, the default. The angle between the decoded and the reference spectrum. It is
    larger on dark pixels, where the same absolute error is a larger share of the signal.
  - **Mean |error|** over the bands.
  - **Max |error|**: the worst band. In near-lossless mode almost every pixel has some band exactly at the bound
    (measured on Doha at max error 8: 100% of pixels), so this map is one solid colour. It shows that the bound
    holds, not where the error is.

  SAM and mean |error| are coloured over their 1st-99th percentile; max |error| over 0..bound.

## Statistics shown

| Group | Contents |
|---|---|
| Progress and real time | lines compressed, frame rate now, lines waiting (backlog), late lines, lines read from SD |
| Compression | bits/sample, ratio, output Mbit/s, USB rate, USB send buffer |
| CPU | per core: work and busy-waiting; encoder cycles/sample vs the 12 fps budget (487); CPU share of each task |
| Memory | internal RAM free / lowest / largest block, PSRAM free / lowest |
| Verification (laptop) | lines decoded, max error vs the bound, pixels over the bound, PSNR, whether the stream is byte-identical to the laptop's reference encoder |

## Protocol

- **UART:** `demo <doha|palliser|erie|santarem|finnmark> <max error, -1 = lossless> <fps>` starts a run. The board
  answers `DEMO started ...`, and after the run prints a `SUM` summary and `READY`.
- **`stop`** during a run ends it at the current line. A watcher task reads the UART at a priority above the
  busy-waiting encoder tasks. The end frame then has `stopped=1 lines=<n>`.
- **`ping`** → `PONG` (the server's startup check); **`ls`** lists the files in `/sd/hsi`.
- Firmware layout (`embedded/demo/main`):
  - `main.c`: boot and commands.
  - `run.c`: one run (tasks, pacing, statistics, stop).
  - `usb_link.c`: the USB stream.
  - `sd_card.c`: SD mount.
  - `hsc_esp.c`/`.h`: copy of the verified encoder.

  The Wi-Fi and UART link experiments live in `embedded/link_tests`.
- **USB frames:** `A5 5A type len(u16 LE) seq(u32 LE) payload`.
  - Type 0: compressed stream data.
  - Type 1: statistics, every 0.5 s.
  - Type 2: run start. Type 3: run end.
  - Types 1-3 carry ASCII `key=value` pairs.

## Files

- `server.py`: aiohttp server. Board I/O, the decoder process, reference colouring, the byte-exact check, the
  WebSocket to the page.
- `decoder/hsc_stream_dec.c`: line-by-line decoder for the A2/A3 stream. It reuses the verified
  `custom_coder/experiments/hsc_v2/hsc.c`; tested identical to `hsc2.exe decompress` on full captures.
- `static/`: the page (`index.html`, `app.js`, `style.css`).
