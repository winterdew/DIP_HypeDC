"""Demo web app server: ESP32-S3 real-time compression of HYPSO-1 captures, decoded and shown live on the laptop.

    python server.py [--http-port 8080] [--data ../dataset/hypso1]
    then open http://localhost:8080

The board (firmware embedded/demo) is connected by two USB cables:
  * UART (CH343 bridge, USB vendor 0x1A86): commands ("demo <capture> <max error> <fps>") and status text;
  * native USB (TinyUSB CDC, vendor 0x303A): frames  A5 5A type len(u16) seq(u32) payload
      type 0 = compressed stream data, 1 = statistics, 2 = run start, 3 = run end  (1-3: "key=value ...").
The server feeds the stream to decoder/hsc_stream_dec (line-by-line decoding), compares every decoded line with
the reference capture read from the HYPSO-1 L1a file, and pushes to the browser over a WebSocket:
  * the reference image (true colour and NIR false colour) at the start of a run,
  * each decoded line (both colourings) and its per-pixel maximum error over all 120 bands,
  * board statistics (CPU, memory, real-time status) and laptop-side checks (byte-exactness, max error, PSNR).
Byte-exactness: the laptop encodes the same capture with the reference encoder (hsc2.exe) and compares the
received stream with it as it arrives.
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time

import h5py
import numpy as np
import serial
from aiohttp import web
from serial.tools import list_ports

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
EXE = ".exe" if os.name == "nt" else ""
DECODER = os.path.join(HERE, "decoder", "hsc_stream_dec" + EXE)
HSC2 = os.path.join(ROOT, "custom_coder", "experiments", "hsc_v2", "hsc2" + EXE)

CAPTURES = {  # demo name -> (L1a file prefix, label)
    "doha": ("doha", "Doha (desert, sea)"),
    "palliser": ("palliserIslands", "Palliser Islands (ocean)"),
    "erie": ("erie", "Lake Erie (lake, farmland)"),
    "santarem": ("santarem", "Santarem (Amazon river, forest)"),
    "finnmark": ("finnmark", "Finnmark (Arctic coast)"),
}
ERRORS = [-1, 2, 4, 8, 16, 32]
FPS = 12                      # default: lossless over USB is real time up to ~12.9 fps on every capture
FPS_RANGE = (1, 30)           # the frame rate is selectable; above the link / CPU limit the run falls behind
UART_VID, USB_VID = 0x1A86, 0x303A
MAGIC = b"\xa5\x5a"


def kv(text):
    out = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


# --------------------------------------------------------------------------- reference data and colouring
class Capture:
    def __init__(self, path):
        with h5py.File(path, "r") as f:
            self.cube = f["products/dn"][:]                     # (lines, pixels, bands) uint16
            self.wl = f["metadata/corrections/wavelengths"][:].astype(float)
        self.ny, self.nx, self.nz = self.cube.shape

        def band(nm):
            return int(np.argmin(np.abs(self.wl - nm)))

        # true colour R/G/B and NIR false colour (NIR, red, green); each channel = mean of 5 neighbouring bands
        self.modes = {"true": [band(640), band(550), band(465)], "nir": [band(785), band(640), band(550)]}
        self.lut = {}
        sub = self.cube[::4, ::4, :].astype(np.float32)
        for mode, bands in self.modes.items():
            lo_hi = []
            for b in bands:
                ch = self.channel(sub, b)
                lo_hi.append((float(np.percentile(ch, 2)), float(np.percentile(ch, 98))))
            self.lut[mode] = lo_hi

    def channel(self, arr, b):
        lo, hi = max(0, b - 2), min(self.nz, b + 3)
        return arr[..., lo:hi].astype(np.float32).mean(axis=-1)

    def rgb(self, arr, mode):
        """arr (..., nz) -> (..., 3) uint8 with the reference stretch (same for reference and decoded)."""
        out = []
        for b, (lo, hi) in zip(self.modes[mode], self.lut[mode]):
            ch = (self.channel(arr, b) - lo) / max(hi - lo, 1.0)
            out.append(np.clip(np.sqrt(np.clip(ch, 0, 1)) * 255.0 + 0.5, 0, 255).astype(np.uint8))   # mild gamma
        return np.stack(out, axis=-1)


def find_l1a(data_dir, prefix):
    hits = sorted(glob.glob(os.path.join(data_dir, f"{prefix}_*-l1a.nc")))
    return hits[0] if hits else None


# --------------------------------------------------------------------------- board connection
class Board:
    def __init__(self, push):
        self.push = push
        self.uart = self.usb = None
        self.uart_text = bytearray()
        self.lock = threading.Lock()
        self.frames = queue.Queue()
        self.error = ""

    def connect(self):
        uart_dev = next((p.device for p in list_ports.comports() if p.vid == UART_VID), None)
        usb_dev = next((p.device for p in list_ports.comports() if p.vid == USB_VID), None)
        if not uart_dev or not usb_dev:
            self.error = (f"board not found (UART {'ok' if uart_dev else 'missing'}, "
                          f"native USB {'ok' if usb_dev else 'missing'}): connect both USB cables")
            return False
        u = serial.Serial()                      # open without toggling DTR/RTS: no board reset
        u.port, u.baudrate, u.timeout, u.write_timeout = uart_dev, 115200, 0.05, 2
        u.dtr = False
        u.rts = False
        u.open()
        self.uart = u
        self.usb = serial.Serial(usb_dev, 115200, timeout=0.05, write_timeout=2)
        threading.Thread(target=self._uart_reader, daemon=True).start()
        threading.Thread(target=self._usb_reader, daemon=True).start()
        self.ports = (uart_dev, usb_dev)
        return True

    def _uart_reader(self):
        while True:
            try:
                b = self.uart.read(4096)
            except serial.SerialException as e:
                self.error = f"UART: {e}"
                return
            if b:
                with self.lock:
                    self.uart_text += b

    def _usb_reader(self):
        buf = bytearray()
        while True:
            try:
                b = self.usb.read(1 << 16)
            except serial.SerialException as e:
                self.error = f"USB: {e}"
                self.frames.put(("error", str(e)))
                return
            if not b:
                continue
            buf += b
            i = 0
            while True:
                j = buf.find(MAGIC, i)
                if j < 0 or len(buf) - j < 9:
                    i = j if j >= 0 else max(len(buf) - 1, 0)
                    break
                typ = buf[j + 2]
                n = buf[j + 3] | (buf[j + 4] << 8)
                if typ > 3 or n > 4096:
                    i = j + 1
                    continue
                if len(buf) - j < 9 + n:
                    i = j
                    break
                seq = int.from_bytes(buf[j + 5:j + 9], "little")
                self.frames.put((typ, seq, bytes(buf[j + 9:j + 9 + n])))
                i = j + 9 + n
            del buf[:i]

    def command(self, cmd, until=b"END", seconds=5.0):
        with self.lock:
            start = len(self.uart_text)
        self.uart.write((cmd + "\n").encode())
        end = time.time() + seconds
        while time.time() < end:
            with self.lock:
                t = bytes(self.uart_text[start:])
            if until in t:
                return t.decode("ascii", "replace")
            time.sleep(0.02)
        with self.lock:
            return bytes(self.uart_text[start:]).decode("ascii", "replace")


# --------------------------------------------------------------------------- one demo run
class Run(threading.Thread):
    def __init__(self, app, capture, abs_err, fps):
        super().__init__(daemon=True)
        self.app, self.capture, self.abs, self.fps = app, capture, abs_err, fps
        self.push = app["push"]

    def run(self):
        app = self.app
        try:
            self._run()
        except Exception as e:                       # report, never kill the server
            self.push({"type": "error", "msg": f"{type(e).__name__}: {e}"})
        finally:
            app["st"]["running"] = False
            self.push({"type": "idle"})

    def _run(self):
        app, board = self.app, self.app["board"]
        prefix, label = CAPTURES[self.capture]
        path = find_l1a(app["data"], prefix)
        if not path:
            raise RuntimeError(f"no L1a file for {prefix} in {app['data']}")
        self.push({"type": "phase", "msg": f"loading {os.path.basename(path)}"})
        cap = app["st"]["cache"].get(path)
        if cap is None:
            cap = Capture(path)
            app["st"]["cache"] = {path: cap}                  # keep one capture in memory
        ny, nx, nz = cap.ny, cap.nx, cap.nz
        # reference image, both colourings
        for mi, mode in enumerate(("true", "nir")):
            img = cap.rgb(cap.cube, mode)
            self.push(bytes([1, mi]) + ny.to_bytes(2, "little") + nx.to_bytes(2, "little") + img.tobytes())
        self.push({"type": "begin_local", "capture": self.capture, "label": label, "abs": self.abs, "fps": self.fps,
                   "nx": nx, "ny": ny, "nz": nz, "wavelengths": {m: [round(float(cap.wl[b]), 1) for b in bs]
                                                                 for m, bs in cap.modes.items()}})

        # laptop reference encoding (for the byte-exact check), in the background
        ref = {"data": None}

        def encode_reference():
            with tempfile.TemporaryDirectory() as t:
                npy, out = os.path.join(t, "c.npy"), os.path.join(t, "c.hsc")
                np.save(npy, np.ascontiguousarray(cap.cube.transpose(1, 0, 2)))
                args = [HSC2, "compress", npy, out, "-D", "16", "--signed", "0", "-P", "3", "--reset", "32",
                        "--warm", "1", "--coder", "golomb", "--k-rule", "ccsds"]
                if self.abs >= 0:
                    args += ["--abs-err", str(self.abs)]
                r = subprocess.run(args, capture_output=True, text=True)
                if r.returncode == 0:
                    ref["data"] = open(out, "rb").read()
                else:
                    ref["error"] = r.stderr.strip()
        threading.Thread(target=encode_reference, daemon=True).start()

        # decoder process: stdin <- stream, stdout -> lines
        dec = subprocess.Popen([DECODER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               bufsize=0)
        line_bytes = nx * nz * 2
        state = {"lines": 0, "max_err": 0, "sse": 0.0, "nonzero": 0, "over_bound": 0}
        bound = 0 if self.abs < 0 else self.abs

        def read_lines():
            y = 0
            while y < ny:
                chunk = bytearray()
                while len(chunk) < line_bytes:
                    b = dec.stdout.read(line_bytes - len(chunk))
                    if not b:
                        return
                    chunk += b
                dline = np.frombuffer(bytes(chunk), dtype="<u2").reshape(nx, nz)
                rline = cap.cube[y]
                diff = np.abs(dline.astype(np.int32) - rline.astype(np.int32))
                perr = diff.max(axis=1)                                    # per pixel: worst band
                pmean = diff.mean(axis=1)                                  # per pixel: mean |error| over bands
                rf, df = rline.astype(np.float64), dline.astype(np.float64)
                cos = (rf * df).sum(1) / np.maximum(np.linalg.norm(rf, axis=1) * np.linalg.norm(df, axis=1), 1e-12)
                psam = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))     # per pixel: spectral angle
                state["max_err"] = max(state["max_err"], int(perr.max()))
                state["sse"] += float((diff.astype(np.float64) ** 2).sum())
                state["nonzero"] += int(np.count_nonzero(diff))
                state["over_bound"] += int(np.count_nonzero(perr > bound))
                msg = (bytes([2]) + y.to_bytes(2, "little") + cap.rgb(dline, "true").tobytes()
                       + cap.rgb(dline, "nir").tobytes() + np.minimum(perr, 255).astype(np.uint8).tobytes()
                       + np.minimum(np.round(pmean * 100), 65535).astype("<u2").tobytes()      # 0.01 units
                       + np.minimum(np.round(psam * 1e5), 65535).astype("<u2").tobytes())       # 1e-5 degree
                self.push(msg)
                y += 1
                state["lines"] = y
        reader = threading.Thread(target=read_lines, daemon=True)
        reader.start()

        # drain stale frames, start the board
        while not board.frames.empty():
            board.frames.get_nowait()
        self.push({"type": "phase", "msg": "compressing on the ESP32-S3"})
        arg = self.abs if self.abs >= 0 else -1
        out = board.command(f"demo {self.capture} {arg} {self.fps}", until=b"DEMO started", seconds=5)
        if "DEMO started" not in out:
            dec.kill()
            raise RuntimeError(f"board did not start: {out.strip()[:200] or 'no reply'}")

        received = bytearray()
        next_seq = 0
        pending = {}
        mismatch_at = None
        checked = 0
        fed = 0                                          # bytes handed to the decoder
        HOLD = 4 * (30 + 1) + 12                         # >= the largest segment index (30 segments) + margin
        t_start = time.time()
        last_push = 0.0
        ended = None
        while True:
            try:
                item = board.frames.get(timeout=20)
            except queue.Empty:
                raise RuntimeError("no data from the board for 20 s")
            if item[0] == "error":
                raise RuntimeError(f"USB link: {item[1]}")
            typ, seq, payload = item
            if typ == 0:
                pending[seq] = payload
                while next_seq in pending:
                    received += pending.pop(next_seq)
                    next_seq += 1
                # The stream ends with the segment index (4 bytes per segment + 4). Hold the newest HOLD bytes back
                # from the decoder (and the live check) until the end frame says how many lines there are, so a
                # stopped run's index is never decoded as image data.
                if len(received) - HOLD > fed:
                    dec.stdin.write(bytes(received[fed:len(received) - HOLD]))
                    fed = len(received) - HOLD
                if ref["data"] is not None and mismatch_at is None and checked < fed:
                    n = fed                              # compare only the bytes that arrived since the last check
                    a, b = bytes(received[checked:n]), ref["data"][checked:n]
                    if a != b:
                        k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
                        mismatch_at = checked + k
                    checked = n
            elif typ == 1:
                st = kv(payload.decode("ascii", "replace"))
                st.update(self._local(state, received, ref, mismatch_at, t_start, nx, nz))
                self.push({"type": "stats", "board": st})
            elif typ == 2:
                self.push({"type": "begin", "board": kv(payload.decode("ascii", "replace"))})
            elif typ == 3:
                ended = kv(payload.decode("ascii", "replace"))
                break
            if time.time() - last_push > 0.5 and typ == 0:
                last_push = time.time()
                self.push({"type": "local", **self._local(state, received, ref, mismatch_at, t_start, nx, nz)})
        # end frame: feed the rest of the image data, i.e. everything except the segment index
        lines_sent = int(ended.get("lines", ny)) if ended else ny
        index_bytes = 4 * ((lines_sent + 31) // 32 + 1)
        if len(received) - index_bytes > fed:
            dec.stdin.write(bytes(received[fed:len(received) - index_bytes]))
            fed = len(received) - index_bytes
        dec.stdin.close()
        reader.join(timeout=30)
        dec.wait(timeout=10)
        board.command("", until=b"READY", seconds=10)            # UART summary, back at the prompt
        # final byte-exact verdict (the stream ends with the segment index, after the last line)
        t_wait = time.time() + 60
        while ref["data"] is None and "error" not in ref and time.time() < t_wait:
            time.sleep(0.2)
        exact = None
        stopped = bool(ended and ended.get("stopped"))
        final = self._local(state, received, ref, mismatch_at, t_start, nx, nz)
        if ref["data"] is not None:
            if not stopped:
                exact = bytes(received) == ref["data"]
            else:
                # a stopped stream ends early with its own final alignment and segment index: everything before
                # that tail must equal the laptop encoder's stream
                lines = ended.get("lines", state["lines"])
                tail = 4 * ((lines + 31) // 32 + 1) + 8
                upto = max(0, len(received) - tail)
                exact = bytes(received[:upto]) == ref["data"][:upto]
                final["compared_bytes"] = upto
        final["byte_exact"] = exact
        final["stopped"] = stopped
        self.push({"type": "end", "board": ended, "local": final})

    @staticmethod
    def _local(state, received, ref, mismatch_at, t_start, nx, nz):
        samples = state["lines"] * nx * nz
        mse = state["sse"] / samples if samples else 0.0
        psnr = float("inf") if mse == 0 else 10 * np.log10(65535.0 ** 2 / mse)
        status = "pending"
        if ref.get("error"):
            status = "reference failed"
        elif ref["data"] is not None:
            status = "mismatch" if mismatch_at is not None else "match"
        return {"rx_bytes": len(received), "dec_lines": state["lines"], "max_err": state["max_err"],
                "psnr": None if psnr == float("inf") else round(psnr, 2), "changed_samples": state["nonzero"],
                "over_bound": state["over_bound"], "stream_check": status, "mismatch_at": mismatch_at,
                "elapsed": round(time.time() - t_start, 2)}


# --------------------------------------------------------------------------- web
async def ws_handler(request):
    app = request.app
    ws = web.WebSocketResponse(max_msg_size=0)
    await ws.prepare(request)
    app["clients"].add(ws)
    board = app["board"]
    await ws.send_json({"type": "hello", "captures": {k: v[1] for k, v in CAPTURES.items()}, "errors": ERRORS,
                        "fps": FPS, "fps_range": FPS_RANGE, "board_ok": board.uart is not None, "board_error": board.error,
                        "ports": getattr(board, "ports", None), "running": app["st"]["running"]})
    try:
        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                continue
            req = json.loads(msg.data)
            if req.get("cmd") == "run":
                if app["st"]["running"]:
                    await ws.send_json({"type": "error", "msg": "a run is in progress"})
                elif board.uart is None:
                    await ws.send_json({"type": "error", "msg": board.error or "board not connected"})
                elif (req.get("capture") not in CAPTURES or int(req.get("abs", -1)) not in ERRORS
                      or not FPS_RANGE[0] <= int(req.get("fps", FPS)) <= FPS_RANGE[1]):
                    await ws.send_json({"type": "error", "msg": "bad request"})
                else:
                    app["st"]["running"] = True
                    await broadcast(app, {"type": "running"})
                    Run(app, req["capture"], int(req["abs"]), int(req.get("fps", FPS))).start()
            elif req.get("cmd") == "stop":
                if app["st"]["running"] and board.uart is not None:
                    board.uart.write(b"stop\n")              # the firmware's UART watcher ends the run cleanly
                    await broadcast(app, {"type": "phase", "msg": "stopping…"})
    finally:
        app["clients"].discard(ws)
    return ws


async def broadcast(app, msg):
    dead = []
    for ws in list(app["clients"]):
        try:
            if isinstance(msg, (bytes, bytearray)):
                await ws.send_bytes(msg)
            else:
                await ws.send_json(msg)
        except (ConnectionResetError, RuntimeError):
            dead.append(ws)
    for ws in dead:
        app["clients"].discard(ws)


async def pump(app):
    q = app["queue"]
    while True:
        msg = await q.get()
        await broadcast(app, msg)


async def on_startup(app):
    loop = asyncio.get_running_loop()
    q = asyncio.Queue()
    app["queue"] = q
    app["push"] = lambda m: loop.call_soon_threadsafe(q.put_nowait, m)
    board = Board(app["push"])
    app["board"] = board
    if board.connect():
        out = board.command("ping", until=b"END", seconds=3)      # the demo firmware answers PONG
        if "PONG" not in out:
            board.error = "board connected but not answering (is the demo firmware flashed?)"
    app["pump"] = asyncio.create_task(pump(app))


async def index(request):
    return web.FileResponse(os.path.join(HERE, "static", "index.html"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http-port", type=int, default=8080)
    ap.add_argument("--data", default=os.path.join(ROOT, "dataset", "hypso1"))
    a = ap.parse_args()
    for f in (DECODER, HSC2):
        if not os.path.exists(f):
            sys.exit(f"missing {f} (build it first, see README.md)")
    app = web.Application()
    app["data"], app["clients"] = a.data, set()
    app["st"] = {"running": False, "cache": {}}          # mutable run state (aiohttp app keys are frozen after start)
    app.on_startup.append(on_startup)
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.router.add_static("/static", os.path.join(HERE, "static"))
    print(f"demo: http://localhost:{a.http_port}")
    web.run_app(app, host="127.0.0.1", port=a.http_port, print=None)


if __name__ == "__main__":
    main()
