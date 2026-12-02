"""USB + UART streaming test for the link test firmware (embedded/link_tests).

    python wired_stream_test.py --cubes <dir with doha.npy ...> [--baud 5000000] [--blast 40]
        [--runs A3S110:doha:lossless:18 ...] --out results/wired_test/wired.csv

The board's UART0 (CH343, COM11) carries commands, text and data frames; the native USB port (TinyUSB CDC,
found by its Espressif USB vendor id) carries data frames only.  Frames: A5 5A len(u16) seq(u32) payload.
Checked: the reassembled stream equals the laptop reference (CRC32 per 64 KB block and length); reported:
throughput per link, whether the board kept real time, and its CPU use.
"""
import argparse
import csv
import os
import re
import sys
import threading
import time
import zlib

import serial
from serial.tools import list_ports

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_bench as rb  # noqa: E402

MAGIC = b"\xa5\x5a"


class LinkReader(threading.Thread):
    """Reads one port, splits it into data frames (by seq) and text."""

    def __init__(self, ser, name, frames, lock):
        super().__init__(daemon=True)
        self.ser, self.name, self.frames, self.lock = ser, name, frames, lock
        self.text = bytearray()
        self.buf = bytearray()
        self.payload = 0
        self.bad = 0
        self.stop = False
        self.first = self.last = None

    def run(self):
        while not self.stop:
            try:
                b = self.ser.read(1 << 16)
            except serial.SerialException:
                break
            if not b:
                continue
            self.buf += b
            self.parse()

    def parse(self):
        buf = self.buf
        i = 0
        while True:
            j = buf.find(MAGIC, i)
            if j < 0:
                keep = len(buf) - 1 if buf[-1:] == b"\xa5" else len(buf)
                self.text += buf[i:keep]
                del buf[:keep]
                return
            self.text += buf[i:j]
            if len(buf) - j < 8:
                del buf[:j]
                return
            n = buf[j + 2] | (buf[j + 3] << 8)
            seq = int.from_bytes(buf[j + 4:j + 8], "little")
            if n == 0 or n > 2048:
                self.bad += 1
                i = j + 1
                continue
            if len(buf) - j < 8 + n:
                del buf[:j]
                return
            now = time.time()
            self.first = self.first or now
            self.last = now
            with self.lock:
                if seq in self.frames:
                    self.bad += 1
                self.frames[seq] = bytes(buf[j + 8:j + 8 + n])
            self.payload += n
            i = j + 8 + n


class Board:
    def __init__(self, uart, usb):
        self.uart, self.usb = uart, usb

    def command(self, rd, cmd, seconds):
        start = len(rd.text)
        self.uart.write((cmd + "\n").encode())
        end = time.time() + seconds
        while time.time() < end:
            t = bytes(rd.text[start:])
            if b"\nEND" in t or t.startswith(b"END"):
                return t.decode("ascii", "replace")
            time.sleep(0.02)
        return bytes(rd.text[start:]).decode("ascii", "replace")


def summ_of(out):
    s = {}
    for line in out.splitlines():
        if line.startswith("SUM "):
            for kv in line[4:].split():
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    s[k] = v
    return s


def find_usb_port():
    for p in list_ports.comports():
        if p.vid == 0x303A:
            return p.device
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM11")
    ap.add_argument("--cubes", required=True)
    ap.add_argument("--baud", type=int, default=3000000)
    ap.add_argument("--blast", type=int, default=0, help="MB of dummy data per link setting (encoder idle)")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--links", default="1 1", help="usb uart for the runs, e.g. '1 1'")
    ap.add_argument("--ny", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, "ref_cache.json")
    cache = rb.json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    specs = [s.split(":") for s in a.runs]
    refs = {}
    for codec, name, setting, fps in specs:
        refs[(codec, name, setting)] = rb.reference(codec, os.path.join(a.cubes, f"{name}.npy"), setting, a.ny, 32, 3, cache)
    rb.json.dump(cache, open(cache_path, "w"))

    uart = serial.Serial(a.port, 115200, timeout=0.05, write_timeout=2)
    uart.dtr = False
    uart.rts = True                       # reset the board
    time.sleep(0.1)
    uart.rts = False
    frames, lock = {}, threading.Lock()
    ru = LinkReader(uart, "uart", frames, lock)
    ru.start()
    end = time.time() + 20
    while b"READY" not in ru.text and time.time() < end:
        time.sleep(0.05)
    boot = bytes(ru.text).decode("ascii", "replace")
    if "HSC demo" not in boot or "USB CDC: ok" not in boot:
        sys.exit("board not ready (demo firmware with USB CDC?):\n" + boot[-500:])
    usb_port = None
    end = time.time() + 10                # the native USB port re-enumerates after the reset
    while not usb_port and time.time() < end:
        usb_port = find_usb_port()
        time.sleep(0.2)
    time.sleep(0.5)
    if not usb_port:
        sys.exit("native USB port (VID 303A) not found")
    usb = serial.Serial(usb_port, 115200, timeout=0.05, write_timeout=2)
    rv = LinkReader(usb, "usb", frames, lock)
    rv.start()
    b = Board(uart, usb)
    out = b.command(ru, f"baud {a.baud}", 5)
    uart.baudrate = a.baud
    time.sleep(0.2)
    reply = b.command(ru, "links 1 1", 5).strip()
    if "LINKS" not in reply:
        sys.exit(f"no reply at {a.baud} baud (got {reply[:80]!r}); try a lower --baud")
    print(f"UART {a.port} at {a.baud} baud, USB {usb_port}: {reply.splitlines()[0]}", flush=True)

    def reset_counters():
        with lock:
            frames.clear()
        for r in (ru, rv):
            r.payload = 0
            r.bad = 0
            r.first = r.last = None

    if a.blast:
        for links in ("1 0", "0 1", "1 1"):
            b.command(ru, f"links {links}", 5)
            reset_counters()
            mb = a.blast if links != "0 1" else max(1, a.blast // 5)     # the UART alone is slow
            out = b.command(ru, f"wblast {mb}", 600)
            time.sleep(0.5)
            got = sum(len(v) for v in frames.values())
            print(f"\n=== wblast {mb} MB, links usb/uart = {links}: laptop got {got} of {mb << 20} bytes "
                  f"(usb {rv.payload}, uart {ru.payload}), bad headers {ru.bad + rv.bad}", flush=True)
            for line in out.splitlines():
                if line.startswith(("WBLAST", "SUM tasks")):
                    print("   ", line, flush=True)
            open(os.path.join(out_dir, f"wblast_{links.replace(' ', '')}_{a.baud}.log"), "w", encoding="utf-8").write(out)
        b.command(ru, f"links {a.links}", 5)

    rows = []
    b.command(ru, f"links {a.links}", 5)
    for codec, name, setting, fps in specs:
        ref = refs[(codec, name, setting)]
        reset_counters()
        abs_l, rel_l = rb.parse_setting(setting)
        fname = rb.FILE_NAMES.get(name, name) + ".bip"
        cmd = (f"run {codec} {fname} {ref['nx']} {ref['ny']} {ref['nz']} {ref['D']} {ref['signed']} 32 1 "
               f"{abs_l} {rel_l} 3 {fps}")
        print(f"\n=== {codec} {name} {setting} {fps} fps, links {a.links}: {cmd}", flush=True)
        out = b.command(ru, cmd, 3600)
        time.sleep(0.5)
        s = summ_of(out)
        with lock:
            seqs = sorted(frames)
            data = b"".join(frames[k] for k in seqs)
        contiguous = seqs == list(range(len(seqs)))
        crcs = [zlib.crc32(data[i:i + rb.BLOCK]) for i in range(0, len(data), rb.BLOCK)]
        ok_blocks = sum(1 for i, c in enumerate(crcs) if i < len(ref["crcs"]) and c == ref["crcs"][i])
        board_crcs = [int(x, 16) for x in re.findall(r"^CRC \d+ ([0-9a-f]+)", out, re.M)]
        tasks = {k[5:-4]: v for k, v in s.items() if k.startswith("task_")}
        busy = ""
        if "cpu_total_cps" in s and "IDLE0" in tasks and "IDLE1" in tasks:
            busy = round(float(s["cpu_total_cps"]) - float(tasks["IDLE0"]) - float(tasks["IDLE1"]), 2)
        row = dict(codec=codec, cube=name, setting=setting, fps=fps, links=a.links, baud=a.baud, ny=ref["ny"],
                   bps=s.get("bps"), rx_bytes=len(data), ref_bytes=ref["bytes"], frames_contiguous=contiguous,
                   stream_exact="yes" if contiguous and len(data) == ref["bytes"] and crcs == ref["crcs"] else "NO",
                   crc_blocks_ok=f"{ok_blocks}/{len(ref['crcs'])}", board_crc_exact="yes" if board_crcs == ref["crcs"] else "NO",
                   bad_headers=ru.bad + rv.bad, usb_bytes=s.get("usb_bytes"), uart_bytes=s.get("uart_bytes"),
                   wall_s=s.get("wall_s"), capture_s=round(ref["ny"] / int(fps), 3), late_lines=s.get("late_lines"),
                   max_backlog=s.get("max_backlog"), producer_work_cps=s.get("producer_work_cps"),
                   wired_stall_s=s.get("wired_stall_s"), wired_max_ring_kb=s.get("wired_max_ring_kb"),
                   wired_drain_s=s.get("wired_drain_s"), wired_MBps=s.get("wired_MBps"),
                   cpu_busy_cps=busy, cpu_total_cps=s.get("cpu_total_cps"),
                   internal_min_free=s.get("internal_min_free"), tasks=" ".join(f"{k}={v}" for k, v in tasks.items()))
        rows.append(row)
        for k, v in row.items():
            print(f"    {k}: {v}")
        open(os.path.join(out_dir, f"{codec}_{name}_{setting}_{fps}fps_links{a.links.replace(' ', '')}.log"), "w").write(out)
    ru.stop = rv.stop = True
    if rows:
        new = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"\nappended {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
