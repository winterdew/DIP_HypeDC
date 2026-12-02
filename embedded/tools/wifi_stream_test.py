"""Wi-Fi streaming test for the link test firmware (embedded/link_tests).

    python wifi_stream_test.py --cubes <dir with doha.npy ...> --ssid S --password P \
        --runs A3S110:doha:lossless:22 A3S110:doha:abs8:22 A3S110:doha:lossless:18 --out results/wifi_test/wifi.csv

A run is codec:cube:setting:fps (always paced).  The board joins the network over the serial port (wifi command),
the laptop connects to its TCP port 5000, and each run streams the compressed output over Wi-Fi while the board
also computes its CRCs.  Checked: the bytes received over Wi-Fi equal the laptop reference (CRC32 per 64 KB block
and length), and whether the board still kept real time.  Reports the CPU time of the Wi-Fi, lwIP and sender tasks.
"""
import argparse
import csv
import os
import re
import socket
import sys
import threading
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_bench as rb  # noqa: E402

PORT = 5000


class Receiver(threading.Thread):
    def __init__(self, ip):
        super().__init__(daemon=True)
        self.sock = socket.create_connection((ip, PORT), timeout=5)
        self.sock.settimeout(0.5)
        self.data = bytearray()
        self.first = self.last = None
        self.stop = False

    def run(self):
        while not self.stop:
            try:
                b = self.sock.recv(1 << 16)
            except socket.timeout:
                continue
            except OSError:
                break
            if not b:
                break
            now = time.time()
            self.first = self.first or now
            self.last = now
            self.data += b

    def close(self):
        self.stop = True
        self.join(2)
        self.sock.close()


PROFILE = """<?xml version="1.0"?>
<WLANProfile xmlns="http://www.microsoft.com/networking/WLAN/profile/v1">
 <name>{ssid}</name>
 <SSIDConfig><SSID><name>{ssid}</name></SSID></SSIDConfig>
 <connectionType>ESS</connectionType><connectionMode>manual</connectionMode>
 <MSM><security>
  <authEncryption><authentication>WPA2PSK</authentication><encryption>AES</encryption><useOneX>false</useOneX></authEncryption>
  <sharedKey><keyType>passPhrase</keyType><protected>false</protected><keyMaterial>{key}</keyMaterial></sharedKey>
 </security></MSM>
</WLANProfile>
"""


def join_wifi(ssid, key, tmp_dir):
    """Join the laptop's Wi-Fi to the ESP's access point (Windows netsh)."""
    import subprocess
    path = os.path.join(tmp_dir, "ap_profile.xml")
    open(path, "w").write(PROFILE.format(ssid=ssid, key=key))
    try:
        for cmd in (["netsh", "wlan", "add", "profile", f"filename={path}", "user=current"],
                    ["netsh", "wlan", "connect", f"name={ssid}", f"ssid={ssid}"]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            print("   ", " ".join(cmd[:4]), "->", " ".join((r.stdout + r.stderr).split())[:160], flush=True)
    finally:
        os.remove(path)                               # holds the passphrase in clear text


def wait_tcp(ip, seconds):
    end = time.time() + seconds
    while time.time() < end:
        try:
            socket.create_connection((ip, PORT), timeout=2).close()
            print(f"    laptop reaches {ip}:{PORT}", flush=True)
            time.sleep(0.5)
            return
        except OSError:
            time.sleep(1)
    sys.exit(f"could not reach {ip}:{PORT}; join the Wi-Fi network by hand and retry")


def summ_of(out):
    s = {}
    for line in out.splitlines():
        if line.startswith("SUM "):
            for kv in line[4:].split():
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    s[k] = v
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM11")
    ap.add_argument("--cubes", required=True)
    ap.add_argument("--ssid", help="join this network (station mode)")
    ap.add_argument("--password")
    ap.add_argument("--ap-ssid", help="instead: the ESP starts its own access point and the laptop joins it")
    ap.add_argument("--ap-pass")
    ap.add_argument("--ap-channel", type=int, default=6)
    ap.add_argument("--ap-bw", type=int, default=20, choices=(20, 40))
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--blast", type=int, default=0, help="first send this many MB of dummy data (encoder idle)")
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

    b = rb.Board(a.port)
    b.reset()
    boot = b.read_until(b"READY", 30)
    if "HSC demo" not in boot:
        sys.exit("board does not run the demo firmware:\n" + boot[-600:])
    if a.ap_ssid:
        out = b.command(f"ap {a.ap_ssid} {a.ap_pass} {a.ap_channel} {a.ap_bw}", 20)
        m = re.search(r"AP ssid=\S+ ip=([\d.]+)", out)
        if not m:
            sys.exit("access point failed:\n" + out)
        ip = m.group(1)
        print(f"board access point {a.ap_ssid} at {ip}; joining it from the laptop", flush=True)
        join_wifi(a.ap_ssid, a.ap_pass, out_dir)
        wait_tcp(ip, 90)
    else:
        out = b.command(f"wifi {a.ssid} {a.password}", 40)
        m = re.search(r"WIFI ip=([\d.]+)", out)
        if not m:
            sys.exit("Wi-Fi failed:\n" + out)
        ip = m.group(1)
        print(f"board on Wi-Fi: {ip}", flush=True)
    if a.blast:
        rx = Receiver(ip)
        rx.start()
        time.sleep(0.5)
        out = b.command(f"blast {a.blast}", 600)
        time.sleep(1.0)
        rx.close()
        print(out.strip())
        print(f"laptop received {len(rx.data)} bytes" +
              (f", {len(rx.data) / (rx.last - rx.first) / 1e6:.3f} MB/s" if rx.last and rx.last > rx.first else ""))
        open(os.path.join(out_dir, f"blast_{a.blast}MB.log"), "w").write(out)

    rows = []
    for codec, name, setting, fps in specs:
        ref = refs[(codec, name, setting)]
        rx = Receiver(ip)
        rx.start()
        time.sleep(0.5)
        if "client=1" not in b.command("net", 5):
            sys.exit("board did not register the TCP client")
        abs_l, rel_l = rb.parse_setting(setting)
        fname = rb.FILE_NAMES.get(name, name) + ".bip"
        cmd = (f"run {codec} {fname} {ref['nx']} {ref['ny']} {ref['nz']} {ref['D']} {ref['signed']} 32 1 "
               f"{abs_l} {rel_l} 3 {fps}")
        print(f"\n=== {codec} {name} {setting} {fps} fps: {cmd}", flush=True)
        t_cmd = time.time()
        out = b.command(cmd, 3600)
        t_end = time.time()
        deadline = time.time() + 30
        while len(rx.data) < ref["bytes"] and time.time() < deadline:
            time.sleep(0.2)
        rx.close()
        s = summ_of(out)
        data = bytes(rx.data)
        crcs = [zlib.crc32(data[i:i + rb.BLOCK]) for i in range(0, len(data), rb.BLOCK)]
        ok_blocks = sum(1 for i, c in enumerate(crcs) if i < len(ref["crcs"]) and c == ref["crcs"][i])
        board_crcs = [int(x, 16) for x in re.findall(r"^CRC \d+ ([0-9a-f]+)", out, re.M)]
        tasks = {k[5:-4]: v for k, v in s.items() if k.startswith("task_")}
        row = dict(codec=codec, cube=name, setting=setting, fps=fps, ny=ref["ny"], bps=s.get("bps"),
                   wifi_bytes=len(data), ref_bytes=ref["bytes"],
                   wifi_exact="yes" if data and len(data) == ref["bytes"] and crcs == ref["crcs"] else "NO",
                   wifi_crc_blocks_ok=f"{ok_blocks}/{len(ref['crcs'])}",
                   board_crc_exact="yes" if board_crcs == ref["crcs"] else "NO",
                   wall_s=s.get("wall_s"), capture_s=round(ref["ny"] / int(fps), 3),
                   late_lines=s.get("late_lines"), max_backlog=s.get("max_backlog"),
                   producer_work_cps=s.get("producer_work_cps"), max_line_ms=s.get("max_line_ms"),
                   net_lost=s.get("net_lost"), net_stall_s=s.get("net_stall_s"), net_max_ring_kb=s.get("net_max_ring_kb"),
                   net_drain_s=s.get("net_drain_s"), net_MBps=s.get("net_MBps"),
                   last_byte_after_run_s=round(rx.last - t_end, 2) if rx.last else "",
                   rx_MBps=round(len(data) / (rx.last - rx.first) / 1e6, 3) if rx.last and rx.last > rx.first else "",
                   cps_sender=tasks.get("sender", ""), cps_wifi=tasks.get("wifi", ""), cps_tiT=tasks.get("tiT", ""),
                   cps_idle0=tasks.get("IDLE0", ""), cps_idle1=tasks.get("IDLE1", ""),
                   internal_min_free=s.get("internal_min_free"), tasks=" ".join(f"{k}={v}" for k, v in tasks.items()))
        rows.append(row)
        for k, v in row.items():
            print(f"    {k}: {v}")
        open(os.path.join(out_dir, f"{codec}_{name}_{setting}_{fps}fps.log"), "w").write(out)
        _ = t_cmd
    if not rows:
        return
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"\nappended {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
