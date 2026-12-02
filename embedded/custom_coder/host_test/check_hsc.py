"""Check the ESP HSC encoder (host build) against the laptop experiment encoder hsc2.exe.

    python check_hsc.py cube.npy [cube2.npy ...]

Both must produce identical bytes for variants C, C2 and A2, lossless and max error 2/8/32,
with warm resets every 32 / 7 lines, cold resets, and no resets.
"""
import itertools
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXE = ".exe" if os.name == "nt" else ""
REF = os.path.join(ROOT, "custom_coder", "experiments", "hsc_v2", "hsc2" + EXE)
ESP = os.path.join(HERE, "host_hsc" + EXE)

VARIANTS = {"C": ["--coder", "range"], "C2": ["--coder", "range2"], "A2": ["--coder", "golomb", "--k-rule", "ccsds"],
            "A3": ["--coder", "golomb", "--k-rule", "ccsds"], "C3": ["--coder", "range2"],
            "A3D": ["--coder", "golomb", "--k-rule", "ccsds"]}   # A3/C3: same bitstreams as A2/C2
RESETS = [(32, 1), (7, 1), (7, 0), (0, 0)]
MODES = [None, 2, 8, 32]


def derive_D(arr):
    lo, hi = int(arr.min()), int(arr.max())
    signed = arr.dtype.kind == "i"
    D = 2
    if signed:
        while lo < -(1 << (D - 1)) or hi > (1 << (D - 1)) - 1:
            D += 1
    else:
        while hi > (1 << D) - 1:
            D += 1
    return D, signed


def main():
    ok = total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for path in sys.argv[1:]:
            arr = np.load(path)
            nx, ny, nz = arr.shape
            D, signed = derive_D(arr)
            bip = os.path.join(tmp, "in.bip")
            np.ascontiguousarray(arr.transpose(1, 0, 2)).astype("<i2" if signed else "<u2").tofile(bip)
            for (var, vargs), (reset, warm), m in itertools.product(VARIANTS.items(), RESETS, MODES):
                ref_out, esp_out = os.path.join(tmp, "ref.hsc"), os.path.join(tmp, "esp.hsc")
                common_ref = ["-D", str(D), "--signed", str(int(signed)), "--reset", str(reset), "--warm", str(warm)]
                if m is not None:
                    common_ref += ["--abs-err", str(m)]
                r = subprocess.run([REF, "compress", path, ref_out] + vargs + common_ref, capture_output=True, text=True)
                if r.returncode:
                    sys.exit(r.stderr)
                esp_args = [ESP, bip, str(nx), str(ny), str(nz), str(D), str(int(signed)), esp_out, var,
                            "--reset", str(reset), "--warm", str(warm)] + ([] if m is None else ["--abs", str(m)])
                r = subprocess.run(esp_args, capture_output=True, text=True)
                if r.returncode:
                    sys.exit(r.stderr)
                same = open(ref_out, "rb").read() == open(esp_out, "rb").read()
                total += 1
                ok += same
                label = f"{var} reset={reset} warm={warm} {'lossless' if m is None else f'abs={m}'}"
                if not same:
                    print(f"FAIL {os.path.basename(path)} {label}")
            print(f"     {os.path.basename(path)} done", flush=True)
    print(f"\n{ok}/{total} byte-identical")
    sys.exit(0 if ok == total else 1)


if __name__ == "__main__":
    main()
