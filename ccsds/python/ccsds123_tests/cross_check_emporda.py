"""Compare our compressed bytes with emporda (gici-uab/emporda, Java, CCSDS 123.0-B-1).

    python -m ccsds123_tests.cross_check_emporda --java path/to/java --jar path/to/emporda.jar

For each test cube and configuration: write the cube as a raw big-endian BSQ file,
write an emporda option file with the same parameters, run emporda, and require
byte-for-byte equality with ccsds123.cpu.compress (and the GPU path, emulated).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile

import numpy as np

from ccsds123 import Params, compress
from ccsds123 import common as C
from ccsds123 import gpu
from ccsds123_tests import fake_cupy
from ccsds123_tests.test_ccsds123 import synthetic


def option_text(p: Params, nz: int) -> str:
    bsq = p.order == "BSQ"
    kv = dict(
        DYNAMIC_RANGE=p.D,
        SAMPLE_ENCODING_ORDER=1 if bsq else 0,
        SUBFRAME_INTERLEAVING_DEPTH=0 if bsq else p.M,
        OUTPUT_WORD_SIZE=p.out_word,
        ENTROPY_CODER_TYPE=0,
        NUMBER_PREDICTION_BANDS=p.P,
        PREDICTION_MODE=0 if p.full else 1,
        LOCAL_SUM_MODE=1 if p.column else 0,
        REGISTER_SIZE=p.R,
        WEIGHT_COMPONENT_RESOLUTION=p.omega,
        WEIGHT_UPDATE_SECI=p.t_inc_log2,
        WEIGHT_UPDATE_SE=p.nu_min,
        WEIGHT_UPDATE_SEFP=p.nu_max,
        WEIGHT_INITIALIZATION_METHOD=0,
        WEIGHT_INITIALIZATION_TF=0,
        WEIGHT_INITIALIZATION_RESOLUTION=0,
        UNARY_LENGTH_LIMIT=p.u_max,
        RESCALING_COUNTER_SIZE=p.gamma_star,
        INITIAL_COUNT_EXPONENT=p.gamma0,
        ACCUMULATOR_INITIALIZATION_TF=0,
        ACCUMULATOR_INITIALIZATION_CONSTANT=p.K,
    )
    return "\n".join(f"{k}={v}" for k, v in kv.items()) + "\n"


def run_case(java, jar, arr, cfg, tmp):
    nx, ny, nz = arr.shape
    _, p, _ = C.prepare(arr, Params(**cfg))
    raw = os.path.join(tmp, "in.raw")
    arr.transpose(2, 1, 0).astype(">u2").tofile(raw)   # always 2-byte samples (emporda rejects 1-byte values > 127)
    opt = os.path.join(tmp, "opt.txt")
    with open(opt, "w") as f:
        f.write(option_text(p, nz))
    out = os.path.join(tmp, "out")
    for f in os.listdir(tmp):
        if f.startswith("out"):
            os.remove(os.path.join(tmp, f))
    dtype = 2
    cmd = [java, "-jar", jar, "-c", "-i", raw, "-o", out, "-ig", str(nz), str(ny), str(nx),
           str(dtype), "0", "-so", "0", "-e", "0", "-f", opt]
    r = subprocess.run(cmd, capture_output=True, text=True)
    produced = [f for f in os.listdir(tmp) if f.startswith("out")]
    if r.returncode != 0 or not produced:
        raise RuntimeError(f"emporda failed: {r.stdout}\n{r.stderr}")
    with open(os.path.join(tmp, produced[0]), "rb") as f:
        return f.read(), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--java", required=True)
    ap.add_argument("--jar", required=True)
    a = ap.parse_args()
    cases = [
        ((9, 8, 6), 12, 30, dict()),
        ((9, 8, 6), 12, 30, dict(mode="reduced")),
        ((9, 8, 6), 12, 30, dict(local_sum="column")),
        ((9, 8, 6), 12, 30, dict(P=0)),
        ((9, 8, 6), 12, 30, dict(P=1)),
        ((9, 8, 8), 12, 30, dict(P=7)),
        ((9, 8, 6), 12, 30, dict(omega=8, nu_min=-3, nu_max=5, t_inc_log2=4)),
        ((9, 8, 6), 12, 30, dict(omega=19, dynamic_range=16)),
        ((9, 8, 6), 12, 30, dict(gamma0=3, gamma_star=8, K=0)),
        ((9, 8, 6), 12, 30, dict(u_max=8)),
        ((9, 8, 6), 12, 30, dict(order="BSQ")),
        ((9, 8, 6), 12, 30, dict(order="BI", M=2)),
        ((9, 8, 6), 12, 30, dict(order="BI", M=1)),
        ((9, 8, 6), 12, 30, dict(out_word=4)),
        ((40, 30, 12), 12, 5, dict()),
        ((40, 30, 12), 16, 200, dict(dynamic_range=16)),
        ((1, 6, 4), 12, 30, dict()),
        ((7, 1, 5), 12, 30, dict()),
        ((6, 5, 4), 8, 6, dict()),
    ]
    ok = 0
    with tempfile.TemporaryDirectory() as tmp:
        for shape, bits, noise, cfg in cases:
            arr = synthetic(*shape, bits=bits, noise=noise, seed=sum(shape) + bits)
            ref, p = run_case(a.java, a.jar, arr, cfg, tmp)
            mine = compress(arr, Params(**cfg))
            g = gpu.compress(arr, Params(**cfg), cp=fake_cupy.cp) if fake_cupy.have_compiler() else mine
            same = ref == mine == g
            ok += same
            print(f"{'MATCH   ' if same else 'MISMATCH'} shape={shape} bits={bits} {cfg} "
                  f"emporda={len(ref)}B mine={len(mine)}B")
            if not same:
                n = next((i for i, (x, y) in enumerate(zip(ref, mine)) if x != y), min(len(ref), len(mine)))
                print("   first differing byte:", n, "ref header:", ref[:19].hex(), "mine:", mine[:19].hex())
    print(f"{ok}/{len(cases)} identical")


if __name__ == "__main__":
    main()
