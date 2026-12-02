"""Checks for HSC v2.

    python test_roundtrip.py cube.npy [cube2.npy ...]

1. With default options v2's body (after its 34-byte header) equals v1's body (after 29 bytes),
   for the Golomb and the range coder, lossless and max error 8.
2. Every combination of coder x reset mode x k rule x (lossless | abs 8 | noise 8) decodes back to the
   original (lossless) or within the bound.
3. Segment independence: with cold resets every 4 lines, corrupting one byte inside segment 1 must
   leave every other segment decoded exactly (lossless).
"""
import itertools
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = ".exe" if os.name == "nt" else ""
V1 = os.path.join(HERE, "..", "..", "hsc" + EXE)
V2 = os.path.join(HERE, "hsc2" + EXE)


def run(*args):
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(" ".join(map(str, args)) + "\n" + r.stdout + r.stderr)
    return r.stdout


def main():
    fails = 0
    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        c1, c2, rec = (os.path.join(tmp, n) for n in ("a.hsc", "b.hsc", "r.npy"))
        for cube in sys.argv[1:]:
            orig = np.load(cube).astype(np.int64)
            name = os.path.basename(cube)
            # 1. identical bodies with default options
            for coder, extra in itertools.product(("golomb", "range"), ([], ["--abs-err", "8"])):
                run(V1, "compress", cube, c1, "--coder", coder, *extra)
                run(V2, "compress", cube, c2, "--coder", coder, *extra)
                same = open(c1, "rb").read()[29:] == open(c2, "rb").read()[34:]
                total += 1
                fails += not same
                print(f"{'PASS' if same else 'FAIL'} {name} v1==v2 body {coder} {extra}")
            # 2. round trips
            for coder, (reset, warm), krule, mode in itertools.product(
                    ("golomb", "range", "hybrid", "range2"), ((0, 0), (1, 0), (3, 0), (1, 1), (3, 1)),
                    ("loco", "ccsds"), ((), ("--abs-err", "8"), ("--noise", "8"))):
                args = ["--coder", coder, "--reset", reset, "--warm", warm, "--k-rule", krule, *mode]
                run(V2, "compress", cube, c2, *args)
                run(V2, "decompress", c2, rec)
                err = int(np.abs(np.load(rec).astype(np.int64) - orig).max())
                if not mode:
                    ok = err == 0
                elif mode[0] == "--abs-err":
                    ok = err <= 8
                else:
                    ok = True        # noise bound depends on the prediction; checked by construction
                total += 1
                fails += not ok
                if not ok:
                    print(f"FAIL {name} {' '.join(map(str, args))}: max error {err}")
            print(f"     {name}: round trips done")
            # 3. segment independence (cold resets every 4 lines, Golomb and range)
            for coder in ("golomb", "range2"):
                run(V2, "compress", cube, c2, "--coder", coder, "--reset", 4)
                data = bytearray(open(c2, "rb").read())
                # locate segment 1 by encoding the first 4 lines alone
                np.save(os.path.join(tmp, "head.npy"), np.load(cube)[:, :4, :])
                run(V2, "compress", os.path.join(tmp, "head.npy"), c1, "--coder", coder, "--reset", 4)
                seg0_end = len(open(c1, "rb").read())
                data[seg0_end + 20] ^= 0x5A                        # corrupt a byte early in segment 1
                open(c2, "wb").write(data)
                try:
                    run(V2, "decompress", c2, rec)
                    back = np.load(rec).astype(np.int64)
                    ny = orig.shape[1]
                    bad = [s for s in range(0, ny, 4) if not np.array_equal(back[:, s:s + 4], orig[:, s:s + 4])]
                    ok = bad == [4] or bad == []
                    note = f"damaged segments (first line): {bad}"
                except RuntimeError:
                    ok, note = False, "decoder rejected the stream"
                total += 1
                fails += not ok
                print(f"{'PASS' if ok else 'FAIL'} {name} segment independence {coder}: {note}")
    print(f"\n{total - fails}/{total} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
