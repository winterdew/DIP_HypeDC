"""A numpy-backed stand-in for CuPy, used to test ccsds123/gpu.py without a GPU.

Array functions are forwarded to numpy.  RawKernel does not compile CUDA: the very same kernel
source (ccsds123/kernels.py) is compiled by g++ as ordinary C++ with a tiny shim (blockIdx /
threadIdx globals, atomicOr) and every "thread" of a launch is run one after another.  Because
each launch runs to completion before the next one starts, launch boundaries act as barriers,
exactly as on a GPU.  This checks the kernel *logic* and the host orchestration (layouts, prefix
sums, byte order, wavefront scheduling); it cannot check CUDA-specific behaviour (nvrtc
compilation, warp scheduling, real atomics).
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile

import numpy as np

from ccsds123.kernels import KERNELS

_SHIM = r"""
struct Dim3 { unsigned x; };
static Dim3 blockIdx, blockDim, threadIdx;
#define __global__
#define __device__
#define __restrict__ __restrict
static inline unsigned int atomicOr(unsigned int* a, unsigned int v) { unsigned int o = *a; *a |= v; return o; }
#include "kernels.cu"

#define LAUNCH(CALL) \
    blockDim.x = (unsigned)bdim; \
    for (long long t = 0; t < nthreads; ++t) { \
        blockIdx.x = (unsigned)(t / bdim); threadIdx.x = (unsigned)(t % bdim); CALL; }

extern "C" void emu_predict_encode(long long nthreads, int bdim, const int* s, const int* d,
        unsigned int* cv, unsigned char* cl, const long long* prm) {
    LAUNCH(predict_encode(s, d, cv, cl, prm))
}
extern "C" void emu_pack_bits(long long nthreads, int bdim, const unsigned int* cv, const unsigned char* cl,
        const long long* offs, unsigned int* out, const long long* nptr) {
    LAUNCH(pack_bits(cv, cl, offs, out, nptr))
}
extern "C" void emu_predict_quantize_step(long long nthreads, int bdim, long long k, const int* s, int* rep,
        int* dcen, int* wgt, unsigned int* delta, const long long* abs_lim, const long long* rel_lim,
        const long long* prm) {
    LAUNCH(predict_quantize_step(k, s, rep, dcen, wgt, delta, abs_lim, rel_lim, prm))
}
extern "C" void emu_entropy_codes(long long nthreads, int bdim, const unsigned int* delta,
        unsigned int* cv, unsigned char* cl, const long long* prm) {
    LAUNCH(entropy_codes(delta, cv, cl, prm))
}
"""

_lib = None


def have_compiler() -> bool:
    return shutil.which("g++") is not None


def _load():
    global _lib
    if _lib is None:
        tmp = tempfile.mkdtemp(prefix="emu_cuda_")
        with open(os.path.join(tmp, "kernels.cu"), "w") as f:
            f.write(KERNELS)
        with open(os.path.join(tmp, "emu.cpp"), "w") as f:
            f.write(_SHIM)
        dll = os.path.join(tmp, "emu.dll" if os.name == "nt" else "emu.so")
        subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-o", dll, "emu.cpp"], cwd=tmp, check=True)
        _lib = ctypes.CDLL(dll)
    return _lib


class RawKernel:
    def __init__(self, code, name):
        assert code == KERNELS
        self.name = name
        self.fn = None

    def __call__(self, grid, block, args):
        if self.fn is None:
            self.fn = getattr(_load(), "emu_" + self.name)
            self.fn.restype = None
        bdim = int(block[0])
        cargs = [ctypes.c_longlong(int(grid[0]) * bdim), ctypes.c_int(bdim)]
        for a in args:
            if isinstance(a, np.ndarray):
                assert a.flags["C_CONTIGUOUS"], "kernel arrays must be contiguous"
                cargs.append(a.ctypes.data_as(ctypes.c_void_p))
            elif isinstance(a, (np.integer, int)):
                cargs.append(ctypes.c_longlong(int(a)))
            else:
                raise TypeError(type(a))
        self.fn(*cargs)


class _FakeCupy:
    RawKernel = RawKernel

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def asnumpy(a):
        return np.asarray(a)


cp = _FakeCupy()
