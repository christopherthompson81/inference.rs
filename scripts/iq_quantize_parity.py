#!/usr/bin/env python3
"""Our quantizers against ggml's: the same rows (and imatrix) through `ggml_quantize_chunk` in a llama.cpp
(libggml-base) or ik_llama.cpp (libggml, for the IQ*_K types) build and through the `quantize_rows` example, compared
byte for byte.

Usage: scripts/iq_quantize_parity.py <build lib dir> [type ...]   (default: iq4_nl iq4_xs; iq4_ks needs ik_llama.cpp)
Against ik_llama.cpp's build ours runs its quantizer (`Quantizer::IkLlama`), against llama.cpp's ggml's.
  e.g. q4_k q6_k for the k-quants
"""

import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

TYPES = {
    "q4_0": 2,
    "q4_1": 3,
    "q5_0": 6,
    "q5_1": 7,
    "q8_0": 8,
    "q2_k": 10,
    "q3_k": 11,
    "q4_k": 12,
    "q5_k": 13,
    "q6_k": 14,
    "iq2_xxs": 16,
    "iq2_xs": 17,
    "iq3_xxs": 18,
    "iq1_s": 19,
    "iq4_nl": 20,
    "iq3_s": 21,
    "iq2_s": 22,
    "iq4_xs": 23,
    "iq1_m": 29,
    "mxfp4": 39,
    "nvfp4": 40,
    "iq4_ks": 144,
    "iq4_kss": 146,
    "iq4_k": 139,
    "iq5_k": 140,
    "iq6_k": 141,
    "iq2_k": 137,
    "iq3_k": 138,
    "iq2_ks": 145,
    "iq5_ks": 152,
    "iq3_ks": 156,
    "iq2_kl": 157,
    "iq2_kt": 153,
    "iq3_kt": 154,
    "iq4_kt": 155,
    "iq1_kt": 158,
}
DEFAULT_TYPES = ["iq4_nl", "iq4_xs"]
# ggml_quantize_requires_imatrix: ggml aborts on these without one
REQUIRES_IMATRIX = {"iq2_xxs", "iq2_xs", "iq1_s"}
# ik_llama.cpp's quantize passes a zeroed `quantize_user_data`, which picks IQ2_KS's fast path; NULL picks the slow one
USER_DATA = (ctypes.c_bool * 2)()
ROWS, COLS = 64, 4096
INIT_MEM = 1 << 20


class InitParams(ctypes.Structure):
    _fields_ = [("mem_size", ctypes.c_size_t), ("mem_buffer", ctypes.c_void_p), ("no_alloc", ctypes.c_bool)]
SEED = 0


def ggml(lib_dir):
    names = [
        n
        for n in ("libggml-base.so", "libggml.so")
        if os.path.exists(os.path.join(lib_dir, n))
    ]
    if not names:
        sys.exit(f"no libggml-base.so or libggml.so in {lib_dir}")
    lib = ctypes.CDLL(os.path.join(lib_dir, names[0]))
    # ik_llama.cpp's build is the one with libggml.so; ours follows its quantizer there
    lib.ik = names[0] == "libggml.so"
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.ggml_row_size.restype = ctypes.c_size_t
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    # ik_llama.cpp's quantizers read fp16 through a table `ggml_init` fills; unfilled, every scale reads as 0
    lib.ggml_init.restype = ctypes.c_void_p
    lib.ggml_init.argtypes = [InitParams]
    lib.ggml_free.argtypes = [ctypes.c_void_p]
    lib.ggml_free(lib.ggml_init(InitParams(INIT_MEM, None, False)))
    return lib


def main():
    lib = ggml(sys.argv[1])
    types = sys.argv[2:] or DEFAULT_TYPES
    rng = np.random.default_rng(SEED)
    # weights with outliers and a skewed imatrix, as real layers have
    x = (
        rng.standard_normal((ROWS, COLS))
        * rng.choice([0.02, 0.2], size=(ROWS, COLS), p=[0.95, 0.05])
    ).astype(np.float32)
    imatrix = (rng.gamma(0.5, 2.0, COLS)).astype(np.float32)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run(
        ["cargo", "build", "-q", "-p", "inference-quant", "--example", "quantize_rows"],
        cwd=root,
        check=True,
    )
    example = os.path.join(root, "target", "debug", "examples", "quantize_rows")
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        values, weights = os.path.join(tmp, "x.f32"), os.path.join(tmp, "w.f32")
        x.tofile(values)
        imatrix.tofile(weights)
        for name in types:
            ty = TYPES[name]
            for label, w in (("plain", None), ("imatrix", imatrix)):
                if w is None and name in REQUIRES_IMATRIX:
                    continue
                out = np.zeros(lib.ggml_row_size(ty, COLS) * ROWS, dtype=np.uint8)
                lib.ggml_quantize_chunk(
                    ty,
                    x.ctypes.data,
                    out.ctypes.data,
                    0,
                    ROWS,
                    COLS,
                    None if w is None else w.ctypes.data,
                    ctypes.addressof(USER_DATA),
                )
                ours_path = os.path.join(tmp, f"{name}.bin")
                subprocess.run(
                    [
                        example,
                        str(ty),
                        str(COLS),
                        values,
                        "-" if w is None else weights,
                        ours_path,
                    ]
                    + (["ik"] if lib.ik else []),
                    check=True,
                )
                ours = np.fromfile(ours_path, dtype=np.uint8)
                differ = int((ours != out).sum()) if ours.size == out.size else -1
                print(f"{name:7s} {label:8s} bytes {out.size}  differing {differ}")
                failed |= differ != 0
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
