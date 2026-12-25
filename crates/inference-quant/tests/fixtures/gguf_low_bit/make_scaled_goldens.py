#!/usr/bin/env python3
"""Writes scaled_goldens.json: rows of the types that keep f32 scales between their codes, and their values.

`python3 make_scaled_goldens.py <ik_llama.cpp checkout>` compiles its `ggml_fp8_e4m3_*_to_fp32_row` and
`dequantize_row_nvfp4_ks` out of ggml.c and iqk_quantize.cpp. Codes and scales are drawn at random, NaN codes left out.
"""
import base64
import json
import pathlib
import random
import re
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).parent
SRC = pathlib.Path(sys.argv[1]) / "ggml"
ROWS, COLS = 4, 256
ggml = (SRC / "src/ggml.c").read_text() + (SRC / "src/iqk/iqk_quantize.cpp").read_text()


def function(name):
    pattern = rf"^(?:static |inline )*(?:void|float) {re.escape(name)}\([^;{{]*\{{.*?^\}}$"
    return re.search(pattern, ggml, re.M | re.S).group(0)


table = re.search(r"^static const float ggml_table_f8_e4m3\[256\] = \{.*?^\};$", ggml, re.M | re.S).group(0)
functions = [
    "ggml_fp8_e4m3_to_fp32_row",
    "ggml_fp8_e4m3_ks_to_fp32_row",
    "ggml_fp8_e4m3_b128_to_fp32_row",
    "nvfp4_scale",
    "dequantize_nvfp4_blocks",
    "dequantize_row_nvfp4_ks",
]
HARNESS = """
#include <assert.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-impl.h"
struct traits { size_t row_meta_size; };
#define ggml_internal_get_type_traits(type) traits{16}
%s
%s
int main() {
    const int R = %d, C = %d;
    std::vector<float> y(C);
    std::vector<uint8_t> x;
    auto rows = [&](size_t bytes, void (*read)(const void *, float *, int64_t)) {
        x.resize(bytes);
        for (int r = 0; r < R; ++r) {
            if (fread(x.data(), 1, bytes, stdin) != bytes) __builtin_trap();
            read(x.data(), y.data(), C);
            fwrite(y.data(), 4, C, stdout);
        }
    };
    rows(4 + C / 64 * 36, [](const void * x, float * y, int64_t k) {
        dequantize_row_nvfp4_ks((const block_nvfp4 *)x, y, k);
    });
    rows(16 + C, ggml_fp8_e4m3_ks_to_fp32_row);
    rows(C / 128 * 132, ggml_fp8_e4m3_b128_to_fp32_row);
}
"""

rng = random.Random(0)


def scale():
    return struct.pack("<f", rng.uniform(0.0001, 0.001))


def codes(n):
    return bytes(rng.choice([b for b in range(256) if b & 0x7F != 0x7F]) for _ in range(n))


def nvfp4_block():
    return bytes(rng.randrange(0x7F) for _ in range(4)) + rng.randbytes(32)


stored = {
    "NVFP4_KS": b"".join(scale() + b"".join(nvfp4_block() for _ in range(COLS // 64)) for _ in range(ROWS)),
    "F8_E4M3_KS": b"".join(scale() + bytes(12) + codes(COLS) for _ in range(ROWS)),
    "F8_E4M3_B128": b"".join(scale() + codes(128) for _ in range(ROWS * COLS // 128)),
}
with tempfile.TemporaryDirectory() as tmp:
    cpp, exe = pathlib.Path(tmp) / "scaled.cpp", pathlib.Path(tmp) / "scaled"
    cpp.write_text(HARNESS % (table, "\n".join(map(function, functions)), ROWS, COLS))
    flags = ["-std=c++17", "-O1", "-fpermissive", "-w", "-mf16c", "-I", SRC / "src", "-I", SRC / "include"]
    subprocess.run(["c++", *flags, cpp, "-o", exe], check=True)
    out = subprocess.run([exe], input=b"".join(stored.values()), stdout=subprocess.PIPE, check=True).stdout

floats = 4 * ROWS * COLS
assert len(out) == floats * len(stored)
goldens = [
    {
        "ty": name,
        "id": 168 + i,
        "cols": COLS,
        "stored": base64.b64encode(blocks).decode(),
        "decoded": base64.b64encode(out[i * floats : (i + 1) * floats]).decode(),
    }
    for i, (name, blocks) in enumerate(stored.items())
]
(ROOT / "scaled_goldens.json").write_text(json.dumps(goldens, indent=1) + "\n")
