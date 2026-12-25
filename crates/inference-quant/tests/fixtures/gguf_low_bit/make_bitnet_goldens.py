#!/usr/bin/env python3
"""Writes bitnet_goldens.json: rows of the bitnet types and the values ik_llama.cpp reads from them.

`python3 make_bitnet_goldens.py <ik_llama.cpp checkout>` compiles its encoders, IQ2_BN's repacking and the three
`dequantize_row_*` out of iqk_quantize.cpp. The rows are synthetic, one of them all zeros; I2_S has no encoder there, so
its codes are drawn at random.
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
SCALE = 2.0015
iqk = (SRC / "src/iqk/iqk_quantize.cpp").read_text()


def function(name):
    return re.search(rf"^void {re.escape(name)}\([^;{{]*\{{.*?^\}}$", iqk, re.M | re.S).group(0)


quantizer = re.search(r"^struct IQ1BNQuantizer \{.*?^\};\n\nconst uint8_t.*?$", iqk, re.M | re.S).group(0)
functions = [
    "IQ1BNQuantizer::pack_1bn",
    "IQ1BNQuantizer::quantize_one_row_1bn",
    "IQ1BNQuantizer::quantize_one_row_2bn",
    "dequantize_row_iq1_bn",
    "dequantize_row_iq2_bn",
    "dequantize_row_ms_i2s",
    "repack_iq2_bn",
]
HARNESS = """
#include <assert.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#define GGML_RESTRICT
#define GGML_ASSERT(x) do { if (!(x)) __builtin_trap(); } while (0)
#define GGML_FP32_TO_FP16(x) _cvtss_sh(x, 0)
#define GGML_FP16_TO_FP32(x) _cvtsh_ss(x)
enum { GGML_TYPE_IQ2_BN };
static size_t ggml_row_size(int, int n) { return 4 + n / 4; }
%s
%s
const int R = %d, C = %d;
int main() {
    std::vector<float> x(R * C), y(R * C);
    std::vector<uint8_t> s(R * C / 4 + 32);
    if (fread(x.data(), 4, x.size(), stdin) != x.size() || fread(s.data(), 1, s.size(), stdin) != s.size()) return 1;
    IQ1BNQuantizer q;
    const size_t n1 = 2 + C / 64 * 13, n2 = 4 + C / 4;
    std::vector<uint8_t> b1(R * n1), b2(R * n2), r4(R * n2);
    for (int r = 0; r < R; ++r) q.quantize_one_row_1bn(&x[r * C], (block_iq1_bn *)&b1[r * n1], C, nullptr);
    for (int r = 0; r < R; ++r) q.quantize_one_row_2bn(&x[r * C], (block_iq2_bn *)&b2[r * n2], C, nullptr);
    repack_iq2_bn(R, C, (const char *)b2.data(), (char *)r4.data(), false);
    auto put = [&](const std::vector<uint8_t> & b) {
        fwrite(b.data(), 1, b.size(), stdout);
        fwrite(y.data(), 4, y.size(), stdout);
    };
    // the reference's decoders leave a row's scale to the matmul
    for (int r = 0; r < R; ++r) {
        ggml_half d;
        memcpy(&d, &b1[r * n1], 2);
        dequantize_row_iq1_bn((const block_iq1_bn *)&b1[r * n1 + 2], &y[r * C], C);
        for (int j = 0; j < C; ++j) y[r * C + j] *= GGML_FP16_TO_FP32(d);
    }
    put(b1);
    for (int r = 0; r < R; ++r) {
        float d;
        memcpy(&d, &b2[r * n2], 4);
        dequantize_row_iq2_bn((const block_iq2_bn *)&b2[r * n2 + 4], &y[r * C], C);
        for (int j = 0; j < C; ++j) y[r * C + j] *= d;
    }
    put(b2);
    put(r4);
    dequantize_row_ms_i2s(s.data(), y.data(), R * C);
    put(s);
}
"""

rng = random.Random(0)
values = []
for row in range(ROWS):
    xs = [rng.uniform(-1, 1) * SCALE for _ in range(COLS)]
    xs[row] = -SCALE
    values += [0.0] * COLS if row == 2 else xs
codes = bytes(sum(rng.randrange(3) << (2 * k) for k in range(4)) for _ in range(ROWS * COLS // 4))
stdin = struct.pack(f"<{len(values)}f", *values) + codes + struct.pack("<f", SCALE) * 8
with tempfile.TemporaryDirectory() as tmp:
    cpp, exe = pathlib.Path(tmp) / "bn.cpp", pathlib.Path(tmp) / "bn"
    cpp.write_text(HARNESS % (quantizer, "\n".join(map(function, functions)), ROWS, COLS))
    flags = ["-std=c++17", "-mf16c", "-I", SRC / "src", "-I", SRC / "include"]
    subprocess.run(["c++", *flags, cpp, "-o", exe], check=True)
    out = subprocess.run([exe], input=stdin, stdout=subprocess.PIPE, check=True).stdout

goldens, at = [], 0
for name, ty, size in [
    ("IQ1_BN", 134, ROWS * (2 + COLS // 64 * 13)),
    ("IQ2_BN", 135, ROWS * (4 + COLS // 4)),
    ("IQ2_BN_R4", 335, ROWS * (4 + COLS // 4)),
    ("I2_S", 36, len(codes) + 32),
]:
    blocks, decoded = out[at : at + size], out[at + size : at + size + 4 * len(values)]
    at += size + 4 * len(values)
    goldens.append({
        "ty": name,
        "id": ty,
        "cols": COLS,
        "stored": base64.b64encode(blocks).decode(),
        "decoded": base64.b64encode(decoded).decode(),
    })
assert at == len(out)
(ROOT / "bitnet_goldens.json").write_text(json.dumps(goldens, indent=1) + "\n")
