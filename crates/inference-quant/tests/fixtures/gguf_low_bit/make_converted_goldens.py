#!/usr/bin/env python3
"""Writes converted_goldens.json: rows of types that convert while they load, and the values ik_llama.cpp reads from them.

`python3 make_converted_goldens.py <ik_llama.cpp checkout>` compiles the bitnet encoders, IQ2_BN's repacking and the
`dequantize_row_*` out of its iqk_quantize.cpp and ggml-quants.c. The bitnet rows are synthetic, one of them all zeros;
I2_S's codes and the blocks of Q6_0 and IQ4_KS_R16 are drawn at random.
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
# rows of an odd number of 32-value blocks, which IQ4_KS cannot hold
R16_ROWS, R16_COLS = 16, 96
iqk = (SRC / "src/iqk/iqk_quantize.cpp").read_text() + (SRC / "src/ggml-quants.c").read_text()


def function(name):
    return re.search(rf"^(?:static |inline )*void {re.escape(name)}\([^;{{]*\{{.*?^\}}$", iqk, re.M | re.S).group(0)


quantizer = re.search(r"^struct IQ1BNQuantizer \{.*?^\};\n\nconst uint8_t.*?$", iqk, re.M | re.S).group(0)
functions = [
    "IQ1BNQuantizer::pack_1bn",
    "IQ1BNQuantizer::quantize_one_row_1bn",
    "IQ1BNQuantizer::quantize_one_row_2bn",
    "dequantize_row_iq1_bn",
    "dequantize_row_iq2_bn",
    "dequantize_row_ms_i2s",
    "repack_iq2_bn",
    "convert_q6_0",
    "dequantize_row_q6_0",
    "dequantize_row_iq4_ks_r16",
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
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#define GGML_RESTRICT
#define restrict
#define GGML_ASSERT(x) do { if (!(x)) __builtin_trap(); } while (0)
#define GGML_FP32_TO_FP16(x) _cvtss_sh(x, 0)
#define GGML_FP16_TO_FP32(x) _cvtsh_ss(x)
enum { GGML_TYPE_IQ2_BN };
static size_t ggml_row_size(int, int n) { return 4 + n / 4; }
%s
%s
const int R = %d, C = %d, R16 = %d, C16 = %d;
int main() {
    std::vector<float> x(R * C), y(R * C);
    std::vector<uint8_t> s(R * C / 4 + 32);
    std::vector<uint8_t> q6(R * C / 32 * 26), k16(R16 * (4 + C16 / 32 * 17));
    if (fread(x.data(), 4, x.size(), stdin) != x.size()) return 1;
    for (auto * b : {&s, &q6, &k16})
        if (fread(b->data(), 1, b->size(), stdin) != b->size()) return 1;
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
    dequantize_row_q6_0((const block_q6_0 *)q6.data(), y.data(), R * C);
    put(q6);
    y.resize(R16 * C16);
    dequantize_row_iq4_ks_r16((const block_iq4_ks_r16 *)k16.data(), y.data(), R16 * C16);
    put(k16);
}
"""

rng = random.Random(0)
rows = []
for row in range(ROWS):
    xs = [rng.uniform(-1, 1) * SCALE for _ in range(COLS)]
    xs[row] = -SCALE
    rows += [0.0] * COLS if row == 2 else xs
codes = bytes(sum(rng.randrange(3) << (2 * k) for k in range(4)) for _ in range(ROWS * COLS // 4))
i2_s = codes + struct.pack("<f", SCALE) * 8
q6_0 = b"".join(struct.pack("<e", rng.uniform(0.001, 0.1)) + rng.randbytes(24) for _ in range(ROWS * COLS // 32))
r16_scales = struct.pack(f"<{R16_ROWS}f", *(rng.uniform(0.001, 0.01) for _ in range(R16_ROWS)))
r16 = r16_scales + rng.randbytes(R16_COLS // 32 * R16_ROWS * 17)
stdin = struct.pack(f"<{len(rows)}f", *rows) + i2_s + q6_0 + r16
with tempfile.TemporaryDirectory() as tmp:
    cpp, exe = pathlib.Path(tmp) / "bn.cpp", pathlib.Path(tmp) / "bn"
    cpp.write_text(HARNESS % (quantizer, "\n".join(map(function, functions)), ROWS, COLS, R16_ROWS, R16_COLS))
    flags = ["-std=c++17", "-mf16c", "-I", SRC / "src", "-I", SRC / "include"]
    subprocess.run(["c++", *flags, cpp, "-o", exe], check=True)
    out = subprocess.run([exe], input=stdin, stdout=subprocess.PIPE, check=True).stdout

goldens, at = [], 0
for name, ty, cols, size in [
    ("IQ1_BN", 134, COLS, ROWS * (2 + COLS // 64 * 13)),
    ("IQ2_BN", 135, COLS, ROWS * (4 + COLS // 4)),
    ("IQ2_BN_R4", 335, COLS, ROWS * (4 + COLS // 4)),
    ("I2_S", 36, COLS, len(i2_s)),
    ("Q6_0", 133, COLS, len(q6_0)),
    ("IQ4_KS_R16", 345, R16_COLS, len(r16)),
]:
    floats = 4 * (R16_ROWS * R16_COLS if name == "IQ4_KS_R16" else ROWS * COLS)
    blocks, decoded = out[at : at + size], out[at + size : at + size + floats]
    at += size + floats
    goldens.append({
        "ty": name,
        "id": ty,
        "cols": cols,
        "stored": base64.b64encode(blocks).decode(),
        "decoded": base64.b64encode(decoded).decode(),
    })
assert at == len(out)
(ROOT / "converted_goldens.json").write_text(json.dumps(goldens, indent=1) + "\n")
