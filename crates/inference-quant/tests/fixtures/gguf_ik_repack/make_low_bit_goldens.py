#!/usr/bin/env python3
"""Adds the sign, ternary and two-bit types to goldens.json: synthetic rows through ik_llama.cpp's own repack functions.

`python3 make_low_bit_goldens.py <ik_llama.cpp checkout>` compiles them out of the checkout's iqk_quantize.cpp (it needs one
that has PTQ1_0_R8, type 161). The rows are random codes under finite scales.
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
ROWS, COLS = 8, 256
# (golden name, base ggml id, repacked ggml id, elements per block, ik's function, its block type, the block's code bytes)
TYPES = [
    ("Q1_0_R8", 41, 159, 128, "repack_q1_0_g128_r8", "block_q1_0_g128", 16),
    ("Q2_0_R8", 42, 354, 64, "repack_q2_0", "block_q2_0", 16),
    ("PQ2_0_R8", 142, 160, 128, "repack_pq2_0_r8", "block_pq2_0", 32),
    ("PTQ1_0_R8", 143, 161, 128, "repack_ptq1_0_r8", "block_ptq1_0", 26),
    ("IQ2_BN_R4", 135, 335, 64, "repack_iq2_bn", None, 16),
]
SRC = pathlib.Path(sys.argv[1]) / "ggml"
iqk = (SRC / "src/iqk/iqk_quantize.cpp").read_text()


def helpers(name):
    if name == "IQ2_BN_R4":
        return "enum { GGML_TYPE_IQ2_BN };\nstatic size_t ggml_row_size(int, int n) { return 4 + n / 4; }\n"
    if name != "PTQ1_0_R8":
        return ""
    pack = re.search(r"^struct IQ1BNQuantizer \{.*?^\};.*?^void IQ1BNQuantizer::pack_1bn.*?^\}$", iqk, re.M | re.S)
    return pack.group(0) + "\n" + function("dequant_block_ptq1_0") + "\n"


def function(name):
    return re.search(rf"^(?:static |inline )*void {name}\([^;{{]*\{{.*?^\}}$", iqk, re.M | re.S).group(0)


# the bytes of five trits (four, for the last two) that a PTQ1_0 encoder writes
def trits(n):
    return bytes(
        (rng.randrange(243 if at < 24 else 81) * 256 + (242 if at < 24 else 80)) // (243 if at < 24 else 81)
        for at in range(n)
    )


def row_block(name, code_bytes):
    scale = struct.pack("<e", rng.uniform(0.001, 0.1))
    return trits(code_bytes) + scale if name == "PTQ1_0_R8" else scale + rng.randbytes(code_bytes)


# rows of IQ2_BN start with an f32 scale, the other types' blocks hold their own
def plain_rows(name, elems, code_bytes):
    if name == "IQ2_BN_R4":
        return b"".join(
            struct.pack("<f", rng.uniform(0.001, 0.1)) + rng.randbytes(COLS // elems * code_bytes) for _ in range(ROWS)
        )
    return b"".join(row_block(name, code_bytes) for _ in range(ROWS * COLS // elems))


HARNESS = """
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <vector>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#define GGML_RESTRICT
#define GGML_UNUSED(x) (void)(x)
#define GGML_ASSERT(x) do { if (!(x)) __builtin_trap(); } while (0)
%s
int main() {
    std::vector<char> in(%d), out(in.size());
    if (fread(in.data(), 1, in.size(), stdin) != in.size()) return 1;
    const int group = %d;
    const size_t group_bytes = in.size() / %d * group;
    for (size_t at = 0; at < in.size(); at += group_bytes)
        %s(group, %d, (const %s *)(in.data() + at), (%s *)(out.data() + at), false);
    fwrite(out.data(), 1, out.size(), stdout);
}
"""

path = ROOT / "goldens.json"
names = [t[0] for t in TYPES]
goldens = [g for g in json.loads(path.read_text()) if g["ty"] not in names]
rng = random.Random(0)
for name, base, repacked, elems, func, block, code_bytes in TYPES:
    plain = plain_rows(name, elems, code_bytes)
    group = int(name[-1])
    types = (block, f"{block}_r8") if block else ("char", "char")
    with tempfile.TemporaryDirectory() as tmp:
        cpp, exe = pathlib.Path(tmp) / "repack.cpp", pathlib.Path(tmp) / "repack"
        cpp.write_text(HARNESS % (helpers(name) + function(func), len(plain), group, ROWS, func, COLS, *types))
        subprocess.run(["c++", "-std=c++17", "-I", SRC / "src", "-I", SRC / "include", cpp, "-o", exe], check=True)
        packed = subprocess.run([exe], input=plain, stdout=subprocess.PIPE, check=True).stdout
    goldens.append({
        "ty": name,
        "id": repacked,
        "base": base,
        "rows_per_group": group,
        "cols": COLS,
        "plain": base64.b64encode(plain).decode(),
        "repacked": base64.b64encode(packed).decode(),
    })
path.write_text(json.dumps(goldens, indent=1) + "\n")
