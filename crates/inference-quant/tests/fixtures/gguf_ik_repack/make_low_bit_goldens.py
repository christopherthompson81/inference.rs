#!/usr/bin/env python3
"""Adds Q1_0_G128_R8 and Q2_0_R8 to goldens.json: synthetic rows through ik_llama.cpp's own repack functions.

`python3 make_low_bit_goldens.py <ik_llama.cpp checkout>` compiles `repack_q1_0_g128_r8` and `repack_q2_0` out of the
checkout's iqk_quantize.cpp (it needs one that has Q2_0_R8, type 354). The rows are random codes under finite scales.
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
ROWS, COLS, SCALE_BYTES, CODE_BYTES = 8, 256, 2, 16
# (golden name, base ggml id, repacked ggml id, elements per block, ik's function, its block type)
TYPES = [
    ("Q1_0_R8", 41, 159, 128, "repack_q1_0_g128_r8", "block_q1_0_g128"),
    ("Q2_0_R8", 42, 354, 64, "repack_q2_0", "block_q2_0"),
]
SRC = pathlib.Path(sys.argv[1]) / "ggml"
iqk = (SRC / "src/iqk/iqk_quantize.cpp").read_text()


def function(name):
    return re.search(rf"^(?:static )?void {name}\([^;{{]*\{{.*?^\}}$", iqk, re.M | re.S).group(0)


HARNESS = """
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#define GGML_ASSERT(x) do { if (!(x)) __builtin_trap(); } while (0)
%s
int main() {
    std::vector<char> in(%d), out(in.size());
    if (fread(in.data(), 1, in.size(), stdin) != in.size()) return 1;
    %s(%d, %d, (const %s *)in.data(), (%s_r8 *)out.data(), false);
    fwrite(out.data(), 1, out.size(), stdout);
}
"""

path = ROOT / "goldens.json"
names = [t[0] for t in TYPES]
goldens = [g for g in json.loads(path.read_text()) if g["ty"] not in names]
rng = random.Random(0)
for name, base, repacked, elems, func, block in TYPES:
    blocks = ROWS * COLS // elems
    plain = b"".join(
        struct.pack("<e", rng.uniform(0.001, 0.1)) + rng.randbytes(CODE_BYTES) for _ in range(blocks)
    )
    with tempfile.TemporaryDirectory() as tmp:
        cpp, exe = pathlib.Path(tmp) / "repack.cpp", pathlib.Path(tmp) / "repack"
        cpp.write_text(HARNESS % (function(func), len(plain), func, ROWS, COLS, block, block))
        subprocess.run(["c++", "-std=c++17", "-I", SRC / "src", "-I", SRC / "include", cpp, "-o", exe], check=True)
        packed = subprocess.run([exe], input=plain, stdout=subprocess.PIPE, check=True).stdout
    goldens.append({
        "ty": name,
        "id": repacked,
        "base": base,
        "rows_per_group": ROWS,
        "cols": COLS,
        "plain": base64.b64encode(plain).decode(),
        "repacked": base64.b64encode(packed).decode(),
    })
path.write_text(json.dumps(goldens, indent=1) + "\n")
