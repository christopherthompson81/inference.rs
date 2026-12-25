#!/usr/bin/env python3
"""Writes goldens.json: rows of synthetic values, the blocks ggml's low-bit encoders make of them and what those decode to.

`python3 make_goldens.py <llama.cpp checkout> <ik_llama.cpp checkout>` compiles `quantize_row_*_ref` and `dequantize_row_*`
out of their ggml-quants.c: PQ2_0's are ik_llama.cpp's, the others llama.cpp's.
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
VALUES = 1024
LLAMA, IK = (pathlib.Path(arg) / "ggml" for arg in sys.argv[1:3])
# (golden name, ggml's function suffix, its block type, the checkout)
TYPES = [
    ("Q2_0", "q2_0", "block_q2_0", LLAMA),
    ("PQ2_0", "pq2_0", "block_pq2_0", IK),
    ("TQ1_0", "tq1_0", "block_tq1_0", LLAMA),
    ("TQ2_0", "tq2_0", "block_tq2_0", LLAMA),
    ("PTQ1_0", "ptq1_0", "block_ptq1_0", LLAMA),
]


def function(quants, name):
    return re.search(rf"^void {name}\([^;{{]*\{{.*?^\}}$", quants, re.M | re.S).group(0)


HARNESS = """
#include <assert.h>
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#define GGML_RESTRICT restrict
#define GGML_FP32_TO_FP16(x) _cvtss_sh(x, 0)
#define GGML_FP16_TO_FP32(x) _cvtsh_ss(x)
#define MAX(a, b) ((a) > (b) ? (a) : (b))
%s
%s
%s
int main(void) {
    static float x[%d], y[%d];
    static %s b[%d];
    if (fread(x, 4, %d, stdin) != %d) return 1;
    quantize_row_%s_ref(x, b, %d);
    dequantize_row_%s(b, y, %d);
    fwrite(b, sizeof(b[0]), %d, stdout);
    fwrite(y, 4, %d, stdout);
}
"""

BLOCK = {"Q2_0": 64, "PQ2_0": 128, "TQ1_0": 256, "TQ2_0": 256, "PTQ1_0": 128}
rng = random.Random(0)
values = [rng.uniform(-1, 1) * 2 ** rng.randint(-3, 3) for _ in range(VALUES)]
values[256:512] = [0.0] * 256
# a maximum its f16 rounds away from, and a value past half of the one but not of the other
values[512:768] = [v * 0.1 for v in values[512:768]]
for at in range(512, 768, 64):
    values[at : at + 2] = [2.0015, 2.0015 * 0.50005]
x = struct.pack(f"<{VALUES}f", *values)

goldens = []
for name, suffix, block, src in TYPES:
    quants = (src / "src/ggml-quants.c").read_text()
    n, per = VALUES, BLOCK[name]
    consts = "".join(f"{m}\n" for m in re.findall(rf"^static const size_t \w*{suffix}_\w+\[.*$", quants, re.M))
    code = HARNESS % (
        consts,
        function(quants, f"quantize_row_{suffix}_ref"),
        function(quants, f"dequantize_row_{suffix}"),
        n, n, block, n // per, n, n, suffix, n, suffix, n, n // per, n,
    )
    with tempfile.TemporaryDirectory() as tmp:
        c, exe = pathlib.Path(tmp) / "low_bit.c", pathlib.Path(tmp) / "low_bit"
        c.write_text(code)
        subprocess.run(["cc", "-O1", "-mf16c", "-I", src / "src", "-I", src / "include", c, "-lm", "-o", exe], check=True)
        out = subprocess.run([exe], input=x, stdout=subprocess.PIPE, check=True).stdout
    goldens.append({
        "ty": name,
        "values": base64.b64encode(x).decode(),
        "blocks": base64.b64encode(out[: -4 * n]).decode(),
        "decoded": base64.b64encode(out[-4 * n :]).decode(),
    })
(ROOT / "goldens.json").write_text(json.dumps(goldens, indent=1) + "\n")
