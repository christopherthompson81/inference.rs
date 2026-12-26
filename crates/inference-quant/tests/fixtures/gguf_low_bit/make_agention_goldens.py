#!/usr/bin/env python3
"""Writes agention_goldens.json: rows of AgentionAI's trellis types as their files store them, and their values.

`python3 make_agention_goldens.py <ik_llama.cpp checkout>` compiles its `dequantize_row_tq2_t` and `_tqk*` / `_tqp*`
out of ggml-quants.c. The states are drawn at random.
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
ROWS, COLS, BLOCK = 4, 512, 128
# each type's id in a file with `agention.trellis.state_bits`, and a block's bytes of states
TYPES = {
    "TQ2_T": (144, 32),
    "TQK6": (145, 24),
    "TQK7": (146, 28),
    "TQP5": (147, 40),
    "TQP6": (148, 48),
    "TQP7": (149, 56),
}
quants = (SRC / "src/ggml-quants.c").read_text()


def function(name):
    pattern = rf"^(?:static |inline )*(?:void|float|uint32_t) {re.escape(name)}\([^;{{]*\{{.*?^\}}$"
    return re.search(pattern, quants, re.MULTILINE | re.DOTALL).group(0)


functions = [
    "tq2t_lut_val",
    "tq2t_hyb_index",
    "tqk_state",
    "dequantize_row_tqk_impl",
    "tqp_state",
    "dequantize_row_tqp_impl",
    *(f"dequantize_row_{name.lower()}" for name in TYPES),
]
READS = "\n".join(
    f"    rows({2 + size} * (C / {BLOCK}), (reader)dequantize_row_{name.lower()});"
    for name, (_, size) in TYPES.items()
)
HARNESS = """
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-impl.h"
#include <immintrin.h>
#undef GGML_FP16_TO_FP32
#define GGML_FP16_TO_FP32 _cvtsh_ss
%s
enum { R = %d, C = %d };
typedef void (*reader)(const void *, float *, int64_t);
static void rows(size_t bytes, reader read) {
    static uint8_t x[4 * C];
    static float y[C];
    for (int r = 0; r < R; ++r) {
        if (fread(x, 1, bytes, stdin) != bytes) abort();
        read(x, y, C);
        fwrite(y, 4, C, stdout);
    }
}
int main(void) {
%s
}
"""

rng = random.Random(0)


def block(size):
    return struct.pack("<e", rng.uniform(0.0001, 0.001)) + rng.randbytes(size)


stored = {
    name: b"".join(block(size) for _ in range(ROWS * COLS // BLOCK))
    for name, (_, size) in TYPES.items()
}
with tempfile.TemporaryDirectory() as tmp:
    source, exe = pathlib.Path(tmp) / "agention.c", pathlib.Path(tmp) / "agention"
    source.write_text(
        HARNESS % ("\n".join(map(function, functions)), ROWS, COLS, READS)
    )
    flags = ["-O1", "-w", "-mf16c", "-I", SRC / "src", "-I", SRC / "include"]
    subprocess.run(["cc", *flags, source, "-o", exe], check=True)
    out = subprocess.run(
        [exe], input=b"".join(stored.values()), stdout=subprocess.PIPE, check=True
    ).stdout

floats = 4 * ROWS * COLS
assert len(out) == floats * len(stored)
goldens = [
    {
        "ty": name,
        "id": TYPES[name][0],
        "cols": COLS,
        "stored": base64.b64encode(blocks).decode(),
        "decoded": base64.b64encode(out[i * floats : (i + 1) * floats]).decode(),
    }
    for i, (name, blocks) in enumerate(stored.items())
]
(ROOT / "agention_goldens.json").write_text(json.dumps(goldens, indent=1) + "\n")
