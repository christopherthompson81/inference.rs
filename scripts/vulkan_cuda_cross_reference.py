#!/usr/bin/env python3
"""Per-category GPU time of one workload on CUDA (an nsys SQLite export) against Vulkan (a VULKAN_KIT_PROFILE log).

Capture the same command on both backends, e.g. `inference bench --format gguf -m <repo> -f <file> --prompt-len 1024
--gen-len 300`:

  nsys profile --cuda-graph-trace=node --trace=cuda --export=sqlite -o cuda <command>
  VULKAN_KIT_PROFILE=1 <command> --vulkan 2> vulkan.log

then `scripts/vulkan_cuda_cross_reference.py cuda.sqlite vulkan.log`. Graph nodes need `--cuda-graph-trace=node`, or
nsys times a replayed graph as one launch. The Vulkan profile's windows are summed, its exit window included. Kernels
fall in the first category whose pattern matches their name and shape; `--rows` lists each side's costliest kernels
per category, CUDA's by grid and block, Vulkan's by declared shape.
"""

import argparse
import re
import sqlite3
import sys
from collections import defaultdict

# first match wins: attention and quantize before matmuls (CUDA's mmvq_gguf_quantize_q8_1), norms before elementwise
# (Vulkan's RmsNorm runs as rows_f32)
CATEGORIES = [
    ("attention", r"flash_attn|fattn|paged_(decode|prefill)|attention|sdpa|softmax"),
    ("quantize", r"quantize"),
    ("matmul", r"mul_mat|mmvq|mmq|mat_vec|mul_mm|gemm|matmul|moe_|mmf"),
    ("norm", r"norm"),
    ("kv write", r"cache_write|reshape_and_cache|kv_"),
    ("copy", r"copy|cast|convert|fill|update|gather|scatter|index"),
    (
        "elementwise",
        r"map_|badd|bmul|bsub|bdiv|affine|unary|binary|gelu|glu|silu|add|mul|rope|where|clamp|exp",
    ),
]
OTHER = "other"
# the Vulkan profile's transfer commands: each spans from the timestamp before it, so one opening a batch holds the
# wait for the work ahead of it (a read-back after a replay); CUDA's copies are memcpys, not kernels
TRANSFER = "transfer"
VULKAN_TRANSFERS = {"copy", "fill", "update"}
ROW_NAME = 34
ROW_SHAPE = 38

# a profile row: kernel, declared shape (maybe empty), dispatches, GPU ms
VULKAN_ROW = re.compile(r"^  (\S+)\s+(.*?)\s*(\d+) dispatches\s+([\d.]+) ms")
VULKAN_WINDOW = re.compile(r"^vulkan profile (over|at exit)")


def category(text):
    lower = text.lower()
    for name, pattern in CATEGORIES:
        if re.search(pattern, lower):
            return name
    return OTHER


def cuda_kernels(path):
    db = sqlite3.connect(path)
    query = """select s.value, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ, count(*), sum(k.end - k.start)
               from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName group by 1, 2, 3, 4, 5, 6, 7"""
    kernels = {}
    for name, gx, gy, gz, bx, by, bz, count, ns in db.execute(query):
        kernels[(name, f"grid {gx}x{gy}x{gz} block {bx}x{by}x{bz}")] = (count, ns / 1e6)
    return kernels


def vulkan_kernels(path):
    kernels = defaultdict(lambda: [0, 0.0])
    windows = 0
    within = False
    with open(path, errors="replace") as log:
        for line in log:
            if VULKAN_WINDOW.match(line):
                windows += 1
                within = True
                continue
            if not line.startswith("  "):
                within = False
                continue
            row = VULKAN_ROW.match(line) if within else None
            if row:
                kernel = kernels[(row[1], row[2])]
                kernel[0] += int(row[3])
                kernel[1] += float(row[4])
    if windows == 0:
        sys.exit(f"{path}: no profile windows (run with VULKAN_KIT_PROFILE=1)")
    return {key: tuple(value) for key, value in kernels.items()}, windows


def by_category(kernels, transfers=frozenset()):
    totals = defaultdict(lambda: [0, 0.0])
    rows = defaultdict(list)
    for (name, shape), (count, ms) in kernels.items():
        group = TRANSFER if name in transfers else category(f"{name} {shape}")
        totals[group][0] += count
        totals[group][1] += ms
        rows[group].append((ms, count, name, shape))
    return totals, rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cuda", help="nsys SQLite export")
    parser.add_argument("vulkan", help="log of the run under VULKAN_KIT_PROFILE")
    parser.add_argument(
        "--rows", type=int, default=0, help="each side's costliest kernels a category"
    )
    args = parser.parse_args()

    cuda = cuda_kernels(args.cuda)
    vulkan, windows = vulkan_kernels(args.vulkan)
    cuda_totals, cuda_rows = by_category(cuda)
    vulkan_totals, vulkan_rows = by_category(vulkan, VULKAN_TRANSFERS)
    cuda_ms = sum(ms for _, ms in cuda.values())
    vulkan_ms = sum(ms for _, ms in vulkan.values())
    print(
        f"CUDA {cuda_ms:.1f} ms in {sum(c for c, _ in cuda.values())} launches; Vulkan {vulkan_ms:.1f} ms in "
        f"{sum(c for c, _ in vulkan.values())} dispatches over {windows} profile windows"
    )
    print(
        f"{'category':<12} {'CUDA ms':>10} {'launches':>9} {'Vulkan ms':>10} {'dispatches':>10} {'Vulkan/CUDA':>12}"
    )
    groups = [name for name, _ in CATEGORIES] + [OTHER, TRANSFER]
    groups.sort(key=lambda g: -max(cuda_totals[g][1], vulkan_totals[g][1]))
    for group in groups:
        c_count, c_ms = cuda_totals[group]
        v_count, v_ms = vulkan_totals[group]
        if c_count == 0 and v_count == 0:
            continue
        ratio = f"{v_ms / c_ms:.2f}x" if c_ms > 0 else "-"
        print(
            f"{group:<12} {c_ms:>10.1f} {c_count:>9} {v_ms:>10.1f} {v_count:>10} {ratio:>12}"
        )
        for side, rows in (("cuda", cuda_rows[group]), ("vulkan", vulkan_rows[group])):
            for ms, count, name, shape in sorted(rows, reverse=True)[: args.rows]:
                print(
                    f"  {side:<6} {name[:ROW_NAME]:<{ROW_NAME}} {shape[:ROW_SHAPE]:<{ROW_SHAPE}} {count:>8} x "
                    f"{ms * 1e3 / count:>9.1f} us = {ms:>9.1f} ms"
                )

    if vulkan_totals[TRANSFER][1] > 0:
        print(
            f"{TRANSFER}: Vulkan transfers span from the timestamp before them, waits included; CUDA's copies are "
            f"memcpys. Kernels alone: CUDA {cuda_ms:.1f} ms, Vulkan {vulkan_ms - vulkan_totals[TRANSFER][1]:.1f} ms"
        )


if __name__ == "__main__":
    main()
