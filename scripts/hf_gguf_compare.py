#!/usr/bin/env python3
"""Compare two GGUFs as a converter's parity check: metadata keys in order with their types and values, then each
tensor's name, type, dims and bytes. The model-card keys llama.cpp derives from a README (name, license, tags, base
models) are left out.

F32 tensors computed through an exp (Mamba's `ssm_a`) may differ by one ulp: llama.cpp's come from torch's CPU exp,
MKL's or SLEEF's by build and machine, where the native converter rounds correctly.

usage: hf_gguf_compare.py <reference.gguf> <candidate.gguf>    exits 1 on any difference
"""

import os
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

TYPES = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32", 7: "bool", 8: "str", 9: "arr", 10: "u64",
         11: "i64", 12: "f64"}
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
CARD_KEYS = ("general.name", "general.basename", "general.size_label", "general.license", "general.base_model",
             "general.tags", "general.finetune", "general.version", "general.organization", "general.languages",
             "general.datasets", "general.repo_url", "general.description", "general.author", "general.quantized_by",
             "general.url", "general.doi", "general.uuid", "general.source")
# GGML block sizes (elements, bytes) for the float types a conversion writes
TYPE_SIZE = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 39: (32, 17)}
CHUNK = 1 << 24
ULP_TENSORS = re.compile(r"\.ssm_a$")
F32 = 0
WORKERS = min(16, os.cpu_count() or 1)


def rd(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def rstr(f):
    return f.read(rd(f, "<Q")).decode("utf-8", "replace")


def rval(f, t):
    if t == 8:
        return rstr(f)
    if t == 9:
        et = rd(f, "<I")
        n = rd(f, "<Q")
        return (TYPES[et], [rval(f, et) for _ in range(n)])
    return rd(f, FMT[t])


def header(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF", path
    rd(f, "<I")
    nt = rd(f, "<Q")
    nk = rd(f, "<Q")
    meta = []
    for _ in range(nk):
        k = rstr(f)
        t = rd(f, "<I")
        meta.append((k, TYPES[t], rval(f, t)))
    tensors = []
    for _ in range(nt):
        name = rstr(f)
        dims = [rd(f, "<Q") for _ in range(rd(f, "<I"))]
        tensors.append((name, rd(f, "<I"), dims, rd(f, "<Q")))
    align = next((v for k, _, v in meta if k == "general.alignment"), 32)
    data = (f.tell() + align - 1) // align * align
    return f, meta, tensors, data


def nbytes(ggml, dims):
    block, size = TYPE_SIZE[ggml]
    n = 1
    for d in dims:
        n *= d
    return n // block * size


def same_bytes(fa, a, fb, b, length):
    fa.seek(a)
    fb.seek(b)
    while length:
        n = min(CHUNK, length)
        if fa.read(n) != fb.read(n):
            return False
        length -= n
    return True


def compare_tensor(path_a, path_b, name, ggml, a, b, length):
    """(name, whether it matches, (values one ulp apart, values checked for ulps))"""
    with open(path_a, "rb") as fa, open(path_b, "rb") as fb:
        if same_bytes(fa, a, fb, b, length):
            return name, True, (0, 0)
        if ggml == F32 and ULP_TENSORS.search(name):
            ulps = np.abs(read_i32(fa, a, length) - read_i32(fb, b, length))
            return name, bool(ulps.max() <= 1), (int((ulps > 0).sum()), len(ulps))
        return name, False, (0, 0)


def read_i32(f, start, length):
    f.seek(start)
    return np.frombuffer(f.read(length), dtype=np.int32).astype(np.int64)


def show(v):
    if isinstance(v, tuple):
        et, items = v
        return f"arr[{et}] n={len(items)}"
    return repr(v)[:120]


def main():
    fa, ma, ta, da = header(sys.argv[1])
    fb, mb, tb, db = header(sys.argv[2])
    diffs = 0
    ma = [m for m in ma if not m[0].startswith(CARD_KEYS)]
    mb = [m for m in mb if not m[0].startswith(CARD_KEYS)]
    if [m[0] for m in ma] != [m[0] for m in mb]:
        diffs += 1
        print("metadata keys differ in set or order:")
        for i in range(max(len(ma), len(mb))):
            a = ma[i][0] if i < len(ma) else "-"
            b = mb[i][0] if i < len(mb) else "-"
            if a != b:
                print(f"  {i}: {a} | {b}")
    bk = {k: (t, v) for k, t, v in mb}
    for k, t, v in ma:
        if k in bk and bk[k] != (t, v):
            diffs += 1
            bt, bv = bk[k]
            if isinstance(v, tuple) and isinstance(bv, tuple) and len(v[1]) == len(bv[1]):
                first = next(i for i, (x, y) in enumerate(zip(v[1], bv[1])) if x != y) if v[0] == bv[0] else None
                print(f"  {k}: {t} {v[0]} | {bt} {bv[0]}, first differing item {first}: "
                      f"{show(v[1][first]) if first is not None else ''} | {show(bv[1][first]) if first is not None else ''}")
            else:
                print(f"  {k}: {t} {show(v)} | {bt} {show(bv)}")
    if [t[0] for t in ta] != [t[0] for t in tb]:
        diffs += 1
        print("tensor names differ in set or order")
        for i in range(max(len(ta), len(tb))):
            a = ta[i][0] if i < len(ta) else "-"
            b = tb[i][0] if i < len(tb) else "-"
            if a != b:
                print(f"  {i}: {a} | {b}")
                break
    tbn = {t[0]: t for t in tb}
    pairs = []
    for name, ggml, dims, off in ta:
        if name not in tbn:
            continue
        _, bggml, bdims, boff = tbn[name]
        if (ggml, dims) != (bggml, bdims):
            diffs += 1
            print(f"  {name}: type {ggml} dims {dims} | type {bggml} dims {bdims}")
            continue
        pairs.append((name, ggml, da + off, db + boff, nbytes(ggml, dims)))
    # one tensor a task, the largest first; reads release the GIL, so the drive's queue stays full
    pairs.sort(key=lambda p: -p[4])
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(lambda p: compare_tensor(sys.argv[1], sys.argv[2], *p), pairs))
    ulp_values = [0, 0]
    for name, verdict, ulps in sorted(results):
        ulp_values[0] += ulps[0]
        ulp_values[1] += ulps[1]
        if not verdict:
            diffs += 1
            print(f"  {name}: bytes differ")
    if ulp_values[0]:
        print(f"{ulp_values[0]} of {ulp_values[1]} exp-derived values one ulp apart")
    print(f"{len(ma)} metadata keys, {len(ta)} tensors compared: {diffs} differences")
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
