#!/usr/bin/env python3
"""Per-step Vulkan kernel times from a VULKAN_KIT_PROFILE_STEPS file, and the difference between two sets of steps.

Run with VULKAN_KIT_PROFILE=1 (or =batches, which times whole batches only and barely perturbs the GPU) and
VULKAN_KIT_PROFILE_STEPS=steps.jsonl; the engine marks each step (a prompt chunk, a decode step). Then:

  vulkan_profile_steps.py steps.jsonl                     # one row a step: label, GPU busy and kernel ms
  vulkan_profile_steps.py steps.jsonl --diff 3 9          # step 3's kernels against step 9's, most changed first
  vulkan_profile_steps.py steps.jsonl --diff 3 9-14 --label prompt
                                                          # against the mean of steps 9-14, prompt steps only
  vulkan_profile_steps.py a.jsonl --diff 3 3 --base b.jsonl
                                                          # step 3 of one run against step 3 of another
"""

import argparse
import json
import sys
from collections import defaultdict

DIFF_ROWS = 25


def load(path):
    marks = {}
    steps = defaultdict(
        lambda: {
            "busy_ns": 0.0,
            "batches": 0,
            "gpu_ns": 0.0,
            "dispatches": 0,
            "kernels": defaultdict(lambda: [0, 0.0]),
        }
    )
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if "mark" in row:
                marks[row["mark"]] = row
                continue
            step = steps[row["step"]]
            step["busy_ns"] += row["busy_ns"]
            step["batches"] += row["batches"]
            step["gpu_ns"] += row["gpu_ns"]
            step["dispatches"] += row["dispatches"]
            for name, shape, count, ns in row["kernels"]:
                k = step["kernels"][(name, shape)]
                k[0] += count
                k[1] += ns
    return marks, steps


def parse_steps(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def selected(marks, steps, spec, label):
    picked = [s for s in parse_steps(spec) if s in steps]
    if label:
        picked = [
            s for s in picked if marks.get(s, {}).get("label", "").startswith(label)
        ]
    if not picked:
        sys.exit(
            f"no profiled steps in {spec}" + (f" labelled {label}" if label else "")
        )
    return picked


def mean_kernels(steps, picked):
    total = defaultdict(lambda: [0.0, 0.0])
    for s in picked:
        for key, (count, ns) in steps[s]["kernels"].items():
            total[key][0] += count / len(picked)
            total[key][1] += ns / len(picked)
    return total


def listing(marks, steps, label):
    # busy: each batch's first to last timestamp (every profile mode); gpu: the dispatches' own times (per dispatch)
    print(
        f"{'step':>5} {'busy ms':>9} {'batches':>7} {'gpu ms':>9} {'dispatches':>10} {'host s':>8}  label"
    )
    for s in sorted(steps):
        mark = marks.get(s, {})
        if label and not mark.get("label", "").startswith(label):
            continue
        host = mark.get("host_us")
        host = f"{host / 1e6:8.3f}" if host is not None else " " * 8
        st = steps[s]
        print(
            f"{s:>5} {st['busy_ns'] / 1e6:9.2f} {st['batches']:>7} {st['gpu_ns'] / 1e6:9.2f} {st['dispatches']:>10} "
            f"{host}  {mark.get('label', '')}"
        )


def diff(a, b, a_name, b_name, rows):
    keys = set(a) | set(b)
    lines = []
    for key in keys:
        ca, na = a.get(key, (0, 0.0))
        cb, nb = b.get(key, (0, 0.0))
        lines.append((na - nb, key, ca, na, cb, nb))
    lines.sort(key=lambda r: -abs(r[0]))
    ta = sum(v[1] for v in a.values())
    tb = sum(v[1] for v in b.values())
    print(
        f"{a_name}: {ta / 1e6:.2f} ms GPU, {b_name}: {tb / 1e6:.2f} ms, change {(ta - tb) / 1e6:+.2f} ms"
    )
    print(
        f"{'change us':>10} {'a us':>10} {'b us':>10} {'a n':>7} {'b n':>7}  kernel  shape"
    )
    for delta, (name, shape), ca, na, cb, nb in lines[:rows]:
        print(
            f"{delta / 1e3:+10.1f} {na / 1e3:10.1f} {nb / 1e3:10.1f} {ca:7.0f} {cb:7.0f}  {name}  {shape}"
        )
    if len(lines) > rows:
        rest = sum(r[0] for r in lines[rows:])
        print(f"{rest / 1e3:+10.1f} in the other {len(lines) - rows} kernels")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("steps_file")
    ap.add_argument(
        "--diff",
        nargs=2,
        metavar=("A", "B"),
        help="steps (n, a-b, or a list) to compare, A against B",
    )
    ap.add_argument("--base", help="another steps file B's steps come from")
    ap.add_argument(
        "--label", help="only steps whose label starts with this (prompt, decode)"
    )
    ap.add_argument("--rows", type=int, default=DIFF_ROWS)
    args = ap.parse_args()
    marks, steps = load(args.steps_file)
    if not args.diff:
        listing(marks, steps, args.label)
        return
    a_marks, a_steps = marks, steps
    b_marks, b_steps = load(args.base) if args.base else (marks, steps)
    a_pick = selected(a_marks, a_steps, args.diff[0], args.label)
    b_pick = selected(b_marks, b_steps, args.diff[1], args.label)
    diff(
        mean_kernels(a_steps, a_pick),
        mean_kernels(b_steps, b_pick),
        f"A (steps {args.diff[0]}, {len(a_pick)})",
        f"B (steps {args.diff[1]}, {len(b_pick)})",
        args.rows,
    )


if __name__ == "__main__":
    main()
