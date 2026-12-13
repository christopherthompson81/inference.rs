#!/usr/bin/env python3
"""Paired A/B of two `inference` builds on one `inference bench` command, alternated A B B A so neither sits on the
warmer half of the run. A run that exits badly after its table (a crash at exit) keeps its numbers and fails the A/B.

Each run logs the GPU's clocks, temperature, power and throttle reasons before and after it (nvidia-smi, when there
is one), and each build's load facts: its device map, dtype, fused attention, KV cache and window pool. A pair whose
load facts differ is refused, since a different load (a layer on the CPU, a smaller cache) moves the numbers more than
any kernel does; `--allow-load-diff` runs it anyway, for a change meant to move them.

A build is a binary (`--a`/`--b`) or a git revision (`--a-rev`/`--b-rev`), built with `scripts/build_cli.sh
<features>` in this checkout (which must be clean) and copied aside.

Usage: ab_bench.py (--a BIN | --a-rev REV) (--b BIN | --b-rev REV) [--features cuda,vulkan] [--pairs 3]
       [--out DIR] [--allow-load-diff] -- <inference bench arguments>
"""

import argparse
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BUILT_BINARY = REPO / "target" / "debug" / "inference"
DEFAULT_FEATURES = "cuda,vulkan"
DEFAULT_PAIRS = 3
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# log lines that say how a build loaded the model, each kept from after its log level
LOAD_FACTS = re.compile(
    r"(Layers \d+-\d+: .*|DType selected is .*|FlashAttention is enabled\.|Allocating \d+ MB for PagedAttention KV .*"
    r"|PagedAttention KV cache type is .*|Sliding-window layers keep .*|available context length is .*)"
)
# a bench table row: test name, then T/s as "mean ± spread"
ROW = re.compile(r"^│\s*(.+?)\s*┆\s*([\d.]+)\s*±\s*([\d.]+)\s*┆")
GPU_QUERY = "clocks.sm,temperature.gpu,power.draw,clocks_event_reasons.active"


def gpu_state():
    if shutil.which("nvidia-smi") is None:
        return None
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        return None
    sm, temp, power, reasons = (
        x.strip() for x in out.stdout.splitlines()[0].split(",")
    )
    return f"{sm} MHz, {temp} C, {power} W, throttle {reasons}"


def build(rev, features, out):
    if subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip():
        sys.exit(
            "building a revision checks it out: commit or stash this checkout's changes first"
        )
    head = subprocess.run(
        ["git", "symbolic-ref", "-q", "--short", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    if not head:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    sha = subprocess.run(
        ["git", "rev-parse", "--short", rev],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    target = out / f"inference.{sha}"
    try:
        subprocess.run(["git", "checkout", "-q", rev], cwd=REPO, check=True)
        print(f"building {rev} ({sha}) with {features}...", flush=True)
        with open(out / f"build.{sha}.log", "w") as log:
            subprocess.run(
                [str(REPO / "scripts" / "build_cli.sh"), features],
                cwd=REPO,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        shutil.copy2(BUILT_BINARY, target)
    finally:
        subprocess.run(["git", "checkout", "-q", head], cwd=REPO, check=True)
    return target


def run(binary, bench_args, log):
    before = gpu_state()
    out = subprocess.run(
        [str(binary), "bench", *bench_args], capture_output=True, text=True, check=False
    )
    after = gpu_state()
    text = ANSI.sub("", out.stdout + out.stderr)
    log.write_text(text)
    facts = [m.group(1) for line in text.splitlines() if (m := LOAD_FACTS.search(line))]
    rows = {
        m.group(1): float(m.group(2))
        for line in text.splitlines()
        if (m := ROW.match(line))
    }
    if not rows:
        sys.exit(f"no bench table in {log} ({binary} exited {out.returncode})")
    return facts, rows, before, after, out.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for side in ("a", "b"):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument(
            f"--{side}", type=Path, help=f"build {side.upper()}'s binary"
        )
        group.add_argument(
            f"--{side}-rev", help=f"build {side.upper()} from this git revision"
        )
    parser.add_argument("--features", default=DEFAULT_FEATURES)
    parser.add_argument("--pairs", type=int, default=DEFAULT_PAIRS)
    parser.add_argument("--out", type=Path, default=Path("target") / "ab_bench")
    parser.add_argument("--allow-load-diff", action="store_true")
    parser.add_argument("bench_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    bench_args = (
        args.bench_args[1:] if args.bench_args[:1] == ["--"] else args.bench_args
    )
    if not bench_args:
        parser.error("give the `inference bench` arguments after --")
    args.out.mkdir(parents=True, exist_ok=True)

    builds = {}
    for side in ("a", "b"):
        binary, rev = getattr(args, side), getattr(args, f"{side}_rev")
        builds[side.upper()] = (
            binary.resolve()
            if binary
            else build(rev, args.features, args.out.resolve())
        )

    # A B B A ...: each pair's first run alternates
    order = [
        s for i in range(args.pairs) for s in (("A", "B") if i % 2 == 0 else ("B", "A"))
    ]
    facts, results, failed = {}, {"A": [], "B": []}, []
    for n, side in enumerate(order):
        log = args.out / f"run{n + 1}.{side}.log"
        run_facts, rows, before, after, code = run(builds[side], bench_args, log)
        # a crash after a whole table keeps its numbers, and fails the A/B at the end
        if code != 0:
            failed.append(f"run {n + 1} {side} exited {code} after its table: {log}")
        facts.setdefault(side, run_facts)
        results[side].append(rows)
        summary = ", ".join(f"{name} {tps:.1f}" for name, tps in rows.items())
        print(
            f"run {n + 1} {side}: {summary}"
            + (f"  [GPU before {before}; after {after}]" if before else ""),
            flush=True,
        )
        if len(facts) == 2 and facts["A"] != facts["B"] and not args.allow_load_diff:
            print("\nthe builds load differently (--allow-load-diff to run anyway):")
            for side_ in ("A", "B"):
                print(f"  {side_} ({builds[side_]}):")
                for fact in facts[side_]:
                    print(f"    {fact}")
            sys.exit(1)

    print("\nload facts (both builds):")
    for fact in facts["A"]:
        print(f"  {fact}")
    print(f"\nT/s, mean of {args.pairs} (A {builds['A']}, B {builds['B']}):")
    for name in results["A"][0]:
        a = [r[name] for r in results["A"]]
        b = [r[name] for r in results["B"]]
        wins = sum(y > x for x, y in zip(a, b))
        delta = (statistics.mean(b) / statistics.mean(a) - 1) * 100
        print(
            f"  {name}: A {statistics.mean(a):.1f} {a}, B {statistics.mean(b):.1f} {b}: B {delta:+.1f}%, "
            f"B ahead in {wins} of {args.pairs} pairs"
        )
    if failed:
        print("\nruns that failed:")
        for line in failed:
            print(f"  {line}")
        sys.exit(1)


if __name__ == "__main__":
    main()
