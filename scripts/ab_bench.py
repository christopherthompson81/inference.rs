#!/usr/bin/env python3
"""Paired A/B of two `inference` builds on one `inference bench` command, alternated A B B A so neither sits on the
warmer half of the run. A run that exits badly after its table (a crash at exit) keeps its numbers and fails the A/B.

Each run logs the GPU's clocks, temperature, power and throttle reasons before and after it (nvidia-smi, when there
is one), and each build's load facts: its device map, dtype, fused attention, KV cache and window pool. A pair whose
load facts differ is refused, since a different load (a layer on the CPU, a smaller cache) moves the numbers more than
any kernel does (their numbers may differ by 1%, as the KV cache sizes to free VRAM); `--allow-load-diff` runs it
anyway, for a change meant to move them.

A build is a binary (`--a`/`--b`) or a git revision (`--a-rev`/`--b-rev`), built with `scripts/build_cli.sh
<features>` in this checkout (which must be clean) and copied aside.

Pairs run until the decision row (`--decide`, a substring of a bench row's name; Decode by default) is settled: its
per-pair ratio's 99% interval excludes no change, or is within +-`--resolution` percent of it ("no change at this
resolution"), after at least `--min-pairs` and at most `--max-pairs` pairs. `--pairs N` runs exactly N.

On the 3090 the spread is not the clocks (graphics and memory sat at 1950 and 9751 MHz through runs 3.5% apart) nor
the host's cores (pinning changed nothing), nor boost or the power cap (an SM clock locked at 1695 MHz spread decode
as widely and prefill wider): it drifts over minutes, neighbouring runs slow together, which the pairs cancel in part.

Usage: ab_bench.py (--a BIN | --a-rev REV) (--b BIN | --b-rev REV) [--features cuda,vulkan] [--pairs N |
       --min-pairs 3 --max-pairs 8] [--decide Decode] [--resolution 0.5] [--out DIR]
       [--allow-load-diff] -- <inference bench arguments>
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
DEFAULT_MIN_PAIRS = 3
DEFAULT_MAX_PAIRS = 8
DEFAULT_DECIDE = "Decode"
# percent: an interval this close around no change settles the A/B as none
DEFAULT_RESOLUTION = 0.5
# two-sided 99% Student t by degrees of freedom (pairs - 1): 99% rather than 95% since the interval is looked at after
# every pair, and stopping at the first look that excludes no change would otherwise call noise a result
T99 = {
    1: 63.657,
    2: 9.925,
    3: 5.841,
    4: 4.604,
    5: 4.032,
    6: 3.707,
    7: 3.499,
    8: 3.355,
    9: 3.250,
    10: 3.169,
    11: 3.106,
    12: 3.055,
    13: 3.012,
    14: 2.977,
    15: 2.947,
}
T99_LARGE = 2.576
NUMBER = re.compile(r"\d+(?:\.\d+)?")
# a load fact's numbers may differ this much (a fraction) between runs: the desktop's VRAM use moves the KV cache size
LOAD_TOLERANCE = 0.01
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# log lines that say how a build loaded the model, each kept from after its log level
LOAD_FACTS = re.compile(
    r"(Layers \d+-\d+: .*|DType selected is .*|FlashAttention is enabled\.|Allocating \d+ MB for PagedAttention KV .*"
    r"|PagedAttention KV cache type is .*|Sliding-window layers keep .*|available context length is .*)"
)
# a bench table row: test name, then T/s as "mean ± spread"
ROW = re.compile(r"^│\s*(.+?)\s*┆\s*([\d.]+)\s*±\s*([\d.]+)\s*┆")
GPU_QUERY = (
    "clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_event_reasons.active"
)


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
    sm, mem, temp, power, reasons = (
        x.strip() for x in out.stdout.splitlines()[0].split(",")
    )
    return f"{sm} MHz (memory {mem}), {temp} C, {power} W, throttle {reasons}"


def interval(a, b):
    """B's change over A in percent from paired runs: the mean of the per-pair ratios and its 99% half-width."""
    ratios = [(y / x - 1) * 100 for x, y in zip(a, b)]
    mean = statistics.mean(ratios)
    if len(ratios) < 2:
        return mean, float("inf")
    half = (
        T99.get(len(ratios) - 1, T99_LARGE)
        * statistics.stdev(ratios)
        / len(ratios) ** 0.5
    )
    return mean, half


def settled(mean, half, resolution):
    if abs(mean) > half:
        return "B faster" if mean > 0 else "B slower"
    if half <= resolution:
        return f"no change beyond +-{resolution}%"
    return None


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
        [str(binary), "bench", *bench_args],
        capture_output=True,
        text=True,
        check=False,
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
    parser.add_argument("--pairs", type=int, help="exactly this many pairs")
    parser.add_argument("--min-pairs", type=int, default=DEFAULT_MIN_PAIRS)
    parser.add_argument("--max-pairs", type=int, default=DEFAULT_MAX_PAIRS)
    parser.add_argument("--decide", default=DEFAULT_DECIDE)
    parser.add_argument("--resolution", type=float, default=DEFAULT_RESOLUTION)
    parser.add_argument("--out", type=Path, default=Path("target") / "ab_bench")
    parser.add_argument("--allow-load-diff", action="store_true")
    parser.add_argument("bench_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    bench_args = (
        args.bench_args[1:] if args.bench_args[:1] == ["--"] else args.bench_args
    )
    if not bench_args:
        parser.error("give the `inference bench` arguments after --")
    if args.pairs:
        args.min_pairs = args.max_pairs = args.pairs
    args.out.mkdir(parents=True, exist_ok=True)

    builds = {}
    for side in ("a", "b"):
        binary, rev = getattr(args, side), getattr(args, f"{side}_rev")
        builds[side.upper()] = (
            binary.resolve()
            if binary
            else build(rev, args.features, args.out.resolve())
        )

    runs, verdict = compare(args, builds, bench_args)
    report(args, builds, runs, verdict)


def same_load(a, b):
    """Whether two runs' load facts match, their numbers within `LOAD_TOLERANCE` (the KV cache sizes to free VRAM)."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if NUMBER.sub("#", x) != NUMBER.sub("#", y):
            return False
        for u, v in zip(NUMBER.findall(x), NUMBER.findall(y)):
            u, v = float(u), float(v)
            if abs(u - v) > LOAD_TOLERANCE * max(abs(u), abs(v)):
                return False
    return True


def compare(args, builds, bench_args):
    """Runs pairs (A B, then B A, ...) until the decision row settles or `max_pairs`; the runs and the verdict."""
    facts, results, failed = {}, {"A": [], "B": []}, []
    verdict = None
    n = 0
    for pair in range(args.max_pairs):
        for side in ("A", "B") if pair % 2 == 0 else ("B", "A"):
            n += 1
            run_one(args, builds, bench_args, n, side, facts, results, failed)
        decide = next((name for name in results["A"][0] if args.decide in name), None)
        if decide is None:
            sys.exit(
                f"no bench row matches --decide {args.decide!r}: {list(results['A'][0])}"
            )
        a = [r[decide] for r in results["A"]]
        b = [r[decide] for r in results["B"]]
        mean, half = interval(a, b)
        verdict = settled(mean, half, args.resolution)
        print(
            f"  after {pair + 1} pairs, {decide}: B {mean:+.2f}% +-{half:.2f}",
            flush=True,
        )
        if verdict and pair + 1 >= args.min_pairs:
            break
    return (facts, results, failed), (decide, verdict)


def run_one(args, builds, bench_args, n, side, facts, results, failed):
    log = args.out / f"run{n}.{side}.log"
    run_facts, rows, before, after, code = run(builds[side], bench_args, log)
    # a crash after a whole table keeps its numbers, and fails the A/B at the end
    if code != 0:
        failed.append(f"run {n} {side} exited {code} after its table: {log}")
    facts.setdefault(side, run_facts)
    results[side].append(rows)
    summary = ", ".join(f"{name} {tps:.1f}" for name, tps in rows.items())
    print(
        f"run {n} {side}: {summary}"
        + (f"  [GPU before {before}; after {after}]" if before else ""),
        flush=True,
    )
    if (
        len(facts) == 2
        and not same_load(facts["A"], facts["B"])
        and not args.allow_load_diff
    ):
        print("\nthe builds load differently (--allow-load-diff to run anyway):")
        for side_ in ("A", "B"):
            print(f"  {side_} ({builds[side_]}):")
            for fact in facts[side_]:
                print(f"    {fact}")
        sys.exit(1)


def report(args, builds, runs, verdict):
    (facts, results, failed), (decide, settled_as) = runs, verdict
    count = len(results["B"])
    print("\nload facts (both builds):")
    for fact in facts["A"]:
        print(f"  {fact}")
    print(f"\nT/s, mean of {count} pairs (A {builds['A']}, B {builds['B']}):")
    for name in results["A"][0]:
        a = [r[name] for r in results["A"]]
        b = [r[name] for r in results["B"]]
        a, b = a[: len(b)], b[: len(a)]
        wins = sum(y > x for x, y in zip(a, b))
        mean, half = interval(a, b)
        print(
            f"  {name}: A {statistics.mean(a):.1f} {a}, B {statistics.mean(b):.1f} {b}: B {mean:+.1f}% +-{half:.1f} "
            f"(99%), B ahead in {wins} of {len(b)} pairs"
        )
    print(
        f"\n{decide}: {settled_as or f'not settled in {count} pairs at +-{args.resolution}%'}"
    )
    if failed:
        print("\nruns that failed:")
        for line in failed:
            print(f"  {line}")
        sys.exit(1)


if __name__ == "__main__":
    main()
