#!/usr/bin/env python3
"""The cargo runner of scripts/deep_checks.sh --metal-bounds: runs a test binary under Metal's validation and fails it on
what Metal reports, such as a kernel's access past a buffer. Metal only logs these, and a test's results may still match.

Usage: metal_bounds.py <test binary> [args...]    as CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER
       metal_bounds.py --summary <dir>            prints what the runs that wrote to <dir> reported
"""
import collections
import json
import os
import re
import signal
import subprocess
import sys
import tempfile

# a directory each run leaves its reports in
REPORTS_ENV = "INFERENCE_METAL_BOUNDS_REPORTS"
# set for the tests that go past a buffer on purpose, which fail when Metal reports nothing
EXPECT_ENV = "INFERENCE_METAL_BOUNDS_EXPECT"
VALIDATION = {
    # the device layer's pool rounds sizes up, and an overrun inside that room goes unseen
    "INFERENCE_RS_METAL_EXACT_BUFFERS": "1",
    "MTL_SHADER_VALIDATION": "1",
    "MTL_SHADER_VALIDATION_REPORT_TO_STDERR": "1",
    "MTL_DEBUG_LAYER": "1",
    # the default aborts at the first error, which would hide the rest of a matrix
    "MTL_DEBUG_LAYER_ERROR_MODE": "nslog",
}

ACCESS = re.compile(r'^Invalid (?P<kind>.+?) at offset (?P<offset>\d+), executing kernel function: "(?P<kernel>[^"]*)"')
LENGTH = re.compile(r"^buffer: .*?length:(\d+)")
FRAME = re.compile(r"^\s*\* frame #0: (.*)")
# an API error, from NSLog: the time, the process and the message
API = re.compile(r"^\d{4}-\d\d-\d\d \S+ \S+\[\d+:\w+\] (?P<message>.*)")
BANNER = re.compile(r"Metal (API|GPU) Validation Enabled$")

# (pattern, why it is let through), matched against a whole report
KNOWN = [
    (
        r"^threadgroup load past the end in carg_block_sort_\w+_bn512_tn8 ",
        "candle-metal-kernels: merge_step reads one element past a full threadgroup's values and drops it",
    ),
    (
        r"^Func\w*\(\w+\): total used threadgroupMemoryLength\(\d+\) must be <= \d+\.",
        "Metal's own: shader validation doubles a kernel's threadgroup memory, and without it nothing is reported",
    ),
    (
        r"^Compute Function\(\w+_strided\): the offset into the buffer input that is bound at Buffer index 4 must be",
        "candle-metal-kernels: strided unary kernels take 16-bit inputs as `constant`, whose offsets are multiples of 4",
    ),
]


def reports(log):
    """Metal's reports in a run's stderr, each with how often it came."""
    found = collections.Counter()
    lines = log.splitlines()
    for i, line in enumerate(lines):
        if access := ACCESS.match(line):
            rest = lines[i + 1 : i + 6]
            length = next((m[1] for m in map(LENGTH.match, rest) if m), None)
            frame = next((m[1] for m in map(FRAME.match, rest) if m), "")
            where = f"offset {access['offset']}" + (f" of {length} bytes" if length else "")
            found[f"{access['kind']} past the end in {access['kernel']} at {where} {frame}".strip()] += 1
        elif (api := API.match(line)) and not BANNER.search(line):
            message = api["message"]
            # a title, with the error on the next line
            if message.endswith("Validation") and i + 1 < len(lines):
                message += ": " + lines[i + 1]
            found[message] += 1
    return found


def known(report):
    return next((why for pattern, why in KNOWN if re.search(pattern, report)), None)


def run(command):
    if "--list" in command:
        os.execv(command[0], command)
    with tempfile.TemporaryFile("w+", errors="replace") as log:
        job = subprocess.Popen(command, stderr=log, env={**os.environ, **VALIDATION})
        # nextest signals the group: the test ends by itself, and its log is still read
        signal.signal(signal.SIGTERM, lambda *_: job.terminate())
        status = job.wait()
        log.seek(0)
        text = log.read()
    sys.stderr.write(text)
    found = reports(text)
    new = [report for report in found if not known(report)]
    if directory := os.environ.get(REPORTS_ENV):
        test = next((a for a in command[1:] if not a.startswith("-")), os.path.basename(command[0]))
        with open(os.path.join(directory, f"{os.getpid()}.json"), "w") as f:
            json.dump({"test": test, "status": status, "found": found}, f)
    if os.environ.get(EXPECT_ENV):
        if not new:
            print("Metal reported nothing for a kernel that goes past its buffer", file=sys.stderr)
        return int(not new)
    for report in new:
        print(f"Metal reported: {report} ({found[report]}x)", file=sys.stderr)
    # validation changes some kernels' results, which the other suites compare: only a test that died fails for itself
    died = status < 0 or status not in (0, 101)
    return int(bool(new) or died)


def summary(directory):
    runs = []
    for name in sorted(os.listdir(directory)):
        with open(os.path.join(directory, name)) as f:
            runs.append(json.load(f))
    new, let_through = collections.defaultdict(dict), collections.defaultdict(set)
    for r in runs:
        for report in r["found"]:
            if why := known(report):
                let_through[why].add(r["test"])
            else:
                # one kernel's overruns by any distance are one line, with an example
                new[report.split(" at offset ")[0]].setdefault(report, r["test"])
    print(f"{len(runs)} test processes ran under Metal's validation: {len(new)} new reports")
    for examples in new.values():
        report, test = next(iter(examples.items()))
        print(f"  {report}\n    in {test}")
    for why, tests in let_through.items():
        print(f"known, in {len(tests)} tests: {why}")
    cut = sorted(r["test"] for r in runs if r["status"] == 101)
    if cut:
        print(f"{len(cut)} tests failed on their results, which validation can change, and stopped there:")
        for test in cut:
            print(f"  {test}")
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--summary"]:
        sys.exit(summary(sys.argv[2]))
    sys.exit(run(sys.argv[1:]))
