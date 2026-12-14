#!/usr/bin/env python3
"""Whether a model's Vulkan decode replayed from captures writes what its eager decode writes: the check a model passes
before `replays_vulkan_decode` turns replay on for it by default.

Serves the model twice, `INFERENCE_VULKAN_REPLAY=0` then `=1`, and sends each the same greedy completions:
- without logprobs, so decode samples on the device and replays a step ahead (the lookahead): the text;
- with top logprobs, so each step returns to the host first: every step's token and logprobs.
Prompts of several lengths (from `--text`) run alone and then as BATCH_ROWS rows of one request, so steps cross KV
blocks and sliding-pool blocks, one row and several a step. Tokens must match exactly; logprobs within `--tolerance`
nats. Separate requests are not batched together: which steps they share depends on when each arrives, and a step's
logits move with its rows (eager against eager differs by ~0.8 nats that way; `--control` serves eager twice).

Usage: vulkan_replay_check.py [--binary target/debug/inference] [--text FILE] [--tokens 256] [--tolerance 1e-3]
       [--out DIR] -- <inference serve arguments, e.g. --vulkan -m MODEL ...>
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_BINARY = REPO / "target" / "debug" / "inference"
DEFAULT_TEXT = REPO / "README.md"
DEFAULT_OUT = REPO / "target" / "vulkan_replay_check"
DEFAULT_TOKENS = 256
# nats: eager and replayed steps run the same kernels, so any difference past rounding is a replay bug
DEFAULT_TOLERANCE = 1e-3
# characters of `--text` each prompt takes: short, a few KV blocks, past a 1K sliding window
PROMPT_CHARS = (120, 1500, 6000)
TOP_LOGPROBS = 5
# rows of the batched round's requests (`n`), added to the scheduler together
BATCH_ROWS = 3
PORT = 18734
LOAD_TIMEOUT_S = 1800
REQUEST_TIMEOUT_S = 1800
POLL_S = 2
# counters the server keeps (`pipeline/vulkan_replay.rs`)
REPLAYS_METRIC = "inference_vulkan_decode_replays_total"
CAPTURES_METRIC = "inference_vulkan_decode_captures_total"


def serve(binary, serve_args, replay, log):
    env = dict(os.environ, INFERENCE_VULKAN_REPLAY=replay)
    command = [str(binary), "serve", "-p", str(PORT), "--no-ui", *serve_args]
    server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + LOAD_TIMEOUT_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            sys.exit(
                f"the server exited with {server.returncode} while loading (log: {log.name})"
            )
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{PORT}/health", timeout=POLL_S
            ):
                return server
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(POLL_S)
    server.terminate()
    sys.exit(f"the server did not load within {LOAD_TIMEOUT_S} s (log: {log.name})")


def complete(prompt, tokens, logprobs, rows):
    request = {
        "model": "default",
        "prompt": prompt,
        "max_tokens": tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "n": rows,
    }
    if logprobs:
        request["logprobs"] = TOP_LOGPROBS
    body = json.dumps(request).encode()
    http = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(http, timeout=REQUEST_TIMEOUT_S) as response:
        choices = sorted(json.load(response)["choices"], key=lambda c: c["index"])
    if len(choices) != rows:
        sys.exit(f"asked for {rows} choices, the server gave {len(choices)}")
    return [choice_output(c, logprobs) for c in choices]


def choice_output(choice, logprobs):
    if not logprobs:
        return {"text": choice["text"]}
    steps = choice["logprobs"]["content"]
    return {
        "text": choice["text"],
        "steps": [
            {
                "token": s["token"],
                "logprob": s["logprob"],
                "top": [(t["token"], t["logprob"]) for t in s["top_logprobs"]],
            }
            for s in steps
        ],
    }


def counters():
    with urllib.request.urlopen(
        f"http://127.0.0.1:{PORT}/metrics", timeout=REQUEST_TIMEOUT_S
    ) as response:
        text = response.read().decode()
    found = {REPLAYS_METRIC: 0, CAPTURES_METRIC: 0}
    for line in text.splitlines():
        name, _, value = line.partition(" ")
        if name in found:
            found[name] = int(float(value))
    return found


def outputs(prompts, tokens):
    out = {}
    for logprobs in (False, True):
        for i, prompt in enumerate(prompts):
            out[("alone", logprobs, i)] = complete(prompt, tokens, logprobs, 1)[0]
            for row, result in enumerate(
                complete(prompt, tokens, logprobs, BATCH_ROWS)
            ):
                out[(f"row {row} of {BATCH_ROWS}", logprobs, i)] = result
    return out


def compare(eager, replayed, tolerance):
    problems = []
    worst = 0.0
    for key, e in eager.items():
        r = replayed[key]
        label = (
            f"{key[0]}, {'logprobs' if key[1] else 'device-sampled'}, prompt {key[2]}"
        )
        if e["text"] != r["text"]:
            at = next(
                (i for i, (a, b) in enumerate(zip(e["text"], r["text"])) if a != b),
                None,
            )
            problems.append(f"{label}: text differs from character {at}")
        for step, (a, b) in enumerate(zip(e.get("steps", []), r.get("steps", []))):
            if a["token"] != b["token"]:
                problems.append(
                    f"{label}: step {step} token {a['token']!r} eager, {b['token']!r} replayed"
                )
                break
            ea = dict(a["top"])
            for token, logprob in b["top"]:
                if token in ea:
                    worst = max(worst, abs(ea[token] - logprob))
            worst = max(worst, abs(a["logprob"] - b["logprob"]))
    if worst > tolerance:
        problems.append(f"a logprob differs by {worst:.3g} nats, past {tolerance:g}")
    return problems, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--text", type=Path, default=DEFAULT_TEXT)
    parser.add_argument("--tokens", type=int, default=DEFAULT_TOKENS)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--control",
        action="store_true",
        help="serve eager both times: the check's own noise",
    )
    parser.add_argument("serve_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    serve_args = (
        args.serve_args[1:] if args.serve_args[:1] == ["--"] else args.serve_args
    )
    if not serve_args:
        parser.error("give the model's `inference serve` arguments after --")
    text = args.text.read_text()
    prompts = [text[:n] for n in PROMPT_CHARS]
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    replays = {}
    for replay, name in (("0", "eager"), ("0" if args.control else "1", "replayed")):
        with open(args.out / f"{name}.log", "w") as log:
            server = serve(args.binary, serve_args, replay, log)
            try:
                results[name] = outputs(prompts, args.tokens)
                replays[name] = counters()
            finally:
                server.terminate()
                server.wait()
        dump = {
            f"{k[0]} {'logprobs' if k[1] else 'sampled'} {k[2]}": v
            for k, v in results[name].items()
        }
        (args.out / f"{name}.json").write_text(json.dumps(dump, indent=1))
    problems, worst = compare(results["eager"], results["replayed"], args.tolerance)
    if replays["eager"][REPLAYS_METRIC] or replays["eager"][CAPTURES_METRIC]:
        problems.append(
            f"the eager server captured or replayed decode steps: {replays['eager']}"
        )
    if not args.control and not replays["replayed"][REPLAYS_METRIC]:
        problems.append(
            "the replayed server replayed no decode step: the model cannot replay, nothing was checked"
        )
    r = replays["replayed"]
    print(
        f"replayed server: {r[CAPTURES_METRIC]} captures, {r[REPLAYS_METRIC]} replayed steps"
    )
    runs = len(results["eager"])
    print(
        f"{runs} completions of {args.tokens} tokens each way; largest logprob difference {worst:.3g} nats"
    )
    for problem in problems:
        print(f"  PROBLEM: {problem}")
    print(
        "replay matches eager decode"
        if not problems
        else f"replay differs (outputs in {args.out})"
    )
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
