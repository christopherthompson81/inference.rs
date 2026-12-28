#!/usr/bin/env python3
"""CPU paged attention against the plain cache: one server each, loaded side by side, their requests alternated.

Loads: one request at each context length (prompt and decode T/s), several requests at once (decode and overall T/s), and
a long prompt sent again (its second prompt time). Rows are medians over the rounds; `paged/plain` above 1 is paged ahead.
An 8,192-token prompt takes a minute or more on a laptop: `--contexts 128,1024` while iterating, `--rounds 1` for a look.

Usage: paged_cpu.py [--binary target/debug/inference] [--rounds 2] [--contexts 128,1024,8192] -- <inference serve model
       arguments, such as: --format gguf -m DIR -f FILE>
"""

import argparse
import json
import random
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
MODES = {"plain": "off", "paged": "on"}
STARTUP_S = 120
REQUEST_S = 600
# ordinary text tokens of every tokenizer this is run with
TOKEN_IDS = range(1000, 20000)
# the paged cache's room past the longest load
SPARE_CONTEXT = 4096


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, binary, mode, context, args, out):
        self.port = free_port()
        self.log = open(out / f"{mode}.log", "w")
        command = [binary, "serve", "--cpu", "--no-ui", "-p", str(self.port)]
        command += ["--paged-attn", MODES[mode]]
        if mode == "paged":
            command += ["--pa-context-len", str(context)]
        self.process = subprocess.Popen(
            [*command, *args], stdout=self.log, stderr=subprocess.STDOUT
        )

    def wait(self):
        deadline = time.monotonic() + STARTUP_S
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health")
                return
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.2)
        raise SystemExit(f"the server did not start: {self.log.name}")

    def complete(self, prompt, tokens):
        body = {
            "prompt": prompt,
            "max_tokens": tokens,
            "top_k": 1,
            "ignore_eos": True,
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=REQUEST_S) as reply:
            return json.load(reply)["usage"]

    def memory_mb(self):
        rss = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(self.process.pid)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return int(rss) / 1024

    def stop(self):
        self.process.terminate()
        self.process.wait()
        self.log.close()


def measure(server, prompts, args):
    """Each load's figures on one server, over prompts it has not seen."""
    for prompt in prompts["single"]:
        usage = server.complete(prompt, args.gen)
        yield {
            f"{len(prompt)} context, prompt": usage["avg_prompt_tok_per_sec"],
            f"{len(prompt)} context, decode": usage["avg_compl_tok_per_sec"],
        }
    start = time.perf_counter()
    with ThreadPoolExecutor(len(prompts["parallel"])) as pool:
        replies = list(
            pool.map(lambda p: server.complete(p, args.gen), prompts["parallel"])
        )
    wall = time.perf_counter() - start
    name = f"{len(replies)} at once"
    yield {f"{name}, output": sum(u["completion_tokens"] for u in replies) / wall}
    prompt = prompts["repeated"]
    server.complete(prompt, 1)
    # a shared prefix, not the same request
    start = time.perf_counter()
    server.complete(prompt + prompts["tail"], 1)
    seconds = time.perf_counter() - start
    yield {f"{len(prompt)} repeated, prompt": len(prompt) / seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", default=str(REPO / "target/debug/inference"))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--contexts", default="128,1024,8192")
    parser.add_argument("--gen", type=int, default=64)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--parallel-context", type=int, default=512)
    parser.add_argument("--repeated", type=int, default=2048)
    parser.add_argument("--out", type=Path, default=REPO / "target/paged_cpu")
    parser.add_argument("model_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    model_args = [a for a in args.model_args if a != "--"]
    contexts = [int(c) for c in args.contexts.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(0)

    def tokens(n):
        return rng.choices(TOKEN_IDS, k=n)

    longest = max(*contexts, args.repeated, args.parallel * args.parallel_context)
    room = longest + args.gen + SPARE_CONTEXT
    servers = {}
    results = {mode: {} for mode in MODES}
    try:
        for mode in MODES:
            servers[mode] = Server(args.binary, mode, room, model_args, args.out)
            servers[mode].wait()
            servers[mode].complete(tokens(64), 8)
        for round_ in range(args.rounds):
            prompts = {
                "single": [tokens(n) for n in contexts],
                "parallel": [
                    tokens(args.parallel_context) for _ in range(args.parallel)
                ],
                "repeated": tokens(args.repeated),
                "tail": tokens(16),
            }
            order = list(MODES) if round_ % 2 == 0 else list(MODES)[::-1]
            loads = zip(*(measure(servers[mode], prompts, args) for mode in order))
            for load in loads:
                for mode, rows in zip(order, load):
                    for name, value in rows.items():
                        results[mode].setdefault(name, []).append(value)
        memory = {mode: server.memory_mb() for mode, server in servers.items()}
    finally:
        for server in servers.values():
            server.stop()

    print(f"{'T/s':28}{'plain':>9}{'paged':>9}{'paged/plain':>13}")
    for name in results["plain"]:
        plain, paged = (statistics.median(results[mode][name]) for mode in MODES)
        print(f"{name:28}{plain:9.1f}{paged:9.1f}{paged / plain:13.2f}")
    print(f"{'resident MB':28}{memory['plain']:9.0f}{memory['paged']:9.0f}")


if __name__ == "__main__":
    main()
