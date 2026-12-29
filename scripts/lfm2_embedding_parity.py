#!/usr/bin/env python3
"""Parity of LiquidAI's bidirectional LFM2 checkpoints against the code their repositories publish: embeddings of texts
of many lengths and languages through `inference serve`, alone and in one batch, as cosine similarity and the largest
difference. The reference pools as the repository's `modules.json` says, or the mean where it has none, in F32.

Not part of local_ci.sh: it needs an `inference` build, transformers and the checkpoint in a local directory. It runs
the repository's Python; read it first.

usage: lfm2_embedding_parity.py CHECKPOINT [--inference BINARY] [--port 18497] [--dtype f32] [--cpu]
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

STARTUP_SECONDS = 600
MIN_COSINE = {"f32": 0.99999, "bf16": 0.9995}
SENTENCE = "The river rose overnight, and by morning the lower fields were under water. "
TEXTS = [
    "a",
    "Hello.",
    "query: how do tides work?",
    "document: Tides are caused by the gravitational pull of the moon and the sun on the oceans.",
    "query: Wie funktionieren Dieselmotoren?",
    "document: Dieselmotoren entz\u00fcnden den Kraftstoff durch die W\u00e4rme der verdichteten Luft.",
    "La biblioteca abre a las nueve y cierra a las ocho, excepto los domingos.",
    "Le train de nuit pour Marseille part du quai num\u00e9ro sept \u00e0 vingt-deux heures.",
    "\u65e5\u672c\u306e\u6771\u4eac\u306f\u4e16\u754c\u6700\u5927\u306e\u90fd\u5e02\u5708\u306e\u4e00\u3064\u3067\u3059\u3002",
    "\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u53bb\u516c\u56ed\u6563\u6b65\u5427\u3002",
    "\uc11c\uc6b8\uc758 \uc9c0\ud558\ucca0\uc740 \uc544\uce68\uc5d0 \ub9e4\uc6b0 \ubd90\ube5d\ub2c8\ub2e4.",
    "\u062a\u0642\u0639 \u0627\u0644\u0642\u0627\u0647\u0631\u0629 \u0639\u0644\u0649 \u0636\u0641\u0627\u0641 \u0646\u0647\u0631 \u0627\u0644\u0646\u064a\u0644.",
    "\u041f\u043e\u0435\u0437\u0434 \u043e\u0442\u043f\u0440\u0430\u0432\u043b\u044f\u0435\u0442\u0441\u044f \u0447\u0435\u0440\u0435\u0437 \u043f\u044f\u0442\u044c \u043c\u0438\u043d\u0443\u0442.",
    "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}",
    '{"id": 17, "name": "widget", "tags": ["blue", "small"]}',
    "  leading spaces,\ttabs\n\nand blank lines  ",
    "\U0001f680 Launch at 09:45 \u2014 don't be late!!! \U0001f389\U0001f389",
    "3.14159 26535 89793 23846 26433 83279 50288 41971",
    "one two three four five six seven eight nine ten " * 5,
    SENTENCE * 8,
    SENTENCE * 25,
    SENTENCE * 80,
]


def post(port, route, body):
    request = urllib.request.Request(
        f"http://localhost:{port}{route}", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as response:
        return json.load(response)


def wait_ready(port, server):
    deadline = time.time() + STARTUP_SECONDS
    while time.time() < deadline:
        if server.poll() is not None:
            sys.exit(f"{server.args[0]} exited with {server.returncode}")
        try:
            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2)
            return
        except OSError:
            time.sleep(1)
    sys.exit("inference serve did not come up")


def reference(checkpoint, texts):
    import torch
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    settings = checkpoint / "sentence_bert_config.json"
    longest = json.loads(settings.read_text())["max_seq_length"] if settings.exists() else None
    pooling = checkpoint / "1_Pooling/config.json"
    first = pooling.exists() and json.loads(pooling.read_text())["pooling_mode_cls_token"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    masked_lm = "MaskedLM" in json.loads((checkpoint / "config.json").read_text())["architectures"][0]
    model, info = (AutoModelForMaskedLM if masked_lm else AutoModel).from_pretrained(
        checkpoint, trust_remote_code=True, dtype=torch.float32, output_loading_info=True)
    if info["missing_keys"]:
        sys.exit(f"the reference misses {info['missing_keys']}")
    model = model.lfm2 if masked_lm else model
    vectors, counts = [], []
    for text in texts:
        ids = tokenizer(text, return_tensors="pt", truncation=longest is not None, max_length=longest).input_ids
        with torch.no_grad():
            states = model.eval()(input_ids=ids).last_hidden_state[0]
        vectors.append(states[0] if first else states.mean(0))
        counts.append(ids.shape[1])
    return torch.stack(vectors), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--inference", default="inference")
    parser.add_argument("--port", type=int, default=18497)
    parser.add_argument("--dtype", choices=MIN_COSINE, default="f32")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    import torch

    expected, counts = reference(args.checkpoint, TEXTS)
    server = subprocess.Popen(
        [args.inference, "serve", *(["--cpu"] if args.cpu else []), "-p", str(args.port), "--no-ui",
         "-m", str(args.checkpoint), "--dtype", args.dtype],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_ready(args.port, server)
        embed = lambda texts: post(args.port, "/v1/embeddings", {"model": "default", "input": texts, "truncate_sequence": True})
        singles = [embed([text]) for text in TEXTS]
        batch = embed(TEXTS)
    finally:
        server.terminate()
        server.wait()
    normalize = torch.nn.functional.normalize
    failed = False
    alone = torch.tensor([single["data"][0]["embedding"] for single in singles])
    together = torch.tensor([row["embedding"] for row in batch["data"]])
    for name, ours in (("alone", alone), ("batched", together)):
        # the engine may normalize where the repository leaves the vector as the model gave it
        cosine = (normalize(ours, dim=-1) * normalize(expected, dim=-1)).sum(-1)
        off = (normalize(ours, dim=-1) - normalize(expected, dim=-1)).abs().amax(-1)
        raw = (ours - expected).abs().max() / expected.abs().max()
        worst = int(cosine.argmin())
        print(f"{name}: lowest cosine {cosine[worst]:.7f} (text {worst}), largest unit difference {off.max():.2e}, "
              f"largest raw difference {raw:.2e} of the largest value")
        failed |= bool(cosine.min() < MIN_COSINE[args.dtype])
    ours = [single["usage"]["prompt_tokens"] for single in singles]
    if ours != counts:
        print(f"token counts differ: {ours} against {counts}")
        failed = True
    else:
        print(f"token counts agree, {min(counts)} to {max(counts)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
