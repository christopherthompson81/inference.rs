#!/usr/bin/env python3
"""Regenerates tests/fixtures/published_tiny/lfm3/both_ways.json: LiquidAI's LFM3 code over the committed tiny checkpoint
with its full attention reading the prompt both ways, as the d1 decision models run it; the windowed attention and the
convolutions stay causal.

usage: lfm3_d1_tiny_reference.py DIR    a directory with LFM3-1.7B's published code
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import torch

from published_tiny_reference import FIXTURES, remote_model

FIXTURE = FIXTURES / "lfm3"
# rows whose logits are kept: the first sees all that follows, and an answer is read off the last
ROWS = [0, 11, -1]
VISIBLE = 0.5


def main():
    prompt = json.loads((FIXTURE / "logits.json").read_text())["prompt"]
    with tempfile.TemporaryDirectory() as work:
        checkpoint = Path(work) / "lfm3"
        shutil.copytree(FIXTURE, checkpoint)
        for file in Path(sys.argv[1]).glob("*.py"):
            shutil.copy(file, checkpoint)
        model = remote_model(checkpoint).eval()
    tokens = len(prompt)
    after = torch.ones(tokens, tokens, dtype=torch.bool).triu(1)
    past = torch.ones(tokens, tokens, dtype=torch.bool).tril(-model.config.sliding_window)
    mask = lambda hidden: torch.zeros(1, 1, tokens, tokens).masked_fill(hidden, torch.finfo(torch.float32).min)
    masks = {"full_attention": mask(torch.zeros_like(after)), "sliding_attention": mask(after | past), "conv": None}
    ids = torch.tensor([prompt])
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=masks, use_cache=False).logits[0]
        one_way = model(input_ids=ids, use_cache=False).logits[0]
        wide = model(input_ids=ids, attention_mask=masks | {"sliding_attention": masks["full_attention"]},
                     use_cache=False).logits[0]
    moved = {name: (other[ROWS] - logits[ROWS]).abs().amax(-1).tolist()
             for name, other in {"causal": one_way, "both ways everywhere": wide}.items()}
    print(moved)
    if min(max(by) for by in moved.values()) < VISIBLE:
        sys.exit("a mistake is too close to be seen")
    rows = [row % tokens for row in ROWS]
    (FIXTURE / "both_ways.json").write_text(json.dumps({"rows": rows, "logits": logits[ROWS].tolist()}) + "\n")


if __name__ == "__main__":
    main()
