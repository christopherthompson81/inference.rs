#!/usr/bin/env python3
"""EmbeddingGemma 2's vectors from running servers' /v1/embeddings against transformers' (5.18 or newer) in F32 on the CPU.

The items: a text after each prompt of the checkpoint's config_sentence_transformers.json, generated pictures and clips,
items that mix them, and any picture or 16 kHz mono WAV named on the command line. Each server is asked for them one by
one, then all in one request, then so in each shorter length (`dimensions`). For the closest numbers run it as

    INFERENCE_CPU_EXACT=1 inference serve --cpu -m <checkpoint> --dtype f32

usage: embedding_gemma2_parity.py <checkpoint directory> <server url>=<tolerance> ... [file ...]
"""

import base64
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True

import embedding_gemma2_reference as reference
import numpy as np
import torch
from transformers import EmbeddingGemma2Model

TEXT = "A kettle of 1.7 liters: it boils in 3 minutes, then switches itself off."
DIMENSIONS = (512, 256, 128)
LONG = "title: none | text: " + " ".join([TEXT] * 60)  # past the sliding window
CLIP_SUFFIX = ".wav"
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", CLIP_SUFFIX: "audio/wav"}


def items(checkpoint, files):
    prompts = json.loads((checkpoint / "config_sentence_transformers.json").read_text())["prompts"]
    texts = [[prompt + TEXT] for prompt in dict.fromkeys(["", *prompts.values()])]
    own = [[{"audio" if path.suffix == CLIP_SUFFIX else "image": str(path)}] for path in files]
    return texts + [[LONG]] + reference.ITEMS + reference.LARGE_ITEMS + own


def content(part, media):
    if "text" in part:
        return {"type": "text", "text": part["text"]}
    ((kind, name),) = part.items()
    path = media / name
    url = f"data:{MIME[path.suffix.lower()]};base64,{base64.b64encode(path.read_bytes()).decode()}"
    return {"type": f"{kind}_url", f"{kind}_url": {"url": url}}


def embed(server, inputs, dimensions=None):
    body = json.dumps({"model": "default", "input": inputs, "dimensions": dimensions}).encode()
    request = urllib.request.Request(f"{server}/v1/embeddings", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as answer:
        answer = json.load(answer)
    vectors = [row["embedding"] for row in sorted(answer["data"], key=lambda row: row["index"])]
    return np.array(vectors), answer["usage"]["prompt_tokens"]


def agrees(server, tolerance, cases, inputs):
    print(f"{server}, allowed {tolerance:.1e}")
    theirs = np.array([case["embedding"] for case in cases])
    answers = [embed(server, [item]) for item in inputs]
    alone = np.abs(np.concatenate([vectors for vectors, _ in answers]) - theirs).max(1)
    together = np.abs(embed(server, inputs)[0] - theirs).max(1)
    counted = True
    for case, (_, tokens), one, many in zip(cases, answers, alone, together, strict=True):
        named = " + ".join(repr(p["text"][:40]) if "text" in p else Path(*p.values()).name for p in case["parts"])
        same = tokens == case["tokens"]
        counted &= same
        print(f"{case['tokens']:5} tokens  alone {one:.1e}  together {many:.1e}  {named}{'' if same else f'  ours {tokens}'}")
    worst = max(alone.max(), together.max())
    for length in DIMENSIONS:
        cut = torch.nn.functional.normalize(torch.tensor(theirs[:, :length], dtype=torch.float32), dim=1).numpy()
        off = np.abs(embed(server, inputs, length)[0] - cut).max()
        print(f"{length} dimensions: worst {off:.1e}")
        worst = max(worst, off)
    print(f"worst {worst:.1e}{'' if counted else ', token counts differ'}")
    return worst <= tolerance and counted


def main(checkpoint, servers, files):
    model = EmbeddingGemma2Model.from_pretrained(checkpoint, dtype=torch.float32).eval()
    processor = reference.published_processor(checkpoint)
    with tempfile.TemporaryDirectory() as work:
        media = Path(work)
        pictures, clips = reference.PICTURES | reference.LARGE_PICTURES, reference.CLIPS | reference.LARGE_CLIPS
        reference.write_media(media, pictures, clips)
        cases = reference.embed_items(model, processor, media, items(checkpoint, files))
        inputs = [[content(part, media) for part in case["parts"]] for case in cases]
    failed = [url for url, tolerance in servers if not agrees(url.rstrip("/"), float(tolerance), cases, inputs)]
    return not failed


if __name__ == "__main__":
    servers = [arg.rsplit("=", 1) for arg in sys.argv[2:] if arg.startswith("http")]
    if not servers:
        sys.exit(__doc__)
    paths = [Path(arg).resolve() for arg in sys.argv[2:] if not arg.startswith("http")]
    sys.exit(not main(Path(sys.argv[1]), servers, paths))
