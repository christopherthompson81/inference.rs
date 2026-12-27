#!/usr/bin/env python3
"""Parity check of a causal LM checkpoint against transformers (Falcon-H1, Mamba-2 and other recurrent hybrids).

Both sides score the same prompt, long enough to cross a Mamba chunk, in f32 on the CPU; the script reports the mean
KL(transformers || ours) over positions, top-1 agreement and the largest logit difference, then decodes GENERATED tokens
greedily on both sides and compares them. Fails past --max-kl or on a different continuation. Not part of local_ci.sh:
it needs transformers with torch and our library (`scripts/local_ci.sh --bindings` builds it), found through the
checkout's bindings.

Usage: PYTHONPATH=bindings/python INFERENCE_NATIVE_DIR=target/debug python3 scripts/causal_lm_parity.py <checkpoint>
           [--max-kl X] [--device cpu|cuda:0] [--dtype f32|bf16] [--multimodal] [--remote-code NAME] [--prompt FILE]
           [--steps N]
"""

import argparse
import json
import sys
from pathlib import Path

DEFAULT_MAX_KL = 1e-4
# bf16 weights and activations against an f32 reference
BF16_MAX_KL = 2e-2
GENERATED = 24
# a few hundred tokens: past a 128-token Mamba chunk, so the chunked scan carries state between chunks
PROMPT = (
    "The history of the printing press begins in the fifteenth century. Johannes Gutenberg, a goldsmith from "
    "Mainz, combined a screw press with movable metal type, an oil-based ink and a hand mould for casting letters. "
    "Before his work, books were copied by hand or printed from carved wooden blocks, which made them expensive and "
    "slow to produce. Within decades, presses spread across Europe, from Venice and Paris to London, and the price of "
    "books fell sharply. Printers standardised spelling, published scientific results, and spread pamphlets during the "
    "Reformation. Historians often argue that the press changed how knowledge moved: a scholar in one city could read "
    "the same text, page for page, as a scholar in another. In the following centuries, steam power, rotary presses and "
    "later offset lithography made printing faster still. Summarise the main effects of the printing press in three "
    "short points:"
)


def remote_reference(checkpoint: Path, name: str, prompt: str, steps: int):
    import torch
    from transformers import AutoTokenizer

    import published_tiny_reference

    # without the fast one's file the slow one needs no conversion
    fast = (checkpoint / "tokenizer.json").exists()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True, use_fast=fast)
    ids = tokenizer(prompt)["input_ids"]
    model = getattr(published_tiny_reference, name)(checkpoint)
    # published code of an older transformers may no longer run its own cache
    logits = lambda ids: model(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float()
    with torch.no_grad():
        scores, generated = logits(ids), []
        while len(generated) < steps:
            generated.append(logits(ids + generated)[-1].argmax().item())
    return ids, scores, generated


def reference(checkpoint: Path, multimodal: bool, prompt: str, steps: int):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    ids = tokenizer(prompt)["input_ids"]
    auto = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    model = auto.from_pretrained(checkpoint, dtype=torch.float32).eval()
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids])).logits[0].float()
        generated = model.generate(
            torch.tensor([ids]), max_new_tokens=steps, do_sample=False, min_new_tokens=steps
        )[0, len(ids) :]
    return ids, logits, generated.tolist()


def ours(checkpoint: Path, ids: list[int], device: str, dtype: str, multimodal: bool, steps: int):
    import inference_rs as ir
    import torch

    spec = {
        "model": {"MultimodalPlain" if multimodal else "Plain": {"model_id": str(checkpoint), "dtype": dtype}},
        "runtime": {"device": device, "paged_attn": device != "cpu"},
    }
    request = {
        "model": "default",
        "prompt": ids,
        "max_tokens": steps,
        "temperature": 0.0,
        "ignore_eos": True,
        "logprobs": 1,
        # the checkpoint's own default may penalize
        "repetition_penalty": 1.0,
    }
    with ir.JsonEngine(json.dumps(spec)) as engine:
        scores, logits = engine.prompt_logits(json.dumps({"prompt": ids, "output": "logits"}))
        choice = json.loads(engine.completion(json.dumps(request)))["choices"][0]
    vocab = json.loads(scores)["vocab_size"]
    rows = torch.frombuffer(logits, dtype=torch.float32).view(len(ids), vocab)
    # greedy, so each step's top alternative is the token it chose, and that entry carries the id
    continuation = [step["top_logprobs"][0]["token_id"] for step in choice["logprobs"]["content"]]
    return rows, continuation


def compare(e, a):
    if e.shape != a.shape:
        sys.exit(f"transformers' logits are {tuple(e.shape)}, ours {tuple(a.shape)}")
    le, la = e.log_softmax(-1), a.log_softmax(-1)
    kl = (le.exp() * (le - la)).sum(-1)
    agree = (e.argmax(-1) == a.argmax(-1)).float().mean().item()
    return kl.mean().item(), kl.max().item(), agree, (e - a).abs().max().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--max-kl", type=float)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["f32", "bf16"])
    parser.add_argument("--multimodal", action="store_true", help="a vision-language checkpoint, scored on text alone")
    parser.add_argument("--remote-code", metavar="NAME",
                        help="the function of published_tiny_reference.py that loads the repository's own code")
    parser.add_argument("--prompt", type=Path, help="a file whose text takes the place of the script's own")
    parser.add_argument("--steps", type=int, default=GENERATED, help="the tokens to decode")
    args = parser.parse_args()
    prompt = args.prompt.read_text() if args.prompt else PROMPT
    dtype = args.dtype or ("f32" if args.device == "cpu" else "bf16")
    max_kl = args.max_kl or (DEFAULT_MAX_KL if dtype == "f32" else BF16_MAX_KL)
    if args.remote_code:
        ids, expected, generated = remote_reference(args.checkpoint, args.remote_code, prompt, args.steps)
    else:
        ids, expected, generated = reference(args.checkpoint, args.multimodal, prompt, args.steps)
    actual, continuation = ours(args.checkpoint, ids, args.device, dtype, args.multimodal, args.steps)
    kl, worst, agree, max_diff = compare(expected, actual)
    print(f"{len(ids)} tokens: mean KL {kl:.2e} (worst {worst:.2e}), top-1 agreement {agree:.3f}, "
          f"max logit diff {max_diff:.4f}")
    print(f"greedy {args.steps} tokens: transformers {generated}")
    print(f"                    ours         {continuation}")
    if kl > max_kl:
        sys.exit(f"mean KL {kl:.2e} is past {max_kl}")
    if dtype == "f32" and continuation != generated:
        sys.exit("the greedy continuations differ")


if __name__ == "__main__":
    main()
