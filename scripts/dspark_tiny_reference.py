#!/usr/bin/env python3
"""Regenerates the fixture of crates/inference-drafters/src/markov.rs's reference test.

Runs vLLM's own DSpark Markov heads (the vanilla one of its qwen3_dspark.py and the recurrent one of its
cohere_dspark.py, with vLLM's layers stood in for by torch's) over random weights and inputs and a reduced draft
vocabulary, and writes the weights, the inputs and both greedy chains to one safetensors file. Everything in it is
random: no published weight and no text.

usage: dspark_tiny_reference.py <vllm checkout>/vllm/model_executor/models
"""

import argparse
import importlib.util
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from safetensors.torch import save_file
from torch import nn

FIXTURE = Path(__file__).resolve().parent.parent / "crates/inference-drafters/src/fixtures/dspark_tiny.safetensors"
SEED = 20261227
PACKAGE = "vllm.model_executor.models"
BATCH, DRAFTS, HIDDEN, RANK, VOCAB, DRAFT_VOCAB = 3, 7, 16, 8, 64, 24


class Head(nn.Linear):
    def __init__(self, vocab, rank, **_):
        super().__init__(rank, vocab, bias=False)


class Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (nn.Module,), {})


class Mapper:
    def __init__(self, **_):
        pass

    def __or__(self, _other):
        return self


def stub(name):
    parts = name.split(".")
    for end in range(1, len(parts) + 1):
        sys.modules.setdefault(".".join(parts[:end]), Stub(".".join(parts[:end])))
    return sys.modules[name]


def load(directory, name):
    path = directory / f"{name}.py"
    for line in path.read_text().splitlines():
        words = line.split()
        if words[:1] == ["from"] and words[1].startswith("vllm"):
            stub(words[1])
        if words[:1] == ["from"] and words[1].startswith("."):
            stub(PACKAGE + words[1])
    stub("vllm.model_executor.layers.vocab_parallel_embedding").ParallelLMHead = Head
    helpers = stub(f"{PACKAGE}.utils")
    helpers.maybe_prefix = lambda prefix, name: f"{prefix}.{name}"
    helpers.WeightsMapper = Mapper
    stub(f"{PACKAGE}.qwen3_dflash").DFlashQwen3Model = type(
        "DFlashQwen3Model", (nn.Module,), {"hf_to_vllm_mapper": Mapper()}
    )
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def chain(head, recurrent, rows, logits, anchors, target_ids):
    prev, state, picks = anchors, None, []
    for i in range(DRAFTS):
        features = head.embed(prev)
        if recurrent:
            features, state = head.step(rows[:, i], features, state)
        bias = head.bias(features, lambda projection, x: projection(x))
        prev = target_ids[(logits[:, i] + bias).argmax(-1)]
        picks.append(prev)
    return torch.stack(picks, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", type=Path)
    args = parser.parse_args()
    load(args.models, "qwen3_dspark")
    cohere = load(args.models, "cohere_dspark")
    torch.manual_seed(SEED)
    config = types.SimpleNamespace(
        vocab_size=VOCAB, draft_vocab_size=DRAFT_VOCAB, markov_rank=RANK, hidden_size=HIDDEN
    )
    head = cohere.CohereDSparkMarkovHead(config, prefix="markov_head")
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.copy_(torch.randn_like(parameter))
    target_ids = torch.randperm(VOCAB)[:DRAFT_VOCAB].sort().values
    rows = torch.randn(BATCH, DRAFTS, HIDDEN)
    logits = torch.randn(BATCH, DRAFTS, DRAFT_VOCAB)
    anchors = torch.randint(VOCAB, (BATCH,))
    with torch.no_grad():
        recurrent = chain(head, True, rows, logits, anchors, target_ids)
        vanilla = chain(head, False, rows, logits, anchors, target_ids)
    tensors = {f"markov_head.{name}": value for name, value in head.state_dict().items()}
    tensors |= {
        "rows": rows,
        "logits": logits,
        "anchors": anchors,
        "target_ids": target_ids,
        "recurrent": recurrent,
        "vanilla": vanilla,
    }
    save_file({name: value.contiguous().clone() for name, value in tensors.items()}, FIXTURE)
    print(f"{FIXTURE}: {FIXTURE.stat().st_size} bytes")
    print("recurrent", recurrent.tolist(), "vanilla", vanilla.tolist())
    print("base argmax", target_ids[logits.argmax(-1)].tolist())


if __name__ == "__main__":
    main()
