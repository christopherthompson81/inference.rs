#!/usr/bin/env python3
"""Regenerates the fixture of crates/inference-drafters/src/lilicorr.rs's reference tests.

Runs vLLM's own LiLiCorrHead (its lilicorr.py, with vLLM's layers stood in for by torch's) over random weights and
inputs, and writes the weights, the inputs, the lattice scores and the greedy walk to one safetensors file. Everything in
it is random: no published weight and no text.

usage: lilicorr_tiny_reference.py <vllm checkout>/vllm/model_executor/models/lilicorr.py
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

FIXTURE = Path(__file__).resolve().parent.parent / "crates/inference-drafters/src/fixtures/lilicorr_tiny.safetensors"
SEED = 20261227
STD = 0.4
BATCH, BLOCK, VOCAB, HIDDEN = 2, 5, 40, 32
SHORT_DRAFT = 2
CONFIG = {
    "lilicorr_hidden_size": 16,
    "lilicorr_candidate_topk": 4,
    "lilicorr_num_heads": 2,
    "lilicorr_num_layers": 2,
    "lilicorr_mlp_ratio": 2.0,
    "lilicorr_factor_dim": 8,
    "lilicorr_vector_eps": 1e-4,
    "lilicorr_logit_scale": 8.0,
}


class Linear(nn.Linear):
    def __init__(self, input_size, output_size, **_):
        super().__init__(input_size, output_size)


class Mlp(nn.Module):
    def __init__(self, *, hidden_size, intermediate_size, output_size=None, **_):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size)
        self.down_proj = nn.Linear(intermediate_size, output_size or hidden_size)

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.up_proj(x)))


class Anything(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (nn.Module,), {})


def refill_derived(module, name, value):
    setattr(module, name, value)


def lilicorr_module(path):
    package = "vllm.model_executor.models"
    names = [
        "vllm.compilation.backends",
        "vllm.compilation.decorators",
        "vllm.config",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.logits_processor",
        "vllm.model_executor.layers.quantization.base_config",
        "vllm.model_executor.utils",
        "vllm.models.nemotron_h.common.model",
        "vllm.v1.worker.gpu.spec_decode.lilicorr.config",
        f"{package}.qwen3_dflash",
        f"{package}.qwen3_dflash2",
        f"{package}.utils",
    ]
    for name in names:
        parts = name.split(".")
        for end in range(1, len(parts) + 1):
            sys.modules.setdefault(".".join(parts[:end]), Anything(".".join(parts[:end])))
    sys.modules["vllm.compilation.decorators"].support_torch_compile = lambda cls: cls
    sys.modules["vllm.model_executor.layers.linear"].ReplicatedLinear = Linear
    sys.modules["vllm.model_executor.utils"].refill_derived = refill_derived
    sys.modules["vllm.models.nemotron_h.common.model"].NemotronHMLP = Mlp
    sys.modules[f"{package}.utils"].maybe_prefix = lambda prefix, name: f"{prefix}.{name}"
    spec = importlib.util.spec_from_file_location(f"{package}.lilicorr", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def walk(candidates, scores):
    sender = torch.zeros(BATCH, dtype=torch.long)
    tokens = []
    for slot in range(scores.shape[1]):
        sender = scores[torch.arange(BATCH), slot, sender].argmax(-1)
        tokens.append(candidates[torch.arange(BATCH), slot, sender])
    return torch.stack(tokens, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lilicorr", type=Path)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    head = lilicorr_module(args.lilicorr).LiLiCorrHead(
        model_hidden_size=HIDDEN, block_size=BLOCK, rms_norm_eps=1e-6, config=CONFIG
    )
    with torch.no_grad():
        for name, parameter in head.named_parameters():
            is_scale = "norm" in name and name.endswith("weight")
            parameter.copy_(torch.randn_like(parameter) * STD + float(is_scale))
    head.materialize_inference_buffers(torch.device("cpu"), torch.float32)

    slots, topk = BLOCK - 1, CONFIG["lilicorr_candidate_topk"]
    embedding = torch.randn(VOCAB, HIDDEN)
    rows = torch.randn(BATCH, slots, HIDDEN)
    contexts = torch.randn(BATCH, HIDDEN)
    logits = torch.randn(BATCH, slots, VOCAB) * 3
    log_probs, candidates = logits.log_softmax(-1).topk(topk, dim=-1)

    def scores(drafts):
        return head(
            embedding[candidates[:, :drafts]],
            log_probs[:, :drafts],
            rows[:, :drafts],
            contexts,
            torch.ones(BATCH, dtype=torch.bool),
        )

    with torch.no_grad():
        full, short = scores(slots), scores(SHORT_DRAFT)
    tensors = {f"lilicorr.{name}": value for name, value in head.state_dict().items()}
    tensors |= {
        "embedding": embedding,
        "rows": rows,
        "contexts": contexts,
        "logits": logits,
        "candidates": candidates.to(torch.int64),
        "scores": full,
        "tokens": walk(candidates, full).to(torch.int64),
        "short_scores": short,
    }
    FIXTURE.parent.mkdir(exist_ok=True)
    save_file({name: value.contiguous().clone() for name, value in tensors.items()}, FIXTURE)
    print(f"{FIXTURE}: {FIXTURE.stat().st_size} bytes, scores in [{full.min():.2f}, {full.max():.2f}]")
    print("greedy", walk(candidates, full).tolist(), "argmax", candidates[..., 0].tolist())


if __name__ == "__main__":
    main()
