#!/usr/bin/env python3
"""Tiny random-weight HF checkpoints for HF-to-GGUF conversion parity, one per architecture variant.

usage: hf_gguf_tiny.py <tokenizer dir> <out dir>

The tokenizer dir is a real checkpoint whose tokenizer llama.cpp's converter recognizes (its config.json supplies the
fields the tiny configs keep); each variant is written to <out dir>/<variant>/ in BF16, with the tokenizer files copied.
"""

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

SEED = 0x6E656D6F
HIDDEN = 64
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 16
MAMBA_HEADS = 4
MAMBA_HEAD_DIM = 16
GROUPS = 2
STATE = 16
CONV = 4
EXPERTS = 8
TOP_K = 2
EXPERT_WIDTH = 32
SHARED_WIDTH = 48
LATENT = 32
MLP_WIDTH = 96
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
    "configuration_nemotron_h.py",
]


def nemotron_h(variant, base):
    moe = variant != "dense"
    config = {
        k: base[k]
        for k in [
            "architectures",
            "auto_map",
            "model_type",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "vocab_size",
            "layer_norm_epsilon",
            "norm_eps",
            "rope_theta",
            "max_position_embeddings",
            "mlp_hidden_act",
            "mamba_hidden_act",
            "use_conv_bias",
            "tie_word_embeddings",
            "torch_dtype",
        ]
        if k in base
    }
    config.update(
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        mamba_num_heads=MAMBA_HEADS,
        mamba_head_dim=MAMBA_HEAD_DIM,
        n_groups=GROUPS,
        ssm_state_size=STATE,
        conv_kernel=CONV,
        expand=2,
        chunk_size=128,
    )
    pattern = "MEM*EM" if moe else "M-M*-M"
    config["hybrid_override_pattern"] = pattern
    config["num_hidden_layers"] = len(pattern)
    if moe:
        config.update(
            n_routed_experts=EXPERTS,
            num_experts_per_tok=TOP_K,
            moe_intermediate_size=EXPERT_WIDTH,
            moe_shared_expert_intermediate_size=SHARED_WIDTH,
            n_shared_experts=1,
            n_group=1,
            topk_group=1,
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
            intermediate_size=EXPERT_WIDTH,
        )
    else:
        config["intermediate_size"] = MLP_WIDTH
    if variant == "latent":
        config["moe_latent_size"] = LATENT
    if variant == "mtp":
        config["num_nextn_predict_layers"] = 1
        config["mtp_hybrid_override_pattern"] = "*E"
    return config


def rand(*shape):
    return torch.randn(*shape, dtype=torch.float32).mul_(0.2).to(torch.bfloat16)


def near_one(*shape):
    return (torch.randn(*shape, dtype=torch.float32).mul_(0.2) + 1).to(torch.bfloat16)


def attention(prefix):
    return {
        f"{prefix}.q_proj.weight": rand(HEADS * HEAD_DIM, HIDDEN),
        f"{prefix}.k_proj.weight": rand(KV_HEADS * HEAD_DIM, HIDDEN),
        f"{prefix}.v_proj.weight": rand(KV_HEADS * HEAD_DIM, HIDDEN),
        f"{prefix}.o_proj.weight": rand(HIDDEN, HEADS * HEAD_DIM),
    }


def moe(prefix, latent):
    expert_in = latent or HIDDEN
    t = {
        f"{prefix}.gate.weight": rand(EXPERTS, HIDDEN),
        # transformers keeps the router's correction bias in f32
        f"{prefix}.gate.e_score_correction_bias": torch.randn(EXPERTS),
        f"{prefix}.shared_experts.up_proj.weight": rand(SHARED_WIDTH, HIDDEN),
        f"{prefix}.shared_experts.down_proj.weight": rand(HIDDEN, SHARED_WIDTH),
    }
    for e in range(EXPERTS):
        t[f"{prefix}.experts.{e}.up_proj.weight"] = rand(EXPERT_WIDTH, expert_in)
        t[f"{prefix}.experts.{e}.down_proj.weight"] = rand(expert_in, EXPERT_WIDTH)
    if latent:
        t[f"{prefix}.fc1_latent_proj.weight"] = rand(latent, HIDDEN)
        t[f"{prefix}.fc2_latent_proj.weight"] = rand(HIDDEN, latent)
    return t


def weights(config, variant):
    vocab = config["vocab_size"]
    inner = MAMBA_HEADS * MAMBA_HEAD_DIM
    conv_dim = inner + 2 * GROUPS * STATE
    latent = config.get("moe_latent_size")
    t = {
        "backbone.embeddings.weight": rand(vocab, HIDDEN),
        "backbone.norm_f.weight": near_one(HIDDEN),
        "lm_head.weight": rand(vocab, HIDDEN),
    }
    for i, kind in enumerate(config["hybrid_override_pattern"]):
        layer = f"backbone.layers.{i}"
        t[f"{layer}.norm.weight"] = near_one(HIDDEN)
        mixer = f"{layer}.mixer"
        if kind == "M":
            t.update({
                f"{mixer}.in_proj.weight": rand(inner + conv_dim + MAMBA_HEADS, HIDDEN),
                f"{mixer}.conv1d.weight": rand(conv_dim, 1, CONV),
                f"{mixer}.conv1d.bias": rand(conv_dim),
                f"{mixer}.dt_bias": rand(MAMBA_HEADS),
                f"{mixer}.A_log": rand(MAMBA_HEADS),
                f"{mixer}.D": near_one(MAMBA_HEADS),
                f"{mixer}.norm.weight": near_one(inner),
                f"{mixer}.out_proj.weight": rand(HIDDEN, inner),
            })
        elif kind == "*":
            t.update(attention(mixer))
        elif kind == "E":
            t.update(moe(mixer, latent))
        else:
            t[f"{mixer}.up_proj.weight"] = rand(MLP_WIDTH, HIDDEN)
            t[f"{mixer}.down_proj.weight"] = rand(HIDDEN, MLP_WIDTH)
    if variant == "mtp":
        t.update({
            "mtp.layers.0.enorm.weight": near_one(HIDDEN),
            "mtp.layers.0.hnorm.weight": near_one(HIDDEN),
            "mtp.layers.0.eh_proj.weight": rand(HIDDEN, 2 * HIDDEN),
            "mtp.layers.0.norm.weight": near_one(HIDDEN),
            "mtp.layers.1.norm.weight": near_one(HIDDEN),
            "mtp.layers.1.final_layernorm.weight": near_one(HIDDEN),
        })
        t.update(attention("mtp.layers.0.mixer"))
        t.update(moe("mtp.layers.1.mixer", latent))
    return t


def write(out, tokenizer_dir, config, tensors):
    out.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        if (tokenizer_dir / name).is_file():
            shutil.copy(tokenizer_dir / name, out / name)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    # two shards, split mid-stack, so the converter's shard order shows
    names = sorted(tensors)
    half = len(names) // 2
    shards = [names[half:], names[:half]]
    index = {"metadata": {}, "weight_map": {}}
    for i, shard in enumerate(shards):
        file = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file({n: tensors[n].contiguous() for n in shard}, out / file)
        index["weight_map"].update({n: file for n in shard})
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))


def main():
    tokenizer_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    base = json.loads((tokenizer_dir / "config.json").read_text())
    for variant in ["moe", "dense", "latent", "mtp"]:
        torch.manual_seed(SEED)
        config = nemotron_h(variant, base)
        write(out / f"nemotron_h_{variant}", tokenizer_dir, config, weights(config, variant))
        print(out / f"nemotron_h_{variant}")


if __name__ == "__main__":
    main()
