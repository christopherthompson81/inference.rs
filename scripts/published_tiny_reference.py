#!/usr/bin/env python3
"""Regenerates the fixtures of tests/integration/published_tiny.rs.

For each model this writes a tiny random checkpoint with the published config fields, tensor names and dtypes, runs the
model's own Python code on it (transformers, or the code its repository ships) for a prompt and the cached greedy steps
after it, converts the checkpoint with llama.cpp's convert_hf_to_gguf.py, and fails when llama.cpp's logits for that file
differ from Python's. The checkpoint, the GGUF and the logits go to crates/inference/tests/fixtures/published_tiny.

The weights are scaled so that every part of a layer moves the logits: a wrong RoPE pairing, window, clamp or norm must
not hide inside the tests' tolerance.

Repository code is run from `--remote-code <dir>/<name>`, a directory of its own holding the repository's *.py files.
Read them first: they run as you.

usage: published_tiny_reference.py <llama.cpp checkout> <its build dir> --remote-code DIR [--only NAME]
"""

import argparse
import copy
import itertools
import json
import re
import shutil
import sys
import tempfile
import types
from pathlib import Path

sys.dont_write_bytecode = True

import llama_cpp_tiny_reference as llama_cpp
import published_tiny_mtp
import torch
from llama_cpp_tiny_reference import (
    DECODE_STEPS,
    PROMPT_ROWS,
    SHOWN_DIGITS,
    SPECIALS,
    VOCAB,
    norm,
    rand,
)
from safetensors.torch import load_file, save_file

FIXTURES = llama_cpp.ROOT / "crates/inference/tests/fixtures/published_tiny"
SEED = 20261223
# from the first seed on, whose answer has a token the tokenizer has no text for
NEXT_SEED = {"quark": 1}
PROMPT_LEN = 24
LLAMA_CPP_TOLERANCE = 1e-4
BF16 = torch.bfloat16
HIDDEN = 32
IDS = {"bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2, "vocab_size": VOCAB}


def masked_attention(q, k, v, scale, window):
    """[batch, tokens, heads, head_dim] inputs; q holds the last tokens of k, each seeing `window` keys, itself included."""
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    k, v = (t.repeat_interleave(q.shape[1] // t.shape[1], 1) for t in (k, v))
    keys = torch.arange(k.shape[2])
    behind = keys[-q.shape[2]:, None] - keys[None]
    seen = (behind >= 0) & (behind < (window or k.shape[2]))
    scores = (q @ k.transpose(-1, -2) * scale).masked_fill(~seen, float("-inf"))
    return (scores.softmax(-1) @ v).transpose(1, 2)


# transformers 5 dropped the unscaled entry of this table, which remote code written for 4 still reads
def restore_default_rope_init():
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    def default(config, device=None, **_):
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * (getattr(config, "partial_rotary_factor", None) or 1.0))
        return 1.0 / config.rope_theta ** (torch.arange(0, dim, 2).float() / dim), 1.0

    ROPE_INIT_FUNCTIONS.setdefault("default", default)


def greedy(model, prompt, steps=DECODE_STEPS):
    ids, cache, tokens, rows = torch.tensor([prompt]), None, [], []
    with torch.no_grad():
        for step in range(steps + 1):
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            rows += out.logits[0, -PROMPT_ROWS if step == 0 else -1 :].float().tolist()
            ids = torch.tensor([[int(out.logits[0, -1].argmax())]])
            tokens.append(int(ids))
    return tokens[:steps], rows


def remote_model(checkpoint, config=None, **overrides):
    """Built directly: `from_pretrained` starts on the meta device, where transformers 4 code loses its RoPE buffers."""
    from safetensors.torch import load_file
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config = config or AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    for name, value in overrides.items():
        setattr(config, name, value)
    model_class = get_class_from_dynamic_module(config.auto_map["AutoModelForCausalLM"], checkpoint)
    weights = {}
    for file in sorted(checkpoint.glob("*.safetensors")):
        weights |= load_file(file)
    for file in sorted(checkpoint.glob("pytorch_model*.bin")) if not weights else []:
        weights |= torch.load(file, weights_only=True)
    if config.tie_word_embeddings:
        # transformers 5 maps each tied weight to its source, where transformers 4 code lists them
        embedding = next(name for name in weights if name.startswith("model.embed"))
        model_class._tied_weights_keys = {"lm_head.weight": embedding}
        weights["lm_head.weight"] = weights[embedding]
    model = model_class(config)
    # most Python code leaves the MTP layers after the stack to the serving engines
    built = model.state_dict()
    mtp = range(config.num_hidden_layers, config.num_hidden_layers + getattr(config, "num_nextn_predict_layers", 0))
    weights = {name: weight for name, weight in weights.items()
               if name in built or not name.startswith(tuple(f"model.layers.{layer}." for layer in mtp))}
    model.load_state_dict(weights, strict=True)
    return model.float().eval()


def transformers_model(checkpoint):
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    assert not any(info.values()), info
    return model.eval()


MAPLE = IDS | {
    "architectures": ["MapleForCausalLM"], "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_maple.MapleConfig", "AutoModel": "modeling_maple.MapleModel",
                 "AutoModelForCausalLM": "modeling_maple.MapleForCausalLM"},
    "dtype": "bfloat16", "embedding_dropout": 0.0, "head_dim": 16, "hidden_act": "silu", "hidden_size": HIDDEN,
    "initializer_range": 0.02, "intermediate_size": 64, "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
    "max_position_embeddings": 512, "max_window_layers": 4, "moe_intermediate_size": 16,
    "moe_router_enable_expert_bias": False, "nope_on_global_attention": True, "norm_topk_prob": True,
    "num_attention_heads": 4, "num_experts": 8, "num_experts_per_tok": 3, "num_hidden_layers": 4,
    "num_key_value_heads": 2, "num_shared_experts": 0, "output_dropout": 0.0, "output_router_logits": False,
    "partial_rotary_factor": 0.5, "preaffine": False, "quantize": True, "rms_norm_eps": 1e-06, "rope_scaling": None,
    "rope_theta": 10000, "router_dtype": "fp32", "sliding_window": 8, "tie_word_embeddings": False, "use_cache": True,
    "use_qk_norm": True, "use_rmsnorm": True,
}


def maple_weights(c):
    q, kv, ff = 4 * 16, 2 * 16, c["moe_intermediate_size"]
    tensors = {
        "model.word_embeddings.weight": rand(VOCAB, HIDDEN), "model.norm.weight": norm(HIDDEN, BF16),
        "lm_head.weight": rand(VOCAB, HIDDEN),
    }
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        a, m = f"{p}.self_attn", f"{p}.mlp"
        tensors |= {
            f"{p}.input_layernorm.weight": norm(HIDDEN, BF16), f"{p}.post_attention_layernorm.weight": norm(HIDDEN, BF16),
            f"{a}.q_proj.weight": rand(q, HIDDEN), f"{a}.k_proj.weight": rand(kv, HIDDEN),
            f"{a}.v_proj.weight": rand(kv, HIDDEN), f"{a}.o_proj.weight": rand(HIDDEN, q),
            f"{a}.q_norm.weight": norm(16, BF16), f"{a}.k_norm.weight": norm(16, BF16),
            f"{m}.gate.weight": rand(c["num_experts"], HIDDEN),
        }
        for e in range(c["num_experts"]):
            # gate and up reach past the clamp of 7
            tensors |= {
                f"{m}.experts.{e}.gate_proj.weight": rand(ff, HIDDEN, std=1.2),
                f"{m}.experts.{e}.up_proj.weight": rand(ff, HIDDEN, std=1.2),
                f"{m}.experts.{e}.down_proj.weight": rand(HIDDEN, ff, std=0.03),
            }
    return tensors


def maple_model(checkpoint):
    # Its code calls FlashAttention, whose `(w, 0)` window is w keys behind the token and so one more than llama.cpp's,
    # and which places a decoded token at the first key; this stand-in follows llama.cpp in both.
    def flash_attn_func(q, k, v, softmax_scale=None, causal=False, window_size=(-1, -1)):
        assert causal
        return masked_attention(q, k, v, softmax_scale, window_size[0] if window_size[0] > 0 else None)

    # transformers looks for a real flash_attn when these load
    import transformers.integrations.hub_kernels  # noqa: F401

    flash = types.ModuleType("flash_attn")
    flash.__path__ = []
    flash.flash_attn_func = flash_attn_func
    flash.flash_attn_varlen_func = None
    padding = types.ModuleType("flash_attn.bert_padding")
    padding.index_first_axis = padding.pad_input = padding.unpad_input = None
    sys.modules |= {"flash_attn": flash, "flash_attn.bert_padding": padding}
    restore_default_rope_init()
    return remote_model(checkpoint)


def llama_weights(c, bias=False, mlp=("up_proj", "down_proj"), dtype=BF16):
    heads, kv, head = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    hidden, ff = c["hidden_size"], c["intermediate_size"]
    tensors = {
        "model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm.weight": norm(hidden, dtype),
        "lm_head.weight": rand(VOCAB, hidden),
    }
    if bias:
        tensors["model.norm.bias"] = rand(hidden)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        shapes = {"q_proj": (heads * head, hidden), "k_proj": (kv * head, hidden), "v_proj": (kv * head, hidden),
                  "o_proj": (hidden, heads * head)}
        linears = {f"{p}.self_attn.{name}": shape for name, shape in shapes.items()}
        linears |= {f"{p}.mlp.{name}": (hidden, ff) if name == "down_proj" else (ff, hidden) for name in mlp}
        for name, shape in linears.items():
            tensors[f"{name}.weight"] = rand(*shape)
            if bias:
                tensors[f"{name}.bias"] = rand(shape[0])
        for name in ["input_layernorm", "post_attention_layernorm"]:
            tensors[f"{p}.{name}.weight"] = norm(hidden, dtype)
            if bias:
                tensors[f"{p}.{name}.bias"] = rand(hidden)
    return tensors


# the published ratio of head_dim * heads to hidden_size is one, and the scaled context is 20 times the original
ARCEE = IDS | {
    "architectures": ["ArceeForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "head_dim": 8,
    "hidden_act": "relu2", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96,
    "max_position_embeddings": 320, "mlp_bias": False, "model_type": "arcee", "num_attention_heads": 4,
    "num_hidden_layers": 2, "num_key_value_heads": 2, "rms_norm_eps": 1e-05,
    "rope_scaling": {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 20.0, "mscale": 1.0,
                     "original_max_position_embeddings": 16, "rope_type": "yarn", "type": "yarn"},
    "rope_theta": 10000.0, "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": False,
}
JAIS2 = IDS | {
    "architectures": ["Jais2ForCausalLM"], "attention_bias": True, "attention_dropout": 0.0, "head_dim": 8,
    "hidden_act": "relu2", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 256,
    "layer_norm_eps": 1e-05, "max_position_embeddings": 512, "mlp_bias": True, "model_type": "jais2",
    "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 4,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "tie_word_embeddings": False,
    "dtype": "bfloat16", "use_cache": True,
}


def jais2_weights(c):
    return llama_weights(c, bias=True)


# six heads: a count that is no power of two takes ALiBi slopes of its own
JAIS = {
    "_name_or_path": "", "activation_function": "swiglu", "alibi_scaling": None, "architectures": ["JAISLMHeadModel"],
    "attn_pdrop": 0.0,
    "auto_map": {"AutoConfig": "configuration_jais.JAISConfig", "AutoModel": "modeling_jais.JAISModel",
                 "AutoModelForCausalLM": "modeling_jais.JAISLMHeadModel"},
    "bos_token_id": 0, "embd_pdrop": 0.0, "eos_token_id": 1, "initializer_range": 0.02, "layer_norm_epsilon": 1e-05,
    "model_type": "jais", "mup_embeddings_scale": 9.1705785388303, "mup_output_alpha": 1.09518349815769,
    "mup_scale_qk_dot_by_d": True, "mup_width_scale": 0.5, "n_embd": 48, "n_head": 6, "n_inner": 128, "n_layer": 2,
    "n_positions": 512, "pad_token_id": 2, "position_embedding_type": "alibi", "reorder_and_upcast_attn": False,
    "resid_pdrop": 0.0, "scale_attn_by_inverse_layer_idx": False, "scale_attn_weights": True, "torch_dtype": "float32",
    "use_cache": True, "vocab_size": VOCAB,
}


def alibi_slopes(heads):
    whole = 2 ** heads.bit_length() // 2
    return [2 ** (-8 * (h + 1 if h < whole else h - whole + 0.5) / whole) for h in range(heads)]


def jais_weights(c):
    hidden, ff = c["n_embd"], c["n_inner"]
    tensors = {
        "transformer.wte.weight": rand(VOCAB, hidden), "transformer.ln_f.weight": norm(hidden),
        "transformer.ln_f.bias": rand(hidden), "lm_head.weight": rand(VOCAB, hidden),
        "transformer.relative_pe.slopes": torch.tensor(alibi_slopes(c["n_head"])).unsqueeze(-1),
    }
    for layer in range(c["n_layer"]):
        p = f"transformer.h.{layer}"
        # Conv1D: [in, out]
        for name, shape in {"attn.c_attn": (hidden, 3 * hidden), "attn.c_proj": (hidden, hidden),
                            "mlp.c_fc": (hidden, ff), "mlp.c_fc2": (hidden, ff), "mlp.c_proj": (ff, hidden)}.items():
            tensors |= {f"{p}.{name}.weight": rand(*shape), f"{p}.{name}.bias": rand(shape[1])}
        for name in ["ln_1", "ln_2"]:
            tensors |= {f"{p}.{name}.weight": norm(hidden), f"{p}.{name}.bias": rand(hidden)}
    return {name: tensor.float() for name, tensor in tensors.items()}


def jais_model(checkpoint):
    import transformers.pytorch_utils as pytorch_utils
    from transformers import PreTrainedConfig, PreTrainedModel

    # what transformers 5 dropped; the pruning and parallel helpers are only imported
    PreTrainedConfig.add_cross_attention = False
    pytorch_utils.find_pruneable_heads_and_indices = pytorch_utils.prune_conv1d_layer = None
    parallel = types.ModuleType("transformers.utils.model_parallel_utils")
    parallel.assert_device_map = parallel.get_device_map = None
    sys.modules.setdefault(parallel.__name__, parallel)
    PreTrainedModel.get_head_mask = lambda self, mask, layers: [None] * layers
    return remote_model(checkpoint)


# the published ten heads over five K/V heads, with a wrong `num_key_value_heads` as published
PLAMO = {
    "architectures": ["PlamoForCausalLM"],
    "auto_map": {"AutoConfig": "modeling_plamo.PlamoConfig", "AutoModelForCausalLM": "modeling_plamo.PlamoForCausalLM"},
    "bos_token_id": 0, "eos_token_id": 1, "hidden_act": "silu", "hidden_size": 80, "initializer_range": 0.02,
    "intermediate_size": 96, "max_position_embeddings": 512, "model_type": "plamo", "n_shared_head": 2,
    "num_attention_heads": 10, "num_hidden_layers": 2, "num_key_value_heads": 10, "pad_token_id": 2,
    "rms_norm_eps": 1e-06, "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
    "vocab_size": VOCAB,
}


def plamo_weights(c):
    shape = c | {"num_key_value_heads": 5, "head_dim": 8}
    tensors = llama_weights(shape, mlp=("gate_proj", "up_proj", "down_proj"))
    return {
        name.replace("model.layers.", "model.layers.layers.").replace(".input_layernorm.", ".norm."): tensor
        for name, tensor in tensors.items() if "post_attention_layernorm" not in name
    }


PLAMO2 = IDS | {
    "architectures": ["Plamo2ForCausalLM"], "attention_window_size": 8,
    "auto_map": {"AutoConfig": "modeling_plamo.Plamo2Config", "AutoModelForCausalLM": "modeling_plamo.Plamo2ForCausalLM"},
    "eval_attention_n_bit": None, "eval_mlp_n_bit": None, "fp8_accum_dtype": "bfloat16", "full_attention_idx": [3],
    "hidden_size": HIDDEN, "hidden_size_per_head": 16, "image_feature_size": None, "image_proj_type": "linear",
    "image_token_id": None, "intermediate_size": 96, "linear_type": "fp8", "mamba_chunk_size": 256, "mamba_d_conv": 4,
    "mamba_d_state": 8, "mamba_enabled": True, "mamba_num_heads": 4, "mamba_step": 2,
    "max_position_embeddings": 10485760, "model_type": "plamo2", "num_attention_heads": 4, "num_hidden_layers": 4,
    "num_key_value_heads": 1, "rms_norm_eps": 1e-06, "rope_local_theta": 10000, "rope_theta": 1000000,
    "sliding_window": 8, "torch_dtype": "float32", "use_cache": True, "use_predefined_initial_state": False,
}


def plamo2_weights(c):
    hidden, ff, head, state = c["hidden_size"], c["intermediate_size"], c["hidden_size_per_head"], c["mamba_d_state"]
    q, kv, heads = c["num_attention_heads"], c["num_key_value_heads"], c["mamba_num_heads"]
    inner, rank = heads * head, max(64, hidden // 16)
    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm.weight": rand(hidden)}
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.layers.{layer}"
        tensors |= {
            f"{p}.mlp.gate_up_proj.weight": rand(2 * ff, hidden), f"{p}.mlp.down_proj.weight": rand(hidden, ff),
        }
        for name in ["pre_mixer_norm", "post_mixer_norm", "pre_mlp_norm", "post_mlp_norm"]:
            tensors[f"{p}.{name}.weight"] = rand(hidden)
        if layer % 2 == 1:
            tensors |= {
                f"{p}.mixer.qkv_proj.weight": rand((q + 2 * kv) * head, hidden),
                f"{p}.mixer.o_proj.weight": rand(hidden, q * head),
                f"{p}.mixer.q_weight": norm((q, head), BF16), f"{p}.mixer.k_weight": norm((kv, head), BF16),
            }
            continue
        tensors |= {
            f"{p}.mixer.in_proj.weight": rand(2 * inner, hidden), f"{p}.mixer.conv1d.weight": rand(inner, 1, 4),
            f"{p}.mixer.bcdt_proj.weight": rand(rank + 2 * state, inner), f"{p}.mixer.dt_proj.weight": rand(heads, rank),
            f"{p}.mixer.dt_bias": rand(heads), f"{p}.mixer.A_log": torch.arange(1, heads + 1).log().to(BF16),
            f"{p}.mixer.D": norm(heads, BF16), f"{p}.mixer.dt_norm_weight": norm(rank, BF16),
            f"{p}.mixer.B_norm_weight": norm(state, BF16), f"{p}.mixer.C_norm_weight": norm(state, BF16),
            f"{p}.mixer.out_proj.weight": rand(hidden, inner),
        }
    # the published weights have steps whose exponential is past f32, and out_proj inputs whose Q8 block scale is past f16
    tensors["model.layers.layers.0.mixer.dt_bias"][0] = 100
    tensors["model.layers.layers.2.mixer.dt_bias"] += 1e8
    return {name: tensor.float() for name, tensor in tensors.items()}


# the one-token steps of mamba_ssm's and causal_conv1d's reference functions, whose packages need a CUDA build; run a
# token at a time they are the scan too
def install_mamba_steps():
    from torch.nn import functional as F

    def state_update(state, x, dt, A, B, C, D, z, dt_bias, dt_softplus):
        dt = F.softplus(dt + dt_bias)
        state.copy_(state * torch.exp(dt[..., None] * A) + dt[..., None] * B[:, :, None] * x[..., None])
        return ((state * C[:, :, None]).sum(-1) + D * x) * F.silu(z)

    def conv_update(x, conv_state, weight, activation):
        window = torch.cat([conv_state, x], -1)
        conv_state.copy_(window[..., 1:])
        return F.silu((window * weight).sum(-1, keepdim=True))

    def conv(x, weight, initial_states, return_final_states, activation):
        width = weight.shape[-1]
        if initial_states is None:
            initial_states = x.new_zeros(*x.shape[:2], width - 1)
        window = torch.cat([initial_states, x], -1)
        return F.silu(F.conv1d(window, weight[:, None], groups=len(weight))), window[..., 1 - width :].clone()

    ops = types.SimpleNamespace(triton=types.SimpleNamespace(
        selective_state_update=types.SimpleNamespace(selective_state_update_ref=state_update)))
    modules = {"mamba_ssm": {"ops": ops}, "causal_conv1d": {},
               "causal_conv1d.causal_conv1d_interface": {"causal_conv1d_update_ref": conv_update, "causal_conv1d_ref": conv}}
    for name, members in modules.items():
        sys.modules[name] = types.ModuleType(name)
        vars(sys.modules[name]).update(members, __path__=[])
    sys.modules["causal_conv1d"].causal_conv1d_interface = sys.modules["causal_conv1d.causal_conv1d_interface"]


def plamo2_model(checkpoint):
    install_mamba_steps()
    model = remote_model(checkpoint)
    # a prompt with no cache would go through the chunked scan the packages have to bring
    return lambda **inputs: model(**inputs | {"past_key_values": inputs["past_key_values"] or model_cache(model)})


def model_cache(model):
    return sys.modules[type(model).__module__].Plamo2Cache(model.config)


# YaRN's range ends between whole frequencies, and no norm is 1 without the offset its module adds
PLAMO3 = IDS | {
    "architectures": ["Plamo3ForCausalLM"],
    "auto_map": {"AutoConfig": "modeling_plamo.Plamo3Config", "AutoModelForCausalLM": "modeling_plamo.Plamo3ForCausalLM"},
    "dtype": "bfloat16", "head_dim": 32, "hidden_size": HIDDEN, "image_feature_size": None, "image_proj_type": "linear",
    "image_token_id": None, "initial_context_length": 512, "intermediate_size": 96, "linear_type": "normal",
    "max_position_embeddings": 4096, "model_type": "plamo3", "num_attention_heads": 4, "num_hidden_layers": 4,
    "num_key_value_heads": 1, "rms_norm_eps": 1e-06, "rope_local_theta": 10000, "rope_scaling_factor": 8.0,
    "rope_theta": 1000000, "scale_embedding": False, "sliding_window_pattern": 2, "tie_word_embeddings": False,
    "use_cache": True, "window_size": 8,
}


def plamo3_weights(c):
    hidden, ff, head = c["hidden_size"], c["intermediate_size"], c["head_dim"]
    q, kv = c["num_attention_heads"] * head, c["num_key_value_heads"] * head
    tensors = {
        "model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm.weight": rand(hidden),
        "lm_head.weight": rand(VOCAB, hidden),
    }
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.layers.{layer}"
        tensors |= {
            f"{p}.mixer.qkv_proj.weight": rand(q + 2 * kv, hidden), f"{p}.mixer.o_proj.weight": rand(hidden, q),
            f"{p}.mixer.q_norm.weight": rand(head), f"{p}.mixer.k_norm.weight": rand(head),
            f"{p}.mlp.gate_up_proj.weight": rand(2 * ff, hidden), f"{p}.mlp.down_proj.weight": rand(hidden, ff),
        }
        for name in ["pre_mixer_norm", "post_mixer_norm", "pre_mlp_norm", "post_mlp_norm"]:
            tensors[f"{p}.{name}.weight"] = rand(hidden)
    return tensors


APERTUS = IDS | {
    "architectures": ["ApertusForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "dtype": "bfloat16",
    "head_dim": 16, "hidden_act": "xielu", "hidden_dropout": 0.0, "hidden_size": HIDDEN, "initializer_range": 0.02,
    "intermediate_size": 160, "max_position_embeddings": 512, "mlp_bias": False, "model_type": "apertus",
    "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 1, "post_norm": False, "qk_norm": True,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {"factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                     "original_max_position_embeddings": 64, "rope_type": "llama3", "type": "llama3"},
    "rope_theta": 12000000, "tie_word_embeddings": False, "use_cache": True,
}
# alpha_p, alpha_n, beta and eps of each layer
XIELU = [(-0.5, 1.25, 0.5, -0.25), (0.25, -0.75, 0.25, -0.5)]


def apertus_weights(c):
    tensors = {
        name.replace("input_layernorm", "attention_layernorm")
            .replace("post_attention_layernorm", "feedforward_layernorm"): tensor
        for name, tensor in llama_weights(c).items()
    }
    for layer, (alpha_p, alpha_n, beta, eps) in enumerate(XIELU):
        p = f"model.layers.{layer}"
        tensors |= {
            f"{p}.self_attn.q_norm.weight": norm(16, BF16), f"{p}.self_attn.k_norm.weight": norm(16, BF16),
            f"{p}.mlp.act_fn.alpha_p": torch.tensor([alpha_p], dtype=BF16),
            f"{p}.mlp.act_fn.alpha_n": torch.tensor([alpha_n], dtype=BF16),
            f"{p}.mlp.act_fn.beta": torch.tensor(beta, dtype=BF16),
            f"{p}.mlp.act_fn.eps": torch.tensor(eps, dtype=BF16),
        }
    return tensors


# as published, the heads are wider than the hidden size
NANBEIGE = IDS | {
    "architectures": ["NanbeigeForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_nanbeige.NanbeigeConfig", "AutoModel": "modeling_nanbeige.NanbeigeModel",
                 "AutoModelForCausalLM": "modeling_nanbeige.NanbeigeForCausalLM"},
    "head_dim": 16, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96,
    "kv_channels": 16, "loop_loss_weights": [], "max_position_embeddings": 512, "model_type": "nanbeige",
    "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2, "num_loops": 2, "pretraining_tp": 1,
    "rms_norm_eps": 1e-05, "rope_scaling": None, "rope_theta": 70000000, "skip_loop_final_norm": False,
    "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
}


def nanbeige_weights(c):
    return llama_weights(c, mlp=("gate_proj", "up_proj", "down_proj"))


def legacy_cache_model(checkpoint, **overrides):
    from transformers import DynamicCache

    # what transformers 5 dropped: no cache starts an empty one, which stays a cache
    DynamicCache.from_legacy_cache = classmethod(lambda cls, _: cls())
    DynamicCache.to_legacy_cache = lambda self: self
    DynamicCache.get_max_length = lambda self, *_: None
    DynamicCache.get_usable_length = lambda self, *_: self.get_seq_length()
    restore_default_rope_init()
    return remote_model(checkpoint, **overrides)


INTERNLM2 = IDS | {
    "architectures": ["InternLM2ForCausalLM"], "attn_implementation": "eager",
    "auto_map": {"AutoConfig": "configuration_internlm2.InternLM2Config",
                 "AutoModel": "modeling_internlm2.InternLM2ForCausalLM",
                 "AutoModelForCausalLM": "modeling_internlm2.InternLM2ForCausalLM"},
    "bias": False, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96,
    "max_position_embeddings": 512, "model_type": "internlm2", "num_attention_heads": 4, "num_hidden_layers": 2,
    "num_key_value_heads": 2, "rms_norm_eps": 1e-05, "rope_scaling": {"type": "dynamic", "factor": 2.0},
    "rope_theta": 1000000, "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
}
INTERNLM3 = IDS | {
    "architectures": ["InternLM3ForCausalLM"], "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_internlm3.InternLM3Config",
                 "AutoModel": "modeling_internlm3.InternLM3Model",
                 "AutoModelForCausalLM": "modeling_internlm3.InternLM3ForCausalLM"},
    "bias": False, "head_dim": 8, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02,
    "intermediate_size": 96, "max_position_embeddings": 512, "model_type": "internlm3", "num_attention_heads": 4,
    "num_hidden_layers": 2, "num_key_value_heads": 2, "qkv_bias": False, "rms_norm_eps": 1e-05,
    "rope_scaling": {"factor": 6.0, "rope_type": "dynamic"}, "rope_theta": 50000000, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "use_cache": True,
}


def internlm3_weights(c):
    return llama_weights(c, mlp=("gate_proj", "up_proj", "down_proj"))


def internlm3_model(checkpoint):
    import transformers.utils

    # what transformers 5 calls TransformersKwargs
    transformers.utils.LossKwargs = transformers.utils.TransformersKwargs
    return legacy_cache_model(checkpoint)


# their factors for the context they were trained on are the ones past it too; `tie_word_embeddings` is true when left out
MINICPM = IDS | {
    "architectures": ["MiniCPMForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_minicpm.MiniCPMConfig", "AutoModel": "modeling_minicpm.MiniCPMModel",
                 "AutoModelForCausalLM": "modeling_minicpm.MiniCPMForCausalLM"},
    "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.1, "intermediate_size": 96,
    "max_position_embeddings": 512, "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {"rope_type": "longrope", "long_factor": [1.0, 2.5, 6.0, 9.0], "short_factor": [1.0, 2.5, 6.0, 9.0],
                     "original_max_position_embeddings": 512},
    "torch_dtype": "bfloat16", "use_cache": True, "scale_emb": 12, "dim_model_base": 256, "scale_depth": 1.4,
}
MINICPM3 = IDS | {
    "architectures": ["MiniCPM3ForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_minicpm.MiniCPM3Config", "AutoModel": "modeling_minicpm.MiniCPM3Model",
                 "AutoModelForCausalLM": "modeling_minicpm.MiniCPM3ForCausalLM"},
    "hidden_act": "silu", "initializer_range": 0.1, "hidden_size": HIDDEN, "num_hidden_layers": 2,
    "intermediate_size": 96, "max_position_embeddings": 512, "model_type": "minicpm3", "num_attention_heads": 4,
    "num_key_value_heads": 4, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "q_lora_rank": 24, "kv_lora_rank": 16,
    "rms_norm_eps": 1e-05,
    "rope_scaling": {"type": "longrope", "long_factor": [1.0, 6.0], "short_factor": [1.0, 6.0],
                     "original_max_position_embeddings": 512},
    "torch_dtype": "bfloat16", "use_cache": True, "scale_emb": 12, "dim_model_base": 256, "scale_depth": 1.4,
}


def minicpm_weights(c):
    heads = {"head_dim": c["hidden_size"] // c["num_attention_heads"]}
    tensors = llama_weights(c | heads, mlp=("gate_proj", "up_proj", "down_proj"))
    del tensors["lm_head.weight"]
    # tied and scaled by 12, larger ones would answer each token with itself
    tensors["model.embed_tokens.weight"] /= 8
    return tensors


def minicpm_model(checkpoint):
    import transformers.utils.import_utils
    from transformers import DynamicCache

    from transformers import PreTrainedConfig

    validate = PreTrainedConfig.validate_rope
    PreTrainedConfig.validate_rope = lambda self, ignore_keys=None: validate(self)
    transformers.utils.import_utils.is_torch_fx_available = lambda: False
    DynamicCache.get_usable_length = lambda self, _, layer=0: self.get_seq_length(layer)
    model = legacy_cache_model(checkpoint)

    def forward(input_ids, past_key_values=None, use_cache=False):
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        return model(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)

    return forward


def minicpm3_weights(c):
    hidden, heads, q_rank, kv_rank = c["hidden_size"], c["num_attention_heads"], c["q_lora_rank"], c["kv_lora_rank"]
    plain, rotary = c["qk_nope_head_dim"], c["qk_rope_head_dim"]
    tensors = {k: v for k, v in minicpm_weights(c).items() if ".self_attn." not in k}
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}.self_attn"
        tensors |= {
            f"{p}.q_a_proj.weight": rand(q_rank, hidden), f"{p}.q_a_layernorm.weight": norm(q_rank, BF16),
            f"{p}.q_b_proj.weight": rand(heads * (plain + rotary), q_rank),
            f"{p}.kv_a_proj_with_mqa.weight": rand(kv_rank + rotary, hidden),
            f"{p}.kv_a_layernorm.weight": norm(kv_rank, BF16),
            f"{p}.kv_b_proj.weight": rand(heads * plain + hidden, kv_rank), f"{p}.o_proj.weight": rand(hidden, hidden),
        }
    return tensors


# these converters read SentencePiece's file
# llama.cpp's converter calls itself without end for every tensor but the fused projection
def patch_baichuan_converter():
    from conversion.baichuan import BaichuanModel

    fused = BaichuanModel.modify_tensors

    def modify_tensors(self, data, name, bid):
        if "W_pack" in name:
            return fused(self, data, name, bid)
        return [(self.map_tensor_name(name), data)]

    BaichuanModel.modify_tensors = modify_tensors


def patch_sentencepiece_converters():
    from conversion.arctic import ArcticModel
    from conversion.baichuan import BaichuanModel
    from conversion.base import TextModel
    from conversion.deci import DeciModel
    from conversion.internlm import InternLM2Model, InternLM3Model
    from conversion.minicpm import MiniCPM3Model, MiniCPMModel
    from conversion.openelm import OpenELMModel
    from conversion.orion import OrionModel
    from conversion.pangu import PanguEmbeddedModel

    for model in [ArcticModel, BaichuanModel, DeciModel, InternLM2Model, InternLM3Model, MiniCPMModel, MiniCPM3Model, OpenELMModel, OrionModel,
                  PanguEmbeddedModel]:
        model.set_vocab = TextModel._set_vocab_gpt2


BEAM = IDS | {
    "architectures": ["BeamForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "final_logit_softcapping": 30.0, "head_dim": 16, "hidden_act": "silu", "hidden_size": HIDDEN,
    "initializer_range": 0.02, "intermediate_size": 96, "max_position_embeddings": 512,
    "layer_types": ["sliding_attention", "full_attention"] * 2, "mlp_layer_types": ["dense"] + ["sparse"] * 3,
    "model_type": "beam", "moe_intermediate_size": 32, "n_group": 4, "norm_topk_prob": True, "num_attention_heads": 4,
    "num_experts": 8, "num_experts_per_tok": 3, "num_hidden_layers": 4, "num_key_value_heads": 2,
    "output_router_logits": False, "rms_norm_eps": 1e-06,
    "rope_parameters": {"full_attention": None, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
    "routed_scaling_factor": 2.5, "sliding_window": 8, "tie_word_embeddings": False, "topk_group": 2, "use_cache": True,
}


def beam_weights(c):
    q, kv, hidden, ff = 4 * 16, 2 * 16, c["hidden_size"], c["moe_intermediate_size"]
    # logits large enough for the soft cap to show
    tensors = {
        "model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm.weight": norm(hidden, BF16),
        "lm_head.weight": rand(VOCAB, hidden, std=0.6),
    }

    def mlp(prefix, size):
        return {f"{prefix}.gate_proj.weight": rand(size, hidden), f"{prefix}.up_proj.weight": rand(size, hidden),
                f"{prefix}.down_proj.weight": rand(hidden, size)}

    for layer, kind in enumerate(c["mlp_layer_types"]):
        p = f"model.layers.{layer}"
        a, m = f"{p}.self_attn", f"{p}.mlp"
        for name in ["input", "post_attention", "pre_feedforward", "post_feedforward"]:
            tensors[f"{p}.{name}_layernorm.weight"] = norm(hidden, BF16)
        tensors |= {
            f"{a}.q_proj.weight": rand(q, hidden), f"{a}.k_proj.weight": rand(kv, hidden),
            f"{a}.v_proj.weight": rand(kv, hidden), f"{a}.o_proj.weight": rand(hidden, q),
            f"{a}.gate_proj.weight": rand(q, hidden), f"{a}.gate_bias": rand(4, std=2.0),
            f"{a}.q_norm.weight": norm(16, BF16), f"{a}.k_norm.weight": norm(16, BF16),
        }
        if kind == "dense":
            tensors |= mlp(m, c["intermediate_size"])
            continue
        tensors |= {
            f"{m}.gate.weight": rand(c["num_experts"], hidden).float(),
            f"{m}.gate.e_score_correction_bias": rand(c["num_experts"]).float(),
        }
        for e in range(c["num_experts"]):
            tensors |= mlp(f"{m}.experts.{e}", ff)
    return tensors


def beam_model(checkpoint):
    """vLLM's Beam in plain PyTorch, as neither transformers nor the repository has code for it."""
    from safetensors.torch import load_file
    from torch.nn import functional as F

    c = json.loads((checkpoint / "config.json").read_text())
    w = {name: tensor.float() for name, tensor in load_file(checkpoint / "model.safetensors").items()}
    heads, kv_heads, dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    theta = c["rope_parameters"]["sliding_attention"]["rope_theta"]

    def rms(x, name):
        return x * (x.square().mean(-1, keepdim=True) + c["rms_norm_eps"]).rsqrt() * w[f"{name}.weight"]

    def rotate(x, positions):
        angles = positions[:, None] / theta ** (torch.arange(0, dim, 2) / dim)
        cos, sin = (f(torch.cat([angles, angles], -1))[:, None] for f in (torch.cos, torch.sin))
        half = torch.cat([-x[..., dim // 2 :], x[..., : dim // 2]], -1)
        return x * cos + half * sin

    def attention(x, p, sliding, start, cache):
        q, k, v = (F.linear(x, w[f"{p}.{n}_proj.weight"]).unflatten(-1, (-1, dim)) for n in "qkv")
        q, k = rms(q, f"{p}.q_norm"), rms(k, f"{p}.k_norm")
        positions = torch.arange(start, start + x.shape[1]).float()
        if sliding:
            q, k = rotate(q, positions), rotate(k, positions)
        else:
            q = q * ((1 + (positions + 1) / 2048) ** 0.1)[:, None, None]
        if p in cache:
            k, v = torch.cat([cache[p][0], k], 1), torch.cat([cache[p][1], v], 1)
        cache[p] = k, v
        out = masked_attention(q, k, v, dim**-0.5, c["sliding_window"] if sliding else None)
        gate = F.linear(x, w[f"{p}.gate_proj.weight"]).unflatten(-1, (heads, dim)) + w[f"{p}.gate_bias"][:, None]
        return F.linear((out * gate.sigmoid()).flatten(-2), w[f"{p}.o_proj.weight"])

    def mlp(x, p):
        gated = F.silu(F.linear(x, w[f"{p}.gate_proj.weight"])) * F.linear(x, w[f"{p}.up_proj.weight"])
        return F.linear(gated, w[f"{p}.down_proj.weight"])

    def experts(x, p):
        scores = F.linear(x, w[f"{p}.gate.weight"]).sigmoid()
        biased = scores + w[f"{p}.gate.e_score_correction_bias"]
        if c["n_group"]:
            grouped = biased.unflatten(-1, (c["n_group"], -1))
            groups = grouped.topk(2, -1).values.sum(-1).topk(c["topk_group"], -1).indices
            kept = torch.zeros(grouped.shape[:-1], dtype=torch.bool).scatter(-1, groups, True)
            biased = grouped.masked_fill(~kept[..., None], float("-inf")).flatten(-2)
        chosen = biased.topk(c["num_experts_per_tok"], -1).indices
        weights = torch.zeros_like(scores).scatter(-1, chosen, scores.gather(-1, chosen))
        weights = weights / weights.sum(-1, keepdim=True) * c["routed_scaling_factor"]
        return sum(mlp(x, f"{p}.experts.{e}") * weights[..., e, None] for e in range(c["num_experts"]))

    # the `n`th sum of the stack counts the embeddings and the outputs before it as `n` equal shares
    def add(out, residual, n):
        return out / n**0.5 + residual * ((n - 1) / n) ** 0.5

    def forward(input_ids, past_key_values, use_cache):
        cache = past_key_values or {"seen": 0}
        x = F.embedding(input_ids, w["model.embed_tokens.weight"])
        for layer, (kind, ffn) in enumerate(zip(c["layer_types"], c["mlp_layer_types"])):
            p = f"model.layers.{layer}"
            out = attention(rms(x, f"{p}.input_layernorm"), f"{p}.self_attn", kind == "sliding_attention",
                            cache["seen"], cache)
            x = add(rms(out, f"{p}.post_attention_layernorm"), x, 2 * layer + 2)
            out = (mlp if ffn == "dense" else experts)(rms(x, f"{p}.pre_feedforward_layernorm"), f"{p}.mlp")
            x = add(rms(out, f"{p}.post_feedforward_layernorm"), x, 2 * layer + 3)
        cache["seen"] += input_ids.shape[1]
        cap = c["final_logit_softcapping"]
        logits = cap * torch.tanh(F.linear(rms(x, "model.norm"), w["lm_head.weight"]) / cap)
        return types.SimpleNamespace(logits=logits, past_key_values=cache)

    return forward


CHAMELEON = IDS | {
    "architectures": ["ChameleonForConditionalGeneration"], "attention_bias": False, "attention_dropout": 0.0,
    "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96,
    "max_position_embeddings": 4096, "mlp_bias": False, "model_parallel_size": 1, "model_type": "chameleon",
    "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 4, "rms_norm_eps": 1e-05,
    "rope_scaling": None, "rope_theta": 10000.0, "swin_norm": False, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "use_cache": True,
    "vocabulary_map": {"<image>": 6} | {f"IMGIMG{letter}Z": 267 + i for i, letter in enumerate("ABCDE")},
    "vq_config": {"attn_resolutions": [], "ch": 32, "ch_mult": [1], "double_z": False, "embed_dim": 4,
                  "model_type": "chameleon_vqgan", "n_embed": 5, "num_embeddings": 5, "num_res_blocks": 1, "out_ch": 3,
                  "out_channels": 3, "resolution": 16, "z_channels": 4},
}
CHAMELEON_SWIN = CHAMELEON | {"swin_norm": True}


def chameleon_weights(c):
    head = c["hidden_size"] // c["num_attention_heads"]
    tensors = llama_weights(c | {"head_dim": head}, mlp=("gate_proj", "up_proj", "down_proj"))
    # what a text model leaves alone
    tensors["model.vqmodel.quantize.embedding.weight"] = rand(c["vq_config"]["n_embed"], c["vq_config"]["embed_dim"])
    for layer in range(c["num_hidden_layers"]):
        for name in ["q_norm", "k_norm"]:
            # one shard's values repeated for each head, which is how the 7B was published and all a GGUF keeps
            for part, values in [("weight", 1 + 0.5 * torch.randn(1, head)), ("bias", torch.randn(1, head))]:
                values = values.repeat(c["num_attention_heads"], 1).to(BF16)
                tensors[f"model.layers.{layer}.self_attn.{name}.{part}"] = values
    return tensors


def chameleon_model(checkpoint):
    from transformers import ChameleonForConditionalGeneration

    model, info = ChameleonForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    missing = [name for name in info["missing_keys"] if not name.startswith("model.vqmodel.")]
    assert not missing and not info["unexpected_keys"] and not info["mismatched_keys"], info
    return model.eval()


def name_image_tokens(checkpoint):
    path = checkpoint / "tokenizer.json"
    tokenizer = json.loads(path.read_text())
    names = {id: name for name, id in CHAMELEON["vocabulary_map"].items() if name.startswith("IMGIMG")}
    vocab = tokenizer["model"]["vocab"]
    tokenizer["model"]["vocab"] = {name: id for name, id in vocab.items() if id not in names} \
        | {name: id for id, name in names.items()}
    path.write_text(json.dumps(tokenizer))


COHERE = IDS | {
    "architectures": ["CohereForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "hidden_act": "silu",
    "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96, "layer_norm_eps": 1e-05,
    "logit_scale": 0.0625, "max_position_embeddings": 512, "model_type": "cohere", "num_attention_heads": 4,
    "num_hidden_layers": 2, "num_key_value_heads": 2, "rope_theta": 4000000, "torch_dtype": "bfloat16",
    "use_cache": True, "use_qk_norm": False,
}
COHERE_PLUS = COHERE | {"logit_scale": 0.8333333333333334, "rope_theta": 8000000, "use_qk_norm": True}
COHERE2 = IDS | {
    "architectures": ["Cohere2ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "cache_implementation": "hybrid", "head_dim": 8, "hidden_act": "silu", "hidden_size": HIDDEN,
    "initializer_range": 0.02, "intermediate_size": 96, "layer_norm_eps": 1e-05, "layer_switch": 4, "logit_scale": 0.25,
    "max_position_embeddings": 512, "model_type": "cohere2", "num_attention_heads": 4, "num_hidden_layers": 4,
    "num_key_value_heads": 2, "order_of_interleaved_layers": "local_attn_first", "position_embedding_type": "rope_gptj",
    "rope_scaling": None, "rope_theta": 50000, "rotary_pct": 1.0, "sliding_window": 6, "sliding_window_pattern": 4,
    "torch_dtype": "bfloat16", "use_cache": True, "use_embedding_sharing": True, "use_gated_activation": True,
    "use_parallel_block": True, "use_parallel_embedding": True,
}
COHERE2_MOE = IDS | {
    "architectures": ["Cohere2MoeForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "dtype": "bfloat16",
    "expert_selection_fn": "sigmoid", "first_k_dense_replace": 1, "head_dim": 16, "hidden_act": "silu",
    "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 48, "layer_norm_eps": 1e-05,
    "layer_types": ["full_attention", *["sliding_attention"] * 3, "full_attention"], "logit_scale": 1.0,
    "max_position_embeddings": 512, "model_type": "cohere2_moe", "norm_topk_prob": False, "num_attention_heads": 4,
    "num_experts": 6, "num_experts_per_tok": 2, "num_hidden_layers": 5, "num_key_value_heads": 2,
    "num_shared_experts": 0, "prefix_dense_intermediate_size": 96, "prefix_dense_sliding_window_pattern": 1,
    "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 50000, "shared_expert_combination_strategy": "average",
    "sliding_window": 6, "use_cache": True, "use_gated_activation": True, "use_parallel_block": True,
    "use_parallel_embedding": False, "use_qk_norm": False,
}


def cohere_weights(c, prefix="model", std=0.3):
    hidden, heads, kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    head = c.get("head_dim", hidden // heads)
    # the head is the embedding, whose rows the logit scale divides
    tensors = {f"{prefix}.embed_tokens.weight": rand(c["vocab_size"], hidden, std=std / c["logit_scale"] ** 0.5),
               f"{prefix}.norm.weight": norm(hidden, BF16)}

    def mlp(name, ff):
        shapes = {"gate_proj": (ff, hidden), "up_proj": (ff, hidden), "down_proj": (hidden, ff)}
        tensors.update({f"{name}.{part}.weight": rand(*shape, std=std) for part, shape in shapes.items()})

    for layer in range(c["num_hidden_layers"]):
        p = f"{prefix}.layers.{layer}"
        tensors[f"{p}.input_layernorm.weight"] = norm(hidden, BF16)
        shapes = {"q_proj": (heads * head, hidden), "k_proj": (kv * head, hidden), "v_proj": (kv * head, hidden),
                  "o_proj": (hidden, heads * head)}
        tensors |= {f"{p}.self_attn.{name}.weight": rand(*shape, std=std) for name, shape in shapes.items()}
        if c.get("use_qk_norm"):
            tensors |= {f"{p}.self_attn.{name}.weight": (1 + 0.5 * torch.randn(n, head)).to(BF16)
                        for name, n in [("q_norm", heads), ("k_norm", kv)]}
        if "num_experts" not in c or layer < c["first_k_dense_replace"]:
            mlp(f"{p}.mlp", c.get("prefix_dense_intermediate_size", c["intermediate_size"]))
            continue
        tensors[f"{p}.mlp.gate.weight"] = rand(c["num_experts"], hidden, std=std)
        for expert in range(c["num_experts"]):
            mlp(f"{p}.mlp.experts.{expert}", c["intermediate_size"])
        if c["num_shared_experts"]:
            mlp(f"{p}.mlp.shared_experts", c["num_shared_experts"] * c["intermediate_size"])
    return tensors


DOTS1 = {
    "architectures": ["Dots1ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": None,
    "eos_token_id": 1, "first_k_dense_replace": 1, "hidden_act": "silu", "hidden_size": HIDDEN,
    "initializer_range": 0.02, "intermediate_size": 96, "max_position_embeddings": 512, "model_type": "dots1",
    "moe_intermediate_size": 48, "moe_layer_freq": 1, "n_routed_experts": 6, "n_shared_experts": 2,
    "norm_topk_prob": True, "num_attention_heads": 4, "num_experts_per_tok": 2, "num_hidden_layers": 3,
    "num_key_value_heads": 4, "pretraining_tp": 1, "rms_norm_eps": 1e-05, "rope_scaling": None, "rope_theta": 10000000,
    "routed_scaling_factor": 2.5, "scoring_func": "sigmoid", "sliding_window": None, "tie_word_embeddings": False,
    "topk_method": "noaux_tc", "torch_dtype": "bfloat16", "use_cache": True, "use_sliding_window": False,
    "vocab_size": VOCAB,
}


def dots1_weights(c):
    head = c.get("head_dim", c["hidden_size"] // c["num_attention_heads"])
    tensors = llama_weights(c | {"head_dim": head}, mlp=("gate_proj", "up_proj", "down_proj"))
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= {f"{p}.self_attn.{name}.weight": norm(head, BF16) for name in ["q_norm", "k_norm"]}
        if layer < c["first_k_dense_replace"]:
            continue
        for name in ["gate_proj", "up_proj", "down_proj"]:
            del tensors[f"{p}.mlp.{name}.weight"]
        tensors[f"{p}.mlp.gate.weight"] = rand(c["n_routed_experts"], c["hidden_size"])
        tensors[f"{p}.mlp.gate.e_score_correction_bias"] = rand(c["n_routed_experts"], std=0.5)
        experts = {f"experts.{expert}": c["moe_intermediate_size"] for expert in range(c["n_routed_experts"])}
        experts["shared_experts"] = c["n_shared_experts"] * c["moe_intermediate_size"]
        for name, ff in experts.items():
            tensors |= {f"{p}.mlp.{name}.{part}.weight": rand(*shape) for part, shape in {
                "gate_proj": (ff, c["hidden_size"]), "up_proj": (ff, c["hidden_size"]),
                "down_proj": (c["hidden_size"], ff)}.items()}
    return tensors


# hidden_size over each rank is a square, as llama.cpp's converter rounds the latents' scales to bf16
DOTS3 = {
    "architectures": ["Dots3NoteForCausalLM"], "apply_mla_qkv_lora_rescale": True, "attention_bias": False,
    "attention_dropout": 0.0, "attention_gate_type": "headwise", "bos_token_id": 0, "eos_token_id": 1,
    "first_k_dense_replace": 1, "hidden_act": "silu", "hidden_size": 64, "index_head_dim": 64, "index_n_heads": 8,
    "index_topk": 10, "initializer_range": 0.02, "intermediate_size": 96, "kv_lora_rank": 4,
    "layer_types": ["full_attention"] + ["sliding_attention"] * 2 + ["full_attention"],
    "max_position_embeddings": 512, "model_type": "dots3_note", "moe_intermediate_size": 48, "moe_layer_freq": 1,
    "n_routed_experts": 6, "n_shared_experts": 1, "norm_topk_prob": True, "num_attention_heads": 4,
    "num_experts_per_tok": 2, "num_hidden_layers": 4, "num_key_value_heads": 4, "pretraining_tp": 1, "q_lora_rank": 16,
    "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "rms_norm_eps": 1e-05, "rope_scaling": None, "rope_theta": 80000000.0,
    "routed_scaling_factor": 1.0, "scoring_func": "sigmoid", "sliding_window_size": 9,
    "swa_attention_gate_type": "headwise", "swa_head_dim": 32, "swa_kv_lora_rank": 16, "swa_num_attention_heads": 2,
    "swa_num_key_value_heads": 2, "swa_q_lora_rank": 16, "swa_qk_nope_head_dim": 24, "swa_qk_rope_head_dim": 8,
    "swa_rope_theta": 50000.0, "swa_v_head_dim": 16, "tie_word_embeddings": False, "topk_method": "noaux_tc",
    "torch_dtype": "bfloat16", "use_cache": True, "v_head_dim": 16, "vocab_size": VOCAB,
    # the towers' widths alone, for transformers to accept the config
    "vision_config": {"adapter_out_dim": 64}, "audio_config": {"whisper_adapter_out_dim": 64},
}
# not in the fixture, whose checkpoint has no towers: with them it is taken for the multimodal model
DOTS3_TOWERS = ["vision_config", "audio_config"]


def dots3_attention(c, p, sliding):
    of = lambda name: c[f"swa_{name}" if sliding else name]
    hidden, heads, rope = c["hidden_size"], of("num_attention_heads"), of("qk_rope_head_dim")
    q, kv, nope, value = of("q_lora_rank"), of("kv_lora_rank"), of("qk_nope_head_dim"), of("v_head_dim")
    shapes = {"q_a_proj": (q, hidden), "q_b_proj": (heads * (nope + rope), q), "kv_a_proj_with_mqa": (kv + rope, hidden),
              "kv_b_proj": (heads * (nope + value), kv), "o_proj": (hidden, heads * value), "g_proj": (heads, hidden)}
    norms = {"q_a_layernorm": q, "kv_a_layernorm": kv, "k_rope_only_layernorm": rope}
    if not sliding:
        width, indexers = c["index_head_dim"], c["index_n_heads"]
        shapes |= {"indexer.wk": (width, hidden), "indexer.wq_b": (indexers * width, q),
                   "indexer.weights_proj": (indexers, hidden)}
        norms["indexer.k_norm"] = width
    tensors = {f"{p}.{name}.weight": rand(*shape) for name, shape in shapes.items()}
    tensors |= {f"{p}.{name}.weight": norm(width, BF16) for name, width in norms.items()}
    if not sliding:
        tensors[f"{p}.indexer.k_norm.bias"] = rand(c["index_head_dim"])
    return tensors


def dots3_weights(c):
    hidden = c["hidden_size"]
    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden, std=1.0), "model.norm.weight": norm(hidden, BF16),
               "lm_head.weight": rand(VOCAB, hidden)}
    for layer, kind in enumerate(c["layer_types"]):
        p = f"model.layers.{layer}"
        tensors |= dots3_attention(c, f"{p}.self_attn", kind == "sliding_attention")
        tensors |= {f"{p}.{name}.weight": norm(hidden, BF16) for name in ["input_layernorm", "post_attention_layernorm"]}
        if layer < c["first_k_dense_replace"]:
            blocks = {"mlp": c["intermediate_size"]}
        else:
            experts = [f"mlp.experts.{expert}" for expert in range(c["n_routed_experts"])]
            blocks = dict.fromkeys([*experts, "mlp.shared_experts"], c["moe_intermediate_size"])
            tensors[f"{p}.mlp.gate.weight"] = rand(c["n_routed_experts"], hidden)
            tensors[f"{p}.mlp.gate.e_score_correction_bias"] = rand(c["n_routed_experts"], std=0.5).float()
        for name, ff in blocks.items():
            tensors |= {f"{p}.{name}.{part}.weight": rand(*shape) for part, shape in {
                "gate_proj": (ff, hidden), "up_proj": (ff, hidden), "down_proj": (hidden, ff)}.items()}
    return tensors


def dots3_mtp_weights(c):
    """The draft layer: one that slides, with a dense MLP and token embeddings of its own."""
    hidden, ff = c["hidden_size"], c["intermediate_size"]
    p = f"model.layers.{c['num_hidden_layers']}"
    norms = ["input_layernorm", "post_attention_layernorm", "enorm", "hnorm", "shared_head.norm"]
    return dots3_attention(c, f"{p}.self_attn", True) | {f"{p}.{name}.weight": norm(hidden, BF16) for name in norms} | {
        f"{p}.mlp.gate_proj.weight": rand(ff, hidden), f"{p}.mlp.up_proj.weight": rand(ff, hidden),
        f"{p}.mlp.down_proj.weight": rand(hidden, ff), f"{p}.eh_proj.weight": rand(hidden, 2 * hidden),
        "model.mtp.embed_tokens.weight": rand(VOCAB, hidden, std=1.0)}


# the text model alone; transformers has dots3-note from 5.27 on, which looks for compiled kernels unless told not to
def dots3_model(checkpoint):
    from transformers import Dots3NoteForCausalLM

    # the published config leaves these to defaults of the published sizes
    sizes = {"pad_token_id": None, "shared_experts_intermediate_size": DOTS3["moe_intermediate_size"]}
    model, info = Dots3NoteForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager", use_kernels=False, output_loading_info=True, **sizes)
    outside = tuple(f"model.{part}." for part in [f"layers.{DOTS3['num_hidden_layers']}", "mtp"])
    assert all(name.startswith(outside) for name in info.pop("unexpected_keys")) and not any(info.values()), info
    return model.eval()


HY3 = IDS | {
    "architectures": ["HYV3ForCausalLM"], "dtype": "bfloat16", "enable_attention_fp32_softmax": False,
    "enable_lm_head_fp32": True, "enable_moe_fp32_combine": False, "expert_hidden_dim": 24, "first_k_dense_replace": 1,
    "head_dim": 16, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.006, "intermediate_size": 96,
    "max_position_embeddings": 512, "model_type": "hy_v3", "moe_intermediate_size": 24,
    "moe_router_enable_expert_bias": True, "moe_router_use_sigmoid": True, "num_attention_heads": 4, "num_experts": 6,
    "num_experts_per_tok": 2, "num_hidden_layers": 3, "num_key_value_heads": 2, "num_nextn_predict_layers": 1,
    "num_shared_experts": 1, "output_router_logits": True, "qk_norm": True, "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 11158840.0, "rope_type": "default"}, "route_norm": True,
    "router_scaling_factor": 2.826, "tie_word_embeddings": False, "use_cache": True, "use_grouped_mm": False,
}


def gated(name, hidden, ff, std=llama_cpp.STD):
    shapes = {"gate_proj": (ff, hidden), "up_proj": (ff, hidden), "down_proj": (hidden, ff)}
    return {f"{name}.{part}.weight": rand(*shape, std=std) for part, shape in shapes.items()}


def uneven_norm(size):
    """The weight of a stack's last norm that MTP heads can tell the two sides of."""
    return (0.7 * torch.randn(size)).exp().to(BF16)


def hy3_weights(c):
    hidden, layers = c["hidden_size"], c["num_hidden_layers"]
    blocks = layers + c["num_nextn_predict_layers"]
    tensors = llama_weights(c | {"num_hidden_layers": blocks}, mlp=())
    for layer in range(blocks):
        p = f"model.layers.{layer}"
        tensors |= {f"{p}.self_attn.{name}.weight": norm(c["head_dim"], BF16) for name in ["q_norm", "k_norm"]}
        if layer < c["first_k_dense_replace"]:
            tensors |= gated(f"{p}.mlp", hidden, c["intermediate_size"])
            continue
        tensors[f"{p}.mlp.router.gate.weight"] = rand(c["num_experts"], hidden)
        tensors[f"{p}.mlp.expert_bias"] = rand(c["num_experts"], std=0.5)
        for name in ["shared_mlp", *(f"experts.{expert}" for expert in range(c["num_experts"]))]:
            tensors |= gated(f"{p}.mlp.{name}", hidden, c["moe_intermediate_size"])
        if layer >= layers:
            tensors[f"{p}.eh_proj.weight"] = rand(hidden, 2 * hidden)
            tensors |= {f"{p}.{name}.weight": norm(hidden, BF16) for name in ["enorm", "hnorm", "final_layernorm"]}
    return tensors


def hy3_model(checkpoint):
    from transformers import HYV3ForCausalLM

    model, info = HYV3ForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    mtp = f"model.layers.{model.config.num_hidden_layers}."
    unknown = [name for name in info["unexpected_keys"] if not name.startswith(mtp)]
    assert not unknown and not info["missing_keys"] and not info["mismatched_keys"], info
    return model.eval()


# one full layer to three sliding ones, the MTP layers sliding, and caps the weights reach
STEP3P5 = {
    "architectures": ["Step3p5ForCausalLM"], "att_impl_type": "GQA",
    "attention_other_setting": {"attention_type": "sliding_attention", "head_dim": 16, "num_attention_groups": 2,
                                "num_attention_heads": 6, "true_head_dim": 16},
    "auto_map": {"AutoConfig": "configuration_step3p5.Step3p5Config",
                 "AutoModelForCausalLM": "modeling_step3p5.Step3p5ForCausalLM"},
    "bos_token_id": 0, "eos_token_id": [1, 2, 5], "head_dim": 16, "hidden_size": HIDDEN, "intermediate_size": 96,
    "layer_types": ["full_attention", *["sliding_attention"] * 3, "full_attention", *["sliding_attention"] * 3],
    "max_position_embeddings": 512, "max_seq_len": 512, "model_type": "step3p5", "moe_every_n_layer": 1,
    "moe_intermediate_size": 24, "moe_layer_offset": 0, "moe_layers_enum": "1,2,3,4", "moe_num_experts": 6,
    "moe_router_activation": "sigmoid", "moe_router_scaling_factor": 3.0, "moe_top_k": 2, "need_fp32_gate": True,
    "norm_expert_weight": True, "num_attention_groups": 2, "num_attention_heads": 4, "num_hidden_layers": 5,
    "num_nextn_predict_layers": 3, "partial_rotary_factors": [0.5, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0],
    "rope_scaling": {"factor": 2.0, "high_freq_factor": 32.0, "low_freq_factor": 1.0,
                     "original_max_position_embeddings": 32, "rope_type": "llama3"},
    "rope_theta": [5000000.0, *[10000.0] * 3, 5000000.0, *[10000.0] * 3], "share_expert_dim": 24, "sink": False,
    "sliding_window": 8, "swiglu_limits": [0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0],
    "swiglu_limits_shared": [0.0, 0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0], "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "use_head_wise_attn_gate": True, "use_moe": True, "use_moe_router_bias": True,
    "use_qk_norm": True, "use_rope_layers": [], "vocab_size": VOCAB, "yarn_only_types": ["full_attention"],
    "zero_centered": True,
}


def llama3_frequencies(config, device=None, **_):
    """transformers 4's function, which reads the flat config the code below sets for each layer."""
    dim = int(config.head_dim * config.partial_rotary_factor)
    frequencies = 1.0 / config.rope_theta ** (torch.arange(0, dim, 2).float() / dim)
    scaling = config.rope_parameters
    factor, original = scaling["factor"], scaling["original_max_position_embeddings"]
    low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
    lengths = 2 * torch.pi / frequencies
    share = (original / lengths - low) / (high - low)
    smoothed = (1 - share) * frequencies / factor + share * frequencies
    scaled = torch.where(lengths > original / low, frequencies / factor, smoothed)
    return torch.where(lengths < original / high, frequencies, scaled), 1.0


def step3p5_config(config_class, fields):
    """Its code is written for transformers 4, which neither checks `layer_types` nor moves `rope_theta`."""
    late = {name: fields[name] for name in ["layer_types", "rope_theta"]} | {"pad_token_id": None}
    # one name for two things in transformers 5, where a layer that clears one would clear the other
    config_class.rope_scaling = property(lambda _: fields["rope_scaling"], lambda *_: None)
    config = config_class(**{k: v for k, v in fields.items() if k not in (*late, "rope_scaling")})
    for name, value in late.items():
        setattr(config, name, value)
    config._attn_implementation = "eager"
    return config


def rename_mask_arguments(code):
    from transformers import masking_utils

    for name in ["create_causal_mask", "create_sliding_window_causal_mask"]:
        # transformers 5 renamed one argument and dropped another
        def renamed(mask=getattr(masking_utils, name), cache_position=None, **kwargs):
            embeds = kwargs.pop("input_embeds", None)
            return mask(**kwargs if embeds is None else kwargs | {"inputs_embeds": embeds})

        setattr(code, name, renamed)


def step3p5_built(build):
    """`build`'s model, with what its code expects of transformers 4."""
    from transformers.initialization import no_init_weights
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    restore_default_rope_init()
    llama3 = ROPE_INIT_FUNCTIONS["llama3"]
    ROPE_INIT_FUNCTIONS["llama3"] = llama3_frequencies
    # initializing would build every layer's frequencies again, from the config the last one left
    with no_init_weights():
        model = build()
    ROPE_INIT_FUNCTIONS["llama3"] = llama3
    rename_mask_arguments(sys.modules[type(model).__module__])
    return model


def step3p5_model(checkpoint):
    from transformers import DynamicCache
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config_class = get_class_from_dynamic_module("configuration_step3p5.Step3p5Config", checkpoint)
    config = step3p5_config(config_class, json.loads((checkpoint / "config.json").read_text()))
    model = step3p5_built(lambda: remote_model(checkpoint, config))

    def forward(input_ids, past_key_values, use_cache):
        # the code fills the cache it is given and returns none
        cache = past_key_values or DynamicCache()
        return types.SimpleNamespace(
            logits=model(input_ids=input_ids, past_key_values=cache, use_cache=use_cache).logits, past_key_values=cache)

    forward.model = model.model
    return forward


# norms scale by one more than these
def centered(size):
    return 0.5 * norm(size, BF16) - 0.5


def step3p5_weights(c):
    hidden, layers, head = c["hidden_size"], c["num_hidden_layers"], c["head_dim"]
    # an answer has no token that the tokenizer lacks
    lm_head = rand(VOCAB, hidden)
    lm_head[VOCAB - 5:] = 0
    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm.weight": uneven_norm(hidden) - 1,
               "lm_head.weight": lm_head}
    for layer in range(layers + c["num_nextn_predict_layers"]):
        p = f"model.layers.{layer}"
        sliding = c["layer_types"][layer] == "sliding_attention"
        heads = c["attention_other_setting"]["num_attention_heads"] if sliding else c["num_attention_heads"]
        q, kv = heads * head, c["num_attention_groups"] * head
        shapes = {"q_proj": (q, hidden), "k_proj": (kv, hidden), "v_proj": (kv, hidden), "o_proj": (hidden, q),
                  "g_proj": (heads, hidden)}
        tensors |= {f"{p}.self_attn.{name}.weight": rand(*shape) for name, shape in shapes.items()}
        tensors |= {f"{p}.self_attn.{name}.weight": centered(head) for name in ["q_norm", "k_norm"]}
        tensors |= {f"{p}.{name}.weight": centered(hidden) for name in ["input_layernorm", "post_attention_layernorm"]}
        if str(layer) not in c["moe_layers_enum"].split(","):
            tensors |= gated(f"{p}.mlp", hidden, c["intermediate_size"])
        else:
            experts, ff = c["moe_num_experts"], c["moe_intermediate_size"]
            tensors |= gated(f"{p}.share_expert", hidden, c["share_expert_dim"])
            tensors |= {
                f"{p}.moe.gate.weight": rand(experts, hidden), f"{p}.moe.router_bias": rand(experts, std=0.5).float(),
                f"{p}.moe.gate_proj.weight": rand(experts, ff, hidden),
                f"{p}.moe.up_proj.weight": rand(experts, ff, hidden),
                f"{p}.moe.down_proj.weight": rand(experts, hidden, ff),
            }
        if layer >= layers:
            tensors |= {
                f"{p}.enorm.weight": centered(hidden), f"{p}.hnorm.weight": centered(hidden),
                f"{p}.eh_proj.weight": rand(hidden, 2 * hidden),
                f"{p}.transformer.shared_head.norm.weight": centered(hidden),
                f"{p}.transformer.shared_head.output.weight": rand(VOCAB, hidden),
            }
    return tensors


# the published head sizes and K/V heads, which half-precision attention has a kernel of their own for
MIMO_V2_FLASH = {
    "add_full_attention_sink_bias": False, "add_swa_attention_sink_bias": True,
    "architectures": ["MiMoV2FlashForCausalLM"], "attention_bias": False, "attention_chunk_size": 8,
    "attention_dropout": 0.0, "attention_value_scale": 0.707, "head_dim": 192, "hidden_act": "silu", "hidden_size": 16,
    "hybrid_layer_pattern": [0, 1, 1], "initializer_range": 0.02, "intermediate_size": 64, "layernorm_epsilon": 1e-05,
    "max_position_embeddings": 512, "model_type": "mimo_v2_flash", "moe_intermediate_size": 32,
    "moe_layer_freq": [0, 1, 1], "n_group": 1, "n_routed_experts": 8, "n_shared_experts": None, "norm_topk_prob": True,
    "num_attention_heads": 16, "num_experts_per_tok": 3, "num_hidden_layers": 3, "num_key_value_heads": 1,
    "partial_rotary_factor": 0.334, "rope_theta": 5000000, "routed_scaling_factor": None, "scoring_func": "sigmoid",
    "sliding_window": 8, "sliding_window_size": 8, "swa_head_dim": 192, "swa_num_attention_heads": 16,
    "swa_num_key_value_heads": 2, "swa_rope_theta": 10000, "swa_v_head_dim": 128, "tie_word_embeddings": False,
    "topk_group": 1, "topk_method": "noaux_tc", "torch_dtype": "bfloat16", "use_cache": True, "v_head_dim": 128,
    "vocab_size": VOCAB,
}
MIMO_V2 = IDS | MIMO_V2_FLASH | {
    "architectures": ["MiMoV2ForCausalLM"], "attention_projection_layout": "fused_qkv",
    "auto_map": {"AutoConfig": "configuration_mimo_v2.MiMoV2Config", "AutoModel": "modeling_mimo_v2.MiMoV2Model",
                 "AutoModelForCausalLM": "modeling_mimo_v2.MiMoV2ForCausalLM"},
    "head_dim": 24, "hidden_size": HIDDEN, "hybrid_layer_pattern": [0, 1, 1, 0], "model_type": "mimo_v2",
    "moe_layer_freq": [0, 1, 1, 1], "num_attention_heads": 4, "num_hidden_layers": 4,
    "rope_scaling": {"rope_type": "default", "type": "default"}, "rope_theta": 10000000, "swa_head_dim": 24,
    "swa_num_attention_heads": 4, "swa_v_head_dim": 16, "v_head_dim": 16,
}
# a rank's rows of a full layer's q, k and v end within a block, as the published ones do
MIMO_BLOCK = [128, 128]
MXFP4_GROUP, MXFP4_VALUES, E8M0_BIAS = 32, torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6]), 127
MIMO_V2_FP8 = MIMO_V2 | {
    "head_dim": 192, "hybrid_layer_pattern": [0, 1, 1], "layernorm_epsilon": 1e-06, "moe_layer_freq": [0, 1, 1],
    "num_attention_heads": 16, "num_hidden_layers": 3, "num_key_value_heads": 4, "num_nextn_predict_layers": 3,
    "quantization_config": {
        # as published, without the output head and the MTP layers' plain weights
        "activation_scheme": "dynamic", "fmt": "e4m3",
        "ignored_layers": [*(f"model.layers.{i}.self_attn.o_proj" for i in range(3)), "model.decoder.self_attn.o_proj"],
        "mxfp4_block_size": MXFP4_GROUP, "quant_method": "fp8", "store_dtype": "mxfp4", "weight_block_size": MIMO_BLOCK},
    "rope_parameters": {"partial_rotary_factor": 0.334, "rope_theta": 10000000.0, "rope_type": "default", "type": "default"},
    "swa_head_dim": 192, "swa_num_attention_heads": 16, "swa_num_key_value_heads": 8, "swa_v_head_dim": 128,
    "v_head_dim": 128,
}
del MIMO_V2_FP8["rope_scaling"]
MIMO_MTP_LAYERS = 3


def mimo_rows(c, sliding):
    """The rows of a layer's q, k and v."""
    kv = c["swa_num_key_value_heads" if sliding else "num_key_value_heads"]
    return [c["num_attention_heads"] * c["head_dim"], kv * c["head_dim"], kv * c["v_head_dim"]]


def mimo_weights(c, mtp=0):
    hidden, heads = c["hidden_size"], c["num_attention_heads"]
    # an answer has no token that the tokenizer lacks
    lm_head = rand(VOCAB, hidden)
    lm_head[VOCAB - 5:] = 0
    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm.weight": uneven_norm(hidden),
               "lm_head.weight": lm_head}
    layers = [(f"model.layers.{i}", *kinds) for i, kinds in enumerate(zip(c["hybrid_layer_pattern"], c["moe_layer_freq"]))]
    for p, sliding, moe in layers + [(f"model.mtp.layers.{i}", 1, 0) for i in range(mtp)]:
        rows = mimo_rows(c, sliding)
        if c.get("attention_projection_layout") == "fused_qkv":
            tensors[f"{p}.self_attn.qkv_proj.weight"] = rand(sum(rows), hidden)
        else:
            tensors |= {f"{p}.self_attn.{name}_proj.weight": rand(size, hidden) for name, size in zip("qkv", rows)}
        tensors[f"{p}.self_attn.o_proj.weight"] = rand(hidden, heads * c["v_head_dim"])
        if sliding:
            tensors[f"{p}.self_attn.attention_sink_bias"] = rand(heads, std=2.0)
        drafts = ".mtp." in p
        names = ["input_layernorm", "pre_mlp_layernorm", "enorm", "hnorm", "final_layernorm"] if drafts else PRE_NORMS
        tensors |= norms(p, hidden, names)
        if drafts:
            tensors[f"{p}.eh_proj.weight"] = rand(hidden, 2 * hidden)
        if not moe:
            tensors |= gated(f"{p}.mlp", hidden, c["intermediate_size"])
            continue
        experts = c["n_routed_experts"]
        tensors |= {f"{p}.mlp.gate.weight": rand(experts, hidden).float(),
                    f"{p}.mlp.gate.e_score_correction_bias": rand(experts, std=0.5).float()}
        for expert in range(experts):
            tensors |= gated(f"{p}.mlp.experts.{expert}", hidden, c["moe_intermediate_size"])
    return tensors


def mimo_v2_weights(c):
    return mimo_weights(c, MIMO_MTP_LAYERS)


def mimo_ranked(weight, rows, ranks):
    """[q | k | v] as `ranks` ranks save it, each its share of the three."""
    shares = [part.chunk(ranks) for part in weight.split(rows)]
    return torch.cat([share[rank] for rank in range(ranks) for share in shares])


def mimo_whole(weight, rows, ranks):
    shares = [of_rank.split([size // ranks for size in rows]) for of_rank in weight.chunk(ranks)]
    return torch.cat([share[part] for part in range(len(rows)) for share in shares])


def fp8_blocks(weight, block):
    """E4M3 and the scale of each block, the last ones cut short by the weight's edge."""
    (rows, cols), (high, wide) = weight.shape, block
    padded = torch.nn.functional.pad(weight.float(), (0, -cols % wide, 0, -rows % high))
    blocks = padded.unflatten(0, (-1, high)).unflatten(2, (-1, wide))
    scales = (blocks.abs().amax((1, 3)) / F8E4M3_MAX).log2().ceil().exp2()
    stored = (weight.float() / scaled_like(scales, weight, block)).clamp(-F8E4M3_MAX, F8E4M3_MAX)
    return stored.to(torch.float8_e4m3fn), scales


def scaled_like(scales, weight, block):
    return scales.repeat_interleave(block[0], 0).repeat_interleave(block[1], 1)[: weight.shape[0], : weight.shape[1]]


def mxfp4_packed(weight):
    groups = weight.float().unflatten(1, (-1, MXFP4_GROUP))
    exponents = (groups.abs().amax(-1) / MXFP4_VALUES[-1]).log2().ceil()
    nearest = (groups.abs() / exponents.exp2()[..., None])[..., None].sub(MXFP4_VALUES).abs().argmin(-1)
    codes = (nearest | (groups < 0) * 8).flatten(1).to(torch.uint8)
    return codes[:, ::2] | codes[:, 1::2] << 4, (exponents + E8M0_BIAS).to(torch.uint8)


def mxfp4_values(packed, scales):
    codes = torch.stack([packed & 15, packed >> 4], -1).flatten(1).long()
    values = MXFP4_VALUES[codes & 7] * (1 - 2 * (codes >> 3))
    return values * (scales.float() - E8M0_BIAS).exp2().repeat_interleave(MXFP4_GROUP, 1)


def mimo_v2_fp8_weights(c):
    tensors, ranks = {}, c["num_key_value_heads"]
    for name, weight in mimo_weights(c, c["num_nextn_predict_layers"]).items():
        module = name.removesuffix(".weight")
        if ".experts." in name:
            tensors[name], tensors[f"{name}_scale"] = mxfp4_packed(weight)
        elif module.endswith("qkv_proj"):
            sliding = ".mtp." in name or c["hybrid_layer_pattern"][int(name.split(".")[2])]
            saved = [fp8_blocks(of_rank, MIMO_BLOCK)
                     for of_rank in mimo_ranked(weight, mimo_rows(c, sliding), ranks).chunk(ranks)]
            tensors[name], tensors[f"{name}_scale_inv"] = (torch.cat(parts) for parts in zip(*saved))
        elif re.search(r"mlp\.\w+_proj$", module):
            tensors[name], tensors[f"{name}_scale_inv"] = fp8_blocks(weight, MIMO_BLOCK)
        else:
            tensors[name] = weight
    return tensors


def plain_beside(checkpoint):
    return checkpoint.with_name(f"{checkpoint.name}_plain")


def mimo_dequantized(checkpoint):
    """The same model in BF16 with every projection whole, which the published code can read."""
    config = json.loads((checkpoint / "config.json").read_text())
    ranks = config["num_key_value_heads"]
    stored = load_file(checkpoint / "model.safetensors")
    tensors = {}
    for name, weight in stored.items():
        if f"{name}_scale" in stored:
            weight = mxfp4_values(weight, stored[f"{name}_scale"])
        elif f"{name}_scale_inv" in stored:
            parts = ranks if "qkv_proj" in name else 1
            scales = stored[f"{name}_scale_inv"].chunk(parts)
            weight = torch.cat([of_rank.float() * scaled_like(scale, of_rank, MIMO_BLOCK)
                                for of_rank, scale in zip(weight.chunk(parts), scales)])
            if parts > 1:
                sliding = ".mtp." in name or config["hybrid_layer_pattern"][int(name.split(".")[2])]
                weight = mimo_whole(weight, mimo_rows(config, sliding), ranks)
        elif "_scale" in name:
            continue
        tensors[name] = weight.contiguous()
    out = plain_beside(checkpoint)
    if not out.exists():
        shutil.copytree(checkpoint, out)
        save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
        del config["quantization_config"]
        (out / "config.json").write_text(json.dumps(config))
    return mimo_v2_model(out)


def mimo_v2_model(checkpoint, without=("model.mtp.",)):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers.initialization import no_init_weights

    restore_default_rope_init()
    config_class = get_class_from_dynamic_module("configuration_mimo_v2.MiMoV2Config", checkpoint)
    config = config_class(**json.loads((checkpoint / "config.json").read_text()))
    config._attn_implementation = "eager"
    model_class = get_class_from_dynamic_module(config.auto_map["AutoModelForCausalLM"], checkpoint)
    rename_mask_arguments(sys.modules[model_class.__module__])
    with no_init_weights():
        model = model_class(config)
    weights = load_file(checkpoint / "model.safetensors")
    model.load_state_dict({name: value for name, value in weights.items() if not name.startswith(without)}, strict=True)
    return model.float().eval()


def patch_dots3_converter():
    from conversion.base import TextModel
    from conversion.dots3 import Dots3NoteModel

    Dots3NoteModel.set_vocab = TextModel._set_vocab_gpt2


# llama.cpp's converter takes every checkpoint for one with the published MTP layers and block sizes
def patch_mimo_converter(mtp_layers):
    from conversion.mimo import MimoV2Model

    MimoV2Model._n_nextn = mtp_layers


# transformers moves `rope_theta` where these converters miss it
def patch_config_loading():
    from conversion.base import ModelBase

    ModelBase.load_hparams = staticmethod(lambda folder, *_, **__: json.loads((folder / "config.json").read_text()))


# llama.cpp's converter knows only the published shapes and vocabulary
def patch_plamo_converter():
    from conversion.base import TextModel
    from conversion.plamo import Plamo2Model, Plamo3Model, PlamoModel

    PlamoModel.set_vocab = Plamo2Model.set_vocab = Plamo3Model.set_vocab = TextModel._set_vocab_gpt2
    PlamoModel.shuffle_attn_q_weight = lambda self, q: q.reshape(2, 5, 8, 80).permute(1, 0, 2, 3).reshape(80, 80)
    PlamoModel.shuffle_attn_output_weight = lambda self, o: o.reshape(80, 2, 5, 8).permute(0, 2, 1, 3).reshape(80, 80)


# code written for transformers 4.5x: the masks' arguments, the caches and the names 5 dropped
def masks_model(checkpoint, **overrides):
    import transformers.cache_utils as cache_utils
    import transformers.masking_utils as masking
    import transformers.utils

    def renamed(mask):
        def call(*args, input_embeds, cache_position, **kwargs):
            return mask(*args, inputs_embeds=input_embeds, **kwargs)
        return call

    # theirs are as long as the prompt; the masks alone keep the windows
    class EmptyCache(cache_utils.DynamicCache):
        def __init__(self, config, **_):
            super().__init__()

    kept = {name: getattr(masking, name) for name in ["create_causal_mask", "create_sliding_window_causal_mask"]}
    static = cache_utils.StaticCache
    transformers.utils.LossKwargs = transformers.utils.TransformersKwargs
    cache_utils.HybridCache = cache_utils.StaticCache = EmptyCache
    for name, mask in kept.items():
        setattr(masking, name, renamed(mask))
    restore_default_rope_init()
    model = remote_model(checkpoint, **overrides)
    # its modules hold the wrappers now
    cache_utils.StaticCache = static
    for name, mask in kept.items():
        setattr(masking, name, mask)
    return model


def maincoder_model(checkpoint):
    return masks_model(checkpoint, rope_scaling=None)


def linears(prefix, shapes, std=llama_cpp.STD):
    return {f"{prefix}.{name}.weight": rand(*shape, std=std) for name, shape in shapes.items()}


def gated_mlp(prefix, hidden, ff, names=("gate_proj", "up_proj", "down_proj"), std=llama_cpp.STD):
    gate, up, down = names
    return linears(prefix, {gate: (ff, hidden), up: (ff, hidden), down: (hidden, ff)}, std)


def split_attention(prefix, hidden, heads, kv, head, qk_norm=True):
    tensors = linears(prefix, {"q_proj": (heads * head, hidden), "k_proj": (kv * head, hidden),
                               "v_proj": (kv * head, hidden), "o_proj": (hidden, heads * head)})
    if qk_norm:
        tensors |= {f"{prefix}.{name}.weight": norm(head, BF16) for name in ["q_norm", "k_norm"]}
    return tensors


def model_ends(c, embed="embed_tokens"):
    hidden = c["hidden_size"]
    tensors = {f"model.{embed}.weight": rand(VOCAB, hidden, std=0.5), "model.norm.weight": norm(hidden, BF16)}
    if not c["tie_word_embeddings"]:
        tensors["lm_head.weight"] = rand(VOCAB, hidden)
    return tensors


def norms(prefix, hidden, names):
    return {f"{prefix}.{name}.weight": norm(hidden, BF16) for name in names}


PRE_NORMS = ["input_layernorm", "post_attention_layernorm"]
SLIDING, FULL = "sliding_attention", "full_attention"
AFMOE = IDS | {
    "architectures": ["AfmoeForCausalLM"], "attention_dropout": 0.0, "dtype": "bfloat16",
    "global_attn_every_n_layers": 4, "head_dim": 16, "hidden_act": "silu", "hidden_size": HIDDEN,
    "initializer_range": 0.02, "intermediate_size": 96, "layer_types": [SLIDING] * 3 + [FULL],
    "load_balance_coeff": 5e-05, "max_position_embeddings": 512, "model_type": "afmoe", "moe_intermediate_size": 48,
    "mup_enabled": True, "n_group": 1, "num_attention_heads": 4, "num_dense_layers": 1, "num_expert_groups": 1,
    "num_experts": 6, "num_experts_per_tok": 2, "num_hidden_layers": 4, "num_key_value_heads": 2,
    "num_limited_groups": 1, "num_shared_experts": 1, "rms_norm_eps": 1e-05, "rope_scaling": None, "rope_theta": 10000,
    "route_norm": True, "route_scale": 2.826, "score_func": "sigmoid", "sliding_window": 6,
    "tie_word_embeddings": False, "topk_group": 1, "use_cache": True, "use_grouped_mm": True,
}


def afmoe_weights(c):
    hidden, heads, head = c["hidden_size"], c["num_attention_heads"], c["head_dim"]
    tensors = model_ends(c)
    # the embeddings are scaled up by the square root of the hidden size
    tensors["model.embed_tokens.weight"] = rand(VOCAB, hidden, std=0.5 / hidden**0.5)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= norms(p, hidden, [*PRE_NORMS, "pre_mlp_layernorm", "post_mlp_layernorm"])
        tensors |= split_attention(f"{p}.self_attn", hidden, heads, c["num_key_value_heads"], head)
        tensors |= linears(f"{p}.self_attn", {"gate_proj": (heads * head, hidden)}, std=0.5)
        if layer < c["num_dense_layers"]:
            tensors |= gated_mlp(f"{p}.mlp", hidden, c["intermediate_size"])
            continue
        tensors |= linears(f"{p}.mlp", {"router.gate": (c["num_experts"], hidden)}, std=0.5)
        tensors[f"{p}.mlp.expert_bias"] = rand(c["num_experts"], std=0.3).float()
        for expert in [*(f"experts.{e}" for e in range(c["num_experts"])), "shared_experts"]:
            tensors |= gated_mlp(f"{p}.mlp.{expert}", hidden, c["moe_intermediate_size"])
    return tensors


KOLIBRI = {
    "architectures": ["Kolibri1ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": None,
    "dtype": "bfloat16", "eos_token_id": 1, "head_dim": 16, "head_dtype": "float32", "hidden_act": "silu",
    "hidden_size": HIDDEN, "layer_types": [SLIDING] * 4 + [FULL], "max_position_embeddings": 512,
    "model_type": "kolibri1", "moe_intermediate_size": 64, "norm_topk_prob": False, "num_attention_heads": 4,
    "num_experts": 6, "num_experts_per_tok": 2, "num_hidden_layers": 5, "num_key_value_heads": 2, "pad_token_id": 2,
    "rms_norm_eps": 1e-06, "rope_theta": 2000.0, "shared_expert_intermediate_size": 32, "sliding_window": 6,
    "tie_word_embeddings": False, "use_cache": True, "use_sliding_window": True, "vocab_size": VOCAB,
}


def kolibri_weights(c):
    hidden, tensors = c["hidden_size"], model_ends(c)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= norms(p, hidden, [*PRE_NORMS, "post_attn_norm", "post_ffn_norm"])
        tensors |= split_attention(
            f"{p}.self_attn", hidden, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"])
        tensors |= linears(f"{p}.mlp", {"gate": (c["num_experts"], hidden)}, std=0.3)
        tensors[f"{p}.moe.router.expert_bias"] = rand(c["num_experts"], std=1.0)
        for e in range(c["num_experts"]):
            tensors |= gated_mlp(f"{p}.mlp.experts.{e}", hidden, c["moe_intermediate_size"])
        tensors |= gated_mlp(f"{p}.mlp.shared_experts", hidden, c["shared_expert_intermediate_size"])
    return tensors


# six heads on the sliding layers beside the full layers' four, as the published 64 beside 48
LAGUNA = IDS | {
    "architectures": ["LagunaForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "decoder_sparse_step": 1,
    "eos_token_id": [0, 1], "gating": "per-head", "gating_types": ["per_head"] * 4, "head_dim": 16,
    "hidden_size": HIDDEN, "intermediate_size": 96, "layer_types": [FULL] + [SLIDING] * 3,
    "max_position_embeddings": 512, "mlp_layer_types": ["dense"] + ["sparse"] * 3, "mlp_only_layers": [0],
    "model_type": "laguna", "moe_apply_router_weight_on_input": False, "moe_intermediate_size": 48,
    "moe_routed_scaling_factor": 2.5, "norm_topk_prob": True, "num_attention_heads": 4,
    "num_attention_heads_per_layer": [4, 6, 6, 6], "num_experts": 6, "num_experts_per_tok": 2, "num_hidden_layers": 4,
    "num_key_value_heads": 2, "rms_norm_eps": 1e-06,
    "rope_parameters": {
        FULL: {"attention_factor": 1.3465735902799727, "beta_fast": 64.0, "beta_slow": 1.0, "factor": 32.0,
               "original_max_position_embeddings": 16, "partial_rotary_factor": 0.5, "rope_theta": 500000.0,
               "rope_type": "yarn"},
        SLIDING: {"partial_rotary_factor": 1.0, "rope_theta": 10000.0, "rope_type": "default"}},
    "router_aux_loss_coef": 0.0, "shared_expert_intermediate_size": 32, "sliding_window": 6,
    "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
}
LAGUNA_M = {name: value for name, value in LAGUNA.items()
            if name not in ["layer_types", "num_attention_heads_per_layer"]} | {
    "gating": "per-element", "gating_types": ["per_element"] * 3, "mlp_layer_types": ["dense"] * 2 + ["sparse"],
    "mlp_only_layers": [0, 1], "moe_routed_scaling_factor": 1.0, "num_hidden_layers": 3,
    "rope_parameters": {FULL: LAGUNA["rope_parameters"][FULL] | {
        "attention_factor": 1.4158883083359672, "factor": 64.0, "partial_rotary_factor": 1.0}},
    "sliding_window": 0,
}


def laguna_weights(c):
    hidden, head, tensors = c["hidden_size"], c["head_dim"], model_ends(c)
    for layer, kind in enumerate(c["mlp_layer_types"]):
        p = f"model.layers.{layer}"
        heads = c.get("num_attention_heads_per_layer", [c["num_attention_heads"]] * c["num_hidden_layers"])[layer]
        tensors |= norms(p, hidden, PRE_NORMS)
        tensors |= split_attention(f"{p}.self_attn", hidden, heads, c["num_key_value_heads"], head)
        gates = heads if c["gating"] == "per-head" else heads * head
        tensors |= linears(f"{p}.self_attn", {"g_proj": (gates, hidden)}, std=0.5)
        if kind == "dense":
            tensors |= gated_mlp(f"{p}.mlp", hidden, c["intermediate_size"])
            continue
        tensors |= linears(f"{p}.mlp", {"gate": (c["num_experts"], hidden)}, std=0.5)
        tensors[f"{p}.mlp.experts.e_score_correction_bias"] = rand(c["num_experts"], std=0.3)
        for e in range(c["num_experts"]):
            tensors |= gated_mlp(f"{p}.mlp.experts.{e}", hidden, c["moe_intermediate_size"])
        tensors |= gated_mlp(f"{p}.mlp.shared_expert", hidden, c["shared_expert_intermediate_size"])
    return tensors


# transformers has it from 5.27 on
def kolibri_model(checkpoint):
    from transformers import Kolibri1ForCausalLM

    model, info = Kolibri1ForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager", use_kernels=False, output_loading_info=True)
    assert not any(info.values()), info
    return model.eval()


# two full layers without rotation before the sliding ones, and one after
FLINT = IDS | {
    "architectures": ["FlintForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "decoder_sparse_step": 1,
    "head_dim": 16, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96,
    "layer_types": [FULL, FULL, SLIDING, SLIDING, FULL], "max_position_embeddings": 512, "mlp_only_layers": [0, 1],
    "model_type": "flint", "moe_intermediate_size": 24, "no_rope_layer_indices": [0, 1, 4], "norm_topk_prob": True,
    "num_attention_heads": 4, "num_experts": 6, "num_experts_per_tok": 2, "num_hidden_layers": 5,
    "num_key_value_heads": 2, "output_router_logits": False, "rms_norm_eps": 1e-06, "rope_theta": 10000.0,
    "router_aux_loss_coef": 0.0005, "router_score_function": "sigmoid", "shared_expert_intermediate_size": 48,
    "sliding_window": 6, "softmax_type": "learnable", "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    "use_cache": True, "use_sliding_window": True,
}


def flint_weights(c):
    hidden, heads, tensors = c["hidden_size"], c["num_attention_heads"], model_ends(c)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= norms(p, hidden, PRE_NORMS)
        tensors |= split_attention(f"{p}.self_attn", hidden, heads, c["num_key_value_heads"], c["head_dim"])
        tensors[f"{p}.self_attn.softmax_offset"] = rand(heads, std=1.0)
        if layer in c["mlp_only_layers"]:
            tensors |= gated_mlp(f"{p}.mlp", hidden, c["intermediate_size"])
            continue
        tensors |= linears(f"{p}.mlp", {"gate": (c["num_experts"], hidden)}, std=0.5)
        for e in range(c["num_experts"]):
            tensors |= gated_mlp(f"{p}.mlp.experts.{e}", hidden, c["moe_intermediate_size"])
        tensors |= gated_mlp(f"{p}.mlp.shared_expert", hidden, c["shared_expert_intermediate_size"])
    return tensors


def flint_model(checkpoint):
    """The model card's layers: the published code is a GPU server's. llama.cpp has to agree with them."""
    c = json.loads((checkpoint / "config.json").read_text())
    weights = {name: weight.float() for name, weight in load_file(checkpoint / "model.safetensors").items()}
    heads, head, silu = c["num_attention_heads"], c["head_dim"], torch.nn.functional.silu

    def rms(xs, name):
        return xs * (xs.square().mean(-1, keepdim=True) + c["rms_norm_eps"]).rsqrt() * weights[f"{name}.weight"]

    def linear(xs, name):
        return xs @ weights[f"{name}.weight"].T

    def mlp(xs, name):
        return linear(silu(linear(xs, f"{name}.gate_proj")) * linear(xs, f"{name}.up_proj"), f"{name}.down_proj")

    def rotated(xs):
        angles = torch.outer(torch.arange(len(xs)), c["rope_theta"] ** (-torch.arange(0, head, 2) / head))
        cos, sin = (angles.cos().repeat(1, 2)[:, None], angles.sin().repeat(1, 2)[:, None])
        first, second = xs.chunk(2, -1)
        return xs * cos + torch.cat([-second, first], -1) * sin

    def attention(xs, p, layer):
        q, k, v = (linear(xs, f"{p}.{part}_proj").view(len(xs), -1, head) for part in "qkv")
        q, k = rms(q, f"{p}.q_norm"), rms(k, f"{p}.k_norm")
        if layer not in c["no_rope_layer_indices"]:
            q, k = rotated(q), rotated(k)
        k, v = (t.repeat_interleave(heads // t.shape[1], 1) for t in (k, v))
        behind = torch.arange(len(xs))[:, None] - torch.arange(len(xs))
        window = c["sliding_window"] if c["layer_types"][layer] == SLIDING else len(xs)
        scores = torch.einsum("qhd,khd->hqk", q, k) / head**0.5
        scores = scores.masked_fill((behind < 0) | (behind >= window), float("-inf"))
        sink = weights[f"{p}.softmax_offset"][:, None, None].expand(-1, len(xs), 1)
        shares = torch.cat([scores, sink], -1).softmax(-1)[..., :-1]
        return linear(torch.einsum("hqk,khd->qhd", shares, v).flatten(1), f"{p}.o_proj")

    def experts(xs, p):
        shares, chosen = torch.topk(linear(xs, f"{p}.gate").sigmoid(), c["num_experts_per_tok"])
        outs = torch.stack([mlp(xs, f"{p}.experts.{e}") for e in range(c["num_experts"])], 1)
        outs = outs.gather(1, chosen[..., None].expand(-1, -1, xs.shape[-1]))
        return (outs * (shares / shares.sum(-1, keepdim=True))[..., None]).sum(1) + mlp(xs, f"{p}.shared_expert")

    def forward(input_ids, past_key_values=None, use_cache=False):
        ids = input_ids[0] if past_key_values is None else torch.cat([past_key_values, input_ids[0]])
        xs = weights["model.embed_tokens.weight"][ids]
        for layer in range(c["num_hidden_layers"]):
            p = f"model.layers.{layer}"
            xs = xs + attention(rms(xs, f"{p}.input_layernorm"), f"{p}.self_attn", layer)
            feed_forward = mlp if layer in c["mlp_only_layers"] else experts
            xs = xs + feed_forward(rms(xs, f"{p}.post_attention_layernorm"), f"{p}.mlp")
        logits = linear(rms(xs, "model.norm"), "lm_head")[None, -input_ids.shape[1]:]
        return types.SimpleNamespace(logits=logits, past_key_values=ids)

    return forward


# the window's layers rotate by a base of their own, unscaled, where the published ones share it
MELLUM = IDS | {
    "architectures": ["MellumForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "dtype": "bfloat16",
    "head_dim": 16, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96,
    "layer_types": [SLIDING] * 3 + [FULL], "max_position_embeddings": 512, "max_window_layers": 0,
    "mlp_layer_types": ["sparse"] * 4, "model_type": "mellum", "moe_intermediate_size": 24, "norm_topk_prob": True,
    "num_attention_heads": 4, "num_experts": 6, "num_experts_per_tok": 2, "num_hidden_layers": 4,
    "num_key_value_heads": 2, "num_nextn_predict_layers": 1, "output_router_logits": False, "rms_norm_eps": 1e-06,
    "rope_parameters": {
        FULL: {"attention_factor": 1.2772588722239782, "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0,
               "original_max_position_embeddings": 32, "rope_theta": 500000.0, "rope_type": "yarn"},
        SLIDING: {"rope_theta": 20000.0, "rope_type": "default"}},
    "router_aux_loss_coef": 0.001, "sliding_window": 6, "tie_word_embeddings": False, "use_cache": True,
    "use_sliding_window": True,
}
MELLUM_MTP_NAMES = {"eh_proj": "fc", "enorm": "pre_fc_norm_embedding", "hnorm": "pre_fc_norm_hidden"}


def mellum_weights(c):
    hidden, tensors = c["hidden_size"], model_ends(c)
    for p in [*(f"model.layers.{layer}" for layer in range(c["num_hidden_layers"])), "mtp.layers.0"]:
        tensors |= norms(p, hidden, PRE_NORMS)
        tensors |= split_attention(
            f"{p}.self_attn", hidden, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"])
        tensors |= linears(f"{p}.mlp", {"gate": (c["num_experts"], hidden)}, std=0.3)
        for e in range(c["num_experts"]):
            tensors |= gated_mlp(f"{p}.mlp.experts.{e}", hidden, c["moe_intermediate_size"])
    tensors |= linears("mtp", {"fc": (hidden, 2 * hidden)})
    return tensors | norms("mtp", hidden, ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"])


def mellum_model(checkpoint):
    from transformers import MellumForCausalLM

    model, info = MellumForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    assert all(name.startswith("mtp.") for name in info.pop("unexpected_keys")) and not any(info.values()), info
    return model.eval()


AION = IDS | {
    "architectures": ["AionInstructForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_aion_instruct.AionInstructConfig",
                 "AutoModel": "modeling_aion_instruct.AionInstructModel",
                 "AutoModelForCausalLM": "modeling_aion_instruct.AionInstructForCausalLM"},
    "dtype": "bfloat16", "head_dim": 16, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02,
    "intermediate_size": 96, "layer_types": [SLIDING, FULL, SLIDING, FULL], "max_position_embeddings": 512,
    "model_type": "aion_instruct", "num_attention_heads": 6, "num_hidden_layers": 4, "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        FULL: {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "original_max_position_embeddings": 32,
               "rope_theta": 32000, "rope_type": "yarn"},
        SLIDING: {"rope_theta": 32000, "rope_type": "default"}},
    "sliding_window": 6, "tie_word_embeddings": True, "use_cache": True,
}
RELIC = IDS | {
    "architectures": ["Y2kSwaForCausalLM"], "attention_bias": False,
    "auto_map": {"AutoModelForCausalLM": "modeling_relic.RelicForCausalLM"}, "head_dim": 16, "hidden_act": "silu",
    "hidden_size": HIDDEN, "intermediate_size": 160, "layer_types": [SLIDING] * 4 + [FULL],
    "max_position_embeddings": 512, "max_window_layers": 5, "model_type": "qwen3", "num_attention_heads": 4,
    "num_hidden_layers": 5, "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_local_base_freq": 10000.0,
    "rope_scaling": None, "rope_theta": 1000000.0, "sliding_window": 6, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "use_cache": True, "use_sliding_window": True,
}


def aion_weights(c):
    hidden, tensors = c["hidden_size"], model_ends(c)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= norms(p, hidden, PRE_NORMS)
        tensors |= split_attention(
            f"{p}.self_attn", hidden, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"])
        tensors |= gated_mlp(f"{p}.mlp", hidden, c["intermediate_size"])
    return tensors


def k2_auto_map():
    return {"AutoConfig": "configuration_k2_horizon.K2HorizonConfig", "AutoModel": "modeling_k2_horizon.K2HorizonModel",
            "AutoModelForCausalLM": "modeling_k2_horizon.K2HorizonForCausalLM"}


# the dense models' layout
K2_HORIZON = IDS | {
    "architectures": ["K2HorizonForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "auto_map": k2_auto_map(), "decoder_sparse_step": 1, "dtype": "bfloat16", "head_dim": 16, "hidden_act": "silu",
    "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96, "layernorm_num_groups": 4,
    "max_position_embeddings": 512, "mlp_only_layers": [0, 1], "model_type": "k2_horizon", "moe_gate_bias": False,
    "moe_intermediate_size": 0, "norm_topk_prob": True, "num_attention_heads": 4, "num_experts": 0,
    "num_experts_per_tok": 0, "num_hidden_layers": 2, "num_key_value_heads": 2, "num_shared_experts": 0,
    "original_max_position_embeddings": 16, "output_router_logits": False, "query_key_norm": False,
    "rms_norm_eps": 1e-06, "rope_head_dim": 16,
    "rope_parameters": {"attention_factor": 1.2772588722239782, "beta_fast": 128.0, "beta_slow": 4.0, "factor": 16.0,
                        "original_max_position_embeddings": 16, "rope_type": "yarn", "truncate": True},
    "rope_theta": 1000000.0, "router_aux_loss_coef": 0.001, "router_scaling_factor": None,
    "router_score_func": "sigmoid", "sliding_window": None, "tie_word_embeddings": False, "use_cache": True,
    "use_sliding_window": False,
}
# the 375B's: half of each head rotates
K2_HORIZON_MOE = {name: value for name, value in K2_HORIZON.items()
                  if name not in ["original_max_position_embeddings", "rope_theta"]} | {
    "attention_gate_func": None, "layernorm_num_groups": 1, "mlp_only_layers": [0], "moe_gate_bias": True,
    "moe_intermediate_size": 48, "mova_num_experts": 0, "mova_num_experts_per_tok": 0, "num_experts": 6,
    "num_experts_per_tok": 2, "num_hidden_layers": 3, "num_shared_experts": 1, "rope_head_dim": 8,
    "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"}, "router_scaling_factor": 2.5,
}
K2_HORIZON_MOVA = K2_HORIZON_MOE | {
    "attention_gate_func": "softplus", "layernorm_num_groups": 2, "mova_num_experts": 5, "mova_num_experts_per_tok": 2,
    "rope_head_dim": 16,
}


def k2_horizon_weights(c):
    hidden, heads, head, kv = c["hidden_size"], c["num_attention_heads"], c["head_dim"], c["num_key_value_heads"]
    tensors = model_ends(c)
    for layer in range(c["num_hidden_layers"]):
        p, dense = f"model.layers.{layer}", layer in c["mlp_only_layers"]
        a = f"{p}.self_attn"
        # features far apart in size, so that each group's norm is its own
        spread = torch.linspace(0.3, 2.0, hidden).to(BF16)
        tensors |= {name: tensor * spread for name, tensor in norms(p, hidden, PRE_NORMS).items()}
        tensors |= split_attention(a, hidden, heads, kv, head, qk_norm=False)
        if c.get("attention_gate_func"):
            tensors |= linears(a, {"gate_proj": (heads * head, hidden)}, std=0.5)
        if dense:
            tensors |= gated_mlp(f"{p}.mlp", hidden, c["intermediate_size"])
            continue
        if c["mova_num_experts"]:
            del tensors[f"{a}.v_proj.weight"]
            values = {f"v_experts.{e}": (kv * head, hidden) for e in range(c["mova_num_experts"])}
            tensors |= linears(a, values, std=0.5)
            tensors |= linears(a, {"v_router": (c["mova_num_experts"], hidden)}, std=0.5)
            tensors[f"{a}.v_router.bias"] = rand(c["mova_num_experts"], std=0.3)
        tensors |= linears(f"{p}.mlp", {"gate": (c["num_experts"], hidden)}, std=0.5)
        tensors[f"{p}.mlp.gate.bias"] = rand(c["num_experts"], std=0.3)
        for expert in [*(f"experts.{e}" for e in range(c["num_experts"])), "shared_experts"]:
            tensors |= gated_mlp(f"{p}.mlp.{expert}", hidden, c["moe_intermediate_size"])
    return tensors


# the 21B's layout; its config names no model type
SMALLTHINKER = IDS | {
    "architectures": ["SmallThinkerForCausalLM"], "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_smallthinker.SmallThinkerConfig",
                 "AutoModel": "modeling_smallthinker.SmallThinkerForCausalLM",
                 "AutoModelForCausalLM": "modeling_smallthinker.SmallThinkerForCausalLM"},
    "eos_token_id": [0, 1], "head_dim": 16, "hidden_size": HIDDEN, "initializer_range": 0.02,
    "max_position_embeddings": 512, "moe_ffn_hidden_size": 48, "moe_num_active_primary_experts": 2,
    "moe_num_primary_experts": 6, "moe_primary_router_apply_softmax": True, "norm_topk_prob": True,
    "num_attention_heads": 4, "num_hidden_layers": 5, "num_key_value_heads": 2, "output_router_logits": False,
    "rms_norm_eps": 1e-06, "rope_layout": [0, 1, 1, 1, 0], "rope_scaling": None, "rope_theta": 1500000.0,
    "sliding_window_layout": [0, 1, 1, 1, 0], "sliding_window_size": 6, "tie_word_embeddings": False,
    "tokenizer_class": "Qwen2Tokenizer", "torch_dtype": "bfloat16", "use_cache": True,
}
# the 4B's: a sigmoid router, positions everywhere, no windows, one matrix for both ends
SMALLTHINKER_4B = {name: value for name, value in SMALLTHINKER.items()
                   if name != "moe_primary_router_apply_softmax"} | {
    "model_type": "smallthinker", "num_hidden_layers": 2, "rope_layout": [1, 1], "sliding_window_layout": [0, 0],
    "sliding_window_size": 4096, "tie_word_embeddings": True,
}


def smallthinker_weights(c):
    hidden, tensors = c["hidden_size"], model_ends(c)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        m = f"{p}.block_sparse_moe"
        tensors |= norms(p, hidden, PRE_NORMS)
        tensors |= split_attention(
            f"{p}.self_attn", hidden, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], qk_norm=False)
        tensors |= linears(m, {"primary_router": (c["moe_num_primary_experts"], hidden)}, std=0.3)
        for e in range(c["moe_num_primary_experts"]):
            tensors |= gated_mlp(f"{m}.experts.{e}", hidden, c["moe_ffn_hidden_size"], ("gate", "up", "down"))
    return tensors


GROVE_MOE = IDS | {
    "architectures": ["modeling_grove_moe.GroveMoeForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_qwen3_moe.Qwen3MoeConfig", "AutoModel": "modeling_grove_moe.GroveMoeModel",
                 "AutoModelForCausalLM": "modeling_grove_moe.GroveMoeForCausalLM"},
    "decoder_sparse_step": 1, "head_dim": 128, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02,
    "intermediate_size": 96, "max_position_embeddings": 512, "max_window_layers": 2, "mlp_only_layers": [],
    "model_type": "qwen3_moe", "moe_intermediate_size": 48, "norm_topk_prob": True, "num_attention_heads": 2,
    "num_experts": 6, "num_experts_per_tok": 3, "num_hidden_layers": 2, "num_key_value_heads": 1,
    "output_router_logits": False, "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 1000000.0,
    "router_aux_loss_coef": 0.001, "sliding_window": None, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    "use_cache": True, "use_sliding_window": False,
}
GROVE_CHUNK = 128  # fixed in the published code; llama.cpp's converter writes `head_dim` for it


def grove_moe_weights(c):
    hidden, experts, tensors = c["hidden_size"], c["num_experts"], model_ends(c)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= norms(p, hidden, PRE_NORMS)
        tensors |= split_attention(
            f"{p}.self_attn", hidden, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"])
        tensors |= linears(f"{p}.mlp", {"gate": (experts, hidden)}, std=0.3)
        # what nothing reads
        tensors[f"{p}.mlp.expert_bias"] = rand(experts, std=1.0)
        for e in range(experts):
            tensors |= gated_mlp(f"{p}.mlp.experts.{e}", hidden, c["moe_intermediate_size"])
        for e in range(experts // 2):
            # large enough to show through their scale of 0.05
            tensors |= gated_mlp(f"{p}.mlp.chunk_experts.{e}", hidden, GROVE_CHUNK, std=0.4)
    return tensors


SPARK = IDS | {
    "architectures": ["Spark2_5ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_spark.Spark2_5Config", "AutoModel": "modeling_spark.Spark2_5Model",
                 "AutoModelForCausalLM": "modeling_spark.Spark2_5ForCausalLM"},
    "dtype": "bfloat16", "gate_attn_act_mode": "sigmoid", "head_dim": 16, "headwise_attn_output_gate": True,
    "hidden_act": "gelu", "hidden_size": HIDDEN, "initializer_range": 0.0221, "intermediate_size": 96,
    "layer_types": [SLIDING] * 3 + [FULL], "max_position_embeddings": 512, "mlp_bias": False,
    "model_type": "spark2_5", "num_attention_heads": 4, "num_hidden_layers": 4, "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {FULL: {"partial_rotary_factor": 0.25, "rope_theta": 5000000},
                        SLIDING: {"partial_rotary_factor": 1.0, "rope_theta": 10000}},
    "sliding_window": 6, "tie_word_embeddings": True, "use_cache": True,
}


def spark_weights(c):
    hidden, heads, head, tensors = c["hidden_size"], c["num_attention_heads"], c["head_dim"], model_ends(c, "embedding")
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= norms(p, hidden, PRE_NORMS)
        tensors |= linears(f"{p}.self_attn", {
            "q_k_v_proj": ((heads + 2 * c["num_key_value_heads"]) * head, hidden), "out_proj": (hidden, heads * head)})
        tensors |= linears(f"{p}.self_attn", {"g_proj": (heads, hidden)}, std=0.5)
        tensors |= gated_mlp(f"{p}.mlp", hidden, c["intermediate_size"])
    return tensors


# name: config, weights, the model Python runs (None when no Python code is published), pre-tokenizer
FP8_BLOCK = 16
F8E4M3_MAX = 448.0


# `weights` in blockwise FP8: `scale` names each module's block scales, `plain` the modules left in BF16
def fp8_weights(weights, scale, dtype, plain):
    def stored(config):
        tensors = {}
        for name, weight in weights(config).items():
            module = name.removesuffix(".weight")
            if weight.dim() != 2 or re.search(plain, module):
                tensors[name] = weight
                continue
            rows, cols = weight.shape
            blocks = weight.float().unflatten(0, (rows // FP8_BLOCK, -1)).unflatten(2, (cols // FP8_BLOCK, -1))
            # powers of two, so the values fit the bf16 a GPU turns them into
            scales = (blocks.abs().amax((1, 3)) / F8E4M3_MAX).log2().ceil().exp2().to(dtype)
            blocks = blocks / scales.float()[:, None, :, None]
            tensors[name] = blocks.clamp(-F8E4M3_MAX, F8E4M3_MAX).reshape(rows, cols).to(torch.float8_e4m3fn)
            tensors[f"{module}.{scale}"] = scales
        return tensors
    return stored


# `weights` in FP8 with a scale per output row, or per tensor beside the scales of its input and of a quantized K/V cache
def scaled_fp8_weights(weights, by_row, plain):
    def stored(config):
        tensors = {}
        for name, weight in weights(config).items():
            module = name.removesuffix(".weight")
            if weight.dim() != 2 or re.search(plain, module):
                tensors[name] = weight
                continue
            largest = weight.float().abs().amax(1, keepdim=True) if by_row else weight.float().abs().amax()
            scales = (largest / F8E4M3_MAX).log2().ceil().exp2()
            tensors[name] = (weight.float() / scales).to(torch.float8_e4m3fn)
            tensors[f"{module}.weight_scale"] = scales.to(BF16) if by_row else scales
            if not by_row:
                extra = ["input_scale", *(f"{part}_scale" for part in "kv" if module.endswith(f"{part}_proj"))]
                tensors |= {f"{module}.{scale}": torch.tensor(0.01) for scale in extra}
        return tensors
    return stored


# `model` over the values the FP8 weights stand for
def dequantized(model):
    def load(checkpoint):
        out = checkpoint.with_name(f"{checkpoint.name}_plain")
        if not out.exists():
            shutil.copytree(checkpoint, out)
            tensors = load_file(checkpoint / "model.safetensors")
            scales = {name.rpartition(".")[0]: tensors.pop(name) for name in list(tensors) if ".weight_scale" in name}
            for module, scale in scales.items():
                weight, grid = tensors[f"{module}.weight"].float(), scale.float() if scale.dim() else scale.reshape(1, 1)
                (rows, cols), (down, across) = weight.shape, grid.shape
                blocks = grid.repeat_interleave(rows // down, 0).repeat_interleave(cols // across, 1)
                tensors[f"{module}.weight"] = weight * blocks
            for name in [n for n in tensors if n.endswith(("k_scale", "v_scale", "input_scale"))]:
                del tensors[name]
            save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
            config = json.loads((checkpoint / "config.json").read_text())
            del config["quantization_config"]
            (out / "config.json").write_text(json.dumps(config))
        return model(out)
    return load


KOLIBRI_FP8 = KOLIBRI | {"quantization_config": {
    "activation_scheme": "dynamic", "quant_method": "fp8", "weight_block_size": [FP8_BLOCK] * 2,
    "modules_to_not_convert": ["lm_head", *(f"model.layers.{layer}.mlp.gate" for layer in range(5))],
}}
FP8_ARGS = {
    "actorder": None, "block_structure": None, "dynamic": True, "group_size": FP8_BLOCK, "num_bits": 8,
    "observer": None, "observer_kwargs": {}, "scale_dtype": None, "strategy": "group", "symmetric": True,
    "type": "float", "zp_dtype": None,
}
LAGUNA_FP8 = LAGUNA | {"quantization_config": {
    "config_groups": {"group_0": {
        "format": "float-quantized", "input_activations": FP8_ARGS, "output_activations": None, "targets": ["Linear"],
        "weights": FP8_ARGS | {"block_structure": [FP8_BLOCK] * 2, "dynamic": False, "group_size": None,
                               "observer": "memoryless_minmax", "strategy": "block"}}},
    "format": "float-quantized", "global_compression_ratio": None,
    "ignore": ["lm_head", *(f"re:.*\\.self_attn\\.{n}_proj$" for n in "qkvog"), "re:.*\\.mlp\\.gate$"],
    "kv_cache_scheme": None, "quant_method": "compressed-tensors", "quantization_status": "compressed",
    "sparsity_config": {}, "transform_config": {}, "version": "0.18.0",
}}
# names no module it leaves alone, though the gates and the tied head are plain
SPARK_FP8 = SPARK | {"quantization_config": {
    "activation_scheme": "dynamic", "quant_method": "fp8", "weight_block_size": [FP8_BLOCK] * 2}}


# the published file's scales for a quantized K/V cache come along
def laguna_fp8_weights(c):
    tensors = laguna_weights(c)
    for layer in range(c["num_hidden_layers"]):
        tensors |= {f"model.layers.{layer}.self_attn.{n}_scale": torch.full((1,), 0.01, dtype=BF16) for n in "kv"}
    return tensors


QWEN3_MOE = IDS | {
    "architectures": ["Qwen3MoeForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "decoder_sparse_step": 1,
    "head_dim": 16, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96,
    "max_position_embeddings": 512, "max_window_layers": 3, "mlp_only_layers": [], "model_type": "qwen3_moe",
    "moe_intermediate_size": 48, "norm_topk_prob": True, "num_attention_heads": 4, "num_experts": 6,
    "num_experts_per_tok": 2, "num_hidden_layers": 3, "num_key_value_heads": 2, "output_router_logits": False,
    "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 1000000.0, "router_aux_loss_coef": 0.001,
    "sliding_window": None, "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
    "use_sliding_window": False,
}
QWEN3_MOE_PLAIN = [*(f"model.layers.{layer}.mlp.gate" for layer in range(3)), "lm_head"]
# compressed-tensors' FP8-dynamic, a scale per output row
QWEN3_MOE_FP8 = QWEN3_MOE | {"quantization_config": {
    "config_groups": {"group_0": {
        "input_activations": {
            "actorder": None, "block_structure": None, "dynamic": True, "group_size": None, "num_bits": 8,
            "observer": None, "observer_kwargs": {}, "strategy": "token", "symmetric": True, "type": "float"},
        "output_activations": None, "targets": ["Linear"],
        "weights": {
            "actorder": None, "block_structure": None, "dynamic": False, "group_size": None, "num_bits": 8,
            "observer": "mse", "observer_kwargs": {}, "strategy": "channel", "symmetric": True, "type": "float"}}},
    "format": "float-quantized", "global_compression_ratio": None, "ignore": QWEN3_MOE_PLAIN, "kv_cache_scheme": None,
    "quant_method": "compressed-tensors", "quantization_status": "compressed",
}}
# ModelOpt's, a scale per tensor
FP8_STATIC = {"dynamic": False, "num_bits": 8, "type": "float"}
QWEN3_MOE_MODELOPT_FP8 = QWEN3_MOE | {"quantization_config": {
    "config_groups": {"group_0": {"input_activations": FP8_STATIC, "weights": FP8_STATIC, "targets": ["Linear"]}},
    "ignore": QWEN3_MOE_PLAIN, "kv_cache_scheme": FP8_STATIC, "producer": {"name": "modelopt", "version": "0.35.0"},
    "quant_algo": "FP8", "quant_method": "modelopt",
}}


def qwen3_moe_weights(c):
    hidden, ff = c["hidden_size"], c["moe_intermediate_size"]
    tensors = llama_weights(c, mlp=())
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= {f"{p}.self_attn.{name}.weight": norm(c["head_dim"], BF16) for name in ["q_norm", "k_norm"]}
        tensors[f"{p}.mlp.gate.weight"] = rand(c["num_experts"], hidden, std=0.3)
        for expert in range(c["num_experts"]):
            # apart in size, so that no expert's scale is another's
            std = 0.1 * 2 ** (expert % 3)
            tensors |= {f"{p}.mlp.experts.{expert}.{part}.weight": rand(*shape, std=std) for part, shape in {
                "gate_proj": (ff, hidden), "up_proj": (ff, hidden), "down_proj": (hidden, ff)}.items()}
    return tensors


# layers that share the selection before them, a dense layer with an indexer, and caps the routed experts reach
HY4 = IDS | {
    "architectures": ["HYV4ForCausalLM"], "attention_bias": False, "dtype": "bfloat16", "enable_ihc": True,
    "enable_lm_head_fp32": True, "gated_mla": True, "gating_type": "elementwise", "hc_eps": 1e-06, "hc_magnitude": 2.0,
    "hc_mult": 4, "head_dim": 8, "hidden_act": "silu", "hidden_size": HIDDEN, "index_head_dim": 24, "index_n_heads": 8,
    "index_topk": 20, "indexer_types": ["full", "full", "shared", "shared"], "intermediate_size": 96, "kv_lora_rank": 24,
    "layer_types": ["deepseek_sparse_attention"] * 4, "learnable_sink": True, "learnable_sink_init": 0.0,
    "max_position_embeddings": 512, "mlp_layer_types": ["dense", *["sparse"] * 3], "model_type": "hy_v4",
    "moe_intermediate_size": 24, "n_group": 1, "n_routed_experts": 6, "n_shared_experts": 1, "norm_topk_prob": True,
    "num_attention_heads": 4, "num_experts_per_tok": 2, "num_hidden_layers": 4, "num_key_value_heads": 2,
    "num_nextn_predict_layers": 1, "q_lora_rank": 32, "qk_head_dim": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8,
    "rms_norm_eps": 1e-05, "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    "routed_scaling_factor": 2.827, "swiglu_limit": 0.4, "tie_word_embeddings": False, "topk_group": 1,
    "use_cache": True, "use_dsa": True, "use_mla": True, "v_head_dim": 16,
}
HY4_MTP = "model.mtp_layers.0"


def hy4_weights(c):
    hidden, heads, streams, layers = c["hidden_size"], c["num_attention_heads"], c["hc_mult"], c["num_hidden_layers"]
    rope, latent = c["qk_rope_head_dim"], c["kv_lora_rank"]
    q_out, kv_out = heads * c["qk_head_dim"], heads * (c["qk_nope_head_dim"] + c["v_head_dim"])
    index_out = c["index_n_heads"] * c["index_head_dim"]

    def connection(name, gates, scales):
        return {f"{name}_fn": rand(gates, streams * hidden).float(), f"{name}_base": rand(gates, std=1.0).float(),
                f"{name}_scale": 1 + rand(scales, std=0.5).float()}

    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden, std=1.0), "model.norm.weight": uneven_norm(hidden),
               "lm_head.weight": rand(VOCAB, hidden)} | connection("model.hc_head.hc_head", streams, 1)
    for layer in range(layers + 1):
        drafts = layer == layers
        p = HY4_MTP if drafts else f"model.layers.{layer}"
        attn = f"{p}.self_attn"
        shapes = {"q_a_proj": (c["q_lora_rank"], hidden), "q_b_proj": (q_out, c["q_lora_rank"]),
                  "kv_a_proj_with_mqa": (latent + rope, hidden), "kv_b_proj": (kv_out, latent),
                  "o_proj": (hidden, heads * c["v_head_dim"]), "linear_gate": (heads * c["v_head_dim"], hidden)}
        tensors |= {f"{attn}.{name}.weight": rand(*shape) for name, shape in shapes.items()}
        tensors |= {f"{attn}.q_a_layernorm.weight": norm(c["q_lora_rank"], BF16),
                    f"{attn}.kv_a_layernorm.weight": norm(latent, BF16),
                    f"{attn}.learnable_sink_param": rand(heads, std=1.0).float()}
        if drafts or c["indexer_types"][layer] == "full":
            shapes = {"wq_b": (index_out, c["q_lora_rank"]), "wk": (c["index_head_dim"], hidden),
                      "weights_proj": (c["index_n_heads"], hidden)}
            tensors |= {f"{attn}.indexer.{name}.weight": rand(*shape) for name, shape in shapes.items()}
            tensors |= {f"{attn}.indexer.k_norm.weight": norm(c["index_head_dim"], BF16).float(),
                        f"{attn}.indexer.k_norm.bias": rand(c["index_head_dim"]).float()}
        tensors |= {f"{p}.{name}.weight": norm(hidden, BF16) for name in ["input_layernorm", "post_attention_layernorm"]}
        if drafts:
            tensors[f"{p}.eh_proj.weight"] = rand(hidden, 2 * hidden)
            tensors |= {f"{p}.{name}.weight": norm(hidden, BF16) for name in ["enorm", "hnorm", "final_layernorm"]}
        else:
            for name in ["attn", "mlp"]:
                tensors |= connection(f"{p}.hc_{name}_layer.hc_pre.hc", 2 * streams, 2)
        if layer < c["mlp_layer_types"].count("dense"):
            tensors |= gated(f"{p}.mlp", hidden, c["intermediate_size"])
            continue
        experts, ff = c["n_routed_experts"], c["moe_intermediate_size"]
        tensors |= gated(f"{p}.mlp.shared_experts", hidden, ff)
        tensors |= {f"{p}.mlp.gate.weight": rand(experts, hidden),
                    f"{p}.mlp.gate.e_score_correction_bias": rand(experts, std=0.5).float(),
                    f"{p}.mlp.experts.gate_up_proj": rand(experts, 2 * ff, hidden, std=0.4),
                    f"{p}.mlp.experts.down_proj": rand(experts, hidden, ff)}
    return tensors


def rotate_pairs(q, k, cos, sin, unsqueeze_dim=1):
    """The published weights rotate neighbours, as llama.cpp and vLLM do; transformers rotates halves."""
    half = cos.shape[-1] // 2
    cos, sin = (xs[..., :half].repeat_interleave(2, -1).unsqueeze(unsqueeze_dim) for xs in (cos, sin))
    turned = lambda xs: torch.stack([-xs[..., 1::2], xs[..., ::2]], -1).flatten(-2)
    return q * cos + turned(q) * sin, k * cos + turned(k) * sin


def hy4_model(checkpoint):
    from transformers import HYV4ForCausalLM
    from transformers.models.hy_v4 import modeling_hy_v4

    modeling_hy_v4.apply_rotary_pos_emb = rotate_pairs
    model, info = HYV4ForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    unknown = [name for name in info["unexpected_keys"] if not name.startswith("model.mtp_layers.")]
    assert not unknown and not info["mismatched_keys"], info
    # the block hy4_mtp_blocks appends has no hyper-connections
    assert not [name for name in info["missing_keys"] if not name.startswith("model.layers.4.")], info
    for layer in model.model.layers:
        # and gives these two its default, where llama.cpp and vLLM take the config's
        for norm_ in [layer.self_attn.q_a_layernorm, layer.self_attn.kv_a_layernorm]:
            norm_.variance_epsilon = model.config.rms_norm_eps
    return model.eval()


def bailing_auto_map(version, model):
    config = f"configuration_bailing_moe{version.lower()}.BailingMoe{version[1:]}Config"
    code = f"modeling_bailing_moe{version.lower()}.BailingMoe{version[1:]}"
    return {"AutoConfig": config, "AutoModel": f"{code}Model", "AutoModelForCausalLM": f"{code}{model}"}


BAILING = IDS | {
    "attention_dropout": 0.0, "embedding_dropout": 0.0, "hidden_act": "silu", "hidden_size": HIDDEN,
    "initializer_range": 0.006, "max_position_embeddings": 512, "norm_topk_prob": True, "output_dropout": 0.0,
    "rope_scaling": None, "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_bias": False,
    "use_cache": True, "use_qkv_bias": False,
}
# the first Ling divides the logits' weights by the norm of each column, Ling 1.5 does not
LING = BAILING | {
    "architectures": ["BailingMoeForCausalLM"], "auto_map": bailing_auto_map("", "ForCausalLM"),
    "first_k_dense_replace": 0, "intermediate_size": 96, "model_type": "bailing_moe", "moe_intermediate_size": 16,
    "norm_head": True, "norm_softmax": False, "num_attention_heads": 4, "num_experts": 8, "num_experts_per_tok": 3,
    "num_hidden_layers": 2, "num_key_value_heads": 2, "num_shared_experts": 2, "output_router_logits": False,
    "pretraining_tp": 1, "rms_norm_eps": 1e-06, "rope_theta": 10000,
}
LING2 = BAILING | {
    "architectures": ["BailingMoeV2ForCausalLM"], "auto_map": bailing_auto_map("_V2", "ForCausalLM"),
    "first_k_dense_replace": 1, "head_dim": 16, "intermediate_size": 96, "model_type": "bailing_moe",
    "moe_intermediate_size": 16, "moe_router_enable_expert_bias": True, "moe_shared_expert_intermediate_size": 16,
    "n_group": 4, "num_attention_heads": 2, "num_experts": 16, "num_experts_per_tok": 4, "num_hidden_layers": 3,
    "num_key_value_heads": 1, "num_shared_experts": 1, "partial_rotary_factor": 0.5, "rms_norm_eps": 1e-06,
    "rope_theta": 10000, "routed_scaling_factor": 2.5, "router_dtype": "fp32", "score_function": "sigmoid",
    "topk_group": 2, "use_qk_norm": True, "use_rmsnorm": True,
}
# `router_numerics` is the code's own switch to f32 routing; it follows vLLM's rounding otherwise
SARVAM = {name: value for name, value in LING2.items() if name not in ["partial_rotary_factor", "torch_dtype"]} | {
    "architectures": ["SarvamMoEForCausalLM"], "attn_implementation": None, "dtype": "float32",
    "auto_map": {"AutoConfig": "configuration_sarvam_moe.SarvamMoEConfig",
                 "AutoModel": "modeling_sarvam_moe.SarvamMoEModel",
                 "AutoModelForCausalLM": "modeling_sarvam_moe.SarvamMoEForCausalLM"},
    "head_dim": 8, "max_window_layers": 3, "model_type": "sarvam_moe", "unk_token_id": 2, "n_group": 1, "num_experts": 8, "num_attention_heads": 4,
    "output_router_logits": False, "router_numerics": "fp32", "topk_group": 1,
}


def bailing_moe_weights(c, p, layer):
    hidden, experts = c["hidden_size"], c["num_experts"]
    if layer < c["first_k_dense_replace"]:
        return gated_mlp(f"{p}.mlp", hidden, c["intermediate_size"])
    tensors = linears(f"{p}.mlp", {"gate": (experts, hidden)}, std=0.5)
    if c.get("moe_router_enable_expert_bias"):
        tensors[f"{p}.mlp.gate.expert_bias"] = 0.5 + rand(experts, std=0.3).float()
    # wide enough for the clamps of the layers that have them
    std = 0.6 if c.get("expert_swiglu_limit_list") else 0.3
    for e in range(experts):
        tensors |= gated_mlp(f"{p}.mlp.experts.{e}", hidden, c["moe_intermediate_size"], std=std)
    shared = c.get("moe_shared_expert_intermediate_size", c["moe_intermediate_size"]) * c["num_shared_experts"]
    return tensors | gated_mlp(f"{p}.mlp.shared_experts", hidden, shared, std=std)


def bailing_weights(c):
    hidden, heads, kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    head, tensors = c.get("head_dim") or hidden // heads, model_ends(c, "word_embeddings")
    if c.get("norm_head"):
        # published columns differ in length; divided by it, small logits come out
        tensors["lm_head.weight"] *= torch.linspace(0.5, 2.0, hidden).to(BF16)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= norms(p, hidden, PRE_NORMS) | bailing_moe_weights(c, p, layer)
        tensors |= linears(f"{p}.attention", {"query_key_value": ((heads + 2 * kv) * head, hidden),
                                              "dense": (hidden, heads * head)}, std=0.3)
        if c.get("use_qk_norm"):
            tensors |= {f"{p}.attention.{n}_layernorm.weight": norm(head, BF16) for n in ["query", "key"]}
    return {name: t.float() if c.get("dtype") == "float32" else t for name, t in tensors.items()}


def bailing_model(checkpoint, **overrides):
    import transformers.utils
    import transformers.utils.import_utils

    from transformers import AutoTokenizer, PreTrainedConfig

    # its import checks every config class, and refuses the validator below
    assert AutoTokenizer

    validate = PreTrainedConfig.validate_rope
    PreTrainedConfig.validate_rope = lambda self, ignore_keys=None: validate(self)
    transformers.utils.import_utils.is_torch_fx_available = lambda: False
    transformers.utils.LossKwargs = transformers.utils.TransformersKwargs
    # transformers 5 fills a null one in
    rope_scaling = json.loads((checkpoint / "config.json").read_text())["rope_scaling"]
    return legacy_cache_model(checkpoint, rope_scaling=rope_scaling, **overrides)


# 128 wide heads as published are beyond a tiny file; the CUDA kernels take 64 too
LING3 = BAILING | {
    "architectures": ["BailingMoeV3ForCausalLM"], "auto_map": bailing_auto_map("_V3", "ForCausalLM"),
    "expert_swiglu_limit_list": None, "first_k_dense_replace": 1,
    "gated_attention_proj_granularity_type": "head_wise", "group_norm_size": 1, "head_dim": 64,
    "intermediate_size": 96, "kda_lower_bound": -5, "kda_safe_gate": True, "kv_lora_rank": 512, "layer_group_size": 2,
    "linear_silu": True, "max_window_layers": 20, "model_type": "bailing_hybrid", "moe_intermediate_size": 16,
    "moe_router_enable_expert_bias": True, "moe_shared_expert_intermediate_size": 16, "mtp_loss_scaling_factor": 0,
    "mtp_use_kda": False, "n_group": 4, "no_kda_lora": True, "num_attention_heads": 2, "num_experts": 16,
    "num_experts_per_tok": 4, "num_hidden_layers": 4, "num_key_value_heads": 2, "num_kv_heads_for_linear_attn": 0,
    "num_nextn_predict_layers": 0, "num_shared_experts": 1, "output_router_logits": False,
    "partial_rotary_factor": 0.5, "q_lora_rank": 16, "qk_head_dim": 80, "qk_nope_head_dim": 16, "qk_rope_head_dim": 64,
    "rms_norm_eps": 1e-06, "rope_interleave": True, "rope_theta": 10000, "rotary_dim": 64,
    "routed_scaling_factor": 2.5, "router_dtype": "fp32", "scale_router_input": False, "score_function": "sigmoid",
    "scoring_func": "sigmoid", "seq_aux": True, "share_expert_swiglu_limit_list": None, "short_conv_kernel_size": 4,
    "topk_group": 2, "topk_method": "noaux_tc", "up_proj_norm": False, "use_kda_lora": False, "use_mla_nope": False,
    "use_nGPT": False, "use_qk_norm": True, "v_head_dim": 16, "value_norm": False,
}
# the larger ones: a query projection of full rank, GLUs clamped on the last layers, and a layer to draft with
LING3_FLASH = LING3 | {
    "expert_swiglu_limit_list": [0, 0, 0, 0.5, 0.5, 0.5, 0.5], "first_k_dense_replace": 2, "kv_lora_rank": 16,
    "layer_group_size": 3, "num_hidden_layers": 6, "num_nextn_predict_layers": 1, "q_lora_rank": None,
    "qk_head_dim": 32, "qk_rope_head_dim": 16, "rotary_dim": 16,
    "share_expert_swiglu_limit_list": [0, 0, 0.75, 0.75, 0.75, 0.75, 0.75],
}


def ling3_mla(c, p):
    hidden, heads, kv_rank = c["hidden_size"], c["num_attention_heads"], c["kv_lora_rank"]
    plain, rotary, value = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
    query, out, rank = heads * (plain + rotary), heads * value, c["q_lora_rank"]
    q = {"q_a_proj": (rank, hidden), "q_b_proj": (query, rank)} if rank else {"q_proj": (query, hidden)}
    tensors = linears(p, q | {"kv_a_proj_with_mqa": (kv_rank + rotary, hidden), "dense": (hidden, out)}, std=0.3)
    tensors |= linears(p, {"kv_b_proj": (heads * (plain + value), kv_rank)}, std=2.0 / kv_rank**0.5)
    tensors |= linears(p, {"g_proj": (heads, hidden)}, std=0.5)
    tensors[f"{p}.kv_a_layernorm.weight"] = norm(kv_rank, BF16)
    return tensors | ({f"{p}.q_a_layernorm.weight": norm(rank, BF16)} if rank else {})


def ling3_kda(c, p):
    hidden, heads = c["hidden_size"], c["num_attention_heads"]
    width = heads * c["head_dim"]
    tensors = linears(p, {f"{n}_proj": (width, hidden) for n in "qkvfg"}, std=0.3)
    tensors |= {f"{p}.{n}_conv1d.weight": rand(width, 1, c["short_conv_kernel_size"], std=0.5) for n in "qkv"}
    # decays from most of the state kept to most of it gone
    return tensors | linears(p, {"o_proj": (hidden, width), "b_proj": (heads, hidden)}, std=0.3) | {
        f"{p}.A_log": rand(heads, std=0.3).float(), f"{p}.dt_bias": rand(width, std=1.0).float() - 2,
        f"{p}.o_norm.weight": norm(c["head_dim"], BF16),
    }


def ling3_weights(c):
    hidden, layers, tensors = c["hidden_size"], c["num_hidden_layers"], model_ends(c, "word_embeddings")
    for layer in range(layers + c["num_nextn_predict_layers"]):
        p, drafts = f"model.layers.{layer}", layer >= layers
        full = drafts or (layer + 1) % c["layer_group_size"] == 0
        tensors |= norms(p, hidden, PRE_NORMS) | bailing_moe_weights(c, p, layer)
        tensors |= (ling3_mla if full else ling3_kda)(c, f"{p}.attention")
        if drafts:
            tensors |= norms(p, hidden, ["enorm", "hnorm", "final_layernorm"])
            tensors |= linears(p, {"eh_proj": (hidden, 2 * hidden)})
    return tensors


L2_NORM_EPS = 1e-6


# flash-linear-attention's layers a token at a time, as it needs a GPU; llama.cpp's logits check them
def install_flash_linear_attention():
    from torch import nn
    from torch.nn import functional as F

    class ShortConvolution(nn.Module):
        def __init__(self, hidden_size, kernel_size, activation):
            super().__init__()
            assert activation == "silu"
            self.weight = nn.Parameter(torch.empty(hidden_size, 1, kernel_size))

        def forward(self, x, cache, output_final_state, cu_seqlens):
            behind = self.weight.shape[-1] - 1
            x = x.transpose(1, 2)
            window = torch.cat([x.new_zeros(*x.shape[:2], behind) if cache is None else cache, x], -1)
            out = F.silu(F.conv1d(window, self.weight, groups=len(self.weight)))
            return out.transpose(1, 2), window[..., -behind:]

    class FusedRMSNormGated(nn.Module):
        def __init__(self, size, eps, activation):
            super().__init__()
            assert activation == "sigmoid"
            self.weight, self.eps = nn.Parameter(torch.empty(size)), eps

        def forward(self, x, gate):
            return x * (x.square().mean(-1, keepdim=True) + self.eps).rsqrt() * self.weight * gate.sigmoid()

    def recurrent_kda(q, k, v, g, beta, A_log, dt_bias, initial_state, lower_bound, **flags):
        if flags.get("use_beta_sigmoid_in_kernel"):
            beta = beta.sigmoid()
        q, k = (x * (x.square().sum(-1, keepdim=True) + L2_NORM_EPS).rsqrt() for x in (q, k))
        heads, width = q.shape[-2:]
        decay = (lower_bound * (A_log.exp()[:, None] * (g + dt_bias.view(heads, width))).sigmoid()).exp()
        state = q.new_zeros(len(q), heads, width, width) if initial_state is None else initial_state
        out = []
        for t in range(q.shape[1]):
            state = state * decay[:, t, :, :, None]
            error = v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], state)
            state = state + torch.einsum("bh,bhk,bhv->bhkv", beta[:, t], k[:, t], error)
            out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state) / width**0.5)
        return torch.stack(out, 1), state

    unused = {"fused_recurrent_simple_gla": None, "chunk_simple_gla": None}
    modules = {
        "fla": {}, "fla.ops": {}, "fla.ops.simple_gla": {}, "fla.ops.simple_gla.fused_recurrent": unused,
        "fla.ops.simple_gla.chunk": unused, "fla.ops.kda": {"chunk_kda": recurrent_kda, "fused_recurrent_kda": recurrent_kda},
        "fla.modules": {"FusedRMSNormGated": FusedRMSNormGated, "ShortConvolution": ShortConvolution},
        "fla.ops.utils": {}, "fla.utils": {"tensor_cache": lambda f: f},
        "fla.ops.utils.index": {"prepare_cu_seqlens_from_mask": None, "prepare_lens_from_mask": None},
    }
    for name, members in modules.items():
        sys.modules[name] = types.ModuleType(name)
        vars(sys.modules[name]).update(members, __path__=[])


# `model` told where each call starts, by the arguments `places(start, end)` gives
def placed(model, places):
    seen = 0

    def forward(input_ids, past_key_values=None, use_cache=False):
        nonlocal seen
        start = seen if past_key_values is not None else 0
        seen = start + input_ids.shape[1]
        return model(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache, **places(start, seen))

    forward.model, forward.lm_head = model.model, model.lm_head
    return forward


def ling3_model(checkpoint):
    install_flash_linear_attention()
    # its MLA always runs the eager attention, which the mask made for SDPA leaves seeing ahead
    model = bailing_model(checkpoint, _attn_implementation="eager")
    # its layer 0 keeps no keys, so the cache cannot tell the position
    return placed(model, lambda start, end: {"cache_position": torch.arange(start, end)})


def sarvam_mla_model(checkpoint):
    return placed(bailing_model(checkpoint), lambda _, end: {"attention_mask": torch.ones(1, end, dtype=torch.long)})


LING3_PLAIN = r"_[ab]_proj|\.b_proj|\.gate$|lm_head|embeddings|[13]\.attention\.g_proj"
# the block scales are bytes of exponent, E8M0
LING3_FP8 = LING3 | {"quantization_config": {
    "activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "scale_fmt": "ue8m0",
    "weight_block_size": [FP8_BLOCK] * 2,
    "modules_to_not_convert": ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "lm_head", "word_embeddings",
                               "b_proj", "mlp.gate", "1.attention.g_proj", "3.attention.g_proj"],
}}


# Sarvam-105B is DeepSeek V3's layer without groups or a low-rank query
SARVAM_MLA = {name: value for name, value in SARVAM.items()
              if name not in ["moe_shared_expert_intermediate_size", "n_group", "topk_group", "num_key_value_heads",
                              "router_numerics", "router_dtype", "score_function", "use_bias", "use_qkv_bias",
                              "use_rmsnorm", "max_window_layers"]} | {
    "architectures": ["SarvamMLAForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_sarvam_moe.SarvamMLAConfig",
                 "AutoModel": "modeling_sarvam_moe.SarvamMLAModel",
                 "AutoModelForCausalLM": "modeling_sarvam_moe.SarvamMLAForCausalLM"},
    "default_theta": 10000.0, "head_dim": 32, "kv_lora_rank": 16, "model_type": "sarvam_mla", "q_head_dim": 24,
    "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
    "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 40, "mscale": 1.0, "mscale_all_dim": 1.0,
                     "original_max_position_embeddings": 64, "type": "deepseek_yarn"},
}


def sarvam_mla_weights(c):
    hidden, heads, tensors = c["hidden_size"], c["num_attention_heads"], model_ends(c)
    plain, rotary, value, rank = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"], c["kv_lora_rank"]
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        moe = {name.replace("expert_bias", "e_score_correction_bias"): tensor
               for name, tensor in bailing_moe_weights(c, p, layer).items()}
        tensors |= norms(p, hidden, PRE_NORMS) | moe | linears(f"{p}.self_attn", {
            "q_proj": (heads * (plain + rotary), hidden), "kv_a_proj_with_mqa": (rank + rotary, hidden),
            "kv_b_proj": (heads * (plain + value), rank), "o_proj": (hidden, heads * value)}, std=0.3)
        tensors[f"{p}.self_attn.kv_a_layernorm.weight"] = norm(rank, BF16)
    return {name: tensor.float() for name, tensor in tensors.items()}


# OpenAI's checkpoint has no `transformer.` before its names
GPT2 = {
    "activation_function": "gelu_new", "architectures": ["GPT2LMHeadModel"], "attn_pdrop": 0.1, "bos_token_id": 0,
    "embd_pdrop": 0.1, "eos_token_id": 1, "initializer_range": 0.02, "layer_norm_epsilon": 1e-05, "model_type": "gpt2",
    "n_ctx": 128, "n_embd": HIDDEN, "n_head": 4, "n_layer": 2, "n_positions": 128, "resid_pdrop": 0.1,
    "vocab_size": VOCAB,
}
RUGPT3XL = IDS | {
    "architectures": ["RuGPT3XLForCausalLM"], "attention_dropout": 0.1, "embedding_dropout": 0.1, "hidden_act": "gelu_new",
    "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 128, "layer_norm_eps": 1e-05,
    "max_position_embeddings": 128, "model_type": "rugpt3xl", "num_attention_heads": 4, "num_hidden_layers": 2,
    "output_dropout": 0.1, "sparse_mode": "none", "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
}
GPT_NEOX = {
    "architectures": ["GPTNeoXForCausalLM"], "bos_token_id": 0, "eos_token_id": 0, "hidden_act": "gelu",
    "hidden_size": 64, "initializer_range": 0.02, "intermediate_size": 128, "layer_norm_eps": 1e-05,
    "max_position_embeddings": 128, "model_type": "gpt_neox", "num_attention_heads": 4, "num_hidden_layers": 2,
    "rotary_emb_base": 10000, "rotary_pct": 0.25, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    "use_cache": True, "use_parallel_residual": True, "vocab_size": VOCAB,
}


def biased(shapes, norms, hidden):
    """Weights of these shapes with a bias for each output, and LayerNorms."""
    tensors = {f"{name}.weight": rand(*shape) for name, (shape, _) in shapes.items()}
    tensors |= {f"{name}.bias": rand(outputs) for name, (_, outputs) in shapes.items()}
    for name in norms:
        tensors |= {f"{name}.weight": norm(hidden), f"{name}.bias": rand(hidden)}
    return tensors


def gpt2_weights(c):
    hidden, ff = c["n_embd"], 4 * c["n_embd"]
    tensors = {"wte.weight": rand(VOCAB, hidden), "wpe.weight": rand(c["n_positions"], hidden)}
    tensors |= biased({}, ["ln_f"], hidden)
    for layer in range(c["n_layer"]):
        p = f"h.{layer}"
        # Conv1D: [in, out]
        tensors |= biased({f"{p}.attn.c_attn": ((hidden, 3 * hidden), 3 * hidden),
                           f"{p}.attn.c_proj": ((hidden, hidden), hidden), f"{p}.mlp.c_fc": ((hidden, ff), ff),
                           f"{p}.mlp.c_proj": ((ff, hidden), hidden)}, [f"{p}.ln_1", f"{p}.ln_2"], hidden)
        # the mask OpenAI's checkpoint keeps
        tensors[f"{p}.attn.bias"] = torch.ones(c["n_ctx"], c["n_ctx"], dtype=torch.uint8).tril()[None, None]
    return tensors


def rugpt3xl_weights(c):
    hidden, ff = c["hidden_size"], c["intermediate_size"]
    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden), "lm_head.weight": rand(VOCAB, hidden),
               "model.embed_positions.weight": rand(c["max_position_embeddings"], hidden)}
    tensors |= biased({}, ["model.norm"], hidden)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        square = {f"{p}.self_attn.{name}_proj": ((hidden, hidden), hidden) for name in "qkvo"}
        tensors |= biased(square | {f"{p}.mlp.up_proj": ((ff, hidden), ff), f"{p}.mlp.down_proj": ((hidden, ff), hidden)},
                          [f"{p}.input_layernorm", f"{p}.post_attention_layernorm"], hidden)
    return tensors


def rugpt3xl_model(checkpoint):
    """transformers' GPT-2 with the weights renamed, which the published model is where no layer is sparse."""
    from transformers import GPT2Config, GPT2LMHeadModel

    c = json.loads((checkpoint / "config.json").read_text())
    stored = load_file(checkpoint / "model.safetensors")
    config = GPT2Config(vocab_size=c["vocab_size"], n_positions=c["max_position_embeddings"], n_embd=c["hidden_size"],
                        n_layer=c["num_hidden_layers"], n_head=c["num_attention_heads"], n_inner=c["intermediate_size"],
                        activation_function=c["hidden_act"], layer_norm_epsilon=c["layer_norm_eps"],
                        tie_word_embeddings=False, attn_implementation="eager")
    modules = {"model.embed_tokens": "transformer.wte", "model.embed_positions": "transformer.wpe",
               "model.norm": "transformer.ln_f", "lm_head": "lm_head"}
    for layer in range(c["num_hidden_layers"]):
        theirs, ours = f"model.layers.{layer}", f"transformer.h.{layer}"
        modules |= {f"{theirs}.input_layernorm": f"{ours}.ln_1", f"{theirs}.post_attention_layernorm": f"{ours}.ln_2",
                    f"{theirs}.self_attn.o_proj": f"{ours}.attn.c_proj", f"{theirs}.mlp.up_proj": f"{ours}.mlp.c_fc",
                    f"{theirs}.mlp.down_proj": f"{ours}.mlp.c_proj"}
    state = {}
    for theirs, ours in modules.items():
        for kind in ["weight", "bias"]:
            if (tensor := stored.get(f"{theirs}.{kind}")) is not None:
                state[f"{ours}.{kind}"] = tensor.t() if ".c_" in ours and kind == "weight" else tensor
    for layer in range(c["num_hidden_layers"]):
        for kind in ["weight", "bias"]:
            qkv = torch.cat([stored[f"model.layers.{layer}.self_attn.{name}_proj.{kind}"] for name in "qkv"])
            state[f"transformer.h.{layer}.attn.c_attn.{kind}"] = qkv.t() if kind == "weight" else qkv
    model = GPT2LMHeadModel(config).float()
    missing, unexpected = model.load_state_dict({name: tensor.float() for name, tensor in state.items()}, strict=False)
    assert not unexpected and not [name for name in missing if not name.endswith(("attn.bias", "masked_bias"))], missing
    return model.eval()


def gpt_neox_weights(c):
    hidden, ff = c["hidden_size"], c["intermediate_size"]
    tensors = {"gpt_neox.embed_in.weight": rand(VOCAB, hidden), "embed_out.weight": rand(VOCAB, hidden)}
    tensors |= biased({}, ["gpt_neox.final_layer_norm"], hidden)
    for layer in range(c["num_hidden_layers"]):
        p = f"gpt_neox.layers.{layer}"
        tensors |= biased({f"{p}.attention.query_key_value": ((3 * hidden, hidden), 3 * hidden),
                           f"{p}.attention.dense": ((hidden, hidden), hidden),
                           f"{p}.mlp.dense_h_to_4h": ((ff, hidden), ff), f"{p}.mlp.dense_4h_to_h": ((hidden, ff), hidden)},
                          [f"{p}.input_layernorm", f"{p}.post_attention_layernorm"], hidden)
    return tensors


# six heads in the ALiBi families: a count that is no power of two takes slopes of its own
BLOOM = {
    "apply_residual_connection_post_layernorm": False, "architectures": ["BloomForCausalLM"], "attention_dropout": 0.0,
    "attention_softmax_in_fp32": True, "bos_token_id": 0, "eos_token_id": 1, "hidden_dropout": 0.0,
    "initializer_range": 0.02, "layer_norm_epsilon": 1e-05, "model_type": "bloom", "n_embed": 48, "n_inner": None,
    "n_layer": 2, "num_attention_heads": 6, "offset_alibi": 100, "pad_token_id": 2, "pretraining_tp": 1,
    "use_cache": True, "vocab_size": VOCAB,
}
MPT_ATTENTION = {
    "alibi": True, "alibi_bias_max": 16, "attn_impl": "torch", "attn_pdrop": 0, "attn_type": "grouped_query_attention",
    "attn_uses_sequence_id": False, "clip_qkv": 1.0, "kv_n_heads": 3, "prefix_lm": False, "qk_ln": False,
    "softmax_scale": None,
}
MPT = {
    "architectures": ["MPTForCausalLM"], "attn_config": MPT_ATTENTION,
    "auto_map": {"AutoConfig": "configuration_mpt.MPTConfig", "AutoModelForCausalLM": "modeling_mpt.MPTForCausalLM"},
    "bos_token_id": 0, "d_model": 48, "emb_pdrop": 0.0, "embedding_fraction": 1.0, "eos_token_id": 1, "expansion_ratio": 4,
    "fc_type": "torch", "ffn_config": {"fc_type": "torch", "ffn_type": "mptmlp"}, "init_device": "cpu",
    "learned_pos_emb": False, "logit_scale": None, "max_seq_len": 128, "model_type": "mpt", "n_heads": 6, "n_layers": 2,
    "no_bias": True, "norm_type": "low_precision_layernorm", "resid_pdrop": 0.0, "torch_dtype": "bfloat16",
    "use_cache": True, "vocab_size": VOCAB,
}
# the options the published ALiBi models leave off
MPT_LEARNED = MPT | {
    "attn_config": MPT_ATTENTION | {"alibi": False, "alibi_bias_max": 8, "attn_type": "multihead_attention",
                                    "clip_qkv": None, "qk_ln": True},
    "learned_pos_emb": True, "no_bias": False,
    # the tokens the tokenizer has: a batch gives some of the answer back as a prompt
    "vocab_size": len(SPECIALS) + 256 + len(llama_cpp.MERGES),
}
del MPT_LEARNED["attn_config"]["kv_n_heads"]
REFACT = {
    "architectures": ["GPTRefactForCausalLM"], "attention_bias_in_fp32": True, "attention_softmax_in_fp32": True,
    "auto_map": {"AutoConfig": "configuration_gpt_refact.GPTRefactConfig",
                 "AutoModelForCausalLM": "modeling_gpt_refact.GPTRefactForCausalLM"},
    "eos_token_id": 0, "initializer_range": 0.02, "layer_norm_epsilon": 1e-05, "model_type": "gpt_refact",
    "multi_query": True, "n_embd": 48, "n_head": 6, "n_inner": None, "n_layer": 2, "n_positions": 128,
    "scale_attention_softmax_in_fp32": True, "torch_dtype": "bfloat16", "use_cache": True, "vocab_size": VOCAB,
}
# llama.cpp rotates where there are 32 layers and biases where there are 40, whatever the file says
BAICHUAN = {
    "architectures": ["BaichuanForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_baichuan.BaichuanConfig",
                 "AutoModelForCausalLM": "modeling_baichuan.BaichuanForCausalLM"},
    "bos_token_id": 0, "eos_token_id": 1, "hidden_act": "silu", "hidden_size": 24, "initializer_range": 0.02,
    "intermediate_size": 32, "max_position_embeddings": 128, "model_max_length": 128, "model_type": "baichuan",
    "num_attention_heads": 3, "num_hidden_layers": 32, "pad_token_id": 2, "rms_norm_eps": 1e-06,
    "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True, "vocab_size": VOCAB,
}
BAICHUAN_13B = {key: value for key, value in BAICHUAN.items() if key != "max_position_embeddings"} | {
    "num_hidden_layers": 40}


def bloom_weights(c):
    hidden = c["n_embed"]
    tensors = {"word_embeddings.weight": rand(VOCAB, hidden)}
    tensors |= biased({}, ["word_embeddings_layernorm", "ln_f"], hidden)
    for layer in range(c["n_layer"]):
        p = f"h.{layer}"
        tensors |= biased({f"{p}.self_attention.query_key_value": ((3 * hidden, hidden), 3 * hidden),
                           f"{p}.self_attention.dense": ((hidden, hidden), hidden),
                           f"{p}.mlp.dense_h_to_4h": ((4 * hidden, hidden), 4 * hidden),
                           f"{p}.mlp.dense_4h_to_h": ((hidden, 4 * hidden), hidden)},
                          [f"{p}.input_layernorm", f"{p}.post_attention_layernorm"], hidden)
    return tensors


def mpt_weights(c):
    hidden, attention = c["d_model"], c["attn_config"]
    kv = attention.get("kv_n_heads", c["n_heads"]) * hidden // c["n_heads"]
    tensors = {"transformer.wte.weight": rand(c["vocab_size"], hidden)}
    if c["learned_pos_emb"]:
        tensors["transformer.wpe.weight"] = rand(c["max_seq_len"], hidden)
    tensors |= biased({}, ["transformer.norm_f"], hidden)
    for layer in range(c["n_layers"]):
        p = f"transformer.blocks.{layer}"
        norms = [f"{p}.norm_1", f"{p}.norm_2"] + [f"{p}.attn.{name}_ln" for name in "qk" if attention["qk_ln"]]
        tensors |= biased({f"{p}.attn.Wqkv": ((hidden + 2 * kv, hidden), hidden + 2 * kv),
                           f"{p}.attn.out_proj": ((hidden, hidden), hidden),
                           f"{p}.ffn.up_proj": ((4 * hidden, hidden), 4 * hidden),
                           f"{p}.ffn.down_proj": ((hidden, 4 * hidden), hidden)}, norms, hidden)
    return {name: tensor for name, tensor in tensors.items() if not (c["no_bias"] and name.endswith(".bias"))}


def refact_weights(c):
    hidden, head = c["n_embd"], c["n_embd"] // c["n_head"]
    ff = (8 * hidden // 3 + 255) // 256 * 256
    tensors = {"transformer.wte.weight": rand(VOCAB, hidden), "lm_head.weight": rand(VOCAB, hidden),
               "ln_f.weight": norm(hidden, BF16)}
    for layer in range(c["n_layer"]):
        p = f"transformer.h.{layer}"
        for name, shape in {"attn.q": (hidden, hidden), "attn.kv": (2 * head, hidden), "attn.c_proj": (hidden, hidden),
                            "mlp.gate_up_proj": (2 * ff, hidden), "mlp.c_proj": (hidden, ff)}.items():
            tensors[f"{p}.{name}.weight"] = rand(*shape)
        tensors |= {f"{p}.{name}.weight": norm(hidden, BF16) for name in ["ln_1", "ln_2"]}
    return tensors


def baichuan_weights(c):
    hidden, ff = c["hidden_size"], c["intermediate_size"]
    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden), "lm_head.weight": rand(VOCAB, hidden),
               "model.norm.weight": norm(hidden, BF16)}
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        for name, shape in {"self_attn.W_pack": (3 * hidden, hidden), "self_attn.o_proj": (hidden, hidden),
                            "mlp.gate_proj": (ff, hidden), "mlp.up_proj": (ff, hidden), "mlp.down_proj": (hidden, ff)}.items():
            tensors[f"{p}.{name}.weight"] = rand(*shape)
        tensors |= {f"{p}.{name}.weight": norm(hidden, BF16) for name in ["input_layernorm", "post_attention_layernorm"]}
    return tensors


# transformers 4 code: their tied weights' names and the cache as a list
def list_cache_model(checkpoint, embeddings=None, **dropped):
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    for name, value in dropped.items():
        setattr(config, name, value)
    model_class = get_class_from_dynamic_module(config.auto_map["AutoModelForCausalLM"], checkpoint)
    model_class._tied_weights_keys = None
    model = model_class(config)
    weights = load_file(checkpoint / "model.safetensors")
    if embeddings:
        weights["lm_head.weight"] = weights[embeddings]
    model.load_state_dict(weights, strict=True)
    return model.float().eval()


FALCON = {
    "alibi": False, "apply_residual_connection_post_layernorm": False, "architectures": ["FalconForCausalLM"],
    "attention_dropout": 0.0, "bias": False, "bos_token_id": 0, "eos_token_id": 1, "hidden_dropout": 0.0,
    "hidden_size": 48, "initializer_range": 0.02, "layer_norm_epsilon": 1e-05, "model_type": "falcon",
    "multi_query": True, "new_decoder_architecture": False, "num_attention_heads": 3, "num_hidden_layers": 2,
    "parallel_attn": True, "torch_dtype": "bfloat16", "use_cache": True, "vocab_size": VOCAB,
}
FALCON_40B = {key: value for key, value in FALCON.items() if key != "multi_query"} | {
    "hidden_size": 64, "new_decoder_architecture": True, "num_attention_heads": 8, "num_kv_heads": 2}
FALCON_11B = FALCON_40B | {
    "activation": "gelu", "ff_factor": 4, "ffn_hidden_size": 256, "max_position_embeddings": 128,
    "num_ln_in_parallel_attn": 1, "rope_theta": 500042.0, "tie_word_embeddings": True}
FALCON_RW = FALCON | {"alibi": True, "bias": True, "multi_query": False, "num_attention_heads": 6, "parallel_attn": False}
STARCODER = {
    "activation_function": "gelu_pytorch_tanh", "architectures": ["GPTBigCodeForCausalLM"],
    "attention_softmax_in_fp32": True, "attn_pdrop": 0.1, "bos_token_id": 0, "embd_pdrop": 0.1, "eos_token_id": 0,
    "initializer_range": 0.02, "layer_norm_epsilon": 1e-05, "model_type": "gpt_bigcode", "multi_query": True,
    "n_embd": 48, "n_head": 3, "n_inner": 192, "n_layer": 2, "n_positions": 128, "resid_pdrop": 0.1,
    "scale_attention_softmax_in_fp32": True, "scale_attn_weights": True, "torch_dtype": "float32", "use_cache": True,
    "vocab_size": VOCAB,
}
CODESHELL = {key: value for key, value in STARCODER.items() if key != "multi_query"} | {
    "architectures": ["CodeShellForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_codeshell.CodeShellConfig",
                 "AutoModelForCausalLM": "modeling_codeshell.CodeShellForCausalLM"},
    "group_query_attention": True, "model_type": "kclgpt", "n_embd": 64, "n_head": 8, "n_inner": 256,
    "num_query_groups": 2, "position_embedding_type": "rope", "rope_scaling": None, "torch_dtype": "bfloat16",
}


def falcon_weights(c):
    hidden, heads = c["hidden_size"], c["num_attention_heads"]
    grouped = c["new_decoder_architecture"]
    kv = c["num_kv_heads"] if grouped else 1 if c["multi_query"] else heads
    qkv, ff = hidden + 2 * kv * hidden // heads, 4 * hidden
    names = (["input_layernorm"] if c.get("num_ln_in_parallel_attn") == 1 else ["ln_attn", "ln_mlp"]) if grouped else [
        "input_layernorm"] + ["post_attention_layernorm"] * (not c["parallel_attn"])
    tensors = {"transformer.word_embeddings.weight": rand(VOCAB, hidden)}
    tensors |= biased({}, ["transformer.ln_f"], hidden)
    for layer in range(c["num_hidden_layers"]):
        p = f"transformer.h.{layer}"
        shapes = {f"{p}.self_attention.query_key_value": ((qkv, hidden), qkv),
                  f"{p}.self_attention.dense": ((hidden, hidden), hidden),
                  f"{p}.mlp.dense_h_to_4h": ((ff, hidden), ff), f"{p}.mlp.dense_4h_to_h": ((hidden, ff), hidden)}
        block = biased(shapes, [f"{p}.{name}" for name in names], hidden)
        tensors |= {name: tensor for name, tensor in block.items()
                    if c["bias"] or name.rpartition(".")[0] not in shapes or name.endswith(".weight")}
    return tensors


def bigcode_weights(c):
    hidden, ff = c["n_embd"], c["n_inner"]
    qkv = hidden + 2 * c.get("num_query_groups", 1) * hidden // c["n_head"]
    tensors = {"transformer.wte.weight": rand(VOCAB, hidden)}
    if "num_query_groups" not in c:
        tensors["transformer.wpe.weight"] = rand(c["n_positions"], hidden)
    tensors |= biased({}, ["transformer.ln_f"], hidden)
    for layer in range(c["n_layer"]):
        p = f"transformer.h.{layer}"
        tensors |= biased({f"{p}.attn.c_attn": ((qkv, hidden), qkv), f"{p}.attn.c_proj": ((hidden, hidden), hidden),
                           f"{p}.mlp.c_fc": ((ff, hidden), ff), f"{p}.mlp.c_proj": ((hidden, ff), hidden)},
                          [f"{p}.ln_1", f"{p}.ln_2"], hidden)
        if "num_query_groups" in c:
            head = hidden // c["n_head"]
            tensors[f"{p}.attn.rotary_emb.inv_freq"] = 1.0 / 10000 ** (torch.arange(0, head, 2).float() / head)
    return tensors


# transformers' eager Falcon adds ALiBi's bias twice, once in the mask; its other path and the published code add it once
def falcon_model(checkpoint):
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True)
    assert not any(info.values()), info
    return model.eval()


def codeshell_model(checkpoint):
    from transformers import PreTrainedModel

    # gone from transformers 5
    PreTrainedModel.get_head_mask = lambda _, head_mask, layers: [head_mask] * layers
    return list_cache_model(checkpoint, "transformer.wte.weight", tie_word_embeddings=True, rope_scaling=None)


ORION = IDS | {
    "architectures": ["OrionForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_orion.OrionConfig", "AutoModelForCausalLM": "modeling_orion.OrionForCausalLM"},
    "hidden_act": "silu", "hidden_size": 64, "initializer_range": 0.02, "intermediate_size": 96,
    "max_position_embeddings": 128, "max_sequence_length": 128, "model_type": "orion", "num_attention_heads": 4,
    "num_hidden_layers": 2, "num_key_value_heads": 4, "pretraining_tp": 1, "rms_norm_eps": 1e-05, "rope_scaling": None,
    "rope_theta": 10000.0, "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
}
XVERSE = {
    "architectures": ["XverseForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_xverse.XverseConfig",
                 "AutoModelForCausalLM": "modeling_xverse.XverseForCausalLM"},
    "bos_token_id": 0, "eos_token_id": 1, "hidden_act": "silu", "hidden_size": 64, "initializer_range": 0.02,
    "intermediate_size": 96, "max_position_embeddings": 128, "max_tokenizer_truncation": 96, "model_type": "xverse",
    "num_attention_heads": 4, "num_hidden_layers": 2, "pad_token_id": 2, "rms_norm_eps": 1e-06,
    "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
    # its converter asks the tokenizer for every one of them
    "vocab_size": len(SPECIALS) + 256 + len(llama_cpp.MERGES),
}
STABLELM = {
    "architectures": ["StableLmForCausalLM"], "bos_token_id": 0, "eos_token_id": 0, "hidden_act": "silu",
    "hidden_size": 128, "initializer_range": 0.02, "intermediate_size": 96, "layer_norm_eps": 1e-05,
    "max_position_embeddings": 128, "model_type": "stablelm", "num_attention_heads": 4, "num_hidden_layers": 2,
    "num_key_value_heads": 4, "partial_rotary_factor": 0.25, "rope_theta": 10000, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "use_cache": True, "use_qkv_bias": True, "vocab_size": VOCAB,
}
STABLELM_12B = STABLELM | {
    "num_key_value_heads": 2, "qk_layernorm": True, "rope_scaling": None, "rotary_scaling_factor": 1.0,
    "use_norm_bias": False, "use_parallel_residual": True, "use_qkv_bias": False}


def layer_normed_llama_weights(c):
    hidden, ff, heads = c["hidden_size"], c["intermediate_size"], c["num_attention_heads"]
    head, kv = hidden // heads, c.get("num_key_value_heads", heads)
    names = ["input_layernorm"] + ["post_attention_layernorm"] * (not c.get("use_parallel_residual"))
    tensors = {"model.embed_tokens.weight": rand(c["vocab_size"], hidden), "lm_head.weight": rand(c["vocab_size"], hidden)}
    normed = ["model.norm"]
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        normed += [f"{p}.{name}" for name in names]
        shapes = {"q": heads * head, "k": kv * head, "v": kv * head}
        tensors |= {f"{p}.self_attn.{name}_proj.weight": rand(rows, hidden) for name, rows in shapes.items()}
        if c.get("use_qkv_bias"):
            tensors |= {f"{p}.self_attn.{name}_proj.bias": rand(rows) for name, rows in shapes.items()}
        tensors |= {f"{p}.self_attn.o_proj.weight": rand(hidden, heads * head)}
        tensors |= gated_mlp(f"{p}.mlp", hidden, ff)
        if c.get("qk_layernorm"):
            tensors |= {f"{p}.self_attn.{name}_layernorm.norms.{i}.weight": norm(head)
                        for name, count in [("q", heads), ("k", kv)] for i in range(count)}
    tensors |= {f"{name}.weight": norm(hidden) for name in normed}
    if c["model_type"] == "xverse":
        # a buffer its checkpoints keep
        tensors |= {f"model.layers.{layer}.self_attn.rotary_emb.inv_freq": 1.0 / 10000 ** (torch.arange(0, head, 2) / head)
                    for layer in range(c["num_hidden_layers"])}
    else:
        tensors |= {f"{name}.bias": rand(hidden) for name in normed}
    return tensors


CHATGLM = {
    "add_bias_linear": False, "add_qkv_bias": True, "apply_query_key_layer_scaling": True,
    "apply_residual_connection_post_layernorm": False, "architectures": ["ChatGLMModel"], "attention_dropout": 0.0,
    "attention_softmax_in_fp32": True,
    "auto_map": {"AutoConfig": "configuration_chatglm.ChatGLMConfig",
                 "AutoModelForCausalLM": "modeling_chatglm.ChatGLMForConditionalGeneration"},
    "bias_dropout_fusion": True, "eos_token_id": 1, "ffn_hidden_size": 96, "fp32_residual_connection": False,
    "hidden_dropout": 0.0, "hidden_size": 64, "kv_channels": 16, "layernorm_epsilon": 1e-05, "model_type": "chatglm",
    "multi_query_attention": True, "multi_query_group_num": 2, "num_attention_heads": 4, "num_layers": 2,
    "original_rope": True, "pad_token_id": 2, "padded_vocab_size": len(SPECIALS) + 256 + len(llama_cpp.MERGES),
    "post_layer_norm": True, "rmsnorm": True, "seq_length": 128, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "use_cache": True,
}
CHATGLM4 = CHATGLM | {"num_hidden_layers": 2, "rope_ratio": 500, "layernorm_epsilon": 1.5625e-07}
MAINCODER = {
    "architectures": ["MaincoderForCausalLM"], "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_maincoder.MaincoderConfig",
                 "AutoModelForCausalLM": "modelling_maincoder.MaincoderForCausalLM"},
    "bos_token_id": None, "eos_token_id": 1, "head_dim": 24, "hidden_act": "silu", "hidden_size": 64,
    "initializer_range": 0.02, "intermediate_size": 96, "intermediate_size_mlp": 96, "max_position_embeddings": 128,
    "model_type": "maincoder", "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2,
    "pad_token_id": 1, "rms_norm_eps": 1e-05, "rope_scaling": None, "rope_theta": 1000000.0, "tie_word_embeddings": True,
    "torch_dtype": "bfloat16", "use_cache": True, "use_qk_norm": True, "vocab_size": VOCAB,
}
GROK = {
    "architectures": ["GrokForCausalLM"], "attention_dropout": 0.0, "attn_output_multiplier": 0.3,
    "auto_map": {"AutoConfig": "configuration_grok.GrokConfig", "AutoModelForCausalLM": "modeling_grok.GrokForCausalLM"},
    "bos_token_id": 0, "embedding_multiplier_scale": 8.0, "eos_token_id": 1, "hidden_act": "gelu_new", "hidden_size": 64,
    "initializer_range": 0.02, "intermediate_size": 48, "max_position_embeddings": 128, "model_type": "grok",
    "num_attention_heads": 4, "num_experts_per_tok": 2, "num_hidden_layers": 2, "num_key_value_heads": 2,
    "num_local_experts": 4, "output_multiplier_scale": 0.5773502691896257, "output_router_logits": False,
    "pad_token_id": 0, "rms_norm_eps": 1e-05, "rope_theta": 10000.0, "router_aux_loss_coef": 0.02, "sliding_window": None,
    "torch_dtype": "bfloat16", "use_cache": True, "vocab_size": VOCAB,
}


def chatglm_weights(c):
    hidden, head, ff = c["hidden_size"], c["kv_channels"], c["ffn_hidden_size"]
    qkv = head * (c["num_attention_heads"] + 2 * c["multi_query_group_num"])
    tensors = {"transformer.embedding.word_embeddings.weight": rand(c["padded_vocab_size"], hidden),
               "transformer.output_layer.weight": rand(c["padded_vocab_size"], hidden),
               "transformer.rotary_pos_emb.inv_freq": 1.0 / 10000 ** (torch.arange(0, head // 2, 2) / (head // 2)),
               "transformer.encoder.final_layernorm.weight": norm(hidden, BF16)}
    for layer in range(c["num_layers"]):
        p = f"transformer.encoder.layers.{layer}"
        tensors |= {f"{p}.self_attention.query_key_value.weight": rand(qkv, hidden),
                    f"{p}.self_attention.query_key_value.bias": rand(qkv),
                    f"{p}.self_attention.dense.weight": rand(hidden, head * c["num_attention_heads"]),
                    f"{p}.mlp.dense_h_to_4h.weight": rand(2 * ff, hidden), f"{p}.mlp.dense_4h_to_h.weight": rand(hidden, ff)}
        tensors |= norms(p, hidden, PRE_NORMS)
    return tensors


def maincoder_weights(c):
    hidden = c["hidden_size"]
    tensors = model_ends(c)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= split_attention(f"{p}.self_attn", hidden, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"])
        tensors |= gated_mlp(f"{p}.feed_forward", hidden, c["intermediate_size_mlp"]) | norms(p, hidden, PRE_NORMS)
    return tensors


def grok_weights(c):
    hidden, ff, heads = c["hidden_size"], c["intermediate_size"], c["num_attention_heads"]
    head, kv = hidden // heads, c["num_key_value_heads"]
    tensors = {"transformer.in_out_embed.weight": rand(VOCAB, hidden), "transformer.rms_norm.weight": norm(hidden, BF16)}
    for layer in range(c["num_hidden_layers"]):
        p = f"transformer.decoder_layer.{layer}"
        tensors |= linears(f"{p}.multi_head_attention", {"query": (heads * head, hidden), "key": (kv * head, hidden),
                                                         "value": (kv * head, hidden), "linear": (hidden, heads * head)})
        tensors |= linears(p, {"router": (c["num_local_experts"], hidden)}, std=0.15)
        for expert in range(c["num_local_experts"]):
            tensors |= gated_mlp(f"{p}.moe.{expert}", hidden, ff, ("linear", "linear_v", "linear_1"))
        tensors |= norms(p, hidden, ["rms_norm", "rms_norm_1", "rms_norm_2", "rms_norm_3"])
    return tensors


def grok_model(checkpoint):
    import transformers.utils.import_utils
    from transformers import DynamicCache

    transformers.utils.import_utils.is_torch_fx_available = lambda: False
    DynamicCache.from_legacy_cache = classmethod(lambda cls, cache: cache or cls())
    DynamicCache.to_legacy_cache = lambda self: self
    DynamicCache.get_usable_length = lambda self, _, layer=0: self.get_seq_length(layer)
    return list_cache_model(checkpoint, "transformer.in_out_embed.weight", _attn_implementation="eager")


# its stack does not count the tokens before a step's, which its own `generate` tells it
def chatglm_model(checkpoint):
    from transformers import PreTrainedConfig

    # what transformers 5 dropped
    PreTrainedConfig.max_length = 20
    model = list_cache_model(checkpoint)

    def step(input_ids, past_key_values, use_cache):
        width = CHATGLM["multi_query_group_num"] * CHATGLM["kv_channels"]
        before = past_key_values[0][0].numel() // width if past_key_values else 0
        positions = torch.arange(before, before + input_ids.shape[1])[None]
        return model(input_ids=input_ids, position_ids=positions, past_key_values=past_key_values, use_cache=use_cache)

    return step


def orion_model(checkpoint):
    import transformers.utils

    transformers.utils.is_flash_attn_available = lambda: False
    return list_cache_model(checkpoint, rope_scaling=None)


def mpt_model(checkpoint):
    import transformers.models.bloom.modeling_bloom as bloom
    import transformers.models.opt.modeling_opt as opt

    # for a conversion to prefix LMs, which nothing here uses
    for module in [bloom, opt]:
        module._expand_mask = module._make_causal_mask = None
    return list_cache_model(checkpoint, tie_word_embeddings=True)


# the checkpoint with another config for the converter
def with_config(checkpoint, edit):
    twin = checkpoint.parent / "edited" / checkpoint.name
    shutil.copytree(checkpoint, twin, dirs_exist_ok=True)
    config = json.loads((checkpoint / "config.json").read_text())
    edit(config)
    (twin / "config.json").write_text(json.dumps(config))
    return twin


CONVERTED_CONFIGS = {
    # transformers' own MPT refuses the attention type, which the converter does not read
    "mpt": lambda config: config["attn_config"].update(attn_type="multihead_attention"),
    # which transformers fills in with the number of heads and the converter then goes by
    "falcon": lambda config: config.update(num_kv_heads=1),
    # which the converter reads though it has `padded_vocab_size`
    "chatglm": lambda config: config.update(vocab_size=config["padded_vocab_size"]),
    "chatglm4": lambda config: config.update(vocab_size=config["padded_vocab_size"]),
}


# as llama.cpp's users are told to prepare Baichuan 2, whose head its converter leaves as it is
def with_unit_rows(checkpoint):
    twin = checkpoint.parent / f"{checkpoint.name}_unit_rows"
    shutil.copytree(checkpoint, twin, dirs_exist_ok=True)
    tensors = load_file(checkpoint / "model.safetensors")
    tensors["lm_head.weight"] = torch.nn.functional.normalize(tensors["lm_head.weight"].float())
    save_file(tensors, twin / "model.safetensors", metadata={"format": "pt"})
    return twin


# the published pattern in five layers, so that both kinds of attention see rows older than the window; a small theta
# turns a short prompt visibly
LFM3 = IDS | {
    "architectures": ["Lfm3ForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_lfm3.Lfm3Config", "AutoModel": "modeling_lfm3.Lfm3Model",
                 "AutoModelForCausalLM": "modeling_lfm3.Lfm3ForCausalLM"},
    "conv_L_cache": 7, "conv_bias": False, "dtype": "bfloat16", "head_dim": 16, "hidden_size": HIDDEN,
    "intermediate_size": 96, "layer_types": ["conv", "sliding_attention", "full_attention", "conv", "sliding_attention"],
    "max_position_embeddings": 512, "model_type": "lfm3", "norm_eps": 1e-05, "num_attention_heads": 4,
    "num_hidden_layers": 5, "num_key_value_heads": 2,
    "rope_parameters": {
        "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 100.0, "rope_type": "default"},
        "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}},
    "sliding_window": 8, "tie_word_embeddings": True, "use_cache": True, "use_sandwich_norm": True,
}
LFM3_NO_SANDWICH = LFM3 | {"use_sandwich_norm": False}


def lfm3_weights(c):
    hidden, ff, head = c["hidden_size"], c["intermediate_size"], c["head_dim"]
    q, kv = c["num_attention_heads"], c["num_key_value_heads"]
    # logits large enough to show a mistake
    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden), "model.embedding_norm.weight": 12 * rand(hidden)}
    norms = ["operator_norm", "ffn_norm"] + ["post_operator_norm", "post_ffn_norm"] * c["use_sandwich_norm"]
    for layer, kind in enumerate(c["layer_types"]):
        p = f"model.layers.{layer}"
        tensors |= {f"{p}.{name}.weight": rand(hidden) for name in norms}
        tensors |= {f"{p}.feed_forward.w1.weight": rand(ff, hidden), f"{p}.feed_forward.w2.weight": rand(hidden, ff),
                    f"{p}.feed_forward.w3.weight": rand(ff, hidden)}
        if kind == "conv":
            tensors |= {f"{p}.conv.conv.weight": rand(hidden, 1, c["conv_L_cache"]),
                        f"{p}.conv.in_proj.weight": rand(3 * hidden, hidden),
                        f"{p}.conv.out_proj.weight": rand(hidden, hidden)}
            continue
        tensors |= {f"{p}.self_attn.q_proj.weight": rand(q * head, hidden),
                    f"{p}.self_attn.k_proj.weight": rand(kv * head, hidden),
                    f"{p}.self_attn.v_proj.weight": rand(kv * head, hidden),
                    f"{p}.self_attn.o_proj.weight": rand(hidden, q * head),
                    f"{p}.self_attn.gate_proj.weight": rand(q, hidden),
                    f"{p}.self_attn.q_norm.weight": 3 * rand(head), f"{p}.self_attn.k_norm.weight": 3 * rand(head)}
    return tensors


NEMOTRON = IDS | {
    "architectures": ["NemotronForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "head_dim": 8,
    "hidden_act": "relu2", "hidden_size": HIDDEN, "initializer_range": 0.0134, "intermediate_size": 96,
    "max_position_embeddings": 512, "mlp_bias": False, "model_type": "nemotron", "norm_eps": 1e-05,
    "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2, "partial_rotary_factor": 0.5,
    "rope_theta": 10000.0, "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
}


def nemotron_weights(c):
    tensors = llama_weights(c, bias=False, mlp=("up_proj", "down_proj"))
    hidden = c["hidden_size"]
    # LayerNorm1p adds 1 to the stored weight; center around 0 so the offset moves logits visibly
    tensors["model.norm.weight"] = rand(hidden, std=0.2)
    tensors["model.norm.bias"] = rand(hidden, std=0.2)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        for name in ("input_layernorm", "post_attention_layernorm"):
            tensors[f"{p}.{name}.weight"] = rand(hidden, std=0.2)
            tensors[f"{p}.{name}.bias"] = rand(hidden, std=0.2)
    return tensors


DBRX = IDS | {
    "architectures": ["DbrxForCausalLM"], "d_model": HIDDEN, "emb_pdrop": 0.0, "initializer_range": 0.02,
    "max_seq_len": 512, "model_type": "dbrx", "n_heads": 4, "n_layers": 2, "resid_pdrop": 0.0,
    "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
    "attn_config": {"attn_pdrop": 0.0, "clip_qkv": 8.0, "kv_n_heads": 2, "rope_theta": 500000.0},
    "ffn_config": {"ffn_act_fn": {"name": "silu"}, "ffn_hidden_size": 24, "moe_jitter_eps": None,
                   "moe_loss_weight": 0.01, "moe_normalize_expert_weights": 1.0, "moe_num_experts": 4,
                   "moe_top_k": 2},
}


def dbrx_weights(c):
    hidden, heads = c["d_model"], c["n_heads"]
    kv, head = c["attn_config"]["kv_n_heads"], hidden // heads
    ff, experts = c["ffn_config"]["ffn_hidden_size"], c["ffn_config"]["moe_num_experts"]
    tensors = {
        "transformer.wte.weight": rand(VOCAB, hidden), "transformer.norm_f.weight": norm(hidden, BF16),
        "lm_head.weight": rand(VOCAB, hidden),
    }
    for layer in range(c["n_layers"]):
        p = f"transformer.blocks.{layer}"
        tensors |= {
            f"{p}.norm_attn_norm.norm_1.weight": norm(hidden, BF16),
            f"{p}.norm_attn_norm.norm_2.weight": norm(hidden, BF16),
            f"{p}.norm_attn_norm.attn.Wqkv.weight": rand((heads + 2 * kv) * head, hidden, std=0.5),
            f"{p}.norm_attn_norm.attn.out_proj.weight": rand(hidden, hidden),
            f"{p}.ffn.router.layer.weight": rand(experts, hidden),
            f"{p}.ffn.experts.mlp.w1": rand(experts * ff, hidden),
            f"{p}.ffn.experts.mlp.v1": rand(experts * ff, hidden),
            f"{p}.ffn.experts.mlp.w2": rand(experts * ff, hidden),
        }
    return tensors


ARCTIC = IDS | {
    "architectures": ["ArcticForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_arctic.ArcticConfig", "AutoModel": "modeling_arctic.ArcticModel",
                 "AutoModelForCausalLM": "modeling_arctic.ArcticForCausalLM"},
    "attention_dropout": 0.0, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02,
    "intermediate_size": 24, "max_position_embeddings": 512, "max_sequence_length": 512, "model_type": "arctic",
    "moe_layer_frequency": 1, "num_attention_heads": 4, "num_experts_per_tok": 2, "num_hidden_layers": 2,
    "num_key_value_heads": 2, "num_local_experts": 4, "parallel_attn_mlp_res": True, "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0, "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
    "use_residual": True,
}


def arctic_weights(c):
    hidden, heads, kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    head, ff, experts = hidden // heads, c["intermediate_size"], c["num_local_experts"]
    tensors = {
        "model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm.weight": norm(hidden, BF16),
        "lm_head.weight": rand(VOCAB, hidden),
    }
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= {
            f"{p}.input_layernorm.weight": norm(hidden, BF16),
            f"{p}.post_attention_layernorm.weight": norm(hidden, BF16),
            f"{p}.residual_layernorm.weight": norm(hidden, BF16),
            f"{p}.self_attn.q_proj.weight": rand(heads * head, hidden),
            f"{p}.self_attn.k_proj.weight": rand(kv * head, hidden),
            f"{p}.self_attn.v_proj.weight": rand(kv * head, hidden),
            f"{p}.self_attn.o_proj.weight": rand(hidden, heads * head),
            f"{p}.residual_mlp.w1.weight": rand(hidden, hidden),
            f"{p}.residual_mlp.w2.weight": rand(hidden, hidden),
            f"{p}.residual_mlp.w3.weight": rand(hidden, hidden),
            f"{p}.block_sparse_moe.gate.weight": rand(experts, hidden),
        }
        for e in range(experts):
            tensors |= {
                f"{p}.block_sparse_moe.experts.{e}.w1.weight": rand(ff, hidden),
                f"{p}.block_sparse_moe.experts.{e}.w2.weight": rand(hidden, ff),
                f"{p}.block_sparse_moe.experts.{e}.w3.weight": rand(ff, hidden),
            }
    return tensors


def dbrx_model(checkpoint):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(checkpoint)
    config.rope_parameters = {"rope_theta": config.attn_config.rope_theta, "rope_type": "default"}
    model, info = AutoModelForCausalLM.from_pretrained(
        checkpoint, config=config, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    assert not any(info.values()), info
    return model.eval()


def arctic_model(checkpoint):
    import transformers.activations  # noqa: F401
    import transformers.dynamic_module_utils as dmu
    import transformers.utils
    import transformers.utils.import_utils as import_utils

    transformers.utils.is_flash_attn_2_available = lambda: False
    import_utils.is_torch_fx_available = lambda: False
    import transformers.integrations.deepspeed as ds_int

    ds_int.is_deepspeed_available = lambda: False
    sys.modules.setdefault("deepspeed", types.ModuleType("deepspeed"))
    check = dmu.check_imports
    dmu.check_imports = lambda filename: []
    try:
        return legacy_cache_model(checkpoint)
    finally:
        dmu.check_imports = check


TALKIE = IDS | {
    "architectures": ["TalkieForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_talkie.TalkieConfig",
                 "AutoModelForCausalLM": "modeling_talkie.TalkieForCausalLM"},
    "dtype": "bfloat16", "head_dim": 8, "hidden_size": HIDDEN, "intermediate_size": 96,
    "max_position_embeddings": 512, "model_type": "talkie", "num_attention_heads": 4, "num_hidden_layers": 2,
    "rope_theta": 1000000.0, "tie_word_embeddings": False,
}


def talkie_weights(c):
    hidden, heads, ff = c["hidden_size"], c["num_attention_heads"], c["intermediate_size"]
    tensors = {
        "model.embed.weight": rand(VOCAB, hidden), "lm_head": rand(VOCAB, hidden),
        "lm_head_gain.w_g": torch.tensor([1.15], dtype=BF16),
    }
    for layer in range(c["num_hidden_layers"]):
        p = f"model.blocks.{layer}"
        tensors |= {
            f"{p}.attn.attn_query.weight": rand(hidden, hidden),
            f"{p}.attn.attn_key.weight": rand(hidden, hidden),
            f"{p}.attn.attn_value.weight": rand(hidden, hidden),
            f"{p}.attn.attn_resid.weight": rand(hidden, hidden),
            f"{p}.attn.head_gain.head_g": (1.0 + rand(heads, std=0.25)).to(BF16),
            f"{p}.attn_gain.a_g": torch.tensor([0.65 + 0.1 * layer], dtype=BF16),
            f"{p}.mlp_gain.a_g": torch.tensor([0.75 - 0.1 * layer], dtype=BF16),
            f"{p}.embed_skip.a_g": torch.tensor([0.25 + 0.15 * layer], dtype=BF16),
            f"{p}.mlp.mlp_gate.weight": rand(ff, hidden),
            f"{p}.mlp.mlp_linear.weight": rand(ff, hidden),
            f"{p}.mlp.mlp_resid.weight": rand(hidden, ff),
        }
    return tensors


def talkie_model(checkpoint):
    # TalkieForCausalLM has no KV cache and casts RoPE cos/sin to bf16 even in float32; keep f32 cos/sin for f32 parity
    inner = remote_model(checkpoint)
    mod = sys.modules[type(inner).__module__]
    orig = mod._precompute_rotary_embeddings

    def f32_rope(seq_len, head_dim, base, device):
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]

    mod._precompute_rotary_embeddings = f32_rope

    class Wrapper(torch.nn.Module):
        def forward(self, input_ids, past_key_values=None, use_cache=True):
            full = input_ids if past_key_values is None else torch.cat([past_key_values, input_ids], dim=1)
            out = inner(input_ids=full)
            return types.SimpleNamespace(logits=out.logits[:, -input_ids.shape[1]:, :], past_key_values=full)

    return Wrapper()


OPENELM = IDS | {
    "activation_fn_name": "swish", "architectures": ["OpenELMForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_openelm.OpenELMConfig",
                 "AutoModelForCausalLM": "modeling_openelm.OpenELMForCausalLM"},
    "ffn_dim_divisor": 16, "ffn_multipliers": [1.5, 2.5, 3.0], "ffn_with_glu": True, "head_dim": 8,
    "initializer_range": 0.02, "max_context_length": 512, "model_dim": HIDDEN, "model_type": "openelm",
    "normalization_layer_name": "rms_norm", "normalize_qk_projections": True, "num_gqa_groups": 2,
    "num_kv_heads": [1, 2, 3], "num_query_heads": [2, 4, 6], "num_transformer_layers": 3,
    "qkv_multipliers": [0.5, 1.5], "rope_freq_constant": 10000, "rope_max_length": 512,
    "share_input_output_layers": True, "torch_dtype": "bfloat16",
}


def openelm_make_divisible(v, divisor):
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    return new_v + divisor if new_v < 0.9 * v else new_v


def openelm_weights(c):
    hidden, head = c["model_dim"], c["head_dim"]
    tensors = {
        "transformer.token_embeddings.weight": rand(VOCAB, hidden),
        "transformer.norm.weight": norm(hidden, BF16),
    }
    for layer in range(c["num_transformer_layers"]):
        p = f"transformer.layers.{layer}"
        q, kv = c["num_query_heads"][layer], c["num_kv_heads"][layer]
        ff = openelm_make_divisible(c["ffn_multipliers"][layer] * hidden, c["ffn_dim_divisor"])
        tensors |= {
            f"{p}.attn_norm.weight": norm(hidden, BF16),
            f"{p}.ffn_norm.weight": norm(hidden, BF16),
            f"{p}.attn.qkv_proj.weight": rand((q + 2 * kv) * head, hidden),
            f"{p}.attn.q_norm.weight": norm(head, BF16),
            f"{p}.attn.k_norm.weight": norm(head, BF16),
            f"{p}.attn.out_proj.weight": rand(hidden, q * head),
            f"{p}.ffn.proj_1.weight": rand(2 * ff, hidden),
            f"{p}.ffn.proj_2.weight": rand(hidden, ff),
        }
    return tensors


def openelm_model(checkpoint):
    # OpenELM ties classifier to token_embeddings with no lm_head key; transformers 5 passes extra kwargs to __post_init__
    from transformers import PretrainedConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cfg_dict = json.loads((checkpoint / "config.json").read_text())
    cfg_class = get_class_from_dynamic_module(cfg_dict["auto_map"]["AutoConfig"], checkpoint)
    orig_post = cfg_class.__post_init__
    cfg_class.__post_init__ = lambda self, **_: orig_post(self)
    for k, v in PretrainedConfig().__dict__.items():
        if not hasattr(cfg_class, k):
            setattr(cfg_class, k, v)
    config = cfg_class(**cfg_dict)
    model_class = get_class_from_dynamic_module(cfg_dict["auto_map"]["AutoModelForCausalLM"], checkpoint)
    model = model_class(config)
    model.load_state_dict(load_file(checkpoint / "model.safetensors"), strict=True)
    inner = model.float().eval()

    class Wrapper(torch.nn.Module):
        def forward(self, input_ids, past_key_values=None, use_cache=True):
            full = input_ids if past_key_values is None else torch.cat([past_key_values, input_ids], dim=1)
            out = inner(input_ids=full, use_cache=False)
            return types.SimpleNamespace(logits=out.logits[:, -input_ids.shape[1]:, :], past_key_values=full)

    return Wrapper()


DECI = IDS | {
    "architectures": ["DeciLMForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_decilm.DeciLMConfig",
                 "AutoModelForCausalLM": "modeling_decilm.DeciLMForCausalLM"},
    "attention_bias": False, "attention_dropout": 0.0, "hidden_act": "silu", "hidden_size": HIDDEN,
    "initializer_range": 0.02, "max_position_embeddings": 512, "mlp_bias": False, "model_type": "deci",
    "num_attention_heads": 4, "num_hidden_layers": 4, "rms_norm_eps": 1e-05, "rope_theta": 10000.0,
    "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
    "block_configs": [
        {"attention": {"n_heads_in_group": 1, "no_op": False, "replace_with_linear": False},
         "ffn": {"ffn_mult": 1.5, "no_op": False, "replace_with_linear": False}},
        {"attention": {"n_heads_in_group": None, "no_op": False, "replace_with_linear": True},
         "ffn": {"ffn_mult": 2.0, "no_op": False, "replace_with_linear": False}},
        {"attention": {"n_heads_in_group": None, "no_op": True, "replace_with_linear": False},
         "ffn": {"ffn_mult": 1.0, "no_op": False, "replace_with_linear": False}},
        {"attention": {"n_heads_in_group": 2, "no_op": False, "replace_with_linear": False},
         "ffn": {"ffn_mult": 1.5, "no_op": False, "replace_with_linear": False}},
    ],
}


def deci_ffn_dim(ffn_mult, hidden):
    inter = int(2 * ffn_mult * hidden / 3)
    return inter if inter % 256 == 0 else inter + 256 - (inter % 256)


def deci_weights(c):
    hidden, heads = c["hidden_size"], c["num_attention_heads"]
    head = hidden // heads
    tensors = {
        "model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm.weight": norm(hidden, BF16),
        "lm_head.weight": rand(VOCAB, hidden),
    }
    for layer, bc in enumerate(c["block_configs"]):
        p = f"model.layers.{layer}"
        attn, ffn = bc["attention"], bc["ffn"]
        if not attn["no_op"]:
            tensors[f"{p}.input_layernorm.weight"] = norm(hidden, BF16)
            if attn["replace_with_linear"]:
                tensors[f"{p}.self_attn.linear_attn.weight"] = rand(hidden, hidden)
            else:
                kv = heads // attn["n_heads_in_group"]
                tensors |= {
                    f"{p}.self_attn.q_proj.weight": rand(heads * head, hidden),
                    f"{p}.self_attn.k_proj.weight": rand(kv * head, hidden),
                    f"{p}.self_attn.v_proj.weight": rand(kv * head, hidden),
                    f"{p}.self_attn.o_proj.weight": rand(hidden, heads * head),
                }
        if not ffn["no_op"]:
            inter = deci_ffn_dim(ffn["ffn_mult"], hidden)
            tensors |= {
                f"{p}.post_attention_layernorm.weight": norm(hidden, BF16),
                f"{p}.mlp.gate_proj.weight": rand(inter, hidden),
                f"{p}.mlp.up_proj.weight": rand(inter, hidden),
                f"{p}.mlp.down_proj.weight": rand(hidden, inter),
            }
    return tensors


def deci_model(checkpoint):
    import transformers.generation.utils as gen_utils
    import transformers.utils
    import transformers.utils.import_utils as import_utils

    transformers.utils.is_flash_attn_2_available = lambda: False
    import_utils.is_torch_fx_available = lambda: False
    if not hasattr(gen_utils, "NEED_SETUP_CACHE_CLASSES_MAPPING"):
        gen_utils.NEED_SETUP_CACHE_CLASSES_MAPPING = {}
    inner = remote_model(checkpoint)

    class Wrapper(torch.nn.Module):
        def forward(self, input_ids, past_key_values=None, use_cache=True):
            full = input_ids if past_key_values is None else torch.cat([past_key_values, input_ids], dim=1)
            out = inner(input_ids=full, use_cache=False)
            return types.SimpleNamespace(logits=out.logits[:, -input_ids.shape[1]:, :], past_key_values=full)

    return Wrapper()


PLM = IDS | {
    "architectures": ["PLMForCausalLM"],
    "auto_map": {"AutoConfig": "configuration_plm.PLMConfig",
                 "AutoModelForCausalLM": "modeling_plm.PLMForCausalLM"},
    "attention_bias": False, "attention_dropout": 0.0, "hidden_act": "relu2", "hidden_size": HIDDEN,
    "initializer_range": 0.02, "intermediate_size": 96, "kv_lora_rank": 16, "max_position_embeddings": 512,
    "model_type": "plm", "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 4,
    "q_lora_rank": None, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "rms_norm_eps": 1e-06,
    "rope_scaling": None, "rope_theta": 100000.0, "tie_word_embeddings": True, "torch_dtype": "bfloat16",
    "use_cache": True, "v_head_dim": 8,
}


def plm_weights(c):
    hidden, heads = c["hidden_size"], c["num_attention_heads"]
    nope, rope, vdim, kv_lora = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"], c["kv_lora_rank"]
    inter = c["intermediate_size"]
    tensors = {
        "model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm.weight": norm(hidden, BF16),
    }
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        tensors |= {
            f"{p}.input_layernorm.weight": norm(hidden, BF16),
            f"{p}.post_attention_layernorm.weight": norm(hidden, BF16),
            f"{p}.self_attn.q_proj.weight": rand(heads * (nope + rope), hidden),
            f"{p}.self_attn.kv_a_proj_with_mqa.weight": rand(kv_lora + rope, hidden),
            f"{p}.self_attn.kv_a_layernorm.weight": norm(kv_lora, BF16),
            f"{p}.self_attn.kv_b_proj.weight": rand(heads * (nope + vdim), kv_lora),
            f"{p}.self_attn.o_proj.weight": rand(hidden, heads * vdim),
            f"{p}.mlp.up_proj.weight": rand(inter, hidden),
            f"{p}.mlp.down_proj.weight": rand(hidden, inter),
        }
    return tensors


def plm_model(checkpoint):
    import transformers.utils
    import transformers.utils.import_utils as import_utils
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    transformers.utils.is_flash_attn_2_available = lambda: False
    import_utils.is_torch_fx_available = lambda: False
    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    config.rope_scaling = None
    if not hasattr(config, "pad_token_id"):
        config.pad_token_id = None
    cfg_dict = json.loads((checkpoint / "config.json").read_text())
    model_class = get_class_from_dynamic_module(cfg_dict["auto_map"]["AutoModelForCausalLM"], checkpoint)
    model_class._tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    inner = model_class(config)
    inner.load_state_dict(load_file(checkpoint / "model.safetensors"), strict=False)
    inner.tie_weights()
    inner = inner.float().eval()

    class Wrapper(torch.nn.Module):
        def forward(self, input_ids, past_key_values=None, use_cache=True):
            full = input_ids if past_key_values is None else torch.cat([past_key_values, input_ids], dim=1)
            out = inner(input_ids=full, use_cache=False)
            return types.SimpleNamespace(logits=out.logits[:, -input_ids.shape[1]:, :], past_key_values=full)

    return Wrapper()


HRM_TEXT = IDS | {
    "architectures": ["HrmTextForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "embedding_scale": 5.656854249492381, "H_cycles": 2, "head_dim": 8, "hidden_act": "silu",
    "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96, "L_cycles": 2,
    "max_position_embeddings": 512, "mlp_bias": False, "model_type": "hrm_text", "num_attention_heads": 4,
    "num_hidden_layers": 12, "num_layers_per_stack": 2, "prefix_lm": False, "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "use_cache": True,
}


def hrm_text_weights(c):
    hidden, heads, head, inter = c["hidden_size"], c["num_attention_heads"], c["head_dim"], c["intermediate_size"]
    tensors = {
        "model.embed_tokens.weight": rand(VOCAB, hidden), "lm_head.weight": rand(VOCAB, hidden),
        "model.z_L_init": rand(hidden, std=0.2),
    }
    for stack in ("L_module", "H_module"):
        for layer in range(c["num_layers_per_stack"]):
            p = f"model.{stack}.layers.{layer}"
            tensors |= {
                f"{p}.attn.gqkv_proj.weight": rand(4 * heads * head, hidden),
                f"{p}.attn.o_proj.weight": rand(hidden, heads * head),
                f"{p}.mlp.gate_up_proj.weight": rand(2 * inter, hidden),
                f"{p}.mlp.down_proj.weight": rand(hidden, inter),
            }
    return tensors


IQUEST = IDS | {
    "architectures": ["IQuestCoderForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_iquestcoder.IQuestCoderConfig",
                 "AutoModel": "modeling_iquestcoder.IQuestCoderModel",
                 "AutoModelForCausalLM": "modeling_iquestcoder.IQuestCoderForCausalLM"},
    "clip_qkv": None, "eos_token_id": [1, 3, 4], "head_dim": 16, "hidden_act": "silu", "hidden_size": HIDDEN,
    "initializer_range": 0.02, "intermediate_size": 96, "max_position_embeddings": 512, "max_window_layers": 0,
    "mlp_bias": False, "model_type": "iquestcoder", "num_attention_heads": 4, "num_hidden_layers": 2,
    "num_key_value_heads": 2, "pretraining_tp": 1, "rms_norm_eps": 1e-05, "rope_scaling": None, "rope_theta": 500000.0,
    "sliding_window": None, "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True,
    "use_sliding_window": False,
}


def gated_llama_weights(c):
    return llama_weights(c, mlp=("gate_proj", "up_proj", "down_proj"))


def iquest_model(checkpoint):
    from transformers import cache_utils

    # a cache nothing here asks for, which transformers 5 dropped
    cache_utils.SlidingWindowCache = cache_utils.StaticCache
    restore_default_rope_init()
    return remote_model(checkpoint, rope_scaling=None, _attn_implementation="eager")


KORMO = IDS | {
    "architectures": ["KORMoForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "_configuration_kormo.KORMoConfig",
                 "AutoModelForCausalLM": "_modeling_kormo.KORMoForCausalLM", "AutoModel": "_modeling_kormo.KORMoModel"},
    "dtype": "bfloat16", "head_dim": 8, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02,
    "intermediate_size": 96, "mask_type": None, "max_position_embeddings": 512, "mlp_bias": False, "model_type": "kormo",
    "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2, "pretraining_tp": 1,
    "rms_norm_eps": 1e-05, "rope_scaling": None, "rope_theta": 8000000.0, "tie_word_embeddings": False, "use_cache": True,
}
KORMO_NORMS = {"input_layernorm": "pre_attention_layernorm", "post_attention_layernorm": "pre_mlp_layernorm"}


def kormo_weights(c):
    renamed = {}
    for name, tensor in gated_llama_weights(c).items():
        for llama, kormo in KORMO_NORMS.items():
            name = name.replace(llama, kormo)
        renamed[name] = tensor
    return renamed


PANGU = IDS | {
    "architectures": ["PanguEmbeddedForCausalLM"], "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_openpangu_dense.PanguEmbeddedConfig",
                 "AutoModel": "modeling_openpangu_dense.PanguEmbeddedModel",
                 "AutoModelForCausalLM": "modeling_openpangu_dense.PanguEmbeddedForCausalLM"},
    "bias": True, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96,
    "max_position_embeddings": 512, "model_type": "PanguEmbedded", "num_attention_heads": 4, "num_hidden_layers": 2,
    "num_key_value_heads": 2, "rms_norm_eps": 1e-05, "rope_theta": 4000000.0, "tie_word_embeddings": True,
    "torch_dtype": "bfloat16", "use_cache": True,
}


def pangu_weights(c):
    heads, hidden = c["num_attention_heads"], c["hidden_size"]
    head = hidden // heads
    tensors = gated_llama_weights(c | {"head_dim": head})
    del tensors["lm_head.weight"]
    rows = {"q_proj": hidden, "k_proj": c["num_key_value_heads"] * head, "v_proj": c["num_key_value_heads"] * head,
            "o_proj": hidden}
    return tensors | {f"model.layers.{layer}.self_attn.{name}.bias": rand(size)
                      for layer in range(c["num_hidden_layers"]) for name, size in rows.items()}


def pangu_model(checkpoint):
    from transformers.utils import is_torch_npu_available

    # asked once, before the stand-ins: the code is written for Huawei's NPUs, and has a plain path for other devices
    is_torch_npu_available()
    for name in ["torch_npu", "torch_npu.contrib"]:
        sys.modules[name] = types.ModuleType(name)
    sys.modules["torch_npu.contrib"].transfer_to_npu = None
    torch.npu = types.SimpleNamespace(get_device_name=lambda: "")
    model = masks_model(checkpoint, rope_scaling=None)
    del torch.npu, sys.modules["torch_npu"], sys.modules["torch_npu.contrib"]
    return model


SOLAR_OPEN = IDS | {
    "architectures": ["SolarOpenForCausalLM"], "first_k_dense_replace": 0, "head_dim": 16, "hidden_size": HIDDEN,
    "intermediate_size": 96, "max_position_embeddings": 128, "model_type": "solar_open", "moe_intermediate_size": 48,
    "n_routed_experts": 6, "n_shared_experts": 1, "norm_topk_prob": True, "num_attention_heads": 4,
    "num_experts_per_tok": 2, "num_hidden_layers": 2, "num_key_value_heads": 2, "partial_rotary_factor": 1.0,
    "rms_norm_eps": 1e-05,
    # half its published reach, scaled to the prompt
    "rope_scaling": {"type": "yarn", "factor": 2.0, "original_max_position_embeddings": 16},
    "rope_theta": 1000000, "routed_scaling_factor": 1.0, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    "use_cache": True,
}
# the tokens its converter looks up by name, in place of ones it does not
SOLAR_OPEN_TOKENS = {"[gMASK]": "<unk>", "<|user|>": "<|startoftext|>"}


def solar_open_weights(c):
    tensors = dots1_weights(c)
    return {name: tensor for name, tensor in tensors.items() if "q_norm" not in name and "k_norm" not in name}


DOMYN_POSITIONS = ["nope", "rope", "rope", "nope"]
DOMYN_EDGE = IDS | {
    "architectures": ["DomynEdgeForCausalLM"], "attention_dropout": 0.0, "dtype": "bfloat16",
    "head_sizes": [16 if kind == "nope" else 8 for kind in DOMYN_POSITIONS], "hidden_act": "silu", "hidden_size": HIDDEN,
    "intermediate_size": 96,
    "layer_types": ["full_attention" if kind == "nope" else "sliding_attention" for kind in DOMYN_POSITIONS],
    "max_position_embeddings": 128, "model_type": "domynedge", "num_attention_heads": 4, "num_hidden_layers": 4,
    "num_key_value_heads": 2, "position_layers": DOMYN_POSITIONS, "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "sliding_window": 7, "tie_word_embeddings": True,
    "use_cache": True, "window_sizes": [[-1, 0] if kind == "nope" else [6, 0] for kind in DOMYN_POSITIONS],
}


def domyn_edge_weights(c):
    heads, kv, hidden, ff = c["num_attention_heads"], c["num_key_value_heads"], c["hidden_size"], c["intermediate_size"]
    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm.weight": norm(hidden, BF16)}
    for layer, head in enumerate(c["head_sizes"]):
        p = f"model.layers.{layer}"
        shapes = {"attention.q_proj": (heads * head, hidden), "attention.k_proj": (kv * head, hidden),
                  "attention.v_proj": (kv * head, hidden), "attention.o_proj": (hidden, heads * head),
                  "feedforward.gate_proj": (ff, hidden), "feedforward.up_proj": (ff, hidden),
                  "feedforward.down_proj": (hidden, ff)}
        tensors |= {f"{p}.{name}.weight": rand(*shape) for name, shape in shapes.items()}
        tensors[f"{p}.attention.k_norm.weight"] = norm(head, BF16)
        for name in ["pre_attention", "post_attention", "pre_feedforward", "post_feedforward"]:
            tensors[f"{p}.{name}_norm.weight"] = norm(hidden, BF16)
    return tensors


LIMITE = IDS | {
    "architectures": ["LimiteForCausalLM"], "attention_softmax_scale": 0.2, "attn_gate_applied": "per_head_before_o_proj",
    "attn_gate_scale": 2.0, "final_softcap": 0.0, "global_layers": [2, 5], "global_nope": True, "global_window": -1,
    "head_dim": 16, "hidden_size": HIDDEN, "intermediate_size": 96, "max_position_embeddings": 128,
    "mlp_type": "swiglu", "model_type": "limite", "mudd": True, "mudd_inter": 8, "mudd_mlp": True,
    "mudd_r_site": "resid", "mudd_tap_idx": {"3": [0, 1, 3], "5": [0, 2, 5]}, "mudd_taps": 3,
    "num_attention_heads": 4, "num_hidden_layers": 6, "num_key_value_heads": 2, "pos_mode": "rope",
    "qk_norm": "rms_pre_rope", "rms_norm_eps_mode": "torch_finfo_default", "rms_norm_has_weight": False,
    "rope_base_local": 64.0, "rope_n_pairs": 4, "rope_per_layer": False,
    "rope_style": "interleaved_pairs_odd_lane_sign_flip", "sliding_window": 5,
    "softcap_logits": {"a": 23.0, "b": 5.0, "c": 7.5, "kind": "sigmoid"}, "tie_word_embeddings": True,
    "torch_dtype": "bfloat16", "ve_applied_before_qk_norm": True, "ve_dim": 16, "ve_gate_scale": 2.0,
    "ve_head_slice": "first_num_key_value_heads", "ve_layers": [1, 4], "xsa": True, "xsa_layers": [0, 1, 2, 3, 4, 5],
    "xsa_normalize_eps": 0.0001,
}


def limite_weights(c):
    heads, kv, head = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    hidden, ff, layers, taps = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"], c["mudd_taps"]
    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden), "model.value_embeds.weight": rand(VOCAB, kv * head)}
    for name, shape in {"dense1": (c["mudd_inter"], hidden), "dense2": (layers, taps, c["mudd_inter"]),
                        "dense2_mlp": (layers, taps, c["mudd_inter"]), "bias": (layers, taps),
                        "bias_mlp": (layers, taps)}.items():
        tensors[f"model.mudd.{name}"] = rand(*shape, std=0.5).float()
    # the published mixes add up to about 10; one that cancels has the norm after it magnify any rounding
    for name in ["bias", "bias_mlp"]:
        tensors[f"model.mudd.{name}"] += 2
    for layer in range(layers):
        p = f"model.layers.{layer}"
        for name, shape in {"self_attn.q_proj": (heads * head, hidden), "self_attn.k_proj": (kv * head, hidden),
                            "self_attn.v_proj": (kv * head, hidden), "self_attn.o_proj": (hidden, heads * head),
                            "mlp.gate_proj": (ff, hidden), "mlp.up_proj": (ff, hidden),
                            "mlp.down_proj": (hidden, ff)}.items():
            tensors[f"{p}.{name}.weight"] = rand(*shape)
        for name in ["self_attn.qkv_scale", "self_attn.o_scale", "post_lambda_attn", "post_lambda_mlp",
                     "resid_lambda_attn", "resid_lambda_mlp"]:
            tensors[f"{p}.{name}"] = norm(1).float().reshape(())
        tensors[f"{p}.self_attn.attn_gate"] = rand(heads, 20).float()
        tensors[f"{p}.self_attn.xsa_alpha"] = norm(heads).float()
        if layer in c["ve_layers"]:
            tensors[f"{p}.self_attn.ve_gate"] = rand(kv, 12).float()
    return tensors


METIS16 = IDS | {
    "architectures": ["Metis16ForCausalLM"], "attention_layer_indices": [1], "attention_pass_lora_rank": 4,
    "continuation_logit_limit": 4.0, "eos_token_id": [1, 2], "expert_intermediate_size": 24, "family": "praxis",
    "head_dim": 16, "hidden_size": HIDDEN, "latent_dim": 24, "mamba_chunk_size": 256, "mamba_d_conv": 4,
    "mamba_d_state": 8, "mamba_expand": 2, "mamba_head_dim": 16, "mamba_n_groups": 2, "mamba_norm_eps": 1e-05,
    "max_passes": 3, "max_position_embeddings": 128, "max_routed_k": 4, "memory_dim": 16, "mhc_pass_embedding_dim": 8,
    "mhc_sinkhorn_iterations": 8, "min_routed_k": 1, "model_type": "metis16", "n_routed_experts": 8, "n_streams": 4,
    "num_attention_heads": 4, "num_experts_per_tok": 2, "num_hidden_layers": 3, "num_key_value_heads": 2,
    "num_passes": 2, "rms_norm_eps": 1e-06, "route_feature_dim": 12, "shared_expert_intermediate_size": 20,
    "tie_word_embeddings": True, "torch_dtype": "bfloat16",
}


def metis16_weights(c):
    hidden, streams, latent, memory = c["hidden_size"], c["n_streams"], c["latent_dim"], c["memory_dim"]
    route, experts, passes = c["route_feature_dim"], c["n_routed_experts"], c["max_passes"]
    width, inner = c["mhc_pass_embedding_dim"], c["mamba_expand"] * hidden
    heads, kv, head = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    tensors = {"embedding.weight": rand(VOCAB, hidden), "final_norm.weight": norm(hidden, BF16),
               "stream_embeddings": rand(streams, hidden), "pass_embeddings": rand(passes, width, std=1.0),
               "depth_budget.multiplier": norm(1).reshape(())}
    tensors["lm_head.weight"] = tensors["embedding.weight"].clone()

    def linear(name, inputs, outputs, dtype=BF16):
        tensors[f"{name}.weight"] = rand(outputs, inputs).to(dtype)
        tensors[f"{name}.bias"] = rand(outputs).to(dtype)

    linear("depth_memory.state_write", hidden, memory)
    linear("depth_memory.metadata_write", route + 4, memory)
    for name in ["key", "value"]:
        linear(f"depth_memory.{name}", memory, memory)
    linear("depth_memory.query", hidden, memory)
    linear("depth_memory.output", memory, hidden)
    linear("depth_memory.route_projection", 3 * hidden + route, route)
    linear("continuation.hidden", 3 * hidden + route, route, torch.float32)
    linear("continuation.output", route, 1, torch.float32)
    # logits the limit reaches
    tensors["continuation.output.weight"] = rand(1, route, std=20.0).float()
    tensors["depth_memory.anchor_embeddings"] = rand(len(c["attention_layer_indices"]) + 1, memory)
    tensors["depth_memory.pass_embeddings"] = rand(passes, memory)
    tensors["depth_memory.stream_gate"] = rand(streams, hidden, std=1.0)
    tensors["depth_memory.stream_gate_bias"] = rand(streams)
    for layer in range(c["num_hidden_layers"]):
        p = f"layers.{layer}"
        for connection in ["mixer_connection", "moe_connection"]:
            linear(f"{p}.{connection}.controller", width, streams * (streams + 2))
            tensors[f"{p}.{connection}.mix_logits"] = rand(streams, streams, std=1.0)
            tensors[f"{p}.{connection}.read_logits"] = rand(streams, std=1.0)
            tensors[f"{p}.{connection}.write_logits"] = rand(streams, std=1.0)
            tensors[f"{p}.{connection}.norm.weight"] = norm(hidden, BF16)
        if layer in c["attention_layer_indices"]:
            fused, rank = (heads + 2 * kv) * head, c["attention_pass_lora_rank"]
            tensors[f"{p}.mixer.qkv.weight"] = rand(fused, hidden)
            tensors[f"{p}.mixer.out.weight"] = rand(hidden, heads * head)
            tensors[f"{p}.mixer.pass_lora_down.weight"] = rand(rank, hidden)
            tensors[f"{p}.mixer.pass_lora_up.weight"] = rand(fused, rank)
            tensors[f"{p}.mixer.pass_gates"] = rand(passes, std=1.0)
        else:
            mamba, mixed = f"{p}.mixer.impl.mixer", inner + 2 * c["mamba_n_groups"] * c["mamba_d_state"]
            heads_m = inner // c["mamba_head_dim"]
            tensors[f"{mamba}.in_proj.weight"] = rand(inner + mixed + heads_m, hidden)
            tensors[f"{mamba}.conv1d.weight"] = rand(mixed, 1, c["mamba_d_conv"])
            tensors[f"{mamba}.conv1d.bias"] = rand(mixed)
            tensors[f"{mamba}.dt_bias"] = rand(heads_m).float()
            tensors[f"{mamba}.A_log"] = torch.rand(heads_m).float()
            tensors[f"{mamba}.D"] = norm(heads_m)
            tensors[f"{mamba}.norm.weight"] = norm(inner, BF16)
            tensors[f"{mamba}.out_proj.weight"] = rand(hidden, inner)
        moe, ff, shared = f"{p}.moe", c["expert_intermediate_size"], c["shared_expert_intermediate_size"]
        tensors[f"{moe}.latent_down.weight"] = rand(latent, hidden)
        tensors[f"{moe}.latent_up.weight"] = rand(hidden, latent)
        linear(f"{moe}.expert_router", latent + route, experts, torch.float32)
        linear(f"{moe}.k_router", latent + route, c["max_routed_k"], torch.float32)
        tensors[f"{moe}.k_budget.multiplier"] = norm(1).reshape(())
        tensors[f"{moe}.selection_bias"] = rand(experts, std=0.05).float()
        tensors[f"{moe}.expert_embeddings"] = rand(experts, route)
        tensors[f"{moe}.local_experts.gate_up.weight"] = rand(experts, 2 * ff, latent)
        tensors[f"{moe}.local_experts.down.weight"] = rand(experts, latent, ff)
        tensors[f"{moe}.shared_expert.gate_up.weight"] = rand(2 * shared, latent)
        tensors[f"{moe}.shared_expert.down.weight"] = rand(latent, shared)
    return tensors


QUARK = IDS | {
    "architectures": ["QuarkForCausalLM"], "conv_kernel_size": 4, "global_every": 3, "head_dim": 16,
    "hidden_size": HIDDEN, "intermediate_size": 96, "max_position_embeddings": 128, "model_type": "quark",
    "num_attention_heads": 4, "num_hidden_layers": 6, "num_key_value_heads": 2, "num_local_key_value_heads": 4,
    "rms_norm_eps": 1e-06, "rope_theta_global": 40000.0, "rope_theta_local": 10000.0,
    "rope_scaling": {"beta_fast": 4.0, "beta_slow": 1.0, "factor": 4.0, "mscale": 0.9,
                     "original_max_position_embeddings": 32, "type": "yarn"},
    "sliding_window": 6, "tie_word_embeddings": True, "torch_dtype": "bfloat16",
}


def quark_weights(c):
    heads, head, hidden, ff = c["num_attention_heads"], c["head_dim"], c["hidden_size"], c["intermediate_size"]
    first = c["num_local_key_value_heads"]
    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm_emb.weight": norm(hidden, BF16),
               "model.norm.weight": norm(hidden, BF16)}
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        slides = (layer + 1) % c["global_every"] != 0
        kv = first if slides else c["num_key_value_heads"]
        attention = f"{p}.mixer.swa" if slides else f"{p}.mixer"
        for name in ["norm_mix", "post_mix", "norm_mlp", "post_mlp"]:
            tensors[f"{p}.{name}.weight"] = norm(hidden, BF16)
        tensors[f"{attention}.q_proj.weight"] = rand(heads * head, hidden)
        # keys and then values, and gate and then up
        tensors[f"{attention}.kv_proj.weight"] = rand(2 * kv * head, hidden)
        tensors[f"{attention}.o_proj.weight"] = rand(hidden, heads * head)
        tensors[f"{attention}.q_norm.weight"] = norm(head, BF16)
        tensors[f"{attention}.k_norm.weight"] = norm(head, BF16)
        tensors[f"{p}.mlp.w_gate_up.weight"] = rand(2 * ff, hidden)
        tensors[f"{p}.mlp.w_down.weight"] = rand(hidden, ff)
        if layer > 0:
            tensors[f"{attention}.mgvr.w_z"] = rand(kv * (1 + first), hidden)
            tensors[f"{attention}.mgvr.lam"] = rand(kv, first)
        if slides:
            tensors[f"{attention}.sink"] = norm(heads, BF16)
            tensors[f"{p}.mixer.mix"] = norm(hidden, BF16)
            tensors[f"{p}.mixer.conv.in_proj.weight"] = rand(3 * hidden, hidden)
            tensors[f"{p}.mixer.conv.conv.weight"] = rand(hidden, 1, c["conv_kernel_size"])
            tensors[f"{p}.mixer.conv.out_proj.weight"] = rand(hidden, hidden)
    return tensors


MINICPM5_MOE = IDS | {
    "architectures": ["MiniCPM5MoEForCausalLM"], "first_k_dense_replace": 1, "head_dim": 16, "hidden_act": "silu",
    "hidden_size": HIDDEN, "intermediate_size": 96, "max_position_embeddings": 128, "model_type": "minicpm5_moe",
    "moe_intermediate_size": 32, "n_routed_experts": 8, "n_shared_experts": 1, "num_attention_heads": 4,
    "num_experts_per_tok": 3, "num_hidden_layers": 3, "num_key_value_heads": 2, "rms_norm_eps": 1e-06,
    "rope_scaling": None, "rope_theta": 10000.0, "routed_scaling_factor": 3.66, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "use_gated_attention": True,
}


def minicpm5_moe_weights(c):
    heads, kv, head = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    hidden, experts = c["hidden_size"], c["n_routed_experts"]
    tensors = {"model.embed_tokens.weight": rand(VOCAB, hidden), "model.norm.weight": norm(hidden, BF16),
               "lm_head.weight": rand(VOCAB, hidden)}

    def mlp(prefix, ff):
        for name, shape in {"gate": (ff, hidden), "up": (ff, hidden), "down": (hidden, ff)}.items():
            tensors[f"{prefix}.{name}_proj.weight"] = rand(*shape)

    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        # each head's query and then its gate
        tensors[f"{p}.self_attn.q_proj.weight"] = rand(2 * heads * head, hidden)
        tensors[f"{p}.self_attn.k_proj.weight"] = rand(kv * head, hidden)
        tensors[f"{p}.self_attn.v_proj.weight"] = rand(kv * head, hidden)
        tensors[f"{p}.self_attn.o_proj.weight"] = rand(hidden, heads * head)
        tensors[f"{p}.input_layernorm.weight"] = norm(hidden, BF16)
        tensors[f"{p}.post_attention_layernorm.weight"] = norm(hidden, BF16)
        if layer < c["first_k_dense_replace"]:
            mlp(f"{p}.mlp", c["intermediate_size"])
            continue
        tensors[f"{p}.mlp.gate.weight"] = rand(experts, hidden)
        tensors[f"{p}.mlp.gate.e_score_correction_bias"] = rand(experts)
        mlp(f"{p}.mlp.shared_experts", c["moe_intermediate_size"] * c["n_shared_experts"])
        for expert in range(experts):
            mlp(f"{p}.mlp.experts.{expert}", c["moe_intermediate_size"])
    return tensors


CASES = {
    # published without code: llama.cpp alone is the reference
    # needs a llama.cpp from 2026-12-25 on
    "metis16": (METIS16, metis16_weights, None, "gpt-2"),
    "limite": (LIMITE, limite_weights, None, "qwen2"),
    "quark": (QUARK, quark_weights, None, "llama-bpe"),
    "minicpm5_moe": (MINICPM5_MOE, minicpm5_moe_weights, None, "minicpm5"),
    # its repository's code was not read: llama.cpp alone is the reference
    "domyn_edge": (DOMYN_EDGE, domyn_edge_weights, None, "qwen2"),
    "solar_open": (SOLAR_OPEN, solar_open_weights, transformers_model, "llama-bpe"),
    "pangu": (PANGU, pangu_weights, pangu_model, "llama-bpe"),
    "kormo": (KORMO, kormo_weights, list_cache_model, "llama-bpe"),
    "iquest_coder": (IQUEST, gated_llama_weights, iquest_model, "llama-bpe"),
    "plm": (PLM, plm_weights, plm_model, "qwen2"),
    "hrm_text": (HRM_TEXT, hrm_text_weights, transformers_model, "gpt-2"),
    "openelm": (OPENELM, openelm_weights, openelm_model, "llama-bpe"),
    "deci": (DECI, deci_weights, deci_model, "llama-bpe"),
    "nemotron": (NEMOTRON, nemotron_weights, transformers_model, "llama-bpe"),
    "dbrx": (DBRX, dbrx_weights, dbrx_model, "dbrx"),
    "arctic": (ARCTIC, arctic_weights, arctic_model, "llama-bpe"),
    "talkie": (TALKIE, talkie_weights, talkie_model, "talkie"),
    "chatglm": (CHATGLM, chatglm_weights, chatglm_model, "chatglm-bpe"),
    "chatglm4": (CHATGLM4, chatglm_weights, chatglm_model, "chatglm-bpe"),
    "maincoder": (MAINCODER, maincoder_weights, maincoder_model, "qwen2"),
    "grok": (GROK, grok_weights, grok_model, "llama-bpe"),
    "orion": (ORION, layer_normed_llama_weights, orion_model, "llama-bpe"),
    "xverse": (XVERSE, layer_normed_llama_weights, list_cache_model, "llama-bpe"),
    "stablelm": (STABLELM, layer_normed_llama_weights, transformers_model, "stablelm2"),
    "stablelm_12b": (STABLELM_12B, layer_normed_llama_weights, transformers_model, "stablelm2"),
    "falcon": (FALCON, falcon_weights, falcon_model, "falcon"),
    "falcon_40b": (FALCON_40B, falcon_weights, falcon_model, "falcon"),
    "falcon_11b": (FALCON_11B, falcon_weights, falcon_model, "falcon"),
    "falcon_rw": (FALCON_RW, falcon_weights, falcon_model, "gpt-2"),
    "starcoder": (STARCODER, bigcode_weights, transformers_model, "starcoder"),
    "codeshell": (CODESHELL, bigcode_weights, codeshell_model, "codeshell"),
    "bloom": (BLOOM, bloom_weights, transformers_model, "bloom"),
    "mpt": (MPT, mpt_weights, mpt_model, "mpt"),
    "mpt_learned": (MPT_LEARNED, mpt_weights, mpt_model, "mpt"),
    "refact": (REFACT, refact_weights, list_cache_model, "refact"),
    "baichuan": (BAICHUAN, baichuan_weights, list_cache_model, "llama-bpe"),
    "baichuan_13b": (BAICHUAN_13B, baichuan_weights, list_cache_model, "llama-bpe"),
    "lfm3": (LFM3, lfm3_weights, remote_model, "lfm2"),
    "lfm3_no_sandwich": (LFM3_NO_SANDWICH, lfm3_weights, remote_model, "lfm2"),
    "hy4": (HY4, hy4_weights, hy4_model, "hunyuan"),
    "maple": (MAPLE, maple_weights, maple_model, "qwen2"),
    "arcee": (ARCEE, llama_weights, transformers_model, "llama-bpe"),
    "jais2": (JAIS2, jais2_weights, transformers_model, "jais-2"),
    "jais": (JAIS, jais_weights, jais_model, "jais"),
    "plamo": (PLAMO, plamo_weights, remote_model, "llama-bpe"),
    "plamo2": (PLAMO2, plamo2_weights, plamo2_model, "llama-bpe"),
    "plamo3": (PLAMO3, plamo3_weights, remote_model, "llama-bpe"),
    "apertus": (APERTUS, apertus_weights, transformers_model, "tekken"),
    "nanbeige": (NANBEIGE, nanbeige_weights, legacy_cache_model, "llama-bpe"),
    "internlm2": (INTERNLM2, llama_cpp.internlm2_weights, legacy_cache_model, "llama-bpe"),
    "internlm3": (INTERNLM3, internlm3_weights, internlm3_model, "llama-bpe"),
    "minicpm": (MINICPM, minicpm_weights, minicpm_model, "llama-bpe"),
    "minicpm3": (MINICPM3, minicpm3_weights, minicpm_model, "llama-bpe"),
    "beam": (BEAM, beam_weights, beam_model, "qwen2"),
    "chameleon": (CHAMELEON, chameleon_weights, chameleon_model, "chameleon"),
    "chameleon_swin": (CHAMELEON_SWIN, chameleon_weights, chameleon_model, "chameleon"),
    "cohere": (COHERE, cohere_weights, transformers_model, "command-r"),
    "cohere_plus": (COHERE_PLUS, cohere_weights, transformers_model, "command-r"),
    "cohere2": (COHERE2, cohere_weights, transformers_model, "command-r"),
    "cohere2_moe": (COHERE2_MOE, cohere_weights, transformers_model, "cohere2moe"),
    "dots1": (DOTS1, dots1_weights, transformers_model, "qwen2"),
    "dots3": (DOTS3, lambda c: dots3_weights(c) | dots3_mtp_weights(c), dots3_model, "qwen2"),
    "afmoe": (AFMOE, afmoe_weights, transformers_model, "afmoe"),
    "kolibri": (KOLIBRI, kolibri_weights, kolibri_model, "llama-bpe"),
    "gpt2": (GPT2, gpt2_weights, transformers_model, "gpt-2"),
    "rugpt3xl": (RUGPT3XL, rugpt3xl_weights, rugpt3xl_model, "gpt-2"),
    "gpt_neox": (GPT_NEOX, gpt_neox_weights, transformers_model, "olmo"),
    "gpt_neox_sequential": (GPT_NEOX | {"use_parallel_residual": False}, gpt_neox_weights, transformers_model, "olmo"),
    "flint": (FLINT, flint_weights, flint_model, "flint"),
    "mellum": (MELLUM, mellum_weights, mellum_model, "mellum2"),
    "aion": (AION, aion_weights, remote_model, "gpt-4o"),
    "relic": (RELIC, aion_weights, remote_model, "gpt-2"),
    "laguna": (LAGUNA, laguna_weights, transformers_model, "laguna"),
    "laguna_m": (LAGUNA_M, laguna_weights, transformers_model, "laguna"),
    "k2_horizon": (K2_HORIZON, k2_horizon_weights, remote_model, "k2-horizon"),
    "k2_horizon_moe": (K2_HORIZON_MOE, k2_horizon_weights, remote_model, "k2-horizon"),
    "k2_horizon_mova": (K2_HORIZON_MOVA, k2_horizon_weights, remote_model, "k2-horizon"),
    "smallthinker": (SMALLTHINKER, smallthinker_weights, masks_model, "qwen2"),
    "smallthinker_4b": (SMALLTHINKER_4B, smallthinker_weights, masks_model, "qwen2"),
    "grove_moe": (GROVE_MOE, grove_moe_weights, masks_model, "qwen2"),
    "spark2_5": (SPARK, spark_weights, masks_model, "spark2_5"),
    "kolibri_fp8": (KOLIBRI_FP8, fp8_weights(kolibri_weights, "weight_scale_inv", torch.float32, r"lm_head|embed|mlp\.gate$"),
                    dequantized(kolibri_model), "llama-bpe"),
    "laguna_fp8": (LAGUNA_FP8, fp8_weights(laguna_fp8_weights, "weight_scale", BF16, r"lm_head|embed|self_attn|mlp\.gate$"),
                   dequantized(transformers_model), "laguna"),
    "spark2_5_fp8": (SPARK_FP8, fp8_weights(spark_weights, "weight_scale_inv", torch.float32, r"embedding|g_proj"),
                     dequantized(masks_model), "spark2_5"),
    "qwen3_moe_fp8": (QWEN3_MOE_FP8, scaled_fp8_weights(qwen3_moe_weights, True, r"lm_head|embed|mlp\.gate$"),
                      dequantized(transformers_model), "qwen2"),
    "qwen3_moe_modelopt_fp8": (QWEN3_MOE_MODELOPT_FP8, scaled_fp8_weights(
        qwen3_moe_weights, False, r"lm_head|embed|mlp\.gate$"), dequantized(transformers_model), "qwen2"),
    "hy3": (HY3, hy3_weights, hy3_model, "hunyuan"),
    "step3p5": (STEP3P5, step3p5_weights, step3p5_model, "deepseek-v3"),
    "ling": (LING, bailing_weights, bailing_model, "bailingmoe"),
    "ling2": (LING2, bailing_weights, bailing_model, "bailingmoe2"),
    "sarvam": (SARVAM, bailing_weights, bailing_model, "sarvam-moe"),
    "sarvam_mla": (SARVAM_MLA, sarvam_mla_weights, sarvam_mla_model, "sarvam-moe"),
    "ling3": (LING3, ling3_weights, ling3_model, "bailingmoe2"),
    "ling3_flash": (LING3_FLASH, ling3_weights, ling3_model, "bailingmoe2"),
    "ling3_fp8": (LING3_FP8, fp8_weights(ling3_weights, "weight_scale_inv", torch.float8_e8m0fnu, LING3_PLAIN),
                  dequantized(ling3_model), "bailingmoe2"),
    "mimo_v2_flash": (MIMO_V2_FLASH, mimo_weights, transformers_model, "qwen2"),
    "mimo_v2": (MIMO_V2, mimo_v2_weights, mimo_v2_model, "qwen2"),
    "mimo_v2_fp8": (MIMO_V2_FP8, mimo_v2_fp8_weights, mimo_dequantized, "qwen2"),
}
# llama.cpp has no truncate=false for YaRN's range
# and rotates the dots3 indexer's keys in halves; SGLang and transformers rotate them in pairs
# and gives SmallThinker a window of 4096 whatever the file says
# and rotates the first `rope_head_dim` of K2 Horizon's heads by a rotation of that width, where its own code turns the
# fastest pairs of a rotation of the whole head
# and gives Refact RMS norms, where its own code has LayerNorms without a bias
LLAMA_CPP_DIFFERS = {"grok", "falcon", "falcon_40b", "falcon_11b", "starcoder", "bloom",
                     "mpt", "refact", "gpt2", "rugpt3xl", "gpt_neox", "gpt_neox_sequential", "plamo3", "dots3",
                     "smallthinker", "k2_horizon_moe"}
# and reads GELU from a half-precision table, in its tanh form, which is not GPT-NeoX's or MPT's
# its converter leaves Hy4's heads out, and it loads dots3-note's but does not run them
LLAMA_CPP_DROPS_MTP = {"hy4", "dots3"}
RAW_CONFIG = {"gpt_neox", "gpt_neox_sequential", "dots3", "step3p5", "mimo_v2_flash"}
# whose seed is the first where no token's last chosen expert is this close to the next one: half-precision attention moves
# the router's logits by about a tenth of it, and the other expert's answer is another answer
CLEAR_ROUTES = {"solar_open", "dbrx", "arctic", "grok", "cohere2_moe", "dots3", "afmoe", "kolibri", "flint", "mellum", "laguna", "laguna_m", "k2_horizon_moe",
                "k2_horizon_mova", "smallthinker", "smallthinker_4b", "grove_moe", "kolibri_fp8", "laguna_fp8", "qwen3_moe_fp8",
                "qwen3_moe_modelopt_fp8",
                "hy3", "hy4", "step3p5", "ling", "ling2", "sarvam_mla", "ling3", "ling3_flash", "ling3_fp8",
                "mimo_v2_flash", "mimo_v2", "mimo_v2_fp8"}
ROUTER_MARGIN = 0.01
# the scales llama.cpp's converter keeps, with the weights as F8_E4M3, when no type is asked for
FP8_GGUF = {"qwen3_moe_fp8", "qwen3_moe_modelopt_fp8"}
# sixteen experts never leave as much between them, nor do softmaxed ones
LING_ROUTER_MARGIN = 0.001
# the same for the last token a sparse layer selects, over the range of the selected scores
SELECTION_MARGIN = 0.005
# about half of what the CUDA test allows FP8
BF16_LINEARS_MOVE = 0.08
# llama.cpp has neither PLaMo 2's window nor its local RoPE base, and stops on a graph this small
# and writes over the 8192 image tokens of the published Chameleon vocabulary, whatever the file's size
# and aborts on the q and k norms of an MPT model, which it reshapes out of the fused projection
# and has no ALiBi for Falcon, whose first models have it
# and refuses a CodeShell with a tied head, which is how it is published
# and reads Command R+'s q and k norms only where there are 64 layers or more
NO_GGUF = {"sarvam_mla", "falcon_rw"}
PYTHON_ONLY = NO_GGUF | {"plamo2", "chameleon", "chameleon_swin", "cohere_plus", "mpt_learned", "codeshell"}


def hy3_mtp_blocks(checkpoint, model):
    """The MTP layer as the last one of a deeper stack, and how to run it."""
    config = json.loads((checkpoint / "config.json").read_text())
    config |= {"num_hidden_layers": config["num_hidden_layers"] + config["num_nextn_predict_layers"]}
    with tempfile.TemporaryDirectory() as folder:
        deeper = Path(folder)
        shutil.copy(checkpoint / "model.safetensors", deeper)
        (deeper / "config.json").write_text(json.dumps(config))
        from transformers import HYV3ForCausalLM

        stack = HYV3ForCausalLM.from_pretrained(deeper, dtype=torch.float32, attn_implementation="eager").eval().model

    def run(layer, xs, positions, mask):
        rope = stack.rotary_emb(xs, position_ids=positions)
        return layer(xs, attention_mask=mask, position_ids=positions, position_embeddings=rope)

    return [stack.layers[-1]], run


def step3p5_mtp_blocks(checkpoint, model):
    from safetensors.torch import load_file

    config, kind = model.model.config, type(model.model.layers[0])
    first = config.num_hidden_layers
    weights = load_file(checkpoint / "model.safetensors")

    def block(layer):
        built = step3p5_built(lambda: kind(config, layer)).float().eval()
        built.load_state_dict({name: weights[f"model.layers.{layer}.{name}"] for name in built.state_dict()})
        return built

    run = lambda layer, xs, positions, mask: layer(xs, attention_mask=mask, position_ids=positions)
    return [block(first + i) for i in range(len(config.layer_types) - first)], run


def dots3_mtp_blocks(checkpoint, model):
    """The MTP layer as a sliding one of the stack, with a dense MLP."""
    config, kind = copy.deepcopy(model.model.config), type(model.model.layers[0])
    config.mlp_layer_types = ["dense"] * len(config.mlp_layer_types)
    block = kind(config, config.layer_types.index("sliding_attention")).float().eval()
    weights, prefix = load_file(checkpoint / "model.safetensors"), f"model.layers.{config.num_hidden_layers}"
    block.load_state_dict({name: weights[f"{prefix}.{name}"] for name in block.state_dict()})

    def run(layer, xs, positions, mask):
        rope = model.model.rotary_emb(xs, positions, "sliding_attention")
        return layer(xs, attention_mask=mask, position_ids=positions, position_embeddings=rope)

    return [block], run


def hy4_mtp_blocks(checkpoint, model):
    """The MTP layer as the last one of a deeper stack, run without its hyper-connections as vLLM does."""
    from safetensors.torch import load_file, save_file

    config = json.loads((checkpoint / "config.json").read_text())
    last = config["num_hidden_layers"]
    config |= {"num_hidden_layers": last + 1, "indexer_types": [*config["indexer_types"], "full"],
               "mlp_layer_types": [*config["mlp_layer_types"], "sparse"],
               "layer_types": [*config["layer_types"], config["layer_types"][-1]]}
    outside = tuple(f"{HY4_MTP}.{name}." for name in ["eh_proj", "enorm", "hnorm", "final_layernorm"])
    tensors = {name.replace(HY4_MTP, f"model.layers.{last}"): value
               for name, value in load_file(checkpoint / "model.safetensors").items() if not name.startswith(outside)}
    with tempfile.TemporaryDirectory() as folder:
        deeper = Path(folder)
        save_file(tensors, deeper / "model.safetensors", metadata={"format": "pt"})
        (deeper / "config.json").write_text(json.dumps(config))
        stack = hy4_model(deeper).model

    def run(layer, xs, positions, mask):
        rope = stack.rotary_emb(xs, position_ids=positions)
        attended, *_ = layer.self_attn(layer.input_layernorm(xs), position_embeddings=rope, attention_mask=mask)
        xs = xs + attended
        return xs + layer.mlp(layer.post_attention_layernorm(xs))

    return [stack.layers[-1]], run


def ling3_mtp_blocks(checkpoint, model):
    """The published MTP layer without its projection and norms, which `forward` runs as one with the block."""
    def run(layer, xs, positions, mask):
        rope = model.model.rotary_emb(xs, positions)
        attended, *_ = layer.attention(layer.input_layernorm(xs), position_embeddings=rope, attention_mask=mask)
        xs = xs + attended
        mixed = layer.mlp(layer.post_attention_layernorm(xs))
        return xs + (mixed[0] if isinstance(mixed, tuple) else mixed)

    return [model.model.layers[-1]], run


def mellum_mtp_blocks(checkpoint, model):
    """The MTP layer as the last one of a deeper stack."""
    config = json.loads((checkpoint / "config.json").read_text())
    last = config["num_hidden_layers"]
    config |= {"num_hidden_layers": last + 1, "layer_types": [*config["layer_types"], SLIDING],
               "mlp_layer_types": [*config["mlp_layer_types"], "sparse"]}
    tensors = {name.replace("mtp.layers.0", f"model.layers.{last}"): value
               for name, value in load_file(checkpoint / "model.safetensors").items()}
    with tempfile.TemporaryDirectory() as folder:
        deeper = Path(folder)
        save_file(tensors, deeper / "model.safetensors", metadata={"format": "pt"})
        (deeper / "config.json").write_text(json.dumps(config))
        stack = mellum_model(deeper).model

    def run(layer, xs, positions, mask):
        rope = stack.rotary_emb(xs, positions, SLIDING)
        return layer(xs, attention_mask=mask, position_ids=positions, position_embeddings=rope)

    return [stack.layers[-1]], run


def mimo_v2_mtp_blocks(checkpoint, model):
    """The MTP layers as the last ones of a deeper stack."""
    config = json.loads((checkpoint / "config.json").read_text())
    layers = config["num_hidden_layers"]
    config |= {"num_hidden_layers": layers + MIMO_MTP_LAYERS,
               "hybrid_layer_pattern": config["hybrid_layer_pattern"] + [1] * MIMO_MTP_LAYERS,
               "moe_layer_freq": config["moe_layer_freq"] + [0] * MIMO_MTP_LAYERS}
    outside = r"\.mtp\.layers\.\d+\.(eh_proj|enorm|hnorm|final_layernorm)\."
    tensors = {re.sub(r"mtp\.layers\.(\d+)", lambda m: f"layers.{layers + int(m[1])}", name)
               .replace("pre_mlp_layernorm", "post_attention_layernorm"): value
               for name, value in load_file(checkpoint / "model.safetensors").items() if not re.search(outside, name)}
    with tempfile.TemporaryDirectory() as folder:
        deeper = Path(folder)
        for file in checkpoint.glob("*.py"):
            shutil.copy(file, deeper)
        save_file(tensors, deeper / "model.safetensors", metadata={"format": "pt"})
        (deeper / "config.json").write_text(json.dumps(config))
        stack = mimo_v2_model(deeper).model

    def run(layer, xs, positions, mask):
        rope = stack.swa_rotary_emb(xs, positions)
        return layer(xs, attention_mask=mask, position_ids=positions, position_embeddings=rope)

    return list(stack.layers[layers:]), run


MIMO_V2_MTP = published_tiny_mtp.Heads(
    "final_layernorm", None, True, MIMO_V2["sliding_window"], False, MIMO_MTP_LAYERS, "model.mtp.layers.{1}")
MTP = {
    "mimo_v2": (mimo_v2_mtp_blocks, MIMO_V2_MTP),
    "mimo_v2_fp8": (lambda checkpoint, model: mimo_v2_mtp_blocks(plain_beside(checkpoint), model), MIMO_V2_MTP),
    "mellum": (mellum_mtp_blocks, published_tiny_mtp.Heads(
        "norm", None, False, MELLUM["sliding_window"], False, 2, "mtp", names=MELLUM_MTP_NAMES)),
    "hy4": (hy4_mtp_blocks, published_tiny_mtp.Heads("final_layernorm", None, False, None, True, 2, HY4_MTP)),
    "dots3": (dots3_mtp_blocks, published_tiny_mtp.Heads(
        "shared_head.norm", None, False, DOTS3["sliding_window_size"], True, 2, embeddings="model.mtp.embed_tokens")),
    "hy3": (hy3_mtp_blocks, published_tiny_mtp.Heads("final_layernorm", None, False, None, True, 2)),
    "ling3_flash": (ling3_mtp_blocks, published_tiny_mtp.Heads(
        "final_layernorm", None, False, None, False, 2, embeddings="model.word_embeddings", steps=3000,
        uneven_inputs=True)),
    "step3p5": (step3p5_mtp_blocks, published_tiny_mtp.Heads(
        "transformer.shared_head.norm", "transformer.shared_head.output", True, STEP3P5["sliding_window"], False, 3)),
}


def train_mtp(name, config, checkpoint, python_model, tensors):
    """Fits the checkpoint's MTP heads to one greedy answer and writes them; the prompt and the answer."""
    from safetensors.torch import save_file

    blocks, heads = MTP[name]
    model = python_model(checkpoint)
    ends = config["eos_token_id"]
    prompts = (torch.randint(len(SPECIALS), VOCAB - 5, (PROMPT_LEN,)).tolist() for _ in itertools.count())
    prompt, tokens = published_tiny_mtp.answer(
        lambda *args: greedy(*args, steps=published_tiny_mtp.ANSWER), model, prompts,
        set(ends if isinstance(ends, list) else [ends]), VOCAB - 5)
    layers, run = blocks(checkpoint, model)
    for layer in layers:
        layer.requires_grad_(False)
    norm_class = type(layers[0].input_layernorm)
    tensors |= published_tiny_mtp.fitted(
        heads, layers, config["num_hidden_layers"], model, tensors, prompt + tokens, len(prompt), run, norm_class)
    save_file(tensors, checkpoint / "model.safetensors", metadata={"format": "pt"})
    return {"prompt": prompt, "tokens": tokens, "drafts": heads.drafts}


def routes_are_clear(model, prompt, margin):
    topk, margins = torch.topk, []

    def record(scores, k, *args, **kwargs):
        # a router's are [tokens, experts]
        if scores.dim() == 2 and k < scores.shape[-1]:
            ranked = scores.float().sort(-1, descending=True).values
            margins.append((ranked[:, k - 1] - ranked[:, k]).min().item())
        return topk(scores, k, *args, **kwargs)

    torch.topk = record
    greedy(model, prompt)
    torch.topk = topk
    return min(margins) > margin


def selections_are_clear(model, prompt):
    code = sys.modules[type(model).__module__]
    select, margins = code.select_topk_indices, []

    def record(scores, budget, **kwargs):
        if scores.shape[-1] > budget:
            ranked = scores.sort(-1, descending=True).values
            first, last, next_one = ranked[..., 0], ranked[..., budget - 1], ranked[..., budget]
            some_left = next_one.isfinite()
            margins.extend(((last - next_one) / (first - next_one))[some_left].tolist())
        return select(scores, budget, **kwargs)

    code.select_topk_indices = record
    greedy(model, prompt)
    code.select_topk_indices = select
    return min(margins) > SELECTION_MARGIN


def hy4_selections_are_clear(model, prompt):
    budget, topk, margins = model.config.index_topk, torch.Tensor.topk, []

    def record(scores, k, *args, **kwargs):
        # the router's scores have two dims
        if scores.dim() == 3 and scores.shape[-1] > k == budget:
            ranked = scores.sort(-1, descending=True).values
            first, last, next_one = ranked[..., 0], ranked[..., budget - 1], ranked[..., budget]
            some_left = next_one > torch.finfo(scores.dtype).min / 2
            margins.extend(((last - next_one) / (first - next_one))[some_left].tolist())
        return topk(scores, k, *args, **kwargs)

    torch.Tensor.topk = record
    greedy(model, prompt)
    torch.Tensor.topk = topk
    return min(margins) > SELECTION_MARGIN


SELECTIONS_ARE_CLEAR = {"dots3": selections_are_clear, "hy4": hy4_selections_are_clear}


# the FP8 kernels read and write bf16, which a recurrent state carries on: whether the answer outlives that rounding
def bf16_linears_are_harmless(name, checkpoint, prompt):
    plain, rounded = (CASES[name][2](checkpoint) for _ in range(2))
    network = next(cell.cell_contents for cell in rounded.__closure__ if isinstance(cell.cell_contents, torch.nn.Module))
    scaled = {key.rpartition(".")[0] for key in load_file(checkpoint / "model.safetensors") if "weight_scale" in key}
    as_bf16 = lambda x: x.to(BF16).float()
    for module, layer in network.named_modules():
        if module in scaled:
            layer.register_forward_pre_hook(lambda _, inputs: (as_bf16(inputs[0]),))
            layer.register_forward_hook(lambda _, inputs, out: as_bf16(out))
    (_, logits), (_, moved) = greedy(plain, prompt), greedy(rounded, prompt)
    leads = [first - second for first, second in (sorted(row, reverse=True)[:2] for row in logits)]
    moved_by = llama_cpp.largest_difference(logits, moved)
    return min(leads[PROMPT_ROWS - 1 : -1]) > 2 * BF16_LINEARS_MOVE > 2 * moved_by


def choices_are_clear(name, model, prompt):
    selections = SELECTIONS_ARE_CLEAR.get(name, lambda *_: True)
    margin = LING_ROUTER_MARGIN if name.startswith(("dbrx", "arctic", "ling", "sarvam", "qwen3_moe", "mellum")) else ROUTER_MARGIN
    return routes_are_clear(model, prompt, margin) and selections(model, prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("llama_cpp", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--remote-code", type=Path, required=True)
    parser.add_argument("--only", choices=CASES)
    args = parser.parse_args()
    llama, libs = args.llama_cpp.resolve(), args.build.resolve() / "bin"
    FIXTURES.mkdir(parents=True, exist_ok=True)
    llama_cpp.write_tokenizer(FIXTURES)
    sys.path[:0] = [str(llama), str(llama / "gguf-py")]
    failed = False
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        program = llama_cpp.compile_logits(llama, libs, work / "logits")
        for name, (config, weights, python_model, pre) in CASES.items():
            if args.only not in (None, name):
                continue
            for seed in itertools.count(SEED + NEXT_SEED.get(name, 0)):
                torch.manual_seed(seed)
                tensors = {k: v.contiguous() for k, v in weights(config).items()}
                prompt = torch.randint(len(SPECIALS), VOCAB - 5, (PROMPT_LEN,)).tolist()
                (work / str(seed)).mkdir(exist_ok=True)
                checkpoint = llama_cpp.write_checkpoint(work / str(seed) / name, config, tensors)
                # empty for a model transformers has
                for file in (args.remote_code / name).glob("*.py"):
                    shutil.copy(file, checkpoint)
                if name == "ling3_fp8" and not bf16_linears_are_harmless(name, checkpoint, prompt):
                    continue
                if name not in CLEAR_ROUTES or choices_are_clear(name, python_model(checkpoint), prompt):
                    break
            if name.startswith("chameleon"):
                name_image_tokens(checkpoint)
            mtp = train_mtp(name, config, checkpoint, python_model, tensors) if name in MTP else None
            out = FIXTURES / name
            out.mkdir(exist_ok=True)
            for file in ["config.json", "model.safetensors"]:
                shutil.copy(checkpoint / file, out / file)
            if name == "dots3":
                text_only = {key: value for key, value in config.items() if key not in DOTS3_TOWERS}
                (out / "config.json").write_text(json.dumps(text_only))

            fp8 = "quantization_config" in config and name not in FP8_GGUF
            # stands for the same values as the case without FP8
            gguf = (work if fp8 else out) / "model.gguf"
            if name.startswith("plamo"):
                patch_plamo_converter()
            if name == "dots3":
                patch_dots3_converter()
            if name.startswith("mimo_v2"):
                patch_mimo_converter(0 if name == "mimo_v2_flash" else MIMO_MTP_LAYERS)
            if name in RAW_CONFIG:
                patch_config_loading()
            if name.startswith(("internlm", "minicpm", "baichuan", "orion", "arctic", "openelm", "deci", "pangu")):
                patch_sentencepiece_converters()
            if name.startswith("baichuan"):
                patch_baichuan_converter()
            # what tells its converter there is a tokenizer beside the weights
            if name == "grok":
                for beside in (checkpoint, out):
                    (beside / "chat_template.jinja").write_text("{{ messages[0].content }}")
            if name == "solar_open":
                tokenizer = (FIXTURES / "tokenizer.json").read_text()
                for token, named in SOLAR_OPEN_TOKENS.items():
                    tokenizer = tokenizer.replace(json.dumps(token), json.dumps(named))
                for beside in (checkpoint, out):
                    (beside / "tokenizer.json").write_text(tokenizer)
            # what the converter multiplies in (muP scales, the norms of Ling's logits) takes a weight past bf16's digits
            if name not in NO_GGUF:
                outtype = "f32" if name in ["jais", "ling", "limite", "metis16"] else "auto" if name in FP8_GGUF else "bf16"
                converted = with_config(checkpoint, CONVERTED_CONFIGS[name]) if name in CONVERTED_CONFIGS else checkpoint
                llama_cpp.convert(llama, converted, pre, gguf, outtype)
            tokens = logits = None
            source = "llama.cpp"
            if name not in PYTHON_ONLY:
                run = gguf
                if name.startswith("baichuan"):
                    run = work / "unit_rows.gguf"
                    llama_cpp.convert(llama, with_unit_rows(checkpoint), pre, run, "f32")
                wide = llama_cpp.retype(run, work / f"{name}.f32.gguf", llama_cpp.ROUNDED_TYPES, "F32")
                _, tokens, logits = llama_cpp.run(program, wide, prompt)
            if python_model:
                python_tokens, python_logits = greedy(python_model(checkpoint), prompt)
                if logits:
                    worst = llama_cpp.largest_difference(python_logits, logits)
                    agrees = python_tokens == tokens and worst < LLAMA_CPP_TOLERANCE
                    print(f"{name}: llama.cpp is within {worst:.3g} of Python, same tokens {python_tokens == tokens}")
                    failed |= not agrees and name not in LLAMA_CPP_DIFFERS
                source, tokens, logits = "python", python_tokens, python_logits
            golden = {}
            if mtp and name in LLAMA_CPP_DROPS_MTP:
                golden["mtp"] = mtp
            elif mtp:
                answer, made, taken = published_tiny_mtp.llama_cpp_acceptance(
                    libs / "llama-server", wide, mtp["prompt"], mtp["tokens"], mtp["drafts"])
                print(f"{name}: llama.cpp's server took {taken} of {made} MTP drafts, same tokens {answer == mtp['tokens']}")
                failed |= answer != mtp["tokens"] or taken < made or not made
                golden["mtp"] = mtp
            # the row after the last token has nothing to check it
            shown = [[round(x, SHOWN_DIGITS) for x in row] for row in logits[:-1]]
            (out / "logits.json").write_text(json.dumps(
                {"source": source, "prompt": prompt, "tokens": tokens, "logits": shown} | golden) + "\n")
            sizes = {file.name: file.stat().st_size for file in sorted(out.iterdir())}
            print(f"{name}: {sizes}, generated {tokens}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
