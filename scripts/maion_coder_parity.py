#!/usr/bin/env python3
"""Parity check of MAI-Code (llama.cpp's `maion-coder`) against llama.cpp, on tiny random GGUFs.

The model is published as a GGUF alone, with no Python code, so this writes its own: the published header's keys and
tensor names over random weights. llama.cpp scores a prompt and the greedy steps after it on the CPU, a short PyTorch
forward pass written from the same description has to agree with it, and our library then scores the same file. The
prompts are longer than the sliding window, and shorter than it with an answer that outgrows it.

--write regenerates the fixture of tests/integration/published_tiny.rs instead: the smallest of these models as a GGUF
and as safetensors under our loader's names, with llama.cpp's logits.

Not part of local_ci.sh: it needs a built llama.cpp, torch, and our library from `cargo build -p inference-ffi` (add
`--features cuda` for --device cuda:0), found through the checkout's bindings.

usage: PYTHONPATH=bindings/python scripts/maion_coder_parity.py <llama.cpp checkout> <its build dir>
           [--device cpu|cuda:0] [--seeds N] [--write]
"""

import argparse
import itertools
import json
import math
import os
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import llama_cpp_tiny_reference as llama_cpp
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ARCH = "maion-coder"
FIXTURE = llama_cpp.ROOT / "crates/inference/tests/fixtures/published_tiny/maion_coder"
SEED = 20261229
STD = 0.3
PRE_TOKENIZER = "gpt-4o"
# llama.cpp's F32 against PyTorch's
REFERENCE_TOLERANCE = 5e-5
# the CPU's exact path is all f32 (1.8e-5 measured); CUDA's attention is in half precision (2.0e-2)
TOLERANCE = {"cpu": 5e-5, "cuda:0": 3e-2}
# f32 moves a router's score by 3e-6 at most; CUDA by 1.2e-3 at the median and 1.9e-3 at worst, so a seed that fails
# there may have taken another expert, and is run on the CPU as well
ROUTER_MARGIN = {"cpu": 2e-5, "cuda:0": 1e-3}
MAX_SEEDS = 100
TORCH_THREADS = 4
MOE_STEP = 2
SLIDING = "sliding_attention"
SMALL = {
    "architectures": ["MaionCoderForCausalLM"],
    "model_type": "maion_coder",
    "vocab_size": llama_cpp.VOCAB,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "hidden_size": 64,
    "intermediate_size": 48,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "sliding_window": 8,
    "num_experts": 6,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 24,
    "moe_latent_size": 32,
    "moe_layer_step": MOE_STEP,
}
# the shape's other half: heads wider than the hidden states together, other counts of experts, a full layer that is
# dense; every token of every routed layer may be a near tie, so few of both
WIDE = SMALL | {
    "hidden_size": 96,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 6,
    "head_dim": 32,
    "sliding_window": 4,
    "num_experts": 12,
    "num_experts_per_tok": 3,
    "moe_intermediate_size": 64,
    "moe_latent_size": 48,
}
# a shape, how often a layer attends in full, and prompt and answer lengths: a prompt past the window, and one inside it
# with an answer that is not
SHAPES = {
    "small": (SMALL, 6, [(24, 6), (5, 12)]),
    "wide": (WIDE, 3, [(10, 5), (3, 10)]),
}
ROLES = {
    "attn_norm": "input_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "post_attention_norm": "post_attention_layernorm",
    "ffn_norm": "pre_feedforward_layernorm",
    "post_ffw_norm": "post_feedforward_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate_inp": "mlp.gate",
    "ffn_latent_down": "mlp.latent_down_proj",
    "ffn_latent_up": "mlp.latent_up_proj",
    "ffn_gate_exps": "mlp.experts.gate_proj",
    "ffn_up_exps": "mlp.experts.up_proj",
    "ffn_down_exps": "mlp.experts.down_proj",
}


def routes(layer):
    return (layer + 1) % MOE_STEP == 0


def with_layer_types(config, full_every):
    layers = range(1, config["num_hidden_layers"] + 1)
    return config | {
        "layer_types": [
            SLIDING if layer % full_every else "full_attention" for layer in layers
        ]
    }


def random_weights(c):
    """The tensors under their GGUF names, in PyTorch's order of dimensions."""
    hidden, latent, experts = c["hidden_size"], c["moe_latent_size"], c["num_experts"]
    q, kv = (
        c[heads] * c["head_dim"]
        for heads in ("num_attention_heads", "num_key_value_heads")
    )

    def rand(*shape):
        return llama_cpp.rand(*shape, std=STD)

    t = {
        "token_embd": rand(c["vocab_size"], hidden),
        "output": rand(c["vocab_size"], hidden),
        "output_norm": llama_cpp.norm(hidden),
    }
    for layer in range(c["num_hidden_layers"]):
        shapes = {
            "attn_q": (q, hidden),
            "attn_k": (kv, hidden),
            "attn_v": (kv, hidden),
            "attn_output": (hidden, q),
        }
        if routes(layer):
            ff = c["moe_intermediate_size"]
            shapes |= {
                "ffn_gate_inp": (experts, hidden),
                "ffn_latent_down": (latent, hidden),
                "ffn_latent_up": (hidden, latent),
                "ffn_gate_exps": (experts, ff, latent),
                "ffn_up_exps": (experts, ff, latent),
                "ffn_down_exps": (experts, latent, ff),
            }
        else:
            ff = c["intermediate_size"]
            shapes |= {
                "ffn_gate": (ff, hidden),
                "ffn_up": (ff, hidden),
                "ffn_down": (hidden, ff),
            }
        norms = dict.fromkeys(
            ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"], hidden
        )
        norms |= dict.fromkeys(["attn_q_norm", "attn_k_norm"], c["head_dim"])
        t |= {f"blk.{layer}.{role}": rand(*shape) for role, shape in shapes.items()}
        t |= {
            f"blk.{layer}.{role}": llama_cpp.norm(size) for role, size in norms.items()
        }
    return t


def write_tokenizer(w, c):
    import gguf

    specials = len(llama_cpp.SPECIALS)
    tokens = [
        *llama_cpp.SPECIALS,
        *llama_cpp.byte_symbols(),
        *("".join(pair) for pair in llama_cpp.MERGES),
    ]
    tokens += [f"<|reserved_{i}|>" for i in range(len(tokens), c["vocab_size"])]
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(PRE_TOKENIZER)
    w.add_token_list(tokens)
    w.add_token_types(
        [
            gguf.TokenType.CONTROL
            if i < specials or token.startswith("<|reserved")
            else gguf.TokenType.NORMAL
            for i, token in enumerate(tokens)
        ]
    )
    w.add_token_merges([" ".join(pair) for pair in llama_cpp.MERGES])
    w.add_bos_token_id(c["bos_token_id"])
    w.add_eos_token_id(c["eos_token_id"])
    w.add_pad_token_id(c["pad_token_id"])


def write_gguf(path, c, weights, dtype=None):
    import gguf

    w = gguf.GGUFWriter(path, ARCH)
    layers = range(c["num_hidden_layers"])
    for key, value in {
        "block_count": len(layers),
        "context_length": c["max_position_embeddings"],
        "embedding_length": c["hidden_size"],
        "feed_forward_length": c["intermediate_size"],
        "attention.head_count": c["num_attention_heads"],
        "attention.head_count_kv": c["num_key_value_heads"],
        "attention.key_length": c["head_dim"],
        "attention.value_length": c["head_dim"],
        "rope.dimension_count": c["head_dim"],
        "attention.sliding_window": c["sliding_window"],
        "expert_count": c["num_experts"],
        "expert_used_count": c["num_experts_per_tok"],
        "expert_feed_forward_length": c["moe_intermediate_size"],
        "interleave_moe_layer_step": c["moe_layer_step"],
        "moe_latent_size": c["moe_latent_size"],
    }.items():
        w.add_uint32(f"{ARCH}.{key}", value)
    w.add_float32(f"{ARCH}.rope.freq_base", c["rope_theta"])
    w.add_float32(f"{ARCH}.attention.layer_norm_rms_epsilon", c["rms_norm_eps"])
    w.add_array(
        f"{ARCH}.attention.sliding_window_pattern",
        [kind == SLIDING for kind in c["layer_types"]],
    )
    write_tokenizer(w, c)
    for name, tensor in weights.items():
        stored = dtype or ("BF16" if tensor.dtype == torch.bfloat16 else "F32")
        kind = gguf.GGMLQuantizationType[stored]
        w.add_tensor(
            f"{name}.weight",
            gguf.quants.quantize(tensor.float().numpy(), kind),
            raw_dtype=kind,
        )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def checkpoint_names(weights):
    named = {
        "token_embd": "model.embed_tokens",
        "output": "lm_head",
        "output_norm": "model.norm",
    }
    for name in weights:
        if name.startswith("blk."):
            _, layer, role = name.split(".")
            named[name] = f"model.layers.{layer}.{ROLES[role]}"
    return {
        f"{named[name]}.weight": tensor.contiguous() for name, tensor in weights.items()
    }


def rms_norm(x, weight, eps):
    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt() * weight


def rotate(x, theta):
    """[heads, tokens, head_dim], each head's halves the two parts of its pairs."""
    half = x.shape[-1] // 2
    angles = torch.outer(
        torch.arange(x.shape[1]).double(),
        theta ** (-torch.arange(half).double() / half),
    )
    cos, sin = angles.cos().float(), angles.sin().float()
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


def python_logits(c, weights, ids):
    """Every token's logits, and the smallest gap between a token's last chosen expert and the next."""
    w = {name: tensor.float() for name, tensor in weights.items()}
    eps, tokens, margin = c["rms_norm_eps"], len(ids), math.inf
    x = w["token_embd"][ids]
    ages = torch.arange(tokens)[:, None] - torch.arange(tokens)[None]
    for layer in range(c["num_hidden_layers"]):
        p = {
            role.rsplit(".", 1)[1]: t
            for role, t in w.items()
            if role.startswith(f"blk.{layer}.")
        }
        h = rms_norm(x, p["attn_norm"], eps)
        q, k, v = (
            (h @ p[f"attn_{which}"].T).view(tokens, -1, c["head_dim"]).transpose(0, 1)
            for which in ("q", "k", "v")
        )
        q, k = rms_norm(q, p["attn_q_norm"], eps), rms_norm(k, p["attn_k_norm"], eps)
        seen = ages >= 0
        if c["layer_types"][layer] == SLIDING:
            q, k = rotate(q, c["rope_theta"]), rotate(k, c["rope_theta"])
            seen &= ages < c["sliding_window"]
        k, v = (t.repeat_interleave(q.shape[0] // t.shape[0], 0) for t in (k, v))
        scores = (q @ k.transpose(1, 2) / math.sqrt(c["head_dim"])).masked_fill(
            ~seen, -math.inf
        )
        h = (scores.softmax(-1) @ v).transpose(0, 1).reshape(tokens, -1) @ p[
            "attn_output"
        ].T
        x = x + rms_norm(h, p["post_attention_norm"], eps)
        h = rms_norm(x, p["ffn_norm"], eps)
        if routes(layer):
            scores = (h @ p["ffn_gate_inp"].T).softmax(-1)
            ranked = scores.sort(-1, descending=True)
            chosen = c["num_experts_per_tok"]
            margin = min(
                margin,
                (ranked.values[:, chosen - 1] - ranked.values[:, chosen]).min().item(),
            )
            share, picks = ranked.values[:, :chosen], ranked.indices[:, :chosen]
            share = share / share.sum(-1, keepdim=True)
            latent = h @ p["ffn_latent_down"].T
            gate, up = (
                torch.einsum("tkfl,tl->tkf", p[name][picks], latent)
                for name in ("ffn_gate_exps", "ffn_up_exps")
            )
            out = torch.einsum(
                "tklf,tkf->tkl", p["ffn_down_exps"][picks], F.silu(gate) * up
            )
            h = (share[..., None] * out).sum(1) @ p["ffn_latent_up"].T
        else:
            h = (F.silu(h @ p["ffn_gate"].T) * (h @ p["ffn_up"].T)) @ p["ffn_down"].T
        x = x + rms_norm(h, p["post_ffw_norm"], eps)
    return rms_norm(x, w["output_norm"], eps) @ w["output"].T, margin


def reference(program, config, prompt_len, steps, work, clear):
    """The first seed's model whose routes are all `clear` apart, with llama.cpp's logits for it."""
    llama_cpp.DECODE_STEPS = steps
    best = 0.0
    for rejected in range(MAX_SEEDS):
        seed = config["seed"] + rejected
        torch.manual_seed(seed)
        weights = random_weights(config)
        prompt = torch.randint(
            len(llama_cpp.SPECIALS), config["vocab_size"] - 5, (prompt_len,)
        ).tolist()
        # most seeds end here, before llama.cpp starts
        margin = python_logits(config, weights, prompt)[1]
        if margin < clear:
            best = max(best, margin)
            continue
        # llama.cpp rounds the activations a BF16 weight multiplies
        wide = write_gguf(work / "wide.gguf", config, weights, "F32")
        first_row, tokens, logits = llama_cpp.run(program, wide, prompt)
        python, margin = python_logits(config, weights, prompt + tokens)
        best = max(best, margin)
        if margin < clear:
            continue
        apart = llama_cpp.largest_difference(logits, python[first_row:].tolist())
        if apart > REFERENCE_TOLERANCE:
            sys.exit(f"llama.cpp and PyTorch differ by {apart:.3g}")
        print(
            f"seed {seed}, {rejected} rejected before it: llama.cpp within {apart:.2g} of PyTorch, "
            f"router margin {margin:.2g}",
            flush=True,
        )
        return seed, margin, weights, prompt, tokens, first_row, logits
    sys.exit(
        f"no clear routes in {MAX_SEEDS} seeds: the best margin is {best:.2g} of {clear}"
    )


def log_softmax(row):
    return torch.tensor(row, dtype=torch.float64).log_softmax(-1)


def ours(gguf_file, device, paged, prompt, steps):
    import inference_rs as ir

    spec = {
        "model": {
            "GGUF": {
                "quantized_model_id": str(gguf_file.parent),
                "quantized_filename": gguf_file.name,
                "dtype": "f32",
            }
        },
        "runtime": {"device": device, "paged_attn": paged},
    }
    request = {
        "model": "default",
        "prompt": prompt,
        "max_tokens": steps,
        "temperature": 0.0,
        "ignore_eos": True,
        "logprobs": llama_cpp.VOCAB,
    }
    with ir.JsonEngine(json.dumps(spec)) as engine:
        scores, logits = engine.prompt_logits(
            json.dumps({"prompt": prompt, "output": "logits"})
        )
        choice = json.loads(engine.completion(json.dumps(request)))["choices"][0]
    vocab = json.loads(scores)["vocab_size"]
    rows = [list(logits[i * vocab : (i + 1) * vocab]) for i in range(len(prompt))]
    decoded = []
    for step in choice["logprobs"]["content"]:
        row = [math.nan] * vocab
        for entry in step["top_logprobs"]:
            row[entry["token_id"]] = entry["logprob"]
        decoded.append((step["top_logprobs"][0]["token_id"], row))
    return rows, decoded


def compare(label, answer, expected):
    (rows, decoded), (prompt, tokens, first_row, logits) = answer, expected
    prompt_rows = len(prompt) - first_row
    prefill = llama_cpp.largest_difference(rows[first_row:], logits[:prompt_rows])
    wanted = logits[prompt_rows - 1 : -1]
    decode = max(
        (torch.tensor(row, dtype=torch.float64) - log_softmax(want))
        .abs()
        .nan_to_num(math.inf)
        .max()
        .item()
        for (_, row), want in zip(decoded, wanted, strict=True)
    )
    same = [token for token, _ in decoded] == tokens
    print(
        f"{label}: largest difference {prefill:.2g} over the prompt, {decode:.2g} decoding, same tokens {same}",
        flush=True,
    )
    return prefill, decode, same


def write_fixture(program, work):
    config = with_layer_types(*SHAPES["small"][:2]) | {"seed": SEED}
    _, _, weights, prompt, tokens, _, logits = reference(
        program, config, 24, llama_cpp.DECODE_STEPS, work, max(ROUTER_MARGIN.values())
    )
    config.pop("seed")
    FIXTURE.mkdir(parents=True, exist_ok=True)
    write_gguf(FIXTURE / "model.gguf", config, weights)
    save_file(
        checkpoint_names(weights),
        FIXTURE / "model.safetensors",
        metadata={"format": "pt"},
    )
    (FIXTURE / "config.json").write_text(json.dumps(config))
    # the row after the last token has nothing to check it
    shown = [[round(x, llama_cpp.SHOWN_DIGITS) for x in row] for row in logits[:-1]]
    golden = {
        "source": "llama.cpp",
        "prompt": prompt,
        "tokens": tokens,
        "logits": shown,
    }
    (FIXTURE / "logits.json").write_text(json.dumps(golden) + "\n")
    print(
        {file.name: file.stat().st_size for file in sorted(FIXTURE.iterdir())}, tokens
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("llama_cpp", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--device", default="cpu", choices=TOLERANCE)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    llama, libs = args.llama_cpp.resolve(), args.build.resolve() / "bin"
    sys.path[:0] = [str(llama / "gguf-py")]
    os.environ["INFERENCE_CPU_EXACT"] = "1"
    torch.set_num_threads(TORCH_THREADS)
    failed = False
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        program = llama_cpp.compile_logits(llama, libs, work / "logits")
        if args.write:
            return write_fixture(program, work)
        seed = SEED
        for (shape, (base, full_every, lengths)), _ in itertools.product(
            SHAPES.items(), range(args.seeds)
        ):
            for prompt_len, steps in lengths:
                config = with_layer_types(base, full_every) | {"seed": seed}
                seed, margin, weights, *expected = reference(
                    program, config, prompt_len, steps, work, ROUTER_MARGIN[args.device]
                )
                seed += 1
                model = work / f"{seed}"
                model.mkdir()
                file = write_gguf(model / "model.gguf", config, weights)
                for paged in (False, True):
                    answer = ours(file, args.device, paged, expected[0], steps)
                    label = (
                        f"{shape}, {prompt_len} tokens and {steps} more, paged={paged}"
                    )
                    prefill, decode, same = compare(label, answer, expected)
                    if same and max(prefill, decode) <= TOLERANCE[args.device]:
                        continue
                    failed = True
                    print(f"FAILED: seed {seed - 1}, router margin {margin:.2g}")
                    if args.device != "cpu":
                        # right here and thin there is likely a flipped route, wrong here is the model
                        compare(
                            "  the same model on the CPU",
                            ours(file, "cpu", paged, expected[0], steps),
                            expected,
                        )
    sys.exit(failed)


if __name__ == "__main__":
    main()
