#!/usr/bin/env python3
"""Regenerates the committed goldens of tests/integration/llama_cpp_gguf_tiny.rs, and checks our converter against them.

For each architecture this writes a tiny random checkpoint with the published config fields, tensor names and dtypes,
converts it with llama.cpp's own convert_hf_to_gguf.py, and records llama.cpp's CPU logits for a prompt and the greedy
steps after it. The GGUF and the logits go to crates/inference/tests/fixtures/llama_cpp_goldens. The GGUF holds the
weights in the published types, but the logits come from the same values widened to F32: llama.cpp
rounds the activations a BF16 weight multiplies to BF16 and those an MXFP4 weight multiplies to int8, which is enough to
change which tokens the sparse attention keeps. DeepSeek V4's experts are stored as BF16 in a second file, for the
backends whose MXFP4 kernels round the same way.

With --cli it also converts each checkpoint with `inference quantize gguf`, has llama.cpp run that file, and reports the
tensor names either file lacks and the largest logit difference.

llama.cpp knows a pre-tokenizer by a hash of what a real tokenizer produces, so the tiny tokenizer's name is given to
the converter here. Its V3.2 class also asserts a tokenizer field that transformers 5 drops on loading, so that assert
is skipped. Its checkout is only read.

usage: llama_cpp_tiny_reference.py <llama.cpp checkout> <its build dir> [--cli target/debug/inference] [--only NAME]
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
GOLDENS = ROOT / "crates/inference/tests/fixtures/llama_cpp_goldens"
SEED = 20261223
STD = 0.15
DECODE_STEPS = 6
SHOWN_DIGITS = 6
# rows of the prompt recorded before the decode steps
PROMPT_ROWS = 8
# the types llama.cpp's kernels round activations for
ROUNDED_TYPES = {"BF16", "MXFP4"}

HIDDEN = 32
MOE_FF = 16
SPECIALS = ["<|begin|>", "<|end|>", "<|pad|>", "[gMASK]", "<|user|>", "<|endoftext|>", "<|observation|>"]
MERGES = [("h", "e"), ("l", "l"), ("he", "ll"), ("1", "2")]
VOCAB = 272


def byte_symbols():
    """GPT-2's printable stand-in for each byte."""
    printable = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    symbols, extra = {}, 0
    for b in range(256):
        if b in printable:
            symbols[b] = chr(b)
        else:
            symbols[b] = chr(0x100 + extra)
            extra += 1
    return [symbols[b] for b in range(256)]


def write_tokenizer(out):
    vocab = {token: i for i, token in enumerate(SPECIALS)}
    for token in [*byte_symbols(), *("".join(pair) for pair in MERGES)]:
        vocab[token] = len(vocab)
    added = [
        {"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
         "special": True}
        for i, t in enumerate(SPECIALS)
    ]
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    tokenizer = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": None,
        "pre_tokenizer": byte_level, "post_processor": None, "decoder": byte_level,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": [" ".join(pair) for pair in MERGES]},
    }
    (out / "tokenizer.json").write_text(json.dumps(tokenizer))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": SPECIALS[0], "eos_token": SPECIALS[1],
        "pad_token": SPECIALS[2], "add_bos_token": True, "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
    }))


def rand(*shape, std=STD):
    return (torch.randn(*shape) * std).to(torch.bfloat16)


def norm(size, dtype=torch.float32):
    return (1 + 0.1 * torch.randn(size)).to(dtype)


# llama.cpp rotates the indexer's keys by a Hadamard matrix of 64 or more, so its head size is a multiple of that.
# With fewer heads the ReLU zeroes the scores of whole tokens, and which of the tied ones is kept is arbitrary.
MLA = {
    "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 0, "eos_token_id": 1, "ep_size": 1,
    "first_k_dense_replace": 1, "hidden_act": "silu", "hidden_size": HIDDEN, "index_head_dim": 64, "index_n_heads": 8,
    "index_topk": 6, "initializer_range": 0.02, "intermediate_size": 48, "kv_lora_rank": 16,
    "max_position_embeddings": 512, "moe_intermediate_size": MOE_FF, "moe_layer_freq": 1, "n_routed_experts": 6,
    "n_shared_experts": 1, "norm_topk_prob": True, "num_attention_heads": 4, "num_experts_per_tok": 2,
    "num_hidden_layers": 2, "num_key_value_heads": 4, "num_nextn_predict_layers": 1, "q_lora_rank": 16,
    "qk_nope_head_dim": 8, "qk_rope_head_dim": 8, "routed_scaling_factor": 2.5, "scoring_func": "sigmoid",
    "tie_word_embeddings": False, "topk_method": "noaux_tc", "use_cache": True, "v_head_dim": 8, "vocab_size": VOCAB,
}
DEEPSEEK_V32 = MLA | {
    "architectures": ["DeepseekV32ForCausalLM"], "model_type": "deepseek_v32", "n_group": 2, "topk_group": 1,
    "rms_norm_eps": 1e-06, "rope_theta": 10000,
    "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 40, "mscale": 1.0, "mscale_all_dim": 1.0,
                     "original_max_position_embeddings": 64, "type": "yarn"},
}
# GLM-5.2's fields: 5 and 5.1 have no `indexer_types`
GLM_MOE_DSA = MLA | {
    "architectures": ["GlmMoeDsaForCausalLM"], "model_type": "glm_moe_dsa", "n_group": 1, "topk_group": 1,
    "num_hidden_layers": 3,
    "head_dim": 8, "qk_head_dim": 16, "indexer_rope_interleave": True, "rope_interleave": True, "rms_norm_eps": 1e-05,
    "indexer_types": ["full", "full", "shared"], "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
}


def mla_weights(config, separate_mtp_head):
    c = config
    heads, layers = c["num_attention_heads"], c["num_hidden_layers"]
    tensors = {
        "model.embed_tokens.weight": rand(VOCAB, HIDDEN), "model.norm.weight": norm(HIDDEN),
        "lm_head.weight": rand(VOCAB, HIDDEN),
    }
    for layer in range(layers + c["num_nextn_predict_layers"]):
        p, mtp = f"model.layers.{layer}", layer >= layers
        a, m = f"{p}.self_attn", f"{p}.mlp"
        qk = c["qk_nope_head_dim"] + c["qk_rope_head_dim"]
        tensors |= {
            f"{p}.input_layernorm.weight": norm(HIDDEN), f"{p}.post_attention_layernorm.weight": norm(HIDDEN),
            f"{a}.q_a_proj.weight": rand(c["q_lora_rank"], HIDDEN), f"{a}.q_a_layernorm.weight": norm(c["q_lora_rank"]),
            f"{a}.q_b_proj.weight": rand(heads * qk, c["q_lora_rank"]),
            f"{a}.kv_a_proj_with_mqa.weight": rand(c["kv_lora_rank"] + c["qk_rope_head_dim"], HIDDEN),
            f"{a}.kv_a_layernorm.weight": norm(c["kv_lora_rank"]),
            f"{a}.kv_b_proj.weight": rand(heads * (c["qk_nope_head_dim"] + c["v_head_dim"]), c["kv_lora_rank"]),
            f"{a}.o_proj.weight": rand(HIDDEN, heads * c["v_head_dim"]),
        }
        if mtp or c.get("indexer_types", ["full"] * layers)[layer] == "full":
            tensors |= {
                f"{a}.indexer.wq_b.weight": rand(c["index_n_heads"] * c["index_head_dim"], c["q_lora_rank"]),
                f"{a}.indexer.wk.weight": rand(c["index_head_dim"], HIDDEN),
                f"{a}.indexer.k_norm.weight": norm(c["index_head_dim"]),
                f"{a}.indexer.k_norm.bias": 0.1 * torch.randn(c["index_head_dim"]),
                f"{a}.indexer.weights_proj.weight": rand(c["index_n_heads"], HIDDEN),
            }
        ff = {f"{m}.": c["intermediate_size"]}
        if layer >= c["first_k_dense_replace"]:
            ff = {f"{m}.experts.{e}.": MOE_FF for e in range(c["n_routed_experts"])}
            ff |= {f"{m}.shared_experts.": MOE_FF}
            tensors |= {
                f"{m}.gate.weight": rand(c["n_routed_experts"], HIDDEN),
                f"{m}.gate.e_score_correction_bias": 0.2 * torch.randn(c["n_routed_experts"]),
            }
        for prefix, width in ff.items():
            tensors |= {
                f"{prefix}gate_proj.weight": rand(width, HIDDEN), f"{prefix}up_proj.weight": rand(width, HIDDEN),
                f"{prefix}down_proj.weight": rand(HIDDEN, width),
            }
        if mtp:
            tensors |= {
                f"{p}.eh_proj.weight": rand(HIDDEN, 2 * HIDDEN), f"{p}.enorm.weight": norm(HIDDEN),
                f"{p}.hnorm.weight": norm(HIDDEN), f"{p}.shared_head.norm.weight": norm(HIDDEN),
            }
            if separate_mtp_head:
                tensors |= {
                    f"{p}.embed_tokens.weight": rand(VOCAB, HIDDEN), f"{p}.shared_head.head.weight": rand(VOCAB, HIDDEN)
                }
    return tensors


# MXFP4 blocks span 32 columns, so the experts are at least that wide
MXFP4_GROUP = 32
DEEPSEEK_V4 = {
    "architectures": ["DeepseekV4ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 0,
    "eos_token_id": 1, "expert_dtype": "fp4", "hc_eps": 1e-06, "hc_mult": 4, "hc_sinkhorn_iters": 20, "head_dim": 16,
    "hidden_act": "silu", "hidden_size": HIDDEN, "index_head_dim": 64, "index_n_heads": 8, "index_topk": 4,
    "initializer_range": 0.02, "max_position_embeddings": 512, "model_type": "deepseek_v4",
    "moe_intermediate_size": MXFP4_GROUP, "n_routed_experts": 6, "n_shared_experts": 1, "norm_topk_prob": True,
    "num_attention_heads": 4, "num_experts_per_tok": 2, "num_hidden_layers": 3, "num_hash_layers": 1,
    "num_key_value_heads": 1, "num_nextn_predict_layers": 1, "o_groups": 2, "o_lora_rank": 16, "q_lora_rank": 16,
    "qk_rope_head_dim": 8, "rms_norm_eps": 1e-06,
    "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 16, "original_max_position_embeddings": 64,
                     "type": "yarn"},
    "rope_theta": 10000, "routed_scaling_factor": 1.5, "scoring_func": "sqrtsoftplus", "sliding_window": 8,
    "swiglu_limit": 10.0, "tie_word_embeddings": False, "topk_method": "noaux_tc", "use_cache": True,
    "vocab_size": VOCAB, "compress_rope_theta": 160000, "compress_ratios": [0, 4, 128, 0],
}
# 2^-4 as an E8M0 exponent: the group values reach 7.5 before the scale
MXFP4_EXPONENT = 127 - 4


def deepseek_v4_weights(c):
    heads, head_dim, hc = c["num_attention_heads"], c["head_dim"], c["hc_mult"]
    tensors = {
        "embed.weight": rand(VOCAB, HIDDEN), "norm.weight": norm(HIDDEN, torch.bfloat16),
        "head.weight": rand(VOCAB, HIDDEN), "hc_head_fn": STD * torch.randn(hc, hc * HIDDEN),
        "hc_head_base": 0.2 * torch.randn(hc), "hc_head_scale": 0.5 + 0.2 * torch.randn(1),
    }
    for layer in range(c["num_hidden_layers"]):
        p, ratio = f"layers.{layer}", c["compress_ratios"][layer]
        a = f"{p}.attn"
        tensors |= {
            f"{p}.attn_norm.weight": norm(HIDDEN, torch.bfloat16), f"{p}.ffn_norm.weight": norm(HIDDEN, torch.bfloat16),
            f"{a}.attn_sink": 0.2 * torch.randn(heads), f"{a}.wq_a.weight": rand(c["q_lora_rank"], HIDDEN),
            f"{a}.q_norm.weight": norm(c["q_lora_rank"], torch.bfloat16),
            f"{a}.wq_b.weight": rand(heads * head_dim, c["q_lora_rank"]), f"{a}.wkv.weight": rand(head_dim, HIDDEN),
            f"{a}.kv_norm.weight": norm(head_dim, torch.bfloat16),
            f"{a}.wo_a.weight": rand(c["o_groups"] * c["o_lora_rank"], heads * head_dim // c["o_groups"]),
            f"{a}.wo_b.weight": rand(HIDDEN, c["o_groups"] * c["o_lora_rank"]),
        }
        for hc_name in ["hc_attn", "hc_ffn"]:
            tensors |= {
                f"{p}.{hc_name}_fn": STD * torch.randn((2 + hc) * hc, hc * HIDDEN),
                f"{p}.{hc_name}_base": 0.2 * torch.randn((2 + hc) * hc),
                f"{p}.{hc_name}_scale": 0.5 + 0.2 * torch.randn(3),
            }
        compressors = [(f"{a}.compressor", head_dim)] if ratio else []
        if ratio == 4:
            compressors.append((f"{a}.indexer.compressor", c["index_head_dim"]))
            tensors |= {
                f"{a}.indexer.wq_b.weight": rand(c["index_n_heads"] * c["index_head_dim"], c["q_lora_rank"]),
                f"{a}.indexer.weights_proj.weight": rand(c["index_n_heads"], HIDDEN),
            }
        for prefix, dim in compressors:
            width = dim * (2 if ratio == 4 else 1)
            tensors |= {
                f"{prefix}.ape": 0.2 * torch.randn(ratio, width), f"{prefix}.wkv.weight": rand(width, HIDDEN),
                f"{prefix}.wgate.weight": rand(width, HIDDEN), f"{prefix}.norm.weight": norm(dim, torch.bfloat16),
            }
        experts, m = c["n_routed_experts"], f"{p}.ffn"
        tensors[f"{m}.gate.weight"] = rand(experts, HIDDEN)
        if layer < c["num_hash_layers"]:
            picks = torch.stack([torch.randperm(experts)[: c["num_experts_per_tok"]] for _ in range(VOCAB)])
            tensors[f"{m}.gate.tid2eid"] = picks.to(torch.int64)
        else:
            tensors[f"{m}.gate.bias"] = 0.2 * torch.randn(experts)
        for name, (rows, cols) in {"w1": (MXFP4_GROUP, HIDDEN), "w2": (HIDDEN, MXFP4_GROUP), "w3": (MXFP4_GROUP, HIDDEN)}.items():
            tensors[f"{m}.shared_experts.{name}.weight"] = rand(rows, cols)
            for e in range(experts):
                expert = f"{m}.experts.{e}.{name}"
                tensors[f"{expert}.weight"] = torch.randint(-128, 128, (rows, cols // 2), dtype=torch.int8)
                scale = torch.full((rows, cols // MXFP4_GROUP), MXFP4_EXPONENT, dtype=torch.uint8)
                tensors[f"{expert}.scale"] = scale.view(torch.float8_e8m0fnu)
    return tensors


# name: config, weights, pre-tokenizer, prompt length (V4's must reach past one block of the 128-token compressor)
CASES = {
    "deepseek_v32": (DEEPSEEK_V32, lambda c: mla_weights(c, True), "deepseek-v3", 24),
    "glm_moe_dsa": (GLM_MOE_DSA, lambda c: mla_weights(c, False), "glm4", 24),
    "deepseek_v4": (DEEPSEEK_V4, deepseek_v4_weights, "joyai-llm", 140),
}


def write_checkpoint(out, config, tensors):
    out.mkdir()
    write_tokenizer(out)
    (out / "config.json").write_text(json.dumps(config))
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    return out


def internlm2_weights(c, prefix="", **kwargs):
    """InternLM 2's decoder: each group's queries, key and value share rows of one projection."""
    hidden, ff = c["hidden_size"], c["intermediate_size"]
    heads, kv = c["num_attention_heads"], c["num_key_value_heads"]
    head = hidden // heads
    t = {f"{prefix}model.tok_embeddings.weight": rand(c["vocab_size"], hidden, std=0.5),
         f"{prefix}model.norm.weight": norm(hidden), f"{prefix}output.weight": rand(c["vocab_size"], hidden, **kwargs)}
    shapes = {"attention.wqkv": ((heads + 2 * kv) * head, hidden), "attention.wo": (hidden, heads * head),
              "feed_forward.w1": (ff, hidden), "feed_forward.w2": (hidden, ff), "feed_forward.w3": (ff, hidden)}
    for layer in range(c["num_hidden_layers"]):
        p = f"{prefix}model.layers.{layer}"
        t |= {f"{p}.attention_norm.weight": norm(hidden), f"{p}.ffn_norm.weight": norm(hidden)}
        t |= {f"{p}.{name}.weight": rand(*shape, **kwargs) for name, shape in shapes.items()}
    return t


def convert(llama, checkpoint, pre, out, outtype="bf16", flags=()):
    sys.path[:0] = [str(llama), str(llama / "gguf-py")]
    import convert_hf_to_gguf
    from conversion.base import TextModel
    from conversion.deepseek import DeepseekV32Model

    TextModel.get_vocab_base_pre = lambda self, tokenizer: pre
    DeepseekV32Model.set_vocab = TextModel._set_vocab_gpt2
    sys.argv = ["convert_hf_to_gguf.py", str(checkpoint), "--no-lazy", "--outtype", outtype, "--outfile", str(out),
                *flags]
    convert_hf_to_gguf.main()


def retype(path, out, sources, target):
    """Copies a GGUF with the tensors of the `sources` types stored as `target`, which must hold their values exactly."""
    import gguf

    reader = gguf.GGUFReader(path)
    writer = gguf.GGUFWriter(out, reader.fields["general.architecture"].contents())
    for name, field in reader.fields.items():
        if not name.startswith("GGUF.") and name != "general.architecture":
            element = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(name, field.contents(), field.types[0], element)
    for t in reader.tensors:
        if t.tensor_type.name in sources:
            wide = gguf.quants.dequantize(t.data, t.tensor_type)
            kind = gguf.GGMLQuantizationType[target]
            writer.add_tensor(t.name, gguf.quants.quantize(wide, kind), raw_dtype=kind)
        else:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out


def tensor_names(path):
    import gguf

    return {t.name for t in gguf.GGUFReader(path).tensors}


def compile_logits(llama, libs, program):
    subprocess.run(
        ["g++", "-std=c++17", "-Wno-deprecated-declarations", ROOT / "scripts/llama_cpp_logits.cpp", f"-I{llama}/include",
         f"-I{llama}/ggml/include", f"-L{libs}", f"-Wl,-rpath,{libs}", "-lllama", "-lggml", "-lggml-base", "-o", program],
        check=True)
    return program


def run(program, model, prompt):
    first_row = max(len(prompt) - PROMPT_ROWS, 0)
    command = [program, model, first_row, DECODE_STEPS, *prompt]
    done = subprocess.run([str(x) for x in command], capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"llama.cpp failed on {model}:\n{done.stderr}")
    tokens, *rows = done.stdout.strip().split("\n")
    return first_row, [int(t) for t in tokens.split()], [[float(x) for x in row.split()] for row in rows]


def largest_difference(a, b):
    return max(abs(x - y) for p, q in zip(a, b, strict=True) for x, y in zip(p, q, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("llama_cpp", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--only", choices=CASES)
    args = parser.parse_args()
    llama, libs = args.llama_cpp.resolve(), args.build.resolve() / "bin"
    failed = False
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        program = compile_logits(llama, libs, work / "logits")
        GOLDENS.mkdir(parents=True, exist_ok=True)
        for name, (config, weights, pre, prompt_len) in CASES.items():
            if args.only not in (None, name):
                continue
            torch.manual_seed(SEED)
            tensors = {k: v.contiguous() for k, v in weights(config).items()}
            checkpoint = write_checkpoint(work / name, config, tensors)
            golden = GOLDENS / f"{name}.gguf"
            convert(llama, checkpoint, pre, golden)
            if name == "deepseek_v4":
                retype(golden, GOLDENS / f"{name}_bf16_experts.gguf", {"MXFP4"}, "BF16")
            prompt = torch.randint(len(SPECIALS), VOCAB - 5, (prompt_len,)).tolist()
            first_row, tokens, logits = run(program, retype(golden, work / f"{name}.f32.gguf", ROUNDED_TYPES, "F32"), prompt)
            shown = [[round(x, SHOWN_DIGITS) for x in row] for row in logits]
            golden.with_suffix(".json").write_text(
                json.dumps({"prompt": prompt, "tokens": tokens, "first_row": first_row, "logits": shown}) + "\n")
            print(f"{name}: {golden.stat().st_size} bytes, generated {tokens}")

            if args.cli:
                ours = work / f"{name}.ours.gguf"
                done = subprocess.run(
                    [args.cli.resolve(), "quantize", "gguf", "--checkpoint", checkpoint, "-o", ours, "--cpu",
                     "--tokenizer-pre", pre], capture_output=True, text=True)
                if done.returncode:
                    print(f"{name}: our converter failed:\n{done.stderr[-2000:]}")
                    failed = True
                    continue
                theirs, mine = tensor_names(golden), tensor_names(ours)
                _, our_tokens, our_logits = run(program, retype(ours, work / f"{name}.ours.f32.gguf", ROUNDED_TYPES, "F32"), prompt)
                print(f"{name}: tensors only in llama.cpp's {sorted(theirs - mine)}, only in ours "
                      f"{sorted(mine - theirs)}; llama.cpp on our file: same tokens {our_tokens == tokens}, largest "
                      f"logit difference {largest_difference(logits, our_logits):.3g}")
                failed |= bool(mine - theirs) or our_tokens != tokens
    sys.exit(failed)


if __name__ == "__main__":
    main()
