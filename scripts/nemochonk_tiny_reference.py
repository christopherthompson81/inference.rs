#!/usr/bin/env python3
"""Regenerates the fixtures of tests/integration/nemochonk_tiny.rs from llama.cpp, the model's reference in the open.

Writes tiny random NemoChonk checkpoints as Mistral publishes them (`params.json`, `consolidated.safetensors`, MXFP4
experts), converts them with llama.cpp's own convert_hf_to_gguf.py, and records what llama.cpp computes on the CPU:
logits through a prompt long enough for the sparse attention to drop keys and through greedy steps, what the MTP layer
drafts at each step of an answer, and the logits after prompts with an image. The logits come from the weights widened to
F32: llama.cpp rounds the activations that BF16 and MXFP4 weights multiply.

The converter wants mistral_common for the tokenizer, whose vocabulary a tiny one stands in for here. The llama.cpp
checkout (MIT) is only read.

usage: nemochonk_tiny_reference.py <llama.cpp checkout> <its build dir>
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from PIL import Image
from safetensors.torch import save_file

import llama_cpp_tiny_reference as llama_cpp
from llama_cpp_tiny_reference import norm, rand

FIXTURES = llama_cpp.ROOT / "crates/inference/tests/fixtures/nemochonk_tiny"
SEED = 20261226
SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[IMG]", "[IMG_BREAK]", "[IMG_END]"]
VOCAB = 280
HIDDEN = 32
LATENT = 32
EXPERT = 64
STREAMS = 3
UPDATES = 3
# MXFP4: 32 codes to a scale, and 2^-4 as an E8M0 exponent
GROUP = 32
EXPONENT = 127 - 4
PROMPT_LEN = 40
# short enough that the first steps read every key and the later ones the indexer's pick
BRIEF_LEN = 3
ANSWER_LEN = 40
DRAFTS = 3
# the tokens the drafting model chooses between, so that drafts are right now and then
ANSWERS = [20, 21, 22, 23]
# scales the MTP layer's attention and experts, whose share in a draft is small with random weights
DRAFT_GAIN = 8.0
IMAGE_STEPS = 6
IMAGE_SIZES = {"small": (23, 14), "wide": (90, 37)}
IMAGE_PROMPT = "<s>[INST]{}hello[/INST]"
MARKER = "<__media__>"

DSA = {"topk": 6, "n_heads": 8, "head_dim": 64, "rope_head_dim": 0, "norm_eps": 1e-06}
PARAMS = {
    "dim": HIDDEN, "n_layers": 8, "head_dim": 16, "hidden_dim": 48, "n_heads": 4, "n_kv_heads": 1, "norm_eps": 1e-05,
    "vocab_size": VOCAB, "tied_embeddings": False, "max_position_embeddings": 512, "model_type": "mistral_large5",
    "hybrid_layer_pattern": "M-*EMEM*", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
    "dsa": DSA,
    "moe": {"num_experts": 8, "num_experts_per_tok": 3, "expert_hidden_dim": EXPERT, "num_shared_experts": 1,
            "expert_latent_dim": LATENT, "routed_scale": 3.16, "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score"},
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4,
            "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None},
            "num_householder": UPDATES},
    "residual": {"wide_residual": {"num_residuals": STREAMS, "retention": {"init": 0.999, "max_forget": 0.1}}},
    "mtp": {"n_layers": 1, "depth": DRAFTS, "norm_strategy": "megatron", "is_moe": True, "dsa": DSA},
    "converted": {"PackMxfp4RoutedExperts": True},
}
VISION = {
    "image_token_id": SPECIALS.index("[IMG]"), "image_break_token_id": SPECIALS.index("[IMG_BREAK]"),
    "image_end_token_id": SPECIALS.index("[IMG_END]"), "intermediate_size": 48, "num_hidden_layers": 2,
    "num_attention_heads": 2, "hidden_size": 32, "num_channels": 3, "image_size": 40, "max_image_size": 40,
    "patch_size": 4, "rope_theta": 10000.0, "spatial_merge_size": 2, "mm_projector_id": "patch_merge",
    "add_pre_mm_projector_layer_norm": True, "adapter_bias": False,
}
# the other published size biases the router's logits and bounds the decay; here the bound is one that binds
LOGIT_BIAS = {
    "moe": PARAMS["moe"] | {"router_bias_space": "logit", "renorm_strategy": "SIGMOID"},
    "gdp": PARAMS["gdp"] | {"decay": {"activation": "softplus", "lower_bound": -0.5}},
}


def write_tokenizer(out):
    llama_cpp.SPECIALS[:] = SPECIALS
    llama_cpp.write_tokenizer(out)
    config = json.loads((out / "tokenizer_config.json").read_text())
    config |= {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<unk>", "unk_token": "<unk>"}
    (out / "tokenizer_config.json").write_text(json.dumps(config))


def packed(rows, columns):
    return {"weight": torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8),
            "weight_scale": torch.randint(EXPONENT - 1, EXPONENT + 1, (rows, columns // GROUP), dtype=torch.uint8)}


def attention(prefix, params, dsa):
    heads, head = params["n_heads"], params["head_dim"]
    return {
        f"{prefix}.wq.weight": rand(heads * head, HIDDEN), f"{prefix}.wk.weight": rand(head, HIDDEN),
        f"{prefix}.wv.weight": rand(head, HIDDEN), f"{prefix}.wo.weight": rand(HIDDEN, heads * head),
        f"{prefix}.indexer.k_norm.weight": norm(dsa["head_dim"], torch.bfloat16),
        f"{prefix}.indexer.k_norm.bias": 0.1 * rand(dsa["head_dim"], std=1.0),
        f"{prefix}.indexer.q_input_norm.weight": norm(HIDDEN, torch.bfloat16),
        f"{prefix}.indexer.q_input_norm.bias": 0.1 * rand(HIDDEN, std=1.0),
        f"{prefix}.indexer.wk.weight": rand(dsa["head_dim"], HIDDEN),
        f"{prefix}.indexer.wq_b.weight": rand(dsa["n_heads"] * dsa["head_dim"], HIDDEN),
        f"{prefix}.indexer.weights_proj.weight": rand(dsa["n_heads"], HIDDEN),
    }


def recurrent(prefix, gdp):
    heads, kernel = gdp["n_qk_heads"], gdp["conv_kernel_size"]
    q, v = heads * gdp["qk_head_dim"], heads * gdp["v_head_dim"]
    tensors = {
        f"{prefix}.wq.weight": rand(q, HIDDEN), f"{prefix}.wk.weight": rand(UPDATES * q, HIDDEN),
        f"{prefix}.wv.weight": rand(UPDATES * v, HIDDEN), f"{prefix}.wo.weight": rand(HIDDEN, v),
        f"{prefix}.wo_gate.weight": rand(v, HIDDEN), f"{prefix}.w_beta.weight": rand(UPDATES * heads, HIDDEN, std=0.5),
        f"{prefix}.w_decay.weight": rand(heads, HIDDEN, std=0.5), f"{prefix}.o_norm.weight": norm(v, torch.bfloat16),
        f"{prefix}.decay.A_log": rand(heads, std=0.5), f"{prefix}.decay.dt_bias": rand(heads, std=0.5) - 1,
    }
    for name, width in {"q": q, "k": UPDATES * q, "v": UPDATES * v}.items():
        tensors[f"{prefix}.{name}_conv1d.weight"] = rand(width, kernel, std=0.5)
    return tensors


def experts(prefix, moe):
    count = moe["num_experts"]
    tensors = {
        f"{prefix}.gate.weight": rand(count, HIDDEN, std=0.5), f"{prefix}.router_biases": 0.2 * torch.randn(count),
        f"{prefix}.routed_expert_down_proj.weight": rand(LATENT, HIDDEN, std=0.3),
        f"{prefix}.routed_expert_norm.weight": norm(LATENT, torch.bfloat16),
        f"{prefix}.routed_expert_up_proj.weight": rand(HIDDEN, LATENT),
        f"{prefix}.shared_experts.w1.weight": rand(EXPERT, HIDDEN),
        f"{prefix}.shared_experts.w2.weight": rand(HIDDEN, EXPERT),
        f"{prefix}.shortcut_moe_pre_norm.weight": norm(HIDDEN, torch.bfloat16),
    }
    for expert in range(count):
        for name, shape in {"w1": (EXPERT, LATENT), "w2": (LATENT, EXPERT)}.items():
            for part, tensor in packed(*shape).items():
                tensors[f"{prefix}.experts.{expert}.{name}.{part}"] = tensor
    return tensors


def connection(prefix):
    logits = lambda: rand(STREAMS, std=1.0)
    return {f"{prefix}.reader.read_logit": logits(), f"{prefix}.writer.write_logit": logits(),
            f"{prefix}.writer.discount.retention_logit": logits()}


def text_weights(params):
    tensors = {
        "tok_embeddings.weight": rand(VOCAB, HIDDEN, std=0.5), "norm.weight": norm(HIDDEN, torch.bfloat16),
        "output.weight": rand(VOCAB, HIDDEN), "wide_residual_readout.read_logit": rand(STREAMS, std=1.0),
        "mtp_linear.weight": rand(HIDDEN, 2 * HIDDEN), "mtp_norm.weight": norm(HIDDEN, torch.bfloat16),
        "mtp_norm_e.weight": norm(HIDDEN, torch.bfloat16), "mtp_norm_h.weight": norm(HIDDEN, torch.bfloat16),
    }
    for idx, kind in enumerate(params["hybrid_layer_pattern"]):
        # the published files keep experts beside their mixer, a dense feed-forward under its own index
        p = f"layers.{idx - 1 if kind == 'E' else idx}"
        if kind in "M*":
            tensors |= {f"{p}.attention_norm.weight": norm(HIDDEN, torch.bfloat16)} | connection(f"{p}.attention_connection")
            tensors |= recurrent(f"{p}.attention", params["gdp"]) if kind == "M" \
                else attention(f"{p}.attention", params, params["dsa"])
            continue
        tensors |= {f"{p}.ffn_norm.weight": norm(HIDDEN, torch.bfloat16)} | connection(f"{p}.ffn_connection")
        if kind == "E":
            tensors |= experts(p, params["moe"]) | {f"{p}.shortcut_moe_reader.read_logit": rand(STREAMS, std=1.0)}
        else:
            ff = params["hidden_dim"]
            tensors |= {f"{p}.ffn.ffn.w1.weight": rand(ff, HIDDEN), f"{p}.ffn.ffn.w2.weight": rand(HIDDEN, ff)}
    p = "mtp_layers.0"
    tensors |= attention(f"{p}.attention", params, params["mtp"]["dsa"]) | experts(p, params["moe"])
    return tensors | {f"{p}.{name}.weight": norm(HIDDEN, torch.bfloat16) for name in ["attention_norm", "ffn_norm"]}


def vision_weights(vision):
    dim, ff, merged = vision["hidden_size"], vision["intermediate_size"], vision["spatial_merge_size"] ** 2
    patch = vision["patch_size"]
    tensors = {
        "vision_encoder.ln_pre.weight": norm(dim, torch.bfloat16),
        "vision_encoder.patch_conv.weight": rand(dim, 3, patch, patch),
        "pre_mm_projector_norm.weight": norm(dim, torch.bfloat16),
        "patch_merger.merging_layer.weight": rand(dim, merged * dim),
        "vision_language_adapter.w_in.weight": rand(HIDDEN, dim, std=0.5),
        "vision_language_adapter.w_out.weight": rand(HIDDEN, HIDDEN, std=0.5),
    }
    for layer in range(vision["num_hidden_layers"]):
        p = f"vision_encoder.transformer.layers.{layer}"
        tensors |= {f"{p}.attention.{name}.weight": rand(dim, dim) for name in ["wq", "wk", "wv", "wo"]}
        tensors |= {f"{p}.{name}.weight": norm(dim, torch.bfloat16) for name in ["attention_norm", "ffn_norm"]}
        tensors |= {f"{p}.feed_forward.{name}.weight": rand(*shape)
                    for name, shape in {"w1": (ff, dim), "w2": (dim, ff), "w3": (ff, dim)}.items()}
    return tensors


def write_checkpoint(out, params, tensors):
    out.mkdir()
    write_tokenizer(out)
    (out / "params.json").write_text(json.dumps(params))
    save_file({name: t.contiguous() for name, t in tensors.items()}, out / "consolidated.safetensors")
    return out


def patch_converter(llama):
    sys.path[:0] = [str(llama), str(llama / "gguf-py")]
    import convert_hf_to_gguf
    from conversion import base, nemochonk

    base._mistral_common_installed = convert_hf_to_gguf._mistral_common_installed = True
    nemochonk.NemoChonkModel.set_vocab = base.TextModel._set_vocab_gpt2


def drafting(tensors):
    """The checkpoint's weights where one of ANSWERS always wins: by the scores of two rows and by those turned round."""
    first, second = tensors["output.weight"][:2].float()
    output = torch.zeros(VOCAB, HIDDEN)
    output[ANSWERS] = torch.stack([first, -first, second, -second])
    gained = {name: (tensors[name].float() * DRAFT_GAIN).bfloat16() for name in
              ["mtp_layers.0.attention.wo.weight", "mtp_layers.0.routed_expert_up_proj.weight"]}
    return tensors | gained | {"output.weight": output.bfloat16()}


def test_image(size):
    width, height = size
    image = Image.new("RGB", size)
    image.putdata([(x * 11 % 256, y * 17 % 256, (x * y * 3 + 40 * (x // 5 % 2)) % 256)
                   for y in range(height) for x in range(width)])
    return image


def shown(rows):
    return [[round(x, llama_cpp.SHOWN_DIGITS) for x in row] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("llama_cpp", type=Path)
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    llama, libs = args.llama_cpp.resolve(), args.build.resolve() / "bin"
    patch_converter(llama)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        logits_of = llama_cpp.compile_logits(llama, libs, work / "logits")
        extras = work / "mtp_image"
        subprocess.run(
            ["g++", "-std=c++17", llama_cpp.ROOT / "scripts/llama_cpp_mtp_image.cpp", f"-I{llama}/include",
             f"-I{llama}/ggml/include", f"-I{llama}/tools/mtmd", f"-L{libs}", f"-Wl,-rpath,{libs}", "-lmtmd", "-lllama",
             "-lggml", "-lggml-base", "-o", extras], check=True)

        def widened(checkpoint, name, flags=()):
            llama_cpp.convert(llama, checkpoint, None, work / name, flags=["--mistral-format", *flags])
            return work / name, llama_cpp.retype(work / name, work / f"f32.{name}", llama_cpp.ROUNDED_TYPES, "F32")

        def answer(*command):
            done = subprocess.run([str(x) for x in [extras, *command]], capture_output=True, text=True)
            if done.returncode:
                sys.exit(f"llama.cpp failed:\n{done.stderr}")
            return [line.split() for line in done.stdout.strip().split("\n")]

        def reference_drafts(tensors, params, prompt):
            _, model = widened(write_checkpoint(work / "drafting", params, drafting(tensors)), "drafting.gguf")
            steps, llama_cpp.DECODE_STEPS = llama_cpp.DECODE_STEPS, ANSWER_LEN
            _, tokens, _ = llama_cpp.run(logits_of, model, prompt)
            llama_cpp.DECODE_STEPS = steps
            drafts = [[int(t) for t in row] for row in answer("drafts", model, DRAFTS, PROMPT_LEN, *prompt, *tokens)]
            right = [sum(row[i] == after for row, after in zip(drafts, tokens[i + 1:])) for i in range(DRAFTS)]
            print(f"the drafting model answers {tokens}, drafts right by place: {right} of {ANSWER_LEN}")
            return {"tokens": tokens, "drafts": drafts, "answers": ANSWERS, "gain": DRAFT_GAIN}

        for name, edit in {"score": {}, "logit": LOGIT_BIAS}.items():
            torch.manual_seed(SEED)
            params = PARAMS | edit | ({"vision_encoder": VISION} if name == "score" else {})
            tensors = text_weights(params) | (vision_weights(VISION) if name == "score" else {})
            checkpoint = write_checkpoint(work / name, params, tensors)
            out = FIXTURES / name
            out.mkdir(exist_ok=True)
            stored, wide = widened(checkpoint, f"{name}.gguf")
            if name == "logit":
                stored = llama_cpp.retype(stored, work / "bf16.gguf", ["MXFP4"], "BF16")
            shutil.copy(stored, out / "model.gguf")
            prompt = torch.randint(len(SPECIALS), VOCAB - 16, (PROMPT_LEN,)).tolist()
            first_row, tokens, logits = llama_cpp.run(logits_of, wide, prompt)
            golden = {"prompt": prompt, "tokens": tokens, "first_row": first_row, "logits": shown(logits)}
            brief = prompt[:BRIEF_LEN]
            brief_row, brief_tokens, brief_logits = llama_cpp.run(logits_of, wide, brief)
            golden["brief"] = {
                "prompt": brief, "tokens": brief_tokens, "first_row": brief_row, "logits": shown(brief_logits)}

            if name == "score":
                for file in ["params.json", "consolidated.safetensors", "tokenizer.json", "tokenizer_config.json"]:
                    shutil.copyfile(checkpoint / file, out / file)
                golden["mtp"] = reference_drafts(tensors, params, prompt)
                projector, wide_projector = widened(checkpoint, "mmproj.gguf", ["--mmproj"])
                shutil.copy(projector, out / "mmproj.gguf")
                golden["images"] = {}
                for label, size in IMAGE_SIZES.items():
                    test_image(size).save(out / f"{label}.png")
                    text = IMAGE_PROMPT.format(MARKER)
                    generated, count, *rows = answer("image", wide, wide_projector, out / f"{label}.png", text, IMAGE_STEPS)
                    golden["images"][label] = {
                        "prompt": IMAGE_PROMPT.format("[IMG]"), "prompt_tokens": int(count[0]),
                        "tokens": [int(t) for t in generated], "logits": shown([map(float, row) for row in rows])}
            (out / "golden.json").write_text(json.dumps(golden) + "\n")
            print(f"{name}: generated {tokens}")


if __name__ == "__main__":
    main()
