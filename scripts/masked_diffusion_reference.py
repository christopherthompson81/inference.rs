#!/usr/bin/env python3
"""References for the masked-diffusion text models: LLaDA, LLaDA-MoE, Dream and RND1, each run by its authors' code.

`tiny` writes the fixtures of tests/integration/masked_diffusion_tiny.rs: a random checkpoint with the published config
fields, tensor names and dtypes, llama.cpp's conversion of it, the logits of a half-masked text, and the tokens of the
authors' greedy denoising loops. A prompt whose tokens change when the logits move by NOISE is passed over.

`published` runs a loop on a published model's weights: a GGUF's, dequantized, so that a quantized file can be
compared without its rounding of activations. It needs four bytes of memory a parameter.

The repositories' code is read from <code>/<name>, one directory each: LLaDA-8B-Instruct, LLaDA-MoE-7B-A1B-Instruct,
Dream-v0-Instruct-7B, RND1-Base-0910, and LLaDA/generate.py from github.com/ML-GSAI/LLaDA. Read it first: it runs as you.
It is written for transformers 4 (4.57 runs all four).

usage: masked_diffusion_reference.py tiny <code> <llama.cpp checkout>
       masked_diffusion_reference.py published <code> <llama.cpp checkout> <name> <file.gguf> <cases.json> <out.json>
"""

import argparse
import importlib
import importlib.util
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True

import torch

import llama_cpp_tiny_reference as llama_cpp
from llama_cpp_tiny_reference import SHOWN_DIGITS, SPECIALS, VOCAB, norm, rand

FIXTURES = llama_cpp.ROOT / "crates/inference/tests/fixtures/masked_diffusion_tiny"
SEED = 20261224
HIDDEN = 32
LAYERS = 2
HEADS = 4
MASK = 3
EOS = 1
PROMPT_LENS = [11, 18]
NOISE = 5e-3
NOISY_RUNS = 2
PROMPT_TRIES = 400
DISTINCT = 3
BF16 = torch.bfloat16

LLADA = {
    "activation_type": "silu", "alibi": False, "alibi_bias_max": 8.0, "architectures": ["LLaDAModelLM"],
    "attention_dropout": 0.0, "attention_layer_norm": False, "attention_layer_norm_with_affine": True,
    "auto_map": {"AutoConfig": "configuration_llada.LLaDAConfig", "AutoModelForCausalLM": "modeling_llada.LLaDAModelLM",
                 "AutoModel": "modeling_llada.LLaDAModelLM"},
    "bias_for_layer_norm": False, "block_group_size": 1, "block_type": "llama", "d_model": HIDDEN,
    "embedding_dropout": 0.0, "embedding_size": VOCAB, "eos_token_id": EOS, "flash_attention": False,
    "include_bias": False, "include_qkv_bias": False, "init_cutoff_factor": None, "init_device": "meta",
    "init_fn": "mitchell", "init_std": 0.02, "input_emb_norm": False, "layer_norm_type": "rms",
    "layer_norm_with_affine": True, "mask_token_id": MASK, "max_sequence_length": 512, "mlp_hidden_size": 96,
    "mlp_ratio": 4, "model_type": "llada", "multi_query_attention": None, "n_heads": HEADS, "n_kv_heads": HEADS,
    "n_layers": LAYERS, "pad_token_id": EOS, "precision": "amp_bf16", "residual_dropout": 0.0, "rms_norm_eps": 1e-05,
    "rope": True, "rope_full_precision": True, "rope_theta": 500000.0, "scale_logits": False, "use_cache": False,
    "vocab_size": VOCAB, "weight_tying": False,
}
# the published config names no mask token, which the tiny vocabulary needs
LLADA_MOE = {
    "architectures": ["LLaDAMoEModel"], "attention_bias": False, "attention_dropout": 0.0, "clip_qkv": None,
    "dense_intermediate_size": 128, "eos_token_id": EOS, "expert_intermediate_size": 16, "hidden_act": "silu",
    "hidden_size": HIDDEN, "initializer_range": 0.02, "mask_token_id": MASK, "max_position_embeddings": 512,
    "model_type": "llada", "moe_layer_freq": [1] * LAYERS, "moe_router_enable_expert_bias": False,
    "moe_router_score_function": "softmax", "norm_topk_prob": None, "num_attention_heads": HEADS, "num_experts": 8,
    "num_experts_per_tok": 3, "num_hidden_layers": LAYERS, "num_key_value_heads": HEADS, "output_router_logits": False,
    "pad_token_id": EOS, "partial_rotary_factor": 1, "qk_layernorm": True, "rms_norm_eps": 1e-05, "rope_scaling": None,
    "rope_theta": 50000, "routed_scaling_factor": 1, "router_aux_loss_coef": 0.01, "router_num_group": None,
    "router_topk_group": None, "shared_expert_intermediate_size": None, "tie_word_embeddings": False,
    "torch_dtype": "bfloat16", "use_cache": False, "vocab_size": VOCAB,
    "auto_map": {"AutoConfig": "configuration_lladamoe.LLaDAConfig", "AutoModel": "modeling_lladamoe.LLaDAMoEModelLM",
                 "AutoModelForCausalLM": "modeling_lladamoe.LLaDAMoEModelLM"},
}
DREAM = {
    "architectures": ["DreamModel"], "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_dream.DreamConfig", "AutoModel": "modeling_dream.DreamModel"},
    "bos_token_id": 0, "eos_token_id": EOS, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02,
    "intermediate_size": 96, "mask_token_id": MASK, "max_position_embeddings": 512, "max_window_layers": LAYERS,
    "model_type": "Dream", "num_attention_heads": HEADS, "num_hidden_layers": LAYERS, "num_key_value_heads": 2,
    "pad_token_id": EOS, "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 1000000.0, "sliding_window": None,
    "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True, "use_mrope": False,
    "use_sliding_window": False, "vocab_size": VOCAB,
}
RND1 = {
    "architectures": ["RND1"], "attention_bias": False, "attention_dropout": 0.0,
    "auto_map": {"AutoConfig": "configuration_rnd.RND1Config", "AutoModel": "modeling_rnd.RND1Model",
                 "AutoModelForMaskedLM": "modeling_rnd.RND1LM"},
    "decoder_sparse_step": 1, "dtype": "bfloat16", "eos_token_id": EOS, "head_dim": 16, "hidden_act": "silu",
    "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": 96, "is_causal": False,
    "mask_token_id": MASK, "max_position_embeddings": 512, "max_window_layers": LAYERS, "mlp_only_layers": [],
    "model_type": "rnd1", "moe_backend": "hf", "moe_intermediate_size": 16, "norm_topk_prob": True,
    "num_attention_heads": HEADS, "num_diffusion_steps": 256, "num_experts": 8, "num_experts_per_tok": 3,
    "num_hidden_layers": LAYERS, "num_key_value_heads": 2, "output_router_logits": False, "pad_token_id": 2,
    "rms_norm_eps": 1e-06, "rope_scaling": False, "rope_theta": 1000000.0, "router_aux_loss_coef": 0.001,
    "sliding_window": False, "tie_word_embeddings": False, "use_cache": False, "use_sliding_window": False,
    "vocab_size": VOCAB,
}

# per model: its code's directory, config, the class of its AutoModel entry, and (generation config, new tokens) cases
MODELS = {
    "llada": ("LLaDA-8B-Instruct", LLADA, "modeling_llada.LLaDAModelLM",
              [({}, 64), ({"gen_length": 64, "steps": 10, "cfg_scale": 1.5}, 64)]),
    "llada_moe": ("LLaDA-MoE-7B-A1B-Instruct", LLADA_MOE, "modeling_lladamoe.LLaDAMoEModelLM",
                  [({}, 32), ({"gen_length": 32, "block_length": 16, "steps": 10}, 32)]),
    "dream": ("Dream-v0-Instruct-7B", DREAM, "modeling_dream.DreamModel",
              [({"alg": "origin", "steps": 1}, 24), ({"alg": "maskgit_plus", "steps": 9}, 24),
               ({"alg": "topk_margin", "steps": 9}, 24), ({"alg": "entropy", "steps": 40, "eps": 0.01}, 24)]),
    "rnd1": ("RND1-Base-0910", RND1, "modeling_rnd.RND1LM", [({}, 25)]),
}


def moe_mlp(p, c, ff):
    tensors = {f"{p}.mlp.gate.weight": rand(c["num_experts"], HIDDEN, std=0.5)}
    for e in range(c["num_experts"]):
        for name, shape in {"gate_proj": (ff, HIDDEN), "up_proj": (ff, HIDDEN), "down_proj": (HIDDEN, ff)}.items():
            tensors[f"{p}.mlp.experts.{e}.{name}.weight"] = rand(*shape)
    return tensors


def llada_weights():
    p = "model.transformer"
    tensors = {f"{p}.wte.weight": rand(VOCAB, HIDDEN), f"{p}.ln_f.weight": norm(HIDDEN, BF16),
               f"{p}.ff_out.weight": rand(VOCAB, HIDDEN)}
    ff = LLADA["mlp_hidden_size"]
    for layer in range(LAYERS):
        b = f"{p}.blocks.{layer}"
        tensors |= {f"{b}.{name}.weight": rand(HIDDEN, HIDDEN) for name in ["q_proj", "k_proj", "v_proj", "attn_out"]}
        tensors |= {f"{b}.{name}.weight": norm(HIDDEN, BF16) for name in ["attn_norm", "ff_norm"]}
        tensors |= {f"{b}.ff_proj.weight": rand(ff, HIDDEN), f"{b}.up_proj.weight": rand(ff, HIDDEN),
                    f"{b}.ff_out.weight": rand(HIDDEN, ff)}
    return tensors


def llama_like_weights(c, qk_norm, qkv_bias, ff):
    head = c.get("head_dim", HIDDEN // HEADS)
    kv = c["num_key_value_heads"] * head
    tensors = {"model.embed_tokens.weight": rand(VOCAB, HIDDEN), "model.norm.weight": norm(HIDDEN, BF16),
               "lm_head.weight": rand(VOCAB, HIDDEN)}
    for layer in range(LAYERS):
        p = f"model.layers.{layer}"
        a = f"{p}.self_attn"
        for name, shape in {"q_proj": (HEADS * head, HIDDEN), "k_proj": (kv, HIDDEN), "v_proj": (kv, HIDDEN),
                            "o_proj": (HIDDEN, HEADS * head)}.items():
            tensors[f"{a}.{name}.weight"] = rand(*shape)
            if qkv_bias and name != "o_proj":
                tensors[f"{a}.{name}.bias"] = rand(shape[0])
        tensors |= {f"{p}.{name}.weight": norm(HIDDEN, BF16)
                    for name in ["input_layernorm", "post_attention_layernorm"]}
        if qk_norm:
            tensors |= {f"{a}.q_norm.weight": norm(head, BF16), f"{a}.k_norm.weight": norm(head, BF16)}
        if "num_experts" in c:
            tensors |= moe_mlp(p, c, ff)
        else:
            tensors |= {f"{p}.mlp.gate_proj.weight": rand(ff, HIDDEN), f"{p}.mlp.up_proj.weight": rand(ff, HIDDEN),
                        f"{p}.mlp.down_proj.weight": rand(HIDDEN, ff)}
    return tensors


def tiny_weights(name):
    if name == "llada":
        tensors = llada_weights()
        head = "model.transformer.ff_out.weight"
    else:
        c = MODELS[name][1]
        ff = c.get("expert_intermediate_size") or c.get("moe_intermediate_size") or c["intermediate_size"]
        tensors = llama_like_weights(c, qk_norm=name != "dream", qkv_bias=name == "dream", ff=ff)
        head = "lm_head.weight"
    # no trained model writes a mask
    tensors[head][MASK] = 0
    return tensors


def model_class(name, checkpoint):
    """The checkpoint's config and class, its code imported as a package."""
    module, cls = MODELS[name][2].split(".")
    config = json.loads((checkpoint / "config.json").read_text())
    config_module, config_class = config["auto_map"]["AutoConfig"].split(".")
    with tempfile.TemporaryDirectory() as packages:
        package = Path(packages) / f"{name}_code"
        package.mkdir()
        for file in checkpoint.glob("*.py"):
            shutil.copy(file, package)
        sys.path.insert(0, packages)
        load = lambda part: importlib.import_module(f"{package.name}.{part}")
        found = getattr(load(config_module), config_class), getattr(load(module), cls)
        sys.path.remove(packages)
    loaded = found[0].from_pretrained(checkpoint)
    # RND1's class writes the published 30B's sizes over the file's
    for key in ["vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "moe_intermediate_size", "num_experts", "num_experts_per_tok",
                "max_position_embeddings", "max_window_layers", "eos_token_id", "pad_token_id"]:
        if key in config:
            setattr(loaded, key, config[key])
    return loaded, found[1]


def build(name, checkpoint, weights):
    config, cls = model_class(name, checkpoint)
    config.init_device = "cpu"
    if weights is None:
        from safetensors.torch import load_file

        model = cls(config)
        model.load_state_dict(load_file(checkpoint / "model.safetensors"), strict=True)
        return model.float().eval()
    # without a second copy: the parameters are the given tensors
    import transformers.modeling_utils

    with transformers.modeling_utils.no_init_weights():
        torch.set_default_dtype(torch.float32)
        with torch.device("meta"):
            model = cls(config, **on_meta(cls, config))
    missing = model.load_state_dict(weights, strict=False, assign=True)
    assert not missing.missing_keys and not missing.unexpected_keys, missing
    rebuild_buffers(model, cls, config)
    return model.eval()


def on_meta(cls, config):
    """LLaDA's class makes its layers on the CPU unless it is given them."""
    code = sys.modules[cls.__module__]
    if not hasattr(code, "create_model_config_from_pretrained_config"):
        return {}
    model_config = code.create_model_config_from_pretrained_config(config)
    model_config.init_device = "meta"
    return {"model": code.LLaDAModel(model_config, init_params=False)}


def rebuild_buffers(model, cls, config):
    """The buffers no checkpoint holds, from a one-layer model of the same config."""
    import copy

    small = copy.deepcopy(config)
    for key in ["num_hidden_layers", "n_layers"]:
        if key in vars(small):
            setattr(small, key, 1)
    for key in ["vocab_size", "embedding_size"]:
        if key in vars(small):
            setattr(small, key, 8)
    small.pad_token_id = None
    buffers = dict(cls(small).named_buffers())
    for full_name, buffer in list(model.named_buffers()):
        if buffer.is_meta:
            source = buffers[full_name if full_name in buffers else first_layer(full_name)]
            owner, _, leaf = full_name.rpartition(".")
            module = model.get_submodule(owner)
            module._buffers[leaf] = source.clone()
            if hasattr(module, f"original_{leaf}"):
                setattr(module, f"original_{leaf}", module._buffers[leaf])


def first_layer(name):
    return ".".join("0" if part.isdigit() else part for part in name.split("."))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def denoise(name, model, code, generation, prompt, new_tokens, mask, eos):
    ids = torch.tensor([prompt])
    if name.startswith("llada"):
        block = generation.get("block_length", 32)
        steps = generation.get("steps", new_tokens)
        out = code.generate(model, ids, torch.ones_like(ids), steps=steps, gen_length=new_tokens, block_length=block,
                            cfg_scale=generation.get("cfg_scale", 0.0), mask_id=mask)
    elif name == "dream":
        out = model.diffusion_generate(ids, max_new_tokens=new_tokens, mask_token_id=mask, eos_token_id=eos,
                                       pad_token_id=eos, temperature=0.0, top_k=None, top_p=None,
                                       **{"steps": 512, "alg": "origin"} | generation)
    else:
        out = code.diffusion_sample(model, seq_len=len(prompt) + new_tokens, mask_token_id=mask, eos_token_id=eos,
                                    prefix_ids=ids, pad_token_id=model.config.pad_token_id, add_eos_at_end=True,
                                    num_steps=generation.get("num_diffusion_steps", 256))
    return out[0, len(prompt):].tolist()


def loop_code(name, code_root):
    if name.startswith("llada"):
        return load_module(code_root / "LLaDA/generate.py", "llada_generate")
    if name == "rnd1":
        return load_module(code_root / "RND1-Base-0910-github/sampling.py", "rnd1_sampling")
    return None


def with_noise(model):
    """`model` with its logits moved by NOISE at random."""
    forward = model.forward

    def noisy(*args, **kwargs):
        out = forward(*args, **kwargs)
        out.logits = out.logits + NOISE * torch.randn_like(out.logits)
        return out

    model.forward = noisy
    return lambda: setattr(model, "forward", forward)


def steady_case(length, words, model, run, written):
    """A random prompt and its tokens: not all alike, and the same when the logits move by NOISE."""
    for _ in range(PROMPT_TRIES):
        prompt = torch.randint(len(SPECIALS), words, (length,)).tolist()
        tokens = run(prompt)
        if MASK in tokens or len(set(tokens)) < DISTINCT or not written.issuperset(tokens):
            continue
        restore = with_noise(model)
        steady = all(run(prompt) == tokens for _ in range(NOISY_RUNS))
        restore()
        if steady:
            return prompt, tokens
    raise RuntimeError(f"no steady prompt in {PROMPT_TRIES}")


def token_bytes(tokenizer):
    """What each id writes: a special token its name, any other the bytes GPT-2's symbols stand for."""
    symbols = {symbol: byte for byte, symbol in enumerate(llama_cpp.byte_symbols())}
    vocab = json.loads(tokenizer.read_text())["model"]["vocab"]
    return {id: list(token.encode()) if token in SPECIALS else [symbols[c] for c in token]
            for token, id in vocab.items()}


def tiny(args):
    FIXTURES.mkdir(parents=True, exist_ok=True)
    llama_cpp.write_tokenizer(FIXTURES)
    tokenizer = FIXTURES / "tokenizer_config.json"
    tokenizer.write_text(json.dumps(json.loads(tokenizer.read_text()) | {"mask_token": SPECIALS[MASK]}))
    sys.path[:0] = [str(args.llama_cpp), str(args.llama_cpp / "gguf-py")]
    import gguf

    written = token_bytes(FIXTURES / "tokenizer.json")
    # the converter writes LLaDA-MoE's published mask token whatever the config says
    write_mask = gguf.GGUFWriter.add_mask_token_id
    gguf.GGUFWriter.add_mask_token_id = lambda self, _: write_mask(self, MASK)
    with tempfile.TemporaryDirectory() as work:
        for name, (directory, config, _, cases) in MODELS.items():
            torch.manual_seed(SEED)
            tensors = {k: v.contiguous() for k, v in tiny_weights(name).items()}
            checkpoint = llama_cpp.write_checkpoint(Path(work) / name, config, tensors)
            shutil.copy(tokenizer, checkpoint)
            out = FIXTURES / name
            out.mkdir(exist_ok=True)
            for file in ["config.json", "model.safetensors"]:
                shutil.copy(checkpoint / file, out / file)
            llama_cpp.convert(args.llama_cpp, checkpoint, "default", out / "model.gguf", "bf16")
            for file in (args.code / directory).glob("*.py"):
                shutil.copy(file, checkpoint)
            model = build(name, checkpoint, None)
            code = loop_code(name, args.code)

            text = torch.randint(len(SPECIALS), VOCAB, (16,))
            text[torch.arange(16) % 3 == 1] = MASK
            with torch.no_grad():
                logits = model(text[None]).logits[0].float().tolist()
            golden = {"text": text.tolist(), "logits": [[round(x, SHOWN_DIGITS) for x in row] for row in logits],
                      "cases": []}
            for generation, new_tokens in cases:
                for length in PROMPT_LENS:
                    prompt, tokens = steady_case(length, len(written), model, lambda prompt: denoise(
                        name, model, code, generation, prompt, new_tokens, MASK, EOS), set(written))
                    golden["cases"].append(
                        {"generation": generation, "prompt": prompt, "max_tokens": new_tokens,
                         "tokens": [written[token] for token in tokens]})
                    print(f"{name} {generation}: {tokens}")
            (out / "golden.json").write_text(json.dumps(golden) + "\n")


def checkpoint_name(name, tensor):
    """llama.cpp's tensor name as the checkpoint's."""
    llada = name == "llada"
    roots = {"token_embd": ("model.embed_tokens", "model.transformer.wte"),
             "output_norm": ("model.norm", "model.transformer.ln_f"), "output": ("lm_head", "model.transformer.ff_out")}
    parts = {"attn_norm": ("input_layernorm", "attn_norm"), "ffn_norm": ("post_attention_layernorm", "ff_norm"),
             "attn_q": ("self_attn.q_proj", "q_proj"), "attn_k": ("self_attn.k_proj", "k_proj"),
             "attn_v": ("self_attn.v_proj", "v_proj"), "attn_output": ("self_attn.o_proj", "attn_out"),
             "attn_q_norm": ("self_attn.q_norm",), "attn_k_norm": ("self_attn.k_norm",),
             "ffn_gate_inp": ("mlp.gate",), "ffn_gate": ("mlp.gate_proj", "ff_proj"),
             "ffn_up": ("mlp.up_proj", "up_proj"), "ffn_down": ("mlp.down_proj", "ff_out"),
             "ffn_gate_exps": ("mlp.experts.{}.gate_proj",), "ffn_up_exps": ("mlp.experts.{}.up_proj",),
             "ffn_down_exps": ("mlp.experts.{}.down_proj",)}
    stem, _, kind = tensor.rpartition(".")
    if stem in roots:
        return f"{roots[stem][llada]}.{kind}"
    _, layer, part = stem.split(".")
    layers = "model.transformer.blocks" if llada else "model.layers"
    return f"{layers}.{layer}.{parts[part][llada]}.{kind}"


def gguf_weights(name, path, heads):
    import gguf

    weights = {}
    for t in gguf.GGUFReader(path).tensors:
        target = checkpoint_name(name, t.name)
        wide = torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).copy()).float()
        if name == "llada" and t.name.endswith(("attn_q.weight", "attn_k.weight")):
            # the converter pairs the rotated halves for ggml
            rows = wide.shape[0]
            wide = wide.reshape(heads, rows // heads // 2, 2, -1).swapaxes(1, 2).reshape(rows, -1)
        if "{}" in target:
            weights |= {target.format(e): expert for e, expert in enumerate(wide)}
        else:
            weights[target] = wide
    return weights


def published(args):
    sys.path[:0] = [str(args.llama_cpp / "gguf-py")]
    directory = args.code / MODELS[args.name][0]
    config = json.loads((directory / "config.json").read_text())
    weights = gguf_weights(args.name, args.gguf, config.get("n_heads"))
    model = build(args.name, directory, weights)
    code = loop_code(args.name, args.code)
    mask = {"llada": 126336, "llada_moe": 156895, "dream": 151666, "rnd1": 151669}[args.name]
    results = []
    for case in json.loads(args.cases.read_text()):
        start = time.time()
        tokens = denoise(args.name, model, code, case["generation"], case["prompt"], case["max_tokens"], mask,
                         config["eos_token_id"])
        results.append(case | {"tokens": tokens})
        print(f"{time.time() - start:.0f} s: {tokens}", flush=True)
        args.out.write_text(json.dumps(results))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(required=True)
    for run in [tiny, published]:
        mode = modes.add_parser(run.__name__)
        mode.set_defaults(run=run)
        mode.add_argument("code", type=Path)
        mode.add_argument("llama_cpp", type=Path)
        if run is published:
            mode.add_argument("name", choices=MODELS)
            for path in ["gguf", "cases", "out"]:
                mode.add_argument(path, type=Path)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
