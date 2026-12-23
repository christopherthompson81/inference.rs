#!/usr/bin/env python3
"""Regenerates the fixtures of tests/integration/lfm2_bidirectional_tiny.rs.

For each published LFM2 encoder this writes a tiny random checkpoint with the published config fields, tensor names and
dtypes, runs the repository's own Python code on it in F32 for prompts of a few lengths, and records what the model is
read for: the pooled embedding, ColBERT's unit vector per token, or the masked-LM logits. It then runs the same code
with one mistake at a time and records how far each moves the result; it fails when one is too close to be seen.

Repository code is run from `--remote-code <dir>/<name>`, a directory of its own holding the repository's *.py files.
Read them first: they run as you.

With `--published DIR` it reads the real checkpoints `DIR/encoder` and `DIR/colbert` in place of tiny ones, over the texts of
lfm2_embedding_parity.py, and writes a golden.json beside each for tests/integration/lfm2_published.rs.

usage: lfm2_tiny_reference.py --remote-code DIR [--only NAME]
       lfm2_tiny_reference.py --published DIR
"""

import argparse
import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from safetensors.torch import save_file

import llama_cpp_tiny_reference as llama_cpp
from llama_cpp_tiny_reference import VOCAB, norm, rand

FIXTURES = llama_cpp.ROOT / "crates/inference/tests/fixtures/lfm2_tiny"
SEED = 20261223
SHOWN_DIGITS = 6
# the least a mistake may move some value, against the 1e-2 the CUDA test allows
VISIBLE = 0.1
BF16 = torch.bfloat16
HIDDEN = 128
HEAD_DIM = 64
COLBERT_DIM = 16
PROMPT_LENGTHS = [1, 2, 9, 40]
# ids the tiny tokenizer has, fewer than the rows
TOKENS = 260

ENCODER = {
    "block_auto_adjust_ff_dim": True, "block_dim": HIDDEN, "block_ff_dim": 160, "block_ffn_dim_multiplier": 1.0,
    "block_mlp_init_scale": 1.0, "block_multiple_of": 16, "block_norm_eps": 1e-05, "block_out_init_scale": 1.0,
    "block_use_swiglu": True, "block_use_xavier_init": True, "bos_token_id": 0, "conv_L_cache": 3, "conv_bias": False,
    "conv_dim": HIDDEN, "conv_use_xavier_init": True, "dtype": "bfloat16", "eos_token_id": 1, "hidden_size": HIDDEN,
    "initializer_range": 0.02, "intermediate_size": 160, "layer_types": ["conv", "full_attention"],
    "max_position_embeddings": 512, "model_type": "lfm2", "norm_eps": 1e-05, "num_attention_heads": HIDDEN // HEAD_DIM,
    "num_heads": HIDDEN // HEAD_DIM, "num_hidden_layers": 2, "num_key_value_heads": 1, "pad_token_id": 2,
    "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}, "rope_theta": 1000000.0,
    "tie_embedding": True, "use_cache": True, "use_pos_enc": True, "vocab_size": VOCAB,
}
BASE = {"architectures": ["Lfm2BidirectionalModel"],
        "auto_map": {"AutoModel": "modeling_lfm2_bidirectional.Lfm2BidirectionalModel"}}
POOLING_FIRST = {
    "word_embedding_dimension": HIDDEN, "pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False,
    "pooling_mode_max_tokens": False, "pooling_mode_mean_sqrt_len_tokens": False,
    "pooling_mode_weightedmean_tokens": False, "pooling_mode_lasttoken": False, "include_prompt": True,
}
CASES = {
    "embedding": ENCODER | BASE | {"layer_types": ["conv", "full_attention", "conv"], "num_hidden_layers": 3},
    "colbert": ENCODER | BASE | {"disable_flash_attention": True},
    "encoder": {k: v for k, v in ENCODER.items() if k not in ("block_ff_dim", "rope_theta", "tie_embedding")} | {
        "architectures": ["Lfm2BidirectionalForMaskedLM"],
        "auto_map": BASE["auto_map"] | {"AutoModelForMaskedLM": "modeling_lfm2_bidirectional.Lfm2BidirectionalForMaskedLM"},
        "conv_dim_out": HIDDEN, "dtype": "float32", "full_attn_idxs": None, "tie_word_embeddings": True,
        "use_cache": False,
    },
}


def modules(*types):
    return [{"idx": i, "name": str(i), "path": path, "type": kind} for i, (path, kind) in enumerate(types)]


def weights(config, prefix, dtype):
    # 2/3 of the published width, rounded up to `block_multiple_of`
    ff = -(-(2 * config["intermediate_size"] // 3) // config["block_multiple_of"]) * config["block_multiple_of"]
    heads, kv = config["num_attention_heads"] * HEAD_DIM, config["num_key_value_heads"] * HEAD_DIM
    tensors = {"embed_tokens.weight": rand(VOCAB, HIDDEN, std=1.0), "embedding_norm.weight": norm(HIDDEN)}
    for i, kind in enumerate(config["layer_types"]):
        p = f"layers.{i}"
        tensors |= {
            f"{p}.operator_norm.weight": norm(HIDDEN), f"{p}.ffn_norm.weight": norm(HIDDEN),
            f"{p}.feed_forward.w1.weight": rand(ff, HIDDEN), f"{p}.feed_forward.w2.weight": rand(HIDDEN, ff),
            f"{p}.feed_forward.w3.weight": rand(ff, HIDDEN),
        }
        if kind == "conv":
            tensors |= {
                f"{p}.conv.conv.weight": rand(HIDDEN, 1, config["conv_L_cache"], std=1.0),
                f"{p}.conv.in_proj.weight": rand(3 * HIDDEN, HIDDEN), f"{p}.conv.out_proj.weight": rand(HIDDEN, HIDDEN),
            }
        else:
            tensors |= {
                f"{p}.self_attn.q_proj.weight": rand(heads, HIDDEN, std=0.4),
                f"{p}.self_attn.k_proj.weight": rand(kv, HIDDEN, std=0.4),
                f"{p}.self_attn.v_proj.weight": rand(kv, HIDDEN, std=0.4),
                f"{p}.self_attn.out_proj.weight": rand(HIDDEN, heads, std=0.4),
                f"{p}.self_attn.q_layernorm.weight": 2 * norm(HEAD_DIM),
                f"{p}.self_attn.k_layernorm.weight": norm(HEAD_DIM),
            }
    return {prefix + k: v.to(dtype).contiguous() for k, v in tensors.items()}


def write_checkpoint(out, name, config):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    prefix, dtype = ("lfm2.", torch.float32) if name == "encoder" else ("", BF16)
    save_file(weights(config, prefix, dtype), out / "model.safetensors", metadata={"format": "pt"})
    transformer = ("", "sentence_transformers.models.Transformer")
    if name == "embedding":
        (out / "1_Pooling").mkdir(exist_ok=True)
        (out / "1_Pooling/config.json").write_text(json.dumps(POOLING_FIRST, indent=1) + "\n")
        listed = modules(transformer, ("1_Pooling", "sentence_transformers.models.Pooling"))
    elif name == "colbert":
        (out / "1_Dense").mkdir(exist_ok=True)
        (out / "1_Dense/config.json").write_text(json.dumps({
            "in_features": HIDDEN, "out_features": COLBERT_DIM, "bias": False,
            "activation_function": "torch.nn.modules.linear.Identity", "use_residual": False,
        }, indent=1) + "\n")
        save_file({"linear.weight": rand(COLBERT_DIM, HIDDEN)}, out / "1_Dense/model.safetensors")
        listed = modules(transformer, ("1_Dense", "pylate.models.Dense.Dense"))
    else:
        return
    (out / "modules.json").write_text(json.dumps(listed, indent=1) + "\n")
    (out / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": 64, "do_lower_case": False}) + "\n")


def load(checkpoint, name):
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoModelForMaskedLM

    auto = AutoModelForMaskedLM if name == "encoder" else AutoModel
    model, info = auto.from_pretrained(
        checkpoint, trust_remote_code=True, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    assert not any(info.values()), info
    dense = load_file(checkpoint / "1_Dense/model.safetensors")["linear.weight"] if name == "colbert" else None

    @torch.no_grad()
    def forward(prompt):
        out = model.eval()(input_ids=torch.tensor([prompt]))
        if name == "encoder":
            return out.logits[0]
        states = out.last_hidden_state[0]
        if name == "embedding":
            return states[:1]
        return torch.nn.functional.normalize(states @ dense.float().T, dim=-1)

    return model, forward


@contextmanager
def patched(target, name, value):
    original = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, original)


def mistakes(model):
    """Each a context manager under which the reference makes one mistake."""
    import torch.nn.functional as F
    from transformers.models.lfm2 import modeling_lfm2 as lfm2

    def causal_mask(config, **kwargs):
        embeds = kwargs.get("inputs_embeds", kwargs.get("input_embeds"))
        n = embeds.shape[1]
        return torch.full((n, n), float("-inf")).triu(1)[None, None]

    def conv_with(kernel, left):
        def forward(self, hidden_states, *args, **kwargs):
            b, c, x = self.in_proj(hidden_states).transpose(-1, -2).chunk(3, dim=-2)
            taps = kernel(self.conv.weight)
            padded = F.pad(b * x, (left, taps.shape[-1] - 1 - left))
            y = c * F.conv1d(padded, taps, groups=taps.shape[0])
            return self.out_proj(y.transpose(-1, -2))
        return forward

    def adjacent_rope(q, k, cos, sin, unsqueeze_dim=1, **_):
        half = cos.shape[-1] // 2
        cos, sin = (t[..., :half].repeat_interleave(2, -1).unsqueeze(unsqueeze_dim) for t in (cos, sin))
        turn = lambda x: torch.stack((-x[..., 1::2], x[..., ::2]), -1).flatten(-2)
        return q * cos + turn(q) * sin, k * cos + turn(k) * sin

    conv, attention = lfm2.Lfm2ShortConv, lfm2.Lfm2Attention
    base = getattr(model, "lfm2", model)
    norms = [m for m in base.modules() if isinstance(m, attention)]

    @contextmanager
    def without_qk_norm():
        kept = [(m.q_layernorm, m.k_layernorm) for m in norms]
        for m in norms:
            m.q_layernorm = m.k_layernorm = torch.nn.Identity()
        yield
        for m, (q, k) in zip(norms, kept):
            m.q_layernorm, m.k_layernorm = q, k

    return {
        "causal attention": lambda: patched(lfm2, "create_causal_mask", causal_mask),
        "causal convolution": lambda: patched(conv, "forward", conv_with(lambda w: w, 2)),
        "flipped convolution": lambda: patched(conv, "forward", conv_with(lambda w: w.flip(-1), 1)),
        "no q and k norms": without_qk_norm,
        "adjacent RoPE pairs": lambda: patched(lfm2, "apply_rotary_pos_emb", adjacent_rope),
    }


def published(root):
    from transformers import AutoTokenizer

    from lfm2_embedding_parity import TEXTS

    for name in ("encoder", "colbert"):
        checkpoint = root / name
        settings = checkpoint / "sentence_bert_config.json"
        longest = json.loads(settings.read_text())["max_seq_length"] if settings.exists() else None
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        prompts = [tokenizer(text, truncation=longest is not None, max_length=longest).input_ids for text in TEXTS]
        _, forward = load(checkpoint, name)
        rows = [sorted({0, len(p) // 2, len(p) - 1}) for p in prompts]
        outputs = [forward(p)[r].tolist() for p, r in zip(prompts, rows)]
        golden = {"prompts": prompts, "rows": rows, "outputs": outputs, "wrong": {}}
        (checkpoint / "golden.json").write_text(json.dumps(golden))
        print(f"{name}: {len(prompts)} prompts of {min(map(len, prompts))} to {max(map(len, prompts))} tokens")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--remote-code", type=Path)
    source.add_argument("--published", type=Path)
    parser.add_argument("--only", choices=CASES)
    args = parser.parse_args()
    if args.published:
        return published(args.published)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    llama_cpp.write_tokenizer(FIXTURES)
    hidden = []
    for name, config in CASES.items():
        if args.only not in (None, name):
            continue
        torch.manual_seed(SEED)
        out = FIXTURES / name
        write_checkpoint(out, name, config)
        prompts = [torch.randint(len(llama_cpp.SPECIALS), TOKENS, (n,)).tolist() for n in PROMPT_LENGTHS]
        with tempfile.TemporaryDirectory() as work:
            # a directory name is the module name transformers gives the remote code
            checkpoint = Path(work) / f"lfm2_{name}"
            shutil.copytree(out, checkpoint)
            for file in (args.remote_code / name).glob("*.py"):
                shutil.copy(file, checkpoint)
            model, forward = load(checkpoint, name)
            outputs = [forward(prompt) for prompt in prompts]
            wrong = {}
            for mistake, context in mistakes(model).items():
                with context():
                    wrong[mistake] = max((forward(p) - o).abs().max().item() for p, o in zip(prompts, outputs))
        largest = max(o.abs().max().item() for o in outputs)
        hidden += [f"{name}: {mistake} moves the output by {by:.3g}" for mistake, by in wrong.items() if by < VISIBLE]
        # a row of logits is a vocabulary wide, so only the ends and the middle are kept
        rows = [sorted({0, len(p) // 2, len(p) - 1}) if name == "encoder" else range(len(o))
                for p, o in zip(prompts, outputs)]
        (out / "golden.json").write_text(json.dumps({
            "prompts": prompts, "rows": [list(r) for r in rows],
            "outputs": [[[round(x, SHOWN_DIGITS) for x in o[r].tolist()] for r in rs] for o, rs in zip(outputs, rows)],
            "wrong": {mistake: round(by, SHOWN_DIGITS) for mistake, by in wrong.items()},
        }) + "\n")
        size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
        print(f"{name}: largest value {largest:.3g}, {size} bytes, off by {({k: round(v, 3) for k, v in wrong.items()})}")
    sys.exit("\n".join(hidden))


if __name__ == "__main__":
    main()
