#!/usr/bin/env python3
"""Regenerates the fixture of tests/integration/fish_drama3_tiny.rs from llama.cpp, Drama 3's reference in the open.

Writes a tiny checkpoint with the published tensor names and weights the test draws again, converts it with llama.cpp's
own convert_hf_to_gguf.py, and records what llama.cpp computes on the CPU for a few texts, with and without a clip: the
clip's codes, what the backbone leaves before each frame, what two of the tower's layers leave of every row, the codes
drawn, how the backbone reads them, and the samples. The two GGUFs are recorded as names, shapes and checksums, which the
test's own copy of them is held to. The published weights are in a format of their own, so the GGUFs are all we load.

The encoder's transformers are stored in F32 rather than the converter's F16, whose products llama.cpp rounds. The
decoder's convolutions have to stay F16, so the samples agree to about 1e-3.

usage: fish_drama3_reference.py <llama.cpp checkout> <its build dir> [--keep <dir>]
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import fish_s2_reference as fish_s2
import llama_cpp_tiny_reference as llama_cpp
import numpy as np
import torch
from safetensors.torch import save_file
from speech_reference import clip, draw, fan_in_scale, rounded

FIXTURES = llama_cpp.ROOT / "crates/inference/tests/fixtures/fish_drama3_tiny"
SPECIALS = [*fish_s2.SPECIALS, "<|speaker:0|>", "<|speaker:1|>"]
QWEN35_SPLIT = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+"
                "[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")
CODES, CODEBOOKS, SHARED = fish_s2.CODES, fish_s2.CODEBOOKS, 4
SEMANTIC = len(SPECIALS) + 256 + len(fish_s2.MERGES)
VOCAB = SEMANTIC + CODES + 3
WIDTH, CONTEXT = 32, 512
# llama.cpp turns 64 features of a head whatever its width
TOWER_HEAD = 72
LINEAR = {"keys": 2, "key": 8, "values": 4, "value": 8}
# as wide as the block quants need
EXPERTS, EXPERT_FF, SHARED_FF = 6, 32, 20
CONFIG = {
    "architectures": ["FishOmniModel"], "model_type": "fish_omni", "dtype": "bfloat16", "audio_encoder_config": None,
    "semantic_start_token_id": SEMANTIC, "semantic_end_token_id": SEMANTIC + CODES - 1, "eos_token_id": 2,
    "pad_token_id": 3, "speech_template_version": "reference-bracket-v1",
    "text_config": {
        "model_type": "fish_omni_text", "vocab_size": VOCAB, "hidden_size": WIDTH, "num_hidden_layers": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 24, "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": LINEAR["key"], "linear_num_key_heads": LINEAR["keys"],
        "linear_value_head_dim": LINEAR["value"], "linear_num_value_heads": LINEAR["values"], "num_experts": EXPERTS,
        "num_experts_per_tok": 2, "moe_intermediate_size": EXPERT_FF, "shared_expert_intermediate_size": SHARED_FF,
        "intermediate_size": EXPERT_FF, "hidden_act": "silu", "max_position_embeddings": CONTEXT, "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "rope_parameters": {"partial_rotary_factor": 0.5, "mrope_section": [2, 2, 2], "rope_theta": 10000000.0,
                            "rope_type": "default"},
    },
    "audio_decoder_config": {
        "model_type": "fish_qwen3_audio_decoder", "decoder_type": "codebook_mtp_shared", "dim": WIDTH, "n_layer": SHARED,
        "n_head": 2, "n_local_heads": 1, "head_dim": TOWER_HEAD, "intermediate_size": 40, "norm_eps": 1e-6,
        "rope_base": 10000000.0, "vocab_size": CODES, "num_codebooks": CODEBOOKS, "text_dim": WIDTH,
        "shared_enrichment_layers": SHARED,
    },
}
CLIP = {"rate": fish_s2.RATE, "seed": 900, "text": "the tide", "segments": [[30000, 0.4], [20000, 0.05], [25000, 0.7]]}
SAID = [
    {"text": "in the winter", "seed": 4, "frames": 60, "clip": False},
    {"text": "<|speaker:1|>there, then", "seed": 11, "frames": 5, "clip": False},
    {"text": "the inner thin tin", "seed": 15, "frames": 80, "clip": True},
]
STRIDES = {"rows": 3, "logits": 397, "tower": 7, "speech": 61}
# these tokens' rows of the head are longer, so the draws fall on a few codes, repeat them, and reach the end
LOUD = [[row, 2.5] for row in range(SEMANTIC + 40, SEMANTIC + 4000, 331)] + [[2, 1.3]]
LOUD_NAME = "lm_head.weight"


def weights():
    text, audio = CONFIG["text_config"], CONFIG["audio_decoder_config"]
    t = {}

    def linear(name, out, into, gain=1.0):
        t[f"{name}.weight"] = ((out, into), fan_in_scale((out, into), gain))

    # stored around zero, as everything the converter adds one to
    def norm(name, width):
        t[f"{name}.weight"] = ((width,), 0.4)

    model = "model.language_model"
    t["lm_head.weight"] = ((VOCAB, WIDTH), 1.0)
    t[f"{model}.embed_tokens.weight"] = ((VOCAB, WIDTH), 1.0)
    norm(f"{model}.norm", WIDTH)
    for i, kind in enumerate(text["layer_types"]):
        p = f"{model}.layers.{i}"
        norm(f"{p}.input_layernorm", WIDTH)
        norm(f"{p}.post_attention_layernorm", WIDTH)
        if kind == "full_attention":
            heads, kv, head = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
            # the query's projection holds the gate
            for name, out in {"q_proj": 2 * heads * head, "k_proj": kv * head, "v_proj": kv * head}.items():
                linear(f"{p}.self_attn.{name}", out, WIDTH)
            linear(f"{p}.self_attn.o_proj", WIDTH, heads * head)
            norm(f"{p}.self_attn.q_norm", head)
            norm(f"{p}.self_attn.k_norm", head)
        else:
            keys, values = LINEAR["keys"] * LINEAR["key"], LINEAR["values"] * LINEAR["value"]
            a = f"{p}.linear_attn"
            linear(f"{a}.in_proj_qkv", 2 * keys + values, WIDTH)
            linear(f"{a}.in_proj_z", values, WIDTH)
            linear(f"{a}.in_proj_a", LINEAR["values"], WIDTH)
            linear(f"{a}.in_proj_b", LINEAR["values"], WIDTH)
            linear(f"{a}.out_proj", WIDTH, values)
            t[f"{a}.conv1d.weight"] = ((2 * keys + values, 1, 4), 0.8)
            t[f"{a}.A_log"] = ((LINEAR["values"],), 1.0)
            t[f"{a}.dt_bias"] = ((LINEAR["values"],), 1.0)
            t[f"{a}.norm.weight"] = ((LINEAR["value"],), 1.5)
        linear(f"{p}.mlp.gate", EXPERTS, WIDTH, 2.0)
        linear(f"{p}.mlp.shared_expert_gate", 1, WIDTH)
        for part, ff in [(f"experts.{e}", EXPERT_FF) for e in range(EXPERTS)] + [("shared_expert", SHARED_FF)]:
            linear(f"{p}.mlp.{part}.gate_proj", ff, WIDTH)
            linear(f"{p}.mlp.{part}.up_proj", ff, WIDTH)
            linear(f"{p}.mlp.{part}.down_proj", WIDTH, ff)

    t["audio_decoder.codebook_embeddings.weight"] = ((CODEBOOKS * CODES, WIDTH), 1.0)
    heads, kv, head = audio["n_head"], audio["n_local_heads"], audio["head_dim"]
    names = [(f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding") for i in range(SHARED)]
    names += [(f"audio_decoder_mtp.layers.{i}", "codebook_embedding") for i in range(CODEBOOKS - 1)]
    for p, table in names:
        t[f"{p}.{table}.weight"] = ((CODES, WIDTH), 1.0)
        for name in ["enorm", "hnorm", "final_layernorm"]:
            norm(f"{p}.{name}", WIDTH)
        linear(f"{p}.eh_proj", WIDTH, 2 * WIDTH)
        block = f"{p}.transformer_layer"
        for name in ["attention_norm", "ffn_norm"]:
            norm(f"{block}.{name}", WIDTH)
        linear(f"{block}.attention.wqkv", 2 * (heads + kv) * head, WIDTH)
        linear(f"{block}.attention.wo", WIDTH, heads * head)
        for name in ["q_norm", "k_norm"]:
            norm(f"{block}.attention.{name}", head)
        for name, (out, into) in {"w1": (40, WIDTH), "w2": (WIDTH, 40), "w3": (40, WIDTH)}.items():
            linear(f"{block}.feed_forward.{name}", out, into)
    for i in range(CODEBOOKS - 1):
        t[f"audio_decoder_mtp.heads.{i}.weight"] = ((CODES, WIDTH), 1.0)
    return t


def tokenizer():
    out = fish_s2.tokenizer()
    vocab = {token: i for i, token in enumerate(SPECIALS)}
    for token in list(out["model"]["vocab"])[len(fish_s2.SPECIALS):]:
        vocab[token] = len(vocab)
    out["model"]["vocab"] = vocab
    out["added_tokens"] = [fish_s2.added(i, token) for i, token in enumerate(SPECIALS)]
    out["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = QWEN35_SPLIT
    return out


def write(out, tensors, codec):
    out.mkdir()
    (out / "config.json").write_text(json.dumps(CONFIG))
    whole = tokenizer()
    whole["added_tokens"] += [fish_s2.added(SEMANTIC + i, f"<|semantic:{i}|>") for i in range(CODES)]
    (out / "tokenizer.json").write_text(json.dumps(whole))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "eos_token": SPECIALS[2], "pad_token": SPECIALS[3],
        "clean_up_tokenization_spaces": False}))
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    torch.save(codec, out / "codec.pth")


class Reference:
    """llama.cpp's program over a pair, compiled in `work`."""

    def __init__(self, llama, libs, work, pair):
        self.work, self.pair = work, pair
        self.program = work / "speak"
        subprocess.run(
            ["g++", "-std=c++17", llama_cpp.ROOT / "scripts/llama_cpp_fish_drama3.cpp", f"-I{llama}/include",
             f"-I{llama}/ggml/include", f"-I{llama}/tools/mtmd", f"-L{libs}", f"-Wl,-rpath,{libs}", "-lmtmd", "-lllama",
             "-lggml", "-lggml-base", "-o", self.program], check=True)

    def say(self, said, heard):
        """What the fixture keeps of `said`, and the codes of the clip."""
        out = self.work / f"said{said['seed']}"
        out.mkdir()
        command = [self.program, *self.pair, out, CONTEXT, said["frames"], said["seed"], said["text"]]
        if said["clip"]:
            wav = self.work / "clip.f32"
            heard.numpy().tofile(wav)
            command += [wav, CLIP["text"]]
        done = subprocess.run([str(x) for x in command], capture_output=True, text=True, check=False)
        if done.returncode:
            sys.exit(f"llama.cpp failed:\n{done.stderr}")
        read = {path.stem: np.fromfile(path, np.int32 if path.suffix == ".i32" else np.float32)
                for path in out.iterdir()}
        logits = read["logits"].reshape(-1, VOCAB)
        band = np.concatenate([logits[:, 2:3], logits[:, SEMANTIC:SEMANTIC + CODES]], 1)
        codes = read["codes"].reshape(-1, CODEBOOKS)
        print(f"{said['text']!r}: {done.stdout.strip()}, {len(read['tower12']) // WIDTH} rows in the tower, up to "
              f"{np.abs(read['speech']).max()}, logits from {band.min()} to {band.max()}, first codes "
              f"{codes[:, 0].tolist()[:40]}, a frame {codes[-1].tolist()}", flush=True)

        def kept(name, stride):
            return rounded(torch.from_numpy(np.array(read[name])), stride)

        return said | {
            "len": len(read["speech"]), "states": kept("states", STRIDES["rows"]),
            "logits": rounded(torch.from_numpy(band.flatten()), STRIDES["logits"]), "codes": codes.flatten().tolist(),
            "shared": kept("tower3", STRIDES["tower"]), "tower": kept("tower12", STRIDES["tower"]),
            "rows": kept("rows", STRIDES["rows"]), "speech": kept("speech", STRIDES["speech"]),
        }, read["clip"].tolist() if said["clip"] else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("llama_cpp", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--keep", type=Path, help="leaves the checkpoint and the GGUFs here")
    args = parser.parse_args()
    llama, libs = args.llama_cpp.resolve(), args.build.resolve() / "bin"
    listed, tensors = draw(weights(), 1)
    for row, by in LOUD:
        tensors[LOUD_NAME][row] *= by
    codec_listed, codec = draw(fish_s2.codec_weights(), 1 + len(listed))
    with tempfile.TemporaryDirectory() as work:
        work = args.keep or Path(work)
        write(work / "checkpoint", tensors, codec)
        pair = fish_s2.convert(llama, work / "checkpoint", work, "qwen35")
        reference = Reference(llama, libs, work, pair)
        said, codes = [], None
        for script in SAID:
            out, heard = reference.say(script, clip(CLIP["segments"], CLIP["seed"]))
            said.append(out)
            codes = heard or codes
        golden = {"config": CONFIG, "weights": listed, "loud": LOUD, "codec_weights": codec_listed,
                  "clip": CLIP | {"codes": codes}, "strides": STRIDES, "said": said,
                  "gguf": [{"metadata": fish_s2.metadata(path), "tensors": fish_s2.checksums(path)} for path in pair]}
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "tokenizer.json").write_text(json.dumps(tokenizer(), separators=(",", ":")) + "\n")
    (FIXTURES / "golden.json").write_text(json.dumps(golden, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
