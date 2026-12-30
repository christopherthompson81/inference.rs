#!/usr/bin/env python3
"""Regenerates the fixture of tests/integration/fish_s2_tiny.rs from llama.cpp, Fish Audio S2 Pro's reference in the open.

Writes a tiny checkpoint in the published layout with weights the test draws again, converts it with llama.cpp's own
convert_hf_to_gguf.py, and records what llama.cpp computes on the CPU for a few texts, with and without a clip: the
clip's codes, what the backbone leaves before each frame, a frame's codes and how the backbone reads them, and the
samples. The two GGUFs are recorded as names, shapes and checksums, which the test's own copy of them is held to.

The encoder's transformers are stored in F32 rather than the converter's F16, whose products llama.cpp rounds. The
decoder's convolutions have to stay F16, so the samples agree to about 1e-3.

With --published it writes `speech.json` for the published model into a directory that holds its files and, in `gguf`, a
pair llama.cpp's converter made: what tests/integration/speech_published.rs reads. Store the pair in F32 (the mmproj's
decoder kernels aside), or llama.cpp rounds what the weights multiply. The clip should be a synthetic voice.

usage: fish_s2_reference.py <llama.cpp checkout> <its build dir> [--keep <dir>]
       fish_s2_reference.py <llama.cpp checkout> <its build dir> --published <dir> --clip <wav> --clip-text <text>
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import llama_cpp_tiny_reference as llama_cpp
import numpy as np
import torch
from safetensors.torch import save_file
from speech_reference import clip, draw, fan_in_scale, rounded

FIXTURES = llama_cpp.ROOT / "crates/inference/tests/fixtures/fish_s2_tiny"
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>", "<|voice|>"]
QWEN2_SPLIT = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|"
               "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")
MERGES = [("t", "h"), ("th", "e"), ("i", "n"), ("e", "r"), ("\u0120", "t")]
CODES, RESIDUAL, CODEBOOKS = 4096, 1024, 10
SEMANTIC = len(SPECIALS) + 256 + len(MERGES)
VOCAB = SEMANTIC + CODES + 3
WIDTH, CONTEXT = 32, 512
CONFIG = {
    "model_type": "fish_qwen3_omni", "dtype": "bfloat16",
    "semantic_start_token_id": SEMANTIC, "semantic_end_token_id": SEMANTIC + CODES - 1, "eos_token_id": 2,
    "pad_token_id": 3,
    "text_config": {
        "model_type": "fish_qwen3", "dim": WIDTH, "n_layer": 2, "n_head": 4, "n_local_heads": 2, "head_dim": 16,
        "intermediate_size": 48, "norm_eps": 1e-6, "rope_base": 1000000, "max_seq_len": CONTEXT, "vocab_size": VOCAB,
        "tie_word_embeddings": True, "attention_qk_norm": True,
    },
    "audio_decoder_config": {
        "model_type": "fish_qwen3_audio_decoder", "dim": WIDTH, "n_layer": 2, "n_head": 4, "n_local_heads": 2,
        "head_dim": 16, "intermediate_size": 40, "norm_eps": 1e-6, "rope_base": 1000000, "max_seq_len": CODEBOOKS + 1,
        "vocab_size": CODES, "num_codebooks": CODEBOOKS, "text_dim": WIDTH, "attention_qk_norm": False,
        "tie_word_embeddings": False,
    },
}
# the codec's transformers have 16 heads of 64 whatever the width, and its strides are the published ones
CODEC_WIDTH, CODEC_FF, CODEC_INNER = 16, 24, 1024
ENCODER = [4, 6, 8, 12, CODEC_WIDTH]
ENCODER_KERNELS = [4, 8, 16, 16]
DECODER = [24, 12, 8, 6, 4]
DECODER_KERNELS = [16, 16, 8, 4]
RATE = 44100
# longer than the 6 s that the codec's transformers look back
CLIP = {"rate": RATE, "seed": 900, "text": "the tide", "segments": [[150000, 0.4], [120000, 0.05], [175000, 0.7]]}
SAID = [
    {"text": "in the winter", "seed": 3, "frames": 60, "clip": False},
    {"text": "<|speaker:1|>there, then", "seed": 11, "frames": 5, "clip": False},
    {"text": "the inner thin tin", "seed": 15, "frames": 230, "clip": True},
]
STRIDES = {"rows": 3, "logits": 397, "speech": 61}
# these tokens' rows are longer, so the draws fall on a few codes, repeat them, and reach the end
LAST_GAIN = 0.1
PUBLISHED = [
    {"text": "The tide turns twice a day, and the boats wait for it.", "seed": 7, "frames": 24, "clip": False},
    {"text": "[whisper] Das Wasser steigt.", "seed": 8, "frames": 16, "clip": False},
    {"text": "We leave when the water is high enough.", "seed": 9, "frames": 24, "clip": True},
]
PUBLISHED_STRIDES = {"rows": 61, "logits": 97, "speech": 61}
PUBLISHED_CONTEXT = 2048
LOUD = [[row, 3.0] for row in range(SEMANTIC + 40, SEMANTIC + 4000, 331)] + [[2, 2.0]]


def decoder_layers(prefix, c, layers, qk_norm):
    width, ff = c["dim"], c["intermediate_size"]
    heads, kv, head = c["n_head"], c["n_local_heads"], c["head_dim"]
    t = {}
    for i in range(layers):
        p = f"{prefix}.layers.{i}"
        shapes = {"attention.wqkv": ((heads + 2 * kv) * head, width), "attention.wo": (width, heads * head),
                  "feed_forward.w1": (ff, width), "feed_forward.w2": (width, ff), "feed_forward.w3": (ff, width)}
        t |= {f"{p}.{name}.weight": (shape, fan_in_scale(shape)) for name, shape in shapes.items()}
        t |= {f"{p}.{name}.weight": ((width,), 1.5) for name in ["attention_norm", "ffn_norm"]}
        if qk_norm:
            t |= {f"{p}.attention.{name}.weight": ((head,), 1.5) for name in ["q_norm", "k_norm"]}
    return t


def weights():
    text, audio = CONFIG["text_config"], CONFIG["audio_decoder_config"]
    return {
        "text_model.model.embeddings.weight": ((VOCAB, WIDTH), 1.0),
        "text_model.model.norm.weight": ((WIDTH,), 0.6),
        **decoder_layers("text_model.model", text, text["n_layer"], True),
        "audio_decoder.codebook_embeddings.weight": ((CODEBOOKS * CODES, WIDTH), 1.0),
        "audio_decoder.embeddings.weight": ((CODES, WIDTH), 1.0),
        "audio_decoder.norm.weight": ((WIDTH,), 1.5),
        "audio_decoder.output.weight": ((CODES, WIDTH), 1.0),
        **decoder_layers("audio_decoder", audio, audio["n_layer"], False),
    }


def codec_weights():
    t = {}

    def conv(name, out, into, kernel):
        t[f"{name}.conv.bias"] = ((out,), 0.1)
        t[f"{name}.conv.parametrizations.weight.original0"] = ((out, 1, 1), 1.5)
        t[f"{name}.conv.parametrizations.weight.original1"] = ((out, into, kernel), 1.0)

    def upsample(name, out, into, kernel):
        conv(name, out, into, kernel)
        t[f"{name}.conv.parametrizations.weight.original0"] = ((into, 1, 1), 1.5)
        t[f"{name}.conv.parametrizations.weight.original1"] = ((into, out, kernel), 1.0)

    def snake(name, width):
        t[f"{name}.alpha"] = ((1, width, 1), 1.0)

    def units(prefix, first, width):
        for i in range(3):
            unit = f"{prefix}.{first + i}.block"
            snake(f"{unit}.0", width)
            conv(f"{unit}.1", width, width, 7)
            snake(f"{unit}.2", width)
            conv(f"{unit}.3", width, width, 1)

    def transformer(prefix, layers):
        width = CODEC_WIDTH
        for i in range(layers):
            p = f"{prefix}.layers.{i}"
            shapes = {"attention.wqkv": (3 * CODEC_INNER, width), "attention.wo": (width, CODEC_INNER),
                      "feed_forward.w1": (CODEC_FF, width), "feed_forward.w2": (width, CODEC_FF),
                      "feed_forward.w3": (CODEC_FF, width)}
            t.update({f"{p}.{name}.weight": (shape, fan_in_scale(shape)) for name, shape in shapes.items()})
            t.update({f"{p}.{name}": ((width,), scale) for name, scale in {
                "attention_norm.weight": 1.5, "ffn_norm.weight": 1.5, "attention_layer_scale.gamma": 0.7,
                "ffn_layer_scale.gamma": 0.7}.items()})
        t[f"{prefix}.norm.weight"] = ((width,), 1.5)

    def convnext(name, width):
        t[f"{name}.dwconv.conv.weight"] = ((width, 1, 7), 0.6)
        t[f"{name}.dwconv.conv.bias"] = ((width,), 0.1)
        t[f"{name}.norm.weight"], t[f"{name}.norm.bias"] = ((width,), 1.5), ((width,), 0.1)
        for part, shape in {"pwconv1": (4 * width, width), "pwconv2": (width, 4 * width)}.items():
            t[f"{name}.{part}.weight"], t[f"{name}.{part}.bias"] = (shape, fan_in_scale(shape)), ((shape[0],), 0.1)
        t[f"{name}.gamma"] = ((width,), 0.7)

    conv("encoder.block.0", ENCODER[0], 1, 7)
    for i, (into, out, kernel) in enumerate(zip(ENCODER, ENCODER[1:], ENCODER_KERNELS)):
        block = f"encoder.block.{i + 1}.block"
        units(block, 0, into)
        snake(f"{block}.3", into)
        conv(f"{block}.4", out, into, kernel)
    transformer("encoder.block.4.block.5", 4)
    snake("encoder.block.5", CODEC_WIDTH)
    conv("encoder.block.6", CODEC_WIDTH, CODEC_WIDTH, 3)
    for i in range(2):
        for side in ["downsample", "upsample"]:
            name = f"quantizer.{side}.{i}"
            t[f"{name}.0.conv.weight"] = ((CODEC_WIDTH, CODEC_WIDTH, 2), 0.35)
            t[f"{name}.0.conv.bias"] = ((CODEC_WIDTH,), 0.1)
            convnext(f"{name}.1", CODEC_WIDTH)
    transformer("quantizer.pre_module", 8)
    transformer("quantizer.post_module", 8)
    quantizers = {"quantizer.semantic_quantizer.quantizers.0": CODES}
    quantizers |= {f"quantizer.quantizer.quantizers.{i}": RESIDUAL for i in range(CODEBOOKS - 1)}
    for name, codes in quantizers.items():
        t[f"{name}.codebook.weight"] = ((codes, 8), 1.0)
        for side, (out, into) in {"in_proj": (8, CODEC_WIDTH), "out_proj": (CODEC_WIDTH, 8)}.items():
            t[f"{name}.{side}.weight_g"], t[f"{name}.{side}.weight_v"] = ((out, 1, 1), 1.0), ((out, into, 1), 1.0)
            t[f"{name}.{side}.bias"] = ((out,), 0.1)
    conv("decoder.model.0", DECODER[0], CODEC_WIDTH, 7)
    for i, (into, out, kernel) in enumerate(zip(DECODER, DECODER[1:], DECODER_KERNELS)):
        block = f"decoder.model.{i + 1}.block"
        snake(f"{block}.0", into)
        upsample(f"{block}.1", out, into, kernel)
        units(block, 2, out)
    snake("decoder.model.5", DECODER[-1])
    conv("decoder.model.6", 1, DECODER[-1], 7)
    # no sample near the edge of the last tanh
    t["decoder.model.6.conv.parametrizations.weight.original0"] = ((1, 1, 1), LAST_GAIN)
    return t


def tokenizer():
    vocab = {token: i for i, token in enumerate(SPECIALS)}
    for token in [*llama_cpp.byte_symbols(), *("".join(pair) for pair in MERGES)]:
        vocab[token] = len(vocab)
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    split = {"type": "Split", "pattern": {"Regex": QWEN2_SPLIT}, "behavior": "Isolated", "invert": False}
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [added(i, token) for i, token in enumerate(SPECIALS)], "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [split, byte_level]}, "post_processor": None,
        "decoder": byte_level,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": [" ".join(pair) for pair in MERGES]},
    }


def added(i, token):
    return {"id": i, "content": token, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
            "special": True}


def write(out, tensors, codec):
    out.mkdir()
    (out / "config.json").write_text(json.dumps(CONFIG))
    # the test adds the semantic tokens itself
    whole = tokenizer()
    whole["added_tokens"] += [added(SEMANTIC + i, f"<|semantic:{i}|>") for i in range(CODES)]
    (out / "tokenizer.json").write_text(json.dumps(whole))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "eos_token": SPECIALS[2], "pad_token": SPECIALS[3],
        "clean_up_tokenization_spaces": False}))
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    torch.save(codec, out / "codec.pth")


def convert(llama, checkpoint, work, pre="qwen2"):
    sys.path[:0] = [str(llama), str(llama / "gguf-py")]
    import gguf
    from conversion.drama3 import Drama3MmprojModel

    forced = Drama3MmprojModel.tensor_force_quant

    def force(self, name, new_name, bid, n_dims):
        if new_name.startswith("a.blk."):
            return gguf.GGMLQuantizationType.F32
        return forced(self, name, new_name, bid, n_dims)

    Drama3MmprojModel.tensor_force_quant = force
    text, mmproj = work / "text.gguf", work / "mmproj-text.gguf"
    llama_cpp.convert(llama, checkpoint, pre, text, outtype="f32")
    llama_cpp.convert(llama, checkpoint, pre, mmproj, outtype="f32", flags=["--mmproj"])
    return text, mmproj


def checksums(path):
    """Each tensor's shape and type, and its values' sum with weights that tell places apart."""
    import gguf

    out = {}
    for t in gguf.GGUFReader(path).tensors:
        values = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float64).flatten()
        places = 1 + np.arange(len(values), dtype=np.float64) % 251
        shape = [int(n) for n in reversed(t.shape)]
        out[t.name] = [shape, t.tensor_type.name, round(float((values * places).sum()), 4)]
    return out


def metadata(path):
    """The scalars of its metadata as [type, value]."""
    import gguf

    fields = gguf.GGUFReader(path).fields.items()
    return {name: [field.types[0].name, field.contents()] for name, field in fields
            if not name.startswith("GGUF.") and field.types[0] != gguf.GGUFValueType.ARRAY}


class Reference:
    """llama.cpp's program over a pair, compiled in `work`."""

    def __init__(self, llama, libs, work, pair, config, context):
        self.work, self.pair, self.context = work, pair, context
        self.vocab, self.end = config["text_config"]["vocab_size"], config["eos_token_id"]
        self.semantic, self.codes = config["semantic_start_token_id"], config["audio_decoder_config"]["vocab_size"]
        self.program = work / "speak"
        subprocess.run(
            ["g++", "-std=c++17", llama_cpp.ROOT / "scripts/llama_cpp_fish_s2.cpp", f"-I{llama}/include",
             f"-I{llama}/ggml/include", f"-I{llama}/tools/mtmd", f"-L{libs}", f"-Wl,-rpath,{libs}", "-lmtmd", "-lllama",
             "-lggml", "-lggml-base", "-o", self.program], check=True)

    def say(self, said, heard, heard_text, strides):
        """What the fixture keeps of `said`, and the codes of the clip."""
        out = self.work / f"said{said['seed']}"
        out.mkdir()
        command = [self.program, *self.pair, out, self.context, said["frames"], said["seed"], said["text"]]
        if said["clip"]:
            wav = self.work / "clip.f32"
            heard.numpy().tofile(wav)
            command += [wav, heard_text]
        done = subprocess.run([str(x) for x in command], capture_output=True, text=True, check=False)
        if done.returncode:
            sys.exit(f"llama.cpp failed:\n{done.stderr}")
        read = {path.stem: np.fromfile(path, np.int32 if path.suffix == ".i32" else np.float32)
                for path in out.iterdir()}
        logits = read["logits"].reshape(-1, self.vocab)
        band = np.concatenate([logits[:, self.end:self.end + 1],
                               logits[:, self.semantic:self.semantic + self.codes]], 1)
        print(f"{said['text']!r}: {done.stdout.strip()}, up to {np.abs(read['speech']).max()}, logits from {band.min()} "
              f"to {band.max()}, the likeliest {band.argmax(1).tolist()[:30]}", flush=True)
        kept = lambda name, stride: rounded(torch.from_numpy(np.array(read[name])), stride)
        return said | {
            "len": len(read["speech"]), "states": kept("states", strides["rows"]),
            "logits": rounded(torch.from_numpy(band.flatten()), strides["logits"]), "codes": read["codes"].tolist(),
            "rows": kept("rows", strides["rows"]), "speech": kept("speech", strides["speech"]),
        }, read["clip"].tolist() if said["clip"] else None


def published(args, llama, libs, work):
    import soundfile
    import torchaudio

    config = json.loads((args.published / "config.json").read_text())
    pair = sorted((args.published / "gguf").glob("*.gguf"), key=lambda path: path.name.startswith("mmproj"))
    samples, rate = soundfile.read(args.clip, dtype="float32", always_2d=True)
    samples = torchaudio.functional.resample(torch.from_numpy(samples).mean(1), rate, RATE)
    reference = Reference(llama, libs, work, pair, config, PUBLISHED_CONTEXT)
    said, codes = [], None
    for script in PUBLISHED:
        out, heard = reference.say(script, samples, args.clip_text, PUBLISHED_STRIDES)
        said.append(out)
        codes = heard or codes
    clip = {"samples": samples.tolist(), "rate": RATE, "text": args.clip_text, "codes": codes}
    (args.published / "speech.json").write_text(json.dumps({"clip": clip, "strides": PUBLISHED_STRIDES, "said": said}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("llama_cpp", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--published", type=Path)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--clip-text", default="")
    parser.add_argument("--keep", type=Path, help="leaves the checkpoint and the GGUFs here")
    args = parser.parse_args()
    llama, libs = args.llama_cpp.resolve(), args.build.resolve() / "bin"
    if args.published:
        with tempfile.TemporaryDirectory() as work:
            return published(args, llama, libs, Path(work))
    listed, tensors = draw(weights(), 1)
    for row, by in LOUD:
        tensors["text_model.model.embeddings.weight"][row] *= by
    codec_listed, codec = draw(codec_weights(), 1 + len(listed))
    with tempfile.TemporaryDirectory() as work:
        work = args.keep or Path(work)
        write(work / "checkpoint", tensors, codec)
        pair = convert(llama, work / "checkpoint", work)
        reference = Reference(llama, libs, work, pair, CONFIG, CONTEXT)
        said, codes = [], None
        for script in SAID:
            out, heard = reference.say(script, clip(CLIP["segments"], CLIP["seed"]), CLIP["text"], STRIDES)
            said.append(out)
            codes = heard or codes
        golden = {"config": CONFIG, "weights": listed, "loud": LOUD, "codec_weights": codec_listed,
                  "clip": CLIP | {"codes": codes}, "strides": STRIDES, "said": said,
                  "gguf": [{"metadata": metadata(path), "tensors": checksums(path)} for path in pair]}
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "tokenizer.json").write_text(json.dumps(tokenizer(), separators=(",", ":")) + "\n")
    (FIXTURES / "golden.json").write_text(json.dumps(golden, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
