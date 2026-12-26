#!/usr/bin/env python3
"""Regenerates tests/fixtures/nemochonk_tiny/native: a tiny random NemoChonk as Mistral publishes one, down to
`tekken.json`, and the GGUFs llama.cpp's converter writes from it, for hf_convert's reference tests.

The checkpoint is what nemochonk_tiny_reference.py's are not: most matrices outside the experts are FP8 with a scale for
every 32 columns, one scale is left beside a BF16 weight as in the released Nano, it lies in two shards, and its
vocabulary is Mistral's own. llama.cpp keeps no FP8 in blocks, so both converters write BF16.

It also writes published/{nano,flash}_gguf.txt: the tensors the converter would give the released checkpoints, read from
the headers in published/*_tensors.txt over files that hold nothing.

Needs mistral_common, torch and llama.cpp's requirements; the checkout (MIT) is only read.

usage: nemochonk_gguf_reference.py <llama.cpp checkout>
"""

import argparse
import base64
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import nemochonk_tiny_reference as tiny
import torch
from hf_gguf_compare import header
from safetensors.torch import save_file

OUT = tiny.FIXTURES / "native"
PUBLISHED = tiny.FIXTURES / "published"
PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
           r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
           r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SPECIALS = {
    0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]",
    7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]",
    13: "[IMG_END]", 14: "[PREFIX]", 15: "[MIDDLE]", 16: "[SUFFIX]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]",
    19: "[TOOL_CONTENT]", 32: "[ARGS]", 33: "[CALL_ID]", 34: "[THINK]", 35: "[/THINK]", 36: "[MODEL_SETTINGS]",
    37: "[/MODEL_SETTINGS]",
}
SPECIAL_COUNT = 40
# two of them split more than one way, and one has a space and a byte that is no character
WORDS = [b"he", b"ll", b"hell", b"el", b"hel", b" h", b" hell", b"\xff ", b"12", b"123"]
# past the vocabulary's size, as the published files have
UNUSED = b"unused"
FP8 = re.compile(r"(\.ffn\.w[12]|shared_experts\.w[12]|indexer\.wq_b|attention\.w[qkvo]|mtp_linear)\.weight$")
LEFT_BESIDE_BF16 = "layers.0.attention.wq"
SCALE_COLUMNS = 32
LAYERS = "M-*EM"
SHARDS = 2
DTYPE_BYTES = {"BF16": 2, "F32": 4, "U8": 1}
BLOCK = re.compile(r"^blk\.(\d+)\.")
# runs convert_hf_to_gguf.py, which then writes no tensor's data
HEADER_ONLY = """
import runpy, sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/gguf-py"]
import gguf
gguf.GGUFWriter.write_tensors_to_file = lambda self, **_: self.write_ti_data_to_file()
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0] + "/convert_hf_to_gguf.py", run_name="__main__")
"""


def tekken():
    vocab = [*(bytes([b]) for b in range(256)), *WORDS, UNUSED]
    specials = [SPECIALS.get(i, f"<SPECIAL_{i}>") for i in range(SPECIAL_COUNT)]
    size = SPECIAL_COUNT + len(vocab) - 1
    return {
        "config": {"pattern": PATTERN, "num_vocab_tokens": len(vocab), "default_vocab_size": size,
                   "default_num_special_tokens": SPECIAL_COUNT, "version": "v15"},
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(t).decode(), "token_str": None}
                  for i, t in enumerate(vocab)],
        "special_tokens": [{"rank": i, "token_str": t, "is_control": True} for i, t in enumerate(specials)],
        "image": {"image_patch_size": 4, "max_image_size": 40, "spatial_merge_size": 2},
    }


def in_fp8(tensors):
    out = {}
    for name, tensor in tensors.items():
        out[name] = tensor
        module = name.removesuffix(".weight")
        if FP8.search(name) or module == LEFT_BESIDE_BF16:
            rows, columns = tensor.shape
            scales = 0.01 * (1 + torch.rand(rows, -(-columns // SCALE_COLUMNS)))
            out[f"{module}.qscale_weight"] = scales
            if module != LEFT_BESIDE_BF16:
                spread = scales.repeat_interleave(SCALE_COLUMNS, 1)[:, :columns]
                out[name] = (tensor.float() / spread).to(torch.float8_e4m3fn)
    return out


def write_checkpoint(out):
    tokenizer = tekken()
    tiny.VOCAB = tokenizer["config"]["default_vocab_size"]
    vision = tiny.VISION | {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13}
    params = tiny.PARAMS | tiny.LOGIT_BIAS | {
        "vocab_size": tiny.VOCAB, "hybrid_layer_pattern": LAYERS, "n_layers": len(LAYERS), "rope_theta": 10000.0,
        "vision_encoder": vision,
        "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_weight": "BLOCK", "block_size_out": 1,
                         "block_size_in": SCALE_COLUMNS}}
    params["moe"] = params["moe"] | {"num_experts": 4}
    torch.manual_seed(tiny.SEED)
    tensors = in_fp8(tiny.text_weights(params)) | tiny.vision_weights(vision)
    names, weight_map = sorted(tensors), {}
    for shard in range(SHARDS):
        file = f"consolidated-{shard + 1:05}-of-{SHARDS:05}.safetensors"
        # each shard holds every other tensor, so stacks and scales are found across them
        held = {name: tensors[name].contiguous() for name in names[shard::SHARDS]}
        save_file(held, out / file)
        weight_map |= dict.fromkeys(held, file)
    index = {"metadata": {}, "weight_map": weight_map}
    (out / "consolidated.safetensors.index.json").write_text(json.dumps(index) + "\n")
    (out / "params.json").write_text(json.dumps(params) + "\n")
    (out / "tekken.json").write_text(json.dumps(tokenizer) + "\n")


def published_tensors(params, condensed):
    """Each tensor of a released checkpoint, from the lines that stand for a kind of layer's."""
    pattern = params["hybrid_layer_pattern"]
    counts = {"experts": params["moe"]["num_experts"],
              "transformer.layers": params["vision_encoder"]["num_hidden_layers"]}
    for line in condensed.splitlines():
        name, dtype, shape, count = line.split(" | ")
        names = [name]
        if name[1] == " ":
            layers = [i for i, kind in enumerate(pattern) if kind == name[0]]
            names = [f"layers.{i}.{name[2:]}" for i in layers]
        for module, repeats in counts.items():
            names = [n.replace(f"{module}.N.", f"{module}.{i}.") for n in names
                     for i in range(repeats if f"{module}.N." in n else 1)]
        if len(names) != int(count):
            # a recurrent layer with no experts behind it
            names = [n for n in names if pattern[int(n.split(".")[1]) + 1:][:1] == "E"]
        assert len(names) == int(count), line
        yield from ((n, dtype, json.loads(shape)) for n in names)


def write_empty(tensors, file):
    entries, end = {}, 0
    for name, dtype, shape in tensors:
        start, end = end, end + DTYPE_BYTES[dtype] * math.prod(shape)
        entries[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
    index = json.dumps(entries).encode()
    with open(file, "wb") as f:
        f.write(struct.pack("<Q", len(index)) + index)
        f.truncate(f.tell() + end)


def write_published(llama, model):
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        params = (PUBLISHED / f"{model}_params.json").read_text()
        (directory / "params.json").write_text(params)
        shutil.copy(OUT / "tekken.json", directory)
        condensed = (PUBLISHED / f"{model}_tensors.txt").read_text()
        write_empty(published_tensors(json.loads(params), condensed), directory / "consolidated.safetensors")
        gguf = directory / "model.gguf"
        flags = ["--mistral-format", "--outtype", "bf16", "--outfile", gguf]
        command = [sys.executable, "-B", "-c", HEADER_ONLY, llama, directory, *flags]
        subprocess.run([str(x) for x in command], check=True)
        _, _, tensors, _ = header(gguf)
    blocks = {}
    for name, kind, dims, _ in tensors:
        block = BLOCK.match(name)
        key = f"{BLOCK.sub('blk.N.', name)} | {kind} | {dims[::-1]}"
        blocks.setdefault(key, []).extend([int(block[1])] if block else [])
    lines = (f"{key} | {sorted(of)}\n" for key, of in sorted(blocks.items()))
    (PUBLISHED / f"{model}_gguf.txt").write_text("".join(lines))


def convert(llama, checkpoint, out, *flags):
    script = llama / "convert_hf_to_gguf.py"
    command = [sys.executable, "-B", script, checkpoint, "--mistral-format", "--outfile", out, *flags]
    subprocess.run([str(x) for x in command], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("llama_cpp", type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    write_checkpoint(OUT)
    convert(args.llama_cpp, OUT, OUT / "model.gguf", "--outtype", "bf16")
    convert(args.llama_cpp, OUT, OUT / "mmproj.gguf", "--outtype", "bf16", "--mmproj")
    for model in ("nano", "flash"):
        write_published(args.llama_cpp, model)


if __name__ == "__main__":
    main()
