#!/usr/bin/env python3
"""References for EmbeddingGemma 2, run by transformers (5.18 or newer) and pooled as its sentence-transformers modules say.

`tiny` writes the fixture of tests/integration/embedding_gemma2_tiny.rs: a random checkpoint with the published config
fields, tensor names and dtypes, a tokenizer with the published one's parts, llama.cpp's conversion of it, and the
embeddings of a few texts, of a picture and of a clip.

`published` embeds the texts of a JSON list, a generated picture and a generated clip with a downloaded checkpoint, in
F32 on the CPU. It also checks that the fixture has the published tensor names.

usage: embedding_gemma2_reference.py tiny <llama.cpp checkout>
       embedding_gemma2_reference.py published <checkpoint directory> <texts.json> <out.json>
"""

import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, EmbeddingGemma2Config, EmbeddingGemma2Model
from transformers.models.gemma4.image_processing_gemma4 import convert_image_to_patches

import llama_cpp_tiny_reference as llama_cpp

FIXTURE = llama_cpp.ROOT / "crates/inference/tests/fixtures/embedding_gemma2_tiny"
SEED = 20261224
STD = 0.15
SHOWN_DIGITS = 7
SPACE = "\u2581"
SPECIALS = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|image>", "<image|>", "<|audio>", "<audio|>", "<|image|>",
            "<|audio|>", "<|video|>"]
MERGES = [("h", "e"), ("l", "l"), ("he", "ll"), (SPACE, "t"), (SPACE + "t", "he")]
HIDDEN = 32
OUT = 48
LAYERS = 3
WINDOW = 4
FRAMES = 96
MELS = 128
PATCH = 4
POOL = 3
# in patches, multiples of POOL
IMAGE = (6, 9)
TEXTS = ["hello", "the cat sat on the hill", "hello there, 42 is the number you were asking the oracle for; why?"]
TOWER_TEXT = "hello there"


def token(name):
    return SPECIALS.index(name)


def tiny_tokenizer(out):
    chars = [SPACE, *"abcdefghijklmnopqrstuvwxyz,.;?"]
    vocab = {}
    for piece in [*SPECIALS, *(f"<0x{b:02X}>" for b in range(256)), *chars, *("".join(pair) for pair in MERGES)]:
        vocab[piece] = len(vocab)
    ends = [{"SpecialToken": {"id": "<bos>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
            {"SpecialToken": {"id": "<eos>", "type_id": 0}}]
    second = [{"SpecialToken": {"id": "<bos>", "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}},
              {"SpecialToken": {"id": "<eos>", "type_id": 1}}]
    tokenizer = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for i, t in enumerate(SPECIALS)],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": SPACE},
        "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious",
                          "invert": False},
        "post_processor": {"type": "TemplateProcessing", "single": ends, "pair": ends + second,
                           "special_tokens": {t: {"id": t, "ids": [token(t)], "tokens": [t]}
                                              for t in ["<bos>", "<eos>"]}},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": SPACE}, "content": " "}, {"type": "ByteFallback"},
            {"type": "Fuse"}]},
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
                  "vocab": vocab, "merges": [list(pair) for pair in MERGES]},
    }
    (out / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False) + "\n")
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "GemmaTokenizer", "bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>",
        "unk_token": "<unk>", "mask_token": "<mask>", "padding_side": "right",
    }) + "\n")
    return len(vocab)


def tiny_config(vocab):
    sliding, full = "sliding_attention", "full_attention"
    return {
        "architectures": ["EmbeddingGemma2Model"], "model_type": "embedding_gemma2", "dtype": "bfloat16",
        "image_token_id": token("<|image|>"), "audio_token_id": token("<|audio|>"),
        "video_token_id": token("<|video|>"), "boi_token_id": token("<|image>"), "eoi_token_id": token("<image|>"),
        "boa_token_id": token("<|audio>"), "eoa_token_index": token("<audio|>"),
        "text_config": {
            "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 2, "dtype": "bfloat16",
            "embedding_dim": OUT, "eos_token_id": 1, "head_dim": 8, "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": HIDDEN, "hidden_size_per_layer_input": 24, "intermediate_size": 64,
            "layer_types": [sliding, full, full], "max_position_embeddings": 262144,
            "model_type": "embedding_gemma2_text", "num_attention_heads": 4, "num_hidden_layers": LAYERS,
            "num_key_value_heads": 2, "pad_token_id": 0,
            "per_layer_config": {f"{i:02}": {"head_dim": 16, "num_key_value_heads": 1} for i in [1, 2]},
            "rms_norm_eps": 1e-06,
            "rope_parameters": {full: {"rope_theta": 1000000.0, "rope_type": "default"},
                                sliding: {"rope_theta": 10000.0, "rope_type": "default"}},
            "sliding_window": WINDOW, "vocab_size": vocab,
        },
        "vision_config": {
            "attention_bias": False, "default_output_length": 280, "dtype": "bfloat16", "global_head_dim": 16,
            "head_dim": 16, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": HIDDEN, "intermediate_size": 64,
            "max_position_embeddings": 131072, "model_type": "gemma4_vision", "num_attention_heads": 2,
            "num_hidden_layers": 2, "num_key_value_heads": 2, "patch_size": PATCH, "pooling_kernel_size": POOL,
            "position_embedding_size": 32, "rms_norm_eps": 1e-06,
            "rope_parameters": {"rope_theta": 100.0, "rope_type": "axial"}, "standardize": False,
            "use_clipped_linears": False,
        },
        "audio_config": {
            "attention_chunk_size": 12, "attention_context_left": 13, "attention_context_right": 0,
            "attention_invalid_logits_value": -1000000000.0, "attention_logit_cap": 50.0, "conv_kernel_size": 5,
            "dtype": "bfloat16", "gradient_clipping": 10000000000.0, "hidden_act": "silu", "hidden_size": HIDDEN,
            "model_type": "gemma4_audio", "num_attention_heads": 4, "num_hidden_layers": 2, "output_proj_dims": 40,
            "residual_weight": 0.5, "rms_norm_eps": 1e-06, "subsampling_conv_channels": [MELS, 4],
            "use_clipped_linears": True,
        },
        "vision_soft_tokens_per_image": 280,
    }


def fill(name, value):
    """Random weights; the clamps wide enough to bite now and then, the norms and the layer scalars about one."""
    if name.endswith(("_min", "_max")):
        return torch.full_like(value, 1.5 if name.endswith("_max") else -1.25)
    if value.ndim == 1 and not name.endswith(("bias", "per_dim_scale")):
        return 1 + 0.2 * torch.randn_like(value)
    return STD * torch.randn_like(value)


def picture(height, width):
    c, y, x = torch.meshgrid(torch.arange(3), torch.arange(height), torch.arange(width), indexing="ij")
    return ((c * 7 + y * 3 + x * 5) % 17) / 16


def spectrogram(frames):
    t, f = torch.meshgrid(torch.arange(frames), torch.arange(MELS), indexing="ij")
    return ((t * 3 + f * 5) % 23) / 11 - 1


def pool(model, **inputs):
    with torch.no_grad():
        states = model(**inputs).last_hidden_state
    return torch.nn.functional.normalize(states.mean(1), dim=-1)[0]


def shown(values):
    return [round(x, SHOWN_DIGITS) for x in values.tolist()]


def media(model, tokenizer, patches, frames):
    """The embeddings of a picture before a text, and of a clip whose last quarter is padding after one."""
    config = model.config
    text = tokenizer(TOWER_TEXT)["input_ids"]
    bos, body, eos = text[:1], text[1:-1], text[-1:]
    side = config.vision_config.patch_size
    height, width = patches
    pixels = convert_image_to_patches(picture(height * side, width * side), side)
    rows, cols = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    places = torch.stack([cols, rows], -1).reshape(1, -1, 2)
    count = height * width // config.vision_config.pooling_kernel_size**2
    ids = [*bos, config.boi_token_id, *[config.image_token_id] * count, config.eoi_token_id, *body, *eos]
    image = {"patches": patches, "ids": ids,
             "embedding": shown(pool(model, input_ids=torch.tensor([ids]), pixel_values=pixels[None],
                                     image_position_ids=places))}
    mask = torch.arange(frames)[None] < frames * 3 // 4
    mel = (spectrogram(frames) * mask[0, :, None])[None]
    with torch.no_grad():
        count = int(model.get_audio_features(mel, mask).attention_mask.sum())
    ids = [*bos, *body, config.boa_token_id, *[config.audio_token_id] * count, config.eoa_token_index, *eos]
    clip = {"frames": frames, "ids": ids,
            "embedding": shown(pool(model, input_ids=torch.tensor([ids]), input_features=mel,
                                    input_features_mask=mask))}
    return {"image": image, "audio": clip}


def embed_texts(model, tokenizer, texts):
    cases = []
    for text in texts:
        ids = tokenizer(text)["input_ids"]
        cases.append({"text": text, "tokens": len(ids),
                      "embedding": shown(pool(model, input_ids=torch.tensor([ids])))})
    return cases


def tiny(llama):
    FIXTURE.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    config = tiny_config(tiny_tokenizer(FIXTURE))
    (FIXTURE / "config.json").write_text(json.dumps(config) + "\n")
    model = EmbeddingGemma2Model(EmbeddingGemma2Config(**json.loads(json.dumps(config))))
    tensors = {name: fill(name, value.float()).to(torch.bfloat16).contiguous()
               for name, value in sorted(model.state_dict().items())}
    save_file(tensors, FIXTURE / "model.safetensors", metadata={"format": "pt"})
    module = "sentence_transformers.sentence_transformer.modules"
    (FIXTURE / "modules.json").write_text(json.dumps([
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.base.modules.transformer.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": f"{module}.pooling.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.base.modules.normalize.Normalize"},
    ]) + "\n")
    for name, fields in [
        ("1_Pooling", {"embedding_dimension": OUT, "pooling_mode": "mean", "include_prompt": True}),
        ("2_Normalize", {"module_input_name": "sentence_embedding", "module_output_name": "sentence_embedding"}),
    ]:
        (FIXTURE / name).mkdir(exist_ok=True)
        (FIXTURE / name / "config.json").write_text(json.dumps(fields) + "\n")
    (FIXTURE / "config_sentence_transformers.json").write_text(json.dumps({"model_type": "SentenceTransformer"}) + "\n")

    with tempfile.TemporaryDirectory() as work:
        checkpoint = Path(work) / "checkpoint"
        shutil.copytree(FIXTURE, checkpoint, ignore=shutil.ignore_patterns("*.gguf", "golden.json"))
        llama_cpp.convert(llama, checkpoint, "default", FIXTURE / "model.gguf", "bf16")
    model = EmbeddingGemma2Model.from_pretrained(FIXTURE, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(FIXTURE)
    golden = {"texts": embed_texts(model, tokenizer, TEXTS)} | media(model, tokenizer, IMAGE, FRAMES)
    (FIXTURE / "golden.json").write_text(json.dumps(golden) + "\n")


def names(path):
    with safe_open(path, "pt") as file:
        return {re.sub(r"\.\d+\.", ".N.", name): str(file.get_slice(name).get_dtype()) for name in file.keys()}


def published(checkpoint, texts, out):
    assert names(checkpoint / "model.safetensors") == names(FIXTURE / "model.safetensors"), "the names or dtypes differ"
    model = EmbeddingGemma2Model.from_pretrained(checkpoint, dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    golden = {"texts": embed_texts(model, tokenizer, json.loads(texts.read_text()))}
    out.write_text(json.dumps(golden | media(model, tokenizer, (30, 45), 400)))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["tiny", llama]:
            tiny(Path(llama))
        case ["published", *paths] if len(paths) == 3:
            published(*map(Path, paths))
        case _:
            sys.exit(__doc__)
