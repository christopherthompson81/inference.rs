#!/usr/bin/env python3
"""References for EmbeddingGemma 2, run by transformers (5.18 or newer) and pooled as its sentence-transformers modules say.

`tiny` writes the fixture of tests/integration/embedding_gemma2_tiny.rs: a random checkpoint with the published config
fields, tensor names and dtypes, a tokenizer and processor with the published ones' parts, llama.cpp's conversion of
both halves, and the embeddings of texts, generated pictures, generated clips and items that mix them.

`published` writes the same items' embeddings, and those of larger media, by a downloaded checkpoint into its directory,
in F32 on the CPU. It also checks that the fixture has the published tensor names.

The processor is the published class on its Pillow backend, fed each item by the published chat template.

usage: embedding_gemma2_reference.py tiny <llama.cpp checkout> <published chat_template.jinja>
       embedding_gemma2_reference.py published <checkpoint directory>
"""

import json
import re
import shutil
import sys
import tempfile
import wave
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, EmbeddingGemma2Config, EmbeddingGemma2Model, EmbeddingGemma2Processor
from transformers import EmbeddingGemma2VideoProcessor, Gemma4AudioFeatureExtractor
from transformers.models.gemma4.image_processing_pil_gemma4 import Gemma4ImageProcessorPil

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
MELS = 128
PATCH = 4
POOL = 3
SOFT_TOKENS = 280
# the patches a side of a picture may take
POSITIONS = 64
RATE = 16000
TEXTS = ["hello", "the cat sat on the hill", "hello there, 42 is the number you were asking the oracle for; why?"]
# width, height, whether it has an alpha channel, and the seed of its pattern; the first two take as many tokens
PICTURES = {"wide.png": (70, 50, False, 1), "clear.png": (70, 50, True, 2), "tall.png": (90, 130, False, 3)}
# what the published weights also embed: a picture to shrink and a clip past the 30 seconds the processor keeps
LARGE_PICTURES = {"large.png": (1900, 1100, False, 4)}
LARGE_CLIPS = {"cut.wav": (37 * 16000 + 77, 210.0)}
# samples and pitch
CLIPS = {"short.wav": (7000, 330.0), "long.wav": (14500, 147.0)}
ITEMS = [
    *([text] for text in TEXTS),
    [{"image": "wide.png"}],
    [{"image": "clear.png"}],
    [{"image": "tall.png"}],
    ["the hill ", {"image": "tall.png"}, " and the cat, ", {"image": "wide.png"}, "?"],
    [{"audio": "short.wav"}],
    ["hello: ", {"audio": "long.wav"}, {"audio": "short.wav"}],
    [{"image": "clear.png"}, "the hill says", {"audio": "long.wav"}],
]
LARGE_ITEMS = [[{"image": "large.png"}], [{"audio": "cut.wav"}, "the cat", {"image": "large.png"}]]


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
        "unk_token": "<unk>", "mask_token": "<mask>", "padding_side": "right", "boi_token": "<|image>",
        "eoi_token": "<image|>", "image_token": "<|image|>", "boa_token": "<|audio>", "eoa_token": "<audio|>",
        "audio_token": "<|audio|>",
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
            "attention_bias": False, "default_output_length": SOFT_TOKENS, "dtype": "bfloat16", "global_head_dim": 16,
            "head_dim": 16, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": HIDDEN, "intermediate_size": 64,
            "max_position_embeddings": 131072, "model_type": "gemma4_vision", "num_attention_heads": 2,
            "num_hidden_layers": 2, "num_key_value_heads": 2, "patch_size": PATCH, "pooling_kernel_size": POOL,
            "position_embedding_size": POSITIONS, "rms_norm_eps": 1e-06,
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
        "vision_soft_tokens_per_image": SOFT_TOKENS,
    }


def fill(name, value):
    """Random weights; the clamps wide enough to bite now and then, the norms and the layer scalars about one."""
    if name.endswith(("_min", "_max")):
        return torch.full_like(value, 1.5 if name.endswith("_max") else -1.25)
    if value.ndim == 1 and not name.endswith(("bias", "per_dim_scale")):
        return 1 + 0.2 * torch.randn_like(value)
    return STD * torch.randn_like(value)


def write_media(out, pictures, clips):
    """Smooth patterns with a little noise, so that a wrong resize or a wrong mel scale shows."""
    for name, (width, height, alpha, seed) in pictures.items():
        rng = np.random.default_rng(seed)
        y, x = np.mgrid[0:height, 0:width]
        waves = [np.sin(x / (3 + c + seed) + y / (5 + seed)) * np.cos(y / (4 + c)) for c in range(4 if alpha else 3)]
        levels = 128 + 90 * np.stack(waves, -1) + rng.integers(-20, 20, (height, width, len(waves)))
        Image.fromarray(levels.astype(np.uint8), "RGBA" if alpha else "RGB").save(out / name, optimize=True)
    for name, (samples, pitch) in clips.items():
        t = np.arange(samples) / RATE
        noise = np.random.default_rng(samples).normal(0, 0.01, samples)
        sound = 0.3 * np.sin(2 * np.pi * pitch * t * (1 + t)) + 0.1 * np.sin(2 * np.pi * 2100 * t) + noise
        with wave.open(str(out / name), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes((sound * 32767).astype("<i2").tobytes())


def read_clip(path):
    with wave.open(str(path), "rb") as file:
        return np.frombuffer(file.readframes(file.getnframes()), "<i2").astype(np.float32) / 32768


def tiny_processor(tokenizer, template):
    return EmbeddingGemma2Processor(
        feature_extractor=Gemma4AudioFeatureExtractor(
            feature_size=MELS, sampling_rate=RATE, frame_length=320, hop_length=160, fft_length=512,
            min_frequency=0.0, max_frequency=8000.0, mel_floor=0.001),
        image_processor=Gemma4ImageProcessorPil(patch_size=PATCH, pooling_kernel_size=POOL, max_soft_tokens=SOFT_TOKENS),
        tokenizer=tokenizer, video_processor=EmbeddingGemma2VideoProcessor(), chat_template=template)


def published_processor(checkpoint):
    processor = EmbeddingGemma2Processor.from_pretrained(checkpoint)
    fields = json.loads((checkpoint / "processor_config.json").read_text())["image_processor"]
    kept = ["patch_size", "pooling_kernel_size", "max_soft_tokens", "resample", "do_convert_rgb", "do_normalize"]
    processor.image_processor = Gemma4ImageProcessorPil(**{name: fields[name] for name in kept})
    return processor


def embed_items(model, processor, media, items):
    cases = []
    for item in items:
        parts, images, clips = [], [], []
        for part in item:
            match part:
                case str():
                    parts.append({"type": "text", "text": part})
                case {"image": name}:
                    parts.append({"type": "image"})
                    images.append(Image.open(media / name))
                case {"audio": name}:
                    parts.append({"type": "audio"})
                    clips.append(read_clip(media / name))
        prompt = processor.apply_chat_template([{"role": "user", "content": parts}], tokenize=False)
        inputs = processor(text=[prompt], images=[images] if images else None, audio=clips or None,
                           return_tensors="pt")
        ids = inputs["input_ids"][0].tolist()
        assert (ids[0], ids[-1]) == (model.config.text_config.bos_token_id, model.config.text_config.eos_token_id)
        with torch.no_grad():
            states = model(**inputs).last_hidden_state
        pooled = torch.nn.functional.normalize(states.mean(1), dim=-1)[0]
        cases.append({"parts": [{"text": part} if isinstance(part, str) else part for part in item],
                      "tokens": len(ids), "embedding": [round(x, SHOWN_DIGITS) for x in pooled.tolist()]})
    return cases


def tiny(llama, template):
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
        (checkpoint / "preprocessor_config.json").write_text(json.dumps(
            {"feature_size": MELS, "image_mean": [0.0] * 3, "image_std": [1.0] * 3}))
        llama_cpp.convert(llama, checkpoint, "default", FIXTURE / "mmproj.gguf", "bf16", ["--mmproj"])
    model = EmbeddingGemma2Model.from_pretrained(FIXTURE, dtype=torch.float32).eval()
    processor = tiny_processor(AutoTokenizer.from_pretrained(FIXTURE), template.read_text())
    write_media(FIXTURE, PICTURES, CLIPS)
    (FIXTURE / "golden.json").write_text(json.dumps(embed_items(model, processor, FIXTURE, ITEMS)) + "\n")


def names(path):
    with safe_open(path, "pt") as file:
        return {re.sub(r"\.\d+\.", ".N.", name): str(file.get_slice(name).get_dtype()) for name in file.keys()}


def published(checkpoint):
    assert names(checkpoint / "model.safetensors") == names(FIXTURE / "model.safetensors"), "the names or dtypes differ"
    model = EmbeddingGemma2Model.from_pretrained(checkpoint, dtype=torch.float32).eval()
    write_media(checkpoint, PICTURES | LARGE_PICTURES, CLIPS | LARGE_CLIPS)
    cases = embed_items(model, published_processor(checkpoint), checkpoint, ITEMS + LARGE_ITEMS)
    (checkpoint / "golden.json").write_text(json.dumps(cases))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["tiny", llama, template]:
            tiny(Path(llama), Path(template))
        case ["published", checkpoint]:
            published(Path(checkpoint))
        case _:
            sys.exit(__doc__)
