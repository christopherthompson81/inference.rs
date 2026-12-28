#!/usr/bin/env python3
"""Regenerates the fixtures of tests/integration/small_vlm_tiny.rs.

For each model it writes a tiny random checkpoint with the published config fields, tensor names, dtypes and chat
template, and llama.cpp's conversion of it where llama.cpp has one. The published implementation then preprocesses a few
synthetic images and answers a few chats greedily in F32; samples of the pixels and all the logits are recorded, with how
far a set of mistakes moves the logits. It fails when a mistake is too close to be seen.

The references are Transformers' own classes, with their Pillow image processors: Torchvision's rounds a resized pixel up
to two levels away from Pillow's, which the logits would show.

usage: small_vlm_tiny_reference.py --llama <llama.cpp checkout> [--only NAME] [--remote <its published code>]

`--remote` goes with the models that Transformers does not have, one at a time.
"""

import argparse
import importlib
import importlib.util
import itertools
import json
import re
import shutil
import sys
import tempfile
import types
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch
import transformers
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import llama_cpp_tiny_reference as llama_cpp
import published_tiny_reference as published_tiny
from llama_cpp_tiny_reference import VOCAB, norm, rand

FIXTURES = llama_cpp.ROOT / "crates/inference/tests/fixtures/small_vlm_tiny"
SEED = 20261223
# a prime: the hiss is as loud at every frequency
HISS_PERIOD = 1009
SHOWN_DIGITS = 5
STEPS = 4
# the least a mistake may move some logit, against the 6e-2 the CUDA test allows
VISIBLE = 0.3
TIED = 0.12
# about this many samples of an image's pixels are recorded
PIXEL_SAMPLES = 400
HIDDEN, HEADS, KV_HEADS, HEAD_DIM, FF, LAYERS = 64, 4, 2, 16, 96, 2
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
# the largest value of FP8's E4M3
FP8_MAX = 448
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
# the logit of a token the published code never samples
SUPPRESSED = -1e30

# width and height: one that grows a little, one that shrinks, a tall one
IMAGES = [(150, 90), (260, 180), (70, 300)]
LONG = "What does the left half of this page say about the total, and who signed under the second table?"
# each turn is a role, the images it opens with and its text
CHATS = [
    [("user", [], "Hello there")],
    [("user", [0], "Read this.")],
    [("user", [1], "What is here?"), ("assistant", [], "Two lines"), ("user", [0], "And in this one?")],
    [("user", [2, 0], LONG)],
]


def laid_out(kinds, text):
    """A message's parts: its media, then its text; or the pieces of a list, whose next medium goes at each None."""
    pieces = text if isinstance(text, list) else [None] * len(kinds) + [text]
    kinds = iter(kinds)
    return [{"type": next(kinds)} if piece is None else {"type": "text", "text": piece} for piece in pieces]


def picture(width, height):
    """`picture` of the test: enough fine detail that every resize filter differs."""
    y, x = np.mgrid[0:height, 0:width]
    planes = [(7 * x + 3 * y) % 256, np.where((x // 5 + y // 7) % 2 == 0, 230, (x * y) % 200), (x * x + 5 * y) % 256]
    return Image.fromarray(np.stack(planes, axis=-1).astype(np.uint8))


def footage(size, frames):
    """`footage` of the test: a picture that moves."""
    whole = np.array(picture(*size))
    return np.stack([np.roll(whole, 9 * i, axis=1) for i in range(frames)])


def resized_frames(_, videos=None, size=None, image=None, **kwargs):
    """Every frame as Pillow resizes it; torchvision's coarser weights leave it up to two levels away."""
    videos = videos if videos is not None else image
    whole = [Image.fromarray(frame.permute(1, 2, 0).byte().numpy()) for frame in videos.flatten(0, 1)]
    resized = [frame.resize((size.width, size.height), Image.Resampling.BICUBIC) for frame in whole]
    stacked = torch.stack([torch.from_numpy(np.array(frame)).permute(2, 0, 1) for frame in resized])
    return stacked.unflatten(0, videos.shape[:2])


def sound(samples, pitch, rate, hiss):
    """`sound` of the test: a tone that rises, over a hiss."""
    i = np.arange(samples, dtype=np.float64)
    noise = (np.arange(samples) ** 2 % HISS_PERIOD) / HISS_PERIOD - 0.5
    return (0.3 * np.sin(2 * np.pi * (220 + 0.01 * (pitch + 1) * i) * i / rate) + hiss * noise).astype(np.float32)


@contextmanager
def patched(target, name, value):
    kept = getattr(target, name)
    setattr(target, name, value(kept))
    try:
        yield
    finally:
        setattr(target, name, kept)


@contextmanager
def patched_all(targets, name, value):
    with ExitStack() as stack:
        for target in targets:
            stack.enter_context(patched(target, name, value))
        yield


def published(package, folder, module):
    """A module of a repository's own code, whose files import one another."""
    if package not in sys.modules:
        spec = importlib.util.spec_from_loader(package, None, is_package=True)
        spec.submodule_search_locations = [str(folder)]
        sys.modules[package] = importlib.util.module_from_spec(spec)
    return importlib.import_module(f"{package}.{module}")


def interleaved_rotary(q, k, cos, sin, unsqueeze_dim=1):
    """The rotary embedding of weights whose rotated pairs sit side by side."""
    half = cos.shape[-1] // 2
    cos, sin = (t[..., :half].repeat_interleave(2, -1).unsqueeze(unsqueeze_dim) for t in (cos, sin))
    turn = lambda x: torch.stack((-x[..., 1::2], x[..., ::2]), -1).flatten(-2)
    # a partial rotation leaves the end of each head
    turned = lambda x: torch.cat([x[..., :2 * half] * cos + turn(x[..., :2 * half]) * sin, x[..., 2 * half:]], -1)
    return turned(q), turned(k)


def interleaved_rotary_at(q, k, cos, sin, positions, unsqueeze_dim=1):
    """The same over the tables of every position."""
    return interleaved_rotary(q, k, cos[positions], sin[positions], unsqueeze_dim)


def write_internlm2_tokenizer(out, file_specials, added, template):
    """InternLM 2's `tokenizer.model`: a BPE model with byte pieces, spare pieces that the config names, and the config."""
    from sentencepiece import sentencepiece_model_pb2

    model = sentencepiece_model_pb2.ModelProto()
    kinds = sentencepiece_model_pb2.ModelProto.SentencePiece
    add = lambda piece, score, kind: model.pieces.add(piece=piece, score=score, type=kind)
    add("<unk>", 0, kinds.UNKNOWN)
    add("<s>", 0, kinds.CONTROL)
    add("</s>", 0, kinds.CONTROL)
    for byte in range(256):
        add(f"<0x{byte:02X}>", 0, kinds.BYTE)
    spare = VOCAB - len(added) - len(file_specials) - len(model.pieces)
    merged = ["he", "ll", "\u2581", "h", "e", "l", "o", "\u2581he"][:spare - 1]
    for rank, piece in enumerate(merged):
        add(piece, -rank, kinds.NORMAL)
    add("\n\n", 0, kinds.USER_DEFINED)
    for i, _ in enumerate(file_specials):
        add(f"[UNUSED_TOKEN_{i}]", 0, kinds.USER_DEFINED)
    model.trainer_spec.model_type, model.trainer_spec.byte_fallback = 2, True
    model.trainer_spec.vocab_size = len(model.pieces)
    model.normalizer_spec.name = "identity"
    model.normalizer_spec.add_dummy_prefix = model.normalizer_spec.remove_extra_whitespaces = False
    model.normalizer_spec.escape_whitespaces = True
    (out / "tokenizer.model").write_bytes(model.SerializeToString())
    names = {0: "<unk>", 1: "<s>", 2: "</s>"} | dict(enumerate(file_specials + added, len(model.pieces) - len(file_specials)))
    plain = {"lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True}
    (out / "tokenizer_config.json").write_text(json.dumps({
        "added_tokens_decoder": {str(i): {"content": name} | plain for i, name in names.items()},
        "additional_special_tokens": file_specials + added, "bos_token": "<s>", "chat_template": template,
        "clean_up_tokenization_spaces": False, "eos_token": "</s>", "pad_token": "</s>",
        "tokenizer_class": "InternLM2Tokenizer", "unk_token": "<unk>",
    }) + "\n")


def decoder_weights(prefix, qk_norm=False, layers=LAYERS):
    """A Llama-shaped decoder under `prefix`."""
    t = {f"{prefix}.embed_tokens.weight": rand(VOCAB, HIDDEN, std=0.5), f"{prefix}.norm.weight": norm(HIDDEN)}
    for layer in range(layers):
        p = f"{prefix}.layers.{layer}"
        t |= {f"{p}.input_layernorm.weight": norm(HIDDEN), f"{p}.post_attention_layernorm.weight": norm(HIDDEN)}
        shapes = {"self_attn.q_proj": (HEADS * HEAD_DIM, HIDDEN), "self_attn.k_proj": (KV_HEADS * HEAD_DIM, HIDDEN),
                  "self_attn.v_proj": (KV_HEADS * HEAD_DIM, HIDDEN), "self_attn.o_proj": (HIDDEN, HEADS * HEAD_DIM),
                  "mlp.gate_proj": (FF, HIDDEN), "mlp.up_proj": (FF, HIDDEN), "mlp.down_proj": (HIDDEN, FF)}
        t |= {f"{p}.{name}.weight": rand(*shape, std=0.3) for name, shape in shapes.items()}
        if qk_norm:
            t |= {f"{p}.self_attn.{name}_norm.weight": norm(HEAD_DIM) for name in "qk"}
    return t


def linear_weights(name, rows, columns, std):
    return {f"{name}.weight": rand(rows, columns, std=std), f"{name}.bias": rand(rows, std=0.1)}


def layer_norm(name, size):
    return {f"{name}.weight": norm(size), f"{name}.bias": rand(size, std=0.1)}


def siglip_weights(tower, width, ff, layers, patch, positions, output):
    """A SigLIP tower under `tower`, whose attention ends in `output`."""
    t = {f"{tower}.embeddings.patch_embedding.weight": rand(width, 3, patch, patch, std=0.1),
         f"{tower}.embeddings.patch_embedding.bias": rand(width, std=0.1),
         f"{tower}.embeddings.position_embedding.weight": rand(positions, width, std=0.5),
         **layer_norm(f"{tower}.post_layernorm", width)}
    for layer in range(layers):
        p = f"{tower}.encoder.layers.{layer}"
        t |= layer_norm(f"{p}.layer_norm1", width) | layer_norm(f"{p}.layer_norm2", width)
        for name in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", output]:
            t |= linear_weights(f"{p}.{name}", width, width, std=0.4)
        t |= linear_weights(f"{p}.mlp.fc1", ff, width, std=0.3) | linear_weights(f"{p}.mlp.fc2", width, ff, std=0.3)
    return t


def llama_text(**fields):
    return {
        "attention_bias": False, "attention_dropout": 0.0, "head_dim": HEAD_DIM, "hidden_act": "silu",
        "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": FF, "max_position_embeddings": 1024,
        "mlp_bias": False, "model_type": "llama", "num_attention_heads": HEADS, "num_hidden_layers": LAYERS,
        "num_key_value_heads": KV_HEADS, "pretraining_tp": 1, "rms_norm_eps": 1e-06, "rope_scaling": None,
        "rope_theta": 10000.0, "torch_dtype": "bfloat16", "use_cache": True, "vocab_size": VOCAB,
    } | fields


class SmallVlm:
    """A model's fixture and its reference."""

    # published special tokens at the tiny tokenizer's ids
    SPECIALS = {}
    # and more of them behind its vocabulary
    ADDED = []
    # None where llama.cpp has no conversion; else the pre-tokenizer it writes
    GGUF_PRE = None
    # for the text conversion
    TEXT_FLAGS = ()
    ATTENTION = "eager"
    CHATS = CHATS
    # whether a chat takes more than one
    TWO_IMAGES = True
    IMAGES = IMAGES
    # samples and pitch
    CLIPS = []
    SAMPLE_RATE = 16000
    # how loud, for a model that hears silence as the rounding of its transform
    HISS = 0.0
    VIDEOS = []
    # whether the test compares the images' pixels apart from the answers
    PIXELS = True
    # parts of the names of published tensors the fixture leaves out
    ABSENT = ()
    # and parts of those the published class leaves unread
    UNREAD = ()
    # what the converted pair answers instead, where the conversion loses something: a context
    as_gguf = None

    def __init__(self, out, remote=None):
        self.out, self.remote = out, remote

    @contextmanager
    def text_source(self, llama):
        """The checkpoint as the text conversion of the checkout `llama` can read it."""
        yield self.out

    @contextmanager
    def mmproj_source(self):
        """The checkpoint as llama.cpp's projector conversion can read it."""
        yield self.out

    def finish_mmproj(self):
        """What the published projector has otherwise than the converted one."""

    @contextmanager
    def with_config(self, config):
        """A copy of the checkpoint with another config."""
        with tempfile.TemporaryDirectory() as folder:
            source = Path(shutil.copytree(self.out, Path(folder) / self.out.name))
            (source / "config.json").write_text(json.dumps(config))
            yield source

    def fit_drafts(self, answers):
        """Fits a model's MTP layer to `answers` and stores it."""

    def token(self, name):
        if name in self.ADDED:
            # Transformers numbers added tokens on from the vocabulary, whatever the file says
            return len(llama_cpp.SPECIALS) + 256 + len(llama_cpp.MERGES) + self.ADDED.index(name)
        return next(i for i, tiny in enumerate(llama_cpp.SPECIALS) if self.SPECIALS.get(tiny, tiny) == name)

    def write(self):
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "config.json").write_text(json.dumps(self.config(), indent=1) + "\n")
        weights = {name: self.stored(name, t).contiguous() for name, t in self.weights().items()}
        save_file(weights, self.out / "model.safetensors", metadata={"format": "pt"})
        llama_cpp.write_tokenizer(self.out)
        for file in ["tokenizer.json", "tokenizer_config.json"]:
            text = (self.out / file).read_text()
            for tiny, published in self.SPECIALS.items():
                text = text.replace(json.dumps(tiny), json.dumps(published))
            (self.out / file).write_text(text)
        if self.ADDED:
            tokenizer = self.read("tokenizer.json")
            tokenizer["normalizer"] = {"type": "NFC"}
            like = tokenizer["added_tokens"][0]
            tokenizer["added_tokens"] += [like | {"id": self.token(name), "content": name} for name in self.ADDED]
            (self.out / "tokenizer.json").write_text(json.dumps(tokenizer))
        self.write_processor()

    def stored(self, _name, tensor):
        """A weight in the type the published file has it in."""
        return tensor.to(torch.bfloat16)

    def read(self, file):
        return json.loads((self.out / file).read_text())

    def load_model(self, kind, dtype, device, **kwargs):
        self.dtype, self.device = dtype, device
        dtype_name = "dtype" if transformers.__version__ >= "5" else "torch_dtype"
        self.model, info = kind.from_pretrained(self.out, **{dtype_name: dtype}, attn_implementation=self.ATTENTION,
                                                output_loading_info=True, **kwargs)
        missing = [key for key in info["missing_keys"] if not any(part in key for part in self.ABSENT)]
        unread = [key for key in info["unexpected_keys"] if not any(part in key for part in self.UNREAD)]
        assert not missing and not unread, info
        if "device_map" not in kwargs:
            self.model.to(device)
        self.model.eval()

    def edit_tokenizer_config(self, **fields):
        path = self.out / "tokenizer_config.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | fields))

    def described(self, turns):
        """A chat as the test reads it."""
        return [{"role": role, "images": shown, "text": text} for role, shown, text in turns]

    def messages(self, turns, images):
        # a turn without images is sent as a string, as clients do
        content = lambda shown, text: laid_out(["image"] * len(shown), text) if shown else text
        return [{"role": role, "content": content(shown, text)} for role, shown, text in turns]

    def inputs(self, turns, images):
        """The processor's token ids and tower inputs for a chat."""
        messages = self.messages(turns, images)
        # the engine thinks unless told not to, whatever a template's own default
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        shown = [images[i] for _, indices, _ in turns for i in indices]
        return dict(self.processor(text=[text], images=shown or None, return_tensors="pt"))

    @torch.no_grad()
    def answer(self, inputs, fed=None):
        """Greedy tokens and the logits behind each; `fed` forces the tokens."""
        inputs = dict(inputs)
        inputs.pop("attention_mask", None)
        ids, tokens, logits = inputs.pop("input_ids"), [], []
        for step in range(STEPS):
            logits.append(self.model(input_ids=ids, use_cache=False, **inputs).logits[0, -1].float())
            tokens.append(int(logits[-1].argmax()) if fed is None else fed[step])
            ids = torch.cat([ids, torch.tensor([[tokens[-1]]])], 1)
        return tokens, torch.stack(logits)

    def shown_ids(self, inputs):
        """The prompt's tokens as the engine has them."""
        return inputs["input_ids"][0].tolist()

    def more_goldens(self, images):
        """What else a model's own test compares."""
        return {}

    def stops(self):
        ends = self.model.generation_config.eos_token_id
        return ends if isinstance(ends, list) else [ends]

    @torch.no_grad()
    def generate(self, inputs, steps, top):
        """A greedy answer up to a stop token: each step's token and its `top` log-probabilities."""
        inputs = {name: value.to(self.device) if torch.is_tensor(value) else value for name, value in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        out = self.model.generate(**inputs, max_new_tokens=steps, do_sample=False, repetition_penalty=1.0,
                                  output_logits=True, return_dict_in_generate=True)
        tokens = out.sequences[0, -len(out.logits):].tolist()
        values = [logits[0].float().log_softmax(-1).topk(top) for logits in out.logits]
        return [(token, list(zip(v.indices.tolist(), v.values.tolist()))) for token, v in zip(tokens, values)]

    def pixels(self, image):
        return self.processor.image_processor([image], return_tensors="pt")["pixel_values"][0]

    def images_first(self, inputs):
        """The chat with every image token ahead of the text."""
        ids = inputs["input_ids"][0]
        image = ids == self.image_token
        return inputs | {"input_ids": torch.cat([ids[image], ids[~image]])[None]}

    def mistakes(self):
        """Mistake to a context, or to a function of a chat's inputs."""
        return {"images before the text": self.images_first} | self.model_mistakes()


class PixtralVlm(SmallVlm):
    """Pixtral's tower and Mistral 3's projector."""

    # llama.cpp's converter knows the numbered projector modules, up to 2, only below the layer count
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, LONGEST = 32, 2, 3, 48, 14, 196

    def pixtral_config(self):
        return {
            "attention_dropout": 0, "dtype": "bfloat16", "head_dim": self.WIDTH // self.TOWER_HEADS,
            "hidden_act": "silu", "hidden_size": self.WIDTH, "image_size": self.LONGEST,
            "initializer_range": 0.02, "intermediate_size": self.TOWER_FF, "model_type": "pixtral",
            "num_attention_heads": self.TOWER_HEADS, "num_channels": 3, "num_hidden_layers": self.TOWER_LAYERS,
            "patch_size": self.PATCH, "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
        }

    def pixtral_weights(self, tower, projector):
        width = self.WIDTH
        t = {f"{tower}.patch_conv.weight": rand(width, 3, self.PATCH, self.PATCH, std=0.1),
             f"{tower}.ln_pre.weight": norm(width)}
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.transformer.layers.{layer}"
            t |= {f"{p}.attention_norm.weight": norm(width), f"{p}.ffn_norm.weight": norm(width)}
            t |= {f"{p}.attention.{name}_proj.weight": rand(width, width, std=0.4) for name in "qkvo"}
            shapes = {"gate": (self.TOWER_FF, width), "up": (self.TOWER_FF, width), "down": (width, self.TOWER_FF)}
            t |= {f"{p}.feed_forward.{name}_proj.weight": rand(*shape, std=0.3) for name, shape in shapes.items()}
        return t | {
            f"{projector}.norm.weight": norm(width),
            f"{projector}.patch_merger.merging_layer.weight": rand(width, 4 * width, std=0.2),
            f"{projector}.linear_1.weight": rand(HIDDEN, width, std=0.3),
            f"{projector}.linear_2.weight": rand(HIDDEN, HIDDEN, std=0.3),
        }

    def pixtral_processor(self, kind):
        from transformers.models.pixtral.image_processing_pil_pixtral import PixtralImageProcessorPil

        config = self.read("processor_config.json")
        settings = {k: v for k, v in config["image_processor"].items()
                    if v is not None and k not in ("image_processor_type", "processor_class")}
        own = {k: v for k, v in config.items() if k not in ("image_processor", "processor_class")}
        return kind(PixtralImageProcessorPil(**settings), self.tokenizer,
                    chat_template=(self.out / "chat_template.jinja").read_text(), **own)

    def tower_mistakes(self):
        from transformers.models.pixtral import modeling_pixtral

        images = self.processor.image_processor
        columns_first = lambda forward: lambda rotary, x, positions: forward(rotary, x, positions.flip(-1))
        return {
            "adjacent rotary pairs in the tower": lambda: patched(modeling_pixtral, "apply_rotary_pos_emb",
                                                                  lambda _: interleaved_rotary),
            "rows read as columns": lambda: patched(modeling_pixtral.PixtralVisionRotaryEmbedding, "forward",
                                                    columns_first),
            "SigLIP's normalization": lambda: patched(images, "image_mean", lambda _: [0.5] * 3),
            "a bilinear resize": lambda: patched(images, "resample", lambda _: 2),
        }


class LightOnOcr(PixtralVlm):
    SPECIALS = {"<|begin|>": "<|im_start|>", "<|end|>": "<|im_end|>", "<|pad|>": "<|endoftext|>",
                "[gMASK]": "<|vision_end|>", "<|user|>": "<|vision_pad|>", "<|endoftext|>": "<|reserved|>",
                "<|observation|>": "<|image_pad|>"}
    GGUF_PRE = "qwen2"
    PATCH, LONGEST = PixtralVlm.PATCH, PixtralVlm.LONGEST
    PROCESSOR = {
        "image_break_token": "<|vision_pad|>", "image_end_token": "<|vision_end|>",
        "image_processor": {
            "crop_size": None, "data_format": "channels_first", "default_to_square": True, "do_convert_rgb": True,
            "do_normalize": True, "do_pad": None, "do_rescale": True, "do_resize": True, "image_mean": CLIP_MEAN,
            "image_processor_type": "PixtralImageProcessorFast", "image_std": CLIP_STD, "patch_size": PATCH,
            "processor_class": "PixtralProcessor", "resample": 3, "rescale_factor": 0.00392156862745098,
            "size": {"longest_edge": LONGEST},
        },
        "image_token": "<|image_pad|>", "patch_size": PATCH, "processor_class": "PixtralProcessor",
        "spatial_merge_size": 2,
    }
    TEMPLATE = """{% set image_count = namespace(value=0) %}
{% for message in messages %}
{% if loop.first and message['role'] != 'system' %}
<|im_start|>system<|im_end|>
{% endif %}
<|im_start|>{{ message['role'] }}
{% if message['content'] is string %}
{{ message['content'] }}<|im_end|>
{% else %}
{% for content in message['content'] %}
{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}
{% set image_count.value = image_count.value + 1 %}
{% if add_vision_id %}
Picture {{ image_count.value }}:
{% endif -%}
<|image_pad|>
{%- elif 'text' in content %}
{{ content['text'] }}
{% endif %}
{% endfor %}
<|im_end|>
{% endif %}
{% endfor %}
{% if add_generation_prompt %}
<|im_start|>assistant
{% endif %}"""

    def config(self):
        return {
            "architectures": ["LightOnOCRForConditionalGeneration"], "dtype": "bfloat16",
            "eos_token_id": self.token("<|im_end|>"), "image_token_id": self.token("<|image_pad|>"),
            "model_type": "mistral3", "multimodal_projector_bias": False, "pad_token_id": self.token("<|endoftext|>"),
            "projector_hidden_act": "gelu", "spatial_merge_size": 2,
            "text_config": {
                "architectures": ["Qwen3ForCausalLM"], "attention_bias": False, "attention_dropout": 0,
                "dtype": "bfloat16", "head_dim": HEAD_DIM, "hidden_act": "silu", "hidden_size": HIDDEN,
                "initializer_range": 0.02, "intermediate_size": FF, "layer_types": ["full_attention"] * LAYERS,
                "max_position_embeddings": 1024, "max_window_layers": LAYERS, "model_type": "qwen3",
                "num_attention_heads": HEADS, "num_hidden_layers": LAYERS, "num_key_value_heads": KV_HEADS,
                "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
                "rope_theta": 1000000, "sliding_window": None, "use_cache": True, "use_sliding_window": False,
                "tie_word_embeddings": True, "vocab_size": VOCAB, "use_qk_norm": True,
            },
            "use_cache": False,
            "vision_config": self.pixtral_config() | {"rope_theta": 10000},
            "vision_feature_layer": -1,
        }

    def weights(self):
        t = decoder_weights("model.language_model", qk_norm=True)
        return t | self.pixtral_weights("model.vision_encoder", "model.vision_projection")

    def write_processor(self):
        (self.out / "processor_config.json").write_text(json.dumps(self.PROCESSOR, indent=1) + "\n")
        (self.out / "chat_template.jinja").write_text(self.TEMPLATE)
        self.edit_tokenizer_config(add_bos_token=False, bos_token=None, image_token="<|image_pad|>",
                                   image_break_token="<|vision_pad|>", image_end_token="<|vision_end|>")

    def load(self, dtype=torch.float32, device="cpu"):
        from transformers import AutoTokenizer, LightOnOcrConfig, LightOnOcrForConditionalGeneration, LightOnOcrProcessor

        # the published `model_type` is Mistral 3's
        config = LightOnOcrConfig(**{k: v for k, v in self.read("config.json").items() if k != "model_type"})
        self.image_token = config.image_token_id
        self.load_model(LightOnOcrForConditionalGeneration, dtype, device, config=config)
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        self.processor = self.pixtral_processor(LightOnOcrProcessor)

    def model_mistakes(self):
        from transformers.models.qwen3 import modeling_qwen3

        return self.tower_mistakes() | {
            "adjacent rotary pairs in the text": lambda: patched(modeling_qwen3, "apply_rotary_pos_emb",
                                                                 lambda _: interleaved_rotary),
        }


class MistralSmall4(PixtralVlm):
    """FP8 as published: a scale per linear layer and per expert, and static activation scales."""

    # replaced in this order
    SPECIALS = {"<|begin|>": "<s>", "<|end|>": "</s>", "<|pad|>": "<pad>", "[gMASK]": "[IMG_BREAK]", "<|user|>": "[INST]",
                "<|endoftext|>": "[/INST]", "<|observation|>": "[IMG]"}
    ADDED = ["[IMG_END]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
    GGUF_PRE = "tekken"
    EXPERTS, EXPERT_FF, Q_RANK, KV_RANK, NOPE, ROPE, VALUE = 6, 32, 24, 20, 8, 8, 12
    # past it a query is scaled more the further on it is
    ORIGINAL_CONTEXT = 32
    QUANTIZED = ("_proj.weight", "_proj_with_mqa.weight", "_proj")
    UNREAD = ("mlp.experts.",)
    TEMPLATE = (
        "{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}{% if loop.first %}"
        "{{ '[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS]' }}{% endif %}[INST]"
        "{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for block in m['content'] %}"
        "{% if block['type'] == 'text' %}{{ block['text'] }}{% else %}[IMG]{% endif %}{% endfor %}{% endif %}[/INST]"
        "{% else %}{% if m['content'] is string %}{{ m['content'] }}{% else %}{{ m['content'][0]['text'] }}{% endif %}"
        "{{ eos_token }}{% endif %}{% endfor %}"
    )

    def config(self):
        return {
            "architectures": ["Mistral3ForConditionalGeneration"], "dtype": "bfloat16",
            "image_token_index": self.token("[IMG]"), "model_type": "mistral3", "multimodal_projector_bias": False,
            "projector_hidden_act": "gelu",
            "quantization_config": {
                "activation_scheme": "static", "dequantize": False,
                "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head"],
                "quant_method": "fp8", "weight_block_size": None,
            },
            "spatial_merge_size": 2,
            "text_config": {
                "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": 0, "eos_token_id": 1,
                "first_k_dense_replace": 0, "head_dim": self.NOPE + self.ROPE, "hidden_act": "silu",
                "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": FF,
                "kv_lora_rank": self.KV_RANK, "max_position_embeddings": 1024, "mlp_bias": False,
                "model_type": "mistral4", "moe_intermediate_size": self.EXPERT_FF, "n_group": 1,
                "n_routed_experts": self.EXPERTS, "n_shared_experts": 1, "norm_topk_prob": True,
                "num_attention_heads": HEADS, "num_experts_per_tok": 2, "num_hidden_layers": LAYERS,
                "num_key_value_heads": HEADS, "pad_token_id": 2, "pretraining_tp": 1, "q_lora_rank": self.Q_RANK,
                "qk_head_dim": self.NOPE + self.ROPE, "qk_nope_head_dim": self.NOPE, "qk_rope_head_dim": self.ROPE,
                "rms_norm_eps": 1e-06, "rope_interleave": True,
                "rope_parameters": {
                    "beta_fast": 32.0, "beta_slow": 1.0, "factor": 1024 / self.ORIGINAL_CONTEXT,
                    "llama_4_scaling_beta": 0.1, "mscale": 1.0, "mscale_all_dim": 1.0,
                    "original_max_position_embeddings": self.ORIGINAL_CONTEXT, "rope_theta": 10000.0,
                    "rope_type": "yarn", "type": "yarn",
                },
                "routed_scaling_factor": 1.0, "sliding_window": None, "tie_word_embeddings": False, "topk_group": 1,
                "use_cache": True, "v_head_dim": self.VALUE, "vocab_size": VOCAB,
            },
            "tie_word_embeddings": False, "vision_config": self.pixtral_config(), "vision_feature_layer": -1,
        }

    def weights(self):
        text, wide = "language_model.model", 2 * self.EXPERT_FF
        t = {f"{text}.embed_tokens.weight": rand(VOCAB, HIDDEN, std=0.5), f"{text}.norm.weight": norm(HIDDEN),
             "language_model.lm_head.weight": rand(VOCAB, HIDDEN, std=0.3)}
        # an image token in an answer would have no image
        t["language_model.lm_head.weight"][self.token("[IMG]")] = 0
        for layer in range(LAYERS):
            p = f"{text}.layers.{layer}"
            t |= {f"{p}.input_layernorm.weight": norm(HIDDEN), f"{p}.post_attention_layernorm.weight": norm(HIDDEN),
                  f"{p}.self_attn.q_a_layernorm.weight": norm(self.Q_RANK),
                  f"{p}.self_attn.kv_a_layernorm.weight": norm(self.KV_RANK),
                  f"{p}.mlp.gate.weight": rand(self.EXPERTS, HIDDEN, std=0.3)}
            shapes = {
                "self_attn.q_a_proj": (self.Q_RANK, HIDDEN),
                "self_attn.q_b_proj": (HEADS * (self.NOPE + self.ROPE), self.Q_RANK),
                "self_attn.kv_a_proj_with_mqa": (self.KV_RANK + self.ROPE, HIDDEN),
                "self_attn.kv_b_proj": (HEADS * (self.NOPE + self.VALUE), self.KV_RANK),
                "self_attn.o_proj": (HIDDEN, HEADS * self.VALUE),
                "mlp.shared_experts.gate_proj": (self.EXPERT_FF, HIDDEN),
                "mlp.shared_experts.up_proj": (self.EXPERT_FF, HIDDEN),
                "mlp.shared_experts.down_proj": (HIDDEN, self.EXPERT_FF),
            }
            t |= {f"{p}.{name}.weight": rand(*shape, std=0.3) for name, shape in shapes.items()}
            # the gate and up halves differ in size, as do the experts
            size = 0.5 + torch.arange(self.EXPERTS).view(-1, 1, 1) / self.EXPERTS
            t[f"{p}.mlp.experts.gate_up_proj"] = size * rand(self.EXPERTS, wide, HIDDEN, std=0.3)
            t[f"{p}.mlp.experts.down_proj"] = size.flip(0) * rand(self.EXPERTS, HIDDEN, self.EXPERT_FF, std=0.3)
        return self.quantized(t) | self.pixtral_weights("vision_tower", "multi_modal_projector")

    def quantized(self, weights):
        t = {}
        for name, weight in weights.items():
            if not name.endswith(self.QUANTIZED):
                t[name] = weight
                continue
            experts = weight.dim() == 3
            largest = weight.float().abs().amax((-2, -1), keepdim=experts)
            # four bits, so that a product with an FP8 value is a BF16 value and the GGUF loses nothing
            exponent = torch.floor(torch.log2(largest / FP8_MAX)) - 3
            scale = torch.ceil(largest / FP8_MAX / exponent.exp2()) * exponent.exp2()
            t[name] = (weight.float() / scale).to(torch.float8_e4m3fn)
            t[f"{name}_scale_inv"] = scale
            t[f"{name.removesuffix('weight')}{'_' * experts}activation_scale"] = \
                0.01 + 0.01 * torch.rand(self.EXPERTS if experts else ())
        return t

    def stored(self, name, tensor):
        return tensor if tensor.dtype == torch.float8_e4m3fn else super().stored(name, tensor)

    def write_processor(self):
        processor = LightOnOcr.PROCESSOR
        images = {k: v for k, v in processor["image_processor"].items()
                  if v is not None and k not in ("default_to_square", "processor_class")}
        (self.out / "processor_config.json").write_text(json.dumps({
            "image_break_token": "[IMG_BREAK]", "image_end_token": "[IMG_END]", "image_processor": images,
            "image_token": "[IMG]", "patch_size": self.PATCH, "processor_class": "PixtralProcessor",
            "spatial_merge_size": 2}, indent=1) + "\n")
        (self.out / "chat_template.jinja").write_text(self.TEMPLATE)
        (self.out / "generation_config.json").write_text(json.dumps(
            {"bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2}) + "\n")
        self.edit_tokenizer_config(backend="tokenizers", processor_class="PixtralProcessor",
                                   tokenizer_class="TokenizersBackend")

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer, Mistral3Config, Mistral3ForConditionalGeneration, PixtralProcessor

        config = Mistral3Config.from_pretrained(self.out)
        config.quantization_config["dequantize"] = True
        self.load_model(Mistral3ForConditionalGeneration, dtype, device, config=config, **kwargs)
        # a dequantized layer keeps its scale's type
        self.model.to(dtype)
        self.scale_experts()
        self.image_token = config.image_token_id
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        self.processor = self.pixtral_processor(PixtralProcessor)

    # the processor asks the image processor for whole merged patches
    def pixels(self, image):
        return self.processor(text=["[IMG]"], images=[image], return_tensors="pt")["pixel_values"][0]

    def scale_experts(self):
        """Transformers' dequantizing load leaves the stacked experts' scales out; its own dequantization puts them in."""
        from transformers.integrations.finegrained_fp8 import Fp8Dequantize

        with safe_open(self.out / "model.safetensors", "pt") as file:
            for i, layer in enumerate(self.model.model.language_model.layers):
                for name in ["gate_up_proj", "down_proj"]:
                    key = f"language_model.model.layers.{i}.mlp.experts.{name}"
                    codes, scale = file.get_tensor(key), file.get_tensor(f"{key}_scale_inv")
                    weight = getattr(layer.mlp.experts, name)
                    weight.data = Fp8Dequantize(None)._dequantize_one(codes, scale, weight.dtype).to(weight.device)

    def model_mistakes(self):
        from transformers.models.mistral4 import modeling_mistral4

        text = self.model.model.language_model
        attention, rotary = [layer.self_attn for layer in text.layers], text.rotary_emb
        half_split = lambda _: lambda q, k, cos, sin, **_: modeling_mistral4.apply_rotary_pos_emb(q, k, cos, sin)

        @contextmanager
        def scaled(by):
            kept = [layer.scaling for layer in attention]
            for layer in attention:
                layer.scaling = by * layer.scaling
            yield
            for layer, scaling in zip(attention, kept):
                layer.scaling = scaling

        @contextmanager
        def swapped_experts():
            weights = [layer.mlp.experts.gate_up_proj for layer in text.layers]
            kept = [weight.data for weight in weights]
            for weight in weights:
                weight.data = weight.data.flip(0)
            yield
            for weight, data in zip(weights, kept):
                weight.data = data

        @contextmanager
        def transposed_experts():
            weights = [layer.mlp.experts.gate_up_proj for layer in text.layers]
            for weight in weights:
                weight.data = weight.data.transpose(1, 2)
            yield
            for weight in weights:
                weight.data = weight.data.transpose(1, 2)

        plain = modeling_mistral4.yarn_get_mscale(rotary.config.rope_parameters["factor"]) ** -2
        unscaled = 1 / (10000 ** (torch.arange(0, self.ROPE, 2) / self.ROPE))
        return self.tower_mistakes() | {
            "half-split rotary pairs in the text": lambda: patched(
                modeling_mistral4, "apply_rotary_pos_emb_interleave", half_split),
            "no query temperature": lambda: patched(modeling_mistral4, "get_llama_4_attn_scale",
                                                    lambda _: lambda *_: torch.ones(1)),
            "no YaRN": lambda: patched(rotary, "inv_freq", lambda _: unscaled),
            "no YaRN scale on the softmax": lambda: scaled(plain),
            "the gates and ups of other experts": swapped_experts,
            "the experts transposed": transposed_experts,
            "no line breaks in the images": lambda: patched(self.processor, "image_break_token", lambda _: "[IMG_END]"),
            "a resize to patches, not merged patches": lambda: patched(
                self.processor, "_process_images",
                lambda _: lambda images, **k: transformers.ProcessorMixin._process_images(
                    self.processor, images, **k | {"patch_size": self.PATCH})),
        }


class CommandAPlus(SmallVlm):
    """SigLIP over tiles in front of Cohere 2's MoE; Command A Vision differs in its dense layers alone."""

    # replaced in this order
    SPECIALS = {"<|begin|>": "<BOS_TOKEN>", "<|end|>": "<|END_OF_TURN_TOKEN|>", "<|pad|>": "<PAD>",
                "[gMASK]": "<|IMG_PATCH|>", "<|user|>": "<|START_OF_IMG|>", "<|endoftext|>": "<|END_OF_IMG|>",
                "<|observation|>": "<|IMG_LINE_BREAK|>"}
    ADDED = ["<|START_OF_TURN_TOKEN|>", "<|USER_TOKEN|>", "<|CHATBOT_TOKEN|>"]
    GGUF_PRE = "cohere2moe"
    # as published, a tile has as many tokens as a patch has pixels; llama.cpp's converter knows the projector's second
    # linear only below the layer count
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, SIDE, ALIGN, MAX_TILES = 32, 2, 3, 48, 4, 32, 48, 6
    # every expert is chosen: hundreds of image tokens would leave some between two, which rounding then decides
    EXPERTS, SHARED, TEXT_LAYERS = 2, 2, 4
    TEMPLATE = (
        "{{ bos_token }}{% for m in messages %}<|START_OF_TURN_TOKEN|>"
        "{{ '<|USER_TOKEN|>' if m['role'] == 'user' else '<|CHATBOT_TOKEN|>' }}"
        "{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for content in m['content'] %}"
        "{% if content.type|lower == 'text' %}{{ content.text }}{% elif content.type|lower == 'image' %}<|IMG_PATCH|>"
        "{% endif %}{% endfor %}{% endif %}<|END_OF_TURN_TOKEN|>{% endfor %}"
        "{% if add_generation_prompt %}<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>{% endif %}"
    )

    def text_config(self):
        return published_tiny.COHERE2_MOE | {
            "_sliding_window_pattern": 4, "bos_token_id": 0, "eos_token_id": 1, "first_k_dense_replace": 0,
            "head_dim": HEAD_DIM, "hidden_size": HIDDEN, "intermediate_size": FF, "layer_switch": 4,
            "layer_types": [*["sliding_attention"] * 3, "full_attention"], "max_position_embeddings": 1024,
            "norm_topk_prob": True, "num_attention_heads": HEADS, "num_experts": self.EXPERTS,
            "num_hidden_layers": self.TEXT_LAYERS, "num_key_value_heads": KV_HEADS, "num_shared_experts": self.SHARED,
            "order_of_interleaved_layers": "local_attn_first", "pad_token_id": 2,
            "position_embedding_type": "rope_gptj", "prefix_dense_intermediate_size": 4 * FF, "rms_norm_eps": None,
            "rope_parameters": {"rope_theta": 50000, "rope_type": "default"}, "rotary_pct": 1.0, "sliding_window": 24,
            "tie_word_embeddings": True, "use_embedding_sharing": True, "vocab_size": VOCAB,
        }

    def config(self):
        return {
            "adapter_layer_norm_eps": 1e-06, "alignment_activation_fn": "swiglu",
            "alignment_intermediate_size": self.ALIGN, "architectures": ["Cohere2VisionForConditionalGeneration"],
            "downsample_factor": 2, "dtype": "bfloat16", "enable_adapter_layer_norm": False,
            "image_token": self.token("<|IMG_PATCH|>"), "image_token_id": self.token("<|IMG_PATCH|>"),
            "max_splits_per_img": self.MAX_TILES, "model_type": "cohere2_vision", "text_config": self.text_config(),
            "tie_word_embeddings": True,
            "vision_config": {
                "attention_dropout": 0.0, "dtype": "bfloat16", "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": self.WIDTH, "image_size": self.SIDE, "intermediate_size": self.TOWER_FF,
                "layer_norm_eps": 1e-06, "model_type": "siglip_vision_model", "num_attention_heads": self.TOWER_HEADS,
                "num_channels": 3, "num_hidden_layers": self.TOWER_LAYERS, "patch_size": self.PATCH,
                "vision_use_head": False,
            },
            "vision_feature_layer": -1, "vision_feature_select_strategy": "full",
        }

    def weights(self):
        tower = siglip_weights("model.vision_tower.vision_model", self.WIDTH, self.TOWER_FF, self.TOWER_LAYERS,
                               self.PATCH, (self.SIDE // self.PATCH) ** 2, "self_attn.out_proj")
        projector = "model.multi_modal_projector"
        t = published_tiny.cohere_weights(self.text_config(), "model.language_model", std=0.2) | tower \
            | linear_weights(f"{projector}.linear_1", self.ALIGN, 4 * self.WIDTH, std=0.2) \
            | linear_weights(f"{projector}.linear_2", HIDDEN, self.ALIGN // 2, std=0.3)
        return t

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps({
            "crop_size": None, "crop_to_patches": True, "data_format": "channels_first", "default_to_square": True,
            "device": None, "disable_grouping": None, "do_center_crop": None, "do_convert_rgb": True,
            "do_normalize": True, "do_rescale": True, "do_resize": True, "downsample_factor": 2,
            "end_of_img_token": "<|END_OF_IMG|>", "image_mean": [0.5] * 3,
            "image_processor_type": "Cohere2VisionImageProcessorFast", "image_std": [0.5] * 3,
            "img_line_break_token": "<|IMG_LINE_BREAK|>", "img_patch_token": "<|IMG_PATCH|>", "img_size": self.SIDE,
            "input_data_format": None, "max_patches": self.MAX_TILES, "min_patches": 1, "patch_size": self.PATCH,
            "processor_class": "Cohere2VisionProcessor", "resample": 3, "rescale_factor": 0.00392156862745098,
            "return_tensors": None, "size": {"height": self.SIDE, "width": self.SIDE},
            "start_of_img_token": "<|START_OF_IMG|>"}, indent=1) + "\n")
        (self.out / "chat_template.jinja").write_text(self.TEMPLATE)
        named = {"boi_token": "<|START_OF_IMG|>", "eoi_token": "<|END_OF_IMG|>", "image_token": "<|IMG_PATCH|>",
                 "img_line_break_token": "<|IMG_LINE_BREAK|>"}
        self.edit_tokenizer_config(add_bos_token=True, extra_special_tokens=named, tokenizer_class="TokenizersBackend",
                                   **named)

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import (AutoTokenizer, Cohere2VisionForConditionalGeneration, Cohere2VisionImageProcessor,
                                  Cohere2VisionProcessor)

        self.load_model(Cohere2VisionForConditionalGeneration, dtype, device, **kwargs)
        self.image_token = self.token("<|IMG_PATCH|>")
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        images = Cohere2VisionImageProcessor.from_pretrained(self.out)
        # there is no Pillow variant, and Torchvision rounds otherwise
        images.resize = self.resize
        self.processor = Cohere2VisionProcessor(images, self.tokenizer, chat_template=self.TEMPLATE)

    @staticmethod
    def resize(image, size, resample=None, **_):
        side = (size.width, size.height)
        pillow = [Image.fromarray(each.permute(1, 2, 0).byte().numpy()).resize(side, Image.Resampling.BICUBIC)
                  for each in image]
        return torch.stack([torch.from_numpy(np.array(each)).permute(2, 0, 1) for each in pillow])

    def pixels(self, image):
        return self.processor.image_processor([image], return_tensors="pt")["pixel_values"]

    def model_mistakes(self):
        from transformers.models.cohere2_moe import modeling_cohere2_moe as moe

        model, text = self.model.model, self.model.model.language_model
        projector, images = model.multi_modal_projector, self.processor.image_processor
        routers = [layer.mlp.gate for layer in text.layers]
        blocks = [layer.mlp for layer in text.layers]
        half_split = lambda x: torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), -1)

        @contextmanager
        def each(modules, name, value):
            kept = [getattr(module, name) for module in modules]
            for module in modules:
                setattr(module, name, value)
            yield
            for module, old in zip(modules, kept):
                setattr(module, name, old)

        def swapped_gate(old):
            def forward(features):
                gate, x = projector.linear_1(projector.pixel_shuffle(features)).chunk(2, -1)
                return projector.linear_2(projector.act(gate) * x)
            return forward

        def rows_first(old):
            def shuffle(features):
                tiles, patches, width = features.shape
                side = int(patches ** 0.5)
                merged = features.view(tiles, side // 2, 2, side // 2, 2, width).permute(0, 1, 3, 4, 2, 5)
                return merged.reshape(tiles, side // 2, side // 2, 4 * width)
            return shuffle

        attention = [layer.self_attn for layer in text.layers]
        crop = images.crop_image_to_patches
        return {
            "half-split rotary pairs in the text": lambda: patched(moe, "rotate_half", lambda _: half_split),
            "rotary positions in the global layer": lambda: each(attention, "force_rope", True),
            "no sliding window": lambda: patched(self, "answer", self.without_window),
            "scores that do not sum to one": lambda: each(routers, "norm_topk_prob", False),
            "a softmax router": lambda: each(routers, "expert_selection_fn", "softmax"),
            "routed and shared experts summed": lambda: each(blocks, "shared_expert_combination_strategy", "sum"),
            "the projector's halves swapped": lambda: patched(projector, "forward", swapped_gate),
            "patches merged down the columns": lambda: patched(projector, "pixel_shuffle", rows_first),
            "no post norm in the tower": lambda: patched(
                model.vision_tower, "post_layernorm", lambda _: torch.nn.Identity()),
            "no thumbnail": lambda: patched(
                images, "crop_image_to_patches", lambda _: lambda *a, **k: crop(*a, **k | {"use_thumbnail": False})),
            "no line breaks after the tiles": lambda: patched(
                self.processor, "img_line_break_token", lambda _: "<|END_OF_IMG|>"),
        }

    def without_window(self, answer):
        layers = self.model.model.language_model.layers

        def wide(*args, **kwargs):
            kept = self.model.config.text_config.sliding_window
            self.model.config.text_config.sliding_window = 1 << 16
            for layer in layers:
                layer.self_attn.sliding_window = layer.self_attn.sliding_window and 1 << 16
            out = answer(*args, **kwargs)
            self.model.config.text_config.sliding_window = kept
            for layer in layers:
                layer.self_attn.sliding_window = layer.self_attn.sliding_window and kept
            return out
        return wide


class JanusPro(SmallVlm):
    BOS, EOS, PAD = "<\uff5cbegin\u2581of\u2581sentence\uff5c>", "<\uff5cend\u2581of\u2581sentence\uff5c>", "<\uff5c\u2581pad\u2581\uff5c>"
    SPECIALS = {"<|begin|>": BOS, "<|end|>": EOS, "<|pad|>": PAD, "[gMASK]": "<begin_of_image>",
                "<|user|>": "<end_of_image>", "<|endoftext|>": "<image_placeholder>",
                "<|observation|>": "<patch_placeholder>"}
    GGUF_PRE = "deepseek-llm"
    ABSENT = ("model.vqmodel.", "model.generation_")
    WIDTH, TOWER_HEADS, TOWER_LAYERS, PATCH, IMAGE = 32, 2, 3, 16, 96
    TEMPLATE = (
        "{%set seps=['\n\n','" + EOS + "']%}{%set i=0%}{%for message in messages%}"
        "{%if message['role']|lower=='user'%}<|User|>: {%elif message['role']|lower=='assistant'%}<|Assistant|>:"
        "{%if not (loop.last and not add_generation_prompt and message['content'][0]['type']=='text' and "
        "message['content'][0]['text']=='')%} {%endif%}{%else%}{{message['role'].capitalize()}}: {%endif%}"
        "{%for content in message['content']%}{%if content['type']=='image'%}{%if not loop.first%}{{'\n'}}{%endif%}"
        "<image_placeholder>{%if not loop.last%}{{'\n'}}{%endif%}{%elif content['type']=='text'%}"
        "{%set text=content['text']%}{%if loop.first%}{%set text=text.lstrip()%}{%endif%}"
        "{%if loop.last%}{%set text=text.rstrip()%}{%endif%}"
        "{%if not loop.first and message['content'][loop.index0-1]['type']=='text'%}{{' '+text}}{%else%}{{text}}"
        "{%endif%}{%endif%}{%endfor%}{%if not loop.last or add_generation_prompt%}{%if message['role']|lower=='user'%}"
        "{{seps[0]}}{%else%}{{seps[1]}}{%endif%}{%endif%}{%endfor%}{%if add_generation_prompt%}<|Assistant|>:{%endif%}"
    )
    PROCESSOR = {
        "background_color": [127] * 3, "do_convert_rgb": None, "do_normalize": True, "do_rescale": True,
        "do_resize": True, "image_mean": [0.5] * 3, "image_processor_type": "JanusImageProcessor",
        "image_std": [0.5] * 3, "min_size": 14, "processor_class": "JanusProcessor", "resample": 3,
        "rescale_factor": 0.00392156862745098, "size": {"height": IMAGE, "width": IMAGE},
    }

    def config(self):
        ends = {"bos_token_id": self.token(self.BOS), "eos_token_id": self.token(self.EOS),
                "pad_token_id": self.token(self.PAD)}
        return {
            "architectures": ["JanusForConditionalGeneration"], "image_token_id": self.token("<image_placeholder>"),
            "model_type": "janus", "text_config": llama_text(**ends), "torch_dtype": "bfloat16",
            "vision_config": {
                "attention_bias": True, "attention_dropout": 0.0, "depth": 2, "hidden_act": "gelu",
                "hidden_dropout_rate": 0.0, "hidden_size": self.WIDTH, "image_size": self.IMAGE,
                "initializer_range": 0.02, "layer_norm_eps": 1e-06, "mlp_ratio": 4.0,
                "model_type": "janus_vision_model", "num_attention_heads": self.TOWER_HEADS, "num_channels": 3,
                "num_hidden_layers": self.TOWER_LAYERS, "num_image_tokens": (self.IMAGE // self.PATCH) ** 2,
                "patch_size": self.PATCH, "projection_dim": HIDDEN, "projection_dropout": 0.0, "use_qk_norm": False,
            },
            "vq_config": {
                "base_channels": 32, "channel_multiplier": [1], "depth": 2, "double_latent": False, "dropout": 0.0,
                "embed_dim": 8, "hidden_act": "gelu", "image_token_embed_dim": HIDDEN, "in_channels": 3,
                "initializer_range": 0.02, "latent_channels": 32, "model_type": "janus_vqgan", "num_embeddings": 32,
                "num_hidden_layers": 2, "num_patches": 6, "num_res_blocks": 1, "out_channels": 3,
                "projection_dim": HIDDEN,
            },
        }

    def weights(self):
        tower = "model.vision_model"
        t = decoder_weights("model.language_model") | {"lm_head.weight": rand(VOCAB, HIDDEN, std=0.3)}
        t |= siglip_weights(tower, self.WIDTH, 4 * self.WIDTH, self.TOWER_LAYERS, self.PATCH,
                            (self.IMAGE // self.PATCH) ** 2, "self_attn.projection_layer")
        return t | linear_weights("model.aligner.fc1", HIDDEN, self.WIDTH, std=0.3) \
            | linear_weights("model.aligner.hidden_layers.0", HIDDEN, HIDDEN, std=0.3)

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps(self.PROCESSOR, indent=1) + "\n")
        (self.out / "processor_config.json").write_text(json.dumps(
            {"processor_class": "JanusProcessor", "use_default_system_prompt": True}) + "\n")
        (self.out / "chat_template.jinja").write_text(self.TEMPLATE)
        ends = {name: self.token(getattr(self, name[:3].upper())) for name in ["bos_token_id", "eos_token_id",
                                                                               "pad_token_id"]}
        (self.out / "generation_config.json").write_text(json.dumps(ends) + "\n")
        self.edit_tokenizer_config(image_token="<image_placeholder>", boi_token="<begin_of_image>",
                                   eoi_token="<end_of_image>")
        path = self.out / "tokenizer.json"
        tokenizer = json.loads(path.read_text())
        opening = {"SpecialToken": {"id": self.BOS, "type_id": 0}}
        tokenizer["post_processor"] = {
            "type": "TemplateProcessing", "single": [opening, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [opening, {"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {self.BOS: {"id": self.BOS, "ids": [self.token(self.BOS)], "tokens": [self.BOS]}},
        }
        path.write_text(json.dumps(tokenizer))

    def load(self, dtype=torch.float32, device="cpu"):
        from transformers import AutoTokenizer, JanusForConditionalGeneration, JanusProcessor
        from transformers.models.janus.image_processing_pil_janus import JanusImageProcessorPil

        self.load_model(JanusForConditionalGeneration, dtype, device)
        self.image_token = self.model.config.image_token_id
        settings = {k: v for k, v in self.read("preprocessor_config.json").items()
                    if v is not None and k not in ("image_processor_type", "processor_class", "background_color")}
        vision = self.model.config.vision_config
        self.processor = JanusProcessor(
            JanusImageProcessorPil(**settings), AutoTokenizer.from_pretrained(self.out),
            chat_template=(self.out / "chat_template.jinja").read_text(), use_default_system_prompt=True,
            num_image_tokens=(vision.image_size // vision.patch_size) ** 2)

    def messages(self, turns, images):
        # its template reads parts only
        return [{"role": role, "content": [{"type": "image"} for _ in shown] + [{"type": "text", "text": text}]}
                for role, shown, text in turns]

    def model_mistakes(self):
        from transformers.models.janus import modeling_janus
        from transformers.models.llama import modeling_llama

        processor = self.processor.image_processor
        embeddings = modeling_janus.JanusVisionEmbeddings
        columns_first = lambda forward: lambda self, pixels, **kwargs: \
            forward(self, pixels.transpose(-1, -2), **kwargs)
        return {
            "adjacent rotary pairs in the text": lambda: patched(modeling_llama, "apply_rotary_pos_emb",
                                                                 lambda _: interleaved_rotary),
            "rows read as columns": lambda: patched(embeddings, "forward", columns_first),
            "CLIP's normalization": lambda: patched(processor, "image_mean", lambda _: CLIP_MEAN),
            "a bilinear resize": lambda: patched(processor, "resample", lambda _: 2),
            "black borders": lambda: patched(processor, "background_color", lambda _: (0, 0, 0)),
            "no default system prompt": lambda: patched(self.processor, "use_default_system_prompt", lambda _: False),
        }


class Sarashina2Vision(SmallVlm):
    """The published 8B: its code, which `--remote` names a download of, needs Transformers 4.47."""

    SPECIALS = {"<|begin|>": "<s>", "<|end|>": "</s>", "<|observation|>": "<|file|>", "<|user|>": "<|prefix|>",
                "<|endoftext|>": "<|suffix|>"}
    # the published pair has a SentencePiece vocabulary; any byte-level split reads this one alike
    GGUF_PRE = "qwen2"
    WIDTH, TOWER_HEADS, TOWER_LAYERS, PATCH = 32, 2, 3, 14
    MAX_PIXELS = 1016064
    TWO_IMAGES = False
    CHATS = [
        [("user", [], "Hello there")],
        [("user", [0], "Read this.")],
        [("user", [2], "Which side is torn?"), ("assistant", [], "The left."), ("user", [], LONG)],
        [("user", [1], LONG)],
    ]
    PROCESSOR = {
        "do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True, "image_mean": CLIP_MEAN,
        "image_processor_type": "Sarashina2VisionImageProcessor", "image_std": CLIP_STD, "max_pixels": 40000,
        "merge_size": 2, "min_pixels": 3136, "patch_size": PATCH, "processor_class": "Srashina2VisionProcessor",
        "resample": 3, "rescale_factor": 0.00392156862745098, "size": {"max_pixels": 40000, "min_pixels": 3136},
        "temporal_patch_size": 2,
    }
    TEMPLATE = (
        "{{ bos_token + '<|prefix|><|file|><|suffix|>A chat between a curious human and an artificial intelligence "
        "assistant. The assistant gives helpful, detailed, and polite answers to the human\\'s questions.\\n\\n' }}"
        "{% for message in messages %}{% if message['role'] == 'user' %}{{ '### Human: ' + message['content'] + '\\n' }}"
        "{% elif message['role'] == 'assistant' %}{{ 'Assistant: ' + message['content'] + '\\n' }}{% endif %}"
        "{% endfor %}{% if messages[-1]['role'] == 'user' %}{{ '### Assistant:' }}{% endif %}"
    )

    def config(self):
        return {
            "architectures": ["Sarashina2VisionForCausalLM"], "end_image_token_index": self.token("<|suffix|>"),
            "image_token_index": self.token("<|file|>"), "model_type": "sarashina2_vision",
            "start_image_token_index": self.token("<|prefix|>"),
            "text_config": {
                "architectures": ["LlamaForCausalLM"], "hidden_size": HIDDEN, "intermediate_size": FF,
                "max_position_embeddings": 1024, "model_type": "llama", "num_attention_heads": HEADS,
                "num_hidden_layers": LAYERS, "num_key_value_heads": KV_HEADS, "rms_norm_eps": 1e-05,
                "torch_dtype": "bfloat16", "vocab_size": VOCAB,
            },
            "torch_dtype": "bfloat16",
            "vision_config": {"depth": self.TOWER_LAYERS, "embed_dim": self.WIDTH, "hidden_size": HIDDEN,
                              "in_chans": 3, "model_type": "qwen2_vl", "num_heads": self.TOWER_HEADS,
                              "spatial_patch_size": self.PATCH},
        }

    def weights(self):
        width, ff, merged = self.WIDTH, 4 * self.WIDTH, 4 * self.WIDTH
        t = decoder_weights("llm.model") | {"llm.lm_head.weight": rand(VOCAB, HIDDEN, std=0.3)}
        t |= layer_norm("norm", HIDDEN) | layer_norm("visual.merger.ln_q", width)
        t["visual.patch_embed.proj.weight"] = rand(width, 3, 2, self.PATCH, self.PATCH, std=0.1)
        for layer in range(self.TOWER_LAYERS):
            p = f"visual.blocks.{layer}"
            t |= layer_norm(f"{p}.norm1", width) | layer_norm(f"{p}.norm2", width)
            t |= linear_weights(f"{p}.attn.qkv", 3 * width, width, std=0.4)
            t |= linear_weights(f"{p}.attn.proj", width, width, std=0.4)
            t |= linear_weights(f"{p}.mlp.fc1", ff, width, std=0.3) | linear_weights(f"{p}.mlp.fc2", width, ff, std=0.3)
        return t | linear_weights("visual.merger.mlp.0", merged, merged, std=0.2) \
            | linear_weights("visual.merger.mlp.2", HIDDEN, merged, std=0.2)

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps(self.PROCESSOR, indent=1) + "\n")
        (self.out / "processor_config.json").write_text(json.dumps({"processor_class": "Srashina2VisionProcessor"}) + "\n")
        (self.out / "chat_template.json").write_text(json.dumps({"chat_template": self.TEMPLATE}) + "\n")
        (self.out / "generation_config.json").write_text(json.dumps(
            {"bos_token_id": self.token("<s>"), "eos_token_id": self.token("</s>")}) + "\n")
        self.edit_tokenizer_config(add_bos_token=False)

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer

        modeling, self.processing = (published("published_sarashina2", self.remote, f"{kind}_sarashina2_vision")
                                     for kind in ["modeling", "processing"])
        self.load_model(modeling.Sarashina2VisionForCausalLM, dtype, device, **kwargs)
        self.image_token = self.model.config.image_token_index
        settings = {k: v for k, v in self.read("preprocessor_config.json").items()
                    if k not in ("auto_map", "image_processor_type", "processor_class", "size")}
        self.processing.Srashina2VisionProcessor.tokenizer_class = "PreTrainedTokenizerFast"
        self.processor = self.processing.Srashina2VisionProcessor(
            self.processing.Sarashina2VisionImageProcessor(**settings), AutoTokenizer.from_pretrained(self.out),
            chat_template=self.read("chat_template.json")["chat_template"])

    def messages(self, turns, images):
        # the template places the one image itself
        return [{"role": role, "content": text} for role, _, text in turns]

    def pixels(self, image):
        return self.processor.image_processor([image], return_tensors="pt")["pixel_values"]

    def without_norm(self):
        return patched(self.model, "norm", lambda _: torch.nn.Identity())

    @contextmanager
    def as_gguf(self):
        # llama.cpp's converter leaves out the norm and the most pixels, which every published size shares
        with self.without_norm(), patched(self.processor.image_processor, "max_pixels", lambda _: self.MAX_PIXELS):
            yield

    def model_mistakes(self):
        from transformers.models.llama import modeling_llama

        processor = self.processor.image_processor
        columns_first = lambda angles: lambda grid: angles(grid).unflatten(-1, (2, -1)).flip(-2).flatten(-2)
        smooth = lambda resize: lambda *args, **kwargs: resize(*args, antialias=True, **kwargs)
        return {
            "adjacent rotary pairs in the text": lambda: patched(modeling_llama, "apply_rotary_pos_emb",
                                                                 lambda _: interleaved_rotary),
            "rows read as columns": lambda: patched(self.model.visual, "rot_pos_emb", columns_first),
            "SigLIP's normalization": lambda: patched(processor, "image_mean", lambda _: [0.5] * 3),
            "an antialiased resize": lambda: patched(self.processing.F, "interpolate", smooth),
            "no norm after the merger": self.without_norm,
        }


class YoutuVl(SmallVlm):
    """Its published code needs Transformers 4.56."""

    SPECIALS = {"<|begin|>": "<|begin_of_text|>", "<|end|>": "<|end_of_text|>", "[gMASK]": "<|vision_start|>",
                "<|user|>": "<|vision_end|>", "<|observation|>": "<|image_pad|>"}
    GGUF_PRE = "youtu"
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, OUTPUT = 32, 2, 3, 48, 16, "self_attn.out_proj"
    Q_RANK, KV_RANK, NOPE, ROPE, VALUE = 48, 32, 16, 8, 12
    PROCESSOR = {
        "processor_class": "YoutuVLProcessor", "do_convert_rgb": None, "do_normalize": True, "do_rescale": True,
        "do_resize": True, "image_mean": [0.5] * 3, "image_processor_type": "Siglip2ImageProcessorFast",
        "image_std": [0.5] * 3, "max_num_patches": 256, "patch_size": PATCH, "resample": 2,
        "rescale_factor": 0.00392156862745098,
    }
    TEMPLATE = (
        "{% set image_count = namespace(value=0) %}{% set video_count = namespace(value=0) %}"
        "{% for message in messages %}{% if loop.first and message['role'] != 'system' %}<|begin_of_text|>system\n"
        "You are a helpful assistant.<|end_of_text|>\n{% endif %}<|begin_of_text|>{{ message['role'] }}\n"
        "{% if message['content'] is string %}{{ message['content'] }}<|end_of_text|>\n{% else %}"
        "{% for content in message['content'] %}{% if content['type'] == 'image' or 'image' in content or "
        "'image_url' in content %}{% set image_count.value = image_count.value + 1 %}{% if add_vision_id %}"
        "Picture {{ image_count.value }}: {% endif %}<|vision_start|><|image_pad|><|vision_end|>{% endif %}"
        "{% endfor %}{% for content in message['content'] %}{% if 'text' in content %}{{ content['text'] }}{% endif %}"
        "{% endfor %}<|end_of_text|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|begin_of_text|>assistant\n"
        "{% endif %}"
    )

    def config(self):
        return {
            "architectures": ["YoutuVLForConditionalGeneration"], "attention_bias": False, "attention_dropout": 0.0,
            "bos_token_id": self.token("<|begin_of_text|>"), "eos_token_id": self.token("<|end_of_text|>"),
            "head_dim": self.ROPE, "hidden_act": "silu", "hidden_size": HIDDEN,
            "image_token_id": self.token("<|image_pad|>"), "intermediate_size": FF, "kv_lora_rank": self.KV_RANK,
            "max_position_embeddings": 1024, "mlp_bias": False, "model_type": "youtu_vl", "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS, "num_key_value_heads": HEADS, "pad_token_id": self.token("<|end_of_text|>"),
            "q_lora_rank": self.Q_RANK, "qk_head_dim": self.NOPE + self.ROPE, "qk_nope_head_dim": self.NOPE,
            "qk_rope_head_dim": self.ROPE, "rms_norm_eps": 1e-06, "rope_interleave": True, "rope_theta": 500000,
            "tie_word_embeddings": True, "torch_dtype": "bfloat16", "use_cache": False, "v_head_dim": self.VALUE,
            "vision_config": {
                "attention_dropout": 0.0, "hidden_act": "gelu_pytorch_tanh", "hidden_size": self.WIDTH,
                "intermediate_size": self.TOWER_FF, "layer_norm_eps": 1e-06, "model_type": "siglip2_vision_model",
                "num_attention_heads": self.TOWER_HEADS, "num_channels": 3, "num_hidden_layers": self.TOWER_LAYERS,
                "num_patches": 4096, "out_hidden_size": HIDDEN, "patch_size": self.PATCH, "tokens_per_second": 2,
                "torch_dtype": "bfloat16", "vision_use_head": False, "window_size": 256,
                "fullatt_block_indexes": [self.TOWER_LAYERS - 1],
            },
            "custom_tokens": {"<custom_1>": [VOCAB]}, "vocab_size": VOCAB,
        }

    def weights(self):
        width, merged = self.WIDTH, 4 * self.WIDTH
        t = {"model.embed_tokens.weight": rand(VOCAB, HIDDEN, std=0.3), "model.norm.weight": norm(HIDDEN)}
        shapes = {
            "self_attn.q_a_proj": (self.Q_RANK, HIDDEN),
            "self_attn.q_b_proj": (HEADS * (self.NOPE + self.ROPE), self.Q_RANK),
            "self_attn.kv_a_proj_with_mqa": (self.KV_RANK + self.ROPE, HIDDEN),
            "self_attn.kv_b_proj": (HEADS * (self.NOPE + self.VALUE), self.KV_RANK),
            "self_attn.o_proj": (HIDDEN, HEADS * self.VALUE),
            "mlp.gate_proj": (FF, HIDDEN), "mlp.up_proj": (FF, HIDDEN), "mlp.down_proj": (HIDDEN, FF),
        }
        norms = {"input_layernorm": HIDDEN, "post_attention_layernorm": HIDDEN, "self_attn.q_a_layernorm": self.Q_RANK,
                 "self_attn.kv_a_layernorm": self.KV_RANK}
        for layer in range(LAYERS):
            p = f"model.layers.{layer}"
            t |= {f"{p}.{name}.weight": rand(*shape, std=0.3) for name, shape in shapes.items()}
            t |= {f"{p}.{name}.weight": norm(size) for name, size in norms.items()}
        tower = siglip_weights("siglip2.vision_model", width, self.TOWER_FF, self.TOWER_LAYERS, self.PATCH, 1,
                               self.OUTPUT)
        patches = "siglip2.vision_model.embeddings"
        del tower[f"{patches}.position_embedding.weight"]
        tower[f"{patches}.patch_embedding.weight"] = rand(width, 3 * self.PATCH ** 2, std=0.1)
        t |= tower | {"merger.ln_q.weight": norm(width)}
        return t | linear_weights("merger.mlp.0", merged, merged, std=0.2) \
            | linear_weights("merger.mlp.2", HIDDEN, merged, std=0.2)

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps(self.PROCESSOR, indent=1) + "\n")
        (self.out / "chat_template.json").write_text(json.dumps({"chat_template": self.TEMPLATE}) + "\n")
        (self.out / "generation_config.json").write_text(json.dumps(
            {"bos_token_id": self.token("<|begin_of_text|>"), "eos_token_id": self.token("<|end_of_text|>")}) + "\n")
        self.edit_tokenizer_config(add_bos_token=False)

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer

        # its masks from dense predictions need a package nothing here calls
        for name in ["pydensecrf", "pydensecrf.densecrf", "pydensecrf.utils"]:
            sys.modules[name] = types.ModuleType(name)
        sys.modules["pydensecrf.utils"].unary_from_softmax = None
        self.modeling = published("published_youtu", self.remote, "modeling_youtu_vl")
        processing = published("published_youtu", self.remote, "processing_youtu_vl")
        images = published("published_youtu", self.remote, "image_processing_siglip2_fast")
        self.load_model(self.modeling.YoutuVLForConditionalGeneration, dtype, device, **kwargs)
        self.image_token = self.model.config.image_token_id
        settings = {k: v for k, v in self.read("preprocessor_config.json").items()
                    if v is not None and k not in ("auto_map", "image_processor_type", "processor_class")}

        class WithPillow(images.Siglip2ImageProcessorFast):
            def resize(self, image, size, interpolation=None, **_):
                pixels = Image.fromarray(image.permute(1, 2, 0).numpy())
                resized = pixels.resize((size.width, size.height), Image.Resampling[interpolation.name])
                return torch.from_numpy(np.array(resized)).permute(2, 0, 1)

        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        # the processor's constructor looks its image processor's class up in Transformers
        self.processor = object.__new__(processing.YoutuVLProcessor)
        self.processor.image_processor, self.processor.tokenizer = WithPillow(**settings), self.tokenizer
        self.processor.image_token, self.processor.video_token = "<|image_pad|>", "<|video_pad|>"
        self.processor.chat_template = self.read("chat_template.json")["chat_template"]

    def patches(self, image):
        return self.processor.image_processor([image], max_num_patches=self.MAX_PATCHES, return_tensors="pt")

    def pixels(self, image):
        return self.patches(image)["pixel_values"][0]

    MAX_PATCHES = 36864

    def inputs(self, turns, images):
        # the published processor stacks a chat's images, so it takes equal ones only; the model takes any
        text = self.tokenizer.apply_chat_template(self.messages(turns, images), tokenize=False,
                                                  add_generation_prompt=True, chat_template=self.processor.chat_template)
        shown = [self.patches(images[i]) for _, indices, _ in turns for i in indices]
        parts = text.split(self.processor.image_token)
        for i, image in enumerate(shown):
            rows, columns = image["spatial_shapes"][0].tolist()
            parts[i] += self.processor.image_token * (rows * columns // 4)
        inputs = dict(self.tokenizer("".join(parts), return_tensors="pt"))
        inputs.pop("token_type_ids", None)
        if shown:
            inputs |= {"pixel_values": torch.cat([image["pixel_values"] for image in shown], 1),
                       "spatial_shapes": torch.cat([image["spatial_shapes"] for image in shown])}
        return inputs

    def model_mistakes(self):
        processor, encoder = self.processor.image_processor, self.model.siglip2.vision_model.encoder
        columns_first = lambda angles: lambda shapes: angles(shapes).unflatten(-1, (2, -1)).flip(-2).flatten(-2)
        return {
            "half-split rotary pairs in the text": lambda: patched(self.modeling, "apply_rotary_pos_emb_interleave",
                                                                   lambda _: self.modeling.apply_rotary_pos_emb),
            "rows read as columns": lambda: patched(encoder, "rot_pos_emb", columns_first),
            "no attention windows": lambda: patched(encoder, "window_size", lambda size: 64 * size),
            "CLIP's normalization": lambda: patched(processor, "image_mean", lambda _: CLIP_MEAN),
            "a bicubic resize": lambda: patched(processor, "resample", lambda _: 3),
        }


class SenseNovaU1(SmallVlm):
    """The understanding side; its published code is the `neo_unify` package of its repository."""

    # replaced in this order
    SPECIALS = {"<|endoftext|>": "<|reserved|>", "<|pad|>": "<|endoftext|>", "<|begin|>": "<|im_start|>",
                "<|end|>": "<|im_end|>", "[gMASK]": "<img>", "<|user|>": "</img>",
                "<|observation|>": "<IMG_CONTEXT>"}
    GGUF_PRE = "qwen2"
    WIDTH, PATCH = 32, 16
    # generation's own copies of the layers and its heads
    ABSENT = ("_mot_gen", "fm_modules.")
    TEMPLATE = (
        "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}"
        "{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"
    )

    def config(self):
        return {
            "architectures": ["NEOChatModel"], "downsample_ratio": 0.5, "eos_token_id": self.token("<|im_end|>"),
            "llm_config": {
                "architectures": ["Qwen3ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
                "bos_token_id": self.token("<|endoftext|>"), "eos_token_id": self.token("<|im_end|>"),
                "head_dim": HEAD_DIM, "hidden_act": "silu", "hidden_size": HIDDEN, "intermediate_size": FF,
                "max_position_embeddings": 4096, "max_position_embeddings_hw": 10000, "max_window_layers": LAYERS,
                "model_type": "qwen3", "num_attention_heads": HEADS, "num_hidden_layers": LAYERS,
                "num_key_value_heads": KV_HEADS, "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 5000000.0,
                "rope_theta_hw": 10000.0, "sliding_window": None, "torch_dtype": "bfloat16", "use_cache": False,
                "use_deepep": False, "use_sliding_window": False, "vocab_size": VOCAB, "pure_llm": False,
            },
            "model_type": "neo_chat", "pad_token_id": self.token("<|endoftext|>"), "template": "neo1_0",
            "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_backbone_lora": 0, "use_llm_lora": 0,
            "min_pixels": 65536, "max_pixels": 16777216, "patch_size": self.PATCH, "time_schedule": "standard",
            "time_shift_type": "exponential", "base_shift": 0.5, "max_shift": 1.15, "base_image_seq_len": 64,
            "max_image_seq_len": 4096, "noise_scale_mode": "resolution", "noise_scale_base_image_seq_len": 64,
            "add_noise_scale_embedding": True, "noise_scale_max_value": 16.0, "noise_scale": 1.0, "fm_head_dim": 32,
            "fm_head_layers": 2, "fm_head_mlp_ratio": 1, "concat_time_token_num": 0, "use_pixel_head": True,
            "vision_config": {
                "architectures": ["NEOVisionModel"], "attention_dropout": 0.0, "llm_hidden_size": HIDDEN,
                "downsample_ratio": 0.5, "hidden_size": self.WIDTH, "model_type": "neo_vision",
                "rope_theta_vision": 10000.0, "max_position_embeddings_vision": 10000, "num_channels": 3,
                "patch_size": self.PATCH, "torch_dtype": "bfloat16", "min_pixels": 65536, "max_pixels": 16777216,
            },
            # the published tokenizer fixes it at 151669
            "image_token_id": self.token("<IMG_CONTEXT>"),
        }

    def weights(self):
        t = decoder_weights("language_model.model") | {"language_model.lm_head.weight": rand(VOCAB, HIDDEN, std=0.5)}
        for layer in range(LAYERS):
            t |= {f"language_model.model.layers.{layer}.self_attn.{name}.weight": norm(HEAD_DIM // 2)
                  for name in ["q_norm", "k_norm", "q_norm_hw", "k_norm_hw"]}
        tower = "vision_model.embeddings"
        return t | {
            f"{tower}.patch_embedding.weight": rand(self.WIDTH, 3, self.PATCH, self.PATCH, std=0.4),
            f"{tower}.patch_embedding.bias": rand(self.WIDTH, std=0.1),
            f"{tower}.dense_embedding.weight": rand(HIDDEN, self.WIDTH, 2, 2, std=0.2),
            f"{tower}.dense_embedding.bias": rand(HIDDEN, std=0.1),
        }

    def mmproj_source(self):
        # the conversion has already descended into the vision config when it looks for one
        config = self.config()
        config["vision_config"]["vision_config"] = dict(config["vision_config"])
        return self.with_config(config)

    def write_processor(self):
        # published as the slow tokenizer's files alone
        tokenizer = self.read("tokenizer.json")
        (self.out / "tokenizer.json").unlink()
        (self.out / "vocab.json").write_text(json.dumps(tokenizer["model"]["vocab"]) + "\n")
        (self.out / "merges.txt").write_text("\n".join(["#version: 0.2", *tokenizer["model"]["merges"]]) + "\n")
        added = {str(token.pop("id")): token for token in tokenizer["added_tokens"]}
        self.edit_tokenizer_config(tokenizer_class="Qwen2Tokenizer", add_bos_token=False, added_tokens_decoder=added,
                                   bos_token=None, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   chat_template=self.TEMPLATE)

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer

        self.modeling = published("published_neo", self.remote, "modeling_neo_chat")
        self.text = published("published_neo", self.remote, "modeling_qwen3")
        self.vision = published("published_neo", self.remote, "modeling_neo_vit")
        self.images = published("published_neo", self.remote, "utils")
        self.conversation = published("published_neo", self.remote, "conversation")
        self.text.set_attn_backend("sdpa")
        self.load_model(self.modeling.NEOChatModel, dtype, device, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        ids = self.tokenizer.convert_tokens_to_ids(["<IMG_CONTEXT>", "<img>"])
        self.image_token = self.model.img_context_token_id = ids[0]
        self.model.img_start_token_id = ids[1]
        self.mean, self.std, self.resample = self.images.IMAGENET_MEAN, self.images.IMAGENET_STD, None

    def stops(self):
        return [self.token("<|im_end|>")]

    def pixels(self, image):
        resized = self.images.dynamic_preprocess_native_resolution(image)
        if self.resample is not None:
            height, width = self.images.smart_resize(image.height, image.width)
            resized = image.resize((width, height), self.resample)
        pixels = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float() / 255
        shaped = lambda values: torch.tensor(values)[:, None, None]
        return (pixels - shaped(self.mean)) / shaped(self.std)

    def inputs(self, turns, images):
        template = self.conversation.get_conv_template("neo1_0")
        for role, shown, text in turns:
            template.append_message(template.roles[role == "assistant"], "<image>\n" * len(shown) + text)
        template.append_message(template.roles[1], None)
        text = template.get_prompt()
        patches = [self.images.preprocess_pixel_values(self.pixels(images[i])) for _, shown, _ in turns for i in shown]
        for _, grid in patches:
            text = text.replace("<image>", "<img>" + "<IMG_CONTEXT>" * (int(grid.prod()) // 4) + "</img>", 1)
        inputs = {"input_ids": self.tokenizer(text, return_tensors="pt")["input_ids"]}
        if patches:
            inputs |= {"pixel_values": torch.cat([p for p, _ in patches]), "grid_hw": torch.cat([g for _, g in patches])}
        return inputs

    @torch.no_grad()
    def answer(self, inputs, fed=None):
        ids, grid, tokens, logits = inputs["input_ids"], inputs.get("grid_hw"), [], []
        text = self.model.language_model
        for step in range(STEPS):
            embeds = text.get_input_embeddings()(ids).clone()
            if grid is not None:
                embeds[ids == self.image_token] = self.model.extract_feature(inputs["pixel_values"], grid_hw=grid)
            indexes = self.model.get_thw_indexes(ids[0], grid)
            logits.append(text(inputs_embeds=embeds, indexes=indexes, use_cache=False).logits[0, -1].float())
            tokens.append(int(logits[-1].argmax()) if fed is None else fed[step])
            ids = torch.cat([ids, torch.tensor([[tokens[-1]]])], 1)
        return tokens, torch.stack(logits)

    def model_mistakes(self):
        def indexed(change):
            return lambda: patched(self.model, "get_thw_indexes", lambda get: lambda ids, grid: change(get(ids, grid)))

        @contextmanager
        def columns_first():
            turned = lambda build: lambda *args, **kwargs: build(*args, **kwargs)[::-1]
            with patched(self.modeling, "build_abs_positions_from_grid_hw", turned), \
                    patched(self.vision, "build_abs_positions_from_grid_hw", turned):
                yield

        counted = lambda t: torch.stack([torch.arange(t.shape[1]), t[1], t[2]])
        flat = lambda t: torch.stack([t[0], 0 * t[0], 0 * t[0]])
        causal = lambda _: lambda index: torch.full((1, 1, len(index), len(index)), float("-inf")).triu(1)
        return {
            "adjacent rotary pairs": lambda: patched(self.text, "apply_rotary_pos_emb", lambda _: interleaved_rotary),
            "a position for every image token": indexed(counted),
            "no rows and columns": indexed(flat),
            "rows read as columns": columns_first,
            "a causal image": lambda: patched(self.text, "create_block_causal_mask", causal),
            "CLIP's normalization": lambda: patched(self, "mean", lambda _: CLIP_MEAN),
            "a bilinear resize": lambda: patched(self, "resample", lambda _: Image.Resampling.BILINEAR),
        }


class CogVlm(SmallVlm):
    """The first generation, whose repository leaves its tokenizer to Vicuna's."""

    SPECIALS = {"<|begin|>": "<s>", "<|end|>": "</s>", "<|pad|>": "<unk>"}
    GGUF_PRE = "qwen2"
    TWO_IMAGES = False
    # the rotary embedding computes its own
    ABSENT = ("rotary_emb.inv_freq",)
    # one image a conversation, in whichever turn
    CHATS = [CHATS[0], CHATS[1], [CHATS[2][0][:1] + ([],) + CHATS[2][0][2:], *CHATS[2][1:]], [("user", [2], LONG)]]
    IMAGE = "<unk>"
    WIDTH, TOWER_HEADS, TOWER_FF, TOWER_LAYERS, PATCH, SIZE = 32, 2, 48, 3, 14, 84
    TEXT = {"bos_token_id": 0, "eos_token_id": 1, "max_position_embeddings": 2048}
    QKV_HEADS = 3 * HEADS
    VISION_BIAS = False

    def config(self):
        return {
            "architectures": ["CogVLMForCausalLM"],
            "auto_map": {"AutoConfig": "configuration_cogvlm.CogVLMConfig",
                         "AutoModelForCausalLM": "modeling_cogvlm.CogVLMForCausalLM"},
            "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": FF,
            "num_attention_heads": HEADS, "num_hidden_layers": LAYERS, "pad_token_id": self.token(self.IMAGE),
            "rms_norm_eps": 1e-05, "template_version": "chat", "use_cache": True, "vocab_size": VOCAB,
            "vision_config": {
                "dropout_prob": 0.0, "hidden_act": "gelu", "hidden_size": self.WIDTH, "image_size": self.SIZE,
                "in_channels": 3, "intermediate_size": self.TOWER_FF, "layer_norm_eps": 1e-06,
                "num_heads": self.TOWER_HEADS, "num_hidden_layers": self.TOWER_LAYERS,
                "num_positions": (self.SIZE // self.PATCH) ** 2 + 1, "patch_size": self.PATCH,
            },
        } | self.TEXT

    def weights(self):
        t = {"model.embed_tokens.weight": rand(VOCAB, HIDDEN, std=0.5), "model.norm.weight": norm(HIDDEN),
             "lm_head.weight": rand(VOCAB, HIDDEN, std=0.5)}
        qkv = self.QKV_HEADS * HEAD_DIM
        for layer in range(LAYERS):
            p = f"model.layers.{layer}"
            t |= {f"{p}.input_layernorm.weight": norm(HIDDEN), f"{p}.post_attention_layernorm.weight": norm(HIDDEN)}
            for expert in ["language", "vision"]:
                attention, mlp = f"{p}.self_attn.{expert}_expert", f"{p}.mlp.{expert}_mlp"
                shapes = {f"{attention}_query_key_value": (qkv, HIDDEN), f"{attention}_dense": (HIDDEN, HIDDEN),
                          f"{mlp}.gate_proj": (FF, HIDDEN), f"{mlp}.up_proj": (FF, HIDDEN),
                          f"{mlp}.down_proj": (HIDDEN, FF)}
                t |= {f"{name}.weight": rand(*shape, std=0.3) for name, shape in shapes.items()}
            if self.VISION_BIAS:
                t[f"{p}.self_attn.vision_expert_query_key_value.bias"] = rand(qkv, std=0.1)
        tower, width = "model.vision", self.WIDTH
        embedding, projector = f"{tower}.patch_embedding", f"{tower}.linear_proj"
        t |= {f"{embedding}.proj.weight": rand(width, 3, self.PATCH, self.PATCH, std=0.1),
              f"{embedding}.proj.bias": rand(width, std=0.1), f"{embedding}.cls_embedding": rand(1, width, std=0.5),
              f"{embedding}.position_embedding.weight": rand((self.SIZE // self.PATCH) ** 2 + 1, width, std=0.5),
              f"{tower}.boi": rand(1, 1, HIDDEN, std=0.5), f"{tower}.eoi": rand(1, 1, HIDDEN, std=0.5),
              f"{projector}.linear_proj.weight": rand(HIDDEN, width, std=0.3),
              f"{projector}.dense_h_to_4h.weight": rand(FF, HIDDEN, std=0.3),
              f"{projector}.gate_proj.weight": rand(FF, HIDDEN, std=0.3),
              f"{projector}.dense_4h_to_h.weight": rand(HIDDEN, FF, std=0.3), **layer_norm(f"{projector}.norm1", HIDDEN)}
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.transformer.layers.{layer}"
            t |= layer_norm(f"{p}.input_layernorm", width) | layer_norm(f"{p}.post_attention_layernorm", width)
            # nothing norms what the scores are taken of: larger weights turn rounding into another answer
            t |= linear_weights(f"{p}.attention.query_key_value", 3 * width, width, std=0.1)
            t |= linear_weights(f"{p}.attention.dense", width, width, std=0.4)
            t |= linear_weights(f"{p}.mlp.fc1", self.TOWER_FF, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.fc2", width, self.TOWER_FF, std=0.3)
        return t

    def write_processor(self):
        self.edit_tokenizer_config(add_bos_token=False)

    @contextmanager
    def text_source(self, llama):
        # the conversion of the published pairs kept the layers' `vision_` weights, which today's drops as a tower's; it
        # also fails on the published config, which leaves the key heads to its code
        sys.path[:0] = [str(llama), str(llama / "gguf-py")]
        from conversion.cogvlm import CogVLMModel

        def split(model, tensor, name, layer):
            # nor did it leave q, k and v in one tensor
            if "query_key_value" not in name:
                return super(CogVLMModel, model).modify_tensors(tensor, name, layer)
            source = "vis_attn" if "vision_expert" in name else "attn"
            return [(f"blk.{layer}.{source}_{part}.weight", t) for part, t in zip("qkv", tensor.chunk(3))]

        CogVLMModel.modify_tensors = split
        CogVLMModel.filter_tensors = classmethod(
            lambda _, item: None if item[0].startswith("model.vision.") else item)
        with self.with_config(self.config() | {"num_key_value_heads": HEADS}) as source:
            yield source

    @contextmanager
    def mmproj_source(self):
        # nor is there a processor config, where the conversion looks for the normalization
        with self.with_config(self.config()) as source:
            processor = {"image_mean": CLIP_MEAN, "image_std": CLIP_STD}
            (source / "preprocessor_config.json").write_text(json.dumps(processor))
            yield source

    def imported(self):
        """The published modules, with their GPU-only attention computed by Torch."""
        def attend(q, k, v, scale):
            q, k, v = (x.transpose(1, 2) for x in (q, k, v))
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale).transpose(1, 2)

        xformers, ops = types.ModuleType("xformers"), types.ModuleType("xformers.ops")
        ops.memory_efficient_attention, xformers.ops = attend, ops
        sys.modules |= {"xformers": xformers, "xformers.ops": ops}
        package = f"published_{self.out.name}"
        self.modeling = published(package, self.remote, "modeling_cogvlm")
        self.vision = published(package, self.remote, "visual")

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import PreTrainedTokenizerFast

        self.imported()
        # the second generation's code fixes a padding id past the tiny vocabulary, which only training reads
        unpadded = lambda kept: type("Embedding", (kept,), {
            "__init__": lambda layer, rows, width, *_: kept.__init__(layer, rows, width)})
        with patched(torch.nn, "Embedding", unpadded):
            self.load_model(self.modeling.CogVLMForCausalLM, dtype, device, **kwargs)
        for layer in self.model.model.layers:
            rope = layer.self_attn.rotary_emb
            rope.inv_freq = rope._compute_inv_freq(device)
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(self.out)
        self.image_token = self.model.config.pad_token_id

    def stops(self):
        ends = self.model.config.eos_token_id
        return ends if isinstance(ends, list) else [ends]

    def asked(self, turns, images):
        history, question = [], turns[-1][2]
        for (_, _, asked), (_, _, answered) in zip(turns[:-1:2], turns[1::2]):
            history.append((asked, answered))
        shown = [images[i] for _, indices, _ in turns for i in indices]
        return self.model.build_conversation_input_ids(self.tokenizer, query=question, history=history, images=shown)

    def pixels(self, image):
        return self.asked([("user", [0], "")], [image])["images"][0]

    def inputs(self, turns, images):
        built = self.asked(turns, images)
        inputs = {"input_ids": built["input_ids"][None], "token_type_ids": built["token_type_ids"][None]}
        return inputs | ({"images": [built["images"]]} if built["images"] else {})

    @torch.no_grad()
    def answer(self, inputs, fed=None):
        inputs, tokens, logits = dict(inputs), [], []
        for step in range(STEPS):
            logits.append(self.model(use_cache=False, **inputs).logits[0, -1].float())
            tokens.append(int(logits[-1].argmax()) if fed is None else fed[step])
            for name, value in [("input_ids", tokens[-1]), ("token_type_ids", self.modeling.LANGUAGE_TOKEN_TYPE)]:
                inputs[name] = torch.cat([inputs[name], torch.tensor([[value]])], 1)
        return tokens, torch.stack(logits)

    def in_its_turn(self, inputs):
        """The image where the last question starts, not ahead of the conversation."""
        ids, kinds = inputs["input_ids"][0], inputs["token_type_ids"][0]
        image = kinds == self.modeling.VISION_TOKEN_TYPE
        text = ids[~image]
        breaks = (text == self.tokenizer("\n")["input_ids"][-1]).nonzero()
        at = int(breaks[-1]) + 1 if len(breaks) else 1
        moved = lambda of: torch.cat([of[~image][:at], of[image], of[~image][at:]])[None]
        return inputs | {"input_ids": moved(ids), "token_type_ids": moved(kinds)}

    def adjacent_pairs(self):
        def turned(_):
            def apply(q, k, cos, sin, positions):
                cos, sin = (t.squeeze(1)[positions] for t in (cos, sin))
                return interleaved_rotary(q, k, cos, sin)
            return apply
        return patched(self.modeling, "apply_rotary_pos_emb_index_bhs", turned)

    def mistakes(self):
        from torchvision import transforms

        def experts(change):
            def masks(_):
                def of(kinds):
                    vision = change(kinds == self.modeling.VISION_TOKEN_TYPE)
                    return vision, ~vision
                return of
            return lambda: patched(self.modeling, "get_expert_mask", masks)

        def normalized(mean, std):
            make = lambda kept: lambda *_: kept(mean, std)
            return lambda: patched(transforms, "Normalize", make)

        normed_first = lambda _: lambda layer, x: (
            lambda x: x + layer.mlp(layer.post_attention_layernorm(x)))(x + layer.attention(layer.input_layernorm(x)))
        bilinear = lambda kept: lambda size, interpolation: kept(size, transforms.InterpolationMode.BILINEAR)
        counted = lambda _: lambda kinds, mask=None: torch.arange(kinds.shape[1])[None]
        return {
            "images in their own turn": self.in_its_turn,
            "adjacent rotated pairs": self.adjacent_pairs,
            "a position per image token": lambda: patched(self.modeling, "build_position_ids", counted),
            "text weights for images": experts(torch.zeros_like),
            "image weights for the closing edge": experts(lambda image: image),
            "tower normed before its weights": lambda: patched(self.vision.TransformerLayer, "forward", normed_first),
            "ImageNet normalization": normalized([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            "a bilinear resize": lambda: patched(transforms, "Resize", bilinear),
        }


class CogVlm2(CogVlm):
    # replaced in this order
    SPECIALS = {"<|begin|>": "<|begin_of_text|>", "<|end|>": "<|end_of_text|>",
                "<|pad|>": "<|reserved_special_token_0|>", "<|observation|>": "<|eot_id|>"}
    # llama.cpp has the first generation's layers alone
    GGUF_PRE = None
    IMAGE = "<|reserved_special_token_0|>"
    SIZE = 168
    # the published config leaves the shared heads to its code, which has 8
    TEXT = {"bos_token_id": 0, "eos_token_id": [1, 6], "max_position_embeddings": 8192, "num_multi_query_heads": KV_HEADS}
    QKV_HEADS = HEADS + 2 * KV_HEADS
    VISION_BIAS = True
    # Llama 3's, which the model's own prompts do not follow
    TEMPLATE = (
        "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set "
        "loop_messages = messages %}{% for message in loop_messages %}{% set content = '<|start_header_id|>' + "
        "message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' %}{% if loop.index0 == 0 "
        "%}{% set content = bos_token + content %}{% endif %}{{ content }}{% endfor %}{% if add_generation_prompt %}{{ "
        "'<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% else %}{{ eos_token }}{% endif %}"
    )

    def weights(self):
        width = self.WIDTH
        return super().weights() | {"model.vision.conv.weight": rand(width, width, 2, 2, std=0.2),
                                    "model.vision.conv.bias": rand(width, std=0.1)}

    def write_processor(self):
        self.edit_tokenizer_config(chat_template=self.TEMPLATE)

    def imported(self):
        super().imported()
        # published as a Triton kernel: each half of a head is a half of its pairs
        self.util = sys.modules[f"published_{self.out.name}.util"]
        self.util.apply_rotary_emb_func = lambda x, cos, sin, **_: self.turned(x, cos[:, None], sin[:, None])

    @staticmethod
    def turned(x, cos, sin):
        a, b = x.chunk(2, -1)
        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        super().load(dtype, device, **kwargs)
        # the published conversation code writes the published id
        build = self.model.build_conversation_input_ids
        pad = self.image_token

        def with_tiny_pad(tokenizer, **kwargs):
            # the tokenizer itself refuses an id past its vocabulary
            built = build(types.SimpleNamespace(bos_token_id=tokenizer.bos_token_id, encode=tokenizer.encode), **kwargs)
            built["input_ids"][built["input_ids"] == 128002] = pad
            return built

        self.model.build_conversation_input_ids = with_tiny_pad

    def adjacent_pairs(self):
        def turn(x, cos, sin, **_):
            cos, sin = (t.repeat_interleave(2, -1)[:, None] for t in (cos, sin))
            return x * cos + torch.stack((-x[..., 1::2], x[..., ::2]), -1).flatten(-2) * sin
        return patched(self.util, "apply_rotary_emb_func", lambda _: turn)

    def mistakes(self):
        @contextmanager
        def first_base():
            ropes = [layer.self_attn.rotary_emb for layer in self.model.model.layers]
            kept = [(rope.base, rope.inv_freq) for rope in ropes]
            for rope in ropes:
                rope.base, rope._seq_len_cached = 10000, 0
                rope.inv_freq = rope._compute_inv_freq()
            yield
            for rope, (base, inv_freq) in zip(ropes, kept):
                rope.base, rope.inv_freq, rope._seq_len_cached = base, inv_freq, 0

        return super().mistakes() | {"CogVLM's rotary base": first_base}


class InternVl(SmallVlm):
    """The repositories' own layout, over Qwen 3; its tiling is published on the model cards."""

    # replaced in this order
    SPECIALS = SenseNovaU1.SPECIALS
    GGUF_PRE = "qwen2"
    # llama.cpp's converter knows the numbered projector modules, up to 3, only below the layer count
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, SIDE, MAX_TILES = 64, 2, 4, 96, 14, 56, 12
    # what the 6B tower has otherwise
    NORM, QK_NORM, QKV_BIAS = "layer_norm", False, True
    TEMPLATE = (
        "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n'}}{% if message['content'] is string %}"
        "{{ message['content'] }}{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' %}"
        "{{ '<image>\n' }}{% elif content['type'] == 'video' %}{{ '<video>\n' }}{% elif content['type'] == 'text' %}"
        "{{ content['text'] }}{% endif %}{% endfor %}{% endif %}{{'<|im_end|>\n'}}{% endfor %}"
        "{% if add_generation_prompt %}{{'<|im_start|>assistant\n' }}{% endif %}"
    )
    PACKAGE = "published_internvl"

    def text_config(self):
        return {
            "architectures": ["Qwen3ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
            "bos_token_id": self.token("<|endoftext|>"), "eos_token_id": self.token("<|im_end|>"),
            "head_dim": HEAD_DIM, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02,
            "intermediate_size": FF, "max_position_embeddings": 40960, "max_window_layers": LAYERS,
            "model_type": "qwen3", "num_attention_heads": HEADS, "num_hidden_layers": LAYERS,
            "num_key_value_heads": KV_HEADS, "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 1000000,
            "sliding_window": None, "torch_dtype": "bfloat16", "use_cache": False, "use_sliding_window": False,
            "vocab_size": VOCAB,
        }

    def config(self):
        return {
            "architectures": ["InternVLChatModel"], "downsample_ratio": 0.5, "dynamic_image_size": True,
            "force_image_size": self.SIDE, "llm_config": self.text_config(), "max_dynamic_patch": self.MAX_TILES,
            "min_dynamic_patch": 1, "model_type": "internvl_chat", "pad2square": False, "ps_version": "v2",
            "select_layer": -1, "template": "internvl2_5", "tie_word_embeddings": False, "torch_dtype": "bfloat16",
            "use_backbone_lora": 0, "use_llm_lora": 0, "use_thumbnail": True,
            "vision_config": {
                "architectures": ["InternVisionModel"], "attention_dropout": 0.0, "drop_path_rate": 0.0,
                "dropout": 0.0, "hidden_act": "gelu", "hidden_size": self.WIDTH, "image_size": self.SIDE,
                "initializer_factor": 1.0, "initializer_range": 0.02, "intermediate_size": self.TOWER_FF,
                "layer_norm_eps": 1e-06, "model_type": "intern_vit_6b", "norm_type": self.NORM,
                "num_attention_heads": self.TOWER_HEADS, "num_channels": 3, "num_hidden_layers": self.TOWER_LAYERS,
                "patch_size": self.PATCH, "qk_normalization": self.QK_NORM, "qkv_bias": self.QKV_BIAS,
                "torch_dtype": "bfloat16", "use_flash_attn": True,
            },
        }

    def text_weights(self):
        return decoder_weights("language_model.model", qk_norm=True) \
            | {"language_model.lm_head.weight": rand(VOCAB, HIDDEN, std=0.3)}

    def tower_norm(self, name):
        return {f"{name}.weight": norm(self.WIDTH)} if self.NORM == "rms_norm" else layer_norm(name, self.WIDTH)

    def weights(self):
        tower, width = "vision_model", self.WIDTH
        positions = (self.SIDE // self.PATCH) ** 2 + 1
        t = self.text_weights() | {
            f"{tower}.embeddings.class_embedding": rand(1, 1, width, std=0.5),
            f"{tower}.embeddings.patch_embedding.weight": rand(width, 3, self.PATCH, self.PATCH, std=0.03),
            f"{tower}.embeddings.patch_embedding.bias": rand(width, std=0.1),
            f"{tower}.embeddings.position_embedding": rand(1, positions, width, std=0.5),
        }
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.encoder.layers.{layer}"
            t |= {f"{p}.ls1": norm(width), f"{p}.ls2": norm(width)}
            t |= self.tower_norm(f"{p}.norm1") | self.tower_norm(f"{p}.norm2")
            qkv = linear_weights(f"{p}.attn.qkv", 3 * width, width, std=0.3)
            t |= {name: value for name, value in qkv.items() if self.QKV_BIAS or not name.endswith("bias")}
            if self.QK_NORM:
                t |= {f"{p}.attn.{name}_norm.weight": norm(width) for name in "qk"}
            t |= linear_weights(f"{p}.attn.proj", width, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.fc1", self.TOWER_FF, width, std=0.2)
            t |= linear_weights(f"{p}.mlp.fc2", width, self.TOWER_FF, std=0.2)
        return t | layer_norm("mlp1.0", 4 * width) | linear_weights("mlp1.1", HIDDEN, 4 * width, std=0.1) \
            | linear_weights("mlp1.3", HIDDEN, HIDDEN, std=0.3)

    def write_processor(self):
        # neither publishes what the model card's own code does with an image
        (self.out / "preprocessor_config.json").write_text(json.dumps({
            "crop_size": None, "crop_to_patches": False, "do_convert_rgb": True, "do_normalize": True,
            "do_rescale": True, "do_resize": True, "image_mean": IMAGENET_MEAN,
            "image_processor_type": "GotOcr2ImageProcessorFast", "image_std": IMAGENET_STD, "max_patches": 12,
            "min_patches": 1, "processor_class": "InternVLProcessor", "resample": 3,
            "rescale_factor": 0.00392156862745098, "size": {"height": self.SIDE, "width": self.SIDE},
        }, indent=1) + "\n")
        (self.out / "chat_template.jinja").write_text(self.TEMPLATE)
        self.edit_tokenizer_config(add_bos_token=False, bos_token=None, eos_token="<|im_end|>",
                                   pad_token="<|endoftext|>", tokenizer_class="Qwen2Tokenizer")

    def read_tokenizer(self):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.out)

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        self.chat = published(self.PACKAGE, self.remote, "modeling_internvl_chat")
        self.tower = published(self.PACKAGE, self.remote, "modeling_intern_vit")
        self.load_model(self.chat.InternVLChatModel, dtype, device, use_flash_attn=False, **kwargs)
        self.tokenizer = self.read_tokenizer()
        self.processor = types.SimpleNamespace(tokenizer=self.tokenizer)
        self.image_token = self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.mean, self.std, self.resample = IMAGENET_MEAN, IMAGENET_STD, Image.Resampling.BICUBIC
        self.thumbnail, self.arrange = self.model.config.use_thumbnail, lambda tiles: tiles
        self.wrap = ("<img>", "</img>")

    def stops(self):
        return [self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")]

    def tiles(self, image):
        """`dynamic_preprocess` of the model cards."""
        side, most = self.model.config.force_image_size, self.model.config.max_dynamic_patch
        grids = {(i, j) for n in range(1, most + 1) for i in range(1, n + 1) for j in range(1, n + 1) if i * j <= most}
        best, nearest = (1, 1), float("inf")
        for columns, rows in sorted(grids, key=lambda grid: grid[0] * grid[1]):
            apart = abs(image.width / image.height - columns / rows)
            if apart < nearest:
                best, nearest = (columns, rows), apart
            elif apart == nearest and image.width * image.height > 0.5 * side * side * columns * rows:
                best = (columns, rows)
        whole = image.resize((side * best[0], side * best[1]), self.resample)
        tiles = [whole.crop((x * side, y * side, (x + 1) * side, (y + 1) * side))
                 for y in range(best[1]) for x in range(best[0])]
        if self.thumbnail and len(tiles) != 1:
            tiles.append(image.resize((side, side), self.resample))
        return self.arrange(tiles)

    def pixels(self, image):
        tiles = torch.from_numpy(np.stack([np.array(tile) for tile in self.tiles(image)]))
        shaped = lambda values: torch.tensor(values)[:, None, None]
        return (tiles.permute(0, 3, 1, 2).float() / 255 - shaped(self.mean)) / shaped(self.std)

    def inputs(self, turns, images):
        messages = [{"role": role, "content": "<image>\n" * len(shown) + text} for role, shown, text in turns]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        pixels = [self.pixels(images[i]) for _, shown, _ in turns for i in shown]
        for tiles in pixels:
            run = "<IMG_CONTEXT>" * (len(tiles) * self.model.num_image_token)
            text = text.replace("<image>", run.join(self.wrap), 1)
        inputs = {"input_ids": self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]}
        return inputs | ({"pixel_values": torch.cat(pixels)} if pixels else {})

    def embeds(self, ids, prompt, inputs):
        embeds = self.model.language_model.get_input_embeddings()(ids).clone()
        if "pixel_values" in inputs:
            features = self.model.extract_feature(inputs["pixel_values"].to(self.dtype))
            embeds[:, :prompt][ids[:, :prompt] == self.image_token] = features.flatten(0, 1)
        return embeds

    @torch.no_grad()
    def answer(self, inputs, fed=None):
        ids, tokens, logits = inputs["input_ids"], [], []
        text, prompt = self.model.language_model, ids.shape[1]
        for step in range(STEPS):
            embeds = self.embeds(ids, prompt, inputs)
            logits.append(text(inputs_embeds=embeds, use_cache=False).logits[0, -1].float())
            tokens.append(int(logits[-1].argmax()) if fed is None else fed[step])
            ids = torch.cat([ids, torch.tensor([[tokens[-1]]])], 1)
        return tokens, torch.stack(logits)

    def tower_mistakes(self):
        return {}

    def model_mistakes(self):
        embeddings, attention = self.tower.InternVisionEmbeddings, self.tower.InternAttention

        @contextmanager
        def no_layer_scale():
            layers = self.model.vision_model.encoder.layers
            kept = [(layer.ls1.data, layer.ls2.data) for layer in layers]
            for layer in layers:
                layer.ls1.data, layer.ls2.data = torch.ones(self.WIDTH), torch.ones(self.WIDTH)
            try:
                yield
            finally:
                for layer, (first, second) in zip(layers, kept):
                    layer.ls1.data, layer.ls2.data = first, second

        def causal(_):
            def attend(self, x):
                b, n, c = x.shape
                q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
                if self.qk_normalization:
                    whole = lambda norm, t: norm(t.transpose(1, 2).flatten(2)).view(b, n, *t.shape[1::2]).transpose(1, 2)
                    q, k = whole(self.q_norm, q), whole(self.k_norm, k)
                return self.proj(torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
                                 .transpose(1, 2).flatten(2))
            return attend

        columns_first = lambda forward: lambda self, pixels: forward(self, pixels.transpose(-1, -2))
        thumbnail_first = lambda _: lambda tiles: tiles[-1:] + tiles[:-1]
        return {
            "the first release's transposed shuffle": lambda: patched(self.model, "ps_version", lambda _: "v1"),
            "rows read as columns": lambda: patched(embeddings, "forward", columns_first),
            "a causal tower": lambda: patched(attention, "forward", causal),
            "no layer scale": no_layer_scale,
            "no thumbnail": lambda: patched(self, "thumbnail", lambda _: False),
            "the thumbnail first": lambda: patched(self, "arrange", thumbnail_first),
            "one tile": lambda: patched(self.model.config, "max_dynamic_patch", lambda _: 1),
            "bare image tokens": lambda: patched(self, "wrap", lambda _: ("", "")),
            "CLIP's normalization": lambda: patched(self, "mean", lambda _: CLIP_MEAN),
            "a bilinear resize": lambda: patched(self, "resample", lambda _: Image.Resampling.BILINEAR),
        } | self.tower_mistakes()


class InternVlInternLm2(InternVl):
    """The 6B tower over InternLM 2, whose tokenizer is published as SentencePiece's file."""

    SPECIALS = {}
    GGUF_PRE = "default"
    NORM, QK_NORM, QKV_BIAS = "rms_norm", True, False
    PACKAGE = "published_internvl_internlm2"
    TEMPLATE = (
        "{{ bos_token }}{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + "
        "'<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    )
    ENDS = {0: "<unk>", 1: "<s>", 2: "</s>"}
    # the last two rename pieces of the file, the rest follow it
    FILE_SPECIALS = ["<|im_end|>", "<|im_start|>"]
    ADDED = ["<img>", "</img>", "<IMG_CONTEXT>"]

    def token(self, name):
        named = {name: i for i, name in self.ENDS.items()}
        last = self.FILE_SPECIALS + self.ADDED
        return (named | {name: VOCAB - len(last) + i for i, name in enumerate(last)})[name]

    def text_config(self):
        return {
            "architectures": ["InternLM2ForCausalLM"], "attn_implementation": "eager", "bias": False,
            "bos_token_id": 1, "eos_token_id": 2, "hidden_act": "silu", "hidden_size": HIDDEN,
            "initializer_range": 0.02, "intermediate_size": FF, "max_position_embeddings": 32768,
            "model_type": "internlm2", "num_attention_heads": HEADS, "num_hidden_layers": LAYERS,
            "num_key_value_heads": KV_HEADS, "pad_token_id": 2, "pretraining_tp": 1, "rms_norm_eps": 1e-05,
            "rope_scaling": {"factor": 2.5, "type": "dynamic"}, "rope_theta": 50000000, "tie_word_embeddings": False,
            "torch_dtype": "bfloat16", "use_bfloat16": True, "use_cache": True, "vocab_size": VOCAB,
        }

    def text_weights(self):
        return llama_cpp.internlm2_weights(self.text_config(), "language_model.", std=0.3)

    def write_processor(self):
        super().write_processor()
        for file in ["tokenizer.json", "chat_template.jinja"]:
            (self.out / file).unlink()
        write_internlm2_tokenizer(self.out, self.FILE_SPECIALS, self.ADDED, self.TEMPLATE)

    @contextmanager
    def text_source(self, llama):
        # the conversion asks SentencePiece's file for every row of the embeddings, and the top of the config for its ends
        from sentencepiece import sentencepiece_model_pb2

        with self.with_config(self.config() | {"bos_token_id": 1, "eos_token_id": 2}) as source:
            model = sentencepiece_model_pb2.ModelProto.FromString((source / "tokenizer.model").read_bytes())
            for name in self.ADDED:
                model.pieces.add(piece=name, score=0, type=sentencepiece_model_pb2.ModelProto.SentencePiece.USER_DEFINED)
            (source / "tokenizer.model").write_bytes(model.SerializeToString())
            yield source

    def read_tokenizer(self):
        tokenization = published(self.PACKAGE, self.remote, "tokenization_internlm2")
        return tokenization.InternLM2Tokenizer.from_pretrained(self.out)

    @torch.no_grad()
    def generate(self, inputs, steps, top):
        # its text model has no `generate` in later Transformers, and keeps its cache in tuples
        text, answer = self.model.language_model, []
        ids = inputs["input_ids"]
        out = text(inputs_embeds=self.embeds(ids, ids.shape[1], inputs), use_cache=True)
        while True:
            values = out.logits[0, -1].float().log_softmax(-1).topk(top)
            token = values.indices[0].item()
            answer.append((token, list(zip(values.indices.tolist(), values.values.tolist()))))
            if token in self.stops() or len(answer) == steps:
                return answer
            out = text(input_ids=torch.tensor([[token]], device=self.device), past_key_values=out.past_key_values,
                       position_ids=torch.tensor([[ids.shape[1] + len(answer) - 1]], device=self.device),
                       use_cache=True)

    def tower_mistakes(self):
        internlm = published(self.PACKAGE, self.remote, "modeling_internlm2")
        attention, norms = self.tower.InternAttention, self.tower.InternRMSNorm

        @contextmanager
        def no_qk_norm():
            for module in self.model.modules():
                if isinstance(module, attention):
                    module.qk_normalization = False
            try:
                yield
            finally:
                for module in self.model.modules():
                    if isinstance(module, attention):
                        module.qk_normalization = True

        def by_head(_):
            def normed(self, x):
                heads = x.unflatten(-1, (InternVl.TOWER_HEADS, -1))
                return self.weight * (heads * torch.rsqrt(heads.pow(2).mean(-1, keepdim=True) + 1e-6)).flatten(-2)
            return normed

        def centered(_):
            return lambda self, x: self.weight * torch.nn.functional.layer_norm(x, x.shape[-1:], eps=1e-6)

        @contextmanager
        def separate_projections():
            layers = self.model.language_model.model.layers
            kept = [layer.attention.wqkv.weight.data for layer in layers]
            for layer, rows in zip(layers, kept):
                q, k, v = rows.split([HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM])
                by_group = lambda t: t.unflatten(0, (KV_HEADS, -1))
                layer.attention.wqkv.weight.data = torch.cat([by_group(t) for t in (q, k, v)], 1).flatten(0, 1)
            try:
                yield
            finally:
                for layer, rows in zip(layers, kept):
                    layer.attention.wqkv.weight.data = rows

        return {
            "no norms in the tower's attention": no_qk_norm,
            "norms a head at a time": lambda: patched(norms, "forward", by_head),
            "centered norms": lambda: patched(norms, "forward", centered),
            "queries, keys and values one after another": separate_projections,
            "adjacent rotary pairs": lambda: patched(internlm, "apply_rotary_pos_emb", lambda _: interleaved_rotary_at),
        }


class InternVlHf(InternVl):
    """The layout Transformers gives it, over Qwen 2."""

    # the conversion reads these names as an older Transformers wrote them
    GGUF_PRE = None
    TEMPLATE = InternVl.TEMPLATE.replace("<image>", "<IMG_CONTEXT>")
    CHATS = CHATS + [[("user", [2, 0], ["First ", None, "and then", " this:", None, "What changed?"])]]

    def config(self):
        return {
            "architectures": ["InternVLForConditionalGeneration"], "downsample_ratio": 0.5,
            "image_seq_length": (self.SIDE // self.PATCH // 2) ** 2, "image_token_id": self.token("<IMG_CONTEXT>"),
            "model_type": "internvl", "projector_hidden_act": "gelu", "torch_dtype": "bfloat16",
            "text_config": {
                "architectures": ["Qwen2ForCausalLM"], "attention_dropout": 0.0,
                "bos_token_id": self.token("<|endoftext|>"), "eos_token_id": self.token("<|im_end|>"),
                "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": FF,
                "max_position_embeddings": 32768, "max_window_layers": 70, "model_type": "qwen2",
                "num_attention_heads": HEADS, "num_hidden_layers": LAYERS, "num_key_value_heads": KV_HEADS,
                "rms_norm_eps": 1e-06, "rope_scaling": {"factor": 2.0, "rope_type": "dynamic", "type": "dynamic"},
                "rope_theta": 1000000.0, "sliding_window": None, "torch_dtype": "bfloat16", "use_cache": True,
                "use_sliding_window": False, "vocab_size": VOCAB,
            },
            "vision_config": {
                "architectures": ["InternVisionModel"], "attention_bias": True, "attention_dropout": 0.0,
                "dropout": 0.0, "hidden_act": "gelu", "hidden_dropout_prob": 0.0, "hidden_size": self.WIDTH,
                "image_size": [self.SIDE] * 2, "initializer_factor": 0.1, "initializer_range": 1e-10,
                "intermediate_size": self.TOWER_FF, "layer_norm_eps": 1e-06, "layer_scale_init_value": 0.1,
                "model_type": "internvl_vision", "norm_type": "layer_norm", "num_attention_heads": self.TOWER_HEADS,
                "num_channels": 3, "num_hidden_layers": self.TOWER_LAYERS, "patch_size": [self.PATCH] * 2,
                "projection_dropout": 0.0, "torch_dtype": "bfloat16", "use_absolute_position_embeddings": True,
                "use_mask_token": False, "use_mean_pooling": True, "use_qk_norm": False,
            },
            "vision_feature_layer": -1, "vision_feature_select_strategy": "default",
        }

    def weights(self):
        t = decoder_weights("language_model.model") | {"language_model.lm_head.weight": rand(VOCAB, HIDDEN, std=0.2)}
        for layer in range(LAYERS):
            t |= {f"language_model.model.layers.{layer}.self_attn.{name}_proj.bias": rand(heads * HEAD_DIM, std=0.1)
                  for name, heads in [("q", HEADS), ("k", KV_HEADS), ("v", KV_HEADS)]}
        tower, width = "vision_tower", self.WIDTH
        t |= {
            f"{tower}.embeddings.cls_token": rand(1, 1, width, std=0.5),
            f"{tower}.embeddings.patch_embeddings.projection.weight": rand(width, 3, self.PATCH, self.PATCH, std=0.1),
            f"{tower}.embeddings.patch_embeddings.projection.bias": rand(width, std=0.1),
            f"{tower}.embeddings.position_embeddings": rand(1, (self.SIDE // self.PATCH) ** 2 + 1, width, std=0.5),
        }
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.encoder.layer.{layer}"
            t |= {f"{p}.lambda_1": norm(width), f"{p}.lambda_2": norm(width)}
            t |= layer_norm(f"{p}.layernorm_before", width) | layer_norm(f"{p}.layernorm_after", width)
            for name in ["q_proj", "k_proj", "v_proj", "projection_layer"]:
                t |= linear_weights(f"{p}.attention.{name}", width, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.fc1", self.TOWER_FF, width, std=0.2)
            t |= linear_weights(f"{p}.mlp.fc2", width, self.TOWER_FF, std=0.2)
        projector = "multi_modal_projector"
        return t | layer_norm(f"{projector}.layer_norm", 4 * width) \
            | linear_weights(f"{projector}.linear_1", HIDDEN, 4 * width, std=0.1) \
            | linear_weights(f"{projector}.linear_2", HIDDEN, HIDDEN, std=0.3)

    def write_processor(self):
        super().write_processor()
        (self.out / "processor_config.json").write_text(json.dumps(
            {"image_seq_length": (self.SIDE // self.PATCH // 2) ** 2, "processor_class": "InternVLProcessor"}) + "\n")
        self.edit_tokenizer_config(start_image_token="<img>", end_image_token="</img>",
                                   context_image_token="<IMG_CONTEXT>", video_token="<video>")

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer, InternVLForConditionalGeneration, InternVLProcessor
        from transformers.models.got_ocr2.image_processing_pil_got_ocr2 import GotOcr2ImageProcessorPil
        from transformers.models.internvl.video_processing_internvl import InternVLVideoProcessor

        self.load_model(InternVLForConditionalGeneration, dtype, device, **kwargs)
        settings = {k: v for k, v in self.read("preprocessor_config.json").items()
                    if v is not None and k not in ("image_processor_type", "processor_class")}
        self.processor = InternVLProcessor(
            GotOcr2ImageProcessorPil(**settings), AutoTokenizer.from_pretrained(self.out), InternVLVideoProcessor(),
            image_seq_length=self.model.config.image_seq_length, chat_template=self.TEMPLATE)
        self.image_token = self.model.config.image_token_id

    inputs, answer = SmallVlm.inputs, SmallVlm.answer

    def pixels(self, image):
        return self.processor.image_processor([image], crop_to_patches=True, return_tensors="pt")["pixel_values"]

    def model_mistakes(self):
        from transformers.models.internvl import modeling_internvl
        from transformers.models.qwen2 import modeling_qwen2

        processor, attention = self.processor.image_processor, modeling_internvl.InternVLVisionAttention
        columns_first = lambda forward: lambda self, pixels, *args, **kwargs: \
            forward(self, pixels.transpose(-1, -2), *args, **kwargs)
        return {
            "adjacent rotary pairs": lambda: patched(modeling_qwen2, "apply_rotary_pos_emb",
                                                     lambda _: interleaved_rotary),
            "rows read as columns": lambda: patched(modeling_internvl.InternVLVisionPatchEmbeddings, "forward",
                                                    columns_first),
            "CLIP's normalization": lambda: patched(processor, "image_mean", lambda _: CLIP_MEAN),
            "a bilinear resize": lambda: patched(processor, "resample", lambda _: 2),
        }


class Phi4Vision(SmallVlm):
    """Phi-3 behind SigLIP 2 NaFlex; the published code splits a prompt at its images, so the fixture's ids hold a token
    the text never uses in their places."""

    # replaced in this order
    SPECIALS = {"<|endoftext|>": "<|im_sep|>", "<|begin|>": "<|endoftext|>", "<|end|>": "<|im_end|>",
                "<|pad|>": "<|dummy_85|>", "<|user|>": "<|im_start|>", "<|observation|>": "<|dummy_83|>"}
    GGUF_PRE = "gpt-4o"
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, POSITIONS = 32, 2, 3, 48, 16, 256
    LEAST, MOST = 60, 90
    # the published system prompt is 2,300 characters long
    TEMPLATE = (
        "<|im_start|>system<|im_sep|>You are Phi. Now, try to solve the following question:<|im_end|>"
        "{% for message in messages %}{% if (message['role'] == 'user') %}"
        "{{'<|im_start|>user<|im_sep|>' + message['content'] + '<|im_end|>'}}{% elif (message['role'] == 'assistant') %}"
        "{{'<|im_start|>assistant<|im_sep|>'}}{% generation %}{{message['content'] + '<|im_end|>'}}{% endgeneration %}"
        "{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant<|im_sep|>' }}{% endif %}"
    )

    def config(self):
        return {
            "architectures": ["Phi4ForCausalLMV"], "attention_bias": False, "attention_dropout": 0.0,
            "bos_token_id": self.token("<|endoftext|>"), "dtype": "bfloat16", "embd_pdrop": 0.0,
            "eos_token_id": self.token("<|im_end|>"), "hidden_act": "silu", "hidden_size": HIDDEN,
            "image_aspect_ratio": "square", "initializer_range": 0.02, "intermediate_size": FF,
            "max_num_patches": self.MOST, "max_position_embeddings": 1024, "min_num_patches": self.LEAST,
            "mm_hidden_size": self.WIDTH, "mm_projector_type": "mlp2x_gelu",
            "mm_vision_tower": "google/siglip2-so400m-patch16-naflex", "model_type": "phi4-siglip",
            "num_attention_heads": HEADS, "num_hidden_layers": LAYERS, "num_key_value_heads": KV_HEADS,
            "original_max_position_embeddings": 1024, "pad_token_id": self.token("<|dummy_85|>"),
            "partial_rotary_factor": 1.0, "resid_pdrop": 0.0, "rms_norm_eps": 1e-05, "rope_scaling": None,
            "rope_theta": 500000, "sliding_window": None, "tie_word_embeddings": False,
            "tokenizer_model_max_length": 16384, "tokenizer_padding_side": "right", "use_cache": True,
            "use_mm_proj": True, "vocab_size": VOCAB,
            "vision_config": {"hidden_size": self.WIDTH, "intermediate_size": self.TOWER_FF,
                              "model_type": "siglip2_vision_model", "num_attention_heads": self.TOWER_HEADS,
                              "num_hidden_layers": self.TOWER_LAYERS},
        }

    def weights(self):
        t, stacked = {"lm_head.weight": rand(VOCAB, HIDDEN, std=0.3)}, decoder_weights("model")
        for name, value in stacked.items():
            for joined, parts in {"self_attn.qkv_proj": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                                  "mlp.gate_up_proj": ["mlp.gate_proj", "mlp.up_proj"]}.items():
                if parts[0] in name:
                    t[name.replace(parts[0], joined)] = torch.cat([stacked[name.replace(parts[0], p)] for p in parts])
            if not any(part in name for part in ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"]):
                t[name] = value
        width, tower = self.WIDTH, "model.vision_tower.vision_tower.vision_model"
        t |= siglip_weights(tower, width, self.TOWER_FF, self.TOWER_LAYERS, self.PATCH, self.POSITIONS,
                            "self_attn.out_proj")
        patches = f"{tower}.embeddings.patch_embedding.weight"
        t[patches] = t[patches].flatten(1)
        head = f"{tower}.head"
        t |= {f"{head}.probe": rand(1, 1, width), f"{head}.attention.in_proj_weight": rand(3 * width, width),
              f"{head}.attention.in_proj_bias": rand(3 * width), **layer_norm(f"{head}.layernorm", width),
              **linear_weights(f"{head}.attention.out_proj", width, width, std=0.1),
              **linear_weights(f"{head}.mlp.fc1", self.TOWER_FF, width, std=0.1),
              **linear_weights(f"{head}.mlp.fc2", width, self.TOWER_FF, std=0.1)}
        return t | linear_weights("model.mm_projector.0", HIDDEN, width, std=0.3) \
            | linear_weights("model.mm_projector.2", HIDDEN, HIDDEN, std=0.3)

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps({
            "do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True,
            "image_mean": [0.5] * 3, "image_processor_type": "Siglip2ImageProcessorNoUpscale", "image_std": [0.5] * 3,
            "max_num_patches": self.MOST, "min_num_patches": self.LEAST, "patch_size": self.PATCH,
            "processor_class": "Phi4VisionRProcessor", "rescale_factor": 0.00392156862745098, "resample": 2,
        }, indent=1) + "\n")
        (self.out / "chat_template.jinja").write_text(self.TEMPLATE)
        # every published special token takes the whitespace around it
        path = self.out / "tokenizer.json"
        tokenizer = self.read("tokenizer.json")
        for token in tokenizer["added_tokens"]:
            token["lstrip"] = token["rstrip"] = True
        path.write_text(json.dumps(tokenizer))
        self.edit_tokenizer_config(add_bos_token=False, add_prefix_space=False, tokenizer_class="GPT2Tokenizer",
                                   unk_token="<|endoftext|>")

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer

        self.modeling = published("published_phi4", self.remote, "modeling_phi4_visionr")
        processing = published("published_phi4", self.remote, "processing_phi4_visionr")
        # its own `from_pretrained` loads the tower apart, and reports nothing
        self.dtype, self.device = dtype, device
        self.model = self.modeling.Phi4ForCausalLMV.from_pretrained(self.out, torch_dtype=dtype, **kwargs)
        self.model.to(device=device, dtype=dtype).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        self.image_token = self.tokenizer.convert_tokens_to_ids("<|dummy_83|>")
        settings = {k: v for k, v in self.read("preprocessor_config.json").items()
                    if k not in ("auto_map", "image_processor_type", "processor_class")}
        self.processor = processing.Phi4VisionRProcessor(
            self.modeling.Siglip2ImageProcessorNoUpscale(**settings), self.tokenizer)
        self.after_image = "\n"

    def pixels(self, image):
        built = self.processor.image_processor([image], return_tensors="pt")
        return built["pixel_values"][0][built["pixel_attention_mask"][0].bool()]

    def inputs(self, turns, images):
        messages = [{"role": role, "content": ("<image>" + self.after_image) * len(shown) + text}
                    for role, shown, text in turns]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        shown = [images[i] for _, indices, _ in turns for i in indices]
        built = self.processor(text, images=shown or None, return_tensors="pt")
        ids, grids = [], iter(built["spatial_shapes"].tolist() if shown else [])
        for token in built["input_ids"][0].tolist():
            ids += [self.image_token] * int(np.prod(next(grids))) if token < 0 else [token]
        keys = ["pixel_values", "pixel_attention_mask", "spatial_shapes"]
        return {"input_ids": torch.tensor([ids])} | {key: built[key] for key in keys if shown}

    def embeds(self, ids, inputs):
        embeds = self.model.model.embed_tokens(ids.to(self.device)).clone()
        if "pixel_values" in inputs:
            images = transformers.BatchFeature({k: v for k, v in inputs.items() if k != "input_ids"})
            at = (inputs["input_ids"][0] == self.image_token).nonzero()[:, 0]
            embeds[0, at.to(self.device)] = torch.cat(self.model.encode_images(images)).to(embeds.dtype)
        return embeds

    @torch.no_grad()
    def answer(self, inputs, fed=None):
        ids, tokens, logits = inputs["input_ids"], [], []
        for step in range(STEPS):
            hidden = self.model.model(inputs_embeds=self.embeds(ids, inputs), use_cache=False).last_hidden_state
            logits.append(self.model.lm_head(hidden[0, -1]).float())
            tokens.append(int(logits[-1].argmax()) if fed is None else fed[step])
            ids = torch.cat([ids, torch.tensor([[tokens[-1]]])], 1)
        return tokens, torch.stack(logits)

    def stops(self):
        return [self.processor.tokenizer.convert_tokens_to_ids("<|im_end|>")]

    @torch.no_grad()
    def generate(self, inputs, steps, top):
        answer, cache = [], transformers.DynamicCache()
        embeds = self.embeds(inputs["input_ids"], inputs)
        while True:
            hidden = self.model.model(inputs_embeds=embeds, past_key_values=cache, use_cache=True).last_hidden_state
            values = self.model.lm_head(hidden[0, -1]).float().log_softmax(-1).topk(top)
            token = values.indices[0].item()
            answer.append((token, list(zip(values.indices.tolist(), values.values.tolist()))))
            if token in self.stops() or len(answer) == steps:
                return answer
            embeds = self.model.model.embed_tokens(torch.tensor([[token]], device=self.device))

    def model_mistakes(self):
        from transformers.models.phi3 import modeling_phi3

        tower, images = self.model.get_vision_tower(), self.processor.image_processor
        interpolate = torch.nn.functional.interpolate

        def planes_first(kept):
            def patches(image, size):
                built = kept(image, size)
                return built.reshape(len(built), -1, 3).transpose(0, 2, 1).reshape(len(built), -1)
            return patches

        return {
            "the last layer read": lambda: patched(tower, "select_layer", lambda _: -1),
            "positions resized corner to corner": lambda: patched(
                torch.nn.functional, "interpolate",
                lambda _: lambda x, **k: interpolate(x, size=k["size"], mode="bilinear", align_corners=True)),
            "positions resized without antialiasing": lambda: patched(
                torch.nn.functional, "interpolate",
                lambda _: lambda x, **k: interpolate(x, size=k["size"], mode="bilinear", align_corners=False)),
            "patches a plane at a time": lambda: patched(
                self.modeling.siglip2_ips, "convert_image_to_patches", planes_first),
            "small images left small": lambda: patched(images, "min_num_patches", lambda _: 1),
            "every image scaled up to the most patches": lambda: patched(
                images, "min_num_patches", lambda _: images.max_num_patches),
            "the line break after an image dropped": lambda: patched(self, "after_image", lambda _: ""),
            "a bicubic resize": lambda: patched(images, "resample", lambda _: Image.Resampling.BICUBIC),
            "CLIP's normalization": lambda: patched(images, "image_std", lambda _: CLIP_STD),
            "adjacent rotary pairs": lambda: patched(modeling_phi3, "apply_rotary_pos_emb", lambda _: interleaved_rotary),
        }


class Qwen35Vlm(SmallVlm):
    """A model over Qwen3.5's text half: a recurrent layer, then an attention layer."""

    TIED_HEAD = True
    TEXT_HEAD_DIM, LINEAR_HEADS, LINEAR_VALUE_HEADS, LINEAR_HEAD_DIM, CONV = 32, 4, 4, 16, 4
    TEXT_MODULE = "qwen3_5"
    # the rotated pairs that turn with time, height and width
    SECTIONS = [2, 1, 1]

    def text_config(self):
        return {
            "attention_bias": False, "attention_dropout": 0.0, "attn_output_gate": True, "dtype": "bfloat16",
            "eos_token_id": self.token("<|im_end|>"), "full_attention_interval": 2, "head_dim": self.TEXT_HEAD_DIM,
            "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": FF,
            "layer_types": ["linear_attention", "full_attention"], "linear_conv_kernel_dim": self.CONV,
            "linear_key_head_dim": self.LINEAR_HEAD_DIM, "linear_num_key_heads": self.LINEAR_HEADS,
            "linear_num_value_heads": self.LINEAR_VALUE_HEADS, "linear_value_head_dim": self.LINEAR_HEAD_DIM,
            "mamba_ssm_dtype": "float32", "max_position_embeddings": 262144, "mlp_only_layers": [],
            "model_type": "qwen3_5_text", "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
            "num_attention_heads": HEADS, "num_hidden_layers": LAYERS, "num_key_value_heads": KV_HEADS,
            "partial_rotary_factor": 0.25, "rms_norm_eps": 1e-06, "rope_parameters": self.rope(),
            "tie_word_embeddings": self.TIED_HEAD, "vocab_size": VOCAB,
        }

    def rope(self):
        return {"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"}

    def text_weights(self):
        text = "model.language_model"
        t = {f"{text}.embed_tokens.weight": rand(VOCAB, HIDDEN, std=0.3), f"{text}.norm.weight": norm(HIDDEN)}
        if not self.TIED_HEAD:
            t["lm_head.weight"] = rand(VOCAB, HIDDEN, std=0.3)
            # an image token in an answer would have no image
            t["lm_head.weight"][self.token("<|image_pad|>")] = 0
        keys, values = self.LINEAR_HEADS * self.LINEAR_HEAD_DIM, self.LINEAR_VALUE_HEADS * self.LINEAR_HEAD_DIM
        mixed, wide, narrow = 2 * keys + values, HEADS * self.TEXT_HEAD_DIM, KV_HEADS * self.TEXT_HEAD_DIM
        mixers = [
            {"linear_attn.in_proj_qkv": (mixed, HIDDEN), "linear_attn.in_proj_z": (values, HIDDEN),
             "linear_attn.in_proj_a": (self.LINEAR_VALUE_HEADS, HIDDEN),
             "linear_attn.in_proj_b": (self.LINEAR_VALUE_HEADS, HIDDEN),
             "linear_attn.conv1d": (mixed, 1, self.CONV), "linear_attn.out_proj": (HIDDEN, values)},
            {"self_attn.q_proj": (2 * wide, HIDDEN), "self_attn.k_proj": (narrow, HIDDEN),
             "self_attn.v_proj": (narrow, HIDDEN), "self_attn.o_proj": (HIDDEN, wide)},
        ]
        for layer, mixer in enumerate(mixers):
            p = f"{text}.layers.{layer}"
            t |= {f"{p}.{name}.weight": rand(*shape, std=0.3) for name, shape in mixer.items()}
            t |= self.mlp_weights(f"{p}.mlp")
            t |= {f"{p}.input_layernorm.weight": norm(HIDDEN), f"{p}.post_attention_layernorm.weight": norm(HIDDEN)}
        t |= {f"{text}.layers.1.self_attn.{name}_norm.weight": norm(self.TEXT_HEAD_DIM) for name in "qk"}
        linear = f"{text}.layers.0.linear_attn"
        t |= {f"{linear}.A_log": 1 + rand(self.LINEAR_VALUE_HEADS), f"{linear}.dt_bias": rand(self.LINEAR_VALUE_HEADS) - 2,
              f"{linear}.norm.weight": norm(self.LINEAR_HEAD_DIM)}
        return t

    def mlp_weights(self, mlp):
        shapes = {"gate_proj": (FF, HIDDEN), "up_proj": (FF, HIDDEN), "down_proj": (HIDDEN, FF)}
        return {f"{mlp}.{name}.weight": rand(*shape, std=0.3) for name, shape in shapes.items()}

    def answer(self, inputs, fed=None):
        inputs = dict(inputs)
        kinds = inputs.pop("mm_token_type_ids", None)
        if kinds is None or not any(name.startswith("pixel_values") for name in inputs):
            return super().answer(inputs, fed)
        forward = self.model.forward
        grown = lambda input_ids, **rest: forward(
            input_ids=input_ids, **rest,
            mm_token_type_ids=torch.nn.functional.pad(kinds, (0, input_ids.shape[1] - kinds.shape[1])))
        with patched(self.model, "forward", lambda _: grown):
            return super().answer(inputs, fed)

    def generate(self, inputs, steps, top):
        return super().generate({k: v for k, v in inputs.items() if k != "attention_mask"}, steps, top)

    def text_mistakes(self):
        modeling = importlib.import_module(f"transformers.models.{self.TEXT_MODULE}.modeling_{self.TEXT_MODULE}")
        return {"adjacent rotary pairs": lambda: patched(modeling, "apply_rotary_pos_emb", lambda _: interleaved_rotary)}


class LightOnOcr3(Qwen35Vlm):
    """The 4B of LightOnOCR 3, a Qwen3.5 in all but name: its smaller siblings are laid out as LightOnOCR 2."""

    # replaced in this order
    SPECIALS = {"<|endoftext|>": "<|image_pad|>", "<|pad|>": "<|endoftext|>", "<|begin|>": "<|im_start|>",
                "<|end|>": "<|im_end|>", "[gMASK]": "<|vision_start|>", "<|user|>": "<|vision_end|>",
                "<|observation|>": "<|video_pad|>"}
    GGUF_PRE = "qwen35"
    # it has no draft layers
    TEXT_FLAGS = ("--no-mtp",)
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, MERGE, TABLE = 32, 2, 3, 48, 16, 2, 6
    # compared through the logits
    PIXELS = False
    # the first is halfway between two widths
    IMAGES = [(144, 124), *IMAGES[1:]]
    IMAGE_PROCESSOR = {"merge_size": MERGE, "patch_size": PATCH, "temporal_patch_size": 2, "image_mean": [0.5] * 3,
                       "image_std": [0.5] * 3, "size": {"longest_edge": 192 * 192, "shortest_edge": 96 * 96}}
    TEMPLATE = (
        "{%- macro render_content(content) %}{%- if content is string %}{{- content }}{%- else %}"
        "{%- for item in content %}{%- if 'image' in item or 'image_url' in item or item.type == 'image' %}"
        "{{- '<|vision_start|><|image_pad|><|vision_end|>' }}{%- elif 'text' in item %}{{- item.text }}{%- endif %}"
        "{%- endfor %}{%- endif %}{%- endmacro %}"
        "{%- for message in messages %}{%- set content = render_content(message.content)|trim %}"
        "{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>\\n' }}{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
        "{%- if enable_thinking is not defined or enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}"
        "{%- else %}{{- '<think>\\n' }}{%- endif %}{%- endif %}"
    )

    def text_config(self):
        return super().text_config() | {"mtp_num_hidden_layers": 0, "bos_token_id": None, "pad_token_id": None,
                                        "eos_token_id": self.token("<|endoftext|>")}

    def rope(self):
        # the published 1e7 leaves rows and columns next to no turn in a head this small
        return super().rope() | {"mrope_interleaved": True, "mrope_section": self.SECTIONS, "rope_theta": 10}

    def config(self):
        return {
            "architectures": ["Qwen3_5ForConditionalGeneration"], "bos_token_id": None, "dtype": "bfloat16",
            "eos_token_id": self.token("<|im_end|>"), "image_token_id": self.token("<|image_pad|>"),
            "model_type": "qwen3_5", "pad_token_id": self.token("<|endoftext|>"), "text_config": self.text_config(),
            "tie_word_embeddings": True, "video_token_id": self.token("<|video_pad|>"),
            "vision_config": {
                "deepstack_visual_indexes": [], "depth": self.TOWER_LAYERS, "dtype": "bfloat16",
                "hidden_act": "gelu_pytorch_tanh", "hidden_size": self.WIDTH, "in_channels": 3,
                "initializer_range": 0.02, "intermediate_size": self.TOWER_FF, "model_type": "qwen3_5",
                "num_heads": self.TOWER_HEADS, "num_position_embeddings": self.TABLE**2, "out_hidden_size": HIDDEN,
                "patch_size": self.PATCH, "spatial_merge_size": self.MERGE, "temporal_patch_size": 2,
            },
            "vision_end_token_id": self.token("<|vision_end|>"),
            "vision_start_token_id": self.token("<|vision_start|>"),
        }

    def weights(self):
        tower, width, merged = "model.visual", self.WIDTH, self.MERGE**2 * self.WIDTH
        t = self.text_weights() | {
            f"{tower}.patch_embed.proj.weight": rand(width, 3, 2, self.PATCH, self.PATCH, std=0.07),
            f"{tower}.patch_embed.proj.bias": rand(width, std=0.1),
            f"{tower}.pos_embed.weight": rand(self.TABLE**2, width, std=0.5),
        }
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.blocks.{layer}"
            t |= layer_norm(f"{p}.norm1", width) | layer_norm(f"{p}.norm2", width)
            t |= linear_weights(f"{p}.attn.qkv", 3 * width, width, std=0.3) \
                | linear_weights(f"{p}.attn.proj", width, width, std=0.4) \
                | linear_weights(f"{p}.mlp.linear_fc1", self.TOWER_FF, width, std=0.3) \
                | linear_weights(f"{p}.mlp.linear_fc2", width, self.TOWER_FF, std=0.3)
        return t | layer_norm(f"{tower}.merger.norm", width) \
            | linear_weights(f"{tower}.merger.linear_fc1", merged, merged, std=0.2) \
            | linear_weights(f"{tower}.merger.linear_fc2", HIDDEN, merged, std=0.2)

    def write_processor(self):
        # published in both places
        (self.out / "preprocessor_config.json").write_text(json.dumps(
            self.IMAGE_PROCESSOR | {"image_processor_type": "Qwen2VLImageProcessorFast",
                                    "processor_class": "Qwen3VLProcessor"}, indent=1) + "\n")
        (self.out / "processor_config.json").write_text(json.dumps({
            "image_processor": self.IMAGE_PROCESSOR | {
                "do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True, "resample": 3,
                "image_processor_type": "Qwen2VLImageProcessor", "rescale_factor": 0.00392156862745098},
            "processor_class": "Qwen3VLProcessor"}, indent=1) + "\n")
        (self.out / "chat_template.jinja").write_text(self.TEMPLATE)
        self.edit_tokenizer_config(add_bos_token=False, bos_token=None, image_token="<|image_pad|>",
                                   video_token="<|video_pad|>", vision_bos_token="<|vision_start|>",
                                   vision_eos_token="<|vision_end|>")

    def load(self, dtype=torch.float32, device="cpu"):
        from transformers import Qwen3_5ForConditionalGeneration

        self.load_model(Qwen3_5ForConditionalGeneration, dtype, device)
        self.load_processor()
        self.image_token = self.model.config.image_token_id

    def load_processor(self):
        from transformers import AutoTokenizer, Qwen3VLProcessor
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        settings = {k: v for k, v in self.read("preprocessor_config.json").items()
                    if k not in ("image_processor_type", "processor_class")}
        # Transformers has no Pillow processor for videos, and asks for one
        self.processor = Qwen3VLProcessor(Qwen2VLImageProcessorPil(**settings), self.tokenizer, Qwen3VLVideoProcessor(),
                                          chat_template=(self.out / "chat_template.jinja").read_text())

    def images_first(self, inputs):
        ids = inputs["input_ids"][0]
        # the markers go along: images are told apart by them
        markers = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
        image = torch.isin(ids, torch.tensor([self.token(name) for name in markers]))
        reorder = lambda row: torch.cat([row[image], row[~image]])[None]
        return inputs | {name: reorder(inputs[name][0]) for name in ["input_ids", "mm_token_type_ids"]}

    def model_mistakes(self):
        from transformers.models.qwen3_5 import modeling_qwen3_5

        images, model = self.processor.image_processor, self.model.model
        # older versions also give it the hidden states
        columns_first = lambda forward: lambda rotary, *args: forward(rotary, *args[:-1], args[-1].flip(-1))
        return self.text_mistakes() | {
            "rows read as columns in the tower": lambda: patched(modeling_qwen3_5.Qwen3_5VisionRotaryEmbedding, "forward",
                                                                 columns_first),
            "position embeddings resized without their corners": lambda: patched(
                model.visual, "interpolation_align_corners", lambda _: False),
            "positions in a row": lambda: patched(model, "compute_3d_position_ids", lambda _: lambda **_: None),
            "CLIP's normalization": lambda: patched_all([images], "image_std", lambda _: CLIP_STD),
            "a bilinear resize": lambda: patched(images, "resample", lambda _: Image.Resampling.BILINEAR),
        }


class MiniCpmV46(Qwen35Vlm):
    """Qwen3.5 behind a SigLIP tower that merges patches halfway, over an image and its slices."""

    # replaced in this order
    SPECIALS = {"<|endoftext|>": "<|image_pad|>", "<|pad|>": "<|endoftext|>", "<|begin|>": "<|im_start|>",
                "<|end|>": "<|im_end|>", "[gMASK]": "<image>", "<|user|>": "</image>", "<|observation|>": "<slice>"}
    ADDED = ["</slice>", "<image_id>", "</image_id>", "<|video_pad|>"]
    GGUF_PRE = "qwen35"
    NAME, CLASS = "minicpmv4_6", "MiniCPMV4_6"
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, TABLE = 32, 2, 3, 48, 14, 20
    # the layer the tower's merger follows
    INSERT = 1
    # an image of no more pixels than a slice has none
    SLICE, MAX_SLICES = 120, 9
    # in front of an assistant's turn; 4.7 and OCR write an empty one
    THOUGHT = ""
    # scales the tower's queries and keys: attention too sharp amplifies the 16-bit rounding of the CUDA kernel
    SHARPNESS = 1.0
    TEMPLATE = (
        "{%- macro render_content(content) -%}{%- if content is string -%}{{- content -}}{%- else -%}"
        "{%- set ns = namespace(parts=[]) -%}{%- for item in content -%}"
        "{%- if 'image' in item or 'image_url' in item or item.type == 'image' -%}"
        "{%- set ns.parts = ns.parts + ['<|image_pad|>'] -%}{%- elif 'text' in item -%}"
        "{%- set ns.parts = ns.parts + [item.text] -%}{%- endif -%}{%- endfor -%}{{- ns.parts | join('\\n') -}}"
        "{%- endif -%}{%- endmacro -%}"
        "{%- for message in messages %}{%- set content = render_content(message.content)|trim %}"
        "{%- if message.role == 'assistant' %}{{- '<|im_start|>assistant\\n<THOUGHT>' + content + '<|im_end|>\\n' }}"
        "{%- else %}{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}{%- endif %}"
        "{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"
        "{%- endif %}"
    )

    @contextmanager
    def text_source(self, llama):
        # the converter writes the published sections where the config has none
        config = self.config()
        config["text_config"]["rope_parameters"]["mrope_section"] = self.SECTIONS
        with self.with_config(config) as source:
            yield source

    def config(self):
        return {
            "architectures": [f"{self.CLASS}ForConditionalGeneration"], "model_type": self.NAME,
            "tie_word_embeddings": self.TIED_HEAD, "image_token_id": self.token("<|image_pad|>"),
            "video_token_id": self.token("<|video_pad|>"), "insert_layer_id": self.INSERT,
            "text_config": self.text_config(),
            "vision_config": {
                "attention_dropout": 0.0, "hidden_act": "gelu_pytorch_tanh", "hidden_size": self.WIDTH,
                "image_size": self.TABLE * self.PATCH, "intermediate_size": self.TOWER_FF, "layer_norm_eps": 1e-06,
                "model_type": f"{self.NAME}_vision", "num_attention_heads": self.TOWER_HEADS, "num_channels": 3,
                "num_hidden_layers": self.TOWER_LAYERS, "patch_size": self.PATCH,
            },
        } | self.own_config()

    def own_config(self):
        return {"drop_vision_last_layer": False, "image_size": 280}

    def weights(self):
        t = self.text_weights()
        tower, width, merged = "model.vision_tower", self.WIDTH, 4 * self.WIDTH
        t |= siglip_weights(tower, width, self.TOWER_FF, self.TOWER_LAYERS, self.PATCH, self.TABLE**2, "self_attn.out_proj")
        halfway, last = f"{tower}.vit_merger", "model.merger.mlp.0"
        t |= layer_norm(f"{halfway}.layer_norm1", width) | layer_norm(f"{halfway}.pre_norm", merged) \
            | layer_norm(f"{last}.pre_norm", merged) \
            | linear_weights(f"{halfway}.linear_1", 4 * self.TOWER_FF, merged, std=0.15) \
            | linear_weights(f"{halfway}.linear_2", width, 4 * self.TOWER_FF, std=0.15) \
            | linear_weights(f"{last}.linear_1", merged, merged, std=0.2) \
            | linear_weights(f"{last}.linear_2", HIDDEN, merged, std=0.2)
        for name in ["q_proj", "k_proj", "v_proj", "out_proj"]:
            t |= linear_weights(f"{halfway}.self_attn.{name}", width, width, std=0.4)
        for name in t:
            if name.startswith(tower) and ("q_proj" in name or "k_proj" in name):
                t[name] *= self.SHARPNESS
        return t

    def preprocessor(self):
        return {"max_slice_nums": self.MAX_SLICES, "scale_resolution": self.SLICE, "patch_size": self.PATCH,
                "use_image_id": True, "slice_mode": True, "image_mean": [0.5] * 3, "image_std": [0.5] * 3,
                "image_processor_type": "MiniCPMV4_6ImageProcessor", "processor_class": "MiniCPMV4_6Processor"}

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps(self.preprocessor(), indent=1) + "\n")
        (self.out / "chat_template.jinja").write_text(self.TEMPLATE.replace("<THOUGHT>", self.THOUGHT.replace("\n", "\\n")))
        self.edit_tokenizer_config(
            add_bos_token=False, bos_token="<|im_start|>", tokenizer_class="Qwen2Tokenizer", image_token="<|image_pad|>",
            video_token="<|video_pad|>", image_start_token="<image>", image_end_token="</image>",
            slice_start_token="<slice>", slice_end_token="</slice>", image_id_start_token="<image_id>",
            image_id_end_token="</image_id>")

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers.models.minicpmv4_6.image_processing_pil_minicpmv4_6 import MiniCPMV4_6ImageProcessorPil

        family = f"transformers.models.{self.NAME}"
        self.modeling = importlib.import_module(f"{family}.modeling_{self.NAME}")
        self.load_model(getattr(self.modeling, f"{self.CLASS}ForConditionalGeneration"), dtype, device, **kwargs)
        # Transformers has no Pillow processor for videos, and asks for one
        videos = {"minicpmv4_7": "minicpmv4_6"}.get(self.NAME, self.NAME)
        video_class = {"minicpmv4_6": "MiniCPMV4_6VideoProcessor", "minicpm_ocr": "MiniCPMOcrVideoProcessor"}[videos]
        video = importlib.import_module(f"transformers.models.{videos}.video_processing_{videos}")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.out)
        settings = {k: v for k, v in self.read("preprocessor_config.json").items()
                    if k not in ("image_processor_type", "processor_class", "mrope_mode")}
        processing = importlib.import_module(f"{family}.processing_{self.NAME}")
        self.processor = getattr(processing, f"{self.CLASS}Processor")(
            MiniCPMV4_6ImageProcessorPil(**settings), getattr(video, video_class)(**settings), self.tokenizer,
            chat_template=(self.out / "chat_template.jinja").read_text())
        self.image_token = self.model.config.image_token_id

    def pixels(self, image):
        strip = self.processor.image_processor([image], return_tensors="pt")["pixel_values"][0]
        return strip.reshape(3, self.PATCH, -1, self.PATCH).permute(2, 0, 1, 3)

    def images_first(self, inputs):
        ids = inputs["input_ids"][0]
        # the markers go along: the canvas is laid out by them
        markers = ["<|image_pad|>", "<|video_pad|>", "<image>", "</image>", "<slice>", "</slice>"]
        image = torch.isin(ids, torch.tensor([self.token(name) for name in markers]))
        reorder = lambda row: torch.cat([row[image], row[~image]])[None]
        return inputs | {name: reorder(inputs[name][0]) for name in ["input_ids", "mm_token_type_ids"] if name in inputs}

    def merger_mistakes(self):
        tower = self.model.model.vision_tower
        return {
            "the tower's merger a layer late": lambda: patched(tower.config, "insert_layer_id", lambda layer: layer + 1),
            "no attention in the tower's merger": lambda: patched(
                tower.vit_merger.self_attn, "forward",
                lambda _: lambda hidden_states, **k: (torch.zeros_like(hidden_states), None)),
        }

    def model_mistakes(self):
        images, processor = self.processor.image_processor, self.processor

        def counted(sizes, side, kwargs=None):
            grids = [torch.arange(h)[:, None] * side + torch.arange(w)[None] for h, w in sizes.tolist()]
            return torch.cat([grid.flatten() for grid in grids])

        return self.merger_mistakes() | self.text_mistakes() | {
            "no slices": lambda: patched(images, "slice_mode", lambda _: False),
            "no numbers before the images": lambda: patched(processor, "default_use_image_id", lambda _: False),
            "the line break between rows of slices dropped": lambda: patched(
                processor, "replace_image_token",
                lambda kept: lambda *args, **kwargs: kept(*args, **kwargs).replace("\n", "")),
            "positions counted from the table's corner": lambda: patched(
                self.modeling, "get_vision_nearest_position_ids", lambda _: counted),
            "a bilinear resize": lambda: patched(images, "resample", lambda _: Image.Resampling.BILINEAR),
            "CLIP's normalization": lambda: patched(images, "image_std", lambda _: CLIP_STD),
        }


class MiniCpmV47(MiniCpmV46):
    """The same, with an image's tokens at their places on it and a separate output head."""

    NAME, CLASS = "minicpmv4_7", "MiniCPMV4_7"
    TIED_HEAD = False
    THOUGHT = "<think>\n\n</think>\n\n"
    SHARPNESS = 0.6

    def rope(self):
        # the published 1e7 leaves rows and columns next to no turn in a head this small
        return super().rope() | {"mrope_interleaved": True, "mrope_section": self.SECTIONS, "rope_theta": 10}

    def own_config(self):
        return {"downsample_mode": "16x", "mrope_mode": "canvas", "version": 4.7, "newline_id": self.newline(),
                "image_start_id": self.token("<image>"), "image_end_id": self.token("</image>"),
                "slice_start_id": self.token("<slice>"), "slice_end_id": self.token("</slice>")}

    def newline(self):
        return len(llama_cpp.SPECIALS) + ord("\n")

    def preprocessor(self):
        return {"max_slice_nums": self.MAX_SLICES, "scale_resolution": self.SLICE, "image_mean": [0.5] * 3,
                "image_std": [0.5] * 3, "mrope_mode": "canvas"}

    def model_mistakes(self):
        model = self.model.model
        return super().model_mistakes() | {
            "positions in a row": lambda: patched(model, "compute_3d_position_ids", lambda _: lambda **_: None),
            "slices at the canvas's corner": lambda: patched(
                model, "get_vision_position_ids",
                lambda kept: lambda *args, **k: kept(*args, **k | {"h_offset": 0, "w_offset": 0})),
        }


class MiniCpmV47Moe(MiniCpmV47):
    """Its 35B, whose text half has experts, over images and videos."""

    TEXT_MODULE = "qwen3_5_moe"
    LINEAR_VALUE_HEADS = 8
    EXPERTS, EXPERTS_PER_TOKEN, EXPERT_FF = 4, 2, 32
    TEMPLATE = MiniCpmV47.TEMPLATE.replace(
        "{%- elif 'text' in item -%}", "{%- elif 'video' in item or item.type == 'video' -%}"
        "{%- set ns.parts = ns.parts + ['<|video_pad|>'] -%}{%- elif 'text' in item -%}")
    # frames of no more pixels than a slice, and of two slices; Transformers takes only videos of one length together
    VIDEOS = [{"size": (120, 90), "frames": 3, "sound": None}, {"size": (200, 130), "frames": 3, "sound": None}]
    # a message's images come first and its videos last
    CHATS = [
        [("user", [], "Hello there")],
        [("user", [("image", 0)], "Read this.")],
        [("user", [("video", 0)], LONG)],
        [("user", [("video", 1)], "What is here?"), ("assistant", [], "Two lines"),
         ("user", [("image", 1)], "And in this one?")],
        [("user", [("image", 2), ("video", 0), ("video", 1)], LONG)],
    ]

    def text_config(self):
        config = super().text_config() | {
            "model_type": "qwen3_5_moe_text", "moe_intermediate_size": self.EXPERT_FF, "num_experts": self.EXPERTS,
            "num_experts_per_tok": self.EXPERTS_PER_TOKEN, "output_router_logits": False, "router_aux_loss_coef": 0.001,
            "shared_expert_intermediate_size": self.EXPERT_FF}
        del config["intermediate_size"]
        return config

    def text_weights(self):
        t = super().text_weights()
        t["lm_head.weight"][self.token("<|video_pad|>")] = 0
        return t

    def mlp_weights(self, mlp):
        ff = self.EXPERT_FF
        shapes = {"shared_expert.gate_proj": (ff, HIDDEN), "shared_expert.up_proj": (ff, HIDDEN),
                  "shared_expert.down_proj": (HIDDEN, ff), "shared_expert_gate": (1, HIDDEN)}
        return {f"{mlp}.{name}.weight": rand(*shape, std=0.3) for name, shape in shapes.items()} | {
            # apart enough that no rounding changes a token's experts
            f"{mlp}.gate.weight": rand(self.EXPERTS, HIDDEN, std=1.0),
            f"{mlp}.experts.gate_up_proj": rand(self.EXPERTS, 2 * ff, HIDDEN, std=0.3),
            f"{mlp}.experts.down_proj": rand(self.EXPERTS, HIDDEN, ff, std=0.3)}

    def described(self, turns):
        return [{"role": role, "media": shown, "text": text} for role, shown, text in turns]

    def messages(self, turns, images):
        parts = lambda shown, text: [{"type": kind} for kind, _ in shown] + [{"type": "text", "text": text}]
        return [{"role": role, "content": parts(shown, text) if shown else text} for role, shown, text in turns]

    def load(self, *args, **kwargs):
        super().load(*args, **kwargs)
        type(self.processor.video_processor).resize = resized_frames

    def inputs(self, turns, images):
        text = self.processor.apply_chat_template(self.messages(turns, images), tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        media = [item for _, shown, _ in turns for item in shown]
        videos = [self.VIDEOS[i] for kind, i in media if kind == "video"]
        return dict(self.processor(
            text=[text], images=[images[i] for kind, i in media if kind == "image"] or None, return_tensors="pt",
            videos=[self.frames(video) for video in videos] or None, do_sample_frames=False))

    def frames(self, video):
        return torch.from_numpy(footage(video["size"], video["frames"])).permute(0, 3, 1, 2)

    def mistakes(self):
        experts = [layer.mlp for layer in self.model.model.language_model.layers]
        halves = lambda kept: torch.nn.Parameter(torch.cat(kept.chunk(2, dim=1)[::-1], 1))
        videos = self.processor.video_processor
        return super().mistakes() | {
            "one expert for each token": lambda: patched_all([mlp.gate for mlp in experts], "top_k", lambda _: 1),
            "the experts' gates and values exchanged": lambda: patched_all(
                [mlp.experts for mlp in experts], "gate_up_proj", halves),
            "no slices of frames": lambda: patched(videos, "max_slice_nums", lambda _: 1),
            "frames backwards": lambda: patched(self, "frames", lambda kept: lambda video: kept(video).flip(0)),
            "numbers before the videos": lambda: patched(
                self.processor, "_prepend_local_ids",
                lambda kept: lambda text, runs, token: [f"<image_id>{i}</image_id>{run}" for i, run in enumerate(runs)]),
        }


class MiniCpmOcr(MiniCpmV46):
    """The same without the merger inside the tower, whose weights the repository keeps."""

    NAME, CLASS = "minicpm_ocr", "MiniCPMOcr"
    THOUGHT = MiniCpmV47.THOUGHT
    SHARPNESS = 0.4

    def own_config(self):
        return {"downsample_mode": "4x"}

    def preprocessor(self):
        return super().preprocessor() | {"downsample_mode": "4x", "image_processor_type": "MiniCPMOcrImageProcessor",
                                         "processor_class": "MiniCPMOcrProcessor"}

    def merger_mistakes(self):
        images = self.processor.image_processor
        return {"sizes for the tower's merger": lambda: patched(
            images, "find_best_resize",
            lambda kept: lambda *args, **kwargs: kept(*args, **kwargs | {"downsample_mode": "16x"}))}


class DotsOcr(SmallVlm):
    """Its published code needs Transformers 4.51 or a later 4."""

    # replaced in this order
    SPECIALS = {"<|pad|>": "<|assistant|>", "<|begin|>": "<|endofuser|>", "<|end|>": "<|endofassistant|>",
                "[gMASK]": "<|img|>", "<|observation|>": "<|imgpad|>"}
    ADDED = ["<|endofimg|>", "<|system|>", "<|endofsystem|>"]
    GGUF_PRE = "qwen2"
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH = 32, 2, 3, 48, 14
    MIN_PIXELS, MAX_PIXELS = 3136, 40000
    # the tokenizer has one of its own, which takes no images
    TEXT_TEMPLATE = """\
{%- for m in messages %}
    {%- if m.role == 'system' %}
        {{- '<|system|>' + m.content + '<|endofsystem|>\\n' }}
    {%- elif m.role == 'user' %}
        {{- '<|user|>' + m.content + '<|endofuser|>' }}
    {%- elif m.role == 'assistant' %}
        {{- '<|assistant|>' + m.content }}
        {%- if not loop.last %}
            {{- '<|endofassistant|>' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if messages[-1].role != 'assistant' %}
    {{- '<|assistant|>' }}
{%- endif %}"""
    # list content leaves out the user's markers, as published
    TEMPLATE = (
        "{% set image_count = namespace(value=0) %}{%- for m in messages %}{%- if m.role == 'system' %}"
        "{{- '<|system|>' + m.content + '<|endofsystem|>\n' }}{%- elif m.role == 'user' %}{% if m.content is string %}"
        "{{- '<|user|>' + m.content + '<|endofuser|>' }}{% else %} {% for content in m.content %}"
        "{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}"
        "{% set image_count.value = image_count.value + 1 %}{% if add_vision_id %}Picture {{ image_count.value }}: "
        "{% endif %}<|img|><|imgpad|><|endofimg|>{% elif 'text' in content %}{{ content['text'] }}{% endif %}"
        "{% endfor %}{%- endif %}{%- elif m.role == 'assistant' %}{{- '<|assistant|>' + m.content }}"
        "{%- if not loop.last %}{{- '<|endofassistant|>' }}{%- endif %}{%- endif %}{%- endfor %}"
        "{%- if messages[-1].role != 'assistant' %}{{- '<|assistant|>' }}{%- endif %}"
    )

    def config(self):
        return {
            "architectures": ["DotsOCRForCausalLM"], "model_type": "dots_ocr", "attention_bias": True,
            "attention_dropout": 0.0, "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02,
            "intermediate_size": FF, "max_position_embeddings": 131072, "max_window_layers": LAYERS,
            "num_attention_heads": HEADS, "num_hidden_layers": LAYERS, "num_key_value_heads": KV_HEADS,
            "rms_norm_eps": 1e-06, "rope_scaling": None, "rope_theta": 1000000, "sliding_window": 131072,
            "tie_word_embeddings": False, "torch_dtype": "bfloat16", "use_cache": True, "use_sliding_window": False,
            "vocab_size": VOCAB, "image_token_id": self.token("<|imgpad|>"), "video_token_id": 0,
            "vision_config": {
                "embed_dim": self.WIDTH, "hidden_size": HIDDEN, "intermediate_size": self.TOWER_FF,
                "num_hidden_layers": self.TOWER_LAYERS, "num_attention_heads": self.TOWER_HEADS, "num_channels": 3,
                "patch_size": self.PATCH, "post_norm": True, "rms_norm_eps": 1e-05, "spatial_merge_size": 2,
                "temporal_patch_size": 1, "use_bias": False, "attn_implementation": "flash_attention_2",
                "init_merger_std": 0.02, "initializer_range": 0.02, "is_causal": False,
            },
        }

    def weights(self):
        width, merged, tower = self.WIDTH, 4 * self.WIDTH, "vision_tower"
        t = decoder_weights("model") | {"lm_head.weight": rand(VOCAB, HIDDEN, std=0.3)}
        # an image token in an answer would have no image
        t["lm_head.weight"][self.token("<|imgpad|>")] = 0
        for layer in range(LAYERS):
            for name, heads in {"q": HEADS, "k": KV_HEADS, "v": KV_HEADS}.items():
                t[f"model.layers.{layer}.self_attn.{name}_proj.bias"] = rand(heads * HEAD_DIM, std=0.1)
        patchifier = f"{tower}.patch_embed.patchifier"
        t |= {f"{patchifier}.proj.weight": rand(width, 3, self.PATCH, self.PATCH, std=0.1),
              f"{patchifier}.proj.bias": rand(width, std=0.1), f"{patchifier}.norm.weight": norm(width),
              f"{tower}.post_trunk_norm.weight": norm(width)}
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.blocks.{layer}"
            shapes = {"attn.qkv": (3 * width, width), "attn.proj": (width, width), "mlp.fc1": (self.TOWER_FF, width),
                      "mlp.fc2": (width, self.TOWER_FF), "mlp.fc3": (self.TOWER_FF, width)}
            t |= {f"{p}.{name}.weight": rand(*shape, std=0.3) for name, shape in shapes.items()}
            t |= {f"{p}.norm{i}.weight": norm(width) for i in (1, 2)}
            # attention any sharper amplifies the 16-bit rounding of the CUDA kernel
            t[f"{p}.attn.qkv.weight"][:2 * width] *= 0.4
        return t | layer_norm(f"{tower}.merger.ln_q", width) \
            | linear_weights(f"{tower}.merger.mlp.0", merged, merged, std=0.2) \
            | linear_weights(f"{tower}.merger.mlp.2", HIDDEN, merged, std=0.2)

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps({
            "min_pixels": self.MIN_PIXELS, "max_pixels": self.MAX_PIXELS, "patch_size": self.PATCH,
            "temporal_patch_size": 1, "merge_size": 2, "image_mean": CLIP_MEAN, "image_std": CLIP_STD,
            "image_processor_type": "Qwen2VLImageProcessor", "processor_class": "DotsVLProcessor"}, indent=1) + "\n")
        (self.out / "chat_template.json").write_text(json.dumps({"chat_template": self.TEMPLATE}) + "\n")
        (self.out / "generation_config.json").write_text(json.dumps(
            {"eos_token_id": [self.token("<|endoftext|>"), self.token("<|endofassistant|>")]}) + "\n")
        self.edit_tokenizer_config(add_bos_token=False, bos_token=None, eos_token="<|endoftext|>", chat_template=self.TEXT_TEMPLATE,
                                   pad_token="<|endoftext|>", tokenizer_class="Qwen2Tokenizer")

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer, Qwen2VLImageProcessor, Qwen2VLVideoProcessor

        self.vision = published("published_dots", self.remote, "modeling_dots_vision")
        configuration, modeling = (published("published_dots", self.remote, name)
                                   for name in ["configuration_dots", "modeling_dots_ocr"])
        self.load_model(modeling.DotsOCRForCausalLM, dtype, device, **kwargs)
        # the published code always runs its tower in bf16
        tower = self.model.vision_tower
        run = tower.forward
        tower.forward = lambda pixels, grid: run(pixels.to(tower.dtype), grid, bf16=False)
        self.image_token = self.model.config.image_token_id
        settings = {k: v for k, v in self.read("preprocessor_config.json").items()
                    if k not in ("auto_map", "image_processor_type", "processor_class")}
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        self.processor = configuration.DotsVLProcessor.__mro__[1](
            Qwen2VLImageProcessor(**settings), self.tokenizer, Qwen2VLVideoProcessor(),
            chat_template=self.read("chat_template.json")["chat_template"])
        self.processor.image_token, self.processor.image_token_id = "<|imgpad|>", self.image_token

    def pixels(self, image):
        return self.processor.image_processor([image], return_tensors="pt")["pixel_values"]

    def model_mistakes(self):
        from transformers.models.qwen2 import modeling_qwen2

        images, tower = self.processor.image_processor, self.model.vision_tower
        columns_first = lambda angles: lambda grid: angles(grid).unflatten(-1, (2, -1)).flip(-2).flatten(-2)
        silu = torch.nn.functional.silu
        swapped = lambda _: lambda block, x: block.fc2(silu(block.fc3(x)) * block.fc1(x))
        rows = lambda angles: lambda grid: torch.cat([
            torch.cat([tower.rotary_pos_emb(max(h, w))[torch.arange(h).repeat_interleave(w)],
                       tower.rotary_pos_emb(max(h, w))[torch.arange(w).repeat(h)]], -1) for _, h, w in grid.tolist()])
        return {
            "adjacent rotary pairs in the text": lambda: patched(modeling_qwen2, "apply_rotary_pos_emb",
                                                                 lambda _: interleaved_rotary),
            "no rotary in the tower": lambda: patched(tower, "rot_pos_emb",
                                                      lambda angles: lambda grid: 0 * angles(grid)),
            "rows read as columns": lambda: patched(tower, "rot_pos_emb", columns_first),
            "positions row by row, not by merged token": lambda: patched(tower, "rot_pos_emb", rows),
            "no norm on the patches": lambda: patched(tower.patch_embed.patchifier, "norm",
                                                      lambda _: torch.nn.Identity()),
            "no norm before the merger": lambda: patched(tower, "post_trunk_norm", lambda _: torch.nn.Identity()),
            "the gate and up projections swapped": lambda: patched(self.vision.DotsSwiGLUFFN, "forward", swapped),
            "SigLIP's normalization": lambda: patched(images, "image_std", lambda _: [0.5] * 3),
            "a bilinear resize": lambda: patched(images, "resample", lambda _: Image.Resampling.BILINEAR),
        }


class Step3Vl(SmallVlm):
    """Qwen 3 behind StepFun's tower, which sees an image whole and in crops."""

    SPECIALS = {"<|begin|>": "<|im_start|>", "<|end|>": "<|im_end|>", "<|pad|>": "<im_patch>", "[gMASK]": "<im_start>",
                "<|user|>": "<im_end>", "<|observation|>": "<patch_start>"}
    ADDED = ["<patch_end>", "<patch_newline>"]
    GGUF_PRE = "qwen2"
    CODE, CONFIG, MODEL = "step_vl", "StepRoboticsConfig", "Step3VL10BForCausalLM"
    # the config names no size of the MLP, whose published ratio makes a whole number of these
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, SIDE = 48, 3, 2, 280, 14, 728
    # one that is cut by its short side, one by the tower's and too thin to stay as it is, one that is not cut
    IMAGES = [(150, 90), (24, 1100), (700, 560)]

    def vision_config(self):
        return {
            "image_size": self.SIDE, "patch_size": self.PATCH, "width": self.WIDTH, "layers": self.TOWER_LAYERS,
            "heads": self.TOWER_HEADS, "pool_type": "none", "output_dim": None, "use_cls_token": False,
            "ls_init_value": 0.1, "use_ln_post": False, "hidden_act": "quick_gelu",
        }

    def text_config(self):
        ends = [self.token(name) for name in ["<|endoftext|>", "<|im_end|>", "<im_patch>"]]
        return {
            "architectures": ["Qwen3ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
            "bos_token_id": ends[0], "eos_token_id": ends, "head_dim": HEAD_DIM, "hidden_act": "silu",
            "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": FF, "max_position_embeddings": 2048,
            "max_window_layers": LAYERS, "model_type": "qwen3", "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS, "num_key_value_heads": KV_HEADS, "rms_norm_eps": 1e-06, "rope_scaling": None,
            "rope_theta": 1000000, "sliding_window": None, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
            "use_cache": True, "use_sliding_window": False, "vocab_size": VOCAB,
        }

    def config(self):
        return {
            "architectures": ["StepVLForConditionalGeneration"], "model_type": "step_robotics",
            "im_end_token": "<im_end>", "im_patch_token": "<im_patch>", "im_start_token": "<im_start>",
            "image_token_len": 169, "patch_token_len": 81, "image_token_id": self.token("<im_patch>"),
            "understand_projector_stride": 2, "use_im_start_end": "true", "vision_select_layer": -1,
            "projector_bias": False, "vision_config": self.vision_config(), "text_config": self.text_config(),
        }

    def text_weights(self):
        return decoder_weights("model", qk_norm=True) | {"lm_head.weight": rand(VOCAB, HIDDEN, std=0.3)}

    def weights(self):
        width, tower = self.WIDTH, "vision_model"
        t = self.text_weights()
        # an image token in an answer would have no image
        t["lm_head.weight"][self.token("<im_patch>")] = 0
        t |= {f"{tower}.conv1.weight": rand(width, 3, self.PATCH, self.PATCH, std=0.1),
              f"{tower}.positional_embedding": rand((self.SIDE // self.PATCH) ** 2, width, std=0.5),
              "vit_large_projector.weight": rand(self.text_config()["hidden_size"], 4 * width, std=0.2)}
        t |= layer_norm(f"{tower}.ln_pre", width)
        for i, inner in enumerate([width, 2 * width], 1):
            t |= {f"{tower}.vit_downsampler{i}.weight": rand(2 * inner, inner, 3, 3, std=0.1),
                  f"{tower}.vit_downsampler{i}.bias": rand(2 * inner, std=0.1)}
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.transformer.resblocks.{layer}"
            t |= layer_norm(f"{p}.ln_1", width) | layer_norm(f"{p}.ln_2", width)
            t |= {f"{p}.attn.in_proj_weight": rand(3 * width, width, std=0.3),
                  f"{p}.attn.in_proj_bias": rand(3 * width, std=0.1),
                  f"{p}.ls_1.gamma": norm(width), f"{p}.ls_2.gamma": norm(width)}
            t |= linear_weights(f"{p}.attn.out_proj", width, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.c_fc", self.TOWER_FF, width, std=0.2)
            t |= linear_weights(f"{p}.mlp.c_proj", width, self.TOWER_FF, std=2)
            # about where the activation is furthest from the exact GELU
            t[f"{p}.mlp.c_fc.bias"] -= 2
        return t

    def write_processor(self):
        shutil.copy(self.remote / "chat_template.jinja", self.out)
        (self.out / "processor_config.json").write_text(json.dumps(
            {"auto_map": {"AutoProcessor": "processing_step3.Step3VLProcessor"}}) + "\n")
        self.write_tokenizer_config()

    def write_tokenizer_config(self):
        (self.out / "generation_config.json").write_text(json.dumps(
            {"eos_token_id": self.text_config()["eos_token_id"]}) + "\n")
        self.edit_tokenizer_config(add_bos_token=False, bos_token=None, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   tokenizer_class="Qwen2Tokenizer")

    @contextmanager
    def mmproj_source(self):
        # the converter takes the published sizes only
        from conversion import step3

        ours = (2, self.SIDE, self.WIDTH, self.TOWER_LAYERS)
        source = Path(step3.__file__).read_text()
        published_sizes = "(2, 728, 1536, 47)"
        assert published_sizes in source
        exec(compile(source.replace(published_sizes, repr(ours)), step3.__file__, "exec"), vars(step3))
        yield self.out

    def published_model(self, configuration, modeling):
        config = getattr(configuration, self.CONFIG)(**self.read("config.json"))
        config.text_config._attn_implementation = self.ATTENTION
        return getattr(modeling, self.MODEL)(config)

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from safetensors.torch import load_file
        from transformers import PreTrainedTokenizerFast

        package = f"published_{self.CODE}"
        configuration, modeling, self.vision, processing = (
            published(package, self.remote, name)
            for name in [f"configuration_{self.CODE}", f"modeling_{self.CODE}", "vision_encoder", "processing_step3"])
        self.model = self.published_model(configuration, modeling)
        layers = self.text_config()["num_hidden_layers"]
        weights = {}
        for name, weight in load_file(self.out / "model.safetensors").items():
            if name.startswith("model."):
                # Python leaves the MTP layers to the serving engines
                if name.startswith("model.layers.") and int(name.split(".")[2]) >= layers:
                    continue
                name = "language_model." + name.removeprefix("model.")
            weights[name if name.startswith("lm_head") else f"model.{name}"] = weight
        self.model.load_state_dict(weights)
        self.model.to(device, dtype).eval()
        self.image_token = self.model.config.image_token_id
        # Transformers 5 swaps the byte-level splitting of a "LlamaTokenizerFast" for SentencePiece's
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(self.out)
        # the constructor registers with Transformers' processors, which know no such class
        self.processor = processing.Step3VLProcessor(
            self.tokenizer, chat_template=(self.out / "chat_template.jinja").read_text())

    def stops(self):
        return self.text_config()["eos_token_id"]

    def pixels(self, image):
        """The crops, then the whole image."""
        whole, crops, _ = self.processor.patcher(image)
        parts = [self.processor.image_preprocessor(crop, is_patch=True) for crop in crops]
        parts.append(self.processor.image_preprocessor(whole))
        return torch.cat([part["pixel_values"].flatten() for part in parts])

    def inputs(self, turns, images):
        text = self.processor.apply_chat_template(self.messages(turns, images), tokenize=False, add_generation_prompt=True)
        shown = [images[i] for _, indices, _ in turns for i in indices]
        splits = [self.processor.patcher(image) for image in shown]
        runs = [self.processor._get_image_repl_features(1, len(crops), newlines)[0] for _, crops, newlines in splits]
        ids = self.tokenizer([self.processor.replace_placeholder(text, "<im_patch>", runs)], return_tensors="pt")
        inputs = {"input_ids": ids["input_ids"]}
        if shown:
            pixels = lambda parts, crop: torch.cat(
                [self.processor.image_preprocessor(part, is_patch=crop)["pixel_values"] for part in parts])
            inputs |= {"pixel_values": pixels([whole for whole, _, _ in splits], False),
                       "num_patches": [len(crops) for _, crops, _ in splits]}
            crops = [crop for _, crops, _ in splits for crop in crops]
            if crops:
                inputs["patch_pixel_values"] = pixels(crops, True)
        return inputs

    @torch.no_grad()
    def answer(self, inputs, fed=None):
        inputs, tokens, logits = dict(inputs), [], []
        model = self.model.model
        ids = inputs.pop("input_ids")
        embeds = model.get_input_embeddings(ids, model.get_multimodal_embeddings(**inputs))
        for step in range(STEPS):
            hidden = model(inputs_embeds=embeds, use_cache=False).last_hidden_state
            logits.append(self.model.lm_head(hidden[0, -1]).float())
            tokens.append(int(logits[-1].argmax()) if fed is None else fed[step])
            embeds = torch.cat([embeds, model.get_input_embeddings(torch.tensor([[tokens[-1]]]))], 1)
        return tokens, torch.stack(logits)

    def text_module(self):
        from transformers.models.qwen3 import modeling_qwen3

        return modeling_qwen3

    def model_mistakes(self):
        tower, vision = self.model.model.vision_model, self.vision
        rotary, patcher, images = vision.EncoderRope2D, self.processor.patcher, self.processor.image_preprocessor
        halves = lambda x: torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), -1)
        rows_first = lambda run: lambda rope, q, k, grid_hw: run(rope, *(
            t.unflatten(-1, (2, -1)).flip(-2).flatten(-2) for t in (q, k)), grid_hw)
        turned_back = lambda run: lambda rope, q, k, grid_hw: tuple(
            t.unflatten(-1, (2, -1)).flip(-2).flatten(-2) for t in rows_first(run)(rope, q, k, grid_hw))
        whole_first = lambda run: lambda *args, **kwargs: [
            torch.cat([features[-169:], features[:-169]]) for features in run(*args, **kwargs) or []] or None
        return {
            "adjacent rotary pairs in the text": lambda: patched(self.text_module(), "apply_rotary_pos_emb",
                                                                 lambda _: interleaved_rotary),
            "half-split rotary pairs in the tower": lambda: patched(vision, "rotate_half", lambda _: halves),
            "rows read as columns": lambda: patched(rotary, "forward", turned_back),
            "no layer scale": lambda: patched(vision.EncoderLayerScale, "forward", lambda _: lambda _, x: x),
            "GELU in the tower": lambda: patched(vision.EncoderMLP, "forward", lambda _: lambda mlp, x: mlp.c_proj(
                torch.nn.functional.gelu(mlp.c_fc(x)))),
            "no norm before the layers": lambda: patched(tower, "ln_pre", lambda _: torch.nn.Identity()),
            "the position table cut for the crops": lambda: patched(tower, "sample_abs_posemb", lambda _: lambda h, w: (
                tower.positional_embedding.unflatten(0, tower.base_grid)[:h, :w].flatten(0, 1)[None])),
            "the whole image before its crops": lambda: patched(self.model.model, "get_multimodal_embeddings", whole_first),
            "SigLIP's normalization": lambda: patched(images.transform.transforms[1], "std", lambda _: [0.5] * 3),
            "no crops": lambda: patched(patcher, "determine_window_size", lambda _: lambda *_: 0),
        }


class Step3p7(Step3Vl):
    """The same tower before Step-3.5's decoder."""

    SPECIALS = {"<|endoftext|>": "<\uff5cend\u2581of\u2581sentence\uff5c>"} | Step3Vl.SPECIALS
    ADDED = [*Step3Vl.ADDED, "<\uff5cbegin\u2581of\u2581sentence\uff5c>"]
    GGUF_PRE = "deepseek-v3"
    CODE, CONFIG, MODEL = "step3p7", "Step3p7Config", "Step3p7ForConditionalGeneration"

    def vision_config(self):
        return {"model_type": "perception_encoder"} | super().vision_config()

    def text_config(self):
        # every expert is chosen, as one of so many tokens would otherwise lie on the edge between two
        ends = [self.token(name) for name in ["<\uff5cend\u2581of\u2581sentence\uff5c>", "<|im_end|>"]]
        return {k: v for k, v in published_tiny.STEP3P5.items() if k != "auto_map"} | {
            "max_position_embeddings": 2048, "max_seq_len": 2048, "moe_num_experts": 2, "bos_token_id": self.token(
                "<\uff5cbegin\u2581of\u2581sentence\uff5c>"), "eos_token_id": ends}

    def config(self):
        return super().config() | {"architectures": [self.MODEL], "model_type": "step3p7"}

    def stored(self, _name, tensor):
        return tensor

    @contextmanager
    def text_source(self, llama):
        sys.path[:0] = [str(llama), str(llama / "gguf-py")]
        published_tiny.patch_config_loading()
        yield self.out

    def text_weights(self):
        t = published_tiny.step3p5_weights(self.text_config())
        return t | {"lm_head.weight": 3 * t["lm_head.weight"]}

    def write_tokenizer_config(self):
        names = [name for name in self.ADDED + [*self.SPECIALS.values()] if "\uff5c" in name]
        begin, end = sorted(names)
        self.edit_tokenizer_config(add_bos_token=True, bos_token=begin, eos_token="<|im_end|>", pad_token=end,
                                   tokenizer_class="LlamaTokenizerFast")

    def published_model(self, configuration, modeling):
        fields = self.read("config.json")
        fields["text_config"] = published_tiny.step3p5_config(configuration.Step3p7TextConfig, fields["text_config"])
        config = configuration.Step3p7Config(**fields)
        return published_tiny.step3p5_built(lambda: modeling.Step3p7ForConditionalGeneration(config))

    def text_module(self):
        return sys.modules[type(self.model).__module__]


class HunyuanVl(SmallVlm):
    """HunyuanOCR: a dense HunYuan decoder whose heads turn by position, column, row and image."""

    MARKS = ["<\uff5chy_place\u2581holder\u2581no\u2581100\uff5c>", "<\uff5chy_place\u2581holder\u2581no\u2581101\uff5c>"]
    IMAGE = "<\uff5chy_place\u2581holder\u2581no\u2581102\uff5c>"
    BEGIN, END, PAD = "<\uff5chy_begin\u2581of\u2581sentence\uff5c>", "<\uff5chy_Assistant\uff5c>", "<\uff5chy_\u2581pad\u2581\uff5c>"
    SPECIALS = {"<|begin|>": BEGIN, "<|end|>": END, "<|pad|>": PAD, "[gMASK]": MARKS[0], "<|user|>": "<\uff5chy_User\uff5c>",
                "<|endoftext|>": IMAGE, "<|observation|>": MARKS[1]}
    GGUF_PRE = "hunyuan-dense"
    # llama.cpp's converter knows the numbered projector modules, up to 2, only below the layer count
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, SIDE = 32, 2, 3, 48, 16, 256
    # small enough that the slow features turn by an image's number
    THETA, ALPHA, SECTIONS = 10.0, 3.0, [1, 2, 2, 3]
    TEMPLATE = (
        "{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}"
        "{% if messages[0]['content'] is string %}{% set system_message = messages[0]['content'] %}"
        "{% else %}{% set system_message = messages[0]['content']['text'] %}{% endif %}"
        "BEGIN{{ system_message }}<\uff5chy_place\u2581holder\u2581no\u25813\uff5c>"
        "{% else %}{% set loop_messages = messages %}BEGIN{% endif %}"
        "{% for message in loop_messages %}{% if message['role'] == 'user' %}"
        "{% if message['content'] is string %}{{ message['content'] }}{% else %}"
        "{% for content in message['content'] %}"
        "{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}IMAGE"
        "{% elif 'text' in content %}{{ content['text'] }}{% endif %}{% endfor %}{% endif %}<\uff5chy_User\uff5c>"
        "{% elif message['role'] == 'assistant' %}{{ message['content'] }}END{% endif %}{% endfor %}"
    )

    def config(self):
        ids = {name: self.token(token) for name, token in zip(["im_start_id", "im_end_id"], self.MARKS)}
        return {
            "architectures": ["HunYuanVLForConditionalGeneration"], "dtype": "bfloat16", "model_type": "hunyuan_vl",
            "image_token_id": self.token(self.IMAGE), "image_start_token_id": ids["im_start_id"],
            "image_end_token_id": ids["im_end_id"], "tie_word_embeddings": True, "use_qk_norm": True, **ids,
            "text_config": {
                "architectures": ["HunYuanVLForConditionalGeneration"], "attention_bias": False, "attention_dropout": 0.0,
                "bos_token_id": self.token(self.BEGIN), "eod_token_id": self.token(self.END),
                "eos_token_id": self.token(self.END), "head_dim": HEAD_DIM, "hidden_act": "silu", "hidden_size": HIDDEN,
                "initializer_range": 0.02, "intermediate_size": FF, "max_position_embeddings": 1024,
                "model_type": "hunyuan_vl_text", "num_attention_heads": HEADS, "num_hidden_layers": LAYERS,
                "num_key_value_heads": KV_HEADS, "pad_token_id": self.token(self.PAD), "pretraining_tp": 1,
                "rms_norm_eps": 1e-05,
                "rope_parameters": {
                    "alpha": self.ALPHA, "beta_fast": 32, "beta_slow": 1, "factor": 1.0, "mscale": 1.0,
                    "mscale_all_dim": 1.0, "rope_theta": self.THETA, "rope_type": "xdrope", "type": "xdrope",
                    "xdrope_section": self.SECTIONS,
                },
                "sep_token_id": 0, "tie_word_embeddings": True, "use_cache": True, "use_qk_norm": True, "vocab_size": VOCAB,
            },
            "vision_config": {
                "attention_dropout": 0.0, "hidden_act": "gelu", "hidden_size": self.WIDTH, "img_max_token_num": 16384,
                "intermediate_size": self.TOWER_FF, "interpolate_mode": "bilinear", "max_image_size": self.SIDE,
                "max_vit_seq_len": 65536, "min_image_size": 64, "model_type": "hunyuan_vl_vision",
                "num_attention_heads": self.TOWER_HEADS, "num_channels": 3, "num_hidden_layers": self.TOWER_LAYERS,
                "num_key_value_heads": self.TOWER_HEADS, "out_hidden_size": HIDDEN, "patch_size": self.PATCH,
                "rms_norm_eps": 1e-05, "spatial_merge_size": 2, "temporal_patch_size": 1, "text_hidden_size": HIDDEN,
            },
        }

    def weights(self):
        width, projector = self.WIDTH, "vit.perceive"
        t = {name.replace("q_norm", "query_layernorm").replace("k_norm", "key_layernorm"): weight
             for name, weight in decoder_weights("model", qk_norm=True).items()}
        # an image token in an answer would have no image; the last tokens are no text
        t["model.embed_tokens.weight"][self.token(self.IMAGE)] = 0
        t["lm_head.weight"] = t["model.embed_tokens.weight"].clone()
        t |= {"vit.embeddings.patch_embedding.weight": rand(width, 3, self.PATCH, self.PATCH, std=0.1),
              "vit.embeddings.patch_embedding.bias": rand(width, std=0.1),
              "vit.embeddings.position_embedding.weight": rand((self.SIDE // self.PATCH) ** 2 + 1, width, std=0.5)}
        for layer in range(self.TOWER_LAYERS):
            p = f"vit.layers.{layer}"
            t |= layer_norm(f"{p}.input_layernorm", width) | layer_norm(f"{p}.post_attention_layernorm", width)
            for name in "qkvo":
                t |= linear_weights(f"{p}.self_attn.{name}_proj", width, width, std=0.4)
            t |= linear_weights(f"{p}.mlp.dense_h_to_4h", self.TOWER_FF, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.dense_4h_to_h", width, self.TOWER_FF, std=0.3)
        return t | linear_weights(f"{projector}.mlp", HIDDEN, 4 * width, std=0.3) | {
            f"{projector}.proj.0.weight": rand(2 * width, width, 2, 2, std=0.2),
            f"{projector}.proj.0.bias": rand(2 * width, std=0.1),
            f"{projector}.proj.2.weight": rand(4 * width, 2 * width, 1, 1, std=0.2),
            f"{projector}.proj.2.bias": rand(4 * width, std=0.1),
            f"{projector}.before_rms.weight": norm(width), f"{projector}.after_rms.weight": norm(HIDDEN),
            f"{projector}.image_newline": rand(4 * width, std=1),
            f"{projector}.image_begin": rand(HIDDEN, std=1), f"{projector}.image_end": rand(HIDDEN, std=1),
            f"{projector}.image_sep": rand(HIDDEN, std=1),
        }

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps({
            "do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True, "image_mean": CLIP_MEAN,
            "image_processor_type": "HunYuanVLImageProcessor", "image_std": CLIP_STD, "max_pixels": 60000, "merge_size": 2,
            "min_pixels": 16384, "patch_size": self.PATCH, "processor_class": "HunYuanVLProcessor", "resample": 1,
            "rescale_factor": 0.00392156862745098, "size": {"longest_edge": 40000, "shortest_edge": 16384},
            "temporal_patch_size": 1,
        }, indent=1) + "\n")
        image = self.MARKS[0] + self.IMAGE + self.MARKS[1]
        template = self.TEMPLATE.replace("BEGIN", self.BEGIN).replace("END", self.END).replace("IMAGE", image)
        (self.out / "chat_template.jinja").write_text(template)
        ends = [self.token(self.PAD), self.token(self.END)]
        (self.out / "generation_config.json").write_text(json.dumps(
            {"bos_token_id": self.token(self.BEGIN), "eos_token_id": ends, "pad_token_id": self.token(self.PAD)}) + "\n")
        named = {"image_end_token": self.MARKS[1], "image_start_token": self.MARKS[0], "image_token": self.IMAGE}
        self.edit_tokenizer_config(add_bos_token=False, bos_token=self.BEGIN, eos_token=self.END, pad_token=self.PAD,
                                   extra_special_tokens=named, processor_class="HunYuanVLProcessor",
                                   tokenizer_class="PreTrainedTokenizerFast", **named)

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer, HunYuanVLForConditionalGeneration, HunYuanVLProcessor
        from transformers.models.hunyuan_vl.image_processing_pil_hunyuan_vl import HunYuanVLImageProcessorPil

        self.load_model(HunYuanVLForConditionalGeneration, dtype, device, **kwargs)
        rotary = self.model.model.language_model.rotary_emb
        rotary.recomposition_frequencies = partial(self.planes_of_halves, rotary)
        self.image_token = self.model.config.image_token_id
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        settings = self.read("preprocessor_config.json")
        settings = {k: v for k, v in settings.items() if k not in ("image_processor_type", "processor_class")}
        self.processor = HunYuanVLProcessor(HunYuanVLImageProcessorPil(**settings), self.tokenizer,
                                            chat_template=(self.out / "chat_template.jinja").read_text())

    @staticmethod
    def planes_of_halves(rotary, freq):
        """transformers turns the halves of a pair by two planes; llama.cpp, vLLM and the published answers by one."""
        parts = freq.split(rotary.mrope_section, -1)
        return torch.cat([part[plane] for plane, part in enumerate(parts)], -1).repeat(1, 1, 2)

    def pixels(self, image):
        """The patches put together again."""
        built = self.processor.image_processor([image], return_tensors="pt")
        rows, columns = built["image_grid_thw"][0, 1:].tolist()
        patches = built["pixel_values"].reshape(rows, columns, 3, self.PATCH, self.PATCH)
        return patches.permute(2, 0, 3, 1, 4).reshape(3, rows * self.PATCH, columns * self.PATCH)

    @torch.no_grad()
    def answer(self, inputs, fed=None):
        inputs, tokens, logits = dict(inputs), [], []
        inputs.pop("attention_mask", None)
        ids, kinds = inputs.pop("input_ids"), inputs.pop("mm_token_type_ids")
        for step in range(STEPS):
            out = self.model(input_ids=ids, mm_token_type_ids=kinds, use_cache=False, **inputs)
            logits.append(out.logits[0, -1].float())
            tokens.append(int(logits[-1].argmax()) if fed is None else fed[step])
            ids = torch.cat([ids, torch.tensor([[tokens[-1]]])], 1)
            kinds = torch.cat([kinds, torch.zeros_like(kinds[:, :1])], 1)
        return tokens, torch.stack(logits)

    def images_first(self, inputs):
        ids, kinds = (inputs[name][0] for name in ["input_ids", "mm_token_type_ids"])
        grids = inputs.get("image_grid_thw")
        if grids is None:
            return inputs
        # a text token between two images keeps them two
        image = kinds == 1
        runs = torch.split(ids[image], [h // 2 * (w // 2 + 1) + 2 for _, h, w in grids.tolist()])
        text, parts = ids[~image], []
        for i, run in enumerate(runs):
            parts += [run, text[i:i + 1]]
        ids = torch.cat(parts + [text[len(runs):]])
        return inputs | {"input_ids": ids[None], "mm_token_type_ids": (ids == self.image_token).long()[None]}

    def model_mistakes(self):
        from transformers.models.hunyuan_vl import modeling_hunyuan_vl as modeling
        from transformers.models.hunyuan_vl.image_processing_pil_hunyuan_vl import smart_resize

        class Normed(torch.nn.Module):
            def __init__(self, projection, norm):
                super().__init__()
                self.parts = [projection, norm]

            def forward(self, xs):
                projection, norm = self.parts
                return norm(projection(xs).unflatten(-1, (-1, HEAD_DIM))).flatten(-2)

        @contextmanager
        def norms_first():
            kept = []
            for layer in self.model.model.language_model.layers:
                attention = layer.self_attn
                for projection, name in [("q_proj", "query_layernorm"), ("k_proj", "key_layernorm")]:
                    kept.append((attention, projection, getattr(attention, projection)))
                    kept.append((attention, name, getattr(attention, name)))
                    setattr(attention, projection, Normed(kept[-2][2], kept[-1][2]))
                    setattr(attention, name, torch.nn.Identity())
            try:
                yield
            finally:
                for module, name, value in kept:
                    setattr(module, name, value)

        def planes(change):
            def index(run):
                def positions(*args, **kwargs):
                    ids, deltas = run(*args, **kwargs)
                    count = torch.arange(ids.shape[-1]).expand_as(ids[0])
                    return change(ids.clone(), count), deltas
                return positions
            return lambda: patched(self.model.model, "get_rope_index", index)

        def first_image(ids, count):
            ids[3] = torch.where(ids[3] != count, 0, ids[3])
            return ids

        tower = self.model.model.vision_tower
        rotary, merger = self.model.model.language_model.rotary_emb, tower.patch_merger
        images = self.processor.image_processor
        unscaled = 1 / self.THETA ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM)
        lanczos = lambda _: lambda image, size, **kwargs: type(images).__mro__[1].resize(
            images, image=image, size=transformers.image_utils.SizeDict(**dict(zip(
                ["height", "width"], smart_resize(*image.shape[-2:], 32, size.shortest_edge, size.longest_edge)))),
            resample=1)

        def shifted(run):
            def positions(*args):
                table = tower.embeddings.position_embedding
                with patched(table, "weight", lambda weight: torch.nn.Parameter(weight.roll(1, 0))):
                    return run(*args)
            return positions

        return {
            "adjacent rotary pairs in the text": lambda: patched(modeling, "apply_rotary_pos_emb",
                                                                 lambda _: interleaved_rotary),
            "the q and k norms before the rotation": norms_first,
            "a pair's halves by two planes": lambda: patched(
                rotary, "recomposition_frequencies", lambda _: partial(type(rotary).recomposition_frequencies, rotary)),
            "a base without its alpha": lambda: patched(rotary, "inv_freq", lambda _: unscaled),
            "a count for an image's tokens": planes(lambda ids, count: count.expand_as(ids)),
            "rows read as columns": planes(lambda ids, count: ids[[0, 2, 1, 3]]),
            "every image the first": planes(first_image),
            "the class row read as a position": lambda: patched(tower.embeddings, "interpolate_pos_encoding", shifted),
            "no norm before the projector": lambda: patched(merger, "before_rms", lambda _: torch.nn.Identity()),
            "no norm after the projector": lambda: patched(merger, "after_rms", lambda _: torch.nn.Identity()),
            "one mark at both ends of an image": lambda: patched(
                merger, "image_begin", lambda _: torch.nn.Parameter(merger.image_end.clone())),
            "the filter the config names": lambda: patched(images, "resize", lanczos),
            "SigLIP's normalization": lambda: patched(images, "image_std", lambda _: [0.5] * 3),
        }


class Ling3Vl(SmallVlm):
    """Its published code needs a GPU package for KDA, for which `published_tiny_reference` has a stand-in."""

    # replaced in this order
    SPECIALS = {"<|endoftext|>": "<|video_pad|>", "<|begin|>": "<|startoftext|>", "<|end|>": "<|role_end|>",
                "<|pad|>": "<|endoftext|>", "[gMASK]": "<|vision_start|>", "<|user|>": "<|vision_end|>",
                "<|observation|>": "<|image_pad|>"}
    GGUF_PRE = "bailingmoe2"
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, POSITIONS = 32, 2, 3, 48, 16, 144
    MTP = "model.layers.4."
    MTP_STEPS, MTP_RATE, MTP_LEAD = 600, 3e-3, 2.0
    # the last pair of the first lacks a frame
    VIDEOS = [{"size": (120, 90), "frames": 5, "sound": None}, {"size": (260, 180), "frames": 4, "sound": None}]
    # a message with a video names each one's kind, images first
    CHATS = CHATS + [
        [("user", [("video", 0)], LONG)],
        [("user", [0], "What is here?"), ("assistant", [], "Two lines"),
         ("user", [("image", 1), ("video", 1)], "And in this one?")],
    ]
    PROCESSOR = {
        "min_pixels": 4096, "max_pixels": 4194304, "patch_size": PATCH, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": CLIP_MEAN, "image_std": CLIP_STD, "image_token": "<|image_pad|>", "video_token": "<|video_pad|>",
        "use_interleaved_frame_timestamp": True, "image_processor_type": "BailingMM2ImageProcessor",
        "processor_class": "BailingMM2Processor",
    }

    def text_config(self):
        # the VL configs leave out the text code's own switches; the first layers' rotary halves are three planes wide
        text = {k: v for k, v in published_tiny.LING3_FLASH.items() if k not in ("architectures", "auto_map", "model_type")}
        return text | {
            "eos_token_id": self.token("<|role_end|>"), "pad_token_id": self.token("<|endoftext|>"),
            "expert_swiglu_limit_list": [0, 0, 0.5, 0.5, 0.5], "hidden_size": HIDDEN, "layer_group_size": 2,
            "mrope_section": [2, 3, 3], "num_hidden_layers": 4, "num_nextn_predict_layers": 1,
            "share_expert_swiglu_limit_list": [0, 0, 0.75, 0.75, 0.75], "first_k_dense_replace": 1, "vocab_size": VOCAB,
            "use_interleaved_frame_timestamp": True,
        }

    def config(self):
        return {
            "architectures": ["BailingMoeV3VLForConditionalGeneration"], "dtype": "bfloat16",
            "image_token_id": self.token("<|image_pad|>"), "model_type": "bailing_moe_v3_vl", "norm_query_embeds": False,
            "text_config": self.text_config(), "tie_word_embeddings": False,
            "video_end_token_id": VOCAB, "video_start_token_id": VOCAB, "video_token_id": self.token("<|video_pad|>"),
            "vision_config": {
                "deepstack_visual_indexes": [], "depth": self.TOWER_LAYERS, "disable_merger_proj": True,
                "hidden_act": "gelu_pytorch_tanh", "hidden_size": self.WIDTH, "in_channels": 3, "initializer_range": 0.02,
                "intermediate_size": self.TOWER_FF, "model_type": "qwen3_moe_vit",
                "num_heads": self.TOWER_HEADS, "num_position_embeddings": self.POSITIONS,
                "out_hidden_size": 4 * self.WIDTH, "patch_size": self.PATCH, "spatial_merge_size": 2,
                "temporal_patch_size": 2,
            },
            "vision_end_token_id": self.token("<|vision_end|>"), "vision_start_token_id": self.token("<|vision_start|>"),
        }

    def stored(self, name, tensor):
        # the KDA's decays stay in F32
        return tensor if name.endswith(("A_log", "dt_bias", "expert_bias")) else super().stored(name, tensor)

    def weights(self):
        width, tower = self.WIDTH, "model.visual"
        t = published_tiny.ling3_weights(self.text_config() | {"num_nextn_predict_layers": 0})
        t["lm_head.weight"][[self.token("<|image_pad|>"), self.token("<|video_pad|>")]] = 0
        t["lm_head.weight"] *= 3
        # answers that turn on the image: sharp attention, over positions first
        for layer in [1, 3]:
            p = f"model.layers.{layer}.attention"
            t[f"{p}.q_proj.weight"] *= 1.5
            t[f"{p}.kv_a_proj_with_mqa.weight"][-self.text_config()["qk_rope_head_dim"]:] *= 5.6
        t |= {f"{tower}.patch_embed.proj.weight": rand(width, 3, 2, self.PATCH, self.PATCH, std=0.1),
              f"{tower}.patch_embed.proj.bias": rand(width, std=0.1),
              f"{tower}.pos_embed.weight": rand(self.POSITIONS, width, std=0.5)}
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.blocks.{layer}"
            shapes = {"attn.qkv": (3 * width, width), "attn.proj": (width, width),
                      "mlp.linear_fc1": (self.TOWER_FF, width), "mlp.linear_fc2": (width, self.TOWER_FF)}
            for name, shape in shapes.items():
                t |= linear_weights(f"{p}.{name}", *shape, std=0.3)
            t |= layer_norm(f"{p}.norm1", width) | layer_norm(f"{p}.norm2", width)
        t |= layer_norm(f"{tower}.merger.norm", width) \
            | linear_weights("linear_proj.0", HIDDEN, 4 * width, std=0.2) \
            | linear_weights("linear_proj.2", HIDDEN, HIDDEN, std=0.6)
        # drawn last, so that the MTP layer changes no other weight
        with_mtp = published_tiny.ling3_weights(self.text_config())
        return t | {name: value for name, value in with_mtp.items() if name.startswith(self.MTP)}

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps(self.PROCESSOR, indent=1) + "\n")
        shutil.copy(self.remote / "chat_template.jinja", self.out / "chat_template.jinja")
        (self.out / "generation_config.json").write_text(json.dumps(
            {"eos_token_id": [self.token("<|endoftext|>"), self.token("<|role_end|>")]}) + "\n")
        self.edit_tokenizer_config(add_bos_token=False, bos_token="<|startoftext|>", eos_token="<|role_end|>",
                                   pad_token="<|endoftext|>")

    def described(self, turns):
        named = lambda shown: "media" if any(isinstance(item, tuple) for item in shown) else "images"
        return [{"role": role, named(shown): shown, "text": text} for role, shown, text in turns]

    def messages(self, turns, images):
        kind = lambda item: item[0] if isinstance(item, tuple) else "image"
        parts = lambda shown, text: [{"type": kind(item)} for item in shown] + [{"type": "text", "text": text}]
        return [{"role": role, "content": parts(shown, text) if shown else text} for role, shown, text in turns]

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer

        published_tiny.install_flash_linear_attention()
        # it compiles the tower's rotation
        with patched(torch, "compile", lambda _: lambda **_: lambda function: function):
            self.modeling = published("published_ling3_vl", self.remote, "modeling_bailing_moe_v3_vl")
        self.images = published("published_ling3_vl", self.remote, "image_processing_bailingmm2")
        processing = published("published_ling3_vl", self.remote, "processing_bailingmm2")
        self.films = published("published_ling3_vl", self.remote, "bailingmm_utils_video")
        # its rounding is not OpenCV's own
        self.films.cv2.ipp.setUseIPP(False)

        def with_pillow(images, size, resample):
            resized = [Image.fromarray(image.permute(1, 2, 0).numpy()).resize(size[::-1], resample) for image in images]
            return torch.stack([torch.from_numpy(np.array(image)).permute(2, 0, 1) for image in resized])

        self.images.resize_torchvision = with_pillow
        self.load_model(self.modeling.BailingMoeV3VLForConditionalGeneration, dtype, device, **kwargs)
        self.image_token = self.model.config.image_token_id
        settings = {k: v for k, v in self.PROCESSOR.items() if not k.endswith(("_token", "_type", "_class"))}
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        self.image_processor = self.images.BailingMM2ImageProcessor(**settings)
        self.expand = processing.BailingMM2Processor._expand_image_tokens
        self.expand_videos = processing.BailingMM2Processor._expand_video_tokens
        self.processor = types.SimpleNamespace(
            image_token="<|image_pad|>", video_token="<|video_pad|>", vision_start_token="<|vision_start|>",
            vision_end_token="<|vision_end|>", video_start_token="<|video_start|>", video_end_token="<|video_end|>",
            image_processor=self.image_processor)

    def draft_leads(self, answers):
        """For each answer a function of the MTP layer, whose rows lead by this much with the token to draft."""
        layer, runs, seen = self.model.model.layers[-1], [], []
        hook = layer.register_forward_pre_hook(lambda _, args, kwargs: seen.append((args, kwargs)), with_kwargs=True)
        for inputs, tokens, _ in answers:
            ids = torch.cat([inputs["input_ids"], torch.tensor([tokens])], 1)
            tower = {name: value for name, value in inputs.items() if name not in ("input_ids", "attention_mask")}
            with torch.no_grad():
                self.model.model(input_ids=ids, projector=self.model.linear_proj, use_cache=False,
                                 output_mtp_hidden_states=True, **tower)
            # row p reads token p + 1 and drafts the one after it
            rows = torch.arange(len(ids[0]) - len(tokens) - 1, len(ids[0]) - 2)
            runs.append((*seen[-1], rows, ids[0, rows + 2, None]))

        hook.remove()

        def lead(args, kwargs, rows, wanted):
            logits = self.model.lm_head(layer(*args, **kwargs)[0][0, rows])
            return logits.gather(-1, wanted)[:, 0] - logits.scatter(-1, wanted, -torch.inf).max(-1).values

        return [partial(lead, *run) for run in runs]

    def fit_drafts(self, answers):
        layer = self.model.model.layers[-1]
        self.model.requires_grad_(False)
        right = self.draft_leads(answers)
        # the chats with an image
        shown = [answer for answer in answers if "pixel_values" in answer[0]]
        with self.model_mistakes()["every token a position of its own"]():
            by_index = self.draft_leads(shown)
        layer.requires_grad_(True)
        optimizer = torch.optim.Adam(layer.parameters(), self.MTP_RATE)
        for _ in range(self.MTP_STEPS):
            loss = sum(torch.relu(2 * self.MTP_LEAD - lead()).sum() for lead in right)
            loss = loss + sum(torch.relu(2 * self.MTP_LEAD + lead()[0]) for lead in by_index)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        tensors = load_file(self.out / "model.safetensors")
        with torch.no_grad():
            for name, value in layer.named_parameters():
                stored = tensors[self.MTP + name]
                tensors[self.MTP + name] = value.detach().to(stored.dtype).contiguous()
                value.copy_(tensors[self.MTP + name])
            least = min(lead().min().item() for lead in right)
            most = max(lead()[0].item() for lead in by_index)
        save_file(tensors, self.out / "model.safetensors", metadata={"format": "pt"})
        print(f"MTP drafts lead by {least:.3g} at least; by the tokens' indices the first ones trail by {-most:.3g}")
        assert least > self.MTP_LEAD and most < -self.MTP_LEAD

    def pixels(self, image):
        return self.image_processor(images=[image], return_tensors="pt")["pixel_values"]

    def film(self, video):
        """The published resize, padding and times of a video read whole."""
        frames = torch.from_numpy(footage(video["size"], video["frames"]))
        with patched(self.films, "load_video", lambda _: lambda path, sampler: (frames, self.films.FPS)):
            return self.films.v1_fetch_video({"video": "footage.mp4"}, return_video_timestamp=True)

    def inputs(self, turns, images):
        text = self.tokenizer.apply_chat_template(self.messages(turns, images), tokenize=False, add_generation_prompt=True)
        media = [item if isinstance(item, tuple) else ("image", item) for _, shown, _ in turns for item in shown]
        shown = [images[i] for kind, i in media if kind == "image"]
        films = [self.film(self.VIDEOS[i]) for kind, i in media if kind == "video"]
        seen = dict(self.image_processor(images=shown, return_tensors="pt")) if shown else {}
        if shown:
            text, = self.expand(self.processor, [text], seen["image_grid_thw"])
        if films:
            filmed = self.image_processor(images=None, videos=[frames for frames, _ in films], do_resize=False,
                                          videos_timestamps_seconds=[times for _, times in films], return_tensors="pt")
            text, = self.expand_videos(self.processor, [text], filmed)
            seen |= dict(filmed)
        return {"input_ids": self.tokenizer(text, return_tensors="pt")["input_ids"], **seen}

    def model_mistakes(self):
        kinds = self.modeling
        rotary, model = kinds.BailingMoeV3VLRotaryEmbedding, kinds.BailingMoeV3VLModel
        frames_first = lambda _: lambda _self, cos, sin, section: tuple(
            torch.cat([part[i % 3] for i, part in enumerate(table.split(section * 2, -1))], -1) for table in (cos, sin))
        shifted = lambda index: lambda model, ids, **grids: (
            index(model, ids, **grids)[0].clamp(min=index(model, ids, **grids)[0][:1]), index(model, ids, **grids)[1])
        text_only = lambda index: lambda model, ids, **grids: (
            torch.arange(ids.shape[1]).expand(3, 1, -1), torch.zeros(1, 1, dtype=torch.long))
        columns_first = lambda forward: lambda tower, grid: tuple(
            table.unflatten(-1, (2, -1)).flip(-2).flatten(-2) for table in forward(tower, grid))
        filmed = lambda change: lambda: patched(self, "film", lambda film: lambda video: change(*film(video)))
        return {
            "every token a position of its own": lambda: patched(model, "get_rope_index", text_only),
            "rows and columns counted from the frame on": lambda: patched(model, "get_rope_index", shifted),
            "the planes in sections": lambda: patched(rotary, "apply_video_rope", frames_first),
            "rows read as columns in the tower": lambda: patched(kinds.BailingMoeV3VLVisionModel, "rot_pos_emb",
                                                                 columns_first),
            "no norm before the projections": lambda: patched(self.model.model.visual.merger, "norm",
                                                              lambda _: torch.nn.Identity()),
            "SigLIP's normalization": lambda: patched(self.image_processor, "image_mean", lambda _: [0.5] * 3),
            "a bilinear resize": lambda: patched(self.image_processor, "resample", lambda _: Image.Resampling.BILINEAR),
            "frames backwards": filmed(lambda frames, times: (frames.flip(0), times)),
            "a pair's last time": filmed(lambda frames, times: (frames, np.repeat(times[1::2], 2))),
        }


def with_pillow(_, image, size, resample, **__):
    whole = image.flatten(0, -4)
    shape = (size.width, size.height)
    resized = [Image.fromarray(one.permute(1, 2, 0).byte().numpy()).resize(shape, resample) for one in whole]
    return torch.stack([torch.from_numpy(np.array(one)).permute(2, 0, 1) for one in resized]).unflatten(
        0, image.shape[:-3])


class Lfm3Vl(SmallVlm):
    # replaced in this order
    SPECIALS = {"<|begin|>": "<|startoftext|>", "<|end|>": "<|im_end|>", "[gMASK]": "<|im_start|>",
                "<|user|>": "<|vision_start|>", "<|endoftext|>": "<|vision_end|>", "<|observation|>": "<|image|>"}
    ADDED = ["<|video|>"]
    PAD, ENDS = "<|pad|>", ["<|im_end|>"]
    GGUF_PRE = "lfm2"
    WIDTH, TOWER_HEADS, TOWER_KV_HEADS, TOWER_FF, PATCH = 32, 2, 1, 48, 16
    TOWER_LAYERS = ["conv", "full_attention", "conv", "full_attention"]
    # the last pair of the first lacks a frame
    VIDEOS = [{"size": (120, 90), "frames": 5, "sound": None}, {"size": (260, 180), "frames": 4, "sound": None}]
    # a message with a video names each one's kind, images first
    CHATS = CHATS + [
        [("user", [("video", 0)], LONG)],
        [("user", [0], "What is here?"), ("assistant", [], "Two lines"),
         ("user", [("image", 1), ("video", 1)], "And in this one?")],
    ]
    PACKAGE = "published_lfm3_vl"
    PIXELS_OF = {
        "do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True, "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3, "merge_size": 2, "patch_size": PATCH, "resample": 3, "rescale_factor": 1 / 255,
        "temporal_patch_size": 2,
    }
    PROCESSOR = {
        "image_processor": PIXELS_OF | {
            "image_processor_type": "Lfm3VlImageProcessor", "size": {"longest_edge": 16777216, "shortest_edge": 65536}},
        "processor_class": "Lfm3VlProcessor",
        "video_processor": PIXELS_OF | {
            "cap_pixels_per_frame": False, "do_sample_frames": True, "fps": 2.0, "max_frames": 768,
            "max_video_tokens": 768, "min_frames": 4, "return_metadata": False,
            "size": {"longest_edge": 25165824, "shortest_edge": 4096}, "video_processor_type": "Lfm3VlVideoProcessor"},
    }

    def text_config(self):
        text = {k: v for k, v in published_tiny.LFM3.items() if k not in ("architectures", "auto_map")}
        return text | {"hidden_size": HIDDEN, "bos_token_id": self.token("<|startoftext|>"),
                       "eos_token_id": self.token("<|im_end|>"), "pad_token_id": self.token(self.PAD)}

    def config(self):
        ends = {name: self.text_config()[name] for name in ("bos_token_id", "eos_token_id", "pad_token_id")}
        return ends | {
            "architectures": ["Lfm3VlForConditionalGeneration"], "downsample_factor": 2, "dtype": "bfloat16",
            "image_token_id": self.token("<|image|>"), "model_type": "lfm3_vl", "projector_bias": True,
            "projector_hidden_act": "gelu", "projector_hidden_size": 80, "projector_layer_norm_eps": 1e-06,
            "text_config": self.text_config(), "tie_word_embeddings": True, "video_token_id": self.token("<|video|>"),
            "vision_config": {
                "conv_kernel_size": 3, "dtype": "bfloat16", "hidden_size": self.WIDTH, "in_channels": 3,
                "initializer_range": 0.02, "intermediate_size": self.TOWER_FF, "layer_types": self.TOWER_LAYERS,
                "model_type": "lfm3_vl_vision", "norm_eps": 1e-05, "num_attention_heads": self.TOWER_HEADS,
                "num_hidden_layers": len(self.TOWER_LAYERS), "num_key_value_heads": self.TOWER_KV_HEADS,
                "patch_size": self.PATCH, "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "axial"},
                "spatial_merge_size": 2, "temporal_patch_size": 2,
            },
            "vision_end_token_id": self.token("<|vision_end|>"), "vision_start_token_id": self.token("<|vision_start|>"),
        }

    def weights(self):
        c, width, ff, tower = self.config(), self.WIDTH, self.TOWER_FF, "model.vision_tower"
        head = width // self.TOWER_HEADS
        t = {name.replace("model.", "model.language_model.", 1): value
             for name, value in published_tiny.lfm3_weights(c["text_config"]).items()}
        # the head is tied to it: no answer holds a placeholder
        t["model.language_model.embed_tokens.weight"][[c["image_token_id"], c["video_token_id"]]] = 0
        t |= {f"{tower}.patchifier.weight": rand(width, 6 * self.PATCH**2, std=0.05),
              f"{tower}.embedding_norm.weight": norm(width)}
        for layer, kind in enumerate(self.TOWER_LAYERS):
            p = f"{tower}.layers.{layer}"
            t |= {f"{p}.operator_norm.weight": norm(width), f"{p}.ffn_norm.weight": norm(width),
                  f"{p}.feed_forward.w1.weight": rand(ff, width, std=0.3),
                  f"{p}.feed_forward.w2.weight": rand(width, ff, std=0.3),
                  f"{p}.feed_forward.w3.weight": rand(ff, width, std=0.3)}
            if kind == "conv":
                t |= {f"{p}.conv.in_proj.weight": rand(3 * width, width, std=0.3),
                      f"{p}.conv.spatial_conv.weight": rand(width, 1, 3, 3, std=0.5),
                      f"{p}.conv.out_proj.weight": rand(width, width, std=0.3)}
                continue
            kv = head * self.TOWER_KV_HEADS
            shapes = {"q_proj": (width, width), "k_proj": (kv, width), "v_proj": (kv, width), "out_proj": (width, width)}
            t |= {f"{p}.self_attn.{name}.weight": rand(*shape, std=0.4) for name, shape in shapes.items()}
            t |= {f"{p}.self_attn.{name}_layernorm.weight": 1.5 * norm(head) for name in "qk"}
        projector = "model.multi_modal_projector"
        return t | layer_norm(f"{projector}.layer_norm", width) \
            | linear_weights(f"{projector}.linear_1", c["projector_hidden_size"], 4 * width, std=0.2) \
            | linear_weights(f"{projector}.linear_2", c["text_config"]["hidden_size"], c["projector_hidden_size"], std=0.3)

    def write_processor(self):
        (self.out / "processor_config.json").write_text(json.dumps(self.PROCESSOR, indent=1) + "\n")
        shutil.copy(self.remote / "chat_template.jinja", self.out / "chat_template.jinja")
        (self.out / "generation_config.json").write_text(json.dumps({"eos_token_id": [self.token(end) for end in self.ENDS]}) + "\n")
        self.edit_tokenizer_config(add_bos_token=False, bos_token="<|startoftext|>", eos_token="<|im_end|>",
                                   pad_token=self.PAD)

    def described(self, turns):
        named = lambda shown: "media" if any(isinstance(item, tuple) for item in shown) else "images"
        return [{"role": role, named(shown): shown, "text": text} for role, shown, text in turns]

    def messages(self, turns, images):
        kind = lambda item: item[0] if isinstance(item, tuple) else "image"
        parts = lambda shown, text: [{"type": kind(item)} for item in shown] + [{"type": "text", "text": text}]
        return [{"role": role, "content": parts(shown, text) if shown else text} for role, shown, text in turns]

    def pixels(self, image):
        return self.processor.image_processor([image], return_tensors="pt")["pixel_values"]

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer

        self.modeling, images, films, processing = (
            published(self.PACKAGE, self.remote, module)
            for module in ("modeling_lfm3_vl", "image_processing_lfm3_vl", "video_processing_lfm3_vl", "processing_lfm3_vl"))
        config = published(self.PACKAGE, self.remote, "configuration_lfm3_vl").Lfm3VlConfig.from_pretrained(self.out)

        transformers.image_processing_backends.TorchvisionBackend.resize = with_pillow
        self.load_model(self.modeling.Lfm3VlForConditionalGeneration, dtype, device, config=config, **kwargs)
        self.towers, self.image_token = self.modeling, config.image_token_id
        settings = lambda section: {k: v for k, v in self.PROCESSOR[section].items() if not k.endswith("_type")}
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        self.processor = processing.Lfm3VlProcessor(
            images.Lfm3VlImageProcessor(**settings("image_processor")), self.tokenizer,
            films.Lfm3VlVideoProcessor(**settings("video_processor")),
            chat_template=(self.out / "chat_template.jinja").read_text())

    def film(self, i):
        """A video's frames, all of them kept, and what says when they were."""
        video = self.VIDEOS[i]
        frames = footage(video["size"], video["frames"]).transpose(0, 3, 1, 2)
        return frames, {"total_num_frames": len(frames), "fps": 2.0, "frames_indices": list(range(len(frames)))}

    def inputs(self, turns, images):
        text = self.processor.apply_chat_template(self.messages(turns, images), tokenize=False, add_generation_prompt=True)
        media = [item if isinstance(item, tuple) else ("image", item) for _, shown, _ in turns for item in shown]
        shown = [images[i] for kind, i in media if kind == "image"]
        films = [self.film(i) for kind, i in media if kind == "video"]
        filmed = {"videos": [frames for frames, _ in films], "video_metadata": [about for _, about in films],
                  "do_sample_frames": False} if films else {}
        seen = dict(self.processor(text=[text], images=shown or None, return_tensors="pt", **filmed))
        return {name: value for name, value in seen.items() if torch.is_tensor(value)}

    def model_mistakes(self):
        kinds, tower, images = self.towers, self.model.model.vision_tower, self.processor.image_processor
        columns_first = lambda forward: lambda rotary, x, places: forward(rotary, x, places.flip(-1))
        by_cells = lambda forward: lambda conv, x, frames: forward(
            conv, x, [[height * width // 2, 2] for height, width in frames])
        filmed = lambda change: lambda: patched(self, "film", lambda film: lambda video: change(*film(video)))
        return {
            "rows read as columns in the tower": lambda: patched(kinds.Lfm3VlVisionRotaryEmbedding, "forward",
                                                                 columns_first),
            "convolutions over the cells in a row": lambda: patched(kinds.Lfm3VlVisionConv2d, "forward", by_cells),
            "a gate for the values": lambda: patched(
                kinds.Lfm3VlVisionConv2d, "forward", lambda forward: lambda conv, x, frames: forward(
                    types.SimpleNamespace(spatial_merge_size=2, spatial_conv=conv.spatial_conv, out_proj=conv.out_proj,
                                          in_proj=lambda x: conv.in_proj(x).roll(x.shape[-1], -1)), x, frames)),
            "no norm before the merger": lambda: patched(self.model.model.multi_modal_projector, "layer_norm",
                                                         lambda _: torch.nn.Identity()),
            "no norm after the patches": lambda: patched(tower, "embedding_norm", lambda _: torch.nn.Identity()),
            "CLIP's normalization": lambda: patched(images, "image_mean", lambda _: CLIP_MEAN),
            "a bilinear resize": lambda: patched(images, "resample", lambda _: Image.Resampling.BILINEAR),
            "frames backwards": filmed(lambda frames, about: (frames[::-1].copy(), about)),
            "a video at half its rate": filmed(lambda frames, about: (frames, about | {"fps": 1.0})),
        }


class Lfm3Omni(Lfm3Vl):
    """Its projectors, and the part that spells speech, which no answer in text reads."""

    SPECIALS = Lfm3Vl.SPECIALS | {"<|pad|>": "<|text_end|>"}
    ADDED = ["<|video|>", "<|audio|>", "<|audio_out|>", "<|audio_start|>", "<|mixed_start|>"]
    PAD, ENDS = "<|im_end|>", ["<|im_end|>", "<|text_end|>"]
    UNSPEAKABLE = ["<|image|>", "<|video|>", "<|audio|>", "<|audio_out|>", "<|audio_start|>", "<|mixed_start|>"]
    # one shorter than a window, and one an uneven number of frames long
    CLIPS = [(300, 0), (11200, 1), (35410, 2)]
    HISS = 0.02
    # its clips are only its own: a video is seen without its sound
    CHATS = Lfm3Vl.CHATS + [
        [("user", [("audio", 0)], "What is said?")],
        [("user", [("audio", 2)], "Say it again."), ("assistant", [], "Two lines"),
         ("user", [("image", 1), ("audio", 1)], "And in this one?")],
    ]
    PACKAGE, KIND = "published_lfm3_omni", "Omni"
    MELS, CHANNELS, HEARD, HEARD_FF, HEARD_WINDOW = 128, 4, 32, 64, 5
    HEARD_LAYERS = ["conv", "full_attention", "conv", "full_attention"]
    CODEBOOKS, LEVELS, DEPTH, DEPTH_FF = 12, [4, 4], 32, 48
    HEARS = {
        "encoder_stride": 8, "feature_size": MELS, "hop_length": 160, "log_floor": -12.0, "n_fft": 400,
        "normalization_divisor": 4.0, "normalization_offset": 4.0, "padding_side": "right", "padding_value": 0.0,
        "return_attention_mask": True, "sampling_rate": 16000, "win_length": 400,
    }
    PROCESSOR = Lfm3Vl.PROCESSOR | {
        "video_processor": Lfm3Vl.PROCESSOR["video_processor"] | {"max_frames": 384},
        "feature_extractor": HEARS | {"feature_extractor_type": "Lfm3OmniFeatureExtractor"},
        "processor_class": "Lfm3OmniProcessor",
    }

    def config(self):
        encoder = {
            "architectures": None, "block_auto_adjust_ff_dim": True, "block_ffn_dim_multiplier": 1.0, "block_multiple_of": 8,
            "bos_token_id": 1, "conv_L_cache": 3, "conv_bias": False,
            "eos_token_id": None, "hidden_size": self.HEARD, "intermediate_size": self.HEARD_FF * 3 // 2,
            "layer_types": self.HEARD_LAYERS, "max_position_embeddings": 512, "model_type": "lfm2", "norm_eps": 1e-05,
            "num_attention_heads": 2, "num_hidden_layers": len(self.HEARD_LAYERS), "num_key_value_heads": 1,
            "pad_token_id": 0, "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
            "tie_word_embeddings": True, "vocab_size": 2,
        }
        depth = {
            "bos_token_id": None, "conv_L_cache": 7, "conv_bias": False, "eos_token_id": None, "head_dim": 8,
            "hidden_size": self.DEPTH, "intermediate_size": self.DEPTH_FF, "layer_types": ["full_attention"] * 2,
            "max_position_embeddings": self.CODEBOOKS, "model_type": "lfm3", "norm_eps": 1e-05,
            "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2, "pad_token_id": None,
            "rope_parameters": {"full_attention": {
                "partial_rotary_factor": 1.0, "rope_theta": 1000000.0, "rope_type": "default"}},
            "sliding_window": 256, "tie_word_embeddings": True, "use_cache": False, "use_sandwich_norm": False,
            "vocab_size": 1,
        }
        codes = int(np.prod(self.LEVELS))
        return super().config() | {
            "architectures": ["Lfm3OmniForConditionalGeneration"], "model_type": "lfm3_omni",
            "audio_encoder_config": {
                "conv_channels": self.CHANNELS, "hidden_size": self.HEARD, "model_type": "lfm3_omni_encoder",
                "num_mel_bins": self.MELS, "sliding_window": self.HEARD_WINDOW, "text_config": encoder},
            "audio_eos_code": codes, "audio_out_token_id": self.token("<|audio_out|>"),
            "audio_start_token_id": self.token("<|audio_start|>"), "audio_token_id": self.token("<|audio|>"),
            "codebook_size": codes + 1, "depth_config": depth, "interleaved_n_audio": 12, "interleaved_n_text": 6,
            "maskgit_schedule": [4, 4, 4], "mixed_start_token_id": self.token("<|mixed_start|>"),
            "num_codebooks": self.CODEBOOKS, "text_end_token_id": self.token("<|text_end|>"),
        }

    def weights(self):
        return super().weights() | self.audio_weights(self.config())

    def audio_weights(self, c):
        heard, spoken, tower = c["audio_encoder_config"], c["depth_config"], "model.audio_encoder"
        channels, width, ff, hidden = self.CHANNELS, self.HEARD, self.HEARD_FF, c["text_config"]["hidden_size"]
        convs = {"conv_in": (channels, 1, 3, 3), "conv_mid": (channels, 1, 3, 3), "conv_end": (channels, 1, 3, 3),
                 "lin_mid": (channels, channels, 1, 1), "lin_end": (channels, channels, 1, 1),
                 "lin_out": (width, channels * self.MELS // 8, 1)}
        # uneven, or the projector's own norm would undo it
        t = {f"{tower}.lfm.embedding_norm.weight": torch.exp(rand(width, std=0.8).float())}
        for name, shape in convs.items():
            t |= {f"{tower}.downsample.{name}.weight": rand(*shape, std=0.4),
                  f"{tower}.downsample.{name}.bias": rand(shape[0], std=0.1)}
        head, kv = width // 2, width // 2
        for i, kind in enumerate(heard["text_config"]["layer_types"]):
            p = f"{tower}.lfm.layers.{i}"
            t |= {f"{p}.operator_norm.weight": norm(width), f"{p}.ffn_norm.weight": norm(width),
                  f"{p}.feed_forward.w1.weight": rand(ff, width, std=0.3),
                  f"{p}.feed_forward.w2.weight": rand(width, ff, std=0.3),
                  f"{p}.feed_forward.w3.weight": rand(ff, width, std=0.3)}
            if kind == "conv":
                t |= {f"{p}.conv.conv.weight": rand(width, 1, 3, std=1.0),
                      f"{p}.conv.in_proj.weight": rand(3 * width, width, std=0.3),
                      f"{p}.conv.out_proj.weight": rand(width, width, std=0.3)}
                continue
            shapes = {"q_proj": (width, width), "k_proj": (kv, width), "v_proj": (kv, width), "out_proj": (width, width)}
            t |= {f"{p}.self_attn.{name}.weight": rand(*shape, std=0.8) for name, shape in shapes.items()}
            t |= {f"{p}.self_attn.{name}_layernorm.weight": 1.5 * norm(head) for name in "qk"}
        t |= layer_norm("model.audio_projector.layer_norm", width) \
            | linear_weights("model.audio_projector.linear_1", hidden, width, std=0.8) \
            | linear_weights("model.audio_projector.linear_2", hidden, hidden, std=0.8)
        decoder, dim, rows = "model.depth_decoder", self.DEPTH, c["codebook_size"]
        t |= linear_weights(f"{decoder}.depth_linear", self.CODEBOOKS * dim, hidden, std=0.08)
        t |= {f"{decoder}.mask_embedding": rand(dim),
              "model.codebook_embedding.weight": rand(self.CODEBOOKS * rows, hidden, std=0.3)}
        for i in range(self.CODEBOOKS):
            p = f"{decoder}.depth_embeddings.{i}"
            # large, so that the codes a frame already has weigh on the rest
            t |= {f"{p}.embedding.weight": rand(rows, dim, std=1.0), f"{p}.embedding_norm.weight": norm(dim)}
        stack = published_tiny.lfm3_weights(spoken)
        t |= {f"{decoder}.{name}": value for name, value in stack.items() if "embed_tokens" not in name}
        return t

    def modules(self):
        names = {"Omni": ("modeling_lfm3_omni", "configuration_lfm3_omni", "feature_extraction_lfm3_omni",
                          "processing_lfm3_omni"),
                 "Audio": ("modeling_lfm3_audio", "configuration_lfm3_audio", "feature_extraction_lfm3_audio",
                           "processing_lfm3_audio")}[self.KIND]
        return [published(self.PACKAGE, self.remote, module) for module in names]

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer

        self.modeling, configuration, features, processing = self.modules()
        config = getattr(configuration, f"Lfm3{self.KIND}Config").from_pretrained(self.out)
        self.load_model(getattr(self.modeling, f"Lfm3{self.KIND}ForConditionalGeneration"), dtype, device,
                        config=config, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        extractor = getattr(features, f"Lfm3{self.KIND}FeatureExtractor")(**self.HEARS)
        template = (self.out / "chat_template.jinja").read_text()
        self.image_token = getattr(config, "image_token_id", None)
        # what `generate` keeps from a reply asked for in text
        never = [token for token in range(len(self.tokenizer))
                 if self.tokenizer.convert_ids_to_tokens(token) in self.UNSPEAKABLE]
        assert len(never) == len(self.UNSPEAKABLE), never

        def kept_from(_module, _inputs, logits):
            logits[..., never] = SUPPRESSED
            return logits

        self.keeping = self.model.lm_head.register_forward_hook(kept_from)
        kind = getattr(processing, f"Lfm3{self.KIND}Processor")
        self.processor = kind(**self.sees(), feature_extractor=extractor, tokenizer=self.tokenizer,
                              chat_template=template)

    @torch.no_grad()
    def generate(self, inputs, steps, top):
        # the published `generate` gives no logits
        inputs, answer = {name: value.to(self.device) for name, value in inputs.items()}, []
        length, cache = inputs["input_ids"].shape[1], None
        while True:
            out = self.model(**inputs, past_key_values=cache, use_cache=True)
            values = out.logits[0, -1].float().log_softmax(-1).topk(top)
            token, cache = values.indices[0].item(), out.past_key_values
            answer.append((token, list(zip(values.indices.tolist(), values.values.tolist()))))
            if token in self.stops() or len(answer) == steps:
                return answer
            seen = length + len(answer)
            inputs = {"input_ids": torch.tensor([[token]], device=self.device),
                      "attention_mask": torch.ones((1, seen), dtype=torch.long, device=self.device),
                      "position_ids": torch.tensor([[seen - 1]], device=self.device)}

    def clip(self, i):
        return sound(*self.CLIPS[i], self.SAMPLE_RATE, self.HISS)

    def sees(self):
        self.towers, images, films = (
            published(self.PACKAGE, self.remote, module)
            for module in ("modeling_lfm3_vl", "image_processing_lfm3_vl", "video_processing_lfm3_vl"))
        settings = lambda section: {k: v for k, v in self.PROCESSOR[section].items() if not k.endswith("_type")}
        transformers.image_processing_backends.TorchvisionBackend.resize = with_pillow
        return {"image_processor": images.Lfm3VlImageProcessor(**settings("image_processor")),
                "video_processor": films.Lfm3VlVideoProcessor(**settings("video_processor"))}

    def inputs(self, turns, images):
        text = self.processor.apply_chat_template(self.messages(turns, images), tokenize=False, add_generation_prompt=True)
        media = [item if isinstance(item, tuple) else ("image", item) for _, shown, _ in turns for item in shown]
        of = lambda wanted: [i for kind, i in media if kind == wanted]
        films = [self.film(i) for i in of("video")]
        given = {"images": [images[i] for i in of("image")],
                 "audio": [self.clip(i) for i in of("audio")],
                 "videos": [frames for frames, _ in films]}
        given = {name: value for name, value in given.items() if value}
        if films:
            given |= {"video_metadata": [about for _, about in films], "do_sample_frames": False}
        seen = dict(self.processor(text=[text], return_tensors="pt", **given))
        return {name: value for name, value in seen.items() if torch.is_tensor(value)}

    def heard_mistakes(self):
        encoder, extractor = self.model.model.audio_encoder, self.processor.feature_extractor
        return {
            "attention over the whole clip": lambda: patched(encoder.config, "sliding_window", lambda _: 1 << 20),
            "no norm before the audio projector": lambda: patched(
                self.model.model.audio_projector, "layer_norm", lambda _: torch.nn.Identity()),
            "no norm after the audio encoder": lambda: patched(
                encoder.lfm, "embedding_norm", lambda _: torch.nn.Identity()),
            "a floor of -8": lambda: patched(extractor, "log_floor", lambda _: -2.0),
        }

    def mistakes(self):
        # LFM3-VL's fixture has those of the images
        return self.heard_mistakes()


class Lfm3Audio(Lfm3Omni):
    """LFM3-Omni's parts without eyes, under names of their own."""

    CLIPS = [(300, 0), (11200, 1), (35410, 2)]
    CHATS = [
        [("user", [], "Hello there")],
        [("user", [("audio", 0)], "What is said?")],
        [("user", [("audio", 1), ("audio", 2)], LONG)],
        [("user", [("audio", 2)], "Say it again."), ("assistant", [], "Two lines"),
         ("user", [("audio", 1)], "And in this one?")],
    ]
    VIDEOS, PIXELS = [], False
    PACKAGE, KIND = "published_lfm3_audio", "Audio"
    PROCESSOR = {"feature_extractor": Lfm3Omni.HEARS | {"feature_extractor_type": "Lfm3AudioFeatureExtractor"},
                 "processor_class": "Lfm3AudioProcessor"}
    NAMES = {
        "model.language_model.": "lfm.model.", "model.audio_encoder.downsample.": "encoder.downsample.",
        "model.audio_encoder.lfm.": "encoder.lfm.lfm.", "model.audio_projector.layer_norm.": "mlp.model.0.",
        "model.audio_projector.linear_1.": "mlp.model.1.", "model.audio_projector.linear_2.": "mlp.model.3.",
        "model.codebook_embedding.": "codebook_embedding.", "model.depth_decoder.model.": "depthformer.model.",
        "model.depth_decoder.": "",
    }

    def config(self):
        c = Lfm3Omni(self.out).config()
        heard = c["audio_encoder_config"]
        return {
            "architectures": ["Lfm3AudioForConditionalGeneration"], "model_type": "lfm3_audio", "format_version": 1,
            "codebooks": self.CODEBOOKS, "audio_vocab_size": c["codebook_size"], "maskgit_steps": 3,
            "interleaved_n_text": 6, "interleaved_n_audio": 12,
            "lfm": c["text_config"] | {"architectures": ["Lfm3ForCausalLM"]}, "depthformer": c["depth_config"],
            "encoder": {"dim_in": self.MELS, "dim_conv": self.CHANNELS, "dim_out": self.HEARD,
                        "sliding_window": self.HEARD_WINDOW, "lfm": heard["text_config"]},
            "preprocessor": {"feature_type": "log_mel", "sample_rate": 16000, "n_mels": self.MELS, "n_fft": 400,
                             "win_length": 400, "hop_length": 160, "logmel_floor": -12.0},
        } | {name: c[name] for name in ("audio_token_id", "audio_out_token_id", "audio_start_token_id",
                                        "text_end_token_id", "mixed_start_token_id")}

    def weights(self):
        kept = {name: value for name, value in Lfm3Omni(self.out).weights().items()
                if "vision_tower" not in name and "multi_modal_projector" not in name}

        def renamed(name):
            old = next(old for old in self.NAMES if name.startswith(old))
            return self.NAMES[old] + name[len(old):]

        t = {renamed(name): value for name, value in kept.items()}
        # the heads are tied to the tables, and stored all the same
        heads = {name.replace(".embedding.", ".to_logits."): value.clone() for name, value in t.items()
                 if name.startswith("depth_embeddings.") and name.endswith(".embedding.weight")}
        return t | heads

    def sees(self):
        return {}


class KimiK3(SmallVlm):
    """Its published code needs a GPU package for KDA, for which `published_tiny_reference` has a stand-in, and encodes
    chats without a template."""

    # replaced in this order
    SPECIALS = {"<|begin|>": "[BOS]", "<|end|>": "<|end_of_msg|>", "<|pad|>": "[PAD]", "[gMASK]": "<|open|>",
                "<|user|>": "<|close|>", "<|endoftext|>": "<|sep|>", "<|observation|>": "<|media_pad|>"}
    ADDED = ["<|media_begin|>", "<|media_content|>", "<|media_end|>"]
    GGUF_PRE = "kimi-k2"
    # the middle one is past the 512 patches a side may have, the only published limit a small test can reach
    IMAGES = [(150, 90), (7200, 26), (70, 300)]
    PIXELS = False
    WIDTH, QKV_WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, POSITIONS = 32, 48, 3, 3, 64, 14, 6
    # 128 wide heads as published are beyond a tiny file; the CUDA kernels take 64 too
    KDA_HEADS, KDA_WIDTH, EXPERTS, EXPERT_FF, LATENT, TEXT_LAYERS = 2, 64, 6, 32, 32, 4
    PROCESSOR = {"media_proc_cfg": {
        "in_patch_limit": 65536, "patch_size": PATCH, "image_mean": [0.5] * 3, "image_std": [0.5] * 3,
        "merge_kernel_size": 2, "fixed_output_tokens": None, "patch_limit_on_one_side": 512,
        "in_patch_limit_each_frame": 16384, "in_patch_limit_video": 655360, "sample_fps": 8.0,
        "max_num_frames_each_video": None, "temporal_merge_kernel_size": 4, "timestamp_mode": "hh:mm:ss.fff",
        "transparent_bg_config": {"pattern": "chessboard", "chessboard_square_size": 8,
                                  "chessboard_square_on_top_left": True, "chessboard_white_value": 255,
                                  "chessboard_gray_value": 180},
        "transparent_bg_fill_stage": "after_resize",
        "config_type": "media_proc.processors.moonvit.MoonViTMediaProcessorConfig",
    }}

    def config(self):
        return {
            "architectures": ["KimiK3ForConditionalGeneration"], "bos_token_id": self.token("[BOS]"),
            "dtype": "bfloat16", "eos_token_id": self.token("<|end_of_msg|>"), "ignore_index": -100,
            "image_placeholder": "<|kimi_image_placeholder|>",
            "media_placeholder_token_id": self.token("<|media_pad|>"), "model_type": "kimi_k3",
            "pad_token_id": self.token("[PAD]"),
            "text_config": {
                "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
                "architectures": ["KimiLinearForCausalLM"], "attn_res_block_size": 3,
                "bos_token_id": self.token("[BOS]"), "dtype": "bfloat16",
                "eos_token_id": self.token("<|end_of_msg|>"), "first_k_dense_replace": 1, "hidden_act": "situ",
                "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": FF, "kv_lora_rank": 32,
                "latent_moe_use_norm": True,
                "linear_attn_config": {
                    "full_attn_layers": [2, 4], "gate_lower_bound": -5.0, "head_dim": self.KDA_WIDTH,
                    "kda_layers": [1, 3], "num_heads": self.KDA_HEADS, "short_conv_kernel_size": 4,
                    "use_full_rank_gate": True,
                },
                "max_position_embeddings": 1048576, "mla_use_nope": True, "mla_use_output_gate": True,
                "model_type": "kimi_linear", "moe_intermediate_size": self.EXPERT_FF, "moe_layer_freq": 1,
                "moe_renormalize": True, "moe_router_activation_func": "sigmoid", "num_attention_heads": self.KDA_HEADS,
                "num_expert_group": 1, "num_experts": self.EXPERTS, "num_experts_per_token": 2,
                "num_hidden_layers": self.TEXT_LAYERS, "num_key_value_heads": self.KDA_HEADS,
                "num_nextn_predict_layers": 0, "num_shared_experts": 2, "pad_token_id": self.token("[PAD]"),
                "q_lora_rank": 48, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "rms_norm_eps": 1e-05,
                "routed_expert_hidden_size": self.LATENT, "routed_scaling_factor": 1.0, "tie_word_embeddings": False,
                "topk_group": 1, "topk_method": "noaux_tc", "use_cache": True, "use_grouped_topk": True,
                "v_head_dim": 16, "vocab_size": VOCAB,
            },
            "tie_word_embeddings": False,
            "vision_config": {
                "_attn_implementation": "flash_attention_2", "activation_func": "gelu_pytorch_tanh", "attn_bias": False,
                "init_pos_emb_height": self.POSITIONS, "init_pos_emb_time": 4, "init_pos_emb_width": self.POSITIONS,
                "linear_bias": False, "merge_kernel_size": [2, 2], "merge_type": "sd2_tpool", "mlp_type": "mlp2",
                "mm_hidden_size": self.WIDTH, "mm_projector_type": "patchmergerv2", "norm_type": "rmsnorm",
                "patch_embed_proj_bias": False, "patch_size": self.PATCH, "pos_emb_interpolation_mode": "bilinear",
                "pos_emb_type": "divided_fixed", "projector_hidden_act": "gelu", "projector_ln_eps": 1e-05,
                "qkv_hidden_size": self.QKV_WIDTH, "text_hidden_size": HIDDEN, "vt_hidden_size": self.WIDTH,
                "vt_intermediate_size": self.TOWER_FF, "vt_num_attention_heads": self.TOWER_HEADS,
                "vt_num_hidden_layers": self.TOWER_LAYERS,
            },
        }

    def stored(self, name, tensor):
        full = ("A_log", "dt_bias", "conv1d.weight", "o_norm.weight", "e_score_correction_bias")
        return tensor.float() if name.endswith(full) else super().stored(name, tensor)

    def text_weights(self):
        text = self.config()["text_config"]
        root, lora, heads = "language_model.model", text["q_lora_rank"], text["num_attention_heads"]
        query = heads * (text["qk_nope_head_dim"] + text["qk_rope_head_dim"])
        value, wide = heads * text["v_head_dim"], self.KDA_HEADS * self.KDA_WIDTH
        t = {f"{root}.embed_tokens.weight": rand(VOCAB, HIDDEN, std=0.5), f"{root}.norm.weight": norm(HIDDEN),
             "language_model.lm_head.weight": rand(VOCAB, HIDDEN, std=0.4),
             f"{root}.output_attn_res_norm.weight": norm(HIDDEN), f"{root}.output_attn_res_proj.weight": rand(1, HIDDEN)}

        def mlp(name, width):
            return {f"{name}.gate_proj.weight": rand(width, HIDDEN, std=0.3),
                    f"{name}.up_proj.weight": rand(width, HIDDEN, std=0.3),
                    f"{name}.down_proj.weight": rand(HIDDEN, width, std=0.3)}

        for layer in range(self.TEXT_LAYERS):
            p = f"{root}.layers.{layer}"
            t |= {f"{p}.{name}.weight": norm(HIDDEN) for name in
                  ["input_layernorm", "post_attention_layernorm", "self_attention_res_norm", "mlp_res_norm"]}
            t |= {f"{p}.{name}_res_proj.weight": rand(1, HIDDEN) for name in ["self_attention", "mlp"]}
            a = f"{p}.self_attn"
            if layer + 1 in text["linear_attn_config"]["full_attn_layers"]:
                shapes = {"q_a_proj": (lora, HIDDEN), "q_b_proj": (query, lora),
                          "kv_a_proj_with_mqa": (text["kv_lora_rank"] + text["qk_rope_head_dim"], HIDDEN),
                          "kv_b_proj": (heads * (text["qk_nope_head_dim"] + text["v_head_dim"]), text["kv_lora_rank"]),
                          "g_proj": (value, HIDDEN), "o_proj": (HIDDEN, value)}
                t |= {f"{a}.q_a_layernorm.weight": norm(lora), f"{a}.kv_a_layernorm.weight": norm(text["kv_lora_rank"])}
            else:
                shapes = {"f_a_proj": (self.KDA_WIDTH, HIDDEN), "f_b_proj": (wide, self.KDA_WIDTH),
                          "b_proj": (self.KDA_HEADS, HIDDEN), "o_proj": (HIDDEN, wide)}
                shapes |= {f"{name}_proj": (wide, HIDDEN) for name in "qkvg"}
                t |= {f"{a}.{name}_conv1d.weight": rand(wide, 1, 4, std=0.5) for name in "qkv"}
                t |= {f"{a}.A_log": rand(self.KDA_WIDTH, std=0.3)[:self.KDA_HEADS], f"{a}.dt_bias": rand(wide) - 3,
                      f"{a}.o_norm.weight": norm(self.KDA_WIDTH)}
            t |= {f"{a}.{name}.weight": rand(*shape, std=0.3) for name, shape in shapes.items()}
            if layer == 0:
                t |= mlp(f"{p}.mlp", FF)
                continue
            m = f"{p}.block_sparse_moe"
            t |= mlp(f"{m}.shared_experts", 2 * self.EXPERT_FF)
            t |= {f"{m}.gate.weight": rand(self.EXPERTS, HIDDEN, std=0.4),
                  f"{m}.gate.e_score_correction_bias": rand(self.EXPERTS, std=0.2),
                  f"{m}.routed_expert_down_proj.weight": rand(self.LATENT, HIDDEN, std=0.3),
                  f"{m}.routed_expert_norm.weight": norm(self.LATENT),
                  f"{m}.routed_expert_up_proj.weight": rand(HIDDEN, self.LATENT, std=0.3)}
            for e in range(self.EXPERTS):
                shapes = {"w1": (self.EXPERT_FF, self.LATENT), "w2": (self.LATENT, self.EXPERT_FF),
                          "w3": (self.EXPERT_FF, self.LATENT)}
                t |= {f"{m}.experts.{e}.{name}.weight": rand(*shape, std=0.3) for name, shape in shapes.items()}
        return t

    def weights(self):
        width, wide, merged, tower = self.WIDTH, self.QKV_WIDTH, 4 * self.WIDTH, "vision_tower"
        t = self.text_weights()
        t["language_model.lm_head.weight"][self.token("<|media_pad|>")] = 0
        t |= {f"{tower}.patch_embed.proj.weight": rand(width, 3, self.PATCH, self.PATCH, std=0.1),
              f"{tower}.patch_embed.pos_emb.weight": rand(self.POSITIONS, self.POSITIONS, width, std=1.0),
              f"{tower}.encoder.final_layernorm.weight": norm(width)}
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.encoder.blocks.{layer}"
            shapes = {"wqkv": (3 * wide, width), "wo": (width, wide), "mlp.fc0": (self.TOWER_FF, width),
                      "mlp.fc1": (width, self.TOWER_FF)}
            t |= {f"{p}.{name}.weight": rand(*shape, std=0.3) for name, shape in shapes.items()}
            t |= {f"{p}.norm0.weight": norm(width), f"{p}.norm1.weight": norm(width)}
        return t | {"mm_projector.proj.0.weight": rand(merged, merged, std=0.2),
                    "mm_projector.proj.2.weight": rand(HIDDEN, merged, std=0.2),
                    "mm_projector.post_norm.weight": norm(HIDDEN)}

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps(self.PROCESSOR, indent=1) + "\n")
        self.edit_tokenizer_config(add_bos_token=False, eos_token="[EOS]")

    @contextmanager
    def mmproj_source(self):
        """llama.cpp converts Kimi K3.1's tower, whose layout is the same."""
        with self.with_config(self.config() | {"architectures": ["KimiK31ForConditionalGeneration"]}) as source:
            yield source

    def finish_mmproj(self):
        """The converted projector with the metadata of the published one."""
        import gguf

        path = self.out / "mmproj.gguf"
        reader = gguf.GGUFReader(path)
        writer = gguf.GGUFWriter(self.out / "published.gguf", "clip")
        published = {"clip.projector_type": "kimik3", "clip.vision.attention.layer_norm_epsilon": 1e-05}
        for name, field in reader.fields.items():
            if not name.startswith(("GGUF.", "vision.pos_emb_")) and name != "general.architecture":
                element = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
                writer.add_key_value(name, published.get(name, field.contents()), field.types[0], element)
        for t in reader.tensors:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        (self.out / "published.gguf").replace(path)

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer, masking_utils
        from transformers.utils import generic, output_capturing

        published_tiny.install_flash_linear_attention()
        generic.OutputRecorder = output_capturing.OutputRecorder
        create = masking_utils.create_causal_mask
        renamed = lambda _: lambda input_embeds, cache_position, **fields: create(inputs_embeds=input_embeds, **fields)
        with patched(torch, "compile", lambda _: lambda **_: lambda function: function), \
                patched(masking_utils, "create_causal_mask", renamed):
            self.modeling = published("published_kimi_k3", self.remote, "modeling_kimi_k3")
        linear = sys.modules["published_kimi_k3.modeling_kimi_linear"]
        # nothing is tied, and Transformers 5 asks for it another way
        linear.KimiLinearForCausalLM._tied_weights_keys = {}
        self.modeling.KimiK3ForConditionalGeneration.tie_weights = lambda *_, **__: None
        self.load_model(self.modeling.KimiK3ForConditionalGeneration, dtype, device, **kwargs)
        # both halves pick theirs as they are built, the text's flash attention whatever the config says
        self.model.language_model.model.config._attn_implementation = "eager"
        for block in self.model.vision_tower.encoder.blocks:
            block.attn_implementation = "eager"
        self.image_token = self.model.config.media_placeholder_token_id
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        self.encoding = published("published_kimi_k3", self.remote, "encoding_k3")
        vision = published("published_kimi_k3", self.remote, "kimi_k3_vision_processing")
        self.image_processor = vision.KimiK3VisionProcessor(**self.PROCESSOR)

    def stops(self):
        return [self.model.config.eos_token_id]

    def inputs(self, turns, images):
        shown = [images[i] for _, indices, _ in turns for i in indices]
        seen = dict(self.image_processor.preprocess([{"type": "image", "image": image} for image in shown])) if shown else {}
        prompts = [self.image_processor.make_image_prompt(*image.size) for image in shown]
        segments = self.encoding.build_chat_segments(self.messages(turns, images), thinking_effort="max",
                                                     image_prompts=prompts)
        ids = [i for part in segments for i in self.tokenizer.encode(part.text, add_special_tokens=False)]
        # the model makes room for each image's patches itself
        room = iter([h * w // 4 for _, h, w in seen["grid_thws"].tolist()] if shown else [])
        return {"input_ids": torch.tensor([[i for token in ids for i in [token] * (
            next(room) if token == self.image_token else 1)]]), **seen}

    @torch.no_grad()
    def answer(self, inputs, fed=None):
        ids, embed, tokens, logits = inputs["input_ids"], self.model.get_input_embeddings(), [], []
        embeds = embed(ids)
        if "pixel_values" in inputs:
            seen = self.model._extract_image_features(inputs["pixel_values"], inputs["grid_thws"])
            embeds[ids == self.image_token] = torch.cat(list(self.model.mm_projector(seen)))
        for step in range(STEPS):
            out = self.model.language_model(inputs_embeds=embeds, use_cache=False)
            logits.append(out.logits[0, -1].float())
            tokens.append(int(logits[-1].argmax()) if fed is None else fed[step])
            embeds = torch.cat([embeds, embed(torch.tensor([[tokens[-1]]]))], 1)
        return tokens, torch.stack(logits)

    def model_mistakes(self):
        kinds, tower = self.modeling, self.model.vision_tower
        columns_first = lambda forward: lambda *args, **kwargs: forward(*args, **kwargs).unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
        return {
            "rows read as columns in the tower": lambda: patched(tower.encoder.rope_2d, "get_freqs_cis", columns_first),
            "bicubic positions": lambda: patched(tower.patch_embed.pos_emb, "interpolation_mode", lambda _: "bicubic"),
            "no norm behind the projector": lambda: patched(self.model.mm_projector, "post_norm",
                                                            lambda _: torch.nn.Identity()),
            "scores scaled for heads of the tower's own width": lambda: patched(
                kinds, "VL_VISION_ATTENTION_FUNCTIONS", lambda attend: {"eager": lambda q, k, v, **ends: attend["eager"](
                    q * (self.QKV_WIDTH / self.WIDTH) ** 0.5, k, v, **ends)}),
            "CLIP's normalization": lambda: patched(
                self.image_processor, "media_proc_cfg", lambda cfg: cfg | {"image_mean": CLIP_MEAN, "image_std": CLIP_STD}),
        }


@contextmanager
def patched_item(table, key, value):
    kept = table[key]
    table[key] = value(kept)
    try:
        yield
    finally:
        table[key] = kept


class Glm5v(SmallVlm):
    """Its repository has the processor alone: the tower and the projector are Kimi K2.5's published code, which goes in
    `kimi` beneath `--remote`, and the text model is Transformers' GLM MoE DSA."""

    SPECIALS = {"<|begin|>": "<|begin_of_image|>", "<|end|>": "<|end_of_image|>", "<|pad|>": "<|image|>"}
    GGUF_PRE = "glm4"
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH, SIDE = 32, 2, 3, 48, 14, 8
    FP8_BLOCK = (128, 128)
    # the middle one is past the 512 patches a side may have, the only published limit a small test can reach
    IMAGES = [(150, 90), (7200, 26), (70, 300)]
    PIXELS = False

    def text_config(self):
        ends = [self.token(name) for name in ("<|endoftext|>", "<|user|>", "<|observation|>")]
        # past every prompt: a GPU's rounding would swap which tokens the indexer keeps, and the text model has its own test
        return llama_cpp.GLM_MOE_DSA | {
            "dtype": "bfloat16", "eos_token_id": ends, "pad_token_id": ends[0], "index_topk": 512,
            "mlp_layer_types": ["dense", "sparse", "sparse"], "max_position_embeddings": 1024}

    def config(self):
        size = {"num_attention_heads": self.TOWER_HEADS, "num_hidden_layers": self.TOWER_LAYERS,
                "hidden_size": self.WIDTH, "intermediate_size": self.TOWER_FF}
        fp8 = {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8",
               "modules_to_not_convert": ["lm_head", "model.embed_tokens"], "weight_block_size": self.FP8_BLOCK}
        return {
            "architectures": ["Glm5vForConditionalGeneration"], "encoder_only": False, "ignore_index": -100,
            "language_only": False, "media_placeholder_token_id": self.token("<|image|>"), "model_type": "glm5v",
            "pad_token_id": self.token("<|endoftext|>"), "quantization_config": fp8,
            "text_config": self.text_config() | {"quantization_config": fp8}, "tie_word_embeddings": False,
            "use_unified_vision_chunk": True, "video_placeholder": "<|glm5v_video_placeholder|>",
            "vision_config": size | {f"vt_{name}": value for name, value in size.items()} | {
                "init_pos_emb_height": self.SIDE, "init_pos_emb_time": 4, "init_pos_emb_width": self.SIDE,
                "merge_kernel_size": [2, 2], "merge_type": "sd2_tpool", "mm_hidden_size": self.WIDTH,
                "mm_projector_type": "patchmerger", "patch_size": self.PATCH, "pos_emb_type": "divided_fixed",
                "projector_hidden_act": "gelu", "projector_ln_eps": 1e-05, "text_hidden_size": llama_cpp.HIDDEN,
                "video_attn_type": "spatial_temporal"},
        }

    def stored(self, name, tensor):
        kept = tensor.dtype == torch.float8_e4m3fn or name.endswith(("_scale_inv", "score_correction_bias"))
        return tensor if kept else super().stored(name, tensor)

    def weights(self):
        width, blocks = self.WIDTH, "vision_tower.encoder.blocks"
        t = {}
        for name, weight in llama_cpp.mla_weights(self.text_config(), False).items():
            if re.search(r"_proj\.weight$|indexer\.w", name) and not re.search(r"eh_proj|weights_proj", name):
                t[name], t[f"{name}_scale_inv"] = published_tiny.fp8_blocks(weight, self.FP8_BLOCK)
            else:
                t[name] = weight
        t["lm_head.weight"][self.token("<|image|>")] = 0
        t["lm_head.weight"] *= 3
        t |= {"vision_tower.patch_embed.proj.weight": rand(width, 3, self.PATCH, self.PATCH, std=0.1),
              "vision_tower.patch_embed.proj.bias": rand(width, std=0.1),
              "vision_tower.patch_embed.pos_emb.weight": rand(self.SIDE, self.SIDE, width, std=0.5)}
        for layer in range(self.TOWER_LAYERS):
            p = f"{blocks}.{layer}"
            shapes = {"wqkv": (3 * width, width), "wo": (width, width), "mlp.fc0": (self.TOWER_FF, width),
                      "mlp.fc1": (width, self.TOWER_FF)}
            for name, shape in shapes.items():
                t |= linear_weights(f"{p}.{name}", *shape, std=0.4)
            t |= layer_norm(f"{p}.norm0", width) | layer_norm(f"{p}.norm1", width)
        return t | layer_norm("vision_tower.encoder.final_layernorm", width) | layer_norm("mm_projector.pre_norm", width) \
            | linear_weights("mm_projector.linear_1", 4 * width, 4 * width, std=0.2) \
            | linear_weights("mm_projector.linear_2", llama_cpp.HIDDEN, 4 * width, std=0.2)

    def text_source(self, llama):
        # its text conversion counts the layers before it looks into `text_config`
        return self.with_config(self.config()["text_config"])

    def write_processor(self):
        for file in ["chat_template.jinja", "preprocessor_config.json"]:
            shutil.copy(self.remote / file, self.out / file)
        ends = self.text_config()["eos_token_id"]
        (self.out / "generation_config.json").write_text(json.dumps({"eos_token_id": ends}) + "\n")
        self.edit_tokenizer_config(add_bos_token=False, eos_token="<|endoftext|>", pad_token="<|endoftext|>")

    def load(self, dtype=torch.float32, device="cpu"):
        from transformers import AutoTokenizer, GlmMoeDsaForCausalLM

        self.dtype, self.device = dtype, device
        # only the class that its own text model is built from
        sys.modules["published_kimi_k25.modeling_deepseek"] = types.SimpleNamespace(DeepseekV3ForCausalLM=None)
        sys.modules["published_kimi_k25.configuration_deepseek"] = types.SimpleNamespace(DeepseekV3Config=None)
        with patched(torch, "compile", lambda _: lambda **_: lambda function: function):
            self.kimi = published("published_kimi_k25", self.remote / "kimi", "modeling_kimi_k25")
        self.kimi.VL_VISION_ATTENTION_FUNCTIONS["eager"] = self.each_alone
        config, stored = self.config(), load_file(self.out / "model.safetensors")
        tensors = {}
        for name, weight in stored.items():
            if not name.endswith("_scale_inv"):
                scales = stored.get(f"{name}_scale_inv")
                tensors[name] = weight.float() if scales is None else \
                    weight.float() * published_tiny.scaled_like(scales, weight, self.FP8_BLOCK)

        seen = types.SimpleNamespace(**config["vision_config"], _attn_implementation="eager")
        tower_config = self.kimi.VisionTowerConfig(seen)
        tower_config._attn_implementation = "eager"
        self.tower = self.kimi.MoonViT3dPretrainedModel(tower_config)
        self.projector = self.kimi.PatchMergerMLP(self.kimi.ProjectorConfig(seen))
        take = lambda prefix: {n.removeprefix(prefix): tensors.pop(n) for n in list(tensors) if n.startswith(prefix)}
        self.tower.load_state_dict(take("vision_tower."))
        renamed = {"linear_1": "proj.0", "linear_2": "proj.2", "pre_norm": "pre_norm"}
        self.projector.load_state_dict({f"{renamed[n.split('.')[0]]}.{n.split('.')[1]}": weight
                                        for n, weight in take("mm_projector.").items()})
        take(f"model.layers.{config['text_config']['num_hidden_layers']}.")
        with tempfile.TemporaryDirectory() as folder:
            save_file({n: weight.contiguous() for n, weight in tensors.items()}, Path(folder) / "model.safetensors",
                      metadata={"format": "pt"})
            (Path(folder) / "config.json").write_text(json.dumps(self.text_config()))
            self.text, info = GlmMoeDsaForCausalLM.from_pretrained(folder, dtype=dtype, attn_implementation="eager",
                                                                   output_loading_info=True)
        assert not any(info.values()), info
        self.image_token = config["media_placeholder_token_id"]
        self.model = self.joined
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        self.processing = published("published_glm5v", self.remote, "kimi_k25_vision_processing")
        self.image_processor = self.processing.KimiK25VisionProcessor.from_dict(self.read("preprocessor_config.json"))
        for part in (self.tower, self.projector, self.text):
            part.to(device, dtype).eval()

    def stops(self):
        return self.text_config()["eos_token_id"]

    @staticmethod
    def each_alone(q, k, v, q_cu_seqlens, **_):
        """What FlashAttention gives: the eager code adds its mask to the scores, so images see one another."""
        ends = q_cu_seqlens.tolist()
        alone = [torch.nn.functional.scaled_dot_product_attention(*(x[a:b].transpose(0, 1) for x in (q, k, v)))
                 for a, b in zip(ends, ends[1:])]
        return torch.cat(alone, 1).transpose(0, 1).flatten(1)

    def joined(self, input_ids, use_cache, pixel_values=None, grid_thws=None):
        embeds = self.text.get_input_embeddings()(input_ids)
        if pixel_values is not None:
            seen = torch.cat(self.projector(self.tower(pixel_values, grid_thws)))
            embeds[input_ids == self.image_token] = seen
        return self.text(inputs_embeds=embeds, use_cache=use_cache)

    def pixels(self, image):
        return self.image_processor.preprocess([{"type": "image", "image": image}], return_tensors="pt")["pixel_values"]

    def inputs(self, turns, images):
        text = self.tokenizer.apply_chat_template(self.messages(turns, images), tokenize=False, add_generation_prompt=True)
        medias = [{"type": "image", "image": images[i]} for _, indices, _ in turns for i in indices]
        # as the published processor's `__call__` does
        first, *rest = text.split("<|image|>")
        assert len(rest) == len(medias)
        runs = ["<|image|>" * self.image_processor.media_tokens_calculator(media) for media in medias]
        text = first + "".join(run + part for run, part in zip(runs, rest))
        seen = dict(self.image_processor.preprocess(medias, return_tensors="pt")) if medias else {}
        return {"input_ids": self.tokenizer(text, return_tensors="pt")["input_ids"]} | seen

    def model_mistakes(self):
        kimi, functional = self.kimi, torch.nn.functional
        projection = self.projector.proj
        columns_first = lambda get: lambda rope, *args, **kwargs: get(rope, *args, **kwargs).unflatten(
            -1, (-1, 2)).flip(-1).flatten(-2)
        resized = lambda **changed: lambda whole: lambda x, **kwargs: whole(x, **(kwargs | changed))
        together = lambda _: lambda q, k, v, **_: functional.scaled_dot_product_attention(
            *(x.transpose(0, 1) for x in (q, k, v))).transpose(0, 1).flatten(1)
        by_rows = lambda merge: lambda x, grids, **_: list(torch.cat(
            [part.flatten(0, 1) for part in merge(x, grids)]).unflatten(0, (-1, 2, 2)).transpose(1, 2).flatten(1, 2)
            .split([int(t * h * w) // 4 for t, h, w in grids]))
        stretched = lambda _: lambda image, w, h, pad_w, pad_h: np.asarray(
            image.resize((w + pad_w, h + pad_h), Image.Resampling.BICUBIC))
        return {
            "rows read as columns in the tower": lambda: patched(kimi.Rope2DPosEmbRepeated, "get_freqs_cis",
                                                                 columns_first),
            "a bilinear position embedding": lambda: patched(functional, "interpolate", resized(mode="bilinear")),
            "aligned corners": lambda: patched(functional, "interpolate", resized(align_corners=True)),
            "attention across images": lambda: patched_item(kimi.VL_VISION_ATTENTION_FUNCTIONS, "eager", together),
            "patches merged by columns": lambda: patched(kimi, "tpool_patch_merger", by_rows),
            "no norm before the projector": lambda: patched(self.projector, "pre_norm", lambda _: torch.nn.Identity()),
            "ReLU in the projector": lambda: patched(projection, "forward", lambda _: lambda x: projection[2](
                functional.relu(projection[0](x)))),
            "a stretched image": lambda: patched(self.image_processor, "resize_image", stretched),
            "CLIP's normalization": lambda: patched(self.image_processor, "media_proc_cfg", lambda kept: kept | {
                "image_mean": CLIP_MEAN, "image_std": CLIP_STD}),
        }


class Omni(SmallVlm):
    """What the thinkers of the two Qwen omni models share."""

    # the speaking half of the published checkpoints
    UNREAD = ("talker.", "token2wav.", "code2wav.")
    PATCH, WIDTH, TOWER_HEADS, TOWER_FF = 14, 32, 2, 48
    MELS, AUDIO_WIDTH, AUDIO_LAYERS = 128, 32, 2
    MAX_PIXELS = 12845056
    CLIPS = [(11200, 0), (35400, 1), (35400, 2)]
    # an odd number of frames, then sound that outlasts the first two seconds
    VIDEOS = [{"size": (120, 90), "frames": 5, "sound": None}, {"size": (100, 130), "frames": 6, "sound": 1}]
    # a message's images come first and its videos last
    CHATS = [
        [("user", [], "Hello there")],
        [("user", [("image", 0), ("audio", 0)], "What is here?")],
        [("user", [("audio", 1)], "Say it again."), ("assistant", [], "Two lines"),
         ("user", [("image", 1)], "And in this one?")],
        [("user", [("image", 0), ("audio", 0), ("video", 0)], LONG)],
        [("user", [("video", 1)], LONG)],
        [("user", [("video", 1)], "Who speaks?"), ("assistant", [], "Both"), ("user", [("audio", 2)], "And here?")],
    ]
    PIXELS = False

    def audio_config(self, **fields):
        return {"activation_dropout": 0.0, "activation_function": "gelu", "attention_dropout": 0.0,
                "d_model": self.AUDIO_WIDTH, "dropout": 0.0, "encoder_attention_heads": 2, "encoder_ffn_dim": 48,
                "encoder_layerdrop": 0.0, "encoder_layers": self.AUDIO_LAYERS, "max_source_positions": 1500,
                "num_hidden_layers": self.AUDIO_LAYERS, "num_mel_bins": self.MELS, "output_dim": HIDDEN,
                "scale_embedding": False} | fields

    def text_config(self, **fields):
        return {"attention_dropout": 0.0, "hidden_act": "silu", "hidden_size": HIDDEN, "num_attention_heads": HEADS,
                "num_key_value_heads": KV_HEADS, "rms_norm_eps": 1e-06, "rope_theta": 1000000,
                "tie_word_embeddings": False, "use_cache": True, "use_sliding_window": False, "vocab_size": VOCAB} | fields

    def audio_layers(self, tower, k_bias):
        width, t = self.AUDIO_WIDTH, {}
        for layer in range(self.AUDIO_LAYERS):
            p = f"{tower}.layers.{layer}"
            t |= layer_norm(f"{p}.self_attn_layer_norm", width) | layer_norm(f"{p}.final_layer_norm", width)
            for name in ["q_proj", "k_proj", "v_proj", "out_proj"]:
                t |= linear_weights(f"{p}.self_attn.{name}", width, width, std=0.3)
            t |= linear_weights(f"{p}.fc1", 48, width, std=0.3) | linear_weights(f"{p}.fc2", width, 48, std=0.3)
            if not k_bias:
                del t[f"{p}.self_attn.k_proj.bias"]
        return t | layer_norm(f"{tower}.ln_post", width)

    def head(self):
        head = {"thinker.lm_head.weight": rand(VOCAB, HIDDEN, std=0.3)}
        # a media token in an answer would have no input
        for name in self.MEDIA:
            head["thinker.lm_head.weight"][self.token(name)] = 0
        return head

    def write_processor(self, mean, std):
        (self.out / "preprocessor_config.json").write_text(json.dumps({
            "dither": 0.0, "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": self.MELS,
            "hop_length": 160, "image_mean": mean, "image_processor_type": "Qwen2VLImageProcessor", "image_std": std,
            "max_pixels": self.MAX_PIXELS, "merge_size": 2, "min_pixels": 3136, "n_fft": 400, "n_samples": 4800000,
            "nb_max_frames": 30000, "padding_side": "right", "padding_value": 0.0, "patch_size": self.PATCH,
            "processor_class": self.PROCESSOR, "return_attention_mask": True, "sampling_rate": 16000,
            "temporal_patch_size": 2} | self.FEATURES, indent=1) + "\n")
        (self.out / "chat_template.json").write_text(json.dumps({"chat_template": self.TEMPLATE}) + "\n")
        names = dict(zip(["image_token", "audio_token", "video_token", "vision_bos_token", "vision_eos_token",
                          "audio_bos_token", "audio_eos_token"], self.MEDIA))
        self.edit_tokenizer_config(bos_token=None, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   tokenizer_class="Qwen2Tokenizer", extra_special_tokens=names,
                                   processor_class=self.PROCESSOR)

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer, Qwen2VLVideoProcessor, WhisperFeatureExtractor
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

        self.modeling = importlib.import_module(f"transformers.models.{self.MODULE}.modeling_{self.MODULE}")
        processing = importlib.import_module(f"transformers.models.{self.MODULE}.processing_{self.MODULE}")
        self.load_model(getattr(self.modeling, self.THINKER), dtype, device, **kwargs)
        settings = self.read("preprocessor_config.json")
        pick = lambda *names: {name: settings[name] for name in names if name in settings}
        frames = pick("image_mean", "image_std", "merge_size", "patch_size", "temporal_patch_size")
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        videos = Qwen2VLVideoProcessor(**frames)
        type(videos).__mro__[1].resize = resized_frames
        self.processor = getattr(processing, self.PROCESSOR)(
            Qwen2VLImageProcessorPil(**frames, **pick("min_pixels", "max_pixels")), videos,
            WhisperFeatureExtractor(**pick("feature_size", "hop_length", "n_fft", "sampling_rate", "dither",
                                           "padding_value", "return_attention_mask", "chunk_length")),
            self.tokenizer, chat_template=self.TEMPLATE)
        self.image_token = self.token(self.MEDIA[0])

    def described(self, turns):
        return [{"role": role, "media": shown, "text": text} for role, shown, text in turns]

    def clip(self, i):
        return sound(*self.CLIPS[i], self.SAMPLE_RATE, self.HISS)

    def video(self, i):
        """Its frames, and its sound if it is heard."""
        video = self.VIDEOS[i]
        return footage(video["size"], video["frames"]), None if video["sound"] is None else self.clip(video["sound"])

    def messages(self, turns, images):
        parts = lambda shown, text: laid_out([kind for kind, _ in shown], text)
        return [{"role": role, "content": parts(shown, text) if shown else text} for role, shown, text in turns]

    def inputs(self, turns, images):
        text = self.processor.apply_chat_template(self.messages(turns, images), tokenize=False,
                                                  add_generation_prompt=True)
        media = [item for _, shown, _ in turns for item in shown]
        pictures = [images[i] for kind, i in media if kind == "image"]
        videos = [self.video(i) for kind, i in media if kind == "video"]
        heard = [self.clip(i) if kind == "audio" else self.video(i)[1] for kind, i in media if kind != "image"]
        audio = [clip for clip in heard if clip is not None]
        in_video = any(clip is not None for _, clip in videos)
        inputs = self.processor(text=[text], images=pictures or None, audio=audio or None, return_tensors="pt",
                                videos=[frames for frames, _ in videos] or None,
                                use_audio_in_video=in_video)
        return dict(inputs) | {"use_audio_in_video": in_video}

    @torch.no_grad()
    def answer(self, inputs, fed=None):
        prompt = inputs["input_ids"].shape[1]

        class Force(transformers.LogitsProcessor):
            def __call__(self, ids, scores):
                if fed is None:
                    return scores
                forced = torch.full_like(scores, -torch.inf)
                forced[:, fed[ids.shape[1] - prompt]] = 0
                return forced

        self.model.rope_deltas = None
        out = self.model.generate(**inputs, max_new_tokens=STEPS, min_new_tokens=STEPS, do_sample=False,
                                  output_logits=True, return_dict_in_generate=True, logits_processor=[Force()])
        logits = torch.stack([step[0].float() for step in out.logits])
        return logits.argmax(-1).tolist() if fed is None else fed, logits

    def stops(self):
        return self.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])

    def generate(self, inputs, steps, top):
        self.model.rope_deltas = None
        # the published generation configs name no end of the thinker's turn
        self.model.generation_config.eos_token_id = self.stops()
        return super().generate(inputs, steps, top)

    def mistakes(self):
        def counted(_):
            def positions(ids, *args, **kwargs):
                return torch.arange(ids.shape[1]).expand(3, 1, -1), torch.zeros(1, 1, dtype=torch.long)
            return positions

        def halved(run):
            half = lambda value: value * 0.5 if torch.is_tensor(value) and value.is_floating_point() else value
            return lambda *args, **kwargs: run(*map(half, args), **{k: half(v) for k, v in kwargs.items()})

        images = self.processor.image_processor
        return {
            "a count for every position": lambda: patched(self.model, "get_rope_index", counted),
            "half the time between grids": lambda: patched(self.model, "get_rope_index", halved),
            "adjacent rotary pairs in the text": lambda: patched(self.modeling, "apply_rotary_pos_emb",
                                                                 lambda _: interleaved_rotary),
            "a bilinear resize": lambda: patched(images, "resample", lambda _: 2),
        } | self.model_mistakes()


class Qwen25Omni(Omni):
    # replaced in this order
    SPECIALS = {"<|begin|>": "<|im_start|>", "<|end|>": "<|im_end|>", "<|pad|>": "<|AUDIO|>",
                "[gMASK]": "<|audio_bos|>", "<|user|>": "<|audio_eos|>", "<|observation|>": "<|IMAGE|>"}
    ADDED = ["<|VIDEO|>", "<|vision_bos|>", "<|vision_eos|>"]
    MEDIA = ["<|IMAGE|>", "<|AUDIO|>", "<|VIDEO|>", "<|vision_bos|>", "<|vision_eos|>", "<|audio_bos|>", "<|audio_eos|>"]
    GGUF_PRE = "qwen2"
    UNREAD = (*Omni.UNREAD, "audio_bos_eos_token")
    TOWER_LAYERS = 3
    MODULE, THINKER = "qwen2_5_omni", "Qwen2_5OmniThinkerForConditionalGeneration"
    PROCESSOR = "Qwen2_5OmniProcessor"
    FEATURES = {"chunk_length": 300}
    SECTIONS = [2, 3, 3]
    TEMPLATE = (
        "{% set audio_count = namespace(value=0) %}{% set image_count = namespace(value=0) %}"
        "{% set video_count = namespace(value=0) %}{% for message in messages %}"
        "{% if loop.first and message['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "{% endif %}<|im_start|>{{ message['role'] }}\n{% if message['content'] is string %}{{ message['content'] }}"
        "<|im_end|>\n{% else %}{% for content in message['content'] %}"
        "{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}"
        "{% set image_count.value = image_count.value + 1 %}{% if add_vision_id %}Picture {{ image_count.value }}: "
        "{% endif %}<|vision_bos|><|IMAGE|><|vision_eos|>"
        "{% elif content['type'] == 'audio' or 'audio' in content or 'audio_url' in content %}"
        "{% set audio_count.value = audio_count.value + 1 %}{% if add_audio_id %}Audio {{ audio_count.value }}: "
        "{% endif %}<|audio_bos|><|AUDIO|><|audio_eos|>{% elif content['type'] == 'video' or 'video' in content %}"
        "{% set video_count.value = video_count.value + 1 %}{% if add_vision_id %}Video {{ video_count.value }}: "
        "{% endif %}<|vision_bos|><|VIDEO|><|vision_eos|>{% elif 'text' in content %}{{ content['text'] }}{% endif %}"
        "{% endfor %}<|im_end|>\n{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )

    def config(self):
        return {
            "architectures": ["Qwen2_5OmniModel"], "enable_audio_output": True, "enable_talker": True,
            "model_type": "qwen2_5_omni", "torch_dtype": "bfloat16", "thinker_config": {
                "architectures": ["Qwen2OmniNaViTThinkerForConditionalGeneration"],
                "audio_config": self.audio_config(model_type="qwen2_5_omni_audio_encoder", n_window=100),
                "audio_end_token_id": self.token("<|audio_eos|>"), "audio_start_token_id": self.token("<|audio_bos|>"),
                "audio_token_index": self.token("<|AUDIO|>"), "bos_token_id": self.token("<|im_start|>"),
                "eos_token_id": self.token("<|im_end|>"), "ignore_index": -100,
                "image_token_index": self.token("<|IMAGE|>"), "init_std": 0.02, "model_type": "qwen2_5_omni_thinker",
                "pad_token_id": self.token("<|endoftext|>"), "position_id_per_seconds": 25, "seconds_per_chunk": 2,
                "text_config": self.text_config(
                    init_std=0.02, intermediate_size=FF, max_position_embeddings=32768, max_window_layers=70,
                    model_type="qwen2_5_omni_text", num_hidden_layers=LAYERS, sliding_window=32768,
                    rope_scaling={"mrope_section": self.SECTIONS, "rope_type": "default", "type": "default"}),
                "torch_dtype": "bfloat16", "user_token_id": 84, "video_token_index": self.token("<|VIDEO|>"),
                "vision_config": {
                    "depth": self.TOWER_LAYERS, "embed_dim": self.WIDTH, "fullatt_block_indexes": [1],
                    "hidden_act": "silu", "hidden_size": self.WIDTH, "in_channels": 3, "in_chans": 3, "init_std": 0.02,
                    "intermediate_size": self.TOWER_FF, "model_type": "qwen2_5_omni_vision_encoder",
                    "num_heads": self.TOWER_HEADS, "out_hidden_size": HIDDEN, "patch_size": self.PATCH,
                    "spatial_merge_size": 2, "spatial_patch_size": self.PATCH, "temporal_patch_size": 2,
                    "tokens_per_second": 25, "window_size": 112,
                },
                "vision_end_token_id": self.token("<|vision_eos|>"),
                "vision_start_token_id": self.token("<|vision_bos|>"),
            },
        }

    def weights(self):
        width, merged, audio, tower = self.WIDTH, 4 * self.WIDTH, "thinker.audio_tower", "thinker.visual"
        t = decoder_weights("thinker.model") | self.head()
        for layer in range(LAYERS):
            for name, heads in {"q": HEADS, "k": KV_HEADS, "v": KV_HEADS}.items():
                t[f"thinker.model.layers.{layer}.self_attn.{name}_proj.bias"] = rand(heads * HEAD_DIM, std=0.1)
        sound = self.AUDIO_WIDTH
        t |= self.audio_layers(audio, k_bias=False) | linear_weights(f"{audio}.proj", HIDDEN, sound, std=0.6)
        t |= {f"{audio}.audio_bos_eos_token.weight": rand(2, HIDDEN),
              f"{audio}.conv1.weight": rand(sound, self.MELS, 3, std=0.1), f"{audio}.conv1.bias": rand(sound, std=0.1),
              f"{audio}.conv2.weight": rand(sound, sound, 3, std=0.3), f"{audio}.conv2.bias": rand(sound, std=0.1),
              f"{tower}.patch_embed.proj.weight": rand(width, 3, 2, self.PATCH, self.PATCH, std=0.06),
              f"{tower}.merger.ln_q.weight": norm(width)}
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.blocks.{layer}"
            for name in ["q", "k", "v", "proj"]:
                t |= linear_weights(f"{p}.attn.{name}", width, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.gate_proj", self.TOWER_FF, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.up_proj", self.TOWER_FF, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.down_proj", width, self.TOWER_FF, std=0.3)
            t |= {f"{p}.norm{i}.weight": norm(width) for i in (1, 2)}
        return t | linear_weights(f"{tower}.merger.mlp.0", merged, merged, std=0.2) \
            | linear_weights(f"{tower}.merger.mlp.2", HIDDEN, merged, std=0.2)

    def write_processor(self):
        super().write_processor(CLIP_MEAN, CLIP_STD)
        (self.out / "generation_config.json").write_text(json.dumps({"_from_model_config": True}) + "\n")

    def model_mistakes(self):
        tower, extractor = self.model.audio_tower, self.processor.feature_extractor
        return {
            "a clip as one chunk": lambda: patched(tower, "n_window", lambda window: 5 * window),
            "SigLIP's normalization": lambda: patched(self.processor.image_processor, "image_std", lambda _: [0.5] * 3),
            "a clip mirrored at its end": lambda: patched(
                extractor, "_torch_extract_fbank_features", self.mirrored),
        }

    @staticmethod
    def mirrored(run):
        """Features of clips cut where their sound ends."""
        def features(clips, device):
            whole = np.zeros((len(clips), 128, clips.shape[1] // 160), dtype=np.float32)
            for i, clip in enumerate(clips):
                clip = np.trim_zeros(clip, "b")
                part = run(clip[None], device)[0]
                whole[i, :, :part.shape[1]] = part
            return whole
        return features


class Qwen3Omni(Omni):
    SPECIALS = {"<|begin|>": "<|im_start|>", "<|end|>": "<|im_end|>", "<|pad|>": "<|audio_pad|>",
                "[gMASK]": "<|audio_start|>", "<|user|>": "<|audio_end|>", "<|observation|>": "<|image_pad|>"}
    ADDED = ["<|video_pad|>", "<|vision_start|>", "<|vision_end|>"]
    MEDIA = ["<|image_pad|>", "<|audio_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>", "<|audio_start|>",
             "<|audio_end|>"]
    GGUF_PRE = "qwen2"
    PATCH, TOWER_LAYERS, DEEPSTACK, POSITIONS = 16, 4, [0, 1, 2], 2304
    MODULE, THINKER = "qwen3_omni_moe", "Qwen3OmniMoeThinkerForConditionalGeneration"
    PROCESSOR = "Qwen3OmniMoeProcessor"
    FEATURES = {}
    # longer than the encoder's attention window
    CLIPS = [(11200, 0), (134920, 1), (134920, 2)]
    CHATS = Omni.CHATS + [
        [("user", [("video", 0), ("image", 0), ("audio", 0)], ["First ", None, "then this:", None, None, "What is new?"])]]
    # a decoder layer more than the tower hands features to
    TEXT_LAYERS, EXPERTS, EXPERT_FF, CONV = 4, 4, 48, 8
    SECTIONS = [4, 2, 2]
    TEMPLATE = r"""{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0].role == 'system' %}
        {%- if messages[0].content is string %}
            {{- messages[0].content }}
        {%- else %}
            {%- for content in messages[0].content %}
                {%- if content.type == 'image' or 'image' in content or 'image_url' in content %}
                    {{- "<|vision_start|><|image_pad|><|vision_end|>" }}
                {%- elif content.type == 'audio' or 'audio' in content or 'audio_url' in content %}
                    {{- "<|audio_start|><|audio_pad|><|audio_end|>" }}
                {%- elif content.type == 'video' or 'video' in content %}
                    {{- "<|vision_start|><|video_pad|><|vision_end|>" }}
                {%- elif content.type == 'text' %}
                    {{- content.text }}
                {%- endif %}
            {%- endfor %}
        {%- endif %}
    {%- endif %}
    {{- '\n\n' }}
    {{- "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {%- if messages[0].content is string %}
            {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
        {%- else %}
            {%- for content in messages[0].content %}
                {%- if content.type == 'image' or 'image' in content or 'image_url' in content %}
                    {{- '<|im_start|>system\n' +"<|vision_start|><|image_pad|><|vision_end|>"+ '<|im_end|>\n' }}
                {%- elif content.type == 'audio' or 'audio' in content or 'audio_url' in content %}
                    {{- '<|im_start|>system\n' +"<|audio_start|><|audio_pad|><|audio_end|>"+ '<|im_end|>\n' }}
                {%- elif content.type == 'video' or 'video' in content %}
                    {{- '<|im_start|>system\n' +"<|vision_start|><|video_pad|><|vision_end|>"+ '<|im_end|>\n' }}
                {%- elif content.type == 'text' %}
                    {{- '<|im_start|>system\n' +content.text+ '<|im_end|>\n' }}
                {%- endif %}
            {%- endfor %}
        {%- endif %}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if message.content is string %}
        {%- set content = message.content %}
    {%- else %}
        {%- set content = namespace(text="") %}
        {%- for mcontent in message.content %}
            {%- if mcontent.type == 'image' or 'image' in mcontent or 'image_url' in mcontent %}
                {%- set content.text = content.text~"<|vision_start|><|image_pad|><|vision_end|>" %}
            {%- elif mcontent.type == 'audio' or 'audio' in mcontent or 'audio_url' in mcontent %}
                {%- set content.text = content.text~"<|audio_start|><|audio_pad|><|audio_end|>" %}
            {%- elif mcontent.type == 'video' or 'video' in mcontent %}
                {%- set content.text = content.text~"<|vision_start|><|video_pad|><|vision_end|>" %}
            {%- elif mcontent.type == 'text' %}
                {%- set content.text = content.text~mcontent.text %}
            {%- endif %}
        {%- endfor %}
        {%- set content = content.text %}
    {%- endif %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = "" %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
            {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
            {%- set content = content.split('</think>')[-1].lstrip('\n') %}
        {%- endif %}
    {%- endif %}
    {%- if loop.index0 > ns.last_query_index %}
        {%- if loop.last or (not loop.last and reasoning_content) %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip("\n") + '\n</think>\n\n' + content.lstrip('\n') }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
    {%- else %}
        {{- '<|im_start|>' + message.role + '\n' + content }}
    {%- endif %}
    {%- if message.tool_calls %}
        {%- for tool_call in message.tool_calls %}
            {%- if (loop.first and content) or (not loop.first) %}{{- '\n' }}{%- endif %}
            {%- if tool_call.function %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {{- '<tool_call>\n{"name": "' }}
            {{- tool_call.name }}
            {{- '", "arguments": ' }}
            {%- if tool_call.arguments is string %}
                {{- tool_call.arguments }}
            {%- else %}
                {{- tool_call.arguments | tojson }}
            {%- endif %}
            {{- '}\n</tool_call>' }}
        {%- endfor %}
    {%- endif %}
    {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}{{- '<|im_start|>user' }}{%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}{{- '<|im_end|>\n' }}{%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}
{%- endif %}"""

    def config(self):
        return {
            "architectures": ["Qwen3OmniMoeForConditionalGeneration"], "assistant_token_id": 80, "dtype": "bfloat16",
            "enable_audio_output": True, "im_end_token_id": self.token("<|im_end|>"),
            "im_start_token_id": self.token("<|im_start|>"), "model_type": "qwen3_omni_moe", "thinker_config": {
                "audio_config": self.audio_config(
                    model_type="qwen3_omni_moe_audio_encoder", conv_chunksize=500, downsample_hidden_size=self.CONV,
                    n_window=50, n_window_infer=800),
                "audio_end_token_id": self.token("<|audio_end|>"), "audio_start_token_id": self.token("<|audio_start|>"),
                "audio_token_id": self.token("<|audio_pad|>"), "dtype": "bfloat16",
                "image_token_id": self.token("<|image_pad|>"), "initializer_range": 0.02,
                "model_type": "qwen3_omni_moe_thinker", "position_id_per_seconds": 13, "seconds_per_chunk": 2,
                "text_config": self.text_config(
                    attention_bias=False, decoder_sparse_step=1, head_dim=HEAD_DIM, initializer_range=0.02,
                    intermediate_size=self.EXPERT_FF, max_position_embeddings=65536, mlp_only_layers=[],
                    model_type="qwen3_omni_moe_text", moe_intermediate_size=self.EXPERT_FF, norm_topk_prob=True,
                    num_experts=self.EXPERTS, num_experts_per_tok=2, num_hidden_layers=self.TEXT_LAYERS,
                    rope_scaling={"interleaved": True, "mrope_interleaved": True, "mrope_section": self.SECTIONS,
                                  "rope_type": "default", "type": "default"},
                    router_aux_loss_coef=0.001, shared_expert_intermediate_size=0, sliding_window=None,
                    use_qk_norm=True),
                "user_token_id": 84, "video_token_id": self.token("<|video_pad|>"),
                "vision_config": {
                    "apply_vit_abs_pos_embed": True, "deepstack_visual_indexes": self.DEEPSTACK,
                    "depth": self.TOWER_LAYERS, "hidden_act": "gelu_pytorch_tanh", "hidden_size": self.WIDTH,
                    "image_size": 768, "in_channels": 3, "in_chans": 3, "initializer_range": 0.02,
                    "intermediate_size": self.TOWER_FF, "model_type": "qwen3_omni_moe_vision_encoder",
                    "num_heads": self.TOWER_HEADS, "out_hidden_size": HIDDEN, "patch_size": self.PATCH,
                    "spatial_merge_size": 2, "spatial_patch_size": self.PATCH, "temporal_patch_size": 2,
                    "tokens_per_second": 2,
                },
                "vision_end_token_id": self.token("<|vision_end|>"),
                "vision_start_token_id": self.token("<|vision_start|>"),
            },
        }

    def weights(self):
        width, merged, audio, tower = self.WIDTH, 4 * self.WIDTH, "thinker.audio_tower", "thinker.visual"
        t = decoder_weights("thinker.model", qk_norm=True, layers=self.TEXT_LAYERS) | self.head()
        for layer in range(self.TEXT_LAYERS):
            p = f"thinker.model.layers.{layer}.mlp"
            for name in ["gate_proj", "up_proj", "down_proj"]:
                del t[f"{p}.{name}.weight"]
                shape = (HIDDEN, self.EXPERT_FF) if name == "down_proj" else (self.EXPERT_FF, HIDDEN)
                t |= {f"{p}.experts.{e}.{name}.weight": rand(*shape, std=0.3) for e in range(self.EXPERTS)}
            t[f"{p}.gate.weight"] = rand(self.EXPERTS, HIDDEN, std=0.5)
        sound = self.AUDIO_WIDTH
        t |= self.audio_layers(audio, k_bias=True) | linear_weights(f"{audio}.proj1", sound, sound, std=0.3)
        t |= linear_weights(f"{audio}.proj2", HIDDEN, sound, std=0.3)
        t[f"{audio}.conv_out.weight"] = rand(sound, self.CONV * self.MELS // 8, std=0.2)
        for i, channels in [(1, 1), (2, self.CONV), (3, self.CONV)]:
            t |= {f"{audio}.conv2d{i}.weight": rand(self.CONV, channels, 3, 3, std=0.3),
                  f"{audio}.conv2d{i}.bias": rand(self.CONV, std=0.1)}
        t |= {f"{tower}.patch_embed.proj.weight": rand(width, 3, 2, self.PATCH, self.PATCH, std=0.05),
              f"{tower}.patch_embed.proj.bias": rand(width, std=0.1),
              f"{tower}.pos_embed.weight": rand(self.POSITIONS, width, std=0.5)}
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.blocks.{layer}"
            t |= layer_norm(f"{p}.norm1", width) | layer_norm(f"{p}.norm2", width)
            t |= linear_weights(f"{p}.attn.qkv", 3 * width, width, std=0.3)
            t |= linear_weights(f"{p}.attn.proj", width, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.linear_fc1", self.TOWER_FF, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.linear_fc2", width, self.TOWER_FF, std=0.3)
        # the last mergers norm the merged patches, the first each patch
        mergers = {f"{tower}.merger": width} | {f"{tower}.merger_list.{i}": merged for i in range(len(self.DEEPSTACK))}
        for merger, normed in mergers.items():
            t |= layer_norm(f"{merger}.ln_q", normed) | linear_weights(f"{merger}.mlp.0", merged, merged, std=0.2)
            t |= linear_weights(f"{merger}.mlp.2", HIDDEN, merged, std=0.2)
        return t

    def write_processor(self):
        super().write_processor([0.5] * 3, [0.5] * 3)
        (self.out / "generation_config.json").write_text(json.dumps(
            {"talker_max_new_tokens": 4096, "talker_repetition_penalty": 1.05, "talker_temperature": 0.9,
             "talker_top_k": 50, "talker_top_p": 1.0}) + "\n")
        # published without a `tokenizer.json`
        tokenizer = self.read("tokenizer.json")
        (self.out / "tokenizer.json").unlink()
        added = {token["id"]: token["content"] for token in tokenizer["added_tokens"]}
        vocab = {name: i for name, i in tokenizer["model"]["vocab"].items()}
        (self.out / "vocab.json").write_text(json.dumps(vocab))
        (self.out / "merges.txt").write_text("\n".join(["#version: 0.2", *tokenizer["model"]["merges"]]) + "\n")
        flags = {"lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True}
        self.edit_tokenizer_config(add_bos_token=False, added_tokens_decoder={str(i): {"content": name} | flags for i, name in added.items()})

    def model_mistakes(self):
        text, tower = self.model.model, self.model.audio_tower
        return {
            "features for the first decoder layer alone": lambda: patched(
                text, "_deepstack_process", lambda _: lambda states, *_: states),
            "a clip attended as a whole": lambda: patched(
                tower, "n_window_infer", lambda window: 4 * window),
            "CLIP's normalization": lambda: patched(self.processor.image_processor, "image_std", lambda _: CLIP_STD),
        }


class MimoV2Omni(Omni):
    """V2.5's and V2.6's own code, beside a copy of vLLM's `processors/mimo_v2_omni.py`, which their authors wrote."""

    SPECIALS = {"<|begin|>": "<|im_start|>", "<|end|>": "<|im_end|>", "<|pad|>": "<|audio_pad|>",
                "[gMASK]": "<|mimo_audio_start|>", "<|user|>": "<|mimo_audio_end|>", "<|observation|>": "<|image_pad|>"}
    ADDED = ["<|video_pad|>", "<|vision_start|>", "<|vision_end|>", "<|mimo_video_start|>", "<|mimo_video_end|>"]
    MEDIA = ["<|image_pad|>", "<|audio_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>",
             "<|mimo_audio_start|>", "<|mimo_audio_end|>", "<|mimo_video_start|>", "<|mimo_video_end|>"]
    GGUF_PRE = "qwen2"
    PATCH, TOWER_HEAD_DIM, TOWER_LAYERS = 16, 64, 6
    SAMPLE_RATE, MELS = 24000, 32
    HISS = 0.1
    # one that shrinks by a third to a token across, and one smaller than a token
    IMAGES = [(47, 290), (260, 180), (20, 50)]
    # one shorter than a segment of the codec, and one of two
    CLIPS = [(16800, 0), (60000, 1), (60000, 2)]
    VIDEOS = [{"size": (120, 90), "frames": 5, "sound": None}, {"size": (100, 130), "frames": 6, "sound": 1},
              # shorter than its sound
              {"size": (100, 130), "frames": 3, "sound": 2}]
    CHATS = Omni.CHATS + [[("user", [("image", 2), ("video", 2)], "And now?")]]
    CODEBOOKS, SEGMENT = [32, 32, 16, 8], 200
    TEMPLATE = r"""{%- macro render_value(value) -%}
    {%- if value is string -%}
        {{- value -}}
    {%- else -%}
        {{- value | tojson(ensure_ascii=False) -}}
    {%- endif -%}
{%- endmacro -%}

{%- macro render_content(message_content) -%}
    {%- if message_content is string -%}
        {{- message_content -}}
    {%- elif message_content is iterable -%}
        {%- for part in message_content -%}
            {%- if part is not mapping -%}
                {{- part -}}
            {%- elif part['type'] == 'image' or 'image' in part or 'image_url' in part -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif part['type'] == 'audio' or part['type'] == 'input_audio' or 'audio' in part or 'audio_url' in part or 'input_audio' in part -%}
                {{- '<|mimo_audio_start|><|audio_pad|><|mimo_audio_end|>' -}}
            {%- elif part['type'] == 'video' or 'video' in part or 'video_url' in part -%}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
            {%- elif 'text' in part -%}
                {{- part['text'] -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}

{%- macro render_tools(tools) -%}
    {{- 'You are provided with the following tools:\n\n<tools>' -}}
    {%- for tool in tools -%}
        {{- '\n' ~ (tool | tojson(ensure_ascii=False)) -}}
    {%- endfor -%}
    {{- '\n</tools>' -}}
{%- endmacro -%}

{%- macro render_tool_calls(tool_calls) -%}
    {%- for tool_call in tool_calls -%}
        {%- if tool_call.function is defined -%}
            {%- set tool_call = tool_call.function -%}
        {%- elif tool_call.custom is defined -%}
            {%- set tool_call = tool_call.custom -%}
        {%- endif -%}
        {{- '<tool_call><function=' ~ tool_call.name ~ '>' -}}
        {%- if tool_call.input is defined and tool_call.input is string -%}
            {{- tool_call.input -}}
        {%- elif tool_call.arguments -%}
            {%- if tool_call.arguments is string -%}
                {{- tool_call.arguments -}}
            {%- else -%}
                {%- for args_name, args_value in tool_call.arguments | items -%}
                    {{- '<parameter=' ~ args_name ~ '>' ~ render_value(args_value) ~ '</parameter>' -}}
                {%- endfor -%}
            {%- endif -%}
        {%- endif -%}
        {{- '</function></tool_call>' -}}
    {%- endfor -%}
{%- endmacro -%}

{%- macro render_assistant_message(message) -%}
    {%- set content = render_content(message.content) -%}
    {%- set reasoning = message.reasoning_content if message.reasoning_content is string else '' -%}
    {{- '<|im_start|>assistant\n<think>' ~ reasoning ~ '</think>' ~ content -}}
    {%- if message.tool_calls is defined and message.tool_calls is iterable and message.tool_calls | length > 0 -%}
        {{- render_tool_calls(message.tool_calls) -}}
    {%- endif -%}
    {{- '<|im_end|>' -}}
{%- endmacro -%}


{%- if tools is defined and tools is iterable and tools | length > 0 -%}
    {{- '<|im_start|>system\n' ~ render_tools(tools) ~ '<|im_end|>' -}}
{%- endif -%}

{%- for message in messages -%}
    {%- if message.role == 'assistant' -%}
        {{- render_assistant_message(message) -}}
    {%- else -%}
        {%- set body = render_content(message.content) -%}
        {{- '<|im_start|>' ~ message.role ~ '\n' ~ body -}}
        {%- if message.tools is defined and message.tools is iterable and message.tools | length > 0 -%}
            {%- if body -%}
                {{- '\n\n' -}}
            {%- endif -%}
            {{- render_tools(message.tools) -}}
        {%- endif -%}
        {{- '<|im_end|>' -}}
    {%- endif -%}
{%- endfor -%}

{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- if enable_thinking is false -%}
        {{- '<think></think>' -}}
    {%- endif -%}
{%- endif -%}
"""

    def config(self):
        text = {key: value for key, value in published_tiny.MIMO_V2.items() if key != "auto_map"}
        ids = {"image_token_id": "<|image_pad|>", "video_token_id": "<|video_pad|>",
               "vision_start_token_id": "<|vision_start|>", "vision_end_token_id": "<|vision_end|>"}
        spoken = {"audio_token_id": "<|audio_pad|>", "audio_start_token_id": "<|mimo_audio_start|>",
                  "audio_end_token_id": "<|mimo_audio_end|>"}
        filmed = {"video_start_token_id": "<|mimo_video_start|>", "video_end_token_id": "<|mimo_video_end|>"}
        numbered = lambda names: {key: self.token(name) for key, name in names.items()}
        end, pad = self.token("<|im_end|>"), self.token("<|endoftext|>")
        books = len(self.CODEBOOKS)
        return text | numbered(ids | spoken) | {
            "bos_token_id": None, "eos_token_id": end, "pad_token_id": pad, "num_nextn_predict_layers": 3,
            "audio_config": {
                "add_post_norm": True, "audio_channels": books, "audio_segment_size": self.SEGMENT, "group_size": 4,
                "input_full_attention": True, "input_local_attn_heads": 2, "input_local_dim": self.AUDIO_WIDTH,
                "input_local_head_dim": 16, "input_local_hidden_dropout": 0.0, "input_local_intermediate_size": 48,
                "input_local_layers": 2, "out_hidden_size": text["hidden_size"], "partial_rotary_factor": 1.0,
                "projection_layers": 2, "rope_theta": 640000, "speech_vocab_size": "40", "speech_zeroemb_idx": "32"},
            "processor_config": numbered(ids | spoken | filmed) | {
                "audio_avg_pooler": 2, "audio_channels": books, "audio_fmax": None, "audio_fmin": 0,
                "audio_group_size": 4, "audio_hop_length": 240, "audio_input_id_per_second": 25.0,
                "audio_kernel_size": 3, "audio_n_mels": self.MELS, "audio_nfft": 960,
                "audio_sampling_rate": self.SAMPLE_RATE, "audio_segment_size": self.SEGMENT, "audio_stride_size": 2,
                "audio_window_size": 960, "audio_zeroemb_idx": [32] * books, "fps": 1.0, "image_max_pixels": 8388608,
                "image_min_pixels": 8192, "max_frames": 3600, "merge_size": 2, "min_frames": None, "num_frames": None,
                "pad_token_id": pad, "patch_size": self.PATCH, "rope_type": "rope", "temporal_compression_ratio": 1,
                "temporal_patch_size": 2, "use_per_grid_t_timestamps": False, "use_video_timestamps": True,
                "video_audio_interleave_length": 0.0, "video_max_pixels": 8388608, "video_min_pixels": 8192,
                "video_process_num_threads": 16, "video_tokens_per_second": 2, "video_total_max_pixels": 268435456},
            "vision_config": {
                "depth": self.TOWER_LAYERS, "fullatt_block_indexes": [0, 5], "hidden_act": "silu",
                "hidden_size": self.WIDTH, "in_chans": 3, "intermediate_size": self.TOWER_FF, "num_heads": 4,
                "num_key_value_heads": 2, "num_query_groups": 2, "out_hidden_size": text["hidden_size"],
                "patch_size": self.PATCH, "spatial_merge_size": 2, "spatial_patch_size": self.PATCH,
                "temporal_patch_size": 2, "tokens_per_second": 2, "use_sink": True, "visual_token_window_size": 64,
                "vit_window_attn_types": [-1, 0, 1, 1, 1, -1], "window_size": 128},
        }

    def codec_config(self):
        return {
            "max_audio_seconds": 300, "stride_size": 2, "avg_pooler": 2, "d_model": self.AUDIO_WIDTH,
            "scale_embedding": False, "kernel_size": 3, "activation_function": "gelu", "encoder_layers": 4,
            "encoder_skip_layer_id": 3, "encoder_attention_heads": 2, "encoder_ffn_dim": 48, "encoder_causal": True,
            "encoder_attn_window_size": [16, 0], "decoder_layers": 1, "decoder_attention_heads": 2,
            "decoder_ffn_dim": 48, "decoder_kernel_size": 3, "decoder_stride_size": 2, "decoder_causal": True,
            "decoder_attn_window_size": [16, 0], "nfft": 960, "n_mels": self.MELS, "sampling_rate": self.SAMPLE_RATE,
            "hop_length": 240, "window_size": 960, "vocoder_padding": "same", "fmin": 0, "fmax": None,
            "num_quantizers": len(self.CODEBOOKS), "codebook_size": self.CODEBOOKS, "threshold_ema_dead_code": 2,
            "position_embedding_type": "rope", "rope_theta": 10000, "rope_type": "default", "ln_type": "LayerNorm",
            "use_istft_only": True, "hybrid_attention": True, "hybrid_block_size": 8, "swa_per_block": 2}

    def codec_weights(self):
        width, encoder, t = self.AUDIO_WIDTH, "encoder", {}
        for layer in range(4):
            p = f"{encoder}.layers.{layer}"
            for name in ["q_proj", "k_proj", "v_proj", "out_proj"]:
                t |= linear_weights(f"{p}.self_attn.{name}", width, width, std=0.3)
            del t[f"{p}.self_attn.k_proj.bias"]
            t |= linear_weights(f"{p}.fc1", 48, width, std=0.3) | linear_weights(f"{p}.fc2", width, 48, std=0.3)
            t |= layer_norm(f"{p}.self_attn_layer_norm", width) | layer_norm(f"{p}.final_layer_norm", width)
        for i, size in enumerate(self.CODEBOOKS):
            book = f"{encoder}.quantizer.vq.layers.{i}._codebook"
            embed = rand(size, width, std=0.8 / (i + 1))
            t |= {f"{book}.embed": embed, f"{book}.embed_avg": embed.clone(), f"{book}.cluster_size": torch.ones(size),
                  f"{book}.inited": torch.ones(1)}
        return t | layer_norm(f"{encoder}.layer_norm", width) | layer_norm(f"{encoder}.down_sample_norm", width) | {
            f"{encoder}.conv1.weight": rand(width, self.MELS, 3, std=0.1), f"{encoder}.conv1.bias": rand(width, std=0.1),
            f"{encoder}.conv2.weight": rand(width, width, 3, std=0.3), f"{encoder}.conv2.bias": rand(width, std=0.1),
            f"{encoder}.down_sample_layer.0.weight": rand(width, width, 2, std=0.3),
            # the half that speaks, which nothing here reads
            "decoder.dconv1.conv.weight": rand(width, width, 2)}

    def weights(self):
        config, width, merged, tower = self.config(), self.WIDTH, 4 * self.WIDTH, "visual"
        hidden = config["hidden_size"]
        t = published_tiny.mimo_v2_weights(config)
        t["lm_head.weight"] *= 2
        # a media token in an answer would have no input
        for name in self.MEDIA:
            t["lm_head.weight"][self.token(name)] = 0
        t[f"{tower}.patch_embed.proj.weight"] = rand(width, 3, 2, self.PATCH, self.PATCH, std=0.06)
        heads, kv_heads = (config["vision_config"][key] * self.TOWER_HEAD_DIM for key in ["num_heads", "num_key_value_heads"])
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.blocks.{layer}"
            t |= linear_weights(f"{p}.attn.qkv", heads + 2 * kv_heads, width, std=0.2)
            t |= linear_weights(f"{p}.attn.proj", width, heads, std=0.2)
            t |= linear_weights(f"{p}.mlp.gate_proj", self.TOWER_FF, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.up_proj", self.TOWER_FF, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.down_proj", width, self.TOWER_FF, std=0.3)
            t |= {f"{p}.norm{i}.weight": norm(width) for i in (1, 2)}
            if layer not in config["vision_config"]["fullatt_block_indexes"]:
                t[f"{p}.attn.sinks"] = 3 + rand(4)
        t |= {f"{tower}.merger.ln_q.weight": norm(width), f"{tower}.merger.mlp.0.weight": rand(merged, merged, std=0.2),
              f"{tower}.merger.mlp.2.weight": rand(hidden, merged, std=0.2)}
        sound, stack = self.AUDIO_WIDTH, "audio_encoder.input_local_transformer"
        t |= {f"speech_embeddings.{i}.weight": rand(40, sound, std=0.5) for i in range(len(self.CODEBOOKS))}
        for layer in range(2):
            p = f"{stack}.layers.{layer}"
            for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                t |= linear_weights(f"{p}.self_attn.{name}", sound, sound, std=0.3)
            del t[f"{p}.self_attn.o_proj.bias"]
            t |= {f"{p}.mlp.gate_proj.weight": rand(48, sound, std=0.3), f"{p}.mlp.up_proj.weight": rand(48, sound, std=0.3),
                  f"{p}.mlp.down_proj.weight": rand(sound, 48, std=0.3), f"{p}.input_layernorm.weight": norm(sound),
                  f"{p}.post_attention_layernorm.weight": norm(sound)}
        return t | {f"{stack}.norm.weight": norm(sound),
                    "audio_encoder.projection.mlp.0.weight": rand(16 * sound, 4 * sound, std=0.1),
                    "audio_encoder.projection.mlp.2.weight": rand(hidden, 16 * sound, std=0.1)}

    def stored(self, name, tensor):
        return tensor.float() if ".mlp.gate." in name else tensor.to(torch.bfloat16)

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps({
            "min_pixels": 8192, "max_pixels": 8388608, "patch_size": self.PATCH, "temporal_patch_size": 2,
            "merge_size": 2, "image_mean": IMAGENET_MEAN, "image_std": IMAGENET_STD,
            "image_processor_type": "Qwen2VLImageProcessor", "processor_class": "Qwen2_5_VLProcessor"}, indent=1) + "\n")
        (self.out / "chat_template.jinja").write_text(self.TEMPLATE)
        (self.out / "generation_config.json").write_text(json.dumps({
            "do_sample": False, "eos_token_id": self.ends(), "max_new_tokens": 2048, "temperature": 1.0,
            "top_p": 0.95}) + "\n")
        self.edit_tokenizer_config(bos_token=None, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   tokenizer_class="Qwen2Tokenizer", add_bos_token=False)
        codec = self.out / "audio_tokenizer"
        codec.mkdir(exist_ok=True)
        (codec / "config.json").write_text(json.dumps(self.codec_config(), indent=1) + "\n")
        weights = {name: t.bfloat16().float().contiguous() for name, t in self.codec_weights().items()}
        save_file(weights, codec / "model.safetensors", metadata={"format": "pt"})

    def ends(self):
        return [self.token("<|endoftext|>"), self.token("<|im_end|>")]

    def stops(self):
        return self.ends()

    @contextmanager
    def text_source(self, llama):
        sys.path[:0] = [str(llama), str(llama / "gguf-py")]
        published_tiny.patch_mimo_converter(published_tiny.MIMO_MTP_LAYERS)
        yield self.out

    def as_gguf(self):
        """llama.cpp's converter leaves out the length of a segment, a minute in every published file."""
        return patched(self.model.audio_encoder, "audio_segment_size", lambda _: 6000)

    def load(self, dtype=torch.float32, device="cpu"):
        from transformers import AutoTokenizer
        from transformers.initialization import no_init_weights

        self.modeling = published("mimo_code", self.remote, "modeling_mimo_v2")
        self.processing = published("mimo_code", self.remote, "mimo_v2_omni")
        published_tiny.restore_default_rope_init()
        published_tiny.rename_mask_arguments(self.modeling)
        config = self.modeling.MiMoV2Config(**self.read("config.json"))
        config._attn_implementation = "eager"
        with no_init_weights():
            self.model = self.modeling.MiMoV2ForCausalLM(config)
        weights = load_file(self.out / "model.safetensors")
        weights = {name: value for name, value in weights.items() if not name.startswith("model.mtp.")}
        info = self.model.load_state_dict(weights, strict=False)
        # the class has biases there that the published files lack
        merger = self.model.visual.merger
        biases = [f"visual.merger.{name}.bias" for name in ["ln_q", "mlp.0", "mlp.2"]]
        for part in [merger.ln_q, merger.mlp[0], merger.mlp[2]]:
            torch.nn.init.zeros_(part.bias)
        unused = "audio_encoder.input_local_transformer.embed_tokens.weight"
        assert info.missing_keys == [*biases, unused] and not info.unexpected_keys, info
        self.model.to(device, dtype).eval()
        self.model.load_audio_tokenizer(self.out / "audio_tokenizer", dtype=dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        self.processor = self.processing.MiMoOmniProcessor.from_hf_config(
            self.tokenizer, types.SimpleNamespace(**self.read("config.json")))
        # its wrapper drops the sizes that are not the published ones
        core, mel = self.processor.mimo_processor, self.codec_config()
        core._mel_spec_kwargs["n_mels"] = mel["n_mels"]
        self.image_token = self.token(self.MEDIA[0])

    def video(self, i):
        video = self.VIDEOS[i]
        frames = torch.from_numpy(footage(video["size"], video["frames"])).permute(0, 3, 1, 2)
        times = torch.arange(video["frames"], dtype=torch.float64) / 2
        return (frames, times), None if video["sound"] is None else self.clip(video["sound"])

    def inputs(self, turns, images):
        text = self.tokenizer.apply_chat_template(self.messages(turns, images), tokenize=False,
                                                  add_generation_prompt=True)
        media = [item for _, shown, _ in turns for item in shown]
        waveform = lambda clip: (torch.from_numpy(clip), self.SAMPLE_RATE)
        videos = [self.video(i) for kind, i in media if kind == "video"]
        heard = [self.processing.VideoAudioInput(video=film, audio=waveform(clip)) for film, clip in videos if clip is not None]
        out = self.processor(
            text=text, images=[images[i] for kind, i in media if kind == "image"],
            videos=[film for film, clip in videos if clip is None],
            audio=[waveform(self.clip(i)) for kind, i in media if kind == "audio"], video_audio=heard, return_tensors="pt")
        inputs = {"input_ids": out["input_ids"].reshape(1, -1)}
        names = {"pixel_values": "pixel_values", "image_grid_thw": "image_grid_thw",
                 "pixel_values_videos": "video_pixel_values", "video_grid_thw": "video_grid_thw"}
        inputs |= {name: out[theirs].long() if "grid" in name else out[theirs] for theirs, name in names.items() if theirs in out}
        hear = lambda mel: self.model.audio_encoder.get_audio_feature(
            [mel], self.model.speech_embeddings, self.model.audio_tokenizer.encoder)
        clips, films = iter(out.get("audio_features", [])), iter(out.get("va_audio_features", []))
        with torch.no_grad():
            # a video's sound may outlast it
            sounds = [hear(next(clips)) if kind == "audio" else hear(next(films))[: int(out["video_audio_seg_lens"].sum())]
                      for kind, i in media if kind == "audio" or kind == "video" and self.VIDEOS[i]["sound"] is not None]
        return inputs | ({"audio_embeds": torch.cat(sounds)} if sounds else {})

    answer = SmallVlm.answer

    def mistakes(self):
        visual, encoder = self.model.visual, self.model.audio_tokenizer.encoder
        every = lambda name, value: lambda: patched_all([block.attn for block in visual.blocks], name, value)

        def antialiased(run):
            return lambda *args, **kwargs: run(*args, antialias=True, **kwargs)

        return {
            "a clip heard in one segment": lambda: patched(self.model.audio_encoder, "audio_segment_size", lambda size: 100 * size),
            "a wider window in the codec": lambda: patched_all(
                [layer.self_attn for layer in encoder.layers], "window_size", lambda _: (-1, -1)),
            "the codec's skip left out": lambda: patched(encoder, "skip_layer_idx", lambda _: None),
            "groups of codes read forwards": lambda: patched(self.model.audio_encoder, "input_full_attention", lambda _: False),
            "windows as wide as the image": every("window_size", lambda _: -1),
            "no sinks": every("sinks", lambda _: None),
            "every layer by rows": lambda: patched(visual, "vit_window_attn_types", lambda kinds: [0] * len(kinds)),
            "an antialiased resize": lambda: patched(self.processing.F, "interpolate", antialiased),
            "CLIP's normalization": lambda: patched(self.processing, "_mean_std_cache", lambda _: {
                "cpu": tuple(255 * torch.tensor(row).view(1, -1, 1, 1) for row in (CLIP_MEAN, CLIP_STD))}),
        }


class MuseSpark(Omni):
    """Transformers' classes, resizing with Pillow; the template without its date and what it says of tools."""

    SPECIALS = {"<|begin|>": "<|begin_of_text|>", "<|end|>": "<|end_of_text|>", "<|pad|>": "<|finetune_right_pad|>",
                "[gMASK]": "<|eom|>", "<|user|>": "<|eot|>", "<|endoftext|>": "<|start|>",
                "<|observation|>": "<|message|>"}
    ADDED = ["<|audio|>", "<|image_start|>", "<|image_end|>", "<|vid_start|>", "<|vid_end|>",
             "<|vid_frame_separator|>", "<|video|>", "<|patch|>", "<|soft_audio_start|>", "<|soft_audio_end|>"]
    VOCAB = len(llama_cpp.SPECIALS) + 256 + len(llama_cpp.MERGES) + len(ADDED)
    GGUF_PRE = "gpt-4o"
    UNREAD = ()
    SAMPLE_RATE, HISS = 24000, 0.1
    # one of a single token, and one that ends on a token's edge
    CLIPS = [(1100, 0), (19200, 1), (30001, 2)]
    # five frames are read as four, the last one among them
    VIDEOS = [{"size": (120, 90), "frames": 5, "sound": None}, {"size": (100, 130), "frames": 6, "sound": None}]
    LAYERS, TOWER_LAYERS, WINDOW = 5, 5, 12
    MOE_HIDDEN, MOE_FF, EXPERTS = 32, 24, 6
    AUDIO_WIDTHS, AUDIO_DEPTHS, ADAPTER = [8, 16, 24, 32], [2, 1, 1, 2], 48
    TEMPLATE = r"""{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is not none -%}
        {%- for part in content -%}
            {%- set part_type = part.get('type', '') -%}
            {%- if part_type in ['image', 'input_image', 'image_url'] -%}
                {{- '<|patch|>' -}}
            {%- elif part_type in ['video', 'input_video', 'video_url'] -%}
                {{- '<|video|>' -}}
            {%- elif part_type in ['audio', 'input_audio', 'audio_url'] -%}
                {{- '<|audio|>' -}}
            {%- elif part_type in ['text', 'input_text', 'output_text'] -%}
                {{- part.get('text', '') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}

{{- bos_token -}}
{%- for message in messages -%}
    {%- if message['role'] == 'assistant' -%}
        {{- '<|start|>assistant to=user<|message|>' -}}
    {%- else -%}
        {{- '<|start|>' + message['role'] + '<|message|>' -}}
    {%- endif -%}
    {{- render_content(message['content']) -}}
    {{- '<|eot|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start|>assistant' -}}
{%- endif -%}
"""

    def config(self):
        # full attention without a rotation at every fourth layer from the last
        full = [(self.LAYERS - 1 - layer) % 4 == 0 for layer in range(self.LAYERS)]
        return {
            "architectures": ["MuseSparkForConditionalGeneration"], "dtype": "bfloat16", "model_type": "muse_spark",
            "audio_config": {
                "conv_kernel_size": 7, "depths": self.AUDIO_DEPTHS, "hidden_act": "gelu",
                "hidden_sizes": self.AUDIO_WIDTHS, "initializer_range": 0.02, "mlp_ratio": 4.0,
                "model_type": "muse_spark_audio", "num_hidden_layers": 4, "out_hidden_size": HIDDEN,
                "patch_sizes": [16, 6, 5, 4], "rms_norm_eps": 1e-06},
            "audio_token_id": self.token("<|audio|>"), "image_token_id": self.token("<|patch|>"),
            "video_token_id": self.token("<|video|>"), "out_hidden_size": 4 * self.WIDTH,
            "projector_hidden_act": "gelu", "projector_hidden_size": self.ADAPTER,
            "text_config": {
                "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": self.token("<|begin_of_text|>"),
                "eos_token_id": self.token("<|end_of_text|>"), "final_logit_softcapping": 20.0, "head_dim": HEAD_DIM,
                "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": FF,
                "layer_rope_theta": [0 if whole else 500000.0 for whole in full],
                "layer_types": ["full_attention" if whole else "sliding_attention" for whole in full],
                "max_position_embeddings": 4096, "mlp_layer_types": ["sparse"] * self.LAYERS,
                "model_type": "muse_spark_text", "moe_hidden_size": self.MOE_HIDDEN,
                "moe_intermediate_size": self.MOE_FF, "num_attention_heads": HEADS, "num_experts_per_tok": 2,
                "num_hidden_layers": self.LAYERS, "num_key_value_heads": KV_HEADS, "num_local_experts": self.EXPERTS,
                "num_shared_experts": 0, "output_multiplier": 0.17677669529663687,
                "pad_token_id": self.token("<|finetune_right_pad|>"), "post_norm_eps": 1e-08,
                "qk_scale_factor": 5.4730064863875, "residual_gate_temperature": 0.3, "rms_norm_eps": 1e-05,
                "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "routed_scaling_factor": 1.0,
                "sliding_window": self.WINDOW, "tie_word_embeddings": False, "use_cache": True,
                "vocab_size": self.VOCAB},
            "vision_config": {
                "hidden_act": "gelu", "hidden_size": self.WIDTH, "intermediate_size": self.TOWER_FF,
                "layer_norm_eps": 1e-05,
                "layer_types": ["window_attention"] * 3 + ["full_attention"] * 2,
                "max_position_embeddings": 1024, "merge_size": 2, "model_type": "muse_spark_vision",
                "num_attention_heads": self.TOWER_HEADS, "num_hidden_layers": self.TOWER_LAYERS,
                "patch_size": self.PATCH, "patch_temporal": 2, "pos_emb_height": 32, "pos_emb_width": 32,
                "rope_parameters": {"rope_theta": 10000, "rope_type": "axial"}},
        }

    def weights(self):
        shift = lambda size: 0.2 * torch.randn(size)
        text, heads, kv_heads = "model.language_model", HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
        t = {"lm_head.weight": rand(self.VOCAB, HIDDEN, std=2.0), f"{text}.norm.weight": norm(HIDDEN),
             f"{text}.embed_tokens.weight": rand(self.VOCAB, HIDDEN, std=0.02)}
        # a media token in an answer would have no input
        for name in self.ADDED:
            t["lm_head.weight"][self.token(name)] = 0
        for layer in range(self.LAYERS):
            p = f"{text}.layers.{layer}"
            shapes = {"q": (heads, HIDDEN), "k": (kv_heads, HIDDEN), "v": (kv_heads, HIDDEN), "o": (HIDDEN, heads),
                      "gate": (heads, HIDDEN)}
            t |= {f"{p}.self_attn.{name}_proj.weight": rand(*shape, std=0.3) for name, shape in shapes.items()}
            t |= {f"{p}.{name}_layernorm.weight": shift(HIDDEN)
                  for name in ["input", "pre_feedforward", "post_feedforward"]}
            # gates that let less in keep a 16-bit run near a 32-bit one
            t |= {f"{p}.post_{name}_residual_gate.gate": 0.2 * torch.randn(HIDDEN) - 0.4
                  for name in ["attention", "feedforward"]}
            experts = f"{p}.mlp.experts"
            t |= {f"{p}.mlp.gate.weight": rand(self.EXPERTS, HIDDEN, std=1.0),
                  f"{p}.mlp.gate.e_score_correction_bias": 0.2 * torch.randn(self.EXPERTS),
                  f"{p}.mlp.pre_expert_proj.weight": rand(self.MOE_HIDDEN, HIDDEN, std=0.3),
                  f"{p}.mlp.pre_expert_norm.weight": shift(self.MOE_HIDDEN),
                  f"{p}.mlp.post_expert_proj.weight": rand(HIDDEN, self.MOE_HIDDEN, std=0.3),
                  f"{experts}.gate_up_proj": rand(self.EXPERTS, 2 * self.MOE_FF, self.MOE_HIDDEN, std=0.3),
                  f"{experts}.down_proj": rand(self.EXPERTS, self.MOE_HIDDEN, self.MOE_FF, std=0.3),
                  f"{experts}.post_expert_norm.weight": shift(self.MOE_HIDDEN)}
        return t | self.vision_weights() | self.audio_weights()

    def vision_weights(self):
        tower, width, merged = "model.vision_tower", self.WIDTH, 4 * self.WIDTH
        patches = f"{tower}.patch_embedder"
        t = {f"{patches}.patch_embedding.weight": rand(width, 6 * self.PATCH ** 2, std=0.015),
             f"{patches}.position_embedding_table.weight": rand(32 * 32, width, std=0.5),
             "model.vision_adapter.fc1.weight": rand(self.ADAPTER, merged, std=0.2),
             "model.vision_adapter.fc2.weight": rand(self.ADAPTER, self.ADAPTER, std=0.2),
             "model.vision_projection.weight": rand(HIDDEN, self.ADAPTER, std=0.2)}
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.layers.{layer}"
            for name in ["q_proj", "k_proj", "v_proj", "proj"]:
                t |= linear_weights(f"{p}.attn.{name}", width, width, std=0.16)
            t |= linear_weights(f"{p}.mlp.fc1", self.TOWER_FF, width, std=0.12)
            t |= linear_weights(f"{p}.mlp.fc2", width, self.TOWER_FF, std=0.12)
            t |= layer_norm(f"{p}.norm1", width) | layer_norm(f"{p}.norm2", width)
        return t | layer_norm(f"{tower}.ln_pre", width) | layer_norm(f"{tower}.ln_post", width)

    def audio_weights(self):
        tower, before, t = "model.audio_tower", 1, {}
        for stage, (patch, width, depth) in enumerate(zip([16, 6, 5, 4], self.AUDIO_WIDTHS, self.AUDIO_DEPTHS)):
            p = f"{tower}.layers.{stage}"
            t |= linear_weights(f"{p}.patch_embedder.proj", width, patch * before, std=0.5)
            t[f"{p}.patch_embedder.norm.weight"] = norm(width)
            for block in range(depth):
                b = f"{p}.conv_blocks.{block}"
                t |= {f"{b}.conv.weight": rand(width, 1, 7, std=0.4), f"{b}.conv.bias": rand(width, std=0.1),
                      f"{b}.norm.weight": norm(width)}
                t |= linear_weights(f"{b}.mlp.fc1", 4 * width, width, std=0.3)
                t |= linear_weights(f"{b}.mlp.fc2", width, 4 * width, std=0.3)
            before = width
        return t | linear_weights(f"{tower}.proj", HIDDEN, before, std=0.3) | {
            f"{tower}.norm.weight": norm(before), f"{tower}.post_proj_norm.weight": 5 * norm(HIDDEN)}

    def write_processor(self):
        frames = {"do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "do_resize": True,
                  "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "merge_size": 2, "patch_size": self.PATCH,
                  "resample": 1, "rescale_factor": 0.00392156862745098, "temporal_patch_size": 2}
        (self.out / "processor_config.json").write_text(json.dumps({
            "feature_extractor": {
                "feature_extractor_type": "MuseSparkFeatureExtractor", "feature_size": 1, "padding_side": "right",
                "padding_value": 0.0, "return_attention_mask": True, "samples_per_token": 1920,
                "sampling_rate": self.SAMPLE_RATE},
            "image_processor": frames | {"image_processor_type": "MuseGlimmerImageProcessor", "max_image_tokens": 4096},
            "processor_class": "MuseSparkProcessor",
            "video_processor": frames | {
                "do_sample_frames": True, "fps": 2.0, "frame_timestamp_format": "Time: {timestamp:.2f}s",
                "max_video_frame_tokens": 256, "num_frames": 600, "return_metadata": True,
                "video_processor_type": "MuseGlimmerVideoProcessor"}}, indent=1) + "\n")
        (self.out / "chat_template.jinja").write_text(self.TEMPLATE)
        (self.out / "generation_config.json").write_text(json.dumps({
            "bos_token_id": self.token("<|begin_of_text|>"), "eos_token_id": self.stops(),
            "pad_token_id": self.token("<|finetune_right_pad|>"), "do_sample": False}) + "\n")
        self.edit_tokenizer_config(bos_token="<|begin_of_text|>", eos_token="<|end_of_text|>",
                                   pad_token="<|finetune_right_pad|>", extra_special_tokens={})

    def stops(self):
        return [self.token("<|end_of_text|>"), self.token("<|eot|>")]

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer
        from transformers.models.muse_glimmer import image_processing_muse_glimmer, video_processing_muse_glimmer
        from transformers.models.muse_spark import (feature_extraction_muse_spark, modeling_muse_spark,
                                                    processing_muse_spark)

        self.modeling = modeling_muse_spark
        self.load_model(self.modeling.MuseSparkForConditionalGeneration, dtype, device, **kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        settings = self.read("processor_config.json")
        images, videos, sounds = (
            {k: v for k, v in settings[key].items() if not k.endswith("_type")}
            for key in ["image_processor", "video_processor", "feature_extractor"])

        def pillow(_, images=None, size=None, image=None, **kwargs):
            stack = images if image is None else image
            whole = [Image.fromarray(frame.permute(1, 2, 0).byte().numpy()) for frame in stack.flatten(0, -4)]
            resized = [frame.resize((size.width, size.height), Image.Resampling.LANCZOS) for frame in whole]
            frames = torch.stack([torch.from_numpy(np.array(frame)).permute(2, 0, 1) for frame in resized])
            return frames.unflatten(0, stack.shape[:-3])

        image_processor = image_processing_muse_glimmer.MuseGlimmerImageProcessor(**images)
        video_processor = video_processing_muse_glimmer.MuseGlimmerVideoProcessor(**videos)
        for processor in [image_processor, video_processor]:
            type(processor).__mro__[1].resize = pillow
        self.processor = processing_muse_spark.MuseSparkProcessor(
            image_processor, video_processor, self.tokenizer,
            feature_extraction_muse_spark.MuseSparkFeatureExtractor(**sounds), chat_template=self.TEMPLATE)
        self.image_token = self.token("<|patch|>")

    def inputs(self, turns, images):
        from transformers.video_utils import VideoMetadata

        text = self.processor.apply_chat_template(self.messages(turns, images), tokenize=False,
                                                  add_generation_prompt=True)
        media = [item for _, shown, _ in turns for item in shown]
        clips = [self.clip(i) for kind, i in media if kind == "audio"]
        videos = [torch.from_numpy(self.video(i)[0]).permute(0, 3, 1, 2) for kind, i in media if kind == "video"]
        filmed = [VideoMetadata(total_num_frames=len(video), fps=2.0) for video in videos]
        given = {"images": [images[i] for kind, i in media if kind == "image"], "videos": videos, "audio": clips}
        inputs = self.processor(text=[text], return_tensors="pt", add_special_tokens=False,
                                **{name: items for name, items in given.items() if items},
                                **({"sampling_rate": self.SAMPLE_RATE} if clips else {}),
                                **({"video_metadata": filmed} if videos else {}))
        kept = ["input_ids", "pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw",
                "input_values", "input_values_mask"]
        return {name: inputs[name] for name in kept if name in inputs}

    answer = SmallVlm.answer

    def mistakes(self):
        modeling, language, tower = self.modeling, self.model.model.language_model, self.model.model.audio_tower
        layers = language.layers
        table = modeling.get_vision_interpolation_indices_and_weights
        unswapped = lambda _: lambda grid, **kwargs: table(grid[:, [0, 2, 1]], **kwargs)
        rotated = lambda forward: lambda attention, hidden_states, position_embeddings=None, **kwargs: forward(
            attention, hidden_states, position_embeddings=position_embeddings or language.rotary_emb(
                hidden_states, torch.arange(hidden_states.shape[1])[None]), **kwargs)
        ends_only = lambda replace: lambda processor, media, **kwargs: replace(processor, media, **kwargs).replace(
            self.processor.video_sep_token, "")
        return {
            "images before the text": self.images_first,
            "embeddings as stored": lambda: patched(modeling.MuseSparkTextNormedEmbedding, "forward",
                                                    lambda _: torch.nn.Embedding.forward),
            "features as the towers leave them": lambda: patched(
                language.embed_tokens.embed_norm, "forward",
                lambda forward: lambda x: forward(x) if x.dim() == 3 else x),
            "no scale on the queries": lambda: patched_all([layer.self_attn for layer in layers], "qk_scale_factor",
                                                           lambda _: 1.0),
            "a rotation on every layer": lambda: patched(modeling.MuseSparkTextAttention, "forward", rotated),
            "heads without a norm": lambda: patched_all([layer.self_attn.o_norm for layer in layers], "forward",
                                                        lambda _: lambda x: x),
            "norms by the weight itself": lambda: patched(
                modeling.MuseSparkTextCenteredRMSNorm, "forward",
                lambda _: lambda norm, x: norm._norm(x.float()) * norm.weight),
            "a norm before its scale": lambda: patched(
                modeling.MuseSparkTextInputScaledRMSNorm, "forward",
                lambda _: lambda norm, x: norm._norm(x.float()) * (1 + norm.weight)),
            "experts without a norm": lambda: patched_all(
                [layer.mlp.experts.post_expert_norm for layer in layers], "forward", lambda _: lambda x: x),
            "a residual that keeps its size": lambda: patched(
                modeling.MuseSparkResidualGate, "forward", lambda _: lambda gate, residual, x: residual
                + torch.sigmoid(gate.gate / gate.temperature) * x),
            "gates without a temperature": lambda: patched_all(
                [gate for layer in layers for gate in (layer.post_attention_residual_gate,
                                                       layer.post_feedforward_residual_gate)],
                "temperature", lambda _: 1.0),
            "a router without its bias": lambda: patched_all([layer.mlp.gate for layer in layers],
                                                             "e_score_correction_bias", torch.zeros_like),
            "an unscaled router": lambda: patched_all([layer.mlp.gate for layer in layers], "output_multiplier",
                                                      lambda _: 1.0),
            "positions by rows": lambda: patched(modeling, "get_vision_interpolation_indices_and_weights", unswapped),
            "convolutions that see ahead": lambda: patched(
                modeling.MuseSparkAudioCausalConv1d, "forward", lambda _: lambda conv, x, _=None: conv._conv_forward(
                    torch.nn.functional.pad(x, (3, 3)), conv.weight, conv.bias)),
            "a convolution block without its input": lambda: patched_all(
                [block.mlp for stage in tower.layers for block in stage.conv_blocks], "forward",
                lambda forward: lambda x: 0 * x),
            "times to a tenth": lambda: patched(self.processor.video_processor, "frame_timestamp_format",
                                                lambda _: "Time: {timestamp:.1f}s"),
            "frames without separators": lambda: patched(type(self.processor), "replace_video_token", ends_only),
        }


class FakeVideos(types.ModuleType):
    """`decord` over a model's synthetic videos, whose paths are their numbers."""

    def __init__(self, videos, fps):
        super().__init__("decord")
        self.VideoReader = partial(self.Reader, videos, fps)

    class Reader:
        def __init__(self, videos, fps, path):
            video = videos[int(path)]
            self.fps, self.frames = fps, footage(video["size"], video["frames"])

        def __len__(self):
            return len(self.frames)

        def get_avg_fps(self):
            return self.fps

        def get_batch(self, indices):
            return types.SimpleNamespace(asnumpy=lambda: self.frames[indices])


class MageVl(SmallVlm):
    """Its published code runs with Transformers 5, and its processor with any video decoder."""

    # replaced in this order
    SPECIALS = {"<|begin|>": "<|im_start|>", "<|end|>": "<|im_end|>", "<|endoftext|>": "<|video_pad|>",
                "<|pad|>": "<|endoftext|>", "[gMASK]": "<|vision_start|>", "<|user|>": "<|vision_end|>",
                "<|observation|>": "<|image_pad|>"}
    GGUF_PRE = "qwen2"
    CODE, CLASS = "mage_vl", "MageVL"
    TEXT, TOWER = "model.language_model", "model.visual"
    # a head's half splits 4:6:6
    WIDTH, TOWER_HEADS, TOWER_LAYERS, TOWER_FF, PATCH = 64, 2, 3, 48, 16
    MIN_PIXELS, MAX_PIXELS = 3136, 40000
    FPS = 2.0
    # one that is sampled, one whose frames grow a little
    VIDEOS = [{"size": (64, 64), "frames": 12, "sampled": [0, 2, 3, 5, 6, 8, 9, 11]}, {"size": (120, 90), "frames": 5}]
    CHATS = [
        [("user", [], "Hello there")],
        [("user", [("image", 0)], "Read this.")],
        [("user", [("image", 1)], "What is here?"), ("assistant", [], "Two lines"),
         ("user", [("image", 0)], "And in this one?")],
        [("user", [("image", 2), ("image", 0)], LONG)],
        [("user", [("video", 0)], LONG)],
        [("user", [("video", 1)], "What is here?"), ("assistant", [], "Two lines"),
         ("user", [("image", 1)], "And in this one?")],
        [("user", [("image", 2), ("video", 1), ("video", 0)], LONG)],
        [("user", [("image", 2), ("image", 0)], ["First ", None, "and then", " this:", None, "What changed?"])],
        [("user", [("video", 1), ("image", 0), ("video", 0)],
          ["First ", None, "then this:", None, None, "What is new?"])],
    ]

    def text_config(self):
        return {
            "attention_bias": False, "attention_dropout": 0.0, "dtype": "bfloat16", "head_dim": HEAD_DIM,
            "hidden_act": "silu", "hidden_size": HIDDEN, "initializer_range": 0.02, "intermediate_size": FF,
            "layer_types": ["full_attention"] * LAYERS, "max_position_embeddings": 2048, "max_window_layers": LAYERS,
            "model_type": "qwen3", "num_attention_heads": HEADS, "num_hidden_layers": LAYERS,
            "num_key_value_heads": KV_HEADS, "rms_norm_eps": 1e-06, "sliding_window": None, "use_cache": True,
            "use_sliding_window": False, "vocab_size": VOCAB}

    def vision_config(self):
        return {
            "attention_dropout": 0.0, "frame_windows_size": 4, "hidden_act": "gelu", "hidden_size": self.WIDTH,
            "image_size": 448, "initializer_range": 0.02, "intermediate_size": self.TOWER_FF, "layer_norm_eps": 1e-06,
            "layer_norm_type": "layer_norm", "model_type": self.CODE, "num_attention_heads": self.TOWER_HEADS,
            "num_channels": 3, "num_hidden_layers": self.TOWER_LAYERS, "out_hidden_size": HIDDEN,
            "patch_size": self.PATCH, "rope_theta": 10000.0, "spatial_merge_size": 2, "temporal_patch_size": 1,
            "text_hidden_size": HIDDEN, "tokens_per_second": 1, "use_head": False}

    def token_ids(self):
        return {f"{name}_id": self.token(f"<|{piece}|>") for name, piece in {
            "image_token": "image_pad", "video_token": "video_pad", "vision_end_token": "vision_end",
            "vision_start_token": "vision_start"}.items()}

    def config(self):
        rope = {"rope_parameters": {"rope_theta": 5000000, "rope_type": "default"}}
        return {
            "architectures": ["MageVLForConditionalGeneration"], "bos_token_id": self.token("<|endoftext|>"),
            "dtype": "bfloat16", "eos_token_id": self.token("<|im_end|>"), "model_type": self.CODE,
            "text_config": self.text_config() | rope, "tie_word_embeddings": False,
            "vision_config": self.vision_config()} | self.token_ids()

    def weights(self):
        width, tower = self.WIDTH, self.TOWER
        t = decoder_weights(self.TEXT, qk_norm=True) | {"lm_head.weight": rand(VOCAB, HIDDEN, std=0.3)}
        # an image token in an answer would have no image
        for name in ["<|image_pad|>", "<|video_pad|>"]:
            t["lm_head.weight"][self.token(name)] = 0
        t |= {f"{tower}.embeddings.patch_embedding.weight": rand(width, 3, self.PATCH, self.PATCH, std=0.1),
              **layer_norm(f"{tower}.layernorm_pre", width)}
        for layer in range(self.TOWER_LAYERS):
            p = f"{tower}.encoder.layers.{layer}"
            t |= layer_norm(f"{p}.layer_norm1", width) | layer_norm(f"{p}.layer_norm2", width)
            t |= linear_weights(f"{p}.self_attn.qkv", 3 * width, width, std=0.3)
            t |= linear_weights(f"{p}.self_attn.proj", width, width, std=0.4)
            t |= linear_weights(f"{p}.mlp.fc1", self.TOWER_FF, width, std=0.3)
            t |= linear_weights(f"{p}.mlp.fc2", width, self.TOWER_FF, std=0.3)
        merged = 4 * width
        return t | layer_norm(f"{tower}.merger.ln_q", width) \
            | linear_weights(f"{tower}.merger.mlp.0", merged, merged, std=0.1) \
            | linear_weights(f"{tower}.merger.mlp.2", HIDDEN, merged, std=0.1)

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps({
            "data_format": "channels_first", "do_convert_rgb": True, "do_normalize": True, "do_rescale": True,
            "do_resize": True, "image_mean": CLIP_MEAN, "image_processor_type": "Qwen2VLImageProcessor",
            "image_std": CLIP_STD, "max_pixels": self.MAX_PIXELS, "merge_size": 2, "min_pixels": self.MIN_PIXELS,
            "patch_size": self.PATCH, "processor_class": "MageVLProcessor", "resample": 3,
            "rescale_factor": 0.00392156862745098,
            "size": {"longest_edge": self.MAX_PIXELS, "shortest_edge": self.MIN_PIXELS}, "temporal_patch_size": 1},
            indent=1) + "\n")
        shutil.copyfile(self.remote / "chat_template.jinja", self.out / "chat_template.jinja")
        (self.out / "generation_config.json").write_text(json.dumps(
            {"bos_token_id": self.token("<|endoftext|>"), "eos_token_id": self.token("<|im_end|>")}) + "\n")
        self.edit_tokenizer_config(add_bos_token=False, bos_token=None, eos_token="<|im_end|>",
                                   pad_token="<|endoftext|>", tokenizer_class="Qwen2Tokenizer")

    def load(self, dtype=torch.float32, device="cpu", **kwargs):
        from transformers import AutoTokenizer
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

        sys.modules["decord"] = FakeVideos(self.VIDEOS, self.FPS)
        module = partial(published, f"published_{self.CODE}", self.remote)
        self.modeling = module(f"modeling_{self.CODE}")
        configuration = module(f"configuration_{self.CODE}")
        self.videos = module("video_processing_mage_vl")
        fields = {k: v for k, v in self.read("config.json").items() if k != "model_type"}
        # Mage-VL's own `from_pretrained` cannot return the loading report
        kind = getattr(self.modeling, f"{self.CLASS}ForConditionalGeneration")
        read = types.SimpleNamespace(from_pretrained=partial(transformers.PreTrainedModel.from_pretrained.__func__, kind))
        # which Transformers 5 no longer takes from the class
        names = {"key_mapping": kind._checkpoint_conversion_mapping} if self.TEXT == "model" else {}
        self.load_model(read, dtype, device, **names,
                        config=getattr(configuration, f"{self.CLASS}Config")(**fields), **kwargs)
        # Transformers 5 leaves the frequencies of a class written for 4 as the memory had them
        tower = self.model.model.visual
        tower.video_rope = self.modeling.VisionRotaryEmbedding(self.model.config.vision_config).to(device)
        self.image_token = self.token("<|image_pad|>")
        settings = self.read("preprocessor_config.json")
        names = ["image_mean", "image_std", "max_pixels", "merge_size", "min_pixels", "patch_size", "temporal_patch_size"]
        images = Qwen2VLImageProcessorPil(**{name: settings[name] for name in names})
        # the published processor scales a file's frames with torchvision, whose coarser weights leave a pixel off
        torchvision = importlib.import_module("torchvision.transforms.functional")
        torchvision.resize = lambda frames, size, **_: resized_frames(
            None, frames[None], types.SimpleNamespace(height=size[0], width=size[1]))[0]
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        self.processor = module("processing_mage_vl").MageVLProcessor(
            images, self.tokenizer, self.videos.MageVLVideoProcessor(
                images, patch_size=self.PATCH, min_pixels=self.MIN_PIXELS, max_pixels=self.MAX_PIXELS),
            chat_template=(self.out / "chat_template.jinja").read_text())

    def described(self, turns):
        return [{"role": role, "media": shown, "text": text} for role, shown, text in turns]

    def messages(self, turns, images):
        parts = lambda shown, text: laid_out([kind for kind, _ in shown], text)
        return [{"role": role, "content": parts(shown, text) if shown else text} for role, shown, text in turns]

    def inputs(self, turns, images):
        text = self.processor.apply_chat_template(self.messages(turns, images), tokenize=False,
                                                  add_generation_prompt=True)
        media = [item for _, shown, _ in turns for item in shown]
        return dict(self.processor(text=[text], images=[images[i] for kind, i in media if kind == "image"] or None,
                                   videos=[str(i) for kind, i in media if kind == "video"] or None))

    def shown_ids(self, inputs):
        """A frame's tokens are the video's in the engine, which has an image's features and a frame's apart."""
        ids, start, end = (inputs["input_ids"][0].tolist(), self.token("<|vision_start|>"), self.token("<|vision_end|>"))
        said = self.tokenizer.encode(" seconds>")
        is_frame = False
        for at, token in enumerate(ids):
            if token == start:
                is_frame = ids[at - len(said):at] == said
            elif token == end:
                is_frame = False
            elif token == self.image_token and is_frame:
                ids[at] = self.token("<|video_pad|>")
        return ids

    def pixels(self, image):
        return self.processor.image_processor([image], return_tensors="pt")["pixel_values"]

    @torch.no_grad()
    def more_goldens(self, images):
        """The tower's features of every image and every sampled frame."""
        features = []
        for turns in [[("user", [("image", i)], "")] for i in range(len(images))] + [
                [("user", [("video", i)], "")] for i in range(len(self.VIDEOS))]:
            inputs = self.inputs(turns, images)
            whole = self.model.model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"],
                                                        inputs["patch_positions"])
            features.append([[round(x, SHOWN_DIGITS) for x in one.flatten()[::7].tolist()] for one in whole])
        return {"tower": features}

    def model_mistakes(self):
        from transformers.models.qwen3 import modeling_qwen3

        modeling, images = self.modeling, self.processor.image_processor
        tower = self.model.model.visual
        angles = lambda change: lambda: patched(
            modeling.VisionRotaryEmbedding, "forward_from_positions", lambda kept: lambda rotary, at: change(rotary, at, kept))
        of_grid = lambda change: lambda: patched(
            type(self.model.model), "get_image_features",
            lambda kept: lambda model, pixels, grid, patch_positions=None: kept(
                model, pixels, *change(grid, patch_positions)))
        paired = lambda _: lambda q, k, angles: interleaved_rotary(
            q, k, *(f(angles[..., ::2].repeat(1, 1, 2)) for f in (torch.cos, torch.sin)))

        def even_split(rotary, at, _):
            split = [6, 5, 5]
            inverse = [1 / 10000 ** (torch.arange(n) / n) for n in split]
            return torch.cat([at[:, i:i + 1].float() * inverse[i] for i in range(3)], -1)

        return {
            "adjacent rotary pairs in the text": lambda: patched(modeling_qwen3, "apply_rotary_pos_emb",
                                                                 lambda _: interleaved_rotary),
            "one angle for both values of a pair": lambda: patched(modeling, "apply_rotary_pos_emb", paired),
            "half-split pairs in the tower": lambda: patched(
                modeling, "rotate_half",
                lambda _: lambda x: torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), -1)),
            "no rotary in the tower": angles(lambda rotary, at, kept: 0 * kept(rotary, at)),
            "an even split of a head": angles(even_split),
            "rows read as columns": angles(lambda rotary, at, kept: kept(rotary, at[:, [0, 2, 1]])),
            "every frame the first": angles(lambda rotary, at, kept: kept(rotary, at * torch.tensor([0, 1, 1]))),
            "sampled frames counted": of_grid(lambda grid, at: (grid, self.counted(at))),
            "positions in the other order": of_grid(lambda grid, at: (grid, self.reordered(grid, at))),
            "frames attending to one another": lambda: patched(
                type(tower), "_build_cu_seqlens",
                lambda _: lambda tower, total_patches, **_: (torch.tensor([0, total_patches]), total_patches)),
            "causal attention in the tower": self.causal,
            "no norm on the patches": lambda: patched(tower, "layernorm_pre", lambda _: torch.nn.Identity()),
            "SigLIP's normalization": lambda: patched(images, "image_std", lambda _: [0.5] * 3),
            "a bilinear resize": lambda: patched(images, "resample", lambda _: Image.Resampling.BILINEAR),
            "the video's own markers kept": self.markers_kept,
        }

    def causal(self):
        run = lambda _: lambda module, q, k, v, **kwargs: (
            torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2), None)
        return patched(self.modeling, "eager_attention_forward", run)

    @staticmethod
    def reordered(grid, positions):
        """Positions by merged token as row by row."""
        rows = []
        for whole, (_, height, width) in zip(positions.split(grid.prod(-1).tolist()), grid.tolist()):
            blocks = whole.view(height // 2, width // 2, 2, 2, 3)
            rows.append(blocks.transpose(1, 2).flatten(0, 3))
        return torch.cat(rows)

    @staticmethod
    def counted(at):
        """The positions with each distinct frame index replaced by its rank."""
        return torch.cat([torch.unique(at[:, 0], return_inverse=True)[1][:, None], at[:, 1:]], -1)

    def markers_kept(self):
        return patched(sys.modules[type(self.processor).__module__], "_expand_video_block_for_frames",
                       lambda kept: lambda *args: f"<|vision_start|>{kept(*args)}<|vision_end|>")


class MageVlCowork(MageVl):
    """LLaVA-OneVision-2's class under the names Qwen2-VL's first checkpoints had, and a config that names it only in its
    text section. `--remote` has its code and template beside Mage-VL's processor: the one it names knows no positions."""

    CODE, CLASS = "llava_onevision2", "LlavaOnevision2"
    TEXT, TOWER = "model", "visual"

    def config(self):
        text = {"architectures": ["LlavaOnevision2ForConditionalGeneration"],
                "bos_token_id": self.token("<|endoftext|>"), "eos_token_id": self.token("<|im_end|>"),
                "rope_scaling": None, "rope_theta": 5000000}
        return {"dtype": "bfloat16", "model_type": self.CODE, "text_config": self.text_config() | text,
                "vision_config": self.vision_config()} | self.token_ids()

    def inputs(self, turns, images):
        """Its tower takes the positions row by row and puts them in the order of the merged tokens itself."""
        inputs = super().inputs(turns, images)
        if "patch_positions" in inputs:
            inputs["patch_positions"] = MageVl.reordered(inputs["image_grid_thw"], inputs["patch_positions"])
        return inputs

    @staticmethod
    def reordered(grid, positions):
        """Positions row by row as by merged token."""
        blocks = []
        for whole, (_, height, width) in zip(positions.split(grid.prod(-1).tolist()), grid.tolist()):
            blocks.append(whole.view(height // 2, 2, width // 2, 2, 3).transpose(1, 2).flatten(0, 3))
        return torch.cat(blocks)

    def causal(self):
        return patched(self.modeling, "flash_attn_varlen_func",
                       lambda kept: lambda *args, **kwargs: kept(*args, **kwargs | {"causal": True}))


MODELS = {"lighton_ocr": LightOnOcr, "lighton_ocr3": LightOnOcr3, "mistral_small4": MistralSmall4,
          "command_a_plus": CommandAPlus, "janus_pro": JanusPro, "internvl_hf": InternVlHf, "minicpmv4_6": MiniCpmV46, "minicpmv4_7": MiniCpmV47,
          "minicpmv4_7_moe": MiniCpmV47Moe,
          "hunyuan_vl": HunyuanVl, "qwen2_5_omni": Qwen25Omni, "qwen3_omni": Qwen3Omni}
# later releases of Transformers have it
LATER_MODELS = {"minicpm_ocr": MiniCpmOcr, "muse_spark": MuseSpark}
# their published code is not in Transformers
REMOTE_MODELS = {"sarashina2_vision": Sarashina2Vision, "youtu_vl": YoutuVl, "sensenova_u1": SenseNovaU1,
                 "cogvlm": CogVlm, "cogvlm2": CogVlm2, "internvl": InternVl, "phi4_vision": Phi4Vision,
                 "internvl_internlm2": InternVlInternLm2, "dots_ocr": DotsOcr, "step3_vl": Step3Vl,
                 "step3p7": Step3p7, "ling3_vl": Ling3Vl, "mimo_v2_mm": MimoV2Omni, "kimi_k3": KimiK3,
                 "glm5v": Glm5v, "lfm3_vl": Lfm3Vl, "lfm3_omni": Lfm3Omni, "lfm3_audio": Lfm3Audio,
                 "mage_vl": MageVl, "mage_vl_cowork": MageVlCowork}


def answered(vlm, images):
    chats, answers = [], []
    for turns in vlm.CHATS:
        inputs = vlm.inputs(turns, images)
        tokens, logits = vlm.answer(inputs)
        answers.append((inputs, tokens, logits))
        chats.append({
            "turns": vlm.described(turns),
            "ids": vlm.shown_ids(inputs), "tokens": tokens,
            "logits": [[round(x, SHOWN_DIGITS) for x in row] for row in logits.tolist()],
        })
    return chats, answers


def record(vlm, llama):
    """The mistakes the logits hide, or None when an answer ends early or turns on a tie."""
    images = [picture(*size) for size in vlm.IMAGES]
    vlm.write()
    vlm.load()
    pixels = []
    for image in images if vlm.PIXELS else []:
        values = vlm.pixels(image)
        stride = max(values.numel() // PIXEL_SAMPLES, 1) | 1
        samples = [round(x, SHOWN_DIGITS) for x in values.flatten()[::stride].tolist()]
        pixels.append({"shape": list(values.shape), "stride": stride, "samples": samples})
    chats, answers = answered(vlm, images)
    # a tie the 16-bit kernels may break either way
    leads = [step[0] - step[1] for _, _, logits in answers for step in logits.topk(2).values]
    if min(leads) < TIED or any(stop in tokens for _, tokens, _ in answers for stop in vlm.stops()):
        return None
    wrong = {}
    for name, mistake in vlm.mistakes().items():
        wrong[name] = 0.0
        for turns, (inputs, tokens, logits) in zip(vlm.CHATS, answers):
            if name.startswith("images"):
                _, moved = vlm.answer(mistake(inputs), fed=tokens)
            else:
                with mistake():
                    _, moved = vlm.answer(vlm.inputs(turns, images), fed=tokens)
            wrong[name] = max(wrong[name], (moved - logits).abs().max().item())
    golden = {"image_token": vlm.image_token, "images": vlm.IMAGES, "pixels": pixels, "chats": chats, "wrong": wrong,
              "clips": vlm.CLIPS, "sample_rate": vlm.SAMPLE_RATE, "hiss": vlm.HISS, "videos": vlm.VIDEOS}
    golden |= vlm.more_goldens(images)
    vlm.fit_drafts(answers)
    if vlm.as_gguf:
        with vlm.as_gguf():
            golden["gguf_chats"], _ = answered(vlm, images)
    (vlm.out / "golden.json").write_text(json.dumps(golden) + "\n")
    print({name: round(by, 3) for name, by in wrong.items()}, "largest", max(a[2].abs().max().item() for a in answers))
    print([(len(c["ids"]), c["tokens"]) for c in chats])
    if vlm.GGUF_PRE:
        with vlm.text_source(llama) as source:
            llama_cpp.convert(llama, source, vlm.GGUF_PRE, vlm.out / "model.gguf", flags=vlm.TEXT_FLAGS)
        with vlm.mmproj_source() as source:
            llama_cpp.convert(llama, source, vlm.GGUF_PRE, vlm.out / "mmproj.gguf", flags=["--mmproj"])
        vlm.finish_mmproj()
    return [f"{vlm.out.name}: {name} moves the logits by {by:.3g}" for name, by in wrong.items() if by < VISIBLE]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llama", type=Path, required=True)
    parser.add_argument("--only", choices=MODELS | LATER_MODELS | REMOTE_MODELS)
    parser.add_argument("--remote", type=Path, help="a directory with the published code of `--only`")
    args = parser.parse_args()
    if (args.only in REMOTE_MODELS) != (args.remote is not None):
        parser.error(f"--remote goes with --only and one of {', '.join(REMOTE_MODELS)}")
    hidden = []
    models = {k: v for k, v in (MODELS | LATER_MODELS | REMOTE_MODELS).items() if k == args.only} if args.only else MODELS
    for name, model in models.items():
        for seed in itertools.count(SEED):
            torch.manual_seed(seed)
            found = record(model(FIXTURES / name, args.remote), args.llama)
            if found is not None:
                hidden += found
                break
    sys.exit("\n".join(hidden) or 0)


if __name__ == "__main__":
    main()
