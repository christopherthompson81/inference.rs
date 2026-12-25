#!/usr/bin/env python3
"""Regenerates the `dots3_note` fixture of tests/integration/small_vlm_tiny.rs, as small_vlm_tiny_reference.py does the
others.

The checkpoint has the published config fields, tensor names, dtypes and chat template, its audio encoder and draft layer
included. The reference is Transformers' own class, which came with 5.27, over its Pillow image processor.

usage: dots3_note_tiny_reference.py --llama <llama.cpp checkout>
       dots3_note_tiny_reference.py --towers <published config.json, preprocessor_config.json and towers> --image <file>
                                     --clip <file>

The second writes what tests/integration/dots3_note_published.rs reads: the published towers' answers, on the CPU.
"""

import argparse
import itertools
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from PIL import Image
from safetensors.torch import save_file

import published_tiny_reference as published_tiny
import small_vlm_tiny_reference as tiny
from llama_cpp_tiny_reference import norm, rand
from small_vlm_tiny_reference import CLIP_MEAN, CLIP_STD, HIDDEN, layer_norm, linear_weights, patched, patched_all

PIXEL_SETTINGS = ["image_mean", "image_std", "merge_size", "min_pixels", "max_pixels", "patch_size", "temporal_patch_size"]
TOWERS_REFERENCE = "towers_reference.safetensors"
# still over twice what the 16-bit kernels are off by; few seeds have six chats further from a tie
TIED = 0.07
# a relative error of every layer's output, and what it may move: more is another expert or another token chosen
NUDGE = 2e-4
NUDGES = 4
NUDGED = 0.02
MTP_LAYER = published_tiny.DOTS3["num_hidden_layers"]


class Dots3Note(tiny.Omni):
    # replaced in this order
    SPECIALS = {"<|endoftext|>": "<|audio_comp_pad|>", "<|begin|>": "<|endoftext|>", "<|end|>": "<|endofassistant|>",
                "<|pad|>": "<|im_end>", "[gMASK]": "<|imgpad|>", "<|observation|>": "<|video_pad|>"}
    # all the tiny vocabulary has room for: the template's other markers are read as text
    ADDED = ["<|img|>", "<|endofimg|>", "<|audio_comp_start|>", "<|audio_comp_end|>", "<|assistant|>"]
    # no answer may hold one, which would have no input or no end
    MEDIA = ["<|imgpad|>", "<|audio_comp_pad|>", "<|video_pad|>", *ADDED]
    GGUF_PRE = "qwen2"
    WIDTH, TOWER_HEADS, TOWER_FF, EXPERT_FF, EXPERTS = 32, 2, 48, 24, [-1, -1, 4, 6]
    IMAGES = tiny.IMAGES
    # the published limit is the code's own default
    MAX_PIXELS = 30000
    AUDIO_WIDTH, AUDIO_LAYERS, CHANNELS = 32, 2, 6
    HISS = 0.1
    # not of whole tokens, not of whole frames, and longer than the minute heard at once
    CLIPS = [(11200, 0), (35437, 1), (1360000, 2)]
    VIDEOS = []
    CHATS = [
        [("user", [], "Hello there")],
        [("user", [("image", 0)], "Read this.")],
        [("user", [("image", 1)], "What is here?"), ("assistant", [], "Two lines"),
         ("user", [("image", 0)], "And in this one?")],
        [("user", [("image", 2), ("image", 0)], tiny.LONG)],
        [("user", [("image", 0), ("audio", 1)], "What is here?"), ("assistant", [], "Two lines"),
         ("user", [("audio", 0)], "And now?")],
        [("user", [("audio", 2)], "Who speaks?")],
    ]
    TEMPLATE = r"""{%- if enable_thinking is not defined -%}
    {%- set enable_thinking = true -%}
{%- endif -%}
{%- if clear_thinking is not defined -%}
    {%- set clear_thinking = false -%}
{%- endif -%}

{%- set image_count = namespace(value=0) -%}
{%- set audio_count = namespace(value=0) -%}
{%- set video_count = namespace(value=0) -%}
{%- set last_user_index = namespace(value=-1) -%}

{%- macro render_content(content) -%}
    {%- if not content -%}
        {{- '' -}}
    {%- elif content is string -%}
        {{- content -}}
    {%- else -%}
        {%- for item in content -%}
            {%- if item['type'] == 'image' or 'image' in item or 'image_url' in item -%}
                {%- set image_count.value = image_count.value + 1 -%}
                {%- if not loop.first -%}{{- '\n' -}}{%- endif -%}
                {%- if add_vision_id -%}Picture {{ image_count.value }}: {% endif -%}
                <|img|><|imgpad|><|endofimg|>
            {%- elif item['type'] == 'video' or 'video' in item or 'video_url' in item -%}
                {%- set video_count.value = video_count.value + 1 -%}
                {%- if not loop.first -%}{{- '\n' -}}{%- endif -%}
                {%- if add_vision_id -%}Video {{ video_count.value }}: {% endif -%}
                <|video_pad|>
            {%- elif item['type'] == 'audio' or 'audio' in item or 'audio_url' in item -%}
                {%- set audio_count.value = audio_count.value + 1 -%}
                {%- if not loop.first -%}{{- '\n' -}}{%- endif -%}
                {%- if add_vision_id -%}Audio {{ audio_count.value }}: {% endif -%}
                <|audio_comp_start|><|audio_comp_pad|><|audio_comp_end|>
            {%- elif 'text' in item -%}
                {{- item['text'] -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}

{%- if tools -%}
    {{- '<|system|>' -}}
    {%- if messages[0]['role'] == 'system' -%}
        {{- render_content(messages[0]['content']) -}}
    {%- else -%}
        {{- 'You are a helpful assistant.' -}}
    {%- endif -%}
    {{- "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" -}}
    {%- for tool in tools -%}
        {{- "\n" -}}
        {{- tool | tojson -}}
    {%- endfor -%}
    {{- "\n</tools>\n\nWhen making tool calls, use XML format to invoke tools and pass parameters:\n\n<dots_function_call>\n<invoke name=\"tool-name-1\">\n<parameter name=\"param-key-1\">\nparam-value-1\n</parameter>\n<parameter name=\"param-key-2\">\nparam-value-2\n</parameter>\n...\n</invoke>\n</dots_function_call><|endofsystem|>" -}}
{%- else -%}
    {%- if messages[0]['role'] == 'system' -%}
        {{- '<|system|>' -}}
        {{- render_content(messages[0]['content']) -}}
        {{- '<|endofsystem|>' -}}
    {%- else -%}
        {{- '<|system|>You are a helpful assistant.<|endofsystem|>' -}}
    {%- endif -%}
{%- endif -%}

{%- for m in messages -%}
    {%- if m['role'] == 'user' -%}
        {%- set last_user_index.value = loop.index0 -%}
    {%- endif -%}
{%- endfor -%}

{%- for message in messages -%}
    {%- set content = render_content(message['content']) -%}
    {%- if (message['role'] == 'user') or (message['role'] == 'system' and not loop.first) -%}
        {{- '<|user|>' -}}
        {{- content -}}
        {%- if message['role'] == 'user' and enable_thinking is false and not content.endswith('<no_think>') -%}
            {{- '<no_think>' -}}
        {%- endif -%}
        {{- '<|endofuser|>' -}}
    {%- elif message['role'] == 'assistant' -%}
        {%- set reasoning_content = '' -%}
        {%- if message.reasoning_content is string -%}
            {%- set reasoning_content = message.reasoning_content -%}
        {%- else -%}
            {%- if '</think>' in content -%}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') -%}
                {%- set content = content.split('</think>')[-1].lstrip('\n') -%}
            {%- endif -%}
        {%- endif -%}
        {%- set reasoning_content = reasoning_content|trim -%}
        {{- '<|assistant|>' -}}
        {%- if enable_thinking is false -%}
            {{- '<think>\n\n</think>\n\n' + content -}}
        {%- elif clear_thinking and loop.index0 < last_user_index.value -%}
            {{- '<think>\n\n</think>\n\n' + content -}}
        {%- elif reasoning_content -%}
            {{- '<think>\n' + reasoning_content + '\n</think>\n\n' + content -}}
        {%- else -%}
            {{- content -}}
        {%- endif -%}
        {%- if message.get('tool_calls') -%}
            {%- for tool_call in message['tool_calls'] -%}
                {%- if tool_call.function is defined -%}
                    {%- set tool_call = tool_call.function -%}
                {%- endif -%}
                {{- '\n<dots_function_call>\n<invoke name="' -}}
                {{- tool_call.name -}}
                {{- '">' -}}
                {%- for arg_name, arg_value in tool_call.arguments.items() -%}
                    {{- '\n<parameter name="' -}}
                    {{- arg_name -}}
                    {{- '">' -}}
                    {{- '\n' -}}
                    {%- if arg_value is string -%}
                        {{- arg_value -}}
                    {%- else -%}
                        {{- arg_value|tojson -}}
                    {%- endif -%}
                    {{- '\n' -}}
                    {{- '</parameter>' -}}
                {%- endfor -%}
                {{- '\n</invoke>\n</dots_function_call>' -}}
            {%- endfor -%}
        {%- endif -%}
        {{- '<|endofassistant|>' -}}
    {%- elif message['role'] == 'tool' -%}
        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1]['role'] != 'tool') -%}
            {{- '<|user|>' -}}
        {%- endif -%}
        {{- '\n<dots_function_response>\n' -}}
        {{- content -}}
        {{- '\n</dots_function_response>' -}}
        {%- if loop.last or (messages[loop.index0 + 1]['role'] != 'tool') -%}
            {{- '<|endofuser|>' -}}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}

{%- if add_generation_prompt -%}
    {{- '<|assistant|>' -}}
    {%- if enable_thinking is false -%}
        {{- '<think>\n\n</think>\n\n' -}}
    {%- endif -%}
{%- endif -%}"""

    def config(self):
        numbered = {f"{kind}_token_id": self.token(token) for kind, token in zip(["image", "audio", "video"], self.MEDIA)}
        return published_tiny.DOTS3 | numbered | {
            "bos_token_id": self.token("<|endoftext|>"), "eos_token_id": self.token("<|endofassistant|>"),
            # fewer than any prompt has
            "index_topk": 48, "max_position_embeddings": 2048,
            "vision_config": {
                "embed_dim": self.WIDTH, "hidden_size": HIDDEN, "intermediate_size": self.TOWER_FF,
                "moe_intermediate_size": self.EXPERT_FF, "num_hidden_layers": len(self.EXPERTS),
                "num_attention_heads": self.TOWER_HEADS, "num_channels": 3, "patch_size": self.PATCH,
                "spatial_merge_size": 2, "temporal_patch_size": 1, "rms_norm_eps": 1e-05, "use_bias": False,
                "use_qk_norm": True, "attn_implementation": "eager", "initializer_range": 0.02, "is_causal": False,
                "post_norm": True, "pre_pixel_shuffle": True, "pyramid_num_routed": self.EXPERTS, "capacity_factor": 2,
                "router_scoring_func": "sigmoid", "router_scale": 1.0, "adapter_type": "patch_merger",
                "adapter_in_dim": self.WIDTH, "adapter_out_dim": HIDDEN, "adapter_merge_size": 2},
            "audio_config": {
                "encoder_type": "dots", "whisper_config": {
                    "d_model": self.AUDIO_WIDTH, "encoder_attention_heads": 2, "encoder_ffn_dim": 48,
                    "encoder_layers": self.AUDIO_LAYERS, "num_mel_bins": self.MELS, "max_source_positions": 6000,
                    "activation_function": "swiglu"},
                "use_conv2d_stem": True, "use_rope": True, "use_rms_norm": True, "use_causal": False,
                "downsample_hidden_size": self.CHANNELS, "conv_chunksize": 500, "conv_stem_gradient_checkpointing": True,
                "conv_bucket_step": 10, "conv_bucket_max_elements": 20000,
                "rope_parameters": {"partial_rotary_factor": 0.5, "rope_theta": 10000.0}, "merge_factor": 1,
                "chunk_seconds": 60, "whisper_adapter_in_dim": self.AUDIO_WIDTH, "whisper_adapter_out_dim": HIDDEN,
                "sampling_rate": 16000, "audio_comp_start": "<|audio_comp_start|>",
                "audio_comp_span": "<|audio_comp_pad|>", "audio_comp_end": "<|audio_comp_end|>"},
        }

    def vision_weights(self):
        width, merged, tower = self.WIDTH, 4 * self.WIDTH, "vision_encoder"
        t = {f"{tower}.patch_embed.proj.weight": rand(width, 3, self.PATCH, self.PATCH, std=0.1),
             f"{tower}.patch_embed.proj.bias": rand(width, std=0.1), f"{tower}.patch_embed.norm.weight": norm(width),
             f"{tower}.post_trunk_norm.weight": norm(width)}
        for layer, experts in enumerate(self.EXPERTS):
            p = f"{tower}.blocks.{layer}"
            t |= {f"{p}.{name}.weight": norm(width) for name in ["norm_1", "norm_2"]}
            t |= {f"{p}.attn.{name}.weight": norm(width // self.TOWER_HEADS) for name in ["q_norm", "k_norm"]}
            t |= {f"{p}.attn.qkv.weight": rand(3 * width, width, std=0.3), f"{p}.attn.proj.weight": rand(width, width, std=0.3)}
            blocks = {"mlp": self.TOWER_FF}
            if experts > 0:
                blocks = {f"mlp.experts.{expert}": self.EXPERT_FF for expert in range(experts)}
                t |= {f"{p}.mlp.gate_weight": rand(experts, width, std=1.0), f"{p}.mlp.router_bias": rand(experts, std=0.3)}
            for name, ff in blocks.items():
                t |= {f"{p}.{name}.{part}.weight": rand(*shape, std=0.3)
                      for part, shape in {"fc1": (ff, width), "fc2": (width, ff), "fc3": (ff, width)}.items()}
        return t | layer_norm(f"{tower}.adapter.ln_q", width) | linear_weights(
            f"{tower}.adapter.mlp.0", merged, merged, std=0.2) | linear_weights(
            f"{tower}.adapter.mlp.2", HIDDEN, merged, std=0.2)

    def audio_weights(self):
        width, encoder, t = self.AUDIO_WIDTH, "audio_encoder.dots_encoder.speech_encoder", {}
        for i, channels in enumerate([1, self.CHANNELS, self.CHANNELS], 1):
            t |= {f"{encoder}.conv2d{i}.weight": rand(self.CHANNELS, channels, 3, 3, std=0.4),
                  f"{encoder}.conv2d{i}.bias": rand(self.CHANNELS, std=0.1)}
        t[f"{encoder}.conv_out.weight"] = rand(width, self.CHANNELS * self.MELS // 8, std=0.1)
        for layer in range(self.AUDIO_LAYERS):
            p = f"{encoder}.layers.{layer}"
            for name in ["q_proj", "k_proj", "v_proj", "out_proj"]:
                t |= linear_weights(f"{p}.self_attn.{name}", width, width, std=0.3)
            del t[f"{p}.self_attn.k_proj.bias"]
            t |= linear_weights(f"{p}.fc1", 96, width, std=0.3) | linear_weights(f"{p}.fc2", width, 48, std=0.3)
            t |= {f"{p}.{name}.weight": norm(width) for name in ["self_attn_layer_norm", "final_layer_norm"]}
        adapter = "audio_encoder.audio_adapter.proj"
        return t | {f"{encoder}.layer_norm.weight": norm(width)} | layer_norm(f"{adapter}.0", width) | linear_weights(
            f"{adapter}.1", HIDDEN, width, std=0.3) | linear_weights(f"{adapter}.3", HIDDEN, HIDDEN, std=0.3)

    def weights(self):
        config = self.config()
        t = published_tiny.dots3_weights(config) | published_tiny.dots3_mtp_weights(config)
        for name in self.MEDIA:
            t["lm_head.weight"][self.token(name)] = 0
        return t | self.vision_weights() | self.audio_weights()

    def stored(self, name, tensor):
        kept = name.endswith(("e_score_correction_bias", "router_bias"))
        return tensor.float() if kept else tensor.to(torch.bfloat16)

    def write_processor(self):
        (self.out / "preprocessor_config.json").write_text(json.dumps({
            "vision_config": {
                "min_pixels": 3136, "max_pixels": self.MAX_PIXELS, "patch_size": self.PATCH, "temporal_patch_size": 1,
                "merge_size": 2, "image_mean": CLIP_MEAN, "image_std": CLIP_STD,
                "image_processor_type": "Qwen2VLImageProcessor", "processor_class": "Qwen2VLProcessor",
                "pre_pixel_shuffle": True},
            "audio_config": {
                "sampling_rate": 16000, "audio_comp_start": "<|audio_comp_start|>",
                "audio_comp_span": "<|audio_comp_pad|>", "audio_comp_end": "<|audio_comp_end|>"}}, indent=1) + "\n")
        (self.out / "chat_template.jinja").write_text(self.TEMPLATE)
        (self.out / "generation_config.json").write_text(json.dumps({"eos_token_id": self.stops()}) + "\n")
        self.edit_tokenizer_config(bos_token=None, eos_token="<|endofassistant|>", pad_token="<|im_end>",
                                   tokenizer_class="Qwen2Tokenizer", add_bos_token=False)

    def stops(self):
        return [self.token("<|endoftext|>"), self.token("<|endofassistant|>")]

    def text_source(self, llama):
        sys.path[:0] = [str(llama), str(llama / "gguf-py")]
        published_tiny.patch_dots3_converter()
        published_tiny.patch_config_loading()
        return super().text_source(llama)

    def load(self, dtype=torch.float32, device="cpu"):
        from transformers import AutoTokenizer, Dots3NoteConfig, Dots3NoteForConditionalGeneration, Dots3NoteProcessor
        from transformers.models.dots3_note import modeling_dots3_note
        from transformers.models.dots3_note.feature_extraction_dots3_note import Dots3NoteFeatureExtractor
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

        self.modeling = modeling_dots3_note
        self.UNREAD = (f"model.layers.{MTP_LAYER}.", "model.mtp.")
        # the published config leaves these to defaults of the published sizes
        sizes = {"pad_token_id": None, "shared_experts_intermediate_size": published_tiny.DOTS3["moe_intermediate_size"]}
        config = Dots3NoteConfig(**self.read("config.json") | sizes)
        self.load_model(Dots3NoteForConditionalGeneration, dtype, device, config=config, use_kernels=False)
        settings = self.read("preprocessor_config.json")["vision_config"]
        self.tokenizer = AutoTokenizer.from_pretrained(self.out)
        self.processor = Dots3NoteProcessor(
            Qwen2VLImageProcessorPil(**{name: settings[name] for name in PIXEL_SETTINGS}), self.tokenizer, Qwen3VLVideoProcessor(),
            Dots3NoteFeatureExtractor(chunk_seconds=self.read("config.json")["audio_config"]["chunk_seconds"]),
            chat_template=self.TEMPLATE)
        self.image_token = self.token(self.MEDIA[0])

    def inputs(self, turns, images):
        text = self.processor.apply_chat_template(self.messages(turns, images), tokenize=False, add_generation_prompt=True)
        media = [item for _, shown, _ in turns for item in shown]
        pictures = [images[i] for kind, i in media if kind == "image"]
        clips = [self.clip(i) for kind, i in media if kind == "audio"]
        inputs = dict(self.processor(text=[text], images=pictures or None, audio=clips or None, return_tensors="pt"))
        inputs.pop("num_audio_tokens", None)
        return inputs

    answer = tiny.SmallVlm.answer

    def mistakes(self):
        modeling, tower = self.modeling, self.model.model.vision_tower
        routed = [block.mlp for block in tower.blocks if hasattr(block.mlp, "gate")]
        images, ears, clips = self.processor.image_processor, self.model.model.audio_tower, self.processor.feature_extractor
        unchanged = lambda _: lambda xs: xs

        def flipped(forward):
            return lambda rotary, x, positions: forward(rotary, x, positions.flip(-1))

        def adjacent(_):
            def rotate(q, k, cos, sin):
                return tiny.interleaved_rotary(q, k, cos, sin, unsqueeze_dim=-2)
            return rotate

        def swapped(forward):
            return lambda xs: torch.cat(forward(xs).chunk(2, -1)[::-1], -1)

        return {
            "images before the text": self.images_first,
            "no norm of the queries": lambda: patched_all([b.attn.q_norm for b in tower.blocks], "forward", unchanged),
            "no norm of the keys": lambda: patched_all([b.attn.k_norm for b in tower.blocks], "forward", unchanged),
            "adjacent rotary pairs in the tower": lambda: patched(modeling, "apply_rotary_pos_emb_vision", adjacent),
            "rows read as columns": lambda: patched(modeling.Dots3NoteVisionRotaryEmbedding, "forward", flipped),
            "one expert a patch": lambda: patched_all([mlp.gate for mlp in routed], "top_k", lambda _: 1),
            "no bias in the choice of experts": lambda: patched_all(
                routed, "e_score_correction_bias", torch.zeros_like),
            "no norm after the blocks": lambda: patched(tower.norm, "forward", unchanged),
            "SigLIP's normalization": lambda: patched(images, "image_mean", lambda _: [0.5] * 3),
            "a bilinear resize": lambda: patched(images, "resample", lambda _: 2),
            "adjacent rotary pairs in the ears": lambda: patched(modeling, "apply_rotary_pos_emb", lambda _: tiny.interleaved_rotary),
            "values that gate": lambda: patched_all([layer.mlp.gate_up_proj for layer in ears.layers], "forward", swapped),
            "no norm before the adapter": lambda: patched(ears.adapter.norm, "forward", unchanged),
            "a long clip heard at once": lambda: patched(clips, "n_samples", lambda samples: 2 * samples),
        }


def tower(kind, config, folder, file, prefix):
    """A published tower alone, from the one file that holds it."""
    with tempfile.TemporaryDirectory() as alone:
        (Path(alone) / "model.safetensors").symlink_to((folder / file).resolve())
        model, info = kind.from_pretrained(alone, config=config, dtype=torch.float32, attn_implementation="sdpa",
                                           use_kernels=False, key_mapping={f"^{prefix}\\.": ""}, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    return model.eval()


@torch.no_grad()
def published_towers(folder, image, clip):
    from scipy.io import wavfile
    from transformers import Dots3NoteAudioConfig, Dots3NoteVisionConfig
    from transformers.models.dots3_note.feature_extraction_dots3_note import Dots3NoteFeatureExtractor
    from transformers.models.dots3_note.modeling_dots3_note import Dots3NoteAudioModel, Dots3NoteVisionModel
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

    config = json.loads((folder / "config.json").read_text())
    settings = json.loads((folder / "preprocessor_config.json").read_text())["vision_config"]
    seen = Qwen2VLImageProcessorPil(**{name: settings[name] for name in PIXEL_SETTINGS})(
        [Image.open(image).convert("RGB")], return_tensors="pt")
    model = tower(Dots3NoteVisionModel, Dots3NoteVisionConfig(**config["vision_config"]), folder,
                  "model-vision.safetensors", "vision_encoder")
    out = model(seen["pixel_values"], grid_thw=seen["image_grid_thw"]).pooler_output
    print("grid", seen["image_grid_thw"].tolist(), "tokens", tuple(out.shape), "largest", out.abs().max().item())
    del model
    rate, samples = wavfile.read(clip)
    assert rate == 16000 and samples.ndim == 1, "a mono clip at 16 kHz"
    samples = samples.astype("float32") / (32768 if samples.dtype.kind == "i" else 1)
    clips = Dots3NoteFeatureExtractor(chunk_seconds=config["audio_config"]["chunk_seconds"])(samples, return_tensors="pt")
    model = tower(Dots3NoteAudioModel, Dots3NoteAudioConfig(**config["audio_config"]), folder,
                  "model-audio.safetensors", "audio_encoder")
    sound = model(clips["input_features"], clips["chunk_sample_lengths"]).pooler_output
    print("chunks", clips["chunk_sample_lengths"].tolist(), "tokens", tuple(sound.shape), "largest", sound.abs().max().item())
    save_file({"samples": torch.from_numpy(samples), "sound": sound.contiguous(), "patches": seen["pixel_values"].contiguous(), "grid": seen["image_grid_thw"][0].contiguous(),
               "image": out.contiguous()}, folder / TOWERS_REFERENCE)


def steady(vlm):
    """Whether every answer is clear, and stays when the layers round otherwise."""
    images = [tiny.picture(*size) for size in vlm.IMAGES]
    vlm.write()
    vlm.load()
    kinds = ("DecoderLayer", "AudioLayer", "VisionBlock")
    layers = [module for module in vlm.model.modules() if type(module).__name__.endswith(kinds)]
    for turns in vlm.CHATS:
        tokens, logits = vlm.answer(vlm.inputs(turns, images))
        best = logits.topk(2).values
        if (best[:, 0] - best[:, 1]).min() < TIED or any(stop in tokens for stop in vlm.stops()):
            return False
        nudge = lambda _module, _args, out: out * (1 + NUDGE * torch.randn_like(out))
        hooks = [layer.register_forward_hook(nudge) for layer in layers]
        moved = [(vlm.answer(vlm.inputs(turns, images), fed=tokens)[1] - logits).abs().max() for _ in range(NUDGES)]
        for hook in hooks:
            hook.remove()
        if max(moved) > NUDGED:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llama", type=Path)
    parser.add_argument("--towers", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--clip", type=Path)
    args = parser.parse_args()
    if args.towers:
        return published_towers(args.towers, args.image, args.clip)
    tiny.TIED = TIED
    for seed in itertools.count(tiny.SEED):
        torch.manual_seed(seed)
        if not steady(Dots3Note(tiny.FIXTURES / "dots3_note")):
            continue
        torch.manual_seed(seed)
        hidden = tiny.record(Dots3Note(tiny.FIXTURES / "dots3_note"), args.llama)
        if hidden == []:
            return
        print(seed, hidden)


if __name__ == "__main__":
    main()
