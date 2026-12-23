#!/usr/bin/env python3
"""Regenerates the fixtures of tests/integration/lfm2_audio_tiny.rs.

It writes a tiny random LFM2-Audio checkpoint with the published config fields, tensor names and dtypes (without the
audio-output tensors, which text answers never read), llama.cpp's conversions of it, and a synthetic clip. LiquidAI's
`liquid_audio` package then answers a few chats greedily in F32, and the logits are recorded, with how far a set of
mistakes moves them; it fails when one is too close to be seen.

`liquid_audio` comes from its wheel, unpacked in `--package`. Read it first: it runs as you.

usage: lfm2_audio_tiny_reference.py --package DIR --llama DIR
"""

import argparse
import json
import math
import sys
import tempfile
import wave
from contextlib import contextmanager
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from safetensors.torch import save_file

import llama_cpp_tiny_reference as llama_cpp
from llama_cpp_tiny_reference import VOCAB, norm, rand

FIXTURES = llama_cpp.ROOT / "crates/inference/tests/fixtures/lfm2_audio_tiny"
SEED = 20261223
SHOWN_DIGITS = 6
STEPS = 6
# the least a mistake may move some logit, against the 2e-2 the CUDA test allows
VISIBLE = 0.1
BF16 = torch.bfloat16
HIDDEN, HEAD_DIM, FF = 64, 16, 96
# llama.cpp's converter knows the numbered modules, up to 6, only below the layer count
WIDTH, HEADS, LAYERS, CHANNELS, MELS, KERNEL = 16, 2, 7, 8, 128, 9
SAMPLE_RATE = 16_000
CLIP_SAMPLES = 24_160
# the published tokenizer's names at the tiny one's ids
SPECIALS = {"<|begin|>": "<|startoftext|>", "<|end|>": "<|im_end|>", "[gMASK]": "<|reserved_117|>",
            "<|user|>": "<|im_start|>", "<|observation|>": "<|audio_start|>"}
# what the published template writes for plain messages
CHAT_TEMPLATE = """{{- bos_token -}}{%- for message in messages -%}{{- "<|im_start|>" + message["role"] + "
" + message["content"] + "<|im_end|>
" -}}{%- endfor -%}{%- if add_generation_prompt -%}{{- "<|im_start|>assistant
" -}}{%- endif -%}"""
# (system prompt, samples of the clip to hear, user text)
CHATS = [
    (None, [], "Hello there"),
    ("Perform ASR.", [CLIP_SAMPLES], ""),
    ("Perform ASR.", [7000], ""),
    (None, [9600, CLIP_SAMPLES], "What is said?"),
    # long enough that its clip is whole in the prefix cache's blocks
    (None, [7000], "What does the speaker say in the second half of this recording, and in what tone?"),
]

CONFIG = {
    "architectures": ["Lfm2AudioForConditionalGeneration"], "codebooks": 8, "tie_audio_embeddings": False,
    "semantic_codebook_factor": 100, "codebook_weight": "log", "interleaved_n_text": 6, "interleaved_n_audio": 12,
    "preprocessor": {
        "sample_rate": SAMPLE_RATE, "normalize": "per_feature", "window_size": 0.025, "window_stride": 0.01,
        "window": "hann", "features": MELS, "n_fft": 512, "log": True, "frame_splicing": 1, "dither": 1e-05,
        "pad_to": 0, "pad_value": 0.0,
    },
    "encoder": {
        "feat_in": MELS, "feat_out": -1, "n_layers": LAYERS, "d_model": WIDTH, "subsampling": "dw_striding",
        "subsampling_factor": 8, "subsampling_conv_channels": CHANNELS, "causal_downsampling": False,
        "reduction": None, "reduction_position": None, "reduction_factor": 1, "ff_expansion_factor": 4,
        "self_attention_model": "rel_pos", "n_heads": HEADS, "att_context_size": [-1, -1], "xscaling": False,
        "untie_biases": True, "pos_emb_max_len": 5000, "conv_kernel_size": KERNEL, "conv_norm_type": "batch_norm",
        "conv_context_size": None, "dropout": 0.1, "dropout_pre_encoder": 0.1, "dropout_emb": 0, "dropout_att": 0.1,
    },
    "lfm": {
        "architectures": ["Lfm2ForCausalLM"], "block_auto_adjust_ff_dim": True, "block_dim": HIDDEN,
        "block_ff_dim": FF, "block_ffn_dim_multiplier": 1.0, "block_mlp_init_scale": 1, "block_multiple_of": 16,
        "block_norm_eps": 1e-05, "block_out_init_scale": 1, "block_use_swiglu": True, "block_use_xavier_init": True,
        "conv_L_cache": 3, "conv_bias": False, "conv_dim": HIDDEN, "conv_dim_out": HIDDEN,
        "conv_use_xavier_init": True, "eos_token_id": 1, "hidden_size": HIDDEN, "initializer_range": 0.02,
        "intermediate_size": FF, "layer_types": ["conv", "full_attention", "conv"], "max_position_embeddings": 512,
        "model_type": "lfm2", "norm_eps": 1e-05, "num_attention_heads": HIDDEN // HEAD_DIM,
        "num_heads": HIDDEN // HEAD_DIM, "num_hidden_layers": 3, "num_key_value_heads": 2, "rope_theta": 1000000,
        "torch_dtype": "bfloat16", "use_cache": True, "use_pos_enc": True, "vocab_size": VOCAB,
    },
    "depthformer": {"layers": 1, "dim": 64, "tie": True},
}


def linear(name, out, into, std=0.25):
    return {f"{name}.weight": rand(out, into, std=std), f"{name}.bias": rand(out, std=0.1)}


def layer_norm(name, size):
    return {f"{name}.weight": norm(size), f"{name}.bias": rand(size, std=0.1)}


def conformer_weights():
    t = {}
    # conv, depthwise, pointwise, depthwise, pointwise
    for i, shape in {0: (CHANNELS, 1, 3, 3), 2: (CHANNELS, 1, 3, 3), 3: (CHANNELS, CHANNELS, 1, 1),
                     5: (CHANNELS, 1, 3, 3), 6: (CHANNELS, CHANNELS, 1, 1)}.items():
        t |= {f"pre_encode.conv.{i}.weight": rand(*shape, std=0.4), f"pre_encode.conv.{i}.bias": rand(CHANNELS, std=0.1)}
    t |= linear("pre_encode.out", WIDTH, CHANNELS * MELS // 8)
    for layer in range(LAYERS):
        p = f"layers.{layer}"
        for name in ["norm_feed_forward1", "norm_feed_forward2", "norm_conv", "norm_self_att", "norm_out"]:
            t |= layer_norm(f"{p}.{name}", WIDTH)
        for name in ["feed_forward1", "feed_forward2"]:
            t |= linear(f"{p}.{name}.linear1", 4 * WIDTH, WIDTH) | linear(f"{p}.{name}.linear2", WIDTH, 4 * WIDTH)
        for name in "qkv":
            t |= linear(f"{p}.self_attn.linear_{name}", WIDTH, WIDTH, std=0.4)
        t |= linear(f"{p}.self_attn.linear_out", WIDTH, WIDTH, std=0.4)
        t |= {f"{p}.self_attn.linear_pos.weight": rand(WIDTH, WIDTH, std=0.4),
              f"{p}.self_attn.pos_bias_u": rand(HEADS, WIDTH // HEADS, std=0.4),
              f"{p}.self_attn.pos_bias_v": rand(HEADS, WIDTH // HEADS, std=0.4)}
        for name, shape in {"pointwise_conv1": (2 * WIDTH, WIDTH, 1), "depthwise_conv": (WIDTH, 1, KERNEL),
                            "pointwise_conv2": (WIDTH, WIDTH, 1)}.items():
            t |= {f"{p}.conv.{name}.weight": rand(*shape, std=0.4), f"{p}.conv.{name}.bias": rand(shape[0], std=0.1)}
        t |= layer_norm(f"{p}.conv.batch_norm", WIDTH)
        t |= {f"{p}.conv.batch_norm.running_mean": rand(WIDTH, std=0.3),
              f"{p}.conv.batch_norm.running_var": 2 * norm(WIDTH),
              f"{p}.conv.batch_norm.num_batches_tracked": torch.tensor(7)}
    return t


def lfm_weights():
    c = CONFIG["lfm"]
    ff = -(-(2 * FF // 3) // c["block_multiple_of"]) * c["block_multiple_of"]
    kv = c["num_key_value_heads"] * HEAD_DIM
    t = {"embed_tokens.weight": rand(VOCAB, HIDDEN, std=0.5), "embedding_norm.weight": norm(HIDDEN)}
    for i, kind in enumerate(c["layer_types"]):
        p = f"layers.{i}"
        t |= {f"{p}.operator_norm.weight": norm(HIDDEN), f"{p}.ffn_norm.weight": norm(HIDDEN)}
        shapes = {"feed_forward.w1": (ff, HIDDEN), "feed_forward.w2": (HIDDEN, ff), "feed_forward.w3": (ff, HIDDEN)}
        if kind == "conv":
            shapes |= {"conv.in_proj": (3 * HIDDEN, HIDDEN), "conv.out_proj": (HIDDEN, HIDDEN)}
            t[f"{p}.conv.conv.weight"] = rand(HIDDEN, 1, c["conv_L_cache"], std=1.0)
        else:
            shapes |= {"self_attn.q_proj": (HIDDEN, HIDDEN), "self_attn.k_proj": (kv, HIDDEN),
                       "self_attn.v_proj": (kv, HIDDEN), "self_attn.out_proj": (HIDDEN, HIDDEN)}
            t |= {f"{p}.self_attn.{k}_layernorm.weight": norm(HEAD_DIM) for k in "qk"}
        std = 0.25 if kind == "conv" else 0.5
        t |= {f"{p}.{name}.weight": rand(*shape, std=std) for name, shape in shapes.items()}
    return t


def write_checkpoint(out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(CONFIG, indent=1) + "\n")
    adapter = layer_norm("model.0", WIDTH) | linear("model.1", HIDDEN, WIDTH) | linear("model.3", HIDDEN, HIDDEN)
    parts = {"conformer": conformer_weights(), "audio_adapter": adapter, "lfm": lfm_weights()}
    save_file({f"{part}.{name}": (t if t.dtype == torch.int64 else t.to(BF16)).contiguous()
               for part, tensors in parts.items() for name, t in tensors.items()},
              out / "model.safetensors", metadata={"format": "pt"})
    (out / "chat_template.jinja").write_text(CHAT_TEMPLATE)
    llama_cpp.write_tokenizer(out)
    for file in ["tokenizer.json", "tokenizer_config.json"]:
        text = (out / file).read_text()
        for tiny, published in SPECIALS.items():
            text = text.replace(json.dumps(tiny), json.dumps(published))
        (out / file).write_text(text)


def write_clip(path):
    # a glide with a slow beat, in 16 bits
    t = torch.arange(CLIP_SAMPLES, dtype=torch.float64) / SAMPLE_RATE
    x = 0.5 * torch.sin(2 * math.pi * (180 * t + 400 * t * t)) + 0.25 * torch.sin(2 * math.pi * 1900 * t)
    pcm = (x * (0.55 + 0.45 * torch.sin(2 * math.pi * 3 * t)) * 32767).round().to(torch.int16)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(pcm.numpy().tobytes())
    return pcm.float()[None] / 32768


class Reference:
    def __init__(self, checkpoint, device="cpu"):
        from liquid_audio import LFM2AudioModel, LFM2AudioProcessor

        self.device = device
        self.processor = LFM2AudioProcessor.from_pretrained(checkpoint, device=device).eval()
        self.model = LFM2AudioModel.from_pretrained(checkpoint, device=device, dtype=torch.float32).eval()
        self.model.lfm.set_attn_implementation("eager")

    def chat(self, system, waves, text):
        """The package's state for a chat about 16 kHz `(1, samples)` waves."""
        from liquid_audio import ChatState

        state = ChatState(self.processor, dtype=torch.float32)
        if system is not None:
            state.new_turn("system")
            state.add_text(system)
            state.end_turn()
        state.new_turn("user")
        for clip in waves:
            state.add_audio(clip, SAMPLE_RATE)
        if text:
            state.add_text(text)
        state.end_turn()
        state.new_turn("assistant")
        return state

    @torch.no_grad()
    def answer(self, state, steps=STEPS, fed=None, stop=(), between=lambda cache: None):
        """Greedy tokens up to one of `stop` and the logits behind each; `fed` forces the tokens, `between` runs after
        every step."""
        embeds, cache, tokens, logits = self.model._prefill(**state), None, [], []
        for step in range(steps):
            out = self.model.lfm(inputs_embeds=embeds, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            between(cache)
            logits.append(torch.nn.functional.linear(out.last_hidden_state[0, -1], self.model.lfm.embed_tokens.weight))
            tokens.append(int(logits[-1].argmax()) if fed is None else fed[step])
            if tokens[-1] in stop:
                break
            embeds = self.model.lfm.embed_tokens(torch.tensor([[tokens[-1]]], device=self.device))
        return tokens, torch.stack(logits)

    def mistakes(self):
        import liquid_audio.model.conformer.modules as modules

        featurizer = self.processor.audio.featurizer
        convs = [m for m in self.model.conformer.modules() if isinstance(m, modules.ConformerConvolution)]
        adapter = self.model.audio_adapter.model

        @contextmanager
        def swapped(targets, name, value):
            kept = [getattr(t, name) for t in targets]
            for t, old in zip(targets, kept):
                setattr(t, name, value(old))
            yield {}
            for t, old in zip(targets, kept):
                setattr(t, name, old)

        def forget_convs(cache):
            for layer in cache.layers:
                for state in getattr(layer, "conv_states", {}).values():
                    state.zero_()

        @contextmanager
        def forgetting():
            yield {"between": forget_convs}

        unmasked = lambda forward: lambda x, seq_len, **kw: forward(x, seq_len + featurizer.hop_length, **kw)
        return {
            "no preemphasis": lambda: swapped([featurizer], "preemph", lambda _: None),
            "a periodic window": lambda: swapped([featurizer], "window", lambda w: torch.hann_window(len(w))),
            "features left unnormalized": lambda: swapped([featurizer], "normalize", lambda _: None),
            "the masked frame computed": lambda: swapped([featurizer], "forward", unmasked),
            "no batch norm": lambda: swapped(convs, "batch_norm", lambda _: torch.nn.Identity()),
            "no adapter norm": lambda: swapped([adapter], "0", lambda _: torch.nn.Identity()),
            "short convolutions that forget": forgetting,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--llama", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.package))
    torch.manual_seed(SEED)
    write_checkpoint(FIXTURES)
    clip = write_clip(FIXTURES / "clip.wav")
    chat = lambda system, clips, text: reference.chat(system, [clip[:, :samples] for samples in clips], text)
    reference = Reference(FIXTURES)
    chats, states = [], []
    for system, clips, text in CHATS:
        state = chat(system, clips, text)
        tokens, logits = reference.answer(state)
        states.append((clips, tokens, logits))
        chats.append({
            "system": system, "clips": clips, "text": text, "prompt_tokens": state.modality_flag.shape[1],
            "text_ids": state.text[0].tolist(), "tokens": tokens,
            "logits": [[round(x, SHOWN_DIGITS) for x in row] for row in logits.tolist()],
        })
    wrong = {}
    for name, context in reference.mistakes().items():
        wrong[name] = 0.0
        with context() as how:
            for (system, clips, text), (_, tokens, logits) in zip(CHATS, states):
                _, moved = reference.answer(chat(system, clips, text), fed=tokens, **how)
                wrong[name] = max(wrong[name], (moved - logits).abs().max().item())
    (FIXTURES / "golden.json").write_text(json.dumps({"chats": chats, "wrong": wrong}) + "\n")
    print({name: round(by, 3) for name, by in wrong.items()}, "largest", max(s[2].abs().max().item() for s in states))
    print([(c["prompt_tokens"], c["tokens"]) for c in chats])
    llama_cpp.convert(args.llama, FIXTURES, "lfm2", FIXTURES / "model.gguf")
    llama_cpp.convert(args.llama, FIXTURES, "lfm2", FIXTURES / "mmproj.gguf", flags=["--mmproj"])
    sys.exit("\n".join(f"{name} moves the logits by {by:.3g}" for name, by in wrong.items() if by < VISIBLE))


if __name__ == "__main__":
    main()
