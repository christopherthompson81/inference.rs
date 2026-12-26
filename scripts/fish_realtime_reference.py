#!/usr/bin/env python3
"""Reference answers of Fish Audio Realtime 1 mini's thinker on a toy checkpoint, run in float32.

usage: fish_realtime_reference.py AUDIO_CODE tiny OUT             a toy checkpoint with its goldens
       fish_realtime_reference.py URL ask OUT.json WAV...         a server's answers about each clip (ours or llama.cpp's)
       fish_realtime_reference.py REF.json compare OTHER.json     how far two of those agree

No code of the thinker's own is published. AUDIO_CODE is a directory with `audio_encoder_fish_atd.py`,
`configuration_fish_atd.py` and `audio_mel.py` from fishaudio/realtime1-mini-atd (its sizes come from the config), the
turn detector whose audio tower is the thinker's; it is imported, so read it before running this. The text model is
transformers' Qwen3.5-MoE. The tokenizer, the chat template and the weights are made up here.
"""

import argparse
import base64
import json
import math
import sys
from pathlib import Path

RATE = 16_000
MELS, WIDTH, TEXT_WIDTH = 128, 16, 32
WINDOW_BEFORE = 20
# bytes from 3 on, then the special tokens
SPECIAL = ["<|im_start|>", "<|im_end|>", "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"]
FIRST_SPECIAL = 260
VOCAB = FIRST_SPECIAL + len(SPECIAL)
STEPS = 8
BLOCK_FRAMES = 100
PAD_MULTIPLE = 640
# less than a second, whole seconds, a last block that spills two frames into another, and one past the window
CLIPS = {"short": 10_811, "whole": 32_000, "spill": 16_010, "long": 70_001}
# rows of the log-mel and of the tower's output the goldens keep
FRAMES = [0, 1, 97, 98, 99, 100, 101, 250, -1]
ROWS = [0, 7, 12, 13, 14, 20, 21, 22, 40, -1]
TEMPLATE = (
    "{%- for message in messages -%}{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' -}}"
    "{%- endfor -%}{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}"
)
QUESTION = "Hi"


def sweep(samples):
    import numpy as np

    t = np.arange(samples) / RATE
    return (0.3 * np.sin(2 * math.pi * (200 + 300 * t) * t)).astype(np.float32)


def tiny_config():
    ids = {token: FIRST_SPECIAL + i for i, token in enumerate(SPECIAL)}
    return {
        "architectures": ["FishOmniModel"],
        "model_type": "fish_omni",
        "audio_decoder_config": None,
        "audio_pad_token_id": ids["<|audio_pad|>"],
        "eos_token_id": ids["<|im_end|>"],
        "audio_encoder_config": {
            "model_type": "fish_qwen3_audio_encoder", "d_model": WIDTH, "encoder_layers": 2,
            "encoder_attention_heads": 2, "encoder_ffn_dim": 32, "num_mel_bins": MELS, "downsample_hidden_size": 4,
            "output_dim": TEXT_WIDTH, "n_window": BLOCK_FRAMES // 2, "n_window_infer": 800, "activation_function": "gelu",
            "max_source_positions": 32000, "pe_mode": "rope", "rope_base": 10000,
            "attention_window_size": [WINDOW_BEFORE, 0], "attention_segment_mode": "sample",
            "first_layer_attention_window_size": None,
        },
        "text_config": {
            "model_type": "fish_omni_text", "vocab_size": VOCAB, "hidden_size": TEXT_WIDTH, "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8, "linear_num_key_heads": 2, "linear_value_head_dim": 8,
            "linear_num_value_heads": 4, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 32, "intermediate_size": 32, "hidden_act": "silu",
            "max_position_embeddings": 2048, "rms_norm_eps": 1e-6, "tie_word_embeddings": False,
            "rope_parameters": {"partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1], "rope_theta": 10000.0, "rope_type": "default"},
        },
    }  # fmt: skip


def write_tokenizer(out):
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2} | {f"<0x{b:02X}>": b + 3 for b in range(256)} | {"\u2581": 259}
    flags = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
    added = [{"id": i, "content": t, **flags} for t, i in list(vocab.items())[:3]]
    added += [{"id": FIRST_SPECIAL + i, "content": t, **flags} for i, t in enumerate(SPECIAL)]
    tokenizer = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "pre_tokenizer": None, "post_processor": None,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {
            "type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
            "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
            "vocab": vocab, "merges": [],
        },
    }  # fmt: skip
    (out / "tokenizer.json").write_text(json.dumps(tokenizer, ensure_ascii=False))
    (out / "tokenizer_config.json").write_text(
        json.dumps(
            {"eos_token": "<|im_end|>", "tokenizer_class": "Qwen2Tokenizer", "chat_template": TEMPLATE}, indent=1
        )
    )
    (out / "generation_config.json").write_text(json.dumps({"eos_token_id": FIRST_SPECIAL + 1}))
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(out / "tokenizer.json"))


def randomize(module, generator):
    """Weights large enough that each position and each layer moves the output."""
    import torch

    for name, weight in module.named_parameters():
        if weight.ndim < 2:
            # norms and biases a little off their identity
            weight.data += 0.1 * torch.randn(weight.shape, generator=generator)
            continue
        fan_in = weight[0].numel() if "experts" not in name else weight.shape[-1]
        scale = 2.0 if any(part in name for part in ("q_proj", "k_proj")) else 1.0
        weight.data = scale * torch.randn(weight.shape, generator=generator) / math.sqrt(fan_in)
    # what the fixture stores
    module.load_state_dict({k: v.half().float() for k, v in module.state_dict().items()})


def tower(config):
    import audio_encoder_fish_atd as code
    import torch
    from configuration_fish_atd import FishAtdAudioEncoderConfig

    def exact(length, width, base=10000.0):
        angles = torch.outer(torch.arange(length).float(), 1.0 / base ** (torch.arange(0, width, 2).float() / width))
        return torch.stack([angles.cos(), angles.sin()], dim=-1)

    # the release rounds its rotary table to bf16 whatever it runs in, which moves f32 outputs by up to 1e-2
    code.precompute_freqs_cis = exact
    settings = {k: v for k, v in config["audio_encoder_config"].items() if k != "model_type"}
    return code.FishAtdAudioEncoder(FishAtdAudioEncoderConfig(**settings)).float().eval()


def tiny(code, out):
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    sys.path.insert(0, str(code))
    from audio_mel import LogMelSpectrogram

    out.mkdir(parents=True, exist_ok=True)
    config = tiny_config()
    torch.manual_seed(7)
    generator = torch.Generator().manual_seed(7)
    audio = tower(config)
    settings = {k: v for k, v in config["text_config"].items() if k not in ("model_type", "intermediate_size")}
    text = (
        Qwen3_5MoeForCausalLM._from_config(Qwen3_5MoeTextConfig(**settings), attn_implementation="eager").float().eval()
    )
    randomize(audio, generator)
    randomize(text, generator)
    weights = {f"audio_encoder.{k}": v for k, v in audio.state_dict().items()}
    for name, weight in text.state_dict().items():
        weights[name.replace("model.", "model.language_model.", 1)] = weight
    save_file({k: v.half().contiguous() for k, v in weights.items()}, out / "model.safetensors")
    (out / "config.json").write_text(json.dumps(config, indent=1))
    tokenizer = write_tokenizer(out)
    features = LogMelSpectrogram()
    pad, pad_id = "<|audio_pad|>", config["audio_pad_token_id"]
    goldens = {}
    for name, samples in CLIPS.items():
        clip = torch.from_numpy(sweep(samples))
        clip = torch.nn.functional.pad(clip, (0, -samples % PAD_MULTIPLE))
        with torch.no_grad():
            mel = features(clip)
            rows = audio(mel, torch.tensor([mel.shape[1]])).hidden_states
        # the README's prompt: a second of audio to a pair of markers
        blocks = [min(BLOCK_FRAMES, mel.shape[1] - start) for start in range(0, mel.shape[1], BLOCK_FRAMES)]
        tokens = [math.ceil(math.ceil(math.ceil(frames / 2) / 2) / 2) for frames in blocks]
        assert sum(tokens) == rows.shape[0], (tokens, rows.shape)
        heard = "".join(f"<|audio_start|>{pad * count}<|audio_end|>" for count in tokens)
        prompt = f"<|im_start|>user\n{heard}{QUESTION}<|im_end|>\n<|im_start|>assistant\n"
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        heard = torch.tensor(ids) == pad_id
        steps = []
        for _ in range(STEPS):
            with torch.no_grad():
                embeds = text.get_input_embeddings()(torch.tensor(ids))
                embeds[: len(heard)][heard] = rows
                logits = text(inputs_embeds=embeds[None], use_cache=False).logits[0, -1]
            logprobs = logits.float().log_softmax(-1)
            token = int(logprobs.argmax())
            steps.append([token, round(float(logprobs[token]), 6)])
            ids.append(token)

        def keep(table, wanted):
            wanted = [row for row in wanted if row < len(table)]
            return {str(row % len(table)): [round(x, 5) for x in table[row].tolist()] for row in wanted}

        goldens[name] = {
            "samples": samples, "blocks": tokens, "frames": mel.shape[1], "mel": keep(mel.T, FRAMES),
            "tower": keep(rows, ROWS), "steps": steps,
        }  # fmt: skip
        print(name, tokens, steps)
    (out / "goldens.json").write_text(json.dumps(goldens))
    for path in out.iterdir():
        path.chmod(0o644)
        print(path.stat().st_size, path.name)


def ask(url, out, wavs, question, max_tokens):
    import time

    import requests

    answers = {}
    for wav in wavs:
        data = base64.b64encode(Path(wav).read_bytes()).decode()
        content = [
            {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
            {"type": "text", "text": question},
        ]
        body = {
            "model": "default", "messages": [{"role": "user", "content": content}], "temperature": 0, "top_k": 1,
            "max_tokens": max_tokens, "logprobs": True, "chat_template_kwargs": {"enable_thinking": False}, "enable_thinking": False,
        }  # fmt: skip
        start = time.monotonic()
        answer = requests.post(f"{url}/v1/chat/completions", json=body, timeout=280)
        answer.raise_for_status()
        answer = answer.json()
        choice = answer["choices"][0]
        text, tokens = choice["message"]["content"], answer["usage"]["prompt_tokens"]
        steps = [[step["token"], round(step["logprob"], 5)] for step in choice["logprobs"]["content"]]
        answers[Path(wav).name] = {"text": text, "prompt_tokens": tokens, "steps": steps}
        print(f"{Path(wav).name} {time.monotonic() - start:.1f} s | {tokens} prompt tokens | {text}", flush=True)
    out.write_text(json.dumps(answers, ensure_ascii=False, indent=1))


def words(text):
    return "".join(c.lower() if c.isalnum() else " " for c in text.replace("'", "")).split()


def compare(ours, theirs):
    import difflib
    from itertools import takewhile

    ours, theirs = json.loads(ours.read_text()), json.loads(theirs.read_text())
    for name in ours:
        a, b = ours[name], theirs[name]
        alike = difflib.SequenceMatcher(None, words(a["text"]), words(b["text"]), autojunk=False).ratio()
        same = list(takewhile(lambda pair: pair[0][0] == pair[1][0], zip(a["steps"], b["steps"])))
        apart = [abs(x[1] - y[1]) for x, y in same]
        print(
            f"{name}: prompt {a['prompt_tokens']} and {b['prompt_tokens']} tokens, words alike {alike:.4f}, the first "
            f"{len(same)} of {len(a['steps'])} tokens the same, log-probabilities apart by "
            f"{sum(apart) / max(len(apart), 1):.4f} on average"
        )
        if len(same) < min(len(a["steps"]), len(b["steps"])):
            print(f"  then {a['steps'][len(same)]} and {b['steps'][len(same)]}")
        if a["text"] != b["text"]:
            print(f"  {a['text']}\n  {b['text']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="AUDIO_CODE, the server's URL, or the first file to compare")
    parser.add_argument("mode", choices=["tiny", "ask", "compare"])
    parser.add_argument("out", type=Path)
    parser.add_argument("wavs", nargs="*")
    parser.add_argument("--question", default="Transcribe this recording word for word. Write only the transcript.")
    parser.add_argument("--max-tokens", type=int, default=400)
    args = parser.parse_args()
    if args.mode == "tiny":
        tiny(Path(args.source), args.out)
    elif args.mode == "ask":
        ask(args.source, args.out, args.wavs, args.question, args.max_tokens)
    else:
        compare(Path(args.source), args.out)


if __name__ == "__main__":
    main()
