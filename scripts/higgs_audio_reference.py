#!/usr/bin/env python3
"""Reference answers of Higgs Audio v3 STT from the code its release ships (Apache-2.0), run in float32.

usage: higgs_audio_reference.py CHECKPOINT tiny OUT                    a toy checkpoint with its goldens
       higgs_audio_reference.py CHECKPOINT transcribe OUT.json WAV...  the release's transcripts of 16 kHz mono clips
       higgs_audio_reference.py URL compare REF.json WAV...            a running `inference serve`'s against them

CHECKPOINT is a download of the release (`tiny` needs only its .py files). Needs transformers 4.51, which that code is
written for, librosa, accelerate and soundfile. The code is imported, so read it before running this. SDPA attention,
since eager adds the padding mask to the scores as 0 and 1 instead of masking.
"""

import argparse
import importlib
import json
import math
import sys
import types
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperFeatureExtractor, WhisperProcessor

RATE = 16_000
MELS, HIDDEN, TEXT_HIDDEN = 128, 16, 48
# bytes from 3 on, then the special tokens
SPECIAL = ["<|im_start|>", "<|im_end|>", "<|audio_bos|>", "<|audio_eos|>", "<|AUDIO|>", "<|AUDIO_OUT|>"]
FIRST_SPECIAL = 260
VOCAB = FIRST_SPECIAL + len(SPECIAL)
STEPS = 8
# one short chunk of a length no hop divides, and two chunks whose second is mostly padding
CLIPS = {"short": 20_810, "two_chunks": 77_777}
# the release's prompt, with its text swapped for one a byte tokenizer takes quickly
TEMPLATE = (
    "{%- for message in messages -%}{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' -}}"
    "{%- endfor -%}{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}"
)


def release(checkpoint, name):
    if "higgs_release" not in sys.modules:
        package = types.ModuleType("higgs_release")
        package.__path__ = [str(checkpoint)]
        sys.modules["higgs_release"] = package
    return importlib.import_module(f"higgs_release.{name}")


def collator(checkpoint, config):
    code = release(checkpoint, "transcribe")
    extractor = WhisperFeatureExtractor(feature_size=config.audio_encoder_config.num_mel_bins)
    # the collator reads nothing else of the processor, whose tokenizer the release does not ship
    processor = WhisperProcessor.__new__(WhisperProcessor)
    processor.feature_extractor = extractor
    code.WhisperProcessor = types.SimpleNamespace(from_pretrained=lambda _: processor)
    return code, code._create_collator(config)


def sweep(samples):
    t = np.arange(samples) / RATE
    return (0.3 * np.sin(2 * math.pi * (200 + 300 * t) * t)).astype(np.float32)


def tiny_config(checkpoint):
    code = release(checkpoint, "configuration_higgs_audio")
    ids = {token: FIRST_SPECIAL + i for i, token in enumerate(SPECIAL)}
    return code.HiggsAudio3Config(
        audio_encoder_config={
            "model_type": "higgs_audio_encoder", "num_mel_bins": MELS, "encoder_layers": 2,
            "encoder_attention_heads": 2, "encoder_ffn_dim": 64, "d_model": HIDDEN, "activation_function": "gelu",
            "max_source_positions": 200, "frame_rate": 25, "init_std": 0.3,
        },
        text_config={
            "model_type": "qwen3", "vocab_size": VOCAB, "hidden_size": TEXT_HIDDEN, "intermediate_size": 96,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
            "max_position_embeddings": 2048, "rope_theta": 1000000, "rms_norm_eps": 1e-6, "hidden_act": "silu",
            "tie_word_embeddings": True,
        },
        audio_num_codebooks=1, audio_codebook_size=1, audio_stream_bos_id=1, audio_stream_eos_id=2,
        audio_in_token_idx=ids["<|AUDIO|>"], audio_out_token_idx=ids["<|AUDIO_OUT|>"],
        audio_out_bos_token_id=None, audio_eos_token_id=ids["<|audio_eos|>"], pad_token_id=0,
        projector_type="mlp", projector_temporal_downsample=2, chunk_size_seconds=4.0,
        encoder_padding_method="longest", duplicate_audio_triplet=False, architectures=["HiggsAudio3Model"],
        attn_implementation="sdpa",
    )  # fmt: skip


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
        json.dumps({"eos_token": "<|im_end|>", "tokenizer_class": "Qwen2Tokenizer", "chat_template": TEMPLATE}, indent=1)
    )
    (out / "generation_config.json").write_text(json.dumps({"eos_token_id": FIRST_SPECIAL + 1}))
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(out / "tokenizer.json"))


def tiny(checkpoint, out):
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    config = tiny_config(checkpoint)
    torch.manual_seed(7)
    model = release(checkpoint, "modeling_higgs_audio").HiggsAudio3Model(config).float().eval()
    # the release's projector is 2048 wide whatever the model
    save_file({k: v.half().contiguous() for k, v in model.state_dict().items()}, out / "model.safetensors")
    model.load_state_dict({k: v.half().float() for k, v in model.state_dict().items()})
    saved = json.loads(config.to_json_string(use_diff=False))
    keep = {
        "architectures", "model_type", "audio_in_token_idx", "audio_adapter_type", "chunk_size_seconds",
        "encoder_padding_method", "projector_type", "projector_temporal_downsample", "duplicate_audio_triplet",
    }  # fmt: skip
    encoder = {
        "model_type", "num_mel_bins", "encoder_layers", "encoder_attention_heads", "encoder_ffn_dim", "d_model",
        "activation_function", "max_source_positions",
    }  # fmt: skip
    text = {
        "model_type", "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "max_position_embeddings", "rope_theta", "rms_norm_eps", "hidden_act",
        "tie_word_embeddings",
    }  # fmt: skip
    short = {k: v for k, v in saved.items() if k in keep}
    short["audio_encoder_config"] = {k: v for k, v in saved["audio_encoder_config"].items() if k in encoder}
    short["text_config"] = {k: v for k, v in saved["text_config"].items() if k in text}
    (out / "config.json").write_text(json.dumps(short, indent=1))
    tokenizer = write_tokenizer(out)
    prompt = "<|im_start|>user\nHi<|audio_bos|><|AUDIO|><|audio_eos|><|im_end|>\n<|im_start|>assistant\n"
    code, collate = collator(checkpoint, config)
    goldens = {}
    for name, samples in CLIPS.items():
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        steps = []
        for _ in range(STEPS):
            batch = asdict(collate([code._build_sample(sweep(samples), ids)]))
            batch = {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}
            for unused in ("reward", "group_id"):
                batch.pop(unused, None)
            # the release rounds its log-mel to bf16 whatever it runs in, which moves f32 logits by up to 1e-2
            features = batch["audio_features"]
            hook = model.audio_tower.register_forward_pre_hook(lambda _, args, exact=features: (exact, *args[1:]))
            with torch.no_grad():
                output = model(**batch, use_cache=False)
            hook.remove()
            logprobs = output.logits[0, output.attention_mask[0].bool()][-1].float().log_softmax(-1)
            token = int(logprobs.argmax())
            steps.append([token, float(logprobs[token])])
            ids = [*ids, token]
        audio = int(output.audio_in_mask.sum())
        goldens[name] = {"samples": samples, "audio_tokens": audio, "steps": steps}
        print(name, goldens[name])
    (out / "goldens.json").write_text(json.dumps(goldens, indent=1))
    for path in out.iterdir():
        path.chmod(0o644)
        print(path.stat().st_size, path.name)


def transcribe(checkpoint, out, wavs):
    import soundfile
    from transformers import AutoTokenizer

    # torch 2.11's memory-efficient kernel refuses the masks transformers 4.51 passes
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    modeling = release(checkpoint, "modeling_higgs_audio")
    model = modeling.HiggsAudio3Model.from_pretrained(
        checkpoint, torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    model = model.to("cuda").eval()
    # f32 takes 11 GB: the two large tables stay on the CPU, and the first parameter tells the release where the model is
    model.register_parameter("where", torch.nn.Parameter(torch.zeros(1, device="cuda")))
    for table in (model.embed_tokens, model.audio_decoder_proj.text_lm_head):
        table.to("cpu")
        table.register_forward_pre_hook(lambda _, args: tuple(x.cpu() for x in args))
        table.register_forward_hook(lambda _, args, out: out.cuda())
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model.audio_out_bos_token_id = tokenizer.convert_tokens_to_ids("<|audio_out_bos|>")
    model.audio_eos_token_id = tokenizer.convert_tokens_to_ids("<|audio_eos|>")
    code, code._cached_collator = collator(checkpoint, model.config)
    raw = []
    code._parse_output, parse = lambda text: raw.append(text) or parse(text), code._parse_output
    answers = {}
    for wav in wavs:
        pcm, rate = soundfile.read(wav, dtype="float32")
        text = code.transcribe(model, tokenizer, pcm, rate)
        answers[Path(wav).name] = {"text": text, "raw": raw[-1].split("assistant\n")[-1]}
        print(Path(wav).name, "|", text, flush=True)
    Path(out).write_text(json.dumps(answers, ensure_ascii=False, indent=1))


def compare(url, reference, wavs):
    import time

    import requests

    reference = json.loads(reference.read_text())
    differ = 0
    start = time.monotonic()
    for wav in wavs:
        with open(wav, "rb") as file:
            answer = requests.post(f"{url}/v1/audio/transcriptions", files={"file": file}, timeout=600)
        answer.raise_for_status()
        ours, theirs = answer.json()["text"], reference[Path(wav).name]["text"]
        if ours != theirs:
            differ += 1
            print(f"{Path(wav).name}\n  ours:   {ours}\n  theirs: {theirs}")
    print(f"{len(wavs)} clips, {differ} differ, {time.monotonic() - start:.1f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="or the server's URL to compare")
    parser.add_argument("mode", choices=["tiny", "transcribe", "compare"])
    parser.add_argument("out", type=Path)
    parser.add_argument("wavs", nargs="*")
    args = parser.parse_args()
    if args.mode == "tiny":
        tiny(Path(args.checkpoint), args.out)
    elif args.mode == "transcribe":
        transcribe(Path(args.checkpoint), args.out, args.wavs)
    else:
        compare(args.checkpoint, args.out, args.wavs)


if __name__ == "__main__":
    main()
