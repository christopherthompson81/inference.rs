#!/usr/bin/env python3
"""Parity of LFM2-Audio with LiquidAI's `liquid_audio` on a published checkpoint, both greedy: transcripts of each clip,
answers to it and to a text question, and a system prompt with a clip and text. Tokens, prompt lengths and each
step's highest log-probabilities are compared; the engine answers one at a time, one of them again on a warm prefix cache,
then all at once. Both read each clip as 16 kHz 16-bit mono, so neither side's resampler is compared.

Not part of local_ci.sh: it needs an `inference` build, the checkpoint in a local directory, and the package unpacked
from its wheel in `--package` with its dependencies (accelerate, einops, librosa). Read the package first.

usage: lfm2_audio_parity.py CHECKPOINT WAV... --package DIR [--inference BINARY] [--port 18496] [--dtype f32]
         [--max-tokens 64] [--reference-device cpu] [--cpu] [--gguf MODEL,MMPROJ]
"""

import argparse
import base64
import concurrent.futures
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from lfm2_audio_tiny_reference import SAMPLE_RATE, Reference
from lfm2_embedding_parity import post, wait_ready

TRANSCRIBE = "Perform ASR."
QUESTION = "What is the speaker talking about?"
# past the block its clip ends in, so a repeat is served from the prefix cache
LONG_QUESTION = ("Listen to the whole recording first. Then describe, in two short sentences and without quoting the speaker "
                 "word for word, what the main point is, who might be interested in it, and whether the tone is formal.")
TEXT_ONLY = "Name three rivers in Europe."
TOP = 20
CONTEXT = 8192
IM_END = 7
# past this a step's log-probability counts as different
TOLERANCE = {"f32": 0.05, "bf16": 0.75}


def rate_16k(path, out):
    import soundfile
    import torchaudio

    samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(samples).mean(1)[None]
    soundfile.write(out, torchaudio.functional.resample(wave, rate, SAMPLE_RATE)[0].numpy(), SAMPLE_RATE, subtype="PCM_16")
    return str(out)


def read_clip(path):
    import soundfile

    return torch.from_numpy(soundfile.read(path, dtype="float32")[0])[None]


def ours(port, max_tokens, system, wavs, text):
    parts = [{"type": "input_audio", "input_audio": {
        "data": base64.b64encode(Path(wav).read_bytes()).decode(), "format": "wav"}} for wav in wavs]
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": parts + [{"type": "text", "text": text}] if parts else text})
    reply = post(port, "/v1/chat/completions", {
        "model": "default", "temperature": 0, "max_tokens": max_tokens, "messages": messages, "logprobs": True,
        "top_logprobs": TOP})
    choice = reply["choices"][0]
    steps = [{entry["token_id"]: entry["logprob"] for entry in step["top_logprobs"]}
             for step in choice["logprobs"]["content"]]
    cached = (reply["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return choice["message"]["content"], steps, reply["usage"]["prompt_tokens"], cached


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("wavs", nargs="+")
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--inference", default="inference")
    parser.add_argument("--port", type=int, default=18496)
    parser.add_argument("--dtype", choices=TOLERANCE, default="f32")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--reference-device", default="cpu")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--gguf", help="the text and projector GGUF paths, to serve in place of the checkpoint")
    args = parser.parse_args()
    sys.path.insert(0, str(args.package.resolve()))

    work = tempfile.TemporaryDirectory()
    wavs = [rate_16k(wav, Path(work.name) / f"{i}.wav") for i, wav in enumerate(args.wavs)]
    chats = [(None, [], TEXT_ONLY)]
    chats += [chat for wav in wavs for chat in ((TRANSCRIBE, [wav], ""), (None, [wav], QUESTION))]
    # last, and repeated at once while its blocks are cached
    chats.append((None, wavs[:2], LONG_QUESTION))
    reference = Reference(args.checkpoint, args.reference_device)
    expected = []
    for system, wavs, text in chats:
        state = reference.chat(system, [read_clip(wav) for wav in wavs], text)
        tokens, logits = reference.answer(state, args.max_tokens, stop=(IM_END,))
        text_of = reference.processor.text.decode(tokens, skip_special_tokens=True)
        expected.append((text_of, tokens, logits.log_softmax(-1).cpu(), state.modality_flag.shape[1]))
    del reference
    torch.cuda.empty_cache()

    model = ["-m", str(args.checkpoint)]
    if args.gguf:
        text_file, projector = map(Path, args.gguf.split(","))
        model = ["--format", "gguf", "-m", str(text_file.parent), "-f", text_file.name, "--mmproj", projector.name]
    server = subprocess.Popen(
        [args.inference, "serve", *(["--cpu"] if args.cpu else []), "-p", str(args.port), "--no-ui", *model,
         "--dtype", args.dtype, "--pa-context-len", str(CONTEXT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_ready(args.port, server)
        ask = lambda chat: ours(args.port, args.max_tokens, *chat)
        alone = [ask(chat) for chat in chats]
        again = [ask(chats[-1])]
        with concurrent.futures.ThreadPoolExecutor(len(chats)) as pool:
            together = list(pool.map(ask, chats))
    finally:
        server.terminate()
        server.wait()
    failed = 0
    for round_name, answers, references in (
            ("alone", alone, expected), ("again", again, expected[-1:]), ("together", together, expected)):
        for i, ((text, steps, prompt, cached), (wanted, tokens, logprobs, length)) in enumerate(zip(answers, references)):
            agree = next((j for j, (step, token) in enumerate(zip(steps, tokens))
                          if max(step, key=step.get) != token), min(len(steps), len(tokens)))
            worst = max((abs(value - logprobs[j, token].item()) for j in range(min(agree + 1, len(steps), len(tokens)))
                         for token, value in steps[j].items() if value > -10), default=0.0)
            same = text.strip() == wanted.strip() and prompt == length
            # rounding picks between near-equal tokens in half precision, and the texts part from there
            failed += prompt != length or worst > TOLERANCE[args.dtype] or (args.dtype == "f32" and not same)
            print(f"{round_name} {i}: {'same' if same else 'DIFFERS'} for {agree} of {len(tokens)} tokens, "
                  f"off by {worst:.4f}, prompt {prompt} of {length}, {cached} cached")
            if not same:
                print(f"  ours:      {text!r}\n  reference: {wanted!r}")
    sys.exit(f"{failed} answers differ" if failed else 0)


if __name__ == "__main__":
    main()
