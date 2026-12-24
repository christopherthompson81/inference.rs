#!/usr/bin/env python3
"""Parity of a small vision-language model with its published implementation, both greedy, on a published checkpoint: a
text question, a question about each image, and, where the model takes it, one chat about two images with text between.
Prompt lengths, tokens and each step's highest log-probabilities are compared; the engine answers one at a time, the
last again on a warm prefix cache, then all at once.

Not part of local_ci.sh: it needs an `inference` build and the checkpoint in a local directory.

usage: small_vlm_parity.py MODEL CHECKPOINT IMAGE... [--inference BINARY] [--port 18497] [--dtype f32]
         [--max-tokens 64] [--reference FILE] [--gguf MODEL,MMPROJ] [--gguf-reference LLAMA_SERVER] [--question TEXT]
         [--remote CODE_DIR]
"""

import argparse
import base64
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from PIL import Image

from lfm2_embedding_parity import post, wait_ready
from small_vlm_tiny_reference import LATER_MODELS, MODELS, REMOTE_MODELS

ALL = MODELS | LATER_MODELS | REMOTE_MODELS
QUESTION = "Describe this image."
TEXT_ONLY = "Name three rivers in Europe."
SECOND = "And what does this other image show?"
TOP = 20
CONTEXT = 8192
# past this a step's log-probability counts as different
TOLERANCE = {"f32": 0.05, "bf16": 0.75}
LOWEST = -10


def chats_of(images, question, together):
    one = [[("user", [i], question)] for i in range(len(images))]
    two = [("user", [0], question), ("assistant", [], "A scene."), ("user", [1], SECOND)]
    return [[("user", [], TEXT_ONLY)], *one, *([two] if together and len(images) > 1 else [])]


def reference_answers(args, chats):
    """`(token, [(token, log-probability)])` steps, prompt length and text of each chat."""
    if args.reference and args.reference.exists():
        return json.loads(args.reference.read_text())
    vlm = ALL[args.model](args.checkpoint, args.remote)
    vlm.load(torch.bfloat16 if args.dtype == "bf16" else torch.float32, args.reference_device)
    images = [Image.open(path).convert("RGB") for path in args.images]
    answers = []
    for turns in chats:
        inputs = vlm.inputs(turns, images)
        steps, stops = vlm.generate(inputs, args.max_tokens, TOP), vlm.stops()
        tokens = [step[0] for step in steps]
        text = vlm.processor.tokenizer.decode([t for t in tokens if t not in stops], skip_special_tokens=True)
        answers.append({"steps": steps, "prompt": inputs["input_ids"].shape[1], "text": text})
        print(f"reference: {answers[-1]['prompt']} tokens, {text!r}", flush=True)
    if args.reference:
        args.reference.write_text(json.dumps(answers))
    return answers


def ask(port, paths, turns, max_tokens):
    """An OpenAI-compatible server's answer, in the shape of `reference_answers`, and its cached prompt tokens."""
    url = lambda path: "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()
    messages = []
    for role, shown, text in turns:
        parts = [{"type": "image_url", "image_url": {"url": url(paths[i])}} for i in shown]
        messages.append({"role": role, "content": parts + [{"type": "text", "text": text}] if parts else text})
    reply = post(port, "/v1/chat/completions", {
        "model": "default", "temperature": 0, "max_tokens": max_tokens, "messages": messages, "logprobs": True,
        "top_logprobs": TOP, "enable_thinking": False})
    choice = reply["choices"][0]
    steps = []
    for step in choice["logprobs"]["content"]:
        top = [(entry.get("token_id", entry.get("id")), entry["logprob"]) for entry in step["top_logprobs"]]
        steps.append((top[0][0], top))
    usage = reply["usage"]
    return ({"steps": steps, "prompt": usage["prompt_tokens"], "text": choice["message"]["content"] or ""},
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))


def serve(command, port, talk):
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_ready(port, server)
        return talk()
    finally:
        server.terminate()
        server.wait()


def compare(label, ours, wanted, cached, tolerance, exact):
    pairs = list(zip(ours["steps"], wanted["steps"]))
    agree = next((i for i, (a, b) in enumerate(pairs) if a[0] != b[0]), len(pairs))
    worst = max((abs(value - theirs[token]) for (_, mine), (_, top) in pairs[:agree + 1] for theirs in [dict(top)]
                 for token, value in mine if token in theirs and max(value, theirs[token]) > LOWEST), default=0.0)
    same = ours["text"].strip() == wanted["text"].strip() and ours["prompt"] == wanted["prompt"]
    failed = ours["prompt"] != wanted["prompt"] or worst > tolerance or (exact and not same)
    print(f"{label}: {'same' if same else 'DIFFERS'} for {agree} of {len(wanted['steps'])} tokens, off by {worst:.4f}, "
          f"prompt {ours['prompt']} of {wanted['prompt']}, {cached} cached")
    if not same:
        print(f"  ours:      {ours['text']!r}\n  reference: {wanted['text']!r}")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=ALL)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--inference", default="inference")
    parser.add_argument("--port", type=int, default=18497)
    parser.add_argument("--dtype", choices=TOLERANCE, default="f32")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--reference", type=Path, help="keeps the reference's answers in this file, and reads them back")
    parser.add_argument("--reference-device", default="cpu")
    parser.add_argument("--remote", type=Path, help="a directory with published code Transformers lacks")
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--gguf", help="the text and projector GGUF paths, to serve in place of the checkpoint")
    parser.add_argument("--gguf-reference", help="llama.cpp's llama-server, to compare the GGUFs with")
    parser.add_argument("--reference-args", default="", help="more arguments for llama-server")
    parser.add_argument("--serve-args", default="", help="more arguments for `inference serve`")
    args = parser.parse_args()

    together = ALL[args.model].TWO_IMAGES
    chats = chats_of(args.images, args.question, together)
    model = ["-m", str(args.checkpoint)]
    if args.gguf:
        text_file, projector = map(Path, args.gguf.split(","))
        model = ["--format", "gguf", "-m", str(text_file.parent), "-f", text_file.name, "--mmproj", projector.name]
    question = lambda chat: ask(args.port, args.images, chat, args.max_tokens)
    if args.gguf_reference:
        command = [args.gguf_reference, "-m", str(text_file), "--mmproj", str(projector), "--port", str(args.port),
                   "-c", str(CONTEXT), "-np", "1", "-ngl", "99", "--jinja", *args.reference_args.split()]
        expected = serve(command, args.port, lambda: [question(chat)[0] for chat in chats])
    else:
        # a process of its own, so that its memory is free again before the engine loads
        with concurrent.futures.ProcessPoolExecutor(1) as alone:
            expected = alone.submit(reference_answers, args, chats).result()

    def talk():
        alone = [question(chat) for chat in chats]
        again = [question(chats[-1])]
        with concurrent.futures.ThreadPoolExecutor(len(chats)) as pool:
            return alone, again, list(pool.map(question, chats))

    command = [args.inference, "serve", "-p", str(args.port), "--no-ui", *model, "--dtype", args.dtype,
               "--pa-context-len", str(CONTEXT), *args.serve_args.split()]
    failed = 0
    rounds = zip(["alone", "again", "together"], serve(command, args.port, talk), [expected, expected[-1:], expected])
    for name, answers, wanted in rounds:
        for i, ((ours, cached), theirs) in enumerate(zip(answers, wanted)):
            exact = args.dtype == "f32" and not args.gguf
            failed += compare(f"{name} {i}", ours, theirs, cached, TOLERANCE[args.dtype], exact)
    sys.exit(f"{failed} answers differ" if failed else 0)


if __name__ == "__main__":
    main()
