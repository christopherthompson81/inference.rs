#!/usr/bin/env python3
"""Parity of a small vision-language model with its published implementation, both greedy, on a published checkpoint: a
text question, a question about each image, and, where the model takes it, one chat about two images with text between.
For the omni models also a question about each clip and each video (seen alone, then heard too), and a chat about an image
and a clip.
Prompt lengths, tokens and each step's highest log-probabilities are compared, in f32 on a GPU by their divergence; the
engine answers one at a time, the last again on a warm prefix cache, then all at once.

Not part of local_ci.sh: it needs an `inference` build and the checkpoint in a local directory.

usage: small_vlm_parity.py MODEL CHECKPOINT [IMAGE...] [--inference BINARY] [--port 18497] [--dtype f32]
         [--max-tokens 64] [--reference FILE] [--gguf MODEL,MMPROJ] [--gguf-reference LLAMA_SERVER] [--question TEXT]
         [--remote CODE_DIR] [--clips WAV...] [--videos FILE...]
"""

import argparse
import base64
import concurrent.futures
import json
import math
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch
from PIL import Image

from lfm2_embedding_parity import post, wait_ready
from small_vlm_tiny_reference import LATER_MODELS, MODELS, REMOTE_MODELS

ALL = MODELS | LATER_MODELS | REMOTE_MODELS
QUESTION = "Describe this image."
TEXT_ONLY = "Name three rivers in Europe."
SECOND = "And what does this other image show?"
ABOUT_CLIP = "What is said in this audio?"
ABOUT_VIDEO = "Describe this video, and what is said in it if anything."
SAMPLE_RATE = 16000
# what the omni models sample a video at, and the fewest frames
VIDEO_FPS, VIDEO_LEAST = 2, 4
TOP = 20
CONTEXT = 8192
# past this a step's log-probability counts as different
TOLERANCE = {"f32": 0.05, "bf16": 0.75}
LOWEST = -10
# off the CPU f32 attention rounds to f16 by design, which moves unlikely tokens most: judged by divergence instead
DIVERGENCE = 1e-3
LEAST_REST = 1e-9


def chats_of(images, question, together):
    one = [[("user", [i], question)] for i in range(len(images))]
    two = [("user", [0], question), ("assistant", [], "A scene."), ("user", [1], SECOND)]
    return [[("user", [], TEXT_ONLY)], *one, *([two] if together and len(images) > 1 else [])]


def media_chats(args):
    """The omni models' chats: `video` is seen alone, `heard` with its sound."""
    chats = [[("user", [("audio", i)], ABOUT_CLIP)] for i in range(len(args.clips))]
    # LFM3 takes a video's frames alone
    kinds = ["video"] if args.model.startswith("lfm3") else ["video", "heard"]
    chats += [[("user", [(kind, i)], ABOUT_VIDEO)] for i in range(len(args.videos)) for kind in kinds]
    if args.clips and args.images:
        chats.append([("user", [("image", 0)], QUESTION), ("assistant", [], "A scene."),
                      ("user", [("audio", 0)], ABOUT_CLIP)])
    return chats


def decoded(path, *options):
    return subprocess.run(["ffmpeg", "-v", "error", "-i", path, *options, "pipe:1"], capture_output=True,
                          check=True).stdout


def heard_in(path):
    return np.frombuffer(decoded(path, "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le"), dtype=np.float32)


def all_frames(path):
    """A video's frames and their rate."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                            "stream=width,height,r_frame_rate,nb_read_frames", "-of", "json", path],
                           capture_output=True, check=True)
    stream = json.loads(probe.stdout)["streams"][0]
    rate, base = map(int, stream["r_frame_rate"].split("/"))
    total = int(stream["nb_read_frames"])
    frames = np.frombuffer(decoded(path, "-f", "rawvideo", "-pix_fmt", "rgb24"), dtype=np.uint8)
    return frames.reshape(total, stream["height"], stream["width"], 3), rate / base


def frames_of(path):
    frames, rate = all_frames(path)
    total = len(frames)
    count = min(max(int(total / rate * VIDEO_FPS), VIDEO_LEAST), total)
    return np.stack([frames[int(i * total / count)] for i in range(count)])


def film_of(vlm, path):
    """A video's frames as its processor samples them, and what says when they were."""
    from transformers.video_utils import VideoMetadata

    frames, rate = all_frames(path)
    sampler = vlm.processor.video_processor
    kept = sampler.sample_frames(VideoMetadata(total_num_frames=len(frames), fps=rate), fps=sampler.fps)
    about = {"total_num_frames": len(frames), "fps": rate, "frames_indices": [int(i) for i in kept]}
    return frames[kept].transpose(0, 3, 1, 2), about


def with_media(vlm, args, turns):
    """The reference's turns, its clips and videos read from the files."""
    vlm.clip = lambda i: heard_in(args.clips[i])
    vlm.film = lambda i: film_of(vlm, args.videos[i])
    heard = any(kind == "heard" for _, shown, _ in turns for kind, _ in shown)
    vlm.video = lambda i: (frames_of(args.videos[i]), heard_in(args.videos[i]) if heard else None)
    return [(role, [("video" if kind == "heard" else kind, i) for kind, i in shown], text)
            for role, shown, text in turns]


def reference_answers(args, chats):
    """`(token, [(token, log-probability)])` steps, prompt length and text of each chat."""
    if args.reference and args.reference.exists():
        return json.loads(args.reference.read_text())
    vlm = ALL[args.model](args.checkpoint, args.remote)
    vlm.load(torch.bfloat16 if args.dtype == "bf16" else torch.float32, args.reference_device)
    images = [Image.open(path).convert("RGB") for path in args.images]
    answers = []
    for turns in chats:
        if args.clips or args.videos:
            turns = with_media(vlm, args, turns)
        inputs = vlm.inputs(turns, images)
        steps, stops = vlm.generate(inputs, args.max_tokens, TOP), vlm.stops()
        tokens = [step[0] for step in steps]
        text = vlm.processor.tokenizer.decode([t for t in tokens if t not in stops], skip_special_tokens=True)
        answers.append({"steps": steps, "prompt": inputs["input_ids"].shape[1], "text": text})
        print(f"reference: {answers[-1]['prompt']} tokens, {text!r}", flush=True)
    if args.reference:
        args.reference.write_text(json.dumps(answers))
    return answers


def part(args, item):
    """A content part: an image by its number, or a `(kind, number)` pair."""
    kind, i = item if isinstance(item, tuple) else ("image", item)
    path = {"image": args.images, "audio": args.clips}.get(kind, args.videos)[i]
    data = base64.b64encode(Path(path).read_bytes()).decode()
    if kind == "audio":
        return {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}
    if kind == "image":
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}
    return {"type": "video_url", "video_url": {"url": "data:video/x-matroska;base64," + data}}


def ask(args, turns):
    """An OpenAI-compatible server's answer, in the shape of `reference_answers`, and its cached prompt tokens."""
    messages = []
    for role, shown, text in turns:
        parts = [part(args, item) for item in shown]
        messages.append({"role": role, "content": parts + [{"type": "text", "text": text}] if parts else text})
    heard = any(isinstance(item, tuple) and item[0] == "heard" for _, shown, _ in turns for item in shown)
    options = {"mm_processor_kwargs": {"use_audio_in_video": True}} if heard else {}
    # the omni models' templates write no empty thinking block unless asked
    options |= {} if args.clips or args.videos else {"enable_thinking": False}
    reply = post(args.port, "/v1/chat/completions", {
        "model": "default", "temperature": 0, "max_tokens": args.max_tokens, "messages": messages, "logprobs": True,
        "repetition_penalty": 1.0,
        "top_logprobs": TOP} | options)
    choice = reply["choices"][0]
    steps = []
    for step in choice["logprobs"]["content"]:
        top = [(entry.get("token_id", entry.get("id")), entry["logprob"]) for entry in step["top_logprobs"]]
        steps.append((top[0][0], top))
    usage = reply["usage"]
    written = [choice["message"].get("reasoning_content"), choice["message"]["content"]]
    return ({"steps": steps, "prompt": usage["prompt_tokens"], "text": "".join(filter(None, written))},
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))


def serve(command, port, talk):
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_ready(port, server)
        return talk()
    finally:
        server.terminate()
        server.wait()


def plain(text):
    """The words alone: a server gives the thinking apart."""
    return text.replace("<think>", "").replace("</think>", "").split()


def divergence(steps):
    """The mean KL divergence of ours from the reference, over the reference's top tokens and the rest as one."""
    total = 0.0
    for (_, mine), (_, top) in steps:
        mine = dict(mine)
        shared = [(math.exp(value), math.exp(mine[token])) for token, value in top if token in mine]
        rest = [max(1 - sum(side), LEAST_REST) for side in zip(*shared)]
        total += sum(p * math.log(p / q) for p, q in [*shared, rest])
    return total / max(len(steps), 1)


def compare(label, ours, wanted, cached, tolerance, exact):
    pairs = list(zip(ours["steps"], wanted["steps"]))
    agree = next((i for i, (a, b) in enumerate(pairs) if a[0] != b[0]), len(pairs))
    worst = max((abs(value - theirs[token]) for (_, mine), (_, top) in pairs[:agree + 1] for theirs in [dict(top)]
                 for token, value in mine if token in theirs and max(value, theirs[token]) > LOWEST), default=0.0)
    same = plain(ours["text"]) == plain(wanted["text"]) and ours["prompt"] == wanted["prompt"]
    apart = divergence(pairs[:agree + 1])
    # no tolerance: by divergence and tokens
    off = worst > tolerance if tolerance else apart > DIVERGENCE or agree < len(wanted["steps"])
    failed = ours["prompt"] != wanted["prompt"] or off or (exact and not same)
    print(f"{label}: {'same' if same else 'DIFFERS'} for {agree} of {len(wanted['steps'])} tokens, off by {worst:.4f}, "
          f"KL {apart:.1e}, prompt {ours['prompt']} of {wanted['prompt']}, {cached} cached")
    if not same:
        print(f"  ours:      {ours['text']!r}\n  reference: {wanted['text']!r}")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=ALL)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument("--clips", nargs="*", default=[], type=Path)
    parser.add_argument("--videos", nargs="*", default=[], type=Path)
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
    if args.clips or args.videos:
        chats = [[(role, [("image", i) for i in shown], text) for role, shown, text in turns] for turns in chats]
        chats += media_chats(args)
    model = ["-m", str(args.checkpoint)]
    if args.gguf:
        text_file, projector = map(Path, args.gguf.split(","))
        model = ["--format", "gguf", "-m", str(text_file.parent), "-f", text_file.name, "--mmproj", projector.name]
    question = lambda chat: ask(args, chat)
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
    by_divergence = args.dtype == "f32" and not args.gguf and "--cpu" not in args.serve_args.split()
    tolerance = None if by_divergence else TOLERANCE[args.dtype]
    rounds = zip(["alone", "again", "together"], serve(command, args.port, talk), [expected, expected[-1:], expected])
    for name, answers, wanted in rounds:
        for i, ((ours, cached), theirs) in enumerate(zip(answers, wanted)):
            exact = args.dtype == "f32" and not args.gguf
            failed += compare(f"{name} {i}", ours, theirs, cached, tolerance, exact)
    sys.exit(f"{failed} answers differ" if failed else 0)


if __name__ == "__main__":
    main()
