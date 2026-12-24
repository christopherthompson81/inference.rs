#!/usr/bin/env python3
"""Compares `inference serve` with Transformers on a GLM-4.xV checkpoint: a video file, sampled by each side itself, and
images. With --prompt-only the reference is the published processor alone, for a model too large to run twice.

usage: glm_video_parity.py CHECKPOINT --video FILE [--image FILE...] --inference BIN [--gguf TEXT,PROJECTOR] [--prompt-only]
"""

import argparse
import base64
import sys
from pathlib import Path

import small_vlm_parity as parity
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.video_utils import VideoMetadata

QUESTIONS = {"video": "What moves in this video, and in which direction?", "image": "What does this picture show?"}


def reference(args, items):
    processor = AutoProcessor.from_pretrained(args.checkpoint)
    model = None if args.prompt_only else AutoModelForImageTextToText.from_pretrained(args.checkpoint, dtype=torch.float32)
    answers = []
    for kind, path in items:
        content = [{"type": kind}, {"type": "text", "text": QUESTIONS[kind]}]
        text = processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                             enable_thinking=False, tokenize=False)
        if kind == "image":
            inputs = processor(text=[text], images=[Image.open(path).convert("RGB")], return_tensors="pt")
        else:
            frames, rate = parity.all_frames(path)
            metadata = VideoMetadata(total_num_frames=len(frames), fps=rate, duration=len(frames) / rate)
            inputs = processor(text=[text], videos=[frames], video_metadata=[metadata], do_sample_frames=True,
                               return_tensors="pt")
        prompt, steps = inputs["input_ids"].shape[1], []
        if model:
            inputs.pop("token_type_ids", None) if "mm_token_type_ids" in inputs else None
            out = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=False, output_logits=True,
                                 return_dict_in_generate=True)
            for logits in out.logits:
                values, ids = logits[0].float().log_softmax(-1).topk(parity.TOP)
                steps.append((ids[0].item(), list(zip(ids.tolist(), values.tolist()))))
            answer = processor.tokenizer.decode(out.sequences[0, prompt:], skip_special_tokens=True)
        else:
            answer = ""
        answers.append({"steps": steps, "prompt": prompt, "text": answer})
        print(f"reference: {kind}, {prompt} tokens, {answer!r}", flush=True)
    return answers


def ask(args, kind, path):
    mime = {"image": "image/png", "video": "video/x-matroska"}[kind]
    url = {"url": f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()}
    content = [{"type": f"{kind}_url", f"{kind}_url": url}, {"type": "text", "text": QUESTIONS[kind]}]
    reply = parity.post(args.port, "/v1/chat/completions", {
        "model": "default", "temperature": 0, "max_tokens": args.max_tokens, "logprobs": True, "top_logprobs": parity.TOP,
        "enable_thinking": False, "messages": [{"role": "user", "content": content}]})
    choice = reply["choices"][0]
    steps = [[(entry.get("token_id", entry.get("id")), entry["logprob"]) for entry in step["top_logprobs"]]
             for step in choice["logprobs"]["content"]]
    return {"steps": [(top[0][0], top) for top in steps], "prompt": reply["usage"]["prompt_tokens"],
            "text": choice["message"]["content"] or ""}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--image", type=Path, nargs="*", default=[])
    parser.add_argument("--inference", default="inference")
    parser.add_argument("--gguf", help="the text and projector GGUF paths, to serve in place of the checkpoint")
    parser.add_argument("--prompt-only", action="store_true")
    parser.add_argument("--dtype", choices=parity.TOLERANCE, default="f32")
    parser.add_argument("--serve-args", default="")
    parser.add_argument("--port", type=int, default=18498)
    parser.add_argument("--max-tokens", type=int, default=48)
    args = parser.parse_args()
    items = [("video", args.video), *(("image", path) for path in args.image)]
    expected = reference(args, items)
    model = ["-m", str(args.checkpoint)]
    if args.gguf:
        text, projector = map(Path, args.gguf.split(","))
        model = ["--format", "gguf", "-m", str(text.parent), "-f", text.name, "--mmproj", projector.name]
    command = [args.inference, "serve", "-p", str(args.port), "--no-ui", *model, "--dtype", args.dtype,
               "--pa-context-len", str(parity.CONTEXT), *args.serve_args.split()]
    ours = parity.serve(command, args.port, lambda: [ask(args, *item) for item in items])
    failed = 0
    for (kind, _), mine, theirs in zip(items, ours, expected):
        if args.prompt_only:
            print(f"{kind}: prompt {mine['prompt']} of {theirs['prompt']}, {mine['text']!r}")
            failed += mine["prompt"] != theirs["prompt"]
        else:
            exact = args.dtype == "f32" and not args.gguf
            failed += parity.compare(kind, mine, theirs, 0, parity.TOLERANCE[args.dtype], exact)
    sys.exit(f"{failed} answers differ" if failed else 0)


if __name__ == "__main__":
    main()
