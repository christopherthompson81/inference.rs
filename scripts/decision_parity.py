#!/usr/bin/env python3
"""Parity of a decision model's GGUF pair with llama.cpp on /v1/systemone: choice, score and noul questions over text of
several lengths, images, and audio where the projector takes it. Compares every probability and the prompt's token count.
A confidence is derived from the probabilities and jumps where two options tie, so it is not compared.

Not part of local_ci.sh: it needs an `inference` and a llama.cpp build and the files in a local directory.

usage: decision_parity.py MODEL.gguf MMPROJ.gguf --llama-server BINARY [--inference BINARY] [--port 18494]
         [--image FILE]... [--audio FILE.wav]... [--dtype auto] [--tolerance 0.06] [--mixed] [--alone] [--multiple]
         [--tok-model-id REPO --ocr PAGE.png RENDER.png TEXT.txt...]   (MiniCPM-OCR-Jev, which answers nothing else)
"""

import argparse
import base64
import json
import subprocess
import sys
import urllib.error
from pathlib import Path

from lfm2_embedding_parity import SENTENCE, post, wait_ready

BATCH = 16384
STATES = {
    "short": "The parcel arrived two days late and the box was crushed.",
    "chat": [{"role": "user", "content": "My order never came."}, {"role": "assistant", "content": "I will refund it."}],
    "object": {"ticket": 4120, "priority": 0.5, "open": True, "note": "\u8bf7\u5c3d\u5feb\u56de\u590d, merci"},
    "long": SENTENCE * 120 + "The bridge stayed open.",
}
QUESTIONS = {
    "topic": {"type": "choice", "instructions": "What is this about?", "criteria": {
        "delivery": "a parcel or an order", "weather": "rain, floods or storms", "sport": None}},
    "severity": {"type": "score", "instructions": "How serious is the problem?", "criteria": [
        "no problem at all", "a small annoyance", "a serious problem"]},
    "complaint": {"type": "noul", "instructions": "Is someone unhappy?"},
}
MULTIPLE = {"type": "choice", "multiple": True, "instructions": "Which of these does it show?", "criteria": {
    "damage": "something is broken", "refund": "money is given back", "a \"late\" delivery": None, "music": ""}}
MEDIA_QUESTIONS = {
    "kind": {"type": "choice", "instructions": "What does the file hold?", "criteria": {
        "speech": "a person speaking", "text": "a page of text", "photo": "a photograph", "music": "music"}},
    "clear": {"type": "noul", "instructions": "Is it of good quality?"},
}


def data_url(path, kind):
    return f"data:{kind}/{Path(path).suffix[1:]};base64,{base64.b64encode(Path(path).read_bytes()).decode()}"


def numbers(value, path=""):
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in numbers(item, f"{path}/{key}").items()}
    if isinstance(value, list):
        return {k: v for i, item in enumerate(value) for k, v in numbers(item, f"{path}/{i}").items()}
    return {path: value}


def answers(command, port, requests):
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_ready(port, server)
        replies = []
        for body in requests.values():
            try:
                replies.append(post(port, "/v1/systemone", body | {"model": "default"}))
            except urllib.error.HTTPError as error:
                sys.exit(f"{command[0]} answered {error.code}: {error.read().decode()[:400]}")
        return replies
    finally:
        server.terminate()
        server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("mmproj", type=Path)
    parser.add_argument("--llama-server", required=True)
    parser.add_argument("--inference", default="inference")
    parser.add_argument("--port", type=int, default=18494)
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--audio", action="append", default=[])
    parser.add_argument("--mixed", action="store_true", help="also ask about the first image and clip together")
    parser.add_argument("--alone", action="store_true",
                        help="one question a request: llama.cpp reads those of a request in one prompt for lfm3-d1")
    parser.add_argument("--multiple", action="store_true", help="also ask a choice of any number of options (lfm3-d1)")
    parser.add_argument("--ocr", action="append", nargs=3, metavar=("PAGE", "RENDER", "TEXT"), default=[])
    parser.add_argument("--tok-model-id")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--tolerance", type=float, default=0.06)
    args = parser.parse_args()
    requests = {name: {"state": state, "questions": QUESTIONS} for name, state in STATES.items()}
    for kind, files in (("image", args.image), ("audio", args.audio)):
        for i, file in enumerate(files):
            requests[f"{kind} {i}"] = {"state": None, "files": [data_url(file, kind)], "questions": MEDIA_QUESTIONS}
    if args.mixed:
        files = [data_url(args.audio[0], "audio"), data_url(args.image[0], "image")]
        requests["clip, image"] = {"state": None, "files": files, "questions": MEDIA_QUESTIONS}
        requests["image, clip"] = {"state": None, "files": files[::-1], "questions": MEDIA_QUESTIONS}
    if args.ocr:
        requests = {f"ocr {i}": {"state": Path(text).read_text(), "files": [data_url(page, "image"), data_url(render, "image")],
                                 "questions": {"match": {"type": "noul"}}}
                    for i, (page, render, text) in enumerate(args.ocr)}
    if args.multiple:
        for body in requests.values():
            body["questions"] = body["questions"] | {"several": MULTIPLE}
    if args.alone:
        requests = {f"{name}, {key}": body | {"questions": {key: question}}
                    for name, body in requests.items() for key, question in body["questions"].items()}
    reference = answers([args.llama_server, "-m", str(args.model), "--mmproj", str(args.mmproj), "-np", "1", "-ngl", "99",
                         "-b", str(BATCH), "-ub", str(BATCH), "-c", str(BATCH), "--port", str(args.port)],
                        args.port, requests)
    ours = answers([args.inference, "serve", "--format", "gguf", "-m", str(args.model.parent), "-f", args.model.name,
                    "--mmproj", args.mmproj.name, "-p", str(args.port), "--no-ui", "--dtype", args.dtype]
                   + (["--tok-model-id", args.tok_model_id] if args.tok_model_id else []),
                   args.port, requests)
    failed = False
    for name, expected, answer in zip(requests, reference, ours):
        expected, answer = (numbers({k: reply[k] for k in ("answers", "usage")}) for reply in (expected, answer))
        shared = {k for k in expected.keys() & answer.keys() if not k.endswith("/confidence")}
        apart = {k: abs(expected[k] - answer[k]) for k in shared if isinstance(expected[k], float)}
        other = [k for k in shared - apart.keys() if expected[k] != answer[k]]
        worst = max(apart, key=apart.get)
        chosen = {k for k in expected.keys() ^ answer.keys() if "/choices/" in k}
        failed |= bool(other) or bool(chosen) or apart[worst] > args.tolerance
        print(f"{name}: {len(apart)} probabilities, off by {apart[worst]:.4f} ({worst}); "
              f"other fields {'agree' if not other else {k: (answer[k], expected[k]) for k in other}}")
        if not apart or expected.keys() != answer.keys():
            print(f"  only one side has {sorted(expected.keys() ^ answer.keys())}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
