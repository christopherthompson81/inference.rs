#!/usr/bin/env python3
"""Parity of a decision model's GGUF pair with llama.cpp, or with the Python its publisher ships, on /v1/systemone:
choice, score and noul questions over text of several lengths, images, and audio where the projector takes it. Compares
every probability and the prompt's token count. The confidence of a choice or a score is derived from the probabilities and
jumps where two options tie, so it is not compared.

Not part of local_ci.sh: it needs an `inference` and a llama.cpp build and the files in a local directory. --published
runs the checkpoint's own Python, --set-size questions a prompt; read it first.

usage: decision_parity.py MODEL.gguf MMPROJ.gguf (--llama-server BINARY | --published CHECKPOINT) [--inference BINARY]
         [--port 18494] [--image FILE]... [--audio FILE.wav]... [--dtype auto] [--tolerance 0.06] [--mixed] [--alone]
         [--media-state TEXT] [--llama-args=ARGS] [--inference-args=ARGS]
         [--multiple] [--number] [--box] [--value] [--set-size N] [--score-readout median|mean|argmax] [--abstain-below SHARE]
         [--tok-model-id REPO --ocr PAGE.png RENDER.png TEXT.txt...]   (MiniCPM-OCR-Jev, which answers nothing else)
"""

import argparse
import base64
import shlex
import subprocess
import sys
import tempfile
import urllib.error
from pathlib import Path

from lfm2_embedding_parity import SENTENCE, post, wait_ready

BATCH = 16384
SURE = 0.85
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
# read as the tokenizer's numbers, as a score's codes, as a choice's codes, and as those past the alphabet
NUMBERS = {
    "days": {"type": "number", "instructions": "How many days late was it?", "range": [0, 10], "step": 1},
    "mood": {"type": "number", "instructions": "How happy is the writer?", "range": [-1, 1], "step": 0.25},
    "share": {"type": "number", "instructions": "How likely is a refund?", "range": [0, 1], "step": 0.05},
    "cost": {"type": "number", "instructions": "What does the damage cost?", "range": [0, 1000], "unit": "euros"},
    "year": {"type": "number", "instructions": "Which year is it?", "range": [1950, 2050], "step": 1},
}
LANGUAGES = """Arabic Basque Bengali Breton Bulgarian Catalan Croatian Czech Danish Dutch Estonian Finnish French Frisian
German Greek Hebrew Hindi Hungarian Icelandic Irish Italian Japanese Korean Latin Latvian Maltese Norwegian Polish Romanian
English Russian Serbian Slovak Spanish Swedish Thai Turkish Welsh Zulu""".split()
MANY = {"type": "choice", "instructions": "Which language is it in?", "criteria": dict.fromkeys(LANGUAGES)}
MEDIA_NUMBERS = {
    "shapes": {"type": "number", "instructions": "How many things does it show?", "range": [0, 20], "step": 1},
    "dark": {"type": "number", "instructions": "How dark is it?", "range": [0, 1], "step": 0.1, "unit": "of 1"},
}
BOXES = {
    "main": {"type": "box", "instructions": "Where is the largest circle?"},
    "title": {"type": "box", "instructions": "Where is the title?"},
    "absent": {"type": "box", "instructions": "Where is the giraffe?"},
    "circles": {"type": "boxes", "instructions": "Every circle."},
    "few": {"type": "boxes", "instructions": "Every circle.", "max": 3},
    "lines": {"type": "boxes", "instructions": "Every line of text."},
    "one": {"type": "boxes", "instructions": "Every line of text.", "max": 1},
}
# states a value is read from, with the questions about each
VALUES = {
    "order": ("Order 4711 of 3 April 2026: 12 lamps for EUR 1.250,50, less 5% if paid by 17/04/2026.\nShip to the back door.", {
        "total": {"type": "number", "instructions": "What does the order cost?"},
        "discount": {"type": "number", "instructions": "What is the discount?"},
        "lamps": {"type": "number", "instructions": "How many lamps are ordered?", "unit": "lamps"},
        "ordered": {"type": "date", "instructions": "When was it ordered?"},
        "due": {"type": "date", "instructions": "Until when does the discount hold?"},
        "address": {"type": "text", "instructions": "Where should it be shipped to?"},
        "phone": {"type": "text", "instructions": "What is the phone number?"}}),
    "json": ({"id": 7, "lines": [{"item": "a \"blue\" lamp", "price": 1250.5}, {"item": "bulb", "price": 3}],
              "note": "due 03/04/2026 (dd/mm/yyyy)\nleave it at the door"}, {
        "first": {"type": "text", "instructions": "What is the first item?"},
        "price": {"type": "number", "instructions": "What does the lamp cost?"},
        "due": {"type": "date", "instructions": "When is it due?"},
        "where": {"type": "text", "instructions": "Where should it be left?"}}),
    "chinese": ("\u8ba2\u5355\u65e5\u671f\uff1a2026\u5e744\u67083\u65e5\uff0c\u603b\u4ef73.5\u4e07\u5143\u3002", {
        "total": {"type": "number", "instructions": "What is the total price?"},
        "ordered": {"type": "date", "instructions": "When was it ordered?"}}),
}
# "I don't know" beside options the text says nothing of, and beside one it names
UNKNOWN = {
    "courier": {"type": "choice", "instructions": "Which courier brought it?", "criteria": {
        "ups": "UPS", "dhl": "DHL", "post": "the post office", "idk": "I don't know."}},
    "subject": QUESTIONS["topic"] | {"criteria": QUESTIONS["topic"]["criteria"] | {"I do not know": None}},
}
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


def published(checkpoint, requests, options):
    import torch
    from transformers import AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True, dtype=dtype).to(device)
    replies = []
    for body in requests.values():
        with tempfile.TemporaryDirectory() as folder:
            media = []
            for i, url in enumerate(body.get("files", [])):
                kind, _, data = url.partition(";base64,")
                path = Path(folder) / f"{i}.{kind.rpartition('/')[2]}"
                path.write_bytes(base64.b64decode(data))
                media.append({"type": kind[len("data:"):].partition("/")[0], "path": str(path)})
            replies.append(model.system_one(body["state"], body["questions"], media, **options))
    del model
    torch.cuda.empty_cache()
    return replies


def part(key):
    """What a number of a reply says: an edge of a box, a presence, ..."""
    names = [name for name in key.split("/") if not name.isdigit()]
    return "edge" if names[-1] in ("top", "bottom", "left", "right") else names[-1]


def pair_boxes(expected, answer):
    """Puts our boxes in the order of the reference's: two whose left edges are as good as level swap on a rounding."""
    for key, theirs in expected["answers"].items():
        ours, theirs = answer["answers"][key].get("boxes"), theirs.get("boxes")
        if not ours or not theirs or len(ours) != len(theirs):
            continue
        apart = lambda a, b: sum(abs(a["box"][edge] - b["box"][edge]) for edge in b["box"])
        paired = []
        for box in theirs:
            paired.append(min(ours, key=lambda own: apart(own, box)))
            ours.remove(paired[-1])
        answer["answers"][key]["boxes"] = paired


def is_unsure(key, expected):
    """Whether `key` places a box the reference is not sure of: an edge is a median, which jumps between two likely ones."""
    box, last = key.removesuffix("/confidence").partition("/box/")[0], part(key)
    asked = expected.get("/".join(key.split("/")[:3]) + "/type")
    return asked in ("box", "boxes") and last in ("edge", "confidence") and expected.get(f"{box}/confidence", 1) < SURE


def distances(questions, expected, answer):
    """How far apart the numbers of two replies are, an estimate's as a share of its range, and the fields that differ."""
    apart, other = {}, {}
    for key in expected.keys() | answer.keys():
        ours, theirs = answer.get(key, "missing"), expected.get(key, "missing")
        question = questions.get(key.split("/")[2], {}) if key.startswith("/answers/") else {}
        low, high = question.get("range", (0, 1))
        value = question.get("type") == "number" and "range" not in question and key.endswith("/number")
        if key.endswith("/confidence") and question.get("type") in ("choice", "score"):
            continue
        if isinstance(ours, float) and isinstance(theirs, float) and not value:
            apart[key] = abs(ours - theirs) / (high - low)
        elif ours != theirs:
            other[key] = (ours, theirs)
    return apart, other


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("mmproj", type=Path)
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--llama-server")
    reference.add_argument("--published", type=Path)
    parser.add_argument("--inference", default="inference")
    parser.add_argument("--port", type=int, default=18494)
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--audio", action="append", default=[])
    parser.add_argument("--mixed", action="store_true", help="also ask about the first image and clip together")
    parser.add_argument("--alone", action="store_true",
                        help="one question a request: llama.cpp reads those of a request in one prompt for lfm3-d1")
    parser.add_argument("--multiple", action="store_true", help="also ask a choice of any number of options (lfm3-d1)")
    parser.add_argument("--number", action="store_true", help="also ask for numbers in a range (lfm3-d1)")
    parser.add_argument("--box", action="store_true", help="also ask where things are in each image (lfm3-d1)")
    parser.add_argument("--value", action="store_true", help="also read texts, numbers and dates (lfm3-d1)")
    parser.add_argument("--set-size", type=int, help="questions a prompt (lfm3-d1), ours one by default")
    parser.add_argument("--score-readout", choices=("median", "mean", "argmax"), help="how a score is read (lfm3-d1)")
    parser.add_argument("--abstain-below", type=float,
                        help="also ask choices with an \"I don't know\", with this share (lfm3-d1, llama.cpp only)")
    parser.add_argument("--ocr", action="append", nargs=3, metavar=("PAGE", "RENDER", "TEXT"), default=[])
    parser.add_argument("--tok-model-id")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--tolerance", type=float, default=0.06)
    parser.add_argument("--media-state", help="the state beside images and audio, none by default (Clef needs one)")
    parser.add_argument("--llama-args", default="", help="more arguments for llama-server, in one string")
    parser.add_argument("--inference-args", default="", help="more arguments for `inference serve`, in one string")
    args = parser.parse_args()
    requests = {name: {"state": state, "questions": QUESTIONS} for name, state in STATES.items()}
    for kind, files in (("image", args.image), ("audio", args.audio)):
        for i, file in enumerate(files):
            requests[f"{kind} {i}"] = {"state": args.media_state, "files": [data_url(file, kind)], "questions": MEDIA_QUESTIONS}
    if args.mixed:
        files = [data_url(args.audio[0], "audio"), data_url(args.image[0], "image")]
        requests["clip, image"] = {"state": args.media_state, "files": files, "questions": MEDIA_QUESTIONS}
        requests["image, clip"] = {"state": args.media_state, "files": files[::-1], "questions": MEDIA_QUESTIONS}
    if args.ocr:
        requests = {f"ocr {i}": {"state": Path(text).read_text(), "files": [data_url(page, "image"), data_url(render, "image")],
                                 "questions": {"match": {"type": "noul"}}}
                    for i, (page, render, text) in enumerate(args.ocr)}
    if args.multiple:
        for body in requests.values():
            body["questions"] = body["questions"] | {"several": MULTIPLE}
    if args.number:
        for name, body in requests.items():
            body["questions"] = body["questions"] | (NUMBERS | {"many": MANY} if name in STATES else MEDIA_NUMBERS)
    if args.box:
        for name, body in requests.items():
            if name.startswith("image ") and len(body["files"]) == 1:
                body["questions"] = body["questions"] | BOXES
    if args.value:
        requests |= {name: {"state": state, "questions": questions} for name, (state, questions) in VALUES.items()}
    if args.abstain_below:
        if args.published:
            parser.error("the published `system_one` has no `abstain_below`")
        for name in STATES:
            requests[name]["questions"] = requests[name]["questions"] | UNKNOWN
    options = {"score_readout": args.score_readout, "abstain_below": args.abstain_below, "set_size": args.set_size}
    options = {name: value for name, value in options.items() if value is not None}
    requests = {name: body | options for name, body in requests.items()}
    if args.alone:
        requests = {f"{name}, {key}": body | {"questions": {key: question}}
                    for name, body in requests.items() for key, question in body["questions"].items()}
    if args.published:
        reference = published(args.published, requests, {"set_size": 1} | options)
    else:
        reference = answers([args.llama_server, "-m", str(args.model), "--mmproj", str(args.mmproj), "-np", "1",
                             "-ngl", "99", "-b", str(BATCH), "-ub", str(BATCH), "-c", str(BATCH), "--port",
                             str(args.port), *shlex.split(args.llama_args)], args.port, requests)
    ours = answers([args.inference, "serve", "--format", "gguf", "-m", str(args.model.parent), "-f", args.model.name,
                    "--mmproj", args.mmproj.name, "-p", str(args.port), "--no-ui", "--dtype", args.dtype, *shlex.split(args.inference_args)]
                   + (["--tok-model-id", args.tok_model_id] if args.tok_model_id else []),
                   args.port, requests)
    failed, parts = False, {}
    for (name, body), expected, answer in zip(requests.items(), reference, ours):
        pair_boxes(expected, answer)
        expected, answer = (numbers({k: reply[k] for k in ("answers", "usage")}) for reply in (expected, answer))
        apart, other = distances(body["questions"], expected, answer)
        for key, off in apart.items():
            unsure = " (unsure)" if is_unsure(key, expected) else ""
            kind = f"{body['questions'][key.split('/')[2]]['type']} {part(key)}{unsure}"
            parts.setdefault(kind, []).append(off)
        apart = {key: off for key, off in apart.items() if not is_unsure(key, expected)}
        worst = max(apart, key=apart.get, default=None)
        failed |= bool(other) or worst is None or apart[worst] > args.tolerance
        print(f"{name}: {len(apart)} probabilities, off by {apart.get(worst, 0):.4f} ({worst}); "
              f"other fields {other or 'agree'}")
    for kind, off in sorted(parts.items()):
        print(f"{kind}: {len(off)} numbers, mean {sum(off) / len(off):.4f}, worst {max(off):.4f}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
