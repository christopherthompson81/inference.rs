#!/usr/bin/env python3
"""The published MAI-Code GGUF and its DFlash drafter, against llama.cpp.

llama-server answers first and leaves the GPU, then our library loads the same file:
  - conversations (tools, a call and its result, reasoning efforts) become the same prompt tokens,
  - ours scores llama.cpp's greedy answers: how often its next token is ours too, and how far their log probabilities are,
  - a request that needs its tool gets a call,
  - with --drafter, both draft the same answers: the share of drafts taken, and the speed with and without.

The experts stay in host memory on both sides (--expert-cache slots a layer on the GPU for ours). Needs what
scripts/maion_coder_parity.py needs, and a built llama-server.

usage: PYTHONPATH=bindings/python scripts/maion_coder_published_parity.py <llama.cpp checkout> <its build dir>
           --model FILE [--drafter FILE] [--expert-cache N] [--device cpu|cuda:0]
"""

import argparse
import contextlib
import json
import math
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True

import maion_coder_parity as maion
import torch

SERVER_START_SECONDS = 900
REPLY_SECONDS = 1800
CONTEXT = 16384
DRAFTS = 3
ANSWER = 160
TOP_TOKENS = 20
CALL_TOKENS = 512
# both sides round 2-bit weights' activations their own way
MIN_AGREEMENT = 0.93
# a choice of llama.cpp's this far over its second, in nats, is no near tie
CLEAR_GAP = 0.5
MAX_ACCEPTED_APART = 0.1

TOOL = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "Lists a folder.",
        "parameters": {
            "type": "object",
            "required": ["path"],
            "additionalProperties": False,
            "properties": {
                "path": {"type": "string", "description": "The folder"},
                "depth": {"type": "integer", "default": 1},
                "kind": {"type": "string", "enum": ["file", "folder"]},
            },
        },
    },
}
SYSTEM = {"role": "system", "content": "You edit code."}
ASKED = {"role": "user", "content": "What is in src?\n\tAnd in caf\u00e9/?"}
CALL = {
    "role": "assistant",
    "content": None,
    "reasoning_content": "Look first.",
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "list_files", "arguments": '{"path": "src"}'},
        }
    ],
}
RESULT = {"role": "tool", "tool_call_id": "call_1", "content": '["main.rs"]'}
CONVERSATIONS = {
    "a question": {"messages": [ASKED]},
    "a system prompt": {"messages": [SYSTEM, ASKED]},
    "tools": {"messages": [SYSTEM, ASKED], "tools": [TOOL]},
    "a call's result": {"messages": [SYSTEM, ASKED, CALL, RESULT], "tools": [TOOL]},
    "a later turn": {
        "messages": [ASKED, {"role": "assistant", "content": "main.rs."}, ASKED]
    },
    "low effort": {
        "messages": [ASKED],
        "chat_template_kwargs": {"reasoning_effort": "low"},
    },
    "high effort": {
        "messages": [ASKED],
        "chat_template_kwargs": {"reasoning_effort": "high"},
    },
}


@contextlib.contextmanager
def llama_server(build, *args):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    with tempfile.TemporaryFile("w+") as log:
        process = subprocess.Popen(
            [
                build / "bin/llama-server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-c",
                str(CONTEXT),
                "-np",
                "1",
                "--no-warmup",
                "--jinja",
                *map(str, args),
            ],
            stdout=log,
            stderr=log,
            text=True,
        )

        def post(route, body):
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/{route}",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            return json.load(urllib.request.urlopen(request, timeout=REPLY_SECONDS))

        try:
            for _ in range(SERVER_START_SECONDS):
                time.sleep(1)
                with contextlib.suppress(urllib.error.HTTPError, urllib.error.URLError):
                    post("tokenize", {"content": ""})
                    break
                if process.poll() is not None:
                    break
            else:
                process.kill()
            if process.poll() is not None:
                log.seek(0)
                sys.exit(f"llama-server never answered: {log.read()[-2000:]}")
            yield post
        finally:
            process.terminate()
            process.wait()


def engine(args, drafter=None):
    import inference_rs as ir

    file = args.model.resolve()
    runtime = {
        "device": args.device,
        "paged_attn": True,
        "max_seqs": 1,
        "paged_cache": {"context_len": CONTEXT},
    }
    if args.expert_cache:
        runtime["moe_expert_cache"] = args.expert_cache
    if drafter:
        runtime["mtp"] = {
            "model": str(drafter),
            "n_predict": DRAFTS,
            "draft_sampling": "greedy",
        }
    model = {
        "GGUF": {
            "quantized_model_id": str(file.parent),
            "quantized_filename": file.name,
        }
    }
    return ir.JsonEngine(json.dumps({"model": model, "runtime": runtime}))


def greedy(post, prompt):
    reply = post(
        "completion",
        {
            "prompt": prompt,
            "n_predict": ANSWER,
            "temperature": 0,
            "return_tokens": True,
            "cache_prompt": False,
            "n_probs": TOP_TOKENS,
        },
    )
    timings = reply["timings"]
    steps = [
        {entry["id"]: entry["logprob"] for entry in step["top_logprobs"]}
        for step in reply["completion_probabilities"]
    ]
    return {
        "tokens": reply["tokens"],
        "steps": steps,
        "speed": timings["predicted_per_second"],
        "drafts": [timings.get("draft_n", 0), timings.get("draft_n_accepted", 0)],
    }


def llama_cpp_answers(args, drafter=None):
    """Each conversation's prompt tokens and llama.cpp's greedy answer."""
    server = ["-m", args.model]
    if args.device == "cpu":
        server += ["-ngl", "0"]
    else:
        server += ["-ngl", "999", "--cpu-moe"]
    if drafter:
        server += [
            "-md",
            drafter,
            "--spec-type",
            "draft-dflash",
            "--spec-draft-ngl",
            server[3],
            "--spec-draft-n-max",
            DRAFTS,
            "--spec-draft-p-min",
            "0",
        ]
    answers = {}
    with llama_server(args.build.resolve(), *server) as post:
        for name, request in CONVERSATIONS.items():
            text = post("apply-template", request)["prompt"]
            prompt = post(
                "tokenize",
                {"content": text, "parse_special": True, "add_special": False},
            )["tokens"]
            answers[name] = {"text": text, "prompt": prompt} | greedy(post, prompt)
    return answers


def check_prompts(ours, answers):
    failed = False
    for name, request in CONVERSATIONS.items():
        theirs = answers[name]["prompt"]
        tokens = json.loads(
            ours.tokenize_chat(json.dumps({"model": "default"} | request))
        )["tokens"]
        print(f"prompt of {name}: {len(theirs)} tokens, same {tokens == theirs}")
        if tokens != theirs:
            failed = True
            print("llama.cpp:", answers[name]["text"])
            print(
                "ours:",
                json.loads(
                    ours.detokenize(
                        json.dumps({"tokens": tokens, "skip_special_tokens": False})
                    )
                ),
            )
    return failed


def check_scores(ours, answers):
    """Ours reads llama.cpp's answers, so a step's scores never follow from an earlier difference."""
    agreed = rows = 0
    largest = 0.0
    for name, answer in answers.items():
        prompt, tokens = answer["prompt"], answer["tokens"]
        scores, logits = ours.prompt_logits(
            json.dumps({"prompt": prompt + tokens, "output": "logits"})
        )
        vocab = json.loads(scores)["vocab_size"]
        same, apart = 0, []
        for step, theirs in enumerate(answer["steps"]):
            row = len(prompt) - 1 + step
            logprobs = torch.tensor(
                logits[row * vocab : (row + 1) * vocab]
            ).log_softmax(-1)
            first, second = sorted(theirs, key=theirs.get, reverse=True)[:2]
            choice = logprobs.argmax().item()
            same += choice == first
            if choice != first:
                gap = theirs[first] - theirs[second]
                largest = max(largest, gap)
                print(
                    f"  step {step}: llama.cpp {first}, {gap:.3f} nats over {second}; "
                    f"ours {choice}, {(logprobs[choice] - logprobs[first]).item():.3f} over {first}"
                )
            apart += [
                abs(logprobs[token].item() - logprob) * math.exp(logprob)
                for token, logprob in theirs.items()
            ]
        agreed, rows = agreed + same, rows + len(answer["steps"])
        print(
            f"{name}: next token {same}/{len(answer['steps'])}, "
            f"log probabilities {sum(apart) / len(answer['steps']):.3g} apart a step, weighted"
        )
    print(
        f"next token agrees on {agreed}/{rows} = {agreed / rows:.3f}, the clearest miss {largest:.3f} nats"
    )
    return agreed < MIN_AGREEMENT * rows or largest > CLEAR_GAP


def check_call(ours):
    request = {
        "model": "default",
        "messages": [SYSTEM, ASKED],
        "tools": [TOOL],
        "max_tokens": CALL_TOKENS,
        "temperature": 0.0,
    }
    choice = json.loads(ours.chat(json.dumps(request)))["choices"][0]
    message = choice["message"]
    calls = [call["function"] for call in message.get("tool_calls") or []]
    print(
        f"a tool's question: {choice['finish_reason']}, reasoning {message.get('reasoning_content')!r}, "
        f"content {message.get('content')!r}, calls {calls}"
    )
    return (
        choice["finish_reason"] != "tool_calls"
        or not calls
        or calls[0]["name"] != TOOL["function"]["name"]
    )


def drafted(ours):
    stats = json.loads(ours.speculative_stats())["data"]
    return [
        sum(model[f"draft_tokens_{what}"] for model in stats)
        for what in ("proposed", "accepted")
    ]


def answer_ours(ours, label, answers):
    """Ours answers the same prompts on its own: its speed, and the drafts it made and took."""
    before, tokens, seconds = drafted(ours), 0, 0.0
    for answer in answers.values():
        request = {
            "model": "default",
            "prompt": answer["prompt"],
            "max_tokens": ANSWER,
            "temperature": 0.0,
        }
        usage = json.loads(ours.completion(json.dumps(request)))["usage"]
        tokens += usage["completion_tokens"]
        seconds += usage["completion_tokens"] / usage["avg_compl_tok_per_sec"]
    made, taken = (
        after - was for after, was in zip(drafted(ours), before, strict=True)
    )
    print(
        f"ours, {label}: {tokens / seconds:.1f} tokens/s, {taken} of {made} drafts taken"
    )
    return taken / made if made else 0.0


def report_theirs(label, answers):
    tokens = sum(len(answer["tokens"]) for answer in answers.values())
    seconds = sum(
        len(answer["tokens"]) / answer["speed"] for answer in answers.values()
    )
    made, taken = (
        sum(answer["drafts"][i] for answer in answers.values()) for i in range(2)
    )
    print(
        f"llama.cpp, {label}: {tokens / seconds:.1f} tokens/s, {taken} of {made} drafts taken"
    )
    return taken / made if made else 0.0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("llama_cpp", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--drafter", type=Path)
    parser.add_argument("--expert-cache", type=int)
    parser.add_argument("--device", default="cpu", choices=maion.TOLERANCE)
    args = parser.parse_args()

    answers = llama_cpp_answers(args)
    report_theirs("no drafter", answers)
    with engine(args) as ours:
        failed = (
            check_prompts(ours, answers)
            | check_scores(ours, answers)
            | check_call(ours)
        )
        answer_ours(ours, "no drafter", answers)
    if args.drafter:
        theirs = report_theirs("drafting", llama_cpp_answers(args, args.drafter))
        with engine(args, args.drafter) as ours:
            share = answer_ours(ours, "drafting", answers)
        failed |= not share or share < theirs - MAX_ACCEPTED_APART
    sys.exit(failed)


if __name__ == "__main__":
    main()
