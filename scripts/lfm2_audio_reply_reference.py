#!/usr/bin/env python3
"""Regenerates tests/fixtures/lfm2_audio_tiny/replies.json: spoken chat replies of the tiny checkpoint that
lfm2_audio_speech_reference.py gives a voice.

LiquidAI's `liquid_audio` answers chats greedily in F32 with `generate_interleaved` and `generate_sequential`, run as
published but for the ids they compare with, which are the tiny tokenizer's. Random weights end neither text nor audio,
so two rows are set to make that happen inside a reply; the file holds those rows, the text tokens, the frames and the
samples. It also says how far a set of mistakes moves the samples, and fails when one is too close to be seen.

With `--published DIR` it answers a written and a spoken question as the real checkpoint `DIR` instead, the second read
from `--question` (a 16 kHz wav), and writes `DIR/replies.json` and the wav for the `lfm2_published` test.

`liquid_audio` comes from its wheel, unpacked in `--package`. Read it first: it runs as you.

usage: lfm2_audio_reply_reference.py --package DIR [--published DIR --question WAV]
"""

import argparse
import inspect
import json
import shutil
import sys
import tempfile
import types
import wave
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from safetensors.torch import load_file, save_file

from lfm2_audio_speech_reference import (AUDIO_START, CODEBOOKS, CODES, DEPTH, DETOKENIZER, detokenizer_shapes,
                                         load_detokenizer, model_shapes)
from lfm2_audio_tiny_reference import CONFIG, FIXTURES, SAMPLE_RATE, SHOWN_DIGITS, Reference, write_clip
from speech_reference import draw, rounded

TEXT_END, FRAME = 267, 268
TURN_END = 1
# the byte 0xff, in no text and dropped by the engine's detokenizer
NO_TEXT = 262
# what the published loops compare tokens with
PUBLISHED_IDS = {7: TURN_END, 128: AUDIO_START, 130: TEXT_END}
STEPS = 60
STRIDE = 61
PUBLISHED_STEPS = 200
PUBLISHED_STRIDE = 97
INTERLEAVED = "Respond with interleaved text and audio."
SPOKEN_TEXT = "Perform TTS. Use the UK female voice."
CLIP = 7000
QUESTION = "question.wav"
FIRST = "The tide turns at noon."
SECOND = "And after that?"
# turns of (role, clip samples, text), and the order of the reply
CHATS = [
    ("interleaved", [("system", 0, INTERLEAVED), ("user", 0, "Hello there")]),
    ("interleaved", [("system", 0, INTERLEAVED), ("user", CLIP, "")]),
    ("interleaved", [("system", 0, INTERLEAVED), ("user", 0, "Hello there"), ("assistant", 0, FIRST),
                     ("user", CLIP, SECOND)]),
    ("sequential", [("system", 0, SPOKEN_TEXT), ("user", 0, FIRST)]),
    ("sequential", [("system", 0, SPOKEN_TEXT), ("user", CLIP, "")]),
    # ends its turn
    ("sequential", [("system", 0, SPOKEN_TEXT), ("user", 0, "Ten")]),
    ("sequential", [("system", 0, SPOKEN_TEXT), ("user", 0, FIRST), ("assistant", 0, FIRST), ("user", 0, SECOND)]),
]
# a chat that only writes, as (system, clips, text)
WRITTEN = (None, [CLIP], "Hello there")
# the least a mistake may move some sample, as a part of the largest
VISIBLE = 0.05


def with_ids(function, ids):
    """`function` comparing with `ids`' values where it names their keys."""
    function = inspect.unwrap(function)
    code = function.__code__
    # exact ints only: a bool equals 1 and a float may too
    consts = tuple(ids.get(c, c) if type(c) is int else c for c in code.co_consts)
    assert consts != code.co_consts or not ids
    made = types.FunctionType(code.replace(co_consts=consts), function.__globals__, function.__name__,
                              function.__defaults__, function.__closure__)
    made.__kwdefaults__ = function.__kwdefaults__
    return made


class Replier:
    def __init__(self, reference, detokenizer, ids):
        model = type(reference.model)
        self.reference, self.model, self.detokenizer = reference, reference.model, detokenizer
        self.loops = {"interleaved": with_ids(model.generate_interleaved, {k: ids[k] for k in ids if k != 128}),
                      "sequential": with_ids(model.generate_sequential, {k: ids[k] for k in ids if k != 130})}

    def state(self, turns, clip):
        from liquid_audio import ChatState

        state = ChatState(self.reference.processor, dtype=torch.float32)
        for role, samples, text in turns:
            state.new_turn(role)
            if samples:
                state.add_audio(clip[:, :samples], SAMPLE_RATE)
            if text:
                state.add_text(text)
            state.end_turn()
        state.new_turn("assistant")
        return state

    @torch.no_grad()
    def steps(self, order, state, steps, seen=None):
        """What the loop yields; `seen` takes the last hidden state of every step."""
        kept = self.model.lfm.register_forward_hook(
            lambda _m, _a, out: None if seen is None else seen.append(out.last_hidden_state[0, -1].clone()))
        try:
            return [t.clone() for t in self.loops[order](self.model, **state, max_new_tokens=steps)]
        finally:
            kept.remove()

    @torch.no_grad()
    def samples(self, frames):
        return self.detokenizer(torch.stack(frames).T[None])[0]


def split(steps):
    """Text tokens, frames without those that end the audio, and one letter a step: text, audio, end."""
    kinds = "".join("t" if t.numel() == 1 else "e" if t[0] == CODES - 1 else "a" for t in steps)
    return ([int(t) for t, k in zip(steps, kinds) if k == "t"], [t for t, k in zip(steps, kinds) if k == "a"], kinds)


class Rows:
    """The tied rows that end the parts of a tiny reply, each won where it is asked for and near zero at the steps of
    those replies before that."""

    def __init__(self, replier, clip):
        self.replier, self.clip, self.set = replier, clip, []
        depth = replier.model.depth_embeddings[0]
        self.tables = {"lfm.embed_tokens.weight": [replier.model.lfm.embed_tokens.weight],
                       "depth_embeddings.0.embedding.weight": [depth.embedding.weight, depth.to_logits.weight]}

    @torch.no_grad()
    def zero(self, tensor, row):
        for table in self.tables[tensor]:
            table[row] = 0

    @torch.no_grad()
    def put(self, tensor, row, wins):
        """`wins` are chats and the step of each that `row` ends."""
        self.zero(tensor, row)
        inputs, logits = [], []
        for chat, step in wins:
            order, turns = CHATS[chat]
            seen = []
            kinds = split(self.replier.steps(order, self.replier.state(turns, self.clip), step + 1, seen))[2]
            if tensor.startswith("depth"):
                heard = [i for i, kind in enumerate(kinds) if kind == "a"]
                assert heard[-1] == step, (kinds, step)
                heads = [self.first_code(seen[i]) for i in heard]
            else:
                heads = seen
            inputs += heads
            top = (self.tables[tensor][-1] @ heads[-1]).max().item()
            logits += [0.0] * (len(heads) - 1) + [2 * top + 5]
        inputs, logits = torch.stack(inputs).double(), torch.tensor(logits).double()
        values = torch.linalg.pinv(inputs, rtol=1e-9) @ logits
        values = torch.tensor([round(x, SHOWN_DIGITS) for x in values.tolist()])
        for table in self.tables[tensor]:
            table[row] = values
        self.set.append({"tensor": tensor, "row": row, "values": values.tolist()})

    @torch.no_grad()
    def first_code(self, hidden):
        """What the first codebook's head reads after `hidden`."""
        model, seen = self.replier.model, []
        hook = model.depth_embeddings[0].to_logits.register_forward_pre_hook(lambda _m, a: seen.append(a[0].clone()))
        model._sample_audio_frame(hidden)
        hook.remove()
        return seen[0].flatten()


def write_checkpoint(work):
    listed, tensors = draw(model_shapes(), 1)
    _, detokenizer = draw(detokenizer_shapes(), 1 + len(listed))
    speech = json.loads((FIXTURES / "speech.json").read_text())
    base = load_file(FIXTURES / "model.safetensors")
    base["lfm.embed_tokens.weight"] = base["lfm.embed_tokens.weight"].float()
    base["lfm.embed_tokens.weight"][AUDIO_START] = torch.tensor(speech["audio_start_row"])
    tied = {f"depth_embeddings.{i}.to_logits.weight": tensors[f"depth_embeddings.{i}.embedding.weight"].clone()
            for i in range(CODEBOOKS)}
    tokenizer = json.loads((FIXTURES / "tokenizer.json").read_text())
    for token, name in ((TEXT_END, "<|text_end|>"), (FRAME, "<|reserved_116|>")):
        tokenizer["added_tokens"].append(tokenizer["added_tokens"][-1] | {"id": token, "content": name})
    (work / "tokenizer.json").write_text(json.dumps(tokenizer))
    shutil.copy(FIXTURES / "tokenizer_config.json", work)
    (work / "config.json").write_text(json.dumps(CONFIG | {"depthformer": DEPTH}))
    save_file(base | tensors | tied, work / "model.safetensors")
    return detokenizer


def recorded(replier, chats, clip, steps, stride):
    replies = []
    for order, turns in chats:
        state = replier.state(turns, clip)
        made = replier.steps(order, state, steps)
        text, frames, kinds = split(made)
        samples = replier.samples(frames) if frames else torch.zeros(0)
        replies.append({
            "order": order, "turns": [{"role": r, "clip": c, "text": t} for r, c, t in turns],
            "prompt_tokens": state.modality_flag.shape[1], "steps": kinds, "text": text,
            "frames": torch.stack(frames).tolist() if frames else [], "stride": stride, "samples": rounded(samples, stride),
            "transcript": replier.reference.processor.text.decode(text, skip_special_tokens=True),
        })
        print(order, state.modality_flag.shape[1], kinds, text)
    return replies


def published(checkpoint, question):
    shutil.copy(question, checkpoint / QUESTION)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reference = Reference(checkpoint, device)
    directory = checkpoint / "audio_detokenizer"
    config = json.loads((directory / "config.json").read_text())
    detokenizer = load_detokenizer(config, load_file(directory / "model.safetensors")).to(device)
    replier = Replier(reference, detokenizer, {})
    with wave.open(str(question)) as file:
        assert (file.getframerate(), file.getnchannels(), file.getsampwidth()) == (SAMPLE_RATE, 1, 2)
        clip = torch.frombuffer(bytearray(file.readframes(file.getnframes())), dtype=torch.int16).float()[None] / 32768
    chats = [
        ("interleaved", [("system", 0, INTERLEAVED), ("user", 0, "What causes the tides?")]),
        ("interleaved", [("system", 0, INTERLEAVED), ("user", clip.shape[1], "")]),
        ("sequential", [("system", 0, SPOKEN_TEXT), ("user", 0, FIRST)]),
    ]
    replies = recorded(replier, chats, clip, PUBLISHED_STEPS, PUBLISHED_STRIDE)
    (checkpoint / "replies.json").write_text(json.dumps(replies) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--published", type=Path)
    parser.add_argument("--question", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.package))
    if args.published:
        return published(args.published, args.question)
    with tempfile.TemporaryDirectory() as work:
        detokenizer = write_checkpoint(Path(work))
        reference = Reference(Path(work))
        clip = write_clip(Path(work) / "clip.wav")
    replier = Replier(reference, load_detokenizer(DETOKENIZER, detokenizer), PUBLISHED_IDS)
    rows = Rows(replier, clip)
    embeddings, first_codes = "lfm.embed_tokens.weight", "depth_embeddings.0.embedding.weight"
    # the engine keeps text off its placeholder for a frame; the published code has none, so there its row is zero
    placeholder = reference.model.lfm.embed_tokens.weight[FRAME].detach().clone()
    for row in (TEXT_END, FRAME):
        rows.zero(embeddings, row)
    rows.zero(embeddings, NO_TEXT)
    rows.set.append({"tensor": embeddings, "row": NO_TEXT, "values": [0.0] * CONFIG["lfm"]["hidden_size"]})
    rows.zero(first_codes, CODES - 1)
    rows.put(embeddings, TEXT_END, [(0, 20), (1, 20)])
    rows.put(first_codes, CODES - 1, [(0, 25), (1, 9), (3, 9)])
    replies = recorded(replier, CHATS, clip, STEPS, STRIDE)
    assert replies[0]["steps"][:26] == "t" * 6 + "a" * 12 + "ttt" + "aaaae", replies[0]["steps"]
    # what is left of a run of audio that ends early is text
    assert replies[2]["steps"].startswith("t" * 6 + "ae" + "t" * 7), replies[2]["steps"]
    assert replies[3]["steps"].startswith("t" + "a" * 8 + "et"), replies[3]["steps"]
    assert replies[5]["text"][-1] == TURN_END, replies[5]["steps"]
    with torch.no_grad():
        reference.model.lfm.embed_tokens.weight[FRAME] = placeholder
    system, clips, text = WRITTEN
    state = reference.chat(system, [clip[:, :samples] for samples in clips], text)
    tokens, logits = reference.answer(state)
    written = {"system": system, "clips": clips, "text": text, "prompt_tokens": state.modality_flag.shape[1],
               "tokens": tokens, "logits": [[round(x, SHOWN_DIGITS) for x in row] for row in logits.tolist()]}
    wrong = {}
    frames = [torch.tensor(f) for f in replies[0]["frames"]]
    samples = replier.samples(frames)
    changed = [f.clone() for f in frames]
    changed[len(changed) // 2][CODEBOOKS - 1] ^= 1
    moved = replier.samples(changed)
    wrong["one code"] = ((moved - samples).abs()[::STRIDE].max() / samples.abs().max()).item()
    print(wrong, "largest", samples.abs().max().item())
    (FIXTURES / "replies.json").write_text(json.dumps(
        {"rows": rows.set, "replies": replies, "written": written, "wrong": wrong}) + "\n")
    sys.exit("\n".join(f"{name} moves the speech by {by:.3g}" for name, by in wrong.items() if by < VISIBLE))


if __name__ == "__main__":
    main()
