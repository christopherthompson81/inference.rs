#!/usr/bin/env python3
"""Regenerates tests/fixtures/lfm3_speech_tiny/{omni,audio}.json: what the tiny LFM3-Omni and LFM3-Audio of
small_vlm_tiny_reference.py say, read aloud and in chats.

The codec's weights are too large to commit, since the published code fixes its layers' width, so the files list their
names, shapes and scales, and both sides draw them from `noise`. The published code then speaks greedily in F32. It
spells the codebooks of a frame in an order it draws at random; here in the orders the engine draws from `SEED`, which
the test compares with its own. Random weights end neither text nor audio and open no speech, so a few rows are set to
make that happen inside a reply; the files hold those rows, the frames and the samples, and how far a set of mistakes
moves them. The script fails when one is too close to be seen.

usage: lfm3_speech_tiny_reference.py --remote-omni DIR --remote-audio DIR [--orders FILE]
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import torch

import small_vlm_tiny_reference as small_vlm
from lfm2_audio_tiny_reference import write_clip
from small_vlm_tiny_reference import published
from speech_reference import draw, patched, rounded

FIXTURES = small_vlm.FIXTURES.parent / "lfm3_speech_tiny"
SEED = 11
SHOWN_DIGITS = 6
STEPS, FRAMES = 48, 10
CLIP = 7000
STRIDE = 61
# the published code's own test of a repeat
PENALTY, WINDOW = 1.2, 4
READ, MIXED = "Perform TTS in British English using a male voice.", "Respond with interleaved text and audio."
TEXT = "The tide turns at noon."
# a `quantizer_dim` other than the codebooks' 24 levels, or nothing is projected
CODEC = {"model_type": "liquid_codec", "encoder_dim": 32, "encoder_conv_dim": 8, "stft_n_fft": 1280,
         "stft_hop_length": 320, "stft_win_length": 1280, "stft_frame_stack": 6, "quantizer_dim": 20, "fsq_levels": [4, 4],
         "n_q": 12, "decoder_window": 30, "sampling_rate": 24000}
CHATS = [
    ("interleaved", [("system", 0, MIXED), ("user", 0, "Hello there")]),
    ("interleaved", [("system", 0, MIXED), ("user", CLIP, "")]),
    ("sequential", [("system", 0, READ), ("user", 0, TEXT)]),
]
# a turn that `<|text_end|>` ends before it speaks, and that would speak next if it went on
SILENT = len(CHATS)
SILENT_TURNS = [("system", 0, READ), ("user", 0, "Say nothing.")]
SILENT_TOKENS = 3
# the step of each chat that a row wins: after its first six tokens, twelve frames and two more tokens, or at once
TEXT_ENDS, SPEECH_STARTS = [(0, 20), (1, 20), (SILENT, SILENT_TOKENS - 1)], [(2, 3)]
# and the frame of each that ends its audio
AUDIO_ENDS = [(0, 17), (1, 15), (2, 8)]
# the least a mistake may move some sample, as a part of the largest
VISIBLE = 0.05


def codec_shapes():
    """The half that decodes."""
    width, ff, head, heads, kv = CODEC["encoder_dim"], 2304, 64, 8, 2
    flat = CODEC["n_q"] * len(CODEC["fsq_levels"])
    inner = CODEC["quantizer_dim"]
    shapes = {"from_quantizer.weight": ([width, inner], 0.5), "from_quantizer.bias": ([width], 0.1),
              "quantizer.fsq.project_out.weight": ([inner, flat], 0.5), "quantizer.fsq.project_out.bias": ([inner], 0.1),
              "decoder.lfm.embedding_norm.weight": ([width], 1.0),
              "decoder.lin.weight": ([CODEC["stft_n_fft"] + 2, width], 0.3), "decoder.lin.bias": ([CODEC["stft_n_fft"] + 2], 0.1)}
    for i in range(8):
        p = f"decoder.lfm.layers.{i}"
        shapes |= {f"{p}.{name}.weight": ([width], 1.0)
                   for name in ("operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm")}
        shapes |= {f"{p}.feed_forward.w1.weight": ([ff, width], 0.2), f"{p}.feed_forward.w2.weight": ([width, ff], 0.05),
                   f"{p}.feed_forward.w3.weight": ([ff, width], 0.2)}
        if i in (2, 4, 6):
            shapes |= {f"{p}.self_attn.{name}.weight": shape for name, shape in {
                "q_proj": ([heads * head, width], 0.3), "k_proj": ([kv * head, width], 0.3),
                "v_proj": ([kv * head, width], 0.3), "o_proj": ([width, heads * head], 0.1),
                "gate_proj": ([heads, width], 0.3), "q_norm": ([head], 1.0), "k_norm": ([head], 1.0)}.items()}
        else:
            shapes |= {f"{p}.conv.conv.weight": ([width, 1, 7], 1.0), f"{p}.conv.in_proj.weight": ([3 * width, width], 0.3),
                       f"{p}.conv.out_proj.weight": ([width, width], 0.3)}
    return shapes


class Speaker:
    def __init__(self, vlm, orders):
        self.vlm, self.model, self.orders = vlm, vlm.model, orders
        self.language, self.depth = vlm.model.model.language_model, vlm.model.model.depth_decoder
        self.audio_out = vlm.token("<|audio_out|>")
        self.end = self.model.config.audio_eos_code

    def load_codec(self, tensors):
        kind = published(self.vlm.PACKAGE, self.vlm.remote, "modeling_liquid_codec").LiquidCodecModel
        config = published(self.vlm.PACKAGE, self.vlm.remote, "configuration_liquid_codec").LiquidCodecConfig
        self.codec = kind(config(**{k: v for k, v in CODEC.items() if k != "model_type"})).eval()
        renamed = {name.replace("quantizer.fsq.", "quantizer."): value for name, value in tensors.items()}
        missing, unexpected = self.codec.load_state_dict(renamed, strict=False)
        encodes = ("frontend.", "encoder.", "to_quantizer.", "quantizer.project_in.", "stft.", "decoder.istft.")
        assert not unexpected and all(name.startswith(encodes) for name in missing), (missing, unexpected)

    def inputs(self, turns, clip):
        content = lambda samples, text: [{"type": "audio"}] * bool(samples) + [{"type": "text", "text": text}] * bool(text)
        messages = [{"role": role, "content": content(samples, text) if samples else text} for role, samples, text in turns]
        text = self.vlm.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        heard = {"audio": [clip[:samples].numpy() for _, samples, _ in turns if samples]}
        seen = dict(self.vlm.processor(text=[text], return_tensors="pt", **{k: v for k, v in heard.items() if v}))
        return {name: value for name, value in seen.items() if torch.is_tensor(value)}

    @torch.no_grad()
    def reply(self, inputs, mode, steps, penalty=PENALTY):
        """The tokens and every frame, those that end the audio too, with the hidden states they came from."""
        orders, hidden, spelled = iter(self.orders), [], []

        def order(count, **_):
            picked = torch.tensor(next(orders))
            assert len(picked) == count
            spelled.append(int((picked == 0).nonzero()) // 4)
            return picked

        kept = self.language.register_forward_hook(lambda _m, _a, out: hidden.append(out.last_hidden_state[0, -1].clone()))
        heads, first = [], self.depth.depth_embeddings[0]
        logits = first.logits
        first.logits = lambda states: (heads.append(first.embedding_norm(states)[0].clone()), logits(states))[1]
        try:
            with patched(torch, "randperm", order):
                out = self.model.generate(
                    **inputs, generation_mode=mode, max_new_tokens=steps, do_sample=False, audio_temperature=0.0,
                    audio_top_k=0, audio_repetition_penalty=penalty, audio_repetition_window=WINDOW,
                    return_audio_eos=True, return_dict_in_generate=True)
        finally:
            kept.remove()
            del first.logits
        made = out.sequences[0, inputs["input_ids"].shape[1]:].tolist()
        frames = out.audio_codes[0].T
        # what the first codebook's head read when it was spelled
        read = [heads[3 * i + at] for i, at in enumerate(spelled)]
        return made, frames, hidden, read

    @torch.no_grad()
    def samples(self, frames):
        return self.codec.decode(frames.T[None]).audio_values[0]

    def kinds(self, made, frames):
        ends, kinds = iter((frames[:, 0] == self.end).tolist()), []
        for token in made:
            kinds.append("t" if token != self.audio_out else "e" if next(ends) else "a")
        return "".join(kinds)


class Rows:
    def __init__(self, speaker, clip):
        self.speaker, self.clip, self.set = speaker, clip, []

    def names(self, table, codebook):
        vlm, name = self.speaker.vlm, {"tokens": "model.language_model.embed_tokens.weight",
                                       "codes": f"model.depth_decoder.depth_embeddings.{codebook}.embedding.weight"}[table]
        if vlm.KIND == "Omni":
            return name
        old = next(old for old in vlm.NAMES if name.startswith(old))
        return vlm.NAMES[old] + name[len(old):]

    @torch.no_grad()
    def put(self, table, row, values, codebook=0):
        weight = self.speaker.language.embed_tokens.weight if table == "tokens" \
            else self.speaker.depth.depth_embeddings[codebook].embedding.weight
        values = torch.tensor([round(x, SHOWN_DIGITS) for x in values.tolist()])
        weight[row] = values
        kept = {"tensor": self.names(table, codebook), "row": row, "values": values.tolist()}
        self.set = [other for other in self.set if (other["tensor"], other["row"]) != (kept["tensor"], row)] + [kept]

    def zero(self, table, row, codebook=0):
        self.put(table, row, torch.zeros({"tokens": small_vlm.HIDDEN, "codes": self.speaker.vlm.DEPTH}[table]), codebook)

    @torch.no_grad()
    def win(self, table, row, wins, others=(), after_silence=False):
        """`row` wins at the given step or frame of each chat and scores nothing before it, nor anywhere in `others`;
        with `after_silence` it also wins after the silent turn, had that gone on."""
        inputs, wanted = [], []
        for chat, last in [*wins, *((other, None) for other in others)]:
            order, turns = [*CHATS, ("sequential", SILENT_TURNS)][chat]
            mode = "interleaved" if order == "interleaved" else None
            made, frames, hidden, read = self.speaker.reply(self.speaker.inputs(turns, self.clip), mode, STEPS)
            seen = hidden if table == "tokens" else read
            weight = self.speaker.language.embed_tokens.weight if table == "tokens" \
                else self.speaker.depth.depth_embeddings[0].embedding.weight
            seen = seen[:last + 1] if last is not None else seen
            inputs += seen
            wanted += [0.0] * len(seen)
            if last is not None:
                wanted[-1] = 2 * (weight @ seen[-1]).max().item() + 5
        if after_silence:
            asked = self.speaker.inputs(SILENT_TURNS, self.clip)
            made, _, hidden, _ = self.speaker.reply(asked, None, STEPS)
            made = torch.tensor([made])
            asked["input_ids"] = torch.cat([asked["input_ids"], made], 1)
            asked["attention_mask"] = torch.ones_like(asked["input_ids"])
            state = self.speaker.reply(asked, None, 1)[2][0]
            inputs += [*hidden, state]
            wanted += [0.0] * len(hidden) + [2 * (self.speaker.language.embed_tokens.weight @ state).max().item() + 5]
        inputs, wanted = torch.stack(inputs).double(), torch.tensor(wanted).double()
        self.put(table, row, torch.linalg.pinv(inputs, rtol=1e-6) @ wanted)


def recorded(speaker, clip):
    replies = []
    for order, turns in CHATS:
        interleaved = order == "interleaved"
        inputs = speaker.inputs(turns, clip)
        made, frames, _, _ = speaker.reply(inputs, "interleaved" if interleaved else None, STEPS - interleaved)
        kinds = speaker.kinds(made, frames)
        spoken = frames[frames[:, 0] != speaker.end]
        text = [token for token in made if token != speaker.audio_out]
        samples = speaker.samples(spoken)
        replies.append({
            "order": order, "seed": SEED, "turns": [{"role": r, "clip": c, "text": t} for r, c, t in turns],
            "prompt_tokens": inputs["input_ids"].shape[1],
            # with the marker that opens it, which the engine counts as written
            "steps": kinds, "text": text, "frames": spoken.tolist(), "stride": STRIDE,
            "samples": rounded(samples, STRIDE),
            "transcript": speaker.vlm.tokenizer.decode(text, skip_special_tokens=True),
        })
        print(order, inputs["input_ids"].shape[1], replies[-1]["steps"], text)
    return replies


def mistakes(speaker, spoken):
    """How far each moves the codes of some reply in `spoken`, as a part of them, or the samples, as a part of the
    largest."""
    frames = lambda **changed: [speaker.reply(*asked, **changed)[1] for asked in spoken]
    right, depth, wrong = frames(), speaker.depth, {}

    def moved(others):
        differ = lambda a, b: float((a[:len(b)] != b[:len(a)]).float().mean())
        return max(differ(ours, other) for ours, other in zip(right, others) if min(len(ours), len(other)))

    wrong["no penalty for a repeat"] = moved(frames(penalty=1.0))
    with patched(speaker, "orders", [list(range(12))] * STEPS):
        wrong["codebooks in their own order"] = moved(frames())
    with patched(depth, "trunk", lambda x: depth.model(inputs_embeds=x, use_cache=False).last_hidden_state):
        wrong["codebooks read left to right"] = moved(frames())
    long = torch.randint(0, speaker.end, (80, CODEC["n_q"]), generator=torch.Generator().manual_seed(SEED))
    samples = speaker.samples(long)
    apart = lambda other: ((other - samples).abs().max() / samples.abs().max()).item()
    with patched(speaker.codec.decoder.lfm.config, "sliding_window", 1 << 20):
        wrong["the codec's attention past its window"] = apart(speaker.samples(long))
    changed = long.clone()
    changed[40, 11] ^= 1
    wrong["one code"] = apart(speaker.samples(changed))
    return wrong, {"frames": long.tolist(), "stride": STRIDE, "samples": rounded(samples, STRIDE)}


def record(kind, remote, orders):
    name = kind.KIND.lower()
    vlm = kind(small_vlm.FIXTURES / f"lfm3_{name}", remote)
    vlm.load()
    vlm.keeping.remove()
    speaker = Speaker(vlm, orders)
    listed, tensors = draw(codec_shapes(), 1)
    speaker.load_codec(tensors)
    with tempfile.TemporaryDirectory() as work:
        clip = write_clip(Path(work) / "clip.wav")[0]
    rows = Rows(speaker, clip)
    text_end, audio_start = vlm.token("<|text_end|>"), vlm.token("<|audio_start|>")
    for token in (text_end, audio_start, vlm.token("<|mixed_start|>"), vlm.token("<|im_end|>")):
        rows.zero("tokens", token)
    # the byte 0xff, in no text and dropped by the engine's detokenizer
    rows.zero("tokens", 262)
    for i in range(vlm.CODEBOOKS):
        rows.zero("codes", speaker.end, codebook=i)
    rows.win("tokens", text_end, TEXT_ENDS, others=[2])
    rows.win("tokens", audio_start, SPEECH_STARTS, after_silence=True)
    rows.win("codes", speaker.end, AUDIO_ENDS)
    replies = recorded(speaker, clip)
    silent = speaker.inputs(SILENT_TURNS, clip)
    made, frames, _, _ = speaker.reply(silent, None, STEPS)
    assert len(made) == SILENT_TOKENS and made[-1] == text_end and not len(frames), made
    aloud = speaker.inputs([("system", 0, READ), ("user", 0, TEXT)], clip)
    made, frames, _, _ = speaker.reply(aloud, "audio", FRAMES)
    frames = frames[frames[:, 0] != speaker.end]
    samples = speaker.samples(frames)
    chats = [(speaker.inputs(turns, clip), "interleaved" if order == "interleaved" else None, STEPS)
             for order, turns in CHATS]
    wrong, long = mistakes(speaker, [(aloud, "audio", FRAMES), *chats])
    print({name: round(by, 3) for name, by in wrong.items()}, "frames", len(frames), "largest", samples.abs().max().item())
    FIXTURES.mkdir(exist_ok=True)
    (FIXTURES / f"{name}.json").write_text(json.dumps({
        "codec": CODEC, "codec_weights": listed, "rows": rows.set, "replies": replies, "orders": orders,
        "penalty": PENALTY, "window": WINDOW,
        "speech": {"voice": "male", "language": "en-GB", "text": TEXT, "seed": SEED,
                   "prompt_tokens": aloud["input_ids"].shape[1] + 1, "steps": FRAMES,
                   "frames": frames.tolist(), "stride": STRIDE,
                   "samples": rounded(samples, STRIDE)},
        "silent": silent["input_ids"][0].tolist(), "long": long, "wrong": wrong}) + "\n")
    return [f"{name}: {mistake} moves the speech by {by:.3g}" for mistake, by in wrong.items() if by < VISIBLE]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--remote-omni", type=Path, required=True)
    parser.add_argument("--remote-audio", type=Path, required=True)
    parser.add_argument("--orders", type=Path, help="those the test printed; the committed file's otherwise")
    args = parser.parse_args()
    orders = json.loads(args.orders.read_text()) if args.orders \
        else json.loads((FIXTURES / "omni.json").read_text())["orders"]
    hidden = record(small_vlm.Lfm3Omni, args.remote_omni, orders) + record(small_vlm.Lfm3Audio, args.remote_audio, orders)
    sys.exit("\n".join(hidden) or 0)


if __name__ == "__main__":
    main()
