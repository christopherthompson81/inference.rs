#!/usr/bin/env python3
"""Regenerates tests/fixtures/lfm2_audio_tiny/speech.json, what the tiny checkpoint of lfm2_audio_tiny_reference.py says.

The audio-output weights are too large to commit (the detokenizer's codebooks are 512 wide whatever the config), so the
file lists their names, shapes and scales, and both sides draw them from `noise`. LiquidAI's `liquid_audio` then speaks
a sentence greedily in F32. Its codes and samples are recorded, with those of a longer run of drawn codes, and how far a
set of mistakes moves them; it fails when one is too close to be seen.

With `--published DIR` it speaks as the real checkpoint `DIR` instead, in every voice, and writes `DIR/speech.json` for the
`lfm2_published` test.

`liquid_audio` comes from its wheel, unpacked in `--package`. Read it first: it runs as you.

usage: lfm2_audio_speech_reference.py --package DIR [--published DIR]
"""

import argparse
import json
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from lfm2_audio_tiny_reference import CONFIG, FIXTURES, HIDDEN, SEED, SHOWN_DIGITS, Reference

PROMPT = "Perform TTS. Use the {} voice."
VOICE = "UK female"
TEXT = "The tide turns at noon."
FRAMES = 10
# every how many samples one is recorded
STRIDE = 7
AUDIO_START = 6
# past the detokenizer's first chunk of positions
LONG_FRAMES = 100
LONG_STRIDE = 61
PUBLISHED_FRAMES = 150
PUBLISHED_STRIDE = 97
PUBLISHED_AUDIO_START = 128
SPOKEN = [
    ("US male", "The tide turns at noon."),
    ("US female", "Three boats left the harbor before dawn, and only two of them came back before the storm did."),
    ("UK male", "Platform 4, 17:45: is this seat taken?"),
    ("UK female", "No."),
]
CODEBOOKS, CODES = 8, 2049
DETOKENIZER_WIDTH, SPECTRUM = 512, 1282
DEPTH = {"layers": 2, "dim": 64, "tie": True}
DETOKENIZER = {
    "architectures": ["Lfm25AudioTokenizer"], "block_auto_adjust_ff_dim": True, "block_ff_dim": 96,
    "block_ffn_dim_multiplier": 1.0, "block_multiple_of": 16, "conv_L_cache": 3, "conv_bias": False,
    "hidden_size": DETOKENIZER_WIDTH, "intermediate_size": 96,
    "layer_types": ["conv", "sliding_attention", "conv"], "max_position_embeddings": 4096, "model_type": "lfm2",
    "norm_eps": 1e-05, "num_attention_heads": 16, "num_hidden_layers": 3, "num_key_value_heads": 8,
    "rope_theta": 1000000.0, "sliding_window": 30, "vocab_size": 16, "output_size": SPECTRUM,
}
# the least a mistake may move some sample, as a part of the largest
VISIBLE = 0.05


def noise(seed, shape, scale):
    """`scale` times uniform noise in [-1, 1): splitmix64 of the seed and each index, by its top 24 bits."""
    with np.errstate(over="ignore"):
        z = np.arange(int(np.prod(shape)), dtype=np.uint64) + (np.uint64(seed) << np.uint64(32))
        z = z * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z ^= z >> np.uint64(31)
    unit = (z >> np.uint64(40)).astype(np.float32) / np.float32(1 << 23) - np.float32(1)
    return torch.from_numpy(unit * np.float32(scale)).reshape(shape)


def stack_shapes(prefix, width, ff, kinds, heads, kv, fused):
    """Layers of LFM2's shape; `fused` names the depthformer's, whose q, k and v are one matrix."""
    head = width // heads
    shapes = {}
    for i, kind in enumerate(kinds):
        p = f"{prefix}layers.{i}"
        shapes |= {f"{p}.operator_norm.weight": ([width], 1.0), f"{p}.ffn_norm.weight": ([width], 1.0),
                   f"{p}.feed_forward.w1.weight": ([ff, width], 0.2), f"{p}.feed_forward.w2.weight": ([width, ff], 0.2),
                   f"{p}.feed_forward.w3.weight": ([ff, width], 0.2)}
        if kind == "conv":
            shapes |= {f"{p}.conv.conv.weight": ([width, 1, 3], 1.0), f"{p}.conv.in_proj.weight": ([3 * width, width], 0.1),
                       f"{p}.conv.out_proj.weight": ([width, width], 0.1)}
        elif fused:
            attention = f"{p}.operator.bounded_attention"
            shapes |= {f"{p}.operator.qkv_proj.weight": ([width + 2 * kv * head, width], 0.5),
                       f"{p}.operator.out_proj.weight": ([width, width], 0.5),
                       f"{attention}.q_layernorm.weight": ([head], 1.0), f"{attention}.k_layernorm.weight": ([head], 1.0)}
        else:
            shapes |= {f"{p}.self_attn.{n}.weight": s for n, s in {
                "q_proj": ([width, width], 0.2), "k_proj": ([kv * head, width], 0.2), "v_proj": ([kv * head, width], 0.2),
                "out_proj": ([width, width], 0.2), "q_layernorm": ([head], 1.0), "k_layernorm": ([head], 1.0)}.items()}
    return shapes


def model_shapes():
    dim = DEPTH["dim"]
    shapes = {"audio_embedding.embedding.weight": ([CODEBOOKS * CODES, HIDDEN], 0.5),
              "depth_linear.weight": ([CODEBOOKS * dim, HIDDEN], 0.5), "depth_linear.bias": ([CODEBOOKS * dim], 0.1)}
    for i in range(CODEBOOKS):
        p = f"depth_embeddings.{i}"
        shapes |= {f"{p}.embedding.weight": ([CODES, dim], 0.5), f"{p}.embedding_norm.weight": ([dim], 1.0)}
    # the package fixes 32 heads, 8 of them keys and values, and rounds the feed-forward up to 256
    return shapes | stack_shapes("depthformer.", dim, 256, ["attention"] * DEPTH["layers"], 32, 8, True)


def detokenizer_shapes():
    c = DETOKENIZER
    shapes = {"emb.emb.weight": ([CODEBOOKS * (CODES - 1), DETOKENIZER_WIDTH], 1.0),
              "lfm.embedding_norm.weight": ([DETOKENIZER_WIDTH], 1.0),
              "lin.weight": ([SPECTRUM, DETOKENIZER_WIDTH], 0.1), "lin.bias": ([SPECTRUM], 0.1)}
    return shapes | stack_shapes("lfm.", DETOKENIZER_WIDTH, 64, c["layer_types"], c["num_attention_heads"],
                                 c["num_key_value_heads"], False)


def draw(shapes, first_seed):
    listed = [{"name": name, "shape": shape, "scale": scale, "seed": first_seed + i}
              for i, (name, (shape, scale)) in enumerate(shapes.items())]
    return listed, {w["name"]: noise(w["seed"], w["shape"], w["scale"]) for w in listed}


class Speaker:
    def __init__(self, reference, detokenizer):
        self.model, self.reference, self.detokenizer = reference.model, reference, detokenizer

    @torch.no_grad()
    def hidden(self, prompt):
        return self.model.lfm(inputs_embeds=self.model._prefill(**prompt), use_cache=False).last_hidden_state[0, -1]

    @torch.no_grad()
    def frames(self, prompt, count, fed=None, audio_start=AUDIO_START):
        """`generate_sequential`'s first audio turn, from the token that opens it."""
        model = self.model
        embeds, cache, frames = model._prefill(**prompt), None, []
        out = model.lfm(inputs_embeds=embeds, use_cache=True)
        token = torch.nn.functional.linear(out.last_hidden_state[0, -1], model.lfm.embed_tokens.weight).argmax()
        assert token == audio_start, token
        embeds = model.lfm.embed_tokens(token)[None, None]
        for step in range(count):
            out = model.lfm(inputs_embeds=embeds, past_key_values=out.past_key_values, use_cache=True)
            frame = model._sample_audio_frame(out.last_hidden_state[0, -1])
            if fed is None and frame[0] == CODES - 1:
                break
            frames.append(frame)
            frame = frame if fed is None else fed[step]
            embeds = model.audio_embedding(frame + model.codebook_offsets).sum(0)[None, None]
        return torch.stack(frames)

    @torch.no_grad()
    def samples(self, frames):
        return self.detokenizer(frames.T[None])[0]


@contextmanager
def patched(target, name, value):
    kept = getattr(target, name)
    setattr(target, name, value)
    yield
    setattr(target, name, kept)


def mistakes(speaker):
    import liquid_audio.model.transformer as transformer

    detokenizer = speaker.detokenizer

    def half_split(q, k, freqs_cis):
        cos, sin = freqs_cis.real[None, :, None], freqs_cis.imag[None, :, None]
        cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
        turn = lambda x: torch.cat([-x.chunk(2, -1)[1], x.chunk(2, -1)[0]], -1)
        return q * cos + turn(q) * sin, k * cos + turn(k) * sin

    first = speaker.model.depth_embeddings[0]
    frames = {
        "no positions in the depthformer": lambda: patched(transformer, "apply_rotary_emb", lambda q, k, freqs_cis: (q, k)),
        "no norm before the codes' head": lambda: patched(first, "embedding_norm", torch.nn.Identity()),
    }
    samples = {
        "attention past the window": lambda: patched(detokenizer, "sliding_window_size", 1 << 20),
        "a centred spectrogram": lambda: patched(detokenizer.istft, "padding", "center"),
    }
    return frames, samples


def load_detokenizer(config, tensors):
    from liquid_audio.detokenizer import LFM2AudioDetokenizer
    from transformers import Lfm2Config

    config = config | {"layer_types": [k.replace("sliding", "full") for k in config["layer_types"]]}
    detokenizer = LFM2AudioDetokenizer(Lfm2Config(**config)).eval()
    missing, unexpected = detokenizer.load_state_dict(tensors, strict=False)
    assert not unexpected and set(missing) <= {"lfm.embed_tokens.weight", "istft.window"}, (missing, unexpected)
    return detokenizer


def rounded(samples, stride):
    return [round(x, 7) for x in samples[::stride].tolist()]


def published(checkpoint):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    reference = Reference(checkpoint, device)
    directory = checkpoint / "audio_detokenizer"
    config = json.loads((directory / "config.json").read_text())
    speaker = Speaker(reference, load_detokenizer(config, load_file(directory / "model.safetensors")).to(device))
    spoken = []
    for voice, text in SPOKEN:
        prompt = reference.chat(PROMPT.format(voice), [], text)
        frames = speaker.frames(prompt, PUBLISHED_FRAMES, audio_start=PUBLISHED_AUDIO_START)
        samples = speaker.samples(frames)
        print(voice, prompt["modality_flag"].shape[1], "tokens", len(frames), "frames", len(samples), "samples up to",
              samples.abs().max().item())
        spoken.append({"voice": voice, "text": text, "prompt": prompt["text"][0].tolist(), "frames": frames.tolist(),
                       "stride": PUBLISHED_STRIDE, "samples": rounded(samples, PUBLISHED_STRIDE)})
    (checkpoint / "speech.json").write_text(json.dumps(spoken) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--published", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.package))
    if args.published:
        return published(args.published)
    listed, tensors = draw(model_shapes(), 1)
    detokenizer_listed, detokenizer_tensors = draw(detokenizer_shapes(), 1 + len(listed))
    tied = {f"depth_embeddings.{i}.to_logits.weight": tensors[f"depth_embeddings.{i}.embedding.weight"].clone()
            for i in range(CODEBOOKS)}
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        for file in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy(FIXTURES / file, work)
        (work / "config.json").write_text(json.dumps(CONFIG | {"depthformer": DEPTH}))
        save_file(load_file(FIXTURES / "model.safetensors") | tensors | tied, work / "model.safetensors")
        reference = Reference(work)
    speaker = Speaker(reference, load_detokenizer(DETOKENIZER, detokenizer_tensors))
    prompt = reference.chat(PROMPT.format(VOICE), [], TEXT)
    # the token that opens the audio is made the likeliest one after the prompt
    hidden = speaker.hidden(prompt)
    row = torch.tensor([round(x, SHOWN_DIGITS) for x in (hidden * 40 / hidden.square().sum()).tolist()])
    with torch.no_grad():
        reference.model.lfm.embed_tokens.weight[AUDIO_START] = row
    frames = speaker.frames(prompt, FRAMES)
    samples = speaker.samples(frames)
    largest = samples.abs().max().item()
    long = torch.randint(0, CODES - 1, (LONG_FRAMES, CODEBOOKS), generator=torch.Generator().manual_seed(SEED))
    long_samples = speaker.samples(long)
    wrong = {}
    on_frames, on_samples = mistakes(speaker)
    for name, context in on_frames.items():
        with context():
            wrong[name] = float((speaker.frames(prompt, FRAMES, fed=frames) != frames).float().mean())
    for name, context in on_samples.items():
        with context():
            moved = speaker.samples(frames)
        n = min(len(moved), len(samples))
        wrong[name] = ((moved[:n] - samples[:n]).abs().max() / largest).item()
    print({k: round(v, 3) for k, v in wrong.items()}, "largest sample", largest, "samples", len(samples))
    print(frames.tolist())
    (FIXTURES / "speech.json").write_text(json.dumps({
        "voice": VOICE, "text": TEXT, "prompt_tokens": prompt["modality_flag"].shape[1],
        "depthformer": DEPTH, "detokenizer": DETOKENIZER, "weights": listed, "detokenizer_weights": detokenizer_listed,
        "audio_start_row": row.tolist(), "frames": frames.tolist(), "stride": STRIDE,
        "samples": rounded(samples, STRIDE), "wrong": wrong,
        "long": {"frames": long.tolist(), "stride": LONG_STRIDE, "samples": rounded(long_samples, LONG_STRIDE)},
    }) + "\n")
    sys.exit("\n".join(f"{name} moves the speech by {by:.3g}" for name, by in wrong.items() if by < VISIBLE))


if __name__ == "__main__":
    main()
