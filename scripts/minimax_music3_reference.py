#!/usr/bin/env python3
"""Regenerates tests/fixtures/minimax_music3_tiny, the songs of a tiny MiniMax-Music3 with drawn weights.

diffusers' own blocks run a checkpoint in the published layout, shrunk, with weights drawn from `speech_reference.noise`. The
fixture keeps their names, shapes and scales, a small vocabulary, and goldens of each part (the texts cleaned, the prompts'
ids, the logits of the semantic and of the residual codes, one evaluation of the flow, the decoder of latents) and of whole
songs, which take the likeliest codes and start each window from the same noise. It fails when a mistake from `mistakes` would
be too small to see.

With `--published DIR` it reads the real checkpoint instead, a part at a time, in f32 on the CPU, and writes `DIR/speech.json`
for the `speech_published` test.

`--diffusers` is a checkout of github.com/huggingface/diffusers at or after a3159a156. Read it first: it runs as you.

usage: minimax_music3_reference.py --diffusers DIR [--published DIR]
"""

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from speech_reference import draw, fan_in_scale, noise, patched, rounded

FIXTURES = Path(__file__).resolve().parent.parent / "crates/inference/tests/fixtures/minimax_music3_tiny"
SONG_END, FIRST_CODE, CODES = 151670, 151675, 16384
RESIDUAL, RESIDUAL_CODES = 7, 1024
WINDOW = 200
WIDTH = 32
WRITER = {"vocab_size": 168064, "hidden_size": WIDTH, "num_hidden_layers": 2, "num_attention_heads": 4,
          "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 48, "rms_norm_eps": 1e-6,
          "max_position_embeddings": 400, "tie_word_embeddings": False, "attention_bias": False, "hidden_act": "silu",
          "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"}}
CONFIGS = {
    "language_model": WRITER,
    "rvq_depth_decoder": {"hidden_size": WIDTH, "num_layers": 2, "num_attention_heads": 4, "intermediate_size": 48,
                          "audio_vocab_size": RESIDUAL_CODES, "num_codebooks": RESIDUAL + 1, "max_position_embeddings": 16},
    "condition_encoder": {"condition_hidden_dim": WIDTH, "num_condition_layers": RESIDUAL + 1, "out_dim": 24,
                          "input_sampling_rate": 24000, "input_hop_length": 960, "output_sampling_rate": 44100,
                          "output_hop_length": 512},
    "transformer": {"in_channels": 128, "condition_dim": 24, "num_layers": 2, "num_attention_heads": 4,
                    "attention_head_dim": 16, "ff_inner_dim": 96, "rotary_dim": 8, "fourier_embedding_dim": 16},
    "vocoder": {"latent_channels": 128, "decoder_input_dim": 24, "decoder_hidden_dim": 32,
                "upsampling_ratios": [8, 8, 4, 2], "sampling_rate": 44100},
}
CONTROLS = {"<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645, "<|audio_cfg|>": 151654,
            "<|audio_start|>": 151669, "<|audio_end|>": 151670, "<|caption_start|>": 151671, "<|caption_end|>": 151672,
            "<|lyrics_start|>": 151673, "<|lyrics_end|>": 151674}
CAPTIONS = [
    "slow, harp",
    "# Tide song\n\n* **Genre**: slow *harp*\n- <|tempo  90 bpm |> and <|calm|>\n\n---\n+ \u2022 soft    voice  \n* * last",
    "   ### deep\r\n#### \r\n **a **b** c** ***d*** *e* f*\x85_ _ _\n***\n\n\n____\n\ttab \u3000",
    "1. one\u2028- two\x0b*three\n#four\n <||> <|x|",
]
LYRICS = [
    "[Verse]\nthe tide turns\n",
    "[Verse 1] [SOFT] the tide\nturns [Bridge] again ^ and\n  \t[CHORUS]\t \nboats] in [\u00c9COLE]\n\n[] [a\nb]",
    "no tags here\r\n[Out ro]\r\n",
]
SEED = 9600
STEPS = 2
# frames of each song: one, one window's few, and several windows
SAID = [{"frames": 1, "steps": 1}, {"frames": 6, "guidance": 1.0}, {"frames": 330}, {"frames": 280, "caption": 2, "lyrics": 1}]
# the head's row of the end is this much more than that of a code the last of them picks
LOUDER = 1.02
LOGITS_STRIDE, STATES_STRIDE, LATENTS_STRIDE, SAMPLES_STRIDE = 41, 3, 61, 997
UNIT = 3 ** 0.5
# the least a mistake may change, as a part of the largest value
VISIBLE = 0.03
PUBLISHED = {"caption": "A slow folk ballad with acoustic guitar and a soft female voice.",
             "lyrics": "[Verse]\nThe tide turns at noon\nThe boats turn with it\n[Chorus]\nCome home, come home\n"}
PUBLISHED_FRAMES, PUBLISHED_STEPS, PUBLISHED_SEED = 8, 2, 9700


class Package:
    def __init__(self, directory):
        sys.path.insert(0, str(directory / "src"))
        import diffusers
        import transformers
        from diffusers.guiders import ClassifierFreeGuidance
        from diffusers.modular_pipelines.minimax_music3 import (
            before_denoise,
            decoders,
            denoise,
            encoders,
        )
        from diffusers.modular_pipelines.modular_pipeline import PipelineState

        self.encoders, self.before, self.denoise, self.decoders = encoders, before_denoise, denoise, decoders
        self.guidance, self.state = ClassifierFreeGuidance, PipelineState
        self.scheduler = diffusers.FlowMatchEulerDiscreteScheduler
        self.tokenizer = transformers.Qwen2Tokenizer
        self.writer_config = transformers.Qwen3Config
        self.classes = {
            "language_model": transformers.Qwen3ForCausalLM, "rvq_depth_decoder": diffusers.MiniMaxMusic3RVQDepthDecoder,
            "condition_encoder": diffusers.MiniMaxMusic3ConditionEncoder,
            "transformer": diffusers.MiniMaxMusic3Transformer1DModel, "vocoder": diffusers.MiniMaxMusic3Vocoder}


def small_tokenizer():
    """A `tokenizer.json` with the published steps and control tokens, over single bytes and a few merges."""
    from tokenizers.pre_tokenizers import ByteLevel

    vocab = {letter: i for i, letter in enumerate(sorted(ByteLevel.alphabet()))}
    merges = []
    for word in ["the", "\u0120tide", "\u0120turns", "verse", "start"]:
        for end in range(2, len(word) + 1):
            if word[:end] not in vocab:
                vocab[word[:end]] = len(vocab)
                merges.append([word[:end - 1], word[end - 1]])
    pattern = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|"
               r"\s+(?!\S)|\s+")
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": token, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for token, i in CONTROLS.items()],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False}, byte_level]},
        "post_processor": byte_level | {"trim_offsets": False},
        "decoder": byte_level | {"add_prefix_space": True, "use_regex": True},
        # the controls are in the vocabulary too, which is what gives them ids so far from the rest
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                  "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab | CONTROLS, "merges": merges}}


class Tokenizer:
    """What the blocks call, over a `tokenizer.json`."""

    def __init__(self, text):
        from tokenizers import Tokenizer as Rust

        self.rust = Rust.from_str(text)

    def __call__(self, text, return_tensors=None):
        return {"input_ids": torch.tensor([self.rust.encode(text, add_special_tokens=False).ids])}


def scales(part, name, shape):
    if name.endswith("weight_g"):
        return 0.12 if name.startswith("conv_out") else 1.3
    if name.endswith("alpha"):
        return 0.5
    if part == "vocoder":
        return 0.02 if name.endswith("bias") else fan_in_scale(shape) if name.startswith("dec_in") else 1.0
    if "embed" in name and "time" not in name:
        return 1.0
    if name in ("layer_weight_logits", "layer_scale"):
        return 1.5
    if name == "time_proj.weight":
        return 0.6
    if name.endswith("bias"):
        return 0.2
    if len(shape) < 2:
        return 1.0
    if "time_embed" in name:
        return fan_in_scale(shape, 8.0)
    # the last layers', or their latents would swamp the noise
    if name.startswith(("proj_out", "postprocess")):
        return fan_in_scale(shape, 0.25 if name.startswith("proj_out") else 0.8)
    return fan_in_scale(shape, 2.2)


def tiny(package):
    parts, listed, seed = {}, {}, 1
    for part, config in CONFIGS.items():
        module = package.classes[part]
        module = (module(package.writer_config(**config)) if part == "language_model" else module(**config)).eval().float()
        state = module.state_dict()
        listed[part], tensors = draw({k: (v.shape, scales(part, k, v.shape)) for k, v in state.items()}, seed)
        seed += len(state)
        missing, unexpected = module.load_state_dict(tensors, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        parts[part] = module
    return parts, listed


class Reference:
    def __init__(self, package, parts, tokenizer):
        self.package, self.parts, self.tokenizer = package, parts, tokenizer
        scheduler = package.scheduler(num_train_timesteps=1, shift=1.0, invert_sigmas=True)
        self.components = SimpleNamespace(
            **parts, tokenizer=tokenizer, scheduler=scheduler, _execution_device=torch.device("cpu"), frame_rate=25.0,
            num_channels_latents=128, latent_hop_length=512)

    def run(self, block, **values):
        state = self.package.state()
        for name, value in values.items():
            state.set(name, value)
        block()(self.components, state)
        return state.values

    def prompt(self, caption, lyrics):
        return self.run(self.package.encoders.MiniMaxMusic3TokenizeStep, prompt=caption, lyrics=lyrics)["text_ids"]

    def write(self, text_ids, frames, script=None):
        """The codes of a song, their likeliest or `script`'s, each frame's states and the logits all were picked from."""
        seen, picked = [], []

        def pick(logits, generator):
            i = len(picked)
            seen.append(logits[0].clone())
            code = logits.argmax(-1) if script is None else torch.tensor([script[i]])
            picked.append(code.item())
            return code

        # each frame's duration in seconds, and a little for the rounding
        with patched(self.package.encoders, "_sample_top_k", pick):
            state = self.run(self.package.encoders.MiniMaxMusic3AutoregressiveStep, text_ids=text_ids,
                             audio_duration=(frames + 0.5) / 25, generator=None)
        return SimpleNamespace(hiddens=state["frame_hiddens"], picked=picked, logits=seen)

    def solve(self, hiddens, seed, steps, guidance):
        """Each window's latents; the n-th window's noise is drawn from `seed + n`."""
        seeds = iter(range(seed, seed + 100))
        starts = self.run(self.package.before.MiniMaxMusic3PrepareChunksStep, frame_hiddens=hiddens)["chunk_starts"]
        self.components.guider = self.package.guidance(guidance_scale=guidance)
        given = lambda shape, **_: noise(next(seeds), shape, UNIT)
        with patched(self.package.denoise, "randn_tensor", given):
            state = self.run(self.package.denoise.MiniMaxMusic3ChunkDenoiseStep, frame_hiddens=hiddens, chunk_starts=starts,
                             num_inference_steps=steps, generator=None)
        return state["latent_chunks"]

    def play(self, chunks):
        state = self.run(self.package.decoders.MiniMaxMusic3VocoderDecodeStep, latent_chunks=chunks, output_type="pt")
        return state["audios"][0]

    @torch.no_grad()
    def velocities(self, xs, condition, time):
        """After the condition and after none."""
        rows = [self.parts["transformer"](xs, torch.tensor([time]), given, return_dict=False)[0]
                for given in (condition, torch.zeros_like(condition))]
        return torch.cat(rows).transpose(1, 2)


def moved(a, b):
    return 1.0 if a.shape != b.shape else ((a - b).abs().max() / b.abs().max()).item()


def flat(xs, stride=1):
    return rounded(xs.flatten(), stride)


def codes_of(picked):
    """What was picked as a list of frames, the leading one among them; the end is dropped."""
    frames = [picked[i:i + RESIDUAL + 1] for i in range(0, len(picked), RESIDUAL + 1)]
    return [[frame[0] - FIRST_CODE] + frame[1:] for frame in frames if len(frame) == RESIDUAL + 1]


def semantic(logits):
    """The rows a song can take: its end, then the codes; those guidance leaves out as null."""
    logits = torch.cat([logits[SONG_END:SONG_END + 1], logits[FIRST_CODE:FIRST_CODE + CODES]])
    kept = logits.isfinite().nonzero().flatten().tolist()
    return [[i, round(logits[i].item(), 6)] for i in kept]


def forced_script():
    """Codes of three frames, the first codes and the last among them."""
    frames = [[0, 0, 1023, 5, 5, 77, 1, 1022], [16383, 1023, 0, 300, 9, 9, 512, 3], [1200, 4, 4, 4, 4, 4, 4, 4]]
    return frames, [frame[0] + FIRST_CODE if i == 0 else code for frame in frames for i, code in enumerate(frame)]


def parts_golden(reference, text_ids):
    """Goldens of the parts alone."""
    frames, script = forced_script()
    written = reference.write(text_ids, len(frames) - 1, script)
    per = RESIDUAL + 1
    logits = [{"semantic": semantic(written.logits[per * i]),
               "residual": [flat(x, LOGITS_STRIDE) for x in written.logits[per * i + 1:per * (i + 1)]]}
              for i in range(len(frames))]
    width = reference.parts["condition_encoder"].config.condition_hidden_dim
    states = noise(9800, (1, 7, per * width), UNIT)
    with torch.no_grad():
        condition = reference.parts["condition_encoder"](states)
    channels = 128
    xs = noise(9801, (1, channels, condition.shape[1]), UNIT)
    times = [0.0, 0.4, 0.9666]
    latents = noise(9802, (1, channels, 20), 1.0)
    with torch.no_grad():
        samples = reference.parts["vocoder"](latents)[0]
    return {"frames": frames, "logits": logits, "states": flat(written.hiddens, STATES_STRIDE),
            "condition": {"frames": 7, "seed": 9800, "out": flat(condition, STATES_STRIDE)},
            "flow": {"seed": 9801, "times": times, "velocities": [
                flat(reference.velocities(xs, condition, t), LATENTS_STRIDE) for t in times]},
            "decoded": {"latents": 20, "seed": 9802, "samples": flat(samples.T, 97)}}, (condition, xs, latents, samples)


@contextmanager
def weights_as(module, change):
    kept = {k: v.clone() for k, v in module.state_dict().items()}
    with torch.no_grad():
        change(module)
    try:
        yield
    finally:
        module.load_state_dict(kept)


def mistakes(reference, text_ids, parts, given, song):
    """How much each mistake a port could make moves what the fixture keeps."""
    package, wrong = reference.package, {}
    condition, xs, latents, samples = given
    flow, depth, encoder = (reference.parts[part] for part in ["transformer", "rvq_depth_decoder", "condition_encoder"])
    transformer = sys.modules[type(flow).__module__]
    right = reference.velocities(xs, condition, 0.4)
    see = lambda: moved(reference.velocities(xs, condition, 0.4), right)
    wrong["times from the other end"] = moved(reference.velocities(xs, condition, 0.6), right)
    halves = lambda m: [b.ff_in.weight.copy_(b.ff_in.weight.roll(len(b.ff_in.weight) // 2, 0)) for b in m.transformer_blocks]
    with weights_as(flow, halves):
        wrong["the gate and the values swapped"] = see()
    with patched(flow.rotary_emb, "forward", lambda n, d: (torch.ones(n, 8), torch.zeros(n, 8))):
        wrong["no rotation in the flow"] = see()
    whole = type(flow.rotary_emb)(16)
    with patched(flow.rotary_emb, "forward", whole.forward):
        wrong["whole heads rotated"] = see()
    dispatch = transformer.dispatch_attention_fn
    with patched(transformer, "dispatch_attention_fn", lambda *a, **k: dispatch(*a, **(k | {"is_causal": True}))):
        wrong["latents that do not read the later ones"] = see()
    with patched(flow.preprocess_conv, "forward", torch.zeros_like):
        wrong["no convolution before the flow"] = see()
    with patched(flow.postprocess_conv, "forward", torch.zeros_like):
        wrong["no convolution after the flow"] = see()

    frames, script = forced_script()
    width = encoder.config.condition_hidden_dim
    hiddens = reference.write(text_ids, len(frames) - 1, script).hiddens
    residual = lambda: moved(reference.write(text_ids, len(frames) - 1, script).hiddens[..., width:], hiddens[..., width:])
    with weights_as(depth, lambda m: m.pos_embedding.weight.zero_()):
        wrong["no positions in the depth decoder"] = residual()
    with weights_as(depth, lambda m: m.projection.weight.copy_(torch.eye(width))):
        wrong["no projection before the depth decoder"] = residual()
    embed = package.encoders._embed_audio_frame
    with patched(package.encoders, "_embed_audio_frame", lambda *a: embed(*a) * 8 ** 0.5):
        wrong["frames fed back at full size"] = moved(reference.write(text_ids, len(frames) - 1, script).hiddens, hiddens)
    states = noise(9800, (1, 7, 8 * width), UNIT)
    with torch.no_grad():
        with weights_as(encoder, lambda m: m.layer_weight_logits.zero_()):
            wrong["states mixed evenly"] = moved(encoder(states), condition)
        with weights_as(encoder, lambda m: m.layer_scale.fill_(1)):
            wrong["states not scaled"] = moved(encoder(states), condition)
        first = reference.parts["vocoder"].blocks[0].snake1
        with patched(first, "forward", lambda x: x):
            wrong["a Snake left out"] = moved(reference.parts["vocoder"](latents)[0], samples)

    solve = lambda: torch.cat(reference.solve(song["hiddens"], SEED, STEPS, 1.7), -1)
    drawn = torch.cat(song["latents"], -1)
    with patched(package.denoise, "_OVERLAP_LATENT_LENGTH", 170):
        wrong["windows that share fewer latents"] = moved(solve(), drawn)
    return wrong


def late_end(reference, prompts):
    """Gives the end the head's row of a code that ends the second song after its first window, and the first not at all."""
    head = reference.parts["language_model"].lm_head.weight.data
    longest = SAID[-1]["frames"]
    picked = [code[0] for code in codes_of(reference.write(prompts[1], longest).picked)]
    for at in range(WINDOW + 5, len(picked)):
        code = picked[at] + FIRST_CODE
        head[SONG_END] = LOUDER * head[code]
        lengths = [len(codes_of(reference.write(prompt, longest).picked)) - 1 for prompt in reversed(prompts)]
        print("the end of code", code, "from frame", at, "ends the songs after", lengths, flush=True)
        if WINDOW < lengths[0] < longest == lengths[1]:
            return code
    sys.exit("no code ends one song late and leaves the other")


def golden_tiny(package):
    tokenizer = json.dumps(small_tokenizer())
    parts, listed = tiny(package)
    reference = Reference(package, parts, Tokenizer(tokenizer))
    prompts = [reference.prompt(caption, lyrics) for caption in CAPTIONS for lyrics in LYRICS]
    ask = lambda script: (CAPTIONS[script.get("caption", 0)], LYRICS[script.get("lyrics", 0)])
    late = late_end(reference, [reference.prompt(*ask(script)) for script in SAID[-2:]])
    said, songs = [], []
    for script in SAID:
        written = reference.write(reference.prompt(*ask(script)), script["frames"])
        # the first frame leads into the song and is no part of it
        codes = codes_of(written.picked)[1:]
        cut = written.picked[-1] != SONG_END
        latents = reference.solve(written.hiddens, SEED, script.get("steps", STEPS), script.get("guidance", 1.7))
        samples = reference.play(latents)
        songs.append({"hiddens": written.hiddens, "latents": latents, "samples": samples})
        print(script, len(codes), "frames", "cut" if cut else "ended", len({code[0] for code in codes}), "semantic codes,",
              len(latents), "windows, latents up to", max(x.abs().max().item() for x in latents), "samples up to",
              samples.abs().max().item())
        said.append({"caption": 0, "lyrics": 0, "steps": STEPS, "guidance": 1.7} | script | {
            "seed": SEED, "codes": codes, "cut": cut, "windows": [x.shape[-1] for x in latents],
            "latents": flat(torch.cat(latents, -1).transpose(1, 2), LATENTS_STRIDE), "len": samples.numel(),
            "samples": flat(samples.T, SAMPLES_STRIDE)})
    alone, given = parts_golden(reference, prompts[0])
    wrong = mistakes(reference, prompts[0], parts, given, songs[-1])
    print({k: round(v, 3) for k, v in wrong.items()})
    assert any(song["cut"] for song in said) and any(not song["cut"] for song in said), "no song ends, or all do"
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "tokenizer.json").write_text(tokenizer + "\n")
    (FIXTURES / "golden.json").write_text(json.dumps({
        "configs": CONFIGS, "weights": listed, "louder": [SONG_END, late, LOUDER], "captions": CAPTIONS, "lyrics": LYRICS,
        "clean": [package.encoders._clean_caption(x) for x in CAPTIONS],
        "normal": [package.encoders._normalize_lyrics(x) for x in LYRICS],
        "prompts": [ids[0].tolist() for ids in prompts], "unasked": prompts[0][1].tolist(), "parts": alone,
        "strides": {"logits": LOGITS_STRIDE, "states": STATES_STRIDE, "latents": LATENTS_STRIDE, "samples": SAMPLES_STRIDE},
        "said": said, "wrong": wrong}) + "\n")
    sys.exit("\n".join(f"{name} changes only {by:.3g}" for name, by in wrong.items() if by < VISIBLE) or None)


def golden_published(package, directory):
    def load(*parts):
        return Reference(package, {part: package.classes[part].from_pretrained(directory / part, dtype=torch.float32).eval()
                                   for part in parts}, None)

    tokenizer = Tokenizer((directory / "tokenizer/tokenizer.json").read_text())
    published = package.tokenizer.from_pretrained(directory / "tokenizer")
    reference = load("language_model", "rvq_depth_decoder")
    reference.components.tokenizer = tokenizer
    asked = [[PUBLISHED["caption"], PUBLISHED["lyrics"]]] + [[a, b] for a, b in zip(CAPTIONS, LYRICS + LYRICS[:1])]
    prompts = [reference.prompt(*pair) for pair in asked]
    reference.components.tokenizer = published
    assert all(torch.equal(ids, reference.prompt(*pair)) for ids, pair in zip(prompts, asked)), "the tokenizers differ"
    # drawn as a song is, then read back
    generator, draws, sample = torch.Generator().manual_seed(7), [], package.encoders._sample_top_k

    def sampled(logits, _):
        draws.append(sample(logits, generator))
        return draws[-1]

    with patched(package.encoders, "_sample_top_k", sampled):
        reference.run(package.encoders.MiniMaxMusic3AutoregressiveStep, text_ids=prompts[0],
                      audio_duration=(PUBLISHED_FRAMES + 0.5) / 25, generator=None)
    script = [int(code) for code in draws]
    written = reference.write(prompts[0], PUBLISHED_FRAMES, script)
    frames, per = codes_of(script), RESIDUAL + 1
    print(len(frames), "frames, the semantic codes", [frame[0] for frame in frames], flush=True)
    logits = [{"semantic": semantic(written.logits[per * i]),
               "residual": [flat(x, LOGITS_STRIDE) for x in written.logits[per * i + 1:per * (i + 1)]]}
              for i in range(len(frames))]
    # a part at a time, for the memory
    del reference
    reference = load("condition_encoder", "transformer")
    with torch.no_grad():
        condition = reference.parts["condition_encoder"](written.hiddens)
    xs, times = noise(PUBLISHED_SEED, (1, 128, condition.shape[1]), UNIT), [0.0, 0.4, 0.9666]
    velocities = [reference.velocities(xs, condition, t) for t in times]
    latents = reference.solve(written.hiddens, PUBLISHED_SEED, PUBLISHED_STEPS, 1.7)
    del reference
    samples = load("vocoder").play(latents)
    print("states up to", written.hiddens.abs().max().item(), "condition", condition.abs().max().item(), "latents",
          latents[0].abs().max().item(), "samples", samples.abs().max().item())
    (directory / "speech.json").write_text(json.dumps({
        "asked": asked, "prompts": [ids[0].tolist() for ids in prompts], "frames": frames, "logits": logits,
        "states": flat(written.hiddens, LATENTS_STRIDE), "condition": flat(condition, LATENTS_STRIDE),
        "seed": PUBLISHED_SEED, "steps": PUBLISHED_STEPS, "times": times,
        "velocities": [flat(x, LATENTS_STRIDE) for x in velocities],
        "latents": flat(latents[0].transpose(1, 2)), "samples": flat(samples.T, 97),
        "strides": {"logits": LOGITS_STRIDE, "latents": LATENTS_STRIDE, "samples": 97}}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--diffusers", type=Path, required=True)
    parser.add_argument("--published", type=Path, metavar="DIR")
    args = parser.parse_args()
    package = Package(args.diffusers.resolve())
    if args.published:
        return golden_published(package, args.published)
    golden_tiny(package)


if __name__ == "__main__":
    main()
