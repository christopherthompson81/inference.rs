#!/usr/bin/env python3
"""Regenerates tests/fixtures/yue2_tiny, the songs of a tiny YuE2 with drawn weights.

The authors' `yue2` package runs a checkpoint in the published layout, shrunk, with weights drawn from
`speech_reference.noise`. The fixture keeps their names, shapes and scales, a small vocabulary, and goldens of each part (the
prompts' ids, the logits of a score and of a song's codes and what can be drawn of them, one reading of the latents, the
whole flow, the audio decoder) and of whole songs, which take the likeliest token and start their latents from the same
noise. It fails when a mistake from `mistakes` would be too small to see.

With `--published DIR VAE_DIR` it reads the real checkpoints instead, in f32 on the CPU, and writes `DIR/speech.json` for the
`speech_published` test.

`--package` is a checkout of github.com/multimodal-art-projection/YuE. Read it first: it runs as you.

usage: yue2_reference.py --package DIR [--published DIR VAE_DIR]
"""

import argparse
import ast
import base64
import dataclasses
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from speech_reference import draw, fan_in_scale, noise, patched, rounded

FIXTURES = Path(__file__).resolve().parent.parent / "crates/inference/tests/fixtures/yue2_tiny"
# a song whose codes and latents take several parts of it
CONTEXT = 320
CONFIG = {
    "model_type": "yue2", "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 8, "intermediate_size": 48, "vocab_size": 184704, "rms_norm_eps": 1e-6, "rope_theta": 1000000,
    "max_position_embeddings": CONTEXT, "tie_word_embeddings": False, "latent_type": "vae", "latent_dim": 64,
    "max_latent_frames": CONTEXT, "timestep_shift": 4.0,
}
STRIDES = [2, 2, 4, 4, 5, 6]
MULTIPLES = [1, 2, 4, 8, 16, 32]
VAE_CONFIG = {
    "model_type": "yue2_vae",
    "encoder_config": {"in_channels": 2, "channels": 4, "c_mults": MULTIPLES, "strides": STRIDES, "latent_dim": 128,
                       "use_snake": True},
    "decoder_config": {"out_channels": 2, "channels": 4, "c_mults": MULTIPLES, "strides": STRIDES, "latent_dim": 64,
                       "use_snake": True, "snake_type": "vanilla", "use_filter": False, "final_tanh": False},
    "sample_rate": 48000, "latent_dim": 64, "downsampling_ratio": 1920, "audio_channels": 2,
    "decode_core_frames": 1024, "decode_halo_frames": 16,
}
WORDS = ["the", " tide", " turns", " boats", "Verse", "Generate", " music", "\u4f60\u597d", "\u00e9", "ing", "[", "]\n"]
TEXTS = ["the tide turns", "[Verse]\nthe  boats\n\n12 \u4f60\u597d\uff0ce\u0301t\u00e9 \U0001f30a", "<|endoftext|> the"]
STYLE, LYRICS = "slow, harp", "[Verse]\nthe tide turns\n"
SCORE = "X:1\nK:C\nCDEF|"
SEED = 9100
STEPS = 2
# the most of each, and the fewest before an end
SCORE_TOKENS, CODES = [3, 10], [4, 140]
SAID = [
    {"mode": "full"},
    {"mode": "melody", "guidance": 1.5, "steps": 1},
    {"mode": "off"},
    {"mode": "full", "score": SCORE, "seed": SEED + 50},
]
# the head's row of an end is this much more than the row of a token written this late, which makes some songs end
ENDS = {"score": 6, "codes": 40}
LOUDER = {"score": 1.1, "codes": 1.05}
LOGITS_STRIDE, SAMPLES_STRIDE, LATENTS_STRIDE = 97, 997, 7
TILED_FRAMES = 290
UNIT = 3 ** 0.5
# the least a mistake may change, as a part of the largest value
VISIBLE = 0.03
PUBLISHED = {"style": "slow ballad, acoustic guitar, soft female vocal",
             "lyrics": "[Verse]\nThe tide turns at noon\nThe boats turn with it\n", "score": SCORE}
PUBLISHED_CODES, PUBLISHED_SEED = 50, 9500
PUBLISHED_TEXTS = TEXTS + [
    "It's 1999, we'LL sing\r\n\r\n  la-la   (oh!) \u2014 d\u00e9j\u00e0 vu; na\u0308ive\t\U0001f3b5\U0001f3b6",
    "\u6f6e\u6c34\u5728\u4e2d\u5348\u8f6c\u5411 \u3042\u306e\u6d77\u3078 \ud30c\ub3c4\uac00 \u0432\u043e\u043b\u043d\u0430",
    'X:1\nT:Tide\nM:4/4\nL:1/8\nQ:1/4=96\nK:Am\n"Am"A2 c>e "G"d4 | [CEG]2 z2 ^F,=c\' :|\n']


class Package:
    def __init__(self, directory):
        sys.path.insert(0, str(directory / "src"))
        from yue2 import (
            modeling_vae,
            modeling_yue2,
            nar,
            protocol,
            sampling,
            tokenization_yue2,
        )

        self.modeling, self.vae, self.nar = modeling_yue2, modeling_vae, nar
        self.protocol, self.sampling, self.tokenization = protocol, sampling, tokenization_yue2


def ranks():
    """The lines of a `qwen.tiktoken` of the bytes and what the words are made of."""
    known = {bytes([byte]): byte for byte in range(256)}
    for word in WORDS:
        whole = word.encode()
        for end in range(2, len(whole) + 1):
            known.setdefault(whole[:end], len(known))
    return "".join(f"{base64.b64encode(token).decode()} {rank}\n" for token, rank in known.items())


def small_tokenizer(package, lines):
    """The package's tokenizer, which counts the published ranks when it loads, over `lines`."""
    import tiktoken

    source = Path(package.tokenization.__file__).read_text()
    pattern = ast.literal_eval(re.search(r'pattern = (r".*")\n', source).group(1))
    known = {base64.b64decode(token): int(rank) for token, rank in (line.split() for line in lines.splitlines())}
    tokenizer = object.__new__(package.tokenization.YuE2TextTokenizer)
    tokenizer._enc = tiktoken.Encoding("tiny", pat_str=pattern, mergeable_ranks=known, special_tokens={})
    return tokenizer


def model_scale(name, shape):
    if "embed_tokens" in name:
        return 1.0
    # or the places drown the time and the prompt
    if name.endswith(".pe"):
        return 1.2
    if "time_embedder" in name and len(shape) == 2:
        return fan_in_scale(shape, 6.0)
    if name.endswith("nar_self_attn.o_proj.weight"):
        return fan_in_scale(shape, 20.0)
    if name.endswith("bias"):
        return 0.2
    if len(shape) < 2:
        return 1.0
    # latents fed back stay their size
    return fan_in_scale(shape, 1.0 if "vae" in name else 2.2)


def vae_scale(name, shape):
    if name.endswith("weight_g"):
        return 1.3
    if name.endswith(("alpha", "beta")):
        return 0.5
    if name.endswith("bias"):
        return 0.02
    return 1.0


def set_weights(module, tensors):
    missing, unexpected = module.load_state_dict(tensors, strict=False)
    assert not unexpected and not missing, (missing, unexpected)


def tiny(package):
    """The model and the audio decoder with drawn weights, and what the fixture lists of them."""
    config = package.modeling.YuE2Config(**CONFIG)
    # transformers' own set up is another version's
    with patched(package.modeling.YuE2ForCausalLM, "post_init", lambda self: None):
        model = package.modeling.YuE2ForCausalLM(config).eval()
    with patched(package.vae.YuE2VAE, "post_init", lambda self: None):
        vae = package.vae.YuE2VAE(package.vae.YuE2VAEConfig(**VAE_CONFIG), decoder_only=True).eval()
    listed, seed = {}, 1
    for part, module, scale in [("model", model, model_scale), ("vae", vae, vae_scale)]:
        state = module.state_dict()
        # the norms keep their published size, so that a layer's output does not fade
        listed[part], tensors = draw({k: (v.shape, scale(k, v.shape)) for k, v in state.items()}, seed)
        seed += len(state)
        set_weights(module, tensors)
    return model, vae, listed


class Reference:
    def __init__(self, package, model, vae, tokenizer, context):
        self.package, self.model, self.vae, self.tokenizer, self.context = package, model, vae, tokenizer, context

    def request(self, script, style=STYLE, lyrics=LYRICS):
        return self.package.protocol.SongRequest(style=style, lyrics=lyrics, cot=script["mode"], abc=script.get("score"),
                                                 cfg_scale=script.get("guidance"))

    @torch.no_grad()
    def forced(self, prompt, tokens):
        """The logits after `prompt` and after each of `tokens` behind it."""
        ids = torch.tensor([prompt + tokens])
        return self.model(ids, use_cache=False, return_dict=True).logits[0, len(prompt) - 1:]

    def write(self, prompt, phase, limits, negative=None, guidance=1.0):
        least, most = limits
        sampling = self.package.protocol.Sampling(temperature=0.0, min_tokens=least, max_tokens=most) if phase != "abc" else (
            self.package.protocol.Sampling(0.0, 0.9, 30, 1.005, 100, least, most))
        with patched(self.package.sampling, "CONTEXT", self.context):
            ids, _, cut = self.package.sampling.generate_tokens(self.model, prompt, sampling, 0, phase, negative=negative,
                                                                cfg_scale=guidance)
        return ids, cut

    def solve(self, prompt, codes, seed, steps):
        def given(shape, **_):
            return noise(seed, shape, UNIT)

        with patched(torch, "randn", given):
            return self.package.nar.synthesize(self.model, prompt, codes, 0, steps=steps, context=self.context)

    @torch.no_grad()
    def velocity(self, prompt, codes, xs, time):
        chunk = self.package.nar.Chunk(prompt + [self.package.protocol.CODEC_OFFSET + c for c in codes]
                                       + [self.package.protocol.MUSIC_END], xs)
        raw = torch.logit(torch.tensor(time, dtype=torch.float64)).clamp(-20, 20).item()
        return self.package.nar.CachedNAR(self.model, chunk).velocity(xs, raw)

    def compose(self, script, seed):
        protocol, request = self.package.protocol, self.request(script)
        cut = False
        if request.cot == "off":
            score = []
        elif request.abc is not None:
            score = self.tokenizer.encode(request.abc)
        else:
            score, cut = self.write(protocol.token_prefixes(request, self.tokenizer), "abc", SCORE_TOKENS)
        prompt = protocol.token_prefixes(request, self.tokenizer, score)
        negative = protocol.negative_prefix(request, self.tokenizer, score) if request.guidance != 1 else None
        codes, unended = self.write(prompt, "semantic", CODES, negative, request.guidance)
        codes = [token - protocol.CODEC_OFFSET for token in codes]
        latents = self.solve(prompt, codes, seed, script.get("steps", STEPS))
        return {"score": score, "codes": codes, "cut": cut or unended, "latents": latents, "prompt": prompt}


def moved(a, b):
    return 1.0 if a.shape != b.shape else ((a - b).abs().max() / b.abs().max()).item()


def flat(xs, stride=1):
    return rounded(xs.flatten(), stride)


def chances(package, logits, sampling, history, phase, without_score=False):
    """What `sampling` can draw, the likeliest first."""
    scores = package.sampling.distribution(logits[None], sampling, history, len(history), phase, without_score)[0]
    probabilities, ids = scores.softmax(-1).sort(descending=True)
    kept = int((probabilities > 0).sum())
    return [[ids[i].item(), round(probabilities[i].item(), 7)] for i in range(kept)]


def prompts(reference, script, scored):
    protocol, request = reference.package.protocol, reference.request(script)
    score = [] if request.cot == "off" else scored
    return {"mode": script["mode"], "score": score,
            "before_score": None if request.cot == "off" else protocol.token_prefixes(
                dataclasses.replace(request, abc=None), reference.tokenizer),
            "before_codes": protocol.token_prefixes(request, reference.tokenizer, score),
            "unasked": protocol.negative_prefix(request, reference.tokenizer, score)}


def parts(reference, prompt, tokens, frames, first_seed):
    """Goldens of the model's parts alone, after the prompts of one song."""
    package, protocol = reference.package, reference.package.protocol
    ends = {"abc": protocol.ABC_END, "semantic": protocol.MUSIC_END}
    written = {}
    for phase, name, rows in [("abc", "before_score", slice(0, protocol.ABC_END + 1)),
                              ("semantic", "before_codes", slice(protocol.MUSIC_END, protocol.CODEC_OFFSET + protocol.CODEC_SIZE))]:
        logits = reference.forced(prompt[name], tokens[phase])[-1]
        default = getattr(protocol.GenerationConfig(), phase)
        # nothing past the least number of tokens, so that the end can be drawn
        sampling = dataclasses.replace(default, min_tokens=0)
        assert logits[ends[phase]].isfinite()
        written[phase] = {"tokens": tokens[phase], "logits": flat(logits[rows], LOGITS_STRIDE),
                          "chances": chances(package, logits, sampling, tokens[phase], phase)}
    codes = [token - protocol.CODEC_OFFSET for token in tokens["semantic"]]
    xs = noise(first_seed, (frames, CONFIG["latent_dim"]), UNIT)
    times = [1.0, 0.984375, 0.4]
    return written | {"flow": {"codes": codes, "frames": frames, "seed": first_seed, "times": times, "stride": LATENTS_STRIDE,
                               "velocities": [flat(reference.velocity(prompt["before_codes"], codes, xs, t), LATENTS_STRIDE)
                                              for t in times]}}


def mistakes(reference, prompt, flow, song, latents, samples):
    model, package, wrong = reference.model, reference.package, {}
    xs = noise(flow["seed"], (flow["frames"], CONFIG["latent_dim"]), UNIT)
    velocity = lambda time=0.4, codes=flow["codes"]: reference.velocity(prompt, codes, xs, time)
    right = velocity()
    with patched(model.config, "timestep_shift", 1.0):
        wrong["times not shifted"] = moved(velocity(), right)
    wrong["another time"] = moved(velocity(0.9), right)
    wrong["other codes"] = moved(velocity(codes=[c + 1 for c in flow["codes"]]), right)
    layer = model.model.layers[0]
    with patched(layer.nar_self_attn, "project_qkv", layer.self_attn.project_qkv):
        wrong["the writer's attention in the flow"] = moved(velocity(), right)
    with patched(layer.nar_mlp, "forward", layer.mlp.forward):
        wrong["the writer's feed-forward in the flow"] = moved(velocity(), right)
    attention = package.nar.attention
    causal = lambda q, k, v, **kw: attention(q, k, v, **kw) if len(q) == len(k) else torch.cat(
        [attention(q[i:i + 1], k[:len(k) - len(q) + i + 1], v[:len(k) - len(q) + i + 1]) for i in range(len(q))])
    with patched(package.nar, "attention", causal):
        wrong["latents that do not read the later ones"] = moved(velocity(), right)
    pe = model.latent_pos_embed.forward
    with patched(model.latent_pos_embed, "forward", lambda ids: pe((ids - 1).clamp(min=0))):
        wrong["places without the edge"] = moved(velocity(), right)
    solve = lambda context=reference.context, steps=1: Reference(
        package, model, None, None, context).solve(song["prompt"], song["codes"], SEED, steps)
    read, before = package.nar.CachedNAR.velocity, []

    def first_only(self, xs, raw):
        before.append(before[-1] if len(before) % 2 else read(self, xs, raw))
        return before[-1]

    with patched(package.nar.CachedNAR, "velocity", first_only):
        wrong["steps without their middles"] = moved(solve(), song["latents"])
    wrong["the song's parts cut elsewhere"] = moved(solve(context=reference.context - 20), song["latents"])
    first = reference.vae.decoder.layers[1].layers[0]
    beta = first.beta.data.clone()
    first.beta.data.zero_()
    wrong["no beta in a Snake"] = moved(reference.vae.decode(latents), samples)
    first.beta.data.copy_(beta)
    halved = torch.cat([reference.vae.decode(latents[..., a:b]) for a, b in [(0, 256), (256, None)]], -1)
    wrong["tiles of the latents alone"] = moved(halved, samples[..., :halved.shape[-1]])
    return wrong


def golden_tiny(package):
    lines = ranks()
    model, vae, listed = tiny(package)
    reference = Reference(package, model, vae, small_tokenizer(package, lines), CONTEXT)
    protocol = package.protocol
    # the ends' rows of the head follow those of tokens this late in the first song
    first = reference.compose(SAID[0], SEED)
    louder = [[protocol.ABC_END, first["score"][ENDS["score"]], LOUDER["score"]],
              [protocol.MUSIC_END, first["codes"][ENDS["codes"]] + protocol.CODEC_OFFSET, LOUDER["codes"]]]
    for end, token, by in louder:
        model.lm_head.weight.data[end] = by * model.lm_head.weight.data[token]
    said, songs = [], []
    for script in SAID:
        song = reference.compose(script, script.get("seed", SEED))
        songs.append(song)
        with torch.no_grad():
            samples = vae.decode_tiled(song["latents"].T[None])[0]
        print(script, len(song["score"]), "of the score,", len(song["codes"]), "codes, cut" if song["cut"] else "codes",
              "latents up to", song["latents"].abs().max().item(), "samples up to", samples.abs().max().item())
        said.append(script | {"seed": script.get("seed", SEED), "score_ids": song["score"], "codes": song["codes"],
                              "cut": song["cut"], "latents": flat(song["latents"], LATENTS_STRIDE),
                              "text": reference.tokenizer.decode(song["score"]) if script["mode"] != "off" else None,
                              "len": samples.numel(), "samples": flat(samples.T, SAMPLES_STRIDE)})
    given = reference.tokenizer.encode(SCORE)
    asked = [prompts(reference, {"mode": mode}, given) for mode in ["full", "melody", "off"]]
    tokens = {"abc": [65, 66, 65, 10], "semantic": [protocol.CODEC_OFFSET + c for c in [5, 32767, 5, 5, 0, 1200]]}
    alone = parts(reference, asked[0], tokens, 12, 9300)
    without = reference.forced(asked[2]["before_codes"], tokens["semantic"])[-1]
    # one token has nearly all the mass
    without[protocol.CODEC_OFFSET + 77] = without[protocol.MUSIC_END:protocol.CODEC_OFFSET + protocol.CODEC_SIZE].max() + 12
    latents = noise(9400, (1, CONFIG["latent_dim"], TILED_FRAMES), 1.0)
    with torch.no_grad():
        samples = vae.decode(latents)
        wrong = mistakes(reference, asked[0]["before_codes"], alone["flow"], songs[1], latents, samples)
    print({k: round(v, 3) for k, v in wrong.items()}, "decoded up to", samples.abs().max().item())
    assert any(not song["cut"] for song in songs) and any(song["cut"] for song in songs), "no song ends, or all do"
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "qwen.tiktoken").write_text(lines)
    (FIXTURES / "golden.json").write_text(json.dumps({
        "config": CONFIG, "vae_config": VAE_CONFIG, "weights": listed["model"], "vae_weights": listed["vae"],
        "louder": louder, "style": STYLE, "lyrics": LYRICS, "score": SCORE,
        "ids": [[text, reference.tokenizer.encode(text)] for text in TEXTS], "prompts": asked, "parts": alone,
        "without_score": {"louder": [77, 12], "chances": chances(
            package, without, dataclasses.replace(protocol.GenerationConfig().semantic, min_tokens=0), tokens["semantic"],
            "semantic", True)},
        "decoded": {"frames": TILED_FRAMES, "seed": 9400, "stride": SAMPLES_STRIDE,
                    "samples": flat(samples[0].T, SAMPLES_STRIDE)},
        "limits": {"score": SCORE_TOKENS, "codes": CODES}, "steps": STEPS, "strides": {
            "logits": LOGITS_STRIDE, "samples": SAMPLES_STRIDE, "latents": LATENTS_STRIDE},
        "said": said, "wrong": wrong}) + "\n")
    sys.exit("\n".join(f"{name} changes only {by:.3g}" for name, by in wrong.items() if by < VISIBLE) or None)


def published_parts(reference, written, golden):
    """Every part of a real checkpoint, after the codes and latents of `golden` when it is given."""
    protocol, request = reference.package.protocol, reference.request(
        {"mode": "full", "score": PUBLISHED["score"]}, PUBLISHED["style"], PUBLISHED["lyrics"])
    device, dtype = reference.model.lm_head.weight.device, reference.model.lm_head.weight.dtype
    scored = reference.tokenizer.encode(PUBLISHED["score"])
    before_score = protocol.token_prefixes(dataclasses.replace(request, abc=None), reference.tokenizer)
    before_codes = protocol.token_prefixes(request, reference.tokenizer, scored)
    if written is None:
        sampling = protocol.Sampling(min_tokens=PUBLISHED_CODES, max_tokens=PUBLISHED_CODES)
        written, _, _ = reference.package.sampling.generate_tokens(reference.model, before_codes, sampling, 7, "semantic")
    codes = [token - protocol.CODEC_OFFSET for token in written]
    parts = {}
    with torch.no_grad():
        for phase, prompt, tokens, rows in [
                ("abc", before_score, scored, slice(0, protocol.ABC_END + 1)),
                ("semantic", before_codes, written, slice(protocol.MUSIC_END, protocol.CODEC_OFFSET + protocol.CODEC_SIZE))]:
            logits = reference.model(torch.tensor([prompt + tokens], device=device), use_cache=False, return_dict=True,
                                     logits_to_keep=1).logits[0, -1].float().cpu()
            sampling = dataclasses.replace(getattr(protocol.GenerationConfig(), phase), min_tokens=0)
            parts[phase] = {"prompt": prompt, "tokens": tokens, "logits": logits[rows],
                            "chances": chances(reference.package, logits, sampling, tokens, phase)}
        xs = noise(PUBLISHED_SEED, (len(codes), 64), UNIT).to(device, dtype)
        times = [1.0, 0.984375, 0.4]
        velocities = [reference.velocity(before_codes, codes, xs, t).float().cpu() for t in times]
        latents = reference.solve(before_codes, codes, PUBLISHED_SEED, 32)
        given = latents if golden is None else golden["latents"]
        samples = reference.vae.decode(given.T[None].to(device))[0].T.cpu()
    return parts | {"codes": codes, "times": times, "velocities": velocities, "latents": latents, "samples": samples}


def golden_published(package, directory, vae_directory):
    tokenizer = package.tokenization.YuE2TextTokenizer(directory / "qwen.tiktoken")
    from safetensors.torch import load_file

    config = package.modeling.YuE2Config(**json.loads((directory / "config.json").read_text()))
    with patched(package.modeling.YuE2ForCausalLM, "post_init", lambda self: None), torch.device("meta"):
        model = package.modeling.YuE2ForCausalLM(config).eval()
    weights = {k: v.float() for k, v in load_file(directory / "model.safetensors").items()}
    missing, unexpected = model.load_state_dict(weights, assign=True, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    vae_config = package.vae.YuE2VAEConfig(**json.loads((vae_directory / "config.json").read_text()))
    with patched(package.vae.YuE2VAE, "post_init", lambda self: None):
        vae = package.vae.YuE2VAE(vae_config, decoder_only=True).eval()
    set_weights(vae, {k: v for k, v in load_file(vae_directory / "model.safetensors").items() if k.startswith("decoder.")})
    reference = Reference(package, model, vae, tokenizer, config.max_position_embeddings)
    golden = published_parts(reference, None, None)
    print("latents up to", golden["latents"].abs().max().item(), "samples up to", golden["samples"].abs().max().item())
    if torch.cuda.is_available():
        # what the publisher's own dtype moves
        reference.model, reference.vae = model.to("cuda", torch.bfloat16), vae.to("cuda")
        own = published_parts(reference, golden["semantic"]["tokens"], golden)
        rounding = {phase: moved(own[phase]["logits"], golden[phase]["logits"]) for phase in ["abc", "semantic"]}
        rounding |= {f"velocity at {t}": moved(a, b) for t, a, b in zip(own["times"], own["velocities"], golden["velocities"])}
        rounding |= {name: moved(own[name], golden[name]) for name in ["latents", "samples"]}
        print("in bf16 on CUDA:", rounding)
    for phase in ["abc", "semantic"]:
        golden[phase]["logits"] = flat(golden[phase]["logits"], LOGITS_STRIDE)
    golden["velocities"] = [flat(xs, LATENTS_STRIDE) for xs in golden["velocities"]]
    golden["samples"] = flat(golden["samples"], SAMPLES_STRIDE)
    golden["latents"] = flat(golden["latents"], 1)
    (directory / "speech.json").write_text(json.dumps(PUBLISHED | golden | {
        "seed": PUBLISHED_SEED, "ids": [[text, tokenizer.encode(text)] for text in PUBLISHED_TEXTS],
        "strides": {"logits": LOGITS_STRIDE, "samples": SAMPLES_STRIDE, "latents": LATENTS_STRIDE}}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--published", type=Path, nargs=2, metavar=("DIR", "VAE_DIR"))
    args = parser.parse_args()
    package = Package(args.package.resolve())
    if args.published:
        return golden_published(package, *args.published)
    golden_tiny(package)


if __name__ == "__main__":
    main()
