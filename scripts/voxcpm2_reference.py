#!/usr/bin/env python3
"""Regenerates tests/fixtures/voxcpm2_tiny, what a tiny VoxCPM2 with drawn weights says.

The authors' `voxcpm` package loads a checkpoint in the published layout, shrunk, with weights drawn from
`speech_reference.noise`. The fixture keeps their names, shapes and scales, a small tokenizer, and goldens of each part
(the prompt's ids, a clip's latents, patches as the language models read them, the states after a prompt, a patch drawn
from noise, the codec's decoder) and of whole utterances, with every random draw replaced by the same noise. It fails
when a mistake from `mistakes` would be too small to see.

With `--published DIR` it speaks as the real checkpoint `DIR` instead, in f32, and writes `DIR/speech.json` for the
`speech_published` test; `--clip WAV TEXT` is a voice to clone there.

`--package` is a checkout of github.com/OpenBMB/VoxCPM. Read it first: it runs as you.

usage: voxcpm2_reference.py --package DIR [--published DIR --clip WAV TEXT]
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from safetensors.torch import save_file

from speech_reference import clip, draw, fan_in_scale, noise, patched, rounded

FIXTURES = Path(__file__).resolve().parent.parent / "crates/inference/tests/fixtures/voxcpm2_tiny"
AUDIO_TOKENS = ["<|audio_start|>", "<|audio_end|>", "<|audio_prompt_start|>", "<|audio_prompt_end|>"]
FIRST_AUDIO_TOKEN = 101
VOCAB = 480
WORD_START = "\u2581"
WORDS = [WORD_START + word for word in ["the", "tide", "turns", "at", "noon", "boats", "slowly", "\u4f60\u597d"]] + [
    "\u4f60\u597d", "\u4e16\u754c"]
FACTORS = [1.0, 1.1, 1.3, 1.6, 2.5, 4.0, 7.0, 9.0]
# biases drown the latents, or they fade on the way out, unless the codec is drawn so
CODEC_BIAS = 0.02
CODEC_GAIN = 1.45
LOCAL = {"hidden_dim": 32, "ffn_dim": 48, "num_heads": 2, "num_layers": 2, "kv_channels": 16}
CONFIG = {
    "architecture": "voxcpm2",
    "lm_config": {"bos_token_id": 1, "eos_token_id": 2, "hidden_size": 48, "intermediate_size": 64,
                  "max_position_embeddings": 32768, "num_attention_heads": 4, "num_hidden_layers": 2,
                  "num_key_value_heads": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000, "kv_channels": 16,
                  "rope_scaling": {"type": "longrope", "long_factor": FACTORS, "short_factor": FACTORS,
                                   "original_max_position_embeddings": 32768},
                  "vocab_size": VOCAB, "use_mup": False, "scale_emb": 12, "dim_model_base": 256, "scale_depth": 1.4},
    "patch_size": 4, "feat_dim": 8, "scalar_quantization_latent_dim": 24, "scalar_quantization_scale": 9,
    "residual_lm_num_layers": 2, "residual_lm_no_rope": True, "encoder_config": LOCAL,
    "dit_config": LOCAL | {"mean_mode": False, "cfm_config": {
        "sigma_min": 1e-06, "solver": "euler", "t_scheduler": "log-norm", "inference_cfg_rate": 2.0}},
    "audio_vae_config": {"encoder_dim": 4, "encoder_rates": [2, 5, 8, 8], "latent_dim": 8, "decoder_dim": 128,
                         "decoder_rates": [8, 6, 5, 2, 2, 2], "sr_bin_boundaries": [20000, 30000, 40000],
                         "sample_rate": 16000, "out_sample_rate": 48000},
    "max_length": 512, "device": "cpu", "dtype": "float32",
}
RATE = 16000
# at the rate the codec hears, and no whole number of patches
CLIP = {"rate": RATE, "seed": 8010, "text": "The boats turn.", "segments": [[4000, 0.5], [3000, 0.02], [5111, 0.3]]}
TEXTS = ["the tide turns at noon", "\u4f60\u597d\uff0c \u4e16\u754c \u4f60\u597d.", "(slowly)boats 17:45 \u00e9\U0001f44b"]
SAID = [
    {"text": "the tide turns at noon"},
    {"text": "boats  turn\n\u4f60\u597d", "instructions": "(slowly)", "steps": 5, "guidance": 1.5},
    # too long for one token: the second drawing is short enough, and the third is kept as it is
    {"text": "a", "steps": 3, "seed": 20300},
    {"text": "a", "steps": 3, "seed": 20400},
    {"text": "at noon", "clip": True},
    {"text": "the tide", "clip": True, "continued": True},
]
MOST = 14
DRAWS = 9000
# past the default, for the projection of the free velocity to show
GUIDANCE = 3.0
DECODED_STEPS = 230
STRIDE = 97
STRIDES = [7, STRIDE]
# what noise of unit variance is, drawn as `noise` is
UNIT = 3 ** 0.5
# the least a mistake may change, as a part of the largest value
VISIBLE = 0.05
PUBLISHED = [
    {"text": "The tide turns at noon, and the boats turn with it."},
    {"text": "\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u53bb\u6d77\u8fb9\u6563\u6b65\u5427\u3002"},
    {"text": "We should be back before the storm.", "instructions": "A young woman, gentle and slow"},
    {"text": "We should be back before the storm, unless the wind turns.", "clip": True},
    {"text": "We should be back before the storm, unless the wind turns.", "clip": True, "continued": True},
]
PUBLISHED_STRIDES = [61, 997]


def tokenizer():
    """A byte-fallback BPE with the audio tokens at the ids the model reads."""
    vocab, merges = {}, []

    def add(token):
        while FIRST_AUDIO_TOKEN <= len(vocab) < FIRST_AUDIO_TOKEN + len(AUDIO_TOKENS):
            vocab[AUDIO_TOKENS[len(vocab) - FIRST_AUDIO_TOKEN]] = len(vocab)
        vocab.setdefault(token, len(vocab))

    for token in ["<unk>", "<s>", "</s>", WORD_START, *(chr(c) for c in range(33, 127)), "\u4f60", "\u597d", "\u4e16",
                  "\u754c", *(f"<0x{byte:02X}>" for byte in range(256))]:
        add(token)
    for word in WORDS:
        whole = word[0]
        for c in word[1:]:
            if whole + c not in vocab:
                merges.append([whole, c])
                add(whole + c)
            whole += c
    assert len(vocab) <= VOCAB, len(vocab)
    special = [{"id": i, "content": token, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
                "special": True} for i, token in enumerate(["<unk>", "<s>", "</s>"])]
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": special,
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Prepend", "prepend": WORD_START},
                {"type": "Replace", "pattern": {"String": " "}, "content": WORD_START}]},
            "pre_tokenizer": None, "post_processor": None, "decoder": None,
            "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                      "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
                      "vocab": vocab, "merges": merges}}


def scale(name, shape):
    if name.startswith("decoder.") and name.endswith("weight_g"):
        return CODEC_GAIN
    if name.endswith("alpha") or "scale_embed" in name or name.endswith("weight_g"):
        return 1.0
    if name.startswith("base_lm.embed") or "special_token" in name:
        return 1.0
    if name.endswith("bias") or "bias_embed" in name:
        return CODEC_BIAS if name.startswith(("encoder.", "decoder.")) else 0.2
    if len(shape) < 2 or name.endswith("weight_v"):
        return 1.0
    return fan_in_scale(shape, 3.0 if name.startswith("stop") else 1.6)


def checkpoint(work):
    """The published layout under `work`, and what the fixture lists of its weights."""
    from voxcpm.model.voxcpm2 import VoxCPM2Model, VoxCPMConfig
    from voxcpm.modules.audiovae import AudioVAEV2

    (work / "config.json").write_text(json.dumps(CONFIG))
    config = VoxCPMConfig.model_validate(CONFIG)
    vae = AudioVAEV2(config.audio_vae_config)

    class NoTokens:
        vocab = {}

    model = VoxCPM2Model(config, NoTokens(), vae, device="cpu")
    listed, seed = {}, 1
    states = {
        "model": {k: v for k, v in model.state_dict().items() if not k.startswith("audio_vae.")},
        "codec": {k: v for k, v in vae.state_dict().items() if v.is_floating_point() and "fc_logvar" not in k},
    }
    for part, state in states.items():
        listed[part], tensors = draw({k: (v.shape, scale(k, v.shape)) for k, v in state.items()}, seed)
        seed += len(state)
        if part == "model":
            save_file({k: v.contiguous() for k, v in tensors.items()}, work / "model.safetensors")
        else:
            rest = {k: v for k, v in vae.state_dict().items() if k not in tensors}
            torch.save({"state_dict": tensors | rest}, work / "audiovae.pth")
    return listed


class Reference:
    def __init__(self, directory):
        from voxcpm.model import voxcpm2 as module

        with patched(module, "pick_runtime_dtype", lambda *_: "float32"):
            self.model = module.VoxCPM2Model.from_local(str(directory), optimize=False, device="cpu")
        self.model.to(torch.float32)
        self.draws = 0

    def randn(self, *shape, **_):
        """In place of `torch.randn`: the n-th call draws from seed `first + n`."""
        shape = shape[0] if isinstance(shape[0], (tuple, list)) else shape
        self.draws += 1
        return noise(self.draws - 1, shape, UNIT)

    def text(self, script):
        """The text as `VoxCPM.generate` and its command line hand it to the model."""
        import re

        text = re.sub(r"\s+", " ", script["text"]).strip()
        voice = re.sub(r"[()\uff08\uff09]", "", script.get("instructions", "")).strip()
        return f"({voice}){text}" if voice else text

    def ids(self, text):
        return self.model.text_tokenizer(text)

    @torch.no_grad()
    def heard(self, wav, side):
        return self.model._encode_wav(str(wav), padding_mode=side)

    @torch.no_grad()
    def read(self, latents):
        return self.model.enc_to_lm_proj(self.model.feat_encoder(latents))

    @torch.no_grad()
    def decode(self, latents):
        return self.model.audio_vae.decode(latents)[0, 0]

    @torch.no_grad()
    def flow(self, states, before, seed, steps, guidance):
        """A patch after the states `(1, 2, width)`."""
        self.draws = seed
        base, residual = states.unbind(1)
        mu = torch.cat([self.model.lm_to_dit_proj(base), self.model.res_to_dit_proj(residual)], -1)
        with patched(torch, "randn", self.randn):
            return self.model.feat_decoder(mu=mu, patch_size=self.model.patch_size, n_timesteps=steps, cfg_value=guidance,
                                           cond=before.transpose(1, 2)).transpose(1, 2)

    @torch.no_grad()
    def say(self, script, wav, text, seed, most=None):
        """The states each patch was drawn from, the patches, and the samples."""
        model, self.draws = self.model, seed
        states, patches, stops = [], [], []
        draw_patch, stop_head = model.feat_decoder.forward, model.stop_head.forward
        projections = [model.lm_to_dit_proj.forward, model.res_to_dit_proj.forward]

        def keep(into, forward):
            def run(x, *args, **kwargs):
                into.append(x.detach().clone())
                return forward(x, *args, **kwargs)
            return run

        def drawn(*args, **kwargs):
            patches.append(draw_patch(*args, **kwargs))
            return patches[-1]

        def stopping(x):
            out = stop_head(x)
            stops.append((out[0, 1] - out[0, 0]).item())
            return out

        clipped = {"reference_wav_path": str(wav)} if script.get("clip") else {}
        if script.get("continued"):
            clipped |= {"prompt_wav_path": str(wav), "prompt_text": text}
        target = self.text(script)
        with (patched(torch, "randn", self.randn), patched(model.feat_decoder, "forward", drawn),
              patched(model.stop_head, "forward", stopping),
              patched(model.lm_to_dit_proj, "forward", keep(states, projections[0])),
              patched(model.res_to_dit_proj, "forward", keep(states, projections[1]))):
            samples = model.generate(target, inference_timesteps=script.get("steps", 10), retry_badcase=True,
                                     cfg_value=script.get("guidance", 2.0), **({"max_len": most} if most else {}),
                                     **clipped)
        states = torch.stack([torch.cat(states[i:i + 2]) for i in range(0, len(states), 2)])
        return {"states": states, "patches": torch.cat(patches).transpose(1, 2), "stops": stops,
                "samples": samples.flatten(), "draws": self.draws - seed}


def moved(a, b):
    return 1.0 if a.shape != b.shape else ((a - b).abs().max() / b.abs().max()).item()


def golden(reference, wav, clip_text, scripts, first_seed, strides, most=None):
    """The goldens both kinds of checkpoint are held to: every so many of the states and the samples."""
    said = []
    for i, script in enumerate(scripts):
        seed = script.get("seed", first_seed + 1000 * i)
        out = reference.say(script, wav, clip_text, seed, most)
        samples = out["samples"]
        # a speech too long for its text is drawn again, and the last one kept
        patches = len(samples) // (reference.model.patch_size * reference.model.audio_vae.decode_chunk_size)
        print(script["text"][:40], patches, "of", out["draws"], "patches,", len(samples), "samples up to",
              samples.abs().max().item(), "stops", [round(x, 1) for x in out["stops"]][-4:])
        said.append(script | {
            "seed": seed, "ids": reference.ids(reference.text(script)), "patches": patches, "drawn": out["draws"],
            "stops": [round(x, 5) for x in out["stops"][-patches:]], "strides": strides, "len": len(samples),
            "states": rounded(out["states"][0].flatten(), strides[0]),
            "latents": rounded(out["patches"][-patches:].flatten(), 1),
            "samples": rounded(samples, strides[1])})
    return said


def mistakes(reference, wav, heard, states, patch, speech, latents):
    model, wrong = reference.model, {}
    script = SAID[-1]
    said = reference.say(script, wav, CLIP["text"], DRAWS, MOST)

    other = reference.say(script, wav, CLIP["text"], DRAWS + 500, MOST)["samples"]
    length = min(len(other), len(said["samples"]))
    wrong["speech from other noise"] = moved(other[:length], said["samples"][:length])

    def on_states(name, *context):
        with context[0]:
            other = reference.say(script, wav, CLIP["text"], DRAWS, MOST)
        wrong[name] = moved(other["states"][0], said["states"][0])

    on_states("states of the clip left as they are", patched(model.fsq_layer, "forward", lambda x: x))
    unrounded = lambda x: model.fsq_layer.out_proj(torch.tanh(model.fsq_layer.in_proj(x)))
    on_states("states of the clip not rounded", patched(model.fsq_layer, "forward", unrounded))
    on_states("positions in the residual language model",
              patched(model.residual_lm, "rope_emb", model.base_lm.rope_emb))
    with patched(model.audio_vae, "encode", lambda audio, rate, encode=model.audio_vae.encode: encode(audio.flip(-1), rate)):
        wrong["the clip backwards"] = moved(reference.heard(wav, "right"), heard)
    wrong["silence before the clip"] = moved(reference.heard(wav, "left"), heard)

    flow = lambda: reference.flow(states, heard[-1:], DRAWS, 10, GUIDANCE)
    solver, dit = model.feat_decoder, model.feat_decoder.estimator
    with patched(solver, "optimized_scale", lambda a, b: torch.ones(1, 1)):
        wrong["the free velocity not projected"] = moved(flow(), patch)
    with patched(dit.delta_time_mlp, "forward", lambda x: torch.zeros_like(x)):
        wrong["no embedding for the step"] = moved(flow(), patch)
    solve = solver.solve_euler
    with patched(solver, "solve_euler", lambda **kw: solve(**(kw | {"t_span": torch.linspace(1, 0, 11)}))):
        wrong["even steps"] = moved(flow(), patch)
    wrong["less guidance"] = moved(reference.flow(states, heard[-1:], DRAWS, 10, 1.0), patch)
    wrong["no patch before"] = moved(reference.flow(states, torch.zeros_like(heard[-1:]), DRAWS, 10, GUIDANCE), patch)

    decode = lambda: reference.decode(latents)
    vae = model.audio_vae
    with patched(vae, "out_sample_rate", 24000):
        wrong["another rate's scales"] = moved(decode(), speech)
    wrong["pieces with nothing kept between them"] = moved(
        torch.cat([reference.decode(piece) for piece in latents.split(100, -1)]), speech)
    return wrong


def published(directory, wav, text):
    import librosa
    import soundfile

    # on CUDA the codec's encoder differs from itself in f64 by 3e-3, on the CPU by 8e-6
    reference = Reference(directory)
    samples, _ = librosa.load(wav, sr=RATE, mono=True)
    with tempfile.TemporaryDirectory() as work:
        wav = Path(work) / "clip.wav"
        soundfile.write(wav, samples, RATE, subtype="FLOAT")
        said = golden(reference, wav, text, PUBLISHED, DRAWS, PUBLISHED_STRIDES)
        heard = reference.heard(wav, "right")
    (directory / "speech.json").write_text(json.dumps({
        "clip": {"samples": samples.tolist(), "rate": RATE, "text": text, "stride": 7,
                 "latents": rounded(heard.flatten(), 7)},
        "said": said}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--published", type=Path)
    parser.add_argument("--clip", nargs=2, metavar=("WAV", "TEXT"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.package / "src"))
    if args.published:
        return published(args.published, *args.clip)
    import soundfile

    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        weights = checkpoint(work)
        written = tokenizer()
        (work / "tokenizer.json").write_text(json.dumps(written))
        (work / "tokenizer_config.json").write_text(json.dumps(
            {"tokenizer_class": "LlamaTokenizerFast", "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}))
        reference = Reference(work)
        wav = work / "clip.wav"
        soundfile.write(wav, clip(CLIP["segments"], CLIP["seed"]).numpy(), RATE, subtype="FLOAT")
        heard = reference.heard(wav, "right")
        width, latent = CONFIG["lm_config"]["hidden_size"], CONFIG["feat_dim"]
        states, before = noise(8100, (1, 2, width), 1.0), heard[-1:]
        patch = reference.flow(states, before, DRAWS, 10, GUIDANCE)
        latents = noise(8200, (1, latent, DECODED_STEPS), 1.0)
        speech = reference.decode(latents)
        said = golden(reference, wav, CLIP["text"], SAID, DRAWS, STRIDES, MOST)
        wrong = mistakes(reference, wav, heard, states, patch, speech, latents)
        ids = [[text, reference.ids(text)] for text in TEXTS]
        read = reference.read(heard[None])
    print({k: round(v, 3) for k, v in wrong.items()})
    print("heard up to", heard.abs().max().item(), "decoded up to", speech.abs().max().item(), ids)
    flat = lambda x: rounded(x.flatten(), 1)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "tokenizer.json").write_text(json.dumps(written, ensure_ascii=True) + "\n")
    (FIXTURES / "golden.json").write_text(json.dumps({
        "config": CONFIG, "weights": weights["model"], "codec_weights": weights["codec"], "ids": ids, "most": MOST,
        "clip": CLIP | {"latents": flat(heard), "rows": flat(read)},
        "drawn": {"states_seed": 8100, "seed": DRAWS, "guidance": GUIDANCE, "patch": flat(patch)},
        "decoded": {"steps": DECODED_STEPS, "seed": 8200, "stride": STRIDE, "samples": rounded(speech, STRIDE)},
        "said": said, "wrong": wrong,
    }) + "\n")
    sys.exit("\n".join(f"{name} changes only {by:.3g}" for name, by in wrong.items() if by < VISIBLE) or None)


if __name__ == "__main__":
    main()
