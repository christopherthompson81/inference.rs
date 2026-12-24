#!/usr/bin/env python3
"""Regenerates tests/fixtures/chatterbox_tiny, what tiny Chatterbox checkpoints with drawn weights say.

Resemble AI's `chatterbox` package builds its models shrunk, in the published layout, with weights drawn from
`speech_reference.noise`: the voice encoder, S3Gen with its tokenizer and speaker encoder, an English and a multilingual
T3, and Perth's watermark. The fixture keeps their names, shapes and scales, two small tokenizers, a built-in voice, and
goldens of each part (text ids, a clip's voice, T3's logits and greedy tokens, mels, samples, the watermark) and of the
whole, with every random draw replaced by the same noise and every resampler by scipy's polyphase one. It fails when a
mistake from `mistakes` would be too small to see.

With `--published DIR` it speaks as the real checkpoint in `DIR` instead, a voice cloned from `--clip`, and writes
`DIR/speech.json` for the `speech_published` test.

`--package` is a checkout of github.com/resemble-ai/chatterbox, and `--also` one of each other package it imports that
is not installed (Perth, S3Tokenizer, conformer, diffusers 0.29). Read them first: they run as you.

usage: chatterbox_tiny_reference.py --package DIR [--also DIR]... [--published DIR --clip WAV]
"""

import argparse
import json
import sys
import types
from functools import partial
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import scipy.signal
import torch

from speech_reference import Draws, clip, fan_in_scale, noise, patched, rounded

FIXTURES = Path(__file__).resolve().parent.parent / "crates/inference/tests/fixtures/chatterbox_tiny"
WATERMARK = "perth_net_250000.pth.tar"
STRIDE = 97
PUBLISHED_STRIDE = 997
# every so many logits
KEPT_LOGITS = 211
DRAWS = 9000
FIRST_SEEDS = {"ve": 1, "s3gen": 100, "t3_cfg": 3000, "t3_mtl23ls_v2": 3500, "watermark": 4000}
MOST = 12
# the least a mistake may move the largest value, as a part of it
VISIBLE = 0.05
T3 = {"hidden_size": 128, "intermediate_size": 96, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2}
TOKENIZER = {"n_audio_state": 128, "n_audio_head": 2, "n_audio_layer": 2}
ENCODER = {"input_size": 32, "output_size": 32, "attention_heads": 2, "linear_units": 48, "num_blocks": 1}
ESTIMATOR = {"channels": [64], "n_blocks": 1, "num_mid_blocks": 2, "num_heads": 2}
WATERMARK_HIDDEN = 4
# tokens of the built-in voice, and of T3's prompt of it
VOICE, PROMPT = 5, 9
# a voice to clone: `[samples, scale]` of noise at 24 kHz, its ends quiet enough to be cut
CLIP = {"rate": 24000, "seed": 9900, "segments": [[7000, 0.0005], [30000, 0.3], [20000, 0.1], [9000, 0.4], [6100, 0.0004]]}
LETTERS = [*".,!?'\"-", *"abcdefghijklmnopqrstuvwxyz", *"ABCDEFGHIJKLMNOPQRSTUVWXYZ", *"0123456789"]
MARKS = [*"\u0301\u0308\u0303\u0327", *"\u00df\u0438\u0434\u0442\u043f\u0440\u0432\u0435", *"\u1112\u1161\u11ab\u1100\u116e\u11a8\u110b\u1165"]
MERGES = ["t h", "i n", "th e", "n d", "o n"]
RULED = ["the tide turns", "", "   ", "Boats -- and  tide\n turn...  ", "\u201cWhy?\u201d said \u2018no one\u2019 \u2013 at noon; or \u2014 later:",
         "noon - 4 , p.m. \u2026", "\u00dfoats!", "It costs $3.50 [SPACE] [laughter]", "wait-", "boats\u3002", "\u00c9t\u00e9 \u00e0 No\u00ebl?"]
TAGGED = [["\u00c9t\u00e9 \u00e0 No\u00ebl", "fr"], ["\ud55c\uad6d\uc5b4 ", "ko"], ["\u041f\u0440\u0438\u0432\u0435\u0442, \u0434\u0435\u0442\u0438!", "ru"], ["The tide", None], ["Boote \u00fcber", "de"]]
SAID = [{"text": "The tide turns at noon."}, {"text": "Boats, and the tide. " * 30, "clip": True, "exaggeration": 0.8, "cfg_weight": 0.3},
        {"text": "Boote am Mittag.", "language": "de"}, {"text": "La mar\u00e9e", "language": "fr", "clip": True}]
PUBLISHED = [
    {"text": "The tide turns at noon."},
    {"text": "Platform 4, 17:45 - is this seat taken? It costs $3.50; or 20% less, after 9 p.m...", "clip": True},
    {"text": "The harbor woke slowly. Three boats left before dawn, and only two of them came back before the storm did. "
             "The third was found a week later, a mile up the coast, with its sail neatly folded and nobody aboard."},
    {"text": "Trois bateaux ont laiss\u00e9 le port avant l'aube ; deux seulement sont revenus avant la temp\u00eate.", "language": "fr"},
    {"text": "\uc138 \ucc99\uc758 \ubc30\uac00 \uc0c8\ubcbd\uc5d0 \ud56d\uad6c\ub97c \ub5a0\ub0ac\ub2e4.", "language": "ko", "clip": True},
]


def polyphase(y, *, orig_sr, target_sr, **_):
    if orig_sr == target_sr:
        return y
    common = np.gcd(orig_sr, target_sr)
    return scipy.signal.resample_poly(y, target_sr // common, orig_sr // common).astype(np.float32)


def tokenizer(tags, vocab_size):
    special = ["[STOP]", "[UNK]", "[SPACE]"]
    last = ["[START]", "[laughter]", *(f"[{tag}]" for tag in tags)]
    letters = LETTERS + (MARKS if tags else [])
    vocab = {token: i for i, token in enumerate(special + letters + [m.replace(" ", "") for m in MERGES])}
    vocab |= {token: 255 + i for i, token in enumerate(last)}
    assert len(vocab) < vocab_size
    return {"version": "1.0", "truncation": None, "padding": None,
            "added_tokens": [{"id": vocab[t], "special": True, "content": t, "single_word": False, "lstrip": False,
                              "rstrip": False, "normalized": False} for t in special + last],
            "normalizer": None, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
            "model": {"type": "BPE", "dropout": None, "unk_token": "[UNK]", "continuing_subword_prefix": None,
                      "end_of_word_suffix": None, "fuse_unk": False, "vocab": vocab, "merges": MERGES}}


def scales(name, shape):
    if "conv_post" in name:
        return 0.3 if name.endswith("bias") else 0.03
    if name.endswith("running_mean"):
        return 0.1
    if positive(name):
        return 1.0
    if name.endswith("alpha"):
        return 1.0
    if name.endswith("f0_predictor.classifier.bias"):
        return 100.0
    if "f0_predictor.classifier" in name:
        return fan_in_scale(shape, 25.0)
    if "m_source" in name:
        return 6.0
    # the watermark's last layer, which a mark must be quieter than the speech for
    if name == "layers.6.conv.weight":
        return 0.0008
    if name == "layers.6.conv.bias":
        return 0.002
    if any(part in name for part in ["batchnorm", ".bn", "shortcut.1"]) and name.endswith("weight"):
        return 1.5
    if len(shape) == 1:
        return 1.5 if name.endswith("weight") else 0.1
    if any(part in name for part in ["_emb.", "input_embedding", "pre_attention_query"]):
        return 1.0
    if "speech_head" in name:
        return fan_in_scale(shape, 6.0)
    return fan_in_scale(shape, 1.8)


# a variance, or a weight norm's magnitude, is no signed draw
def positive(name):
    return name.endswith(("running_var", "original0"))


def drawn(module, first_seed):
    """Loads `module` with drawn weights and lists them."""
    listed, tensors = [], {}
    for name, value in module.state_dict().items():
        # the tokenizer computes these, and the published file leaves them out
        if name in ("tokenizer._mel_filters", "tokenizer.window") or not value.is_floating_point():
            continue
        weight = {"name": name, "shape": list(value.shape), "scale": scales(name, value.shape), "seed": first_seed + len(listed)}
        values = noise(weight["seed"], weight["shape"], weight["scale"])
        if positive(name):
            values = values.abs() + weight["scale"] / 2
        listed.append(weight)
        tensors[name] = values
    module.load_state_dict(tensors, strict=False)
    return listed, module.eval()


def with_sizes(real, small):
    return lambda *args, **kwargs: real(*args, **(kwargs | small))


class Stand:
    """The package's modules shrunk, and its random draws and resamplers replaced."""

    def __init__(self):
        import chatterbox.models.s3gen.s3gen as s3gen
        import chatterbox.models.s3gen.transformer.upsample_encoder as upsample
        import chatterbox.models.t3.llama_configs as llama
        import chatterbox.models.t3.modules.cond_enc as cond_enc
        from s3tokenizer.model_v2 import S3TokenizerV2

        llama.LLAMA_CONFIGS["Llama_520M"].update(T3)
        width = T3["hidden_size"]
        cond_enc.Perceiver = partial(cond_enc.Perceiver, pre_attention_query_size=width, embedding_dim=width, num_attn_heads=4)
        # these two are always as wide as the published ones
        width = ENCODER["output_size"]
        for name, small in [("PreLookaheadLayer", {"channels": width}), ("Upsample1D", {"channels": width, "out_channels": width})]:
            setattr(upsample, name, with_sizes(getattr(upsample, name), small))
        config = S3TokenizerV2.__init__.__defaults__[-1]
        for name, value in TOKENIZER.items():
            setattr(config, name, value)

        def shrunk(name, **small):
            setattr(s3gen, name, with_sizes(getattr(s3gen, name), small))

        shrunk("CAMPPlus", growth_rate=4, init_channels=16)
        shrunk("UpsampleConformerEncoder", **ENCODER)
        shrunk("ConditionalDecoder", **ESTIMATOR)
        shrunk("CausalMaskedDiffWithXvec", input_size=ENCODER["input_size"])
        shrunk("ConvRNNF0Predictor", cond_channels=12)
        shrunk("HiFTGenerator", base_channels=32)

    def build(self):
        import perth
        from chatterbox.models.s3gen import S3Gen
        from chatterbox.models.t3 import T3 as Model
        from chatterbox.models.t3.modules.t3_config import T3Config
        from chatterbox.models.voice_encoder import VoiceEncoder
        from chatterbox.models.voice_encoder.config import VoiceEncConfig
        from perth.perth_net.perth_net_implicit.config import default_hp
        from perth.perth_net.perth_net_implicit.model.perth_net import PerthNet

        small = VoiceEncConfig()
        small.ve_hidden_size = 24
        # with none of the ids after the end of speech, which only the English code drops
        many = T3Config.multilingual()
        many.speech_tokens_dict_size = many.stop_speech_token + 1
        parts = {"ve": VoiceEncoder(small), "s3gen": S3Gen(), "t3_cfg": Model(T3Config.english_only()),
                 "t3_mtl23ls_v2": Model(many),
                 "watermark": PerthNet(default_hp._replace(hidden_size=WATERMARK_HIDDEN))}
        listed = {}
        for name, module in parts.items():
            # the watermark's detector is never run here
            listed[name], _ = drawn(module.encoder if name == "watermark" else module, FIRST_SEEDS[name])
        marker = perth.PerthImplicitWatermarker(run_name=None, perth_net=parts["watermark"])
        with patched(perth, "PerthImplicitWatermarker", lambda: marker):
            return listed, self.speakers(parts)

    @staticmethod
    def speakers(parts):
        import chatterbox.mtl_tts as mtl
        import chatterbox.tts as english
        from chatterbox.models.tokenizers import EnTokenizer, MTLTokenizer

        # each T3 keeps its own embeddings of the prompt in these
        own = lambda: english.Conditionals.load(FIXTURES / "conds.pt")
        return {
            False: english.ChatterboxTTS(parts["t3_cfg"], parts["s3gen"], parts["ve"], EnTokenizer(str(FIXTURES / "tokenizer.json")), "cpu", own()),
            True: mtl.ChatterboxMultilingualTTS(parts["t3_mtl23ls_v2"], parts["s3gen"], parts["ve"],
                                                MTLTokenizer(str(FIXTURES / "grapheme_mtl_merged_expanded_v1.json")), "cpu", own())}


class Speaker:
    def __init__(self, tts, samples):
        self.tts, self.samples = tts, samples
        self.built_in = tts.conds
        self.most = MOST
        self.draws = Draws(DRAWS)

    def said(self, script, seed):
        """What each step gives for `script`: T3's logits and tokens, the mels, and the samples before and after the mark."""
        import chatterbox.models.t3.t3 as t3

        tts, kept = self.tts, {"logits": [], "tokens": [], "mels": None, "samples": None}
        self.draws = Draws(seed)
        penalize, flow = t3.RepetitionPenaltyLogitsProcessor.__call__, tts.s3gen.flow.inference
        infer, mark = type(tts.t3).inference, tts.watermarker.apply_watermark

        def logits(processor, ids, scores):
            kept["logits"].append(scores[0].clone())
            return penalize(processor, ids, scores)

        def likeliest(probs, num_samples):
            kept["tokens"].append(int(probs.argmax()))
            return probs.argmax(-1, keepdim=True)

        def mels(*args, **kwargs):
            out = flow(*args, **kwargs)
            kept["mels"] = out[0][0].clone()
            return out

        def marked(samples, **kwargs):
            kept["samples"] = torch.from_numpy(samples.copy())
            return mark(samples, **kwargs)

        with patched(t3.RepetitionPenaltyLogitsProcessor, "__call__", logits), patched(torch, "multinomial", likeliest), \
                patched(tts.s3gen.flow, "inference", mels), patched(tts.watermarker, "apply_watermark", marked), \
                patched(tts.t3, "inference", lambda **kwargs: infer(tts.t3, **(kwargs | {"max_new_tokens": self.most}))), \
                patched(torch, "randn_like", lambda x, **_: self.draws.signed(x)), \
                patched(torch.distributions.Uniform, "sample", lambda _, sample_shape: torch.pi * self.draws.signed(torch.empty(sample_shape))):
            tts.conds = self.cloned(script.get("exaggeration", 0.5)) if script.get("clip") else self.built_in
            options = {k: script[k] for k in ["exaggeration", "cfg_weight"] if k in script}
            if "Multilingual" in type(tts).__name__:
                options["language_id"] = script.get("language")
            kept["marked"] = tts.generate(script["text"], **options)[0]
        return kept

    def cloned(self, exaggeration=0.5):
        import librosa

        with patched(librosa, "load", lambda *_, **__: (self.samples.copy(), 24000)):
            self.tts.prepare_conditionals("clip.wav", exaggeration=exaggeration)
        return self.tts.conds


def heard(conds):
    t3, gen = conds.t3, conds.gen
    return {"speaker": rounded(t3.speaker_emb.flatten(), 1), "prompt": t3.cond_prompt_speech_tokens.flatten().tolist(),
            "tokens": gen["prompt_token"].flatten().tolist(), "mel": rounded(gen["prompt_feat"].flatten(), STRIDE),
            "xvector": rounded(gen["embedding"].flatten(), 1)}


def listed(script, seed, kept, stride, logits_stride):
    return script | {"seed": seed, "tokens": kept["tokens"], "stride": stride,
                     "logits": [rounded(row, logits_stride) for row in kept["logits"]],
                     "mels": rounded(kept["mels"].flatten(), stride), "samples": rounded(kept["samples"], stride),
                     "marked": rounded(kept["marked"], stride)}


def moved(a, b):
    n = min(a.shape[-1], b.shape[-1])
    return ((a[..., :n] - b[..., :n]).abs().max() / b.abs().max()).item()


def mistakes(speaker, right, long, voice):
    """How far each wrong way moves what it touches in the first utterance, or in the clip's voice."""
    import chatterbox.models.s3gen.f0_predictor as f0
    import chatterbox.models.s3gen.hifigan as hifigan
    import chatterbox.models.s3gen.transformer.subsampling as subsampling
    import torchaudio.compliance.kaldi as kaldi
    import s3tokenizer.model_v2 as s3

    tts, wrong = speaker.tts, {}

    def on(what, part, *contexts, script=SAID[0], right=right):
        for context in contexts:
            context.__enter__()
        try:
            ours = speaker.said(script, DRAWS)
        finally:
            for context in reversed(contexts):
                context.__exit__(None, None, None)
        if part == "logits":
            n = 2
            wrong[what] = max(moved(a, b) for a, b in zip(ours[part][:n], right[part][:n]))
        else:
            wrong[what] = moved(ours[part], right[part])

    t3, gen = tts.t3, tts.s3gen
    on("speech started once", "logits", patched(t3.speech_pos_emb, "get_fixed_embedding", lambda i: t3.speech_pos_emb(torch.tensor([[0] * (i + 2)]))[-1:, None]))
    zeroed = t3.text_pos_emb.forward
    on("the guidance's text without positions", "logits", patched(t3.text_pos_emb, "forward", lambda x: torch.stack([zeroed(x), 0 * zeroed(x)])))
    resampler = t3.cond_enc.perceiver
    on("the voice's tokens attended once", "logits", patched(resampler, "forward", lambda h: resampler.attn(resampler.pre_attention_query, h)))
    plain = torch.zeros_like(t3.tfmr.rotary_emb.inv_freq) + 500000.0 ** (-torch.arange(0, 64, 2) / 64)
    on("RoPE without its scaling", "logits", patched(t3.tfmr.rotary_emb, "inv_freq", plain), script=SAID[1], right=long)

    flow = gen.flow
    look = flow.encoder.pre_lookahead_layer
    on("no look ahead", "mels", patched(look, "forward", lambda x: x))
    on("the flow's times evenly spaced", "mels", patched(flow.decoder, "t_scheduler", "linear"))
    on("no guidance", "mels", patched(flow.decoder, "inference_cfg_rate", 0.0))
    on("the x-vector as it is", "mels", patched(torch.nn.functional, "normalize", lambda x, **_: x))
    on("tokens embedded without their scale", "mels", *[patched(p, "xscale", 1.0) for p in positions(flow.encoder)])
    vocoder = gen.mel2wav
    on("no pitch", "samples", patched(vocoder.f0_predictor, "forward", lambda x: x.new_zeros(1, x.shape[2])))
    on("the phase itself", "samples", patched(hifigan, "torch", Phase()))
    on("a slope of 0.1 at the end", "samples", patched(hifigan.F, "leaky_relu", lambda x, slope=0.1, *_: torch.where(x < 0, slope * x, x)))
    on("speech at once", "samples", patched(gen, "trim_fade", torch.ones_like(gen.trim_fade)))
    on("no watermark", "marked", patched(tts.watermarker, "apply_watermark", lambda samples, **_: samples))

    def on_voice(what, part, context):
        with context:
            ours = heard(speaker.cloned())
        a, b = torch.tensor(ours[part], dtype=torch.float32), torch.tensor(voice[part], dtype=torch.float32)
        wrong[what] = moved(a, b)

    fbank = kaldi.fbank
    on_voice("the speaker's mels by magnitude", "xvector", patched(kaldi, "fbank", lambda *a, **k: fbank(*a, **k, use_power=False)))
    import librosa
    on_voice("a clip's silence heard", "speaker", patched(librosa.effects, "trim", lambda x, **_: (x, None)))
    on_voice("the tokenizer without its memory", "tokens", patched(s3.FSMNMultiHeadAttention, "forward_fsmn", lambda self, x, mask=None: 0 * x.flatten(2)))
    return wrong


def positions(encoder):
    return [encoder.embed.pos_enc, encoder.up_embed.pos_enc]


class Phase:
    """`torch` to the vocoder, without the sine it takes of its phase."""

    def __getattr__(self, name):
        return (lambda x: x if x.dim() == 3 and x.shape[1] == 9 and x.shape[2] % 2 else torch.sin(x)) if name == "sin" else getattr(torch, name)


def published(root, clip_path):
    import soundfile
    from chatterbox.models.s3gen import S3Gen  # noqa: F401
    import chatterbox.mtl_tts as mtl
    import chatterbox.tts as english
    from chatterbox.models.t3 import T3 as Model
    from chatterbox.models.t3.modules.t3_config import T3Config
    from chatterbox.models.tokenizers import MTLTokenizer
    from safetensors.torch import load_file

    samples, rate = soundfile.read(clip_path, dtype="float32")
    speech = english.ChatterboxTTS.from_local(root, "cpu")
    t3 = Model(T3Config.multilingual())
    t3.load_state_dict(load_file(root / "t3_mtl23ls_v2.safetensors"))
    tok = MTLTokenizer(str(root / "grapheme_mtl_merged_expanded_v1.json"))
    many = mtl.ChatterboxMultilingualTTS(t3.eval(), speech.s3gen, speech.ve, tok, "cpu", english.Conditionals.load(root / "conds.pt"))
    wide = polyphase(samples, orig_sr=rate, target_sr=24000)
    speakers = {multilingual: Speaker(tts, wide) for multilingual, tts in [(False, speech), (True, many)]}
    out = {"clip": {"samples": [round(x, 7) for x in samples.tolist()], "rate": rate, "stride": STRIDE} | heard(speakers[False].cloned()), "said": []}
    for i, script in enumerate(PUBLISHED):
        speaker, seed = speakers["language" in script], DRAWS + 100 * i
        speaker.most = 1000
        kept = speaker.said(script, seed)
        mark = speaker.tts.watermarker.get_watermark(kept["marked"].numpy(), 24000, round=False)
        print(script["text"][:40], len(kept["tokens"]), "tokens, up to", kept["samples"].abs().max().item(), "marked", mark)
        out["said"].append(listed(script, seed, kept, PUBLISHED_STRIDE, PUBLISHED_STRIDE))
    (root / "speech.json").write_text(json.dumps(out) + "\n")


def stub(package):
    """The package without its installed metadata, nor what it imports only to name a type or to download."""
    import huggingface_hub

    if not hasattr(huggingface_hub, "cached_download"):
        huggingface_hub.cached_download = huggingface_hub.hf_hub_download
    module = types.ModuleType("chatterbox")
    module.__path__ = [str(package / "src/chatterbox")]
    sys.modules["chatterbox"] = module
    # reads a table for Chinese that it would download
    import chatterbox.models.tokenizers.tokenizer as tokenizers

    tokenizers.ChineseCangjieConverter = lambda _: None
    config = types.ModuleType("omegaconf")
    config.DictConfig = dict
    sys.modules["omegaconf"] = config


def text_goldens(speakers):
    import chatterbox.mtl_tts as mtl
    import chatterbox.tts as english

    one, many = speakers[False].tokenizer, speakers[True].tokenizer
    return {"english": [[text, None, one.encode(english.punc_norm(text))] for text in RULED],
            "multilingual": [[text, tag, many.encode(mtl.punc_norm(text), language_id=tag)] for text, tag in [*((t, None) for t in RULED), *TAGGED]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--also", type=Path, action="append", default=[])
    parser.add_argument("--published", type=Path)
    parser.add_argument("--clip", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(path) for path in args.also]
    stub(args.package)
    import librosa
    import perth.perth_net.perth_net_implicit.perth_watermarker as watermarker

    librosa.resample = polyphase
    watermarker.resample = polyphase
    if args.published:
        return published(args.published, args.clip)

    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "tokenizer.json").write_text(json.dumps(tokenizer([], 704)) + "\n")
    (FIXTURES / "grapheme_mtl_merged_expanded_v1.json").write_text(json.dumps(tokenizer(["fr", "ko", "ru", "de"], 2454)) + "\n")
    speaker = noise(9801, [1, 256], 1.0).abs()
    prompt = ((noise(9802, [1, PROMPT], 1.0) + 1) / 2 * 6561).long()
    tokens = ((noise(9803, [1, VOICE], 1.0) + 1) / 2 * 6561).long()
    conds = {
        "t3": {"speaker_emb": speaker / speaker.norm(), "clap_emb": None, "cond_prompt_speech_tokens": prompt, "cond_prompt_speech_emb": None,
               "emotion_adv": 0.5 * torch.ones(1, 1, 1)},
        # transposed, as the published one is
        "gen": {"prompt_token": tokens, "prompt_token_len": torch.tensor([VOICE]), "prompt_feat": noise(9804, [1, 80, 2 * VOICE], 2.0).transpose(1, 2),
                "prompt_feat_len": None, "embedding": noise(9805, [1, 192], 2.0)}}
    torch.save(conds, FIXTURES / "conds.pt")
    weights, speakers = Stand().build()
    mark = speakers[False].watermarker.perth_net.state_dict()
    torch.save({"model": {k: v for k, v in mark.items() if k.startswith("encoder.")}, "step": 1}, FIXTURES / WATERMARK)
    golden = {"weights": {k: v for k, v in weights.items() if k != "watermark"}, "text": text_goldens(speakers), "clip": CLIP | {"stride": STRIDE}, "said": []}
    samples = clip(CLIP["segments"], CLIP["seed"]).numpy()
    speakers = {multilingual: Speaker(tts, samples) for multilingual, tts in speakers.items()}
    voice = heard(speakers[False].cloned())
    golden["clip"] |= voice
    print("the clip:", {k: (len(v), v[:6]) for k, v in voice.items()})
    kepts = []
    for i, script in enumerate(SAID):
        seed = DRAWS + 100 * i
        kepts.append(speakers["language" in script].said(script, seed))
        kept = kepts[-1]
        margins = [(top[0] - top[1]).item() for top in (row.topk(2).values for row in kept["logits"])]
        print(script["text"], kept["tokens"], "margin", min(margins), "mels", kept["mels"].abs().max().item(), "samples",
              kept["samples"].abs().max().item(), kept["samples"].abs().mean().item(), "marked by", (kept["marked"] - kept["samples"]).abs().max().item())
        golden["said"].append(listed(script, seed, kept, STRIDE, KEPT_LOGITS))
    golden["wrong"] = mistakes(speakers[False], kepts[0], kepts[1], voice)
    print({k: round(v, 3) for k, v in golden["wrong"].items()})
    (FIXTURES / "golden.json").write_text(json.dumps(golden) + "\n")
    sys.exit("\n".join(f"{name} moves only {by:.3g}" for name, by in golden["wrong"].items() if by < VISIBLE))


if __name__ == "__main__":
    main()
