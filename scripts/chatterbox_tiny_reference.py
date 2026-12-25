#!/usr/bin/env python3
"""Regenerates tests/fixtures/chatterbox_tiny, chatterbox_turbo_tiny and chatterbox_flash_tiny, what tiny Chatterbox
checkpoints with drawn weights say.

Resemble AI's `chatterbox` package builds its models shrunk, in the published layout, with weights drawn from
`speech_reference.noise`: the voice encoder, S3Gen with its tokenizer and speaker encoder, an English and a multilingual
T3, and Perth's watermark. The fixture keeps their names, shapes and scales, two small tokenizers, a built-in voice, and
goldens of each part (text ids, a clip's voice, T3's logits and greedy tokens, mels, samples, the watermark) and of the
whole, with every random draw replaced by the same noise and every resampler by scipy's polyphase one. It fails when a
mistake from `mistakes` would be too small to see. Turbo's fixture has its own T3 and tokenizer, and adds what its S3Gen
has more; Flash's has its own T3 and what its text cleaner makes of each number, unit and sign; the rest is the others'.

With `--published DIR` it speaks as the real checkpoint in `DIR` instead (the first Chatterbox, Turbo, Nano or Flash,
by its files), a voice cloned from `--clip`, and writes `DIR/speech.json` for the `speech_published` tests.

The authors read Japanese through `pykakasi` 2.3.0, which must be installed, and Chinese through `Cangjie5_TC.json`: the
fixture keeps the lines of `--cangjie`, the published table, that its sentences need. Chinese is read without `pkuseg`,
which their code skips where it is not installed. Their code takes the marks of kana apart before `pykakasi` sees them, and
it then misreads words whose kana have them, so it is given the sentences of `COMPOSED` composed.

`--package` is a checkout of github.com/resemble-ai/chatterbox, and `--also` one of each other package it imports that
is not installed (Perth, S3Tokenizer, conformer, diffusers 0.29, pyloudnorm, and
Flash's own `chatterbox_flash`). Read them first: they run as you.

usage: chatterbox_tiny_reference.py --package DIR [--also DIR]... (--cangjie FILE | --published DIR --clip WAV)
"""

import argparse
import json
import sys
import types
import unicodedata
from functools import partial
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import scipy.signal
import torch

from speech_reference import Draws, clip, fan_in_scale, noise, patched, rounded

FIXTURES = Path(__file__).resolve().parent.parent / "crates/inference/tests/fixtures/chatterbox_tiny"
TURBO_FIXTURES = FIXTURES.parent / "chatterbox_turbo_tiny"
FLASH_FIXTURES = FIXTURES.parent / "chatterbox_flash_tiny"
WATERMARK = "perth_net_250000.pth.tar"
STRIDE = 97
PUBLISHED_STRIDE = 997
# every so many logits
KEPT_LOGITS = 211
DRAWS = 9000
FIRST_SEEDS = {"ve": 1, "s3gen": 100, "t3_cfg": 3000, "t3_mtl23ls_v2": 3500, "watermark": 4000, "t3_turbo_v1": 4200, "s3gen_meanflow": 4400, "t3_flash": 4600}
MOST = 12
# the least a mistake may move the largest value, as a part of it
VISIBLE = 0.05
T3 = {"hidden_size": 128, "intermediate_size": 96, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2}
GPT = {"n_embd": 128, "hidden_size": 128, "n_head": 2, "n_layer": 2}
TOKENIZER = {"n_audio_state": 128, "n_audio_head": 2, "n_audio_layer": 2}
ENCODER = {"input_size": 32, "output_size": 32, "attention_heads": 2, "linear_units": 48, "num_blocks": 1}
ESTIMATOR = {"channels": [64], "n_blocks": 1, "num_mid_blocks": 2, "num_heads": 2}
WATERMARK_HIDDEN = 4
# tokens of the built-in voice, and of T3's prompt of it
VOICE, PROMPT = 5, 9
# a voice to clone: `[samples, scale]` of noise at 24 kHz, its ends quiet enough to be cut
CLIP = {"rate": 24000, "seed": 9900, "segments": [[7000, 0.0005], [30000, 0.3], [20000, 0.1], [9000, 0.4], [6100, 0.0004]]}
# long enough for each cut Turbo makes, and louder at its start
TURBO_CLIP = {"rate": 24000, "seed": 9950, "segments": [[7000, 0.0005], [90000, 0.3], [24000, 0.0002], [280000, 0.08], [6100, 0.0004]]}
LETTERS = [*".,!?'\"-", *"abcdefghijklmnopqrstuvwxyz", *"ABCDEFGHIJKLMNOPQRSTUVWXYZ", *"0123456789"]
MARKS = [*"\u0301\u0308\u0303\u0327", *"\u00df\u0438\u0434\u0442\u043f\u0440\u0432\u0435", *"\u1112\u1161\u11ab\u1100\u116e\u11a8\u110b\u1165"]
MERGES = ["t h", "i n", "th e", "n d", "o n"]
RULED = ["the tide turns", "", "   ", "Boats -- and  tide\n turn...  ", "\u201cWhy?\u201d said \u2018no one\u2019 \u2013 at noon; or \u2014 later:",
         "noon - 4 , p.m. \u2026", "\u00dfoats!", "It costs $3.50 [SPACE] [laughter]", "wait-", "boats\u3002", "\u00c9t\u00e9 \u00e0 No\u00ebl?"]
TAGGED = [["\u00c9t\u00e9 \u00e0 No\u00ebl", "fr"], ["\ud55c\uad6d\uc5b4 ", "ko"], ["\u041f\u0440\u0438\u0432\u0435\u0442, \u0434\u0435\u0442\u0438!", "ru"], ["The tide", None], ["Boote \u00fcber", "de"]]
CANGJIE = "Cangjie5_TC.json"
CHINESE = ["\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u4e00\u8d77\u53bb\u516c\u56ed\u6563\u6b65\u5427\u3002",
         "\u8fd9\u5bb6\u9910\u5385\u7684\u83dc\u53c8\u4fbf\u5b9c\u53c8\u597d\u5403\uff0c\u6211\u7ecf\u5e38\u548c\u670b\u53cb\u6765\u3002",
         "\u706b\u8f66\u5c06\u4e8e\u4e0b\u5348\u4e09\u70b9\u4e8c\u5341\u5206\u4ece\u4e0a\u6d77\u51fa\u53d1\u3002",
         "\u7814\u7a76\u4eba\u5458\u53d1\u73b0\uff0c\u6bcf\u5929\u8d70\u8def\u53ef\u4ee5\u6539\u5584\u7761\u7720\u8d28\u91cf\u3002",
         "\u5357\u4eac\u5e02\u957f\u6c5f\u5927\u6865\u662f\u4e00\u5ea7\u5f88\u6709\u540d\u7684\u6865\u3002",
         "\u4e52\u4e53\u7403\u62cd\u5356\u5b8c\u4e86\uff0c\u4f60\u660e\u5929\u518d\u6765\u770b\u770b\u5427\u3002",
         "\u5b69\u5b50\u4eec\u5728\u9662\u5b50\u91cc\u8ffd\u7740\u5c0f\u72d7\u8dd1\u6765\u8dd1\u53bb\u3002",
         "\u9019\u672c\u66f8\u662f\u6211\u5f9e\u5716\u66f8\u9928\u501f\u4f86\u7684\uff0c\u4e0b\u661f\u671f\u8981\u9084\u3002",
         "\u6211\u4f4f\u5728\u4e09\u697c\uff0c\u7535\u8bdd\u662f12345\uff0c\u4f60\u5230\u4e86\u7ed9\u6211\u6253\u7535\u8bdd\u3002",
         "\u5934\u53d1\u4e71\u4e86\uff0c\u8fdb\u6765\u4e00\u70b9\u3002",
         "\U00029c65\u5b57\u5f88\u5c11\u89c1\u2026\u2026 \u5bf9\u5417\uff1f",
         "\u300c\u4f60\u597d\u300d\uff1a\u4ed6\u8aaa OK, 100% \uff1b\u3072\u3089\u304c\u306a \ud55c \u3007"]
JAPANESE = ["\u3053\u306e\u9053\u3092\u307e\u3063\u3059\u3050\u884c\u304f\u3068\u3001\u53f3\u5074\u306b\u90f5\u4fbf\u5c40\u304c\u3042\u308a\u307e\u3059\u3002",
         "\u5b66\u6821\u3078\u82b1\u3092\u6301\u3063\u3066\u884c\u304f\u3002",
         "\u6bcd\u306f\u7bb1\u306b\u53e4\u3044\u672c\u3092\u5165\u308c\u305f\u3002",
         "\u4eba\u3005\u306f\u5e73\u548c\u306a\u4e16\u754c\u3092\u671b\u3080\u3002",
         "\u308a\u3093\u3054\u30923\u500b\u3068\u307f\u304b\u3093\u309210\u500b\u8cb7\u3044\u307e\u3057\u305f\u3002",
         "2024\u5e743\u67085\u65e5\u3001\u90e8\u5c4b\u306f3\u968e\u3067\u3059\u3002",
         "\u30b3\u30fc\u30d2\u30fc\u3092\u98f2\u307f\u306a\u304c\u3089\u30d1\u30bd\u30b3\u30f3\u3067\u50cd\u304f\u3002",
         "\u300c\u306f\u3044\u3001\u5206\u304b\u308a\u307e\u3057\u305f\u300d\u3068\u6bcd\u306f\u7b54\u3048\u305f\u3002",
         "\u672c\u5f53\u306b?\u4fe1\u3058\u3089\u308c\u306a\u3044!",
         "\u56fd\u969b\u914d\u9001\u306e\u8fd4\u4e8b\u3092\u5f85\u3064\u3002",
         "\uff21\uff22\uff23\u4f1a\u793e\u306e\u30c6\u30ec\u30d3\u756a\u7d44\u3092\u898b\u308b\u3002",
         "\u7956\u6bcd\u304c\u7de8\u3093\u3060\u624b\u888b\u306f\u6696\u304b\u3044\u3002",
         "\u6642\u3005\u3001\u9060\u304f\u306e\u5c71\u3005\u304c\u898b\u3048\u308b\u3002",
         "\u5f7c\u5973\u306f\u4e00\u751f\u61f8\u547d\u306b\u50cd\u3044\u305f\u3002",
         "\u304a\u8336\u3092\u4e00\u676f\u304f\u3060\u3055\u3044\u3002",
         "\u5909\u5316\u3092\u6050\u308c\u305a\u306b\u6311\u6226\u3057\u3088\u3046\u3002",
         "\u6771\u4eac\u304b\u3089\u5927\u962a\u307e\u3067\u65b0\u5e79\u7dda\u3067\u884c\u304f\u3002",
         "\u3072\u3089\u304c\u306a\u3068\u30ab\u30bf\u30ab\u30ca\u3060\u3051\u3067\u3059\u3002",
         "\u4e09\u672c\u306e\u925b\u7b46\u3068\u4e8c\u679a\u306e\u7d19\u3002"]
COMPOSED = ["\u65b0\u3057\u3044\u4ed5\u4e8b\u3092\u5b66\u3073\u306a\u304c\u3089\u3001\u6bce\u65e5\u3092\u904e\u3054\u3059\u3002",
         "\u9ce5\u304c\u7a7a\u3092\u98db\u3073\u3001\u9b5a\u304c\u5ddd\u3092\u6cf3\u3050\u3002",
         "\u5f1f\u306f\u6025\u3044\u3067\u8377\u7269\u3092\u904b\u3073\u3001\u99c5\u3078\u8d70\u3063\u305f\u3002"]
# our engine reads digits out before the text is tidied, which the authors' code leaves to the model
READ_OUT = {"12345": "\u4e00\u4e8c\u4e09\u56db\u4e94", "100% ": "\u767e\u5206\u4e4b\u4e00\u767e ", "2024\u5e743\u67085\u65e5": "\u306b\u305b\u3093\u306b\u3058\u3085\u3046\u3088\u306d\u3093\u3055\u3093\u304c\u3064\u3044\u3064\u304b", "10\u500b": "\u3058\u3085\u3063\u3053", "3\u500b": "\u3055\u3093\u3053", "3\u968e": "\u3055\u3093\u304c\u3044"}
# what of Japanese is left once it is read and taken apart
KANA = sorted({part for c in range(0x3041, 0x30ff) if c not in range(0x3097, 0x309d) for part in unicodedata.normalize("NFKD", chr(c)) if part != " "} | set("\u3001\u3002\u3005\u3006\u3007\u300c\u300d"))
SAID = [{"text": "The tide turns at noon."}, {"text": "Boats, and the tide. " * 30, "clip": True, "exaggeration": 0.8, "cfg_weight": 0.3},
        {"text": "Boote am Mittag.", "language": "de"}, {"text": "La mar\u00e9e", "language": "fr", "clip": True}]
TURBO_MERGES = ["\u0120 t", "h e", "i n", "\u0120t he", "o n", "t u"]
TAGS = ["[angry]", "[clear throat]", "[laugh]"]
TURBO_RULED = [*RULED[:3], "Boats -- and  tide\n turn...  ", *RULED[4:7], "Well [laugh] I never[clear throat], [LAUGH] said the tide's end [sob]", "it isn't  42 ", *RULED[8:]]
TURBO_SAID = [{"text": "The tide turns at noon. [laugh]"}, {"text": "Boats, and the tide. " * 12, "clip": True}]
# two whole blocks and one cut short
FLASH_MOST = 40
FLASH_SAID = [{"text": "The tide turns at noon.", "clip": True}, {"text": "Boats, and the tide. " * 30, "clip": True, "exaggeration": 0.8, "cfg_weight": 0.0}]
SPELLED = ["", "  Two\u00a0 spaces\n\nand a line ", "Mr. Low and Mrs. Hay met Dr. Who on St. Ives Ave.", "e.g. this, i.e. that, etc. vs. AI, a CEO and TTS",
           "Mon, Jan 3rd - Sept. 5th", "5 > 3 and 2 < 4; a well-known 19-year boat - or a pier-2 one", "3-4 boats \u2013 or \u2014 none", "At 3:05pm, 12:30 p.m., 5 PM or 17:45",
           "noon is 12:00 and 1:00 comes next, 10.30am too", "Call 555-123-4567 or (555) 123-4567. Now", "+1 555 123 4567, 12345678, 555-1234!", "from 1999-2005, not 1888-1999",
           "in 1999, since 1905, after 2008, until 2024.", "years 1100 and 2000", "$3.50, $1, $1.01, $0.00 and $1,250,000", "$2.5M, \u00a33 billion, ($7T) and $1.5 million.",
           "\u20ac4.20. \u00a31 \u00a5300, and (\u00a35)", "5% of 99.9%, or 1%!", "10kg, 1kg, 2.5km. 3ml 7in 5ft 6l 4m? 3yds 10s 1sec 20secs 8g 9mm 2cm", "#1 and #3.5, number 2.5",
           "3.14159, 0.05, 10.0 and 1.2.3", "1st 2nd 3rd 4th 5th 8th 9th 12th 21st 30th 112th", "0 007 13 42 100 1000 1100 1900 2500 3000 3100 12345 1,000,001 1234567890123", "a1b22 x2.5y 50/50 24/7 (3) [4] 5; 6:",
           "1000000000000000000000 boats", "\u00bd a \ufb01sh, \u00b2 and \u00c9t\u00e9", "It\u2019s \u201cthe\u201d boat\u2026 isn't it?"]
FLASH_RULED = ["the tide turns", "", "Boats at 17:45 [SPACE] - or 4", "No, \u00dfoats!"]
PUBLISHED = [
    {"text": "The tide turns at noon."},
    {"text": "Platform 4, 17:45 - is this seat taken? It costs $3.50; or 20% less, after 9 p.m...", "clip": True},
    {"text": "The harbor woke slowly. Three boats left before dawn, and only two of them came back before the storm did. "
             "The third was found a week later, a mile up the coast, with its sail neatly folded and nobody aboard."},
    {"text": "Trois bateaux ont laiss\u00e9 le port avant l'aube ; deux seulement sont revenus avant la temp\u00eate.", "language": "fr"},
    {"text": "\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u4e00\u8d77\u53bb\u516c\u56ed\u6563\u6b65\u5427\u3002", "language": "zh"},
    {"text": "\u56fd\u969b\u914d\u9001\u306e\u8fd4\u4e8b\u3092\u5f85\u3064\u3002\u6bcd\u306f\u7bb1\u306b\u53e4\u3044\u672c\u3092\u5165\u308c\u305f\u3002", "language": "ja"},
    {"text": "\uc138 \ucc99\uc758 \ubc30\uac00 \uc0c8\ubcbd\uc5d0 \ud56d\uad6c\ub97c \ub5a0\ub0ac\ub2e4.", "language": "ko", "clip": True},
]
PUBLISHED_TURBO = [*PUBLISHED[:3], {"text": "Oh, that's hilarious! [chuckle] Um anyway, the boats are back [sigh] and nobody told me.", "clip": True}]


def polyphase(y, *, orig_sr, target_sr, **_):
    if orig_sr == target_sr:
        return y
    common = np.gcd(orig_sr, target_sr)
    return scipy.signal.resample_poly(y, target_sr // common, orig_sr // common).astype(np.float32)


def tokenizer(tags, vocab_size, more=()):
    special = ["[STOP]", "[UNK]", "[SPACE]"]
    last = ["[START]", "[laughter]", *(f"[{tag}]" for tag in tags)]
    letters = LETTERS + (MARKS if tags else [])
    vocab = {token: i for i, token in enumerate(special + letters + [m.replace(" ", "") for m in MERGES] + list(more))}
    assert len(vocab) < 255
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
    if name == "speech_head.bias":
        return 2.0
    if len(shape) == 1:
        return 1.5 if name.endswith("weight") else 0.1
    if any(part in name for part in ["_emb.", "input_embedding", "pre_attention_query", "wpe"]):
        return 1.0
    if "speech_head" in name:
        return fan_in_scale(shape, 6.0)
    return fan_in_scale(shape, 1.8)


# a variance, or a weight norm's magnitude, is no signed draw
def positive(name):
    return name.endswith(("running_var", "original0"))


def drawn(module, first_seed, only=""):
    """Loads `module` with drawn weights and lists them; `only` names those with it in their names."""
    listed, tensors = [], {}
    for name, value in module.state_dict().items():
        # the tokenizer computes these, and the published file leaves them out
        if only not in name or name in ("tokenizer._mel_filters", "tokenizer.window") or not value.is_floating_point():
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
        llama.LLAMA_CONFIGS["GPT2_medium"].update(GPT)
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
            turbo = self.turbo(parts)
            return listed, self.speakers(parts), turbo, self.flash(parts, turbo[1].s3gen)

    @staticmethod
    def turbo(parts):
        """Turbo's weights beyond the first Chatterbox's, and Turbo over both."""
        import chatterbox.tts_turbo as turbo
        from chatterbox.models.s3gen import S3Gen
        from chatterbox.models.t3 import T3 as Model
        from chatterbox.models.t3.modules.t3_config import T3Config

        tokenizer = turbo.AutoTokenizer.from_pretrained(TURBO_FIXTURES)
        hp = T3Config(text_tokens_dict_size=len(tokenizer))
        hp.llama_config_name = "GPT2_medium"
        hp.speech_tokens_dict_size = 6563
        hp.input_pos_emb = None
        hp.speech_cond_prompt_len = 375
        hp.use_perceiver_resampler = False
        hp.emotion_adv = False
        listed = {}
        listed["t3_turbo_v1"], t3 = drawn(Model(hp), FIRST_SEEDS["t3_turbo_v1"])
        del t3.tfmr.wte
        gen = S3Gen(meanflow=True)
        gen.load_state_dict(parts["s3gen"].state_dict(), strict=False)
        listed["s3gen_meanflow"], _ = drawn(gen, FIRST_SEEDS["s3gen_meanflow"], only="time_embed_mixer")
        return listed, turbo.ChatterboxTurboTTS(t3, gen.eval(), parts["ve"], tokenizer, "cpu", turbo.Conditionals.load(FIXTURES / "conds.pt"))

    @staticmethod
    def flash(parts, s3gen):
        import chatterbox_flash.tts as flash
        from chatterbox.models.t3.modules.t3_config import T3Config
        from chatterbox.models.tokenizers import EnTokenizer

        listed, t3 = drawn(flash.ChatterboxFlashT3(T3Config.english_only()), FIRST_SEEDS["t3_flash"])
        return {"t3_flash": listed}, flash.ChatterboxFlashTTS(t3, s3gen, parts["ve"], EnTokenizer(str(FIXTURES / "tokenizer.json")), "cpu")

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
        turbo = "Turbo" in type(tts).__name__
        name, most = ("inference_turbo", {"max_gen_len": self.most - 1}) if turbo else ("inference", {"max_new_tokens": self.most})
        penalize, flow = t3.RepetitionPenaltyLogitsProcessor.__call__, tts.s3gen.flow.inference
        infer, mark = getattr(type(tts.t3), name), tts.watermarker.apply_watermark

        def logits(processor, ids, scores):
            # Turbo filters its logits before this
            if not turbo:
                kept["logits"].append(scores[0].clone())
            return penalize(processor, ids, scores)

        def read(_, __, out):
            if turbo:
                kept["logits"].append(out[0, -1].clone())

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
                patched(tts.t3, name, lambda **kwargs: infer(tts.t3, **(kwargs | most))), \
                patched(torch, "randn", lambda *shape, **_: self.draws.signed(torch.empty(shape))), \
                patched(torch, "randn_like", lambda x, **_: self.draws.signed(x)), \
                patched(torch.distributions.Uniform, "sample", lambda _, sample_shape: torch.pi * self.draws.signed(torch.empty(sample_shape))):
            tts.conds = self.cloned(script.get("exaggeration", 0.5)) if script.get("clip") else self.built_in
            options = {k: script[k] for k in ["exaggeration", "cfg_weight"] if k in script}
            if "Multilingual" in type(tts).__name__:
                options["language_id"] = script.get("language")
            if turbo:
                # which would scale the logits before the choice of the likeliest
                options["temperature"] = 0.0
            hook = tts.t3.speech_head.register_forward_hook(read)
            kept["marked"] = tts.generate(script["text"], **options)[0]
            hook.remove()
        return kept

    def cloned(self, exaggeration=0.5):
        import librosa

        with patched(librosa, "load", lambda *_, **__: (self.samples.copy(), 24000)):
            self.tts.prepare_conditionals("clip.wav", exaggeration=exaggeration)
        return self.tts.conds


class FlashSpeaker(Speaker):
    """Flash's package only says: the mark is the others'."""

    def __init__(self, tts, samples, marker):
        super().__init__(tts, samples)
        self.marker = marker
        self.most = FLASH_MOST

    def said(self, script, seed):
        """As `Speaker.said`, where the logits are of each block's first two steps, `reads` telling what they were of."""
        import chatterbox_flash.model as model

        tts, kept = self.tts, {"logits": [], "reads": []}
        self.draws = Draws(seed)
        flow, generate, guide, embed = tts.s3gen.flow.inference, tts.t3.generate, model.apply_zero_text_cfg_from_logits, tts.t3._embed_speech_tokens
        read, softmax = [], model.F.softmax

        def tokens(**kwargs):
            out = generate(**(kwargs | {"position_temperature": 0.0}))
            kept["tokens"] = out[0].tolist()
            return out

        def embedded(ids):
            read.append(ids[0].tolist())
            return embed(ids)

        def step(logits):
            if read[-1] == [tts.t3.mask_token_id] * len(read[-1]):
                kept["reads"].append({"seen": [], "said": None})
            if len(kept["reads"][-1]["seen"]) < 2:
                kept["reads"][-1]["seen"].append(read[-1])
                kept["logits"].extend(logits[0].clone())

        def guided(said, unsaid, scale):
            out = guide(said, unsaid, scale)
            step(out)
            return out

        def unguided(logits, dim):
            # without guidance a step's logits are first seen here
            if script.get("cfg_weight") == 0.0 and logits.dim() == 2:
                step(torch.log_softmax(logits[None], -1))
            return softmax(logits, dim=dim)

        def mels(*args, **kwargs):
            out = flow(*args, **kwargs)
            kept["mels"] = out[0][0].clone()
            return out

        functional = types.SimpleNamespace(**vars(model.F))
        functional.softmax = unguided
        with patched(tts.t3, "generate", tokens), patched(model, "apply_zero_text_cfg_from_logits", guided), patched(tts.t3, "_embed_speech_tokens", embedded), \
                patched(model, "F", functional), patched(tts.s3gen.flow, "inference", mels), \
                patched(torch, "randn", lambda *shape, **_: self.draws.signed(torch.empty(shape))), \
                patched(torch, "randn_like", lambda x, **_: self.draws.signed(x)), \
                patched(torch.distributions.Uniform, "sample", lambda _, sample_shape: torch.pi * self.draws.signed(torch.empty(sample_shape))):
            self.cloned(script.get("exaggeration", 0.5))
            tts.t3._uncond_block_prior_cache = {}
            kept["samples"] = tts.generate(script["text"], temperature=0.0, cfg_scale=script.get("cfg_weight", 1.0), max_speech_tokens=self.most, backend="torch")
        kept["marked"] = torch.from_numpy(self.marker.apply_watermark(kept["samples"].numpy(), sample_rate=24000).copy())
        for i, part in enumerate(kept["reads"]):
            part["said"] = kept["tokens"][16 * i : 16 * (i + 1)]
        return kept


def heard(conds):
    t3, gen = conds.t3, conds.gen
    return {"speaker": rounded(t3.speaker_emb.flatten(), 1), "prompt": t3.cond_prompt_speech_tokens.flatten().tolist(),
            "tokens": gen["prompt_token"].flatten().tolist(), "mel": rounded(gen["prompt_feat"].flatten(), STRIDE),
            "xvector": rounded(gen["embedding"].flatten(), 1)}


def listed(script, seed, kept, stride, logits_stride):
    reads = {"reads": kept["reads"]} if "reads" in kept else {}
    return script | reads | {"seed": seed, "tokens": kept["tokens"], "stride": stride,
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


def turbo_mistakes(speaker, right, voice):
    """As `mistakes`, for what only Turbo does."""
    tts, wrong = speaker.tts, {}

    def on(what, part, context):
        with context:
            ours = speaker.said(TURBO_SAID[0], DRAWS)
        wrong[what] = max(moved(a, b) for a, b in zip(ours[part], right[part])) if part == "logits" else moved(ours[part], right[part])

    t3, flow = tts.t3, tts.s3gen.flow
    mixer = flow.decoder.estimator.time_embed_mixer
    on("no positions", "logits", patched(t3.tfmr.wpe, "forward", lambda ids: torch.zeros(*ids.shape, GPT["n_embd"])))
    on("the head without its bias", "logits", patched(t3.speech_head, "forward", lambda x: x @ t3.speech_head.weight.T))
    on("the end of a step ignored", "mels", patched(mixer, "forward", lambda x: x[:, : x.shape[1] // 2]))
    on("a step's ends swapped", "mels", patched(mixer, "forward", lambda x, mix=mixer.forward: mix(x.roll(x.shape[1] // 2, 1))))
    euler = flow.decoder.basic_euler
    on("times on a cosine", "mels", patched(flow.decoder, "basic_euler", lambda x, t_span, **k: euler(x, t_span=1 - torch.cos(t_span * torch.pi / 2), **k)))
    on("one step", "mels", patched(flow.decoder, "basic_euler", lambda x, t_span, **k: euler(x, t_span=t_span[[0, -1]], **k)))
    with patched(tts, "norm_loudness", lambda wav, _: wav):
        ours = heard(speaker.cloned())
    for part in ["speaker", "mel"]:
        wrong[f"the clip as loud as it is, in its {part}"] = moved(torch.tensor(ours[part]), torch.tensor(voice[part]))
    return wrong


def flash_mistakes(speaker, right):
    """As `mistakes`, for how Flash says a text."""
    import chatterbox_flash.model as model
    from chatterbox_flash.engines import TorchSDPAEngine as Engine

    tts, wrong = speaker.tts, {}

    def on(what, part, context):
        with context:
            ours = speaker.said(FLASH_SAID[0], DRAWS)
        if part == "logits":
            # of the first step, before the tokens part
            wrong[what] = max(moved(a, b) for a, b in zip(ours[part][:16], right[part][:16]))
        else:
            n = min(len(ours[part]), len(right[part]))
            wrong[what] = sum(a != b for a, b in zip(ours[part], right[part])) / n

    t3 = tts.t3
    forward, attend = Engine.block_forward, t3.tfmr.forward
    causal = lambda **k: attend(**(k | {"attention_mask": None}))
    on("a block read in order", "logits", patched(t3.tfmr, "forward", causal))
    on("the voice kept without the text", "logits", patched(model, "_cond_emb_zero_all", lambda x: x))
    on("the text's positions kept without it", "logits", patched(model, "_zero_text_content_keep_pad", lambda x, ids, _: t3.text_pos_emb(ids).expand_as(x)))
    on("a block's positions counted on", "logits", patched(t3.speech_pos_emb, "forward", lambda x: t3.speech_pos_emb.emb(torch.arange(1, 1 + x.shape[1]))))
    on("a token told of its own state", "logits", patched(Engine, "block_forward", lambda *a: forward(*a).roll(-1, 1)))
    on("the likeliest first", "tokens", patched(model, "compute_pmi", lambda p, ids, marginal_prior: torch.log(p.gather(1, ids[:, None])[:, 0].clamp_min(1e-8))))
    on("each step as many", "tokens", patched(model, "_omnivoice_unmask_schedule", lambda n_total_mask, num_steps, t_shift: [n_total_mask // num_steps + (i < n_total_mask % num_steps) for i in range(num_steps)]))
    return wrong


def positions(encoder):
    return [encoder.embed.pos_enc, encoder.up_embed.pos_enc]


class Phase:
    """`torch` to the vocoder, without the sine it takes of its phase."""

    def __getattr__(self, name):
        return (lambda x: x if x.dim() == 3 and x.shape[1] == 9 and x.shape[2] % 2 else torch.sin(x)) if name == "sin" else getattr(torch, name)


def published_turbo(root, clip_path):
    import chatterbox.tts_turbo as turbo
    import soundfile

    samples, rate = soundfile.read(clip_path, dtype="float32")
    tts = turbo.ChatterboxTurboTTS.from_local(root, "cpu", nano=(root / "t3_nano_v1.safetensors").exists())
    speaker = Speaker(tts, polyphase(samples, orig_sr=rate, target_sr=24000))
    write_published(root, samples, rate, speaker, [(script, speaker) for script in PUBLISHED_TURBO])


def published_flash(root, clip_path):
    import chatterbox_flash.tts as flash
    import perth
    import soundfile

    samples, rate = soundfile.read(clip_path, dtype="float32")
    tts = flash.ChatterboxFlashTTS.from_local(root, "cpu", dtype=torch.float32)
    speaker = FlashSpeaker(tts, polyphase(samples, orig_sr=rate, target_sr=24000), perth.PerthImplicitWatermarker())
    write_published(root, samples, rate, speaker, [(script | {"clip": True}, speaker) for script in PUBLISHED[:3]])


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
    write_published(root, samples, rate, speakers[False], [(script, speakers["language" in script]) for script in PUBLISHED])


def write_published(root, samples, rate, hearer, scripts):
    out = {"clip": {"samples": [round(x, 7) for x in samples.tolist()], "rate": rate, "stride": STRIDE} | heard(hearer.cloned()), "said": []}
    for i, (script, speaker) in enumerate(scripts):
        seed = DRAWS + 100 * i
        speaker.most = 1000
        kept = speaker.said(script, seed)
        marker = getattr(speaker, "marker", None) or speaker.tts.watermarker
        mark = marker.get_watermark(kept["marked"].numpy(), 24000, round=False)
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
    # reads a table for Chinese that it would download, and a model that splits it into words
    import chatterbox.models.tokenizers.tokenizer as tokenizers

    tokenizers.hf_hub_download = lambda filename, cache_dir, **_: Path(cache_dir) / filename
    tokenizers.ChineseCangjieConverter._init_segmenter = lambda _: None
    # all that pyloudnorm wants of the `future` package
    utils = types.ModuleType("future.utils")
    utils.iteritems = dict.items
    sys.modules |= {"future": types.ModuleType("future"), "future.utils": utils}
    config = types.ModuleType("omegaconf")
    config.DictConfig = dict
    sys.modules["omegaconf"] = config


def read_out(text, tag):
    for digits, words in READ_OUT.items() if tag in ("zh", "ja") else ():
        text = text.replace(digits, words)
    return text


def text_goldens(speakers):
    import chatterbox.mtl_tts as mtl
    import chatterbox.tts as english

    import pykakasi  # noqa: F401  the authors' code goes on without it
    from chatterbox.models.tokenizers import tokenizer as tokenizers

    one, many = speakers[False].tokenizer, speakers[True].tokenizer
    read = tokenizers.hiragana_normalize
    with patched(tokenizers, "hiragana_normalize", lambda text: read(unicodedata.normalize("NFC", text))):
        composed = [[text, "ja", many.encode(mtl.punc_norm(text), language_id="ja")] for text in COMPOSED]
    tagged = [*((t, None) for t in RULED), *TAGGED, *((t, "zh") for t in CHINESE), *((t, "ja") for t in JAPANESE)]
    return {"english": [[text, None, one.encode(english.punc_norm(text))] for text in RULED],
            "multilingual": [[text, tag, many.encode(mtl.punc_norm(read_out(text, tag)), language_id=tag)] for text, tag in tagged] + composed}


def cangjie(published):
    """The lines of the published table for the characters of `CHINESE`, and for those numbered before them."""
    lines = json.loads(published.read_text())
    wanted = set("".join(read_out(text, "zh") for text in CHINESE))
    code = lambda line: line.split("\t")[1]
    last = {code(line): i for i, line in enumerate(lines) if line.split("\t")[0] in wanted}
    return [line for i, line in enumerate(lines) if i <= last.get(code(line), -1)]


def turbo_tokenizer():
    from tokenizers.pre_tokenizers import ByteLevel

    vocab = {token: i for i, token in enumerate([*sorted(ByteLevel.alphabet()), *(m.replace(" ", "") for m in TURBO_MERGES), "<|endoftext|>"])}
    last = "<|endoftext|>"
    added = {vocab[last] + i: {"content": token, "lstrip": False, "normalized": True, "rstrip": False, "single_word": False, "special": token == last}
             for i, token in enumerate([last, *TAGS])}
    config = {"add_bos_token": False, "add_prefix_space": False, "added_tokens_decoder": added, "bos_token": last, "eos_token": last, "pad_token": last,
              "unk_token": last, "clean_up_tokenization_spaces": False, "errors": "replace", "model_max_length": 1024, "tokenizer_class": "GPT2Tokenizer"}
    TURBO_FIXTURES.mkdir(parents=True, exist_ok=True)
    (TURBO_FIXTURES / "vocab.json").write_text(json.dumps(vocab) + "\n")
    (TURBO_FIXTURES / "merges.txt").write_text("\n".join(["#version: 0.2", *TURBO_MERGES]) + "\n")
    (TURBO_FIXTURES / "tokenizer_config.json").write_text(json.dumps(config) + "\n")


def turbo_goldens(weights, tts):
    import chatterbox.tts_turbo as turbo

    speaker = Speaker(tts, clip(TURBO_CLIP["segments"], TURBO_CLIP["seed"]).numpy())
    voice = heard(speaker.cloned())
    print("Turbo's clip:", {k: (len(v), v[:6]) for k, v in voice.items()})
    ids = [[text, None, tts.tokenizer(turbo.punc_norm(text)).input_ids] for text in TURBO_RULED]
    golden = {"weights": weights, "text": {"turbo": ids}, "clip": TURBO_CLIP | {"stride": STRIDE} | voice}
    golden["said"], kepts = spoken([(script, speaker) for script in TURBO_SAID])
    golden["wrong"] = turbo_mistakes(speaker, kepts[0], voice)
    return golden


def flash_goldens(weights, tts, marker, voice):
    from chatterbox_flash.text_norm import en_us_cleaner

    speaker = FlashSpeaker(tts, clip(CLIP["segments"], CLIP["seed"]).numpy(), marker)
    # it hears a clip as the first one does
    assert heard(speaker.cloned()) == voice
    golden = {"weights": weights, "text": {"flash": [[text, None, tts._encode_text(text)[0, 1:-1].tolist()] for text in FLASH_RULED]},
              "spelled": [[text, en_us_cleaner(text)] for text in SPELLED],
              "prior": rounded(tts.t3._compute_uncond_block_prior(16, 6561, 8194, torch.float32, torch.device("cpu")), KEPT_LOGITS)}
    golden["said"], kepts = spoken([(script, speaker) for script in FLASH_SAID])
    golden["wrong"] = flash_mistakes(speaker, kepts[0])
    return golden


def spoken(scripts):
    said, kepts = [], []
    for i, (script, speaker) in enumerate(scripts):
        seed = DRAWS + 100 * i
        kepts.append(speaker.said(script, seed))
        kept = kepts[-1]
        margins = [(top[0] - top[1]).item() for top in (row.topk(2).values for row in kept["logits"])]
        print(script["text"], kept["tokens"], "margin", min(margins), "mels", kept["mels"].abs().max().item(), "samples",
              kept["samples"].abs().max().item(), kept["samples"].abs().mean().item(), "marked by", (kept["marked"] - kept["samples"]).abs().max().item())
        said.append(listed(script, seed, kept, STRIDE, KEPT_LOGITS))
    return said, kepts


def write(fixtures, golden):
    print({k: round(v, 3) for k, v in golden["wrong"].items()})
    (fixtures / "golden.json").write_text(json.dumps(golden) + "\n")
    return [f"{name} moves only {by:.3g}" for name, by in golden["wrong"].items() if by < VISIBLE]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--also", type=Path, action="append", default=[])
    parser.add_argument("--cangjie", type=Path)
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
        has = lambda name: (args.published / name).exists()
        speak = published if has("t3_cfg.safetensors") else published_flash if has("t3_flash.safetensors") else published_turbo
        return speak(args.published, args.clip)

    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "tokenizer.json").write_text(json.dumps(tokenizer([], 704)) + "\n")
    (FIXTURES / "grapheme_mtl_merged_expanded_v1.json").write_text(json.dumps(tokenizer(["fr", "ko", "ru", "de", "zh", "ja", *(f"cj_{c}" for c in "abcdefghijklmnopqrstuvwxyz0123456789.")], 2454, KANA)) + "\n")
    (FIXTURES / CANGJIE).write_text(json.dumps(cangjie(args.cangjie), indent=0) + "\n")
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
    turbo_tokenizer()
    weights, speakers, turbo, flash = Stand().build()
    mark = speakers[False].watermarker.perth_net.state_dict()
    torch.save({"model": {k: v for k, v in mark.items() if k.startswith("encoder.")}, "step": 1}, FIXTURES / WATERMARK)
    golden = {"weights": {k: v for k, v in weights.items() if k != "watermark"}, "text": text_goldens(speakers), "clip": CLIP | {"stride": STRIDE}}
    samples = clip(CLIP["segments"], CLIP["seed"]).numpy()
    speakers = {multilingual: Speaker(tts, samples) for multilingual, tts in speakers.items()}
    voice = heard(speakers[False].cloned())
    golden["clip"] |= voice
    print("the clip:", {k: (len(v), v[:6]) for k, v in voice.items()})
    golden["said"], kepts = spoken([(script, speakers["language" in script]) for script in SAID])
    golden["wrong"] = mistakes(speakers[False], kepts[0], kepts[1], voice)
    FLASH_FIXTURES.mkdir(parents=True, exist_ok=True)
    small = write(FIXTURES, golden) + write(TURBO_FIXTURES, turbo_goldens(*turbo))
    small += write(FLASH_FIXTURES, flash_goldens(*flash, speakers[False].tts.watermarker, voice))
    sys.exit("\n".join(small))


if __name__ == "__main__":
    main()
