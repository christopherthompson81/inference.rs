#!/usr/bin/env python3
"""Regenerates tests/fixtures/phonon_tiny, what a tiny Phonon checkpoint with drawn weights says.

Transformers (5.21 or later) loads a checkpoint in the published layout, shrunk, with weights drawn from
`speech_reference.noise`, and speaks with every random draw replaced by the same noise. The fixture keeps the weights'
names, shapes and scales, a small tokenizer that cleans text up by some of the published rules, and goldens of the text,
the latents and the speech. It fails when a mistake from `mistakes` would be too small to see.

With `--published DIR --codec DIR` it speaks as `gradium/phonon-31m-en` and `gradium/phonon-mimi`, downloaded there, and
writes `speech.json` in the first for the `speech_published` test.

usage: phonon_reference.py [--published DIR --codec DIR]
"""

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers import GradiumPhononTTSForConditionalGeneration, PocketTTSAudioTokenizerConfig, PocketTTSAudioTokenizerModel
from transformers.models.gradium_phonon_tts import modeling_gradium_phonon_tts as modeling

import pocket_tts_tiny_reference as pocket
from speech_reference import Draws, draw, patched, rounded

FIXTURES = Path(__file__).resolve().parent.parent / "crates/inference/tests/fixtures/phonon_tiny"
TOKENIZER = "tokenizer.5.0.0.json"
AUDIO = ["<|audio_bos|>", "<|audio_prompt|>", "<|audio_latent|>"]
KEPT_LATENTS = 7
STRIDE, PUBLISHED_STRIDE = 97, 997
SEED = 9000
# weights that end most of `SAID` before their limit
WEIGHTS_SEED = 7001
VISIBLE = 0.05
HIDDEN, LATENT, SPEAKER, FLOW, LAYERS, VOICE = 128, 8, 12, 4, 2, 5
CONFIG = {
    "architectures": ["GradiumPhononTTSForConditionalGeneration"], "model_type": "gradium_phonon_tts", "languages": ["en"],
    "eos_threshold": 6.15, "hidden_size": HIDDEN, "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 2,
    "head_dim": 64, "num_hidden_layers": LAYERS, "latent_dim": LATENT, "audio_prompt_dim": SPEAKER, "num_speakers": 1,
    "num_speakers_vocab_size": 4, "num_speakers_embedding_dim": 6, "duration_delta": 0.0, "duration_delta_embedding_dim": 8,
    "duration_delta_scale": 1000.0, "duration_delta_max_period": 10000.0, "hidden_act": "gelu", "audio_bos_token_id": 4,
    "audio_prompt_token_id": 5, "audio_latent_token_id": 6, "pad_token_id": 3,
    "flow_head_config": {"condition_dim": HIDDEN, "hidden_size": FLOW, "latent_dim": LATENT, "num_hidden_layers": 2,
                         "frequency_embedding_size": 8, "flow_type": "lsd"},
}
# what the checkpoint's config and Gradium's runtime read; `gradium/phonon-mimi` was converted with one step more
WINDOW = 250
CODEC = {"hidden_size": 512, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 8, "num_key_value_heads": 8,
         "head_dim": 64, "hidden_act": "gelu", "latent_dim": LATENT, "num_filters": 4, "encoder_config": None,
         "upsampling_ratios": [6, 5, 4], "sliding_window": WINDOW}
SAID = ["the tide turns at noon and the boats meet", "boats meet", "Boats meet at noon and turn with the tide"]
CLEANED = ["\u201cthe tide\u201d turns; at noon", "  boats\nmeet at noon!", "the tide costs 3.14 at noon. The boats meet."]
PUBLISHED = ["Hello from Phonon.", "The boats meet at noon, and the tide turns again before the evening comes.",
             "We should be back before the storm, unless the wind turns; the harbor is a mile up the coast."]


def tokenizer():
    tok = pocket.tokenizer()
    vocab = tok["model"]["vocab"]
    vocab[4:4] = [[piece, 0.0] for piece in AUDIO]
    tok["added_tokens"] += [tok["added_tokens"][0] | {"id": 4 + i, "content": piece} for i, piece in enumerate(AUDIO)]

    def swap(pattern, content):
        return {"type": "Replace", "pattern": {"Regex": pattern}, "content": content}

    strip = {"type": "Strip", "strip_left": True, "strip_right": True}
    tok["normalizer"] = {"type": "Sequence", "normalizers": [
        swap("[\u201c\u201d]", '"'), swap("(?<!\\S):|:(?!\\S)|[;()]", ", "), swap("\\s+", " "), strip, swap('"+$', ""),
        swap("^b", "B"), swap("^t", "T"), swap("(?<=[\\p{Alphabetic}\\p{N}])$", "."), tok["normalizer"]]}
    return tok


def shapes(vocab):
    lm, flow, given = "flow_lm.", "flow_lm.flow_net.", "flow_lm.condition_provider.conditioners."
    out = {lm + "bos_emb": [LATENT], lm + "emb_mean": [LATENT], lm + "emb_std": [LATENT], lm + "input_linear.weight": [HIDDEN, LATENT],
           lm + "out_eos.weight": [1, HIDDEN], lm + "out_eos.bias": [1], lm + "out_norm.weight": [HIDDEN], lm + "out_norm.bias": [HIDDEN],
           given + "transcript_in_segment.embed.weight": [vocab, HIDDEN], given + "speaker_wavs.output_proj.weight": [HIDDEN, SPEAKER],
           given + "num_speakers.embed.weight": [4, 6], given + "num_speakers.output_proj.weight": [HIDDEN, 6],
           given + "duration_delta.output_proj.weight": [HIDDEN, 8]}

    def layers(prefix, count, width, feed, scaled):
        for i in range(count):
            at = f"{prefix}.layers.{i}."
            out.update({at + "self_attn.in_proj.weight": [3 * width, width], at + "self_attn.out_proj.weight": [width, width],
                        at + "linear1.weight": [feed, width], at + "linear2.weight": [width, feed]})
            out.update({f"{at}norm{n}.{kind}": [width] for n in (1, 2) for kind in ("weight", "bias")})
            out.update({f"{at}layer_scale_{n}.scale": [width] for n in (1, 2) if scaled})

    def linear(name, rows, columns):
        out.update({name + ".weight": [rows, columns], name + ".bias": [rows]})

    layers(lm + "transformer", LAYERS, HIDDEN, 32, False)
    linear(flow + "cond_embed", FLOW, HIDDEN)
    linear(flow + "input_proj", FLOW, LATENT)
    linear(flow + "final_layer.adaLN_modulation.1", 2 * FLOW, FLOW)
    linear(flow + "final_layer.linear", LATENT, FLOW)
    for i in range(2):
        out.update({f"{flow}res_blocks.{i}.in_ln.{kind}": [FLOW] for kind in ("weight", "bias")})
        out.update({f"{flow}time_embed.{i}.freqs": [4], f"{flow}time_embed.{i}.mlp.3.alpha": [FLOW]})
        linear(f"{flow}res_blocks.{i}.adaLN_modulation.1", 3 * FLOW, FLOW)
        linear(f"{flow}time_embed.{i}.mlp.0", FLOW, 8)
        for name in (f"res_blocks.{i}.mlp.0", f"res_blocks.{i}.mlp.2", f"time_embed.{i}.mlp.2"):
            linear(flow + name, FLOW, FLOW)
    layers("mimi.decoder_transformer.transformer", 1, 512, 64, True)
    out.update({"mimi.quantizer.output_proj.weight": [512, LATENT, 1], "mimi.upsample.convtr.convtr.weight": [512, 1, 32]})
    model = "mimi.decoder.model."
    out.update({model + "0.conv.weight": [32, 512, 7], model + "0.conv.bias": [32], model + "11.conv.weight": [1, 4, 3],
                model + "11.conv.bias": [1]})
    for i, (width, ratio) in enumerate([(32, 6), (16, 5), (8, 4)]):
        half = width // 2
        out.update({f"{model}{2 + 3 * i}.convtr.weight": [width, half, 2 * ratio], f"{model}{2 + 3 * i}.convtr.bias": [half],
                    f"{model}{3 + 3 * i}.block.1.conv.weight": [half // 2, half, 3], f"{model}{3 + 3 * i}.block.1.conv.bias": [half // 2],
                    f"{model}{3 + 3 * i}.block.3.conv.weight": [half, half // 2, 1], f"{model}{3 + 3 * i}.block.3.conv.bias": [half]})
    return out


def scales(name, shape):
    # times that count for enough to tell their norms apart
    return 3.0 if name.endswith("alpha") else pocket.scales(name, shape)


def codec_names(tensors):
    """The `mimi.` tensors as `PocketTTSAudioTokenizerModel` has them, whose RoPE pairs a head's halves."""
    out = {}
    names = [("decoder.model.", "decoder.decoder_seanet.layers."), (".convtr.convtr.", ".conv."), (".convtr.", ".conv."),
             ("decoder_transformer.transformer.", "decoder.decoder_transformer."), ("quantizer.output_proj", "latent_proj"),
             ("upsample.", "decoder.upsample."), ("out_proj", "o_proj"), ("linear1", "mlp.fc1"), ("linear2", "mlp.fc2"),
             ("norm1", "input_layernorm"), ("norm2", "post_attention_layernorm"), ("layer_scale_1", "self_attn_layer_scale"),
             ("layer_scale_2", "mlp_layer_scale")]
    for name, tensor in tensors.items():
        if not name.startswith("mimi."):
            continue
        name = name.removeprefix("mimi.")
        if "in_proj" in name:
            stem = re.sub(r"^decoder_transformer\.transformer", "decoder.decoder_transformer", name)
            for part, rows in zip("qkv", tensor.chunk(3)):
                if part != "v":
                    rows = rows.view(8, 32, 2, 512).transpose(1, 2).reshape(512, 512)
                out[stem.replace("in_proj", f"{part}_proj")] = rows.contiguous()
            continue
        for old, new in names:
            name = name.replace(old, new)
        out[name] = tensor
    return out


class Reference:
    def __init__(self, root, codec):
        self.model = GradiumPhononTTSForConditionalGeneration.from_pretrained(root, dtype=torch.float32).eval()
        self.codec = codec.eval()
        self.tok = Tokenizer.from_file(str(root / TOKENIZER))
        self.voice = load_file(root / "default-voice.safetensors")["speaker_wavs"][0].T.float()
        self.threshold = json.loads((root / "config.json").read_text())["eos_threshold"]

    def cleaned(self, text):
        return self.tok.decode(self.tok.encode(text, add_special_tokens=False).ids)

    @torch.no_grad()
    def say(self, text, seed):
        ids = self.tok.encode(text, add_special_tokens=False).ids
        config = self.model.config
        prompt = torch.tensor([[config.audio_prompt_token_id] * len(self.voice) + ids + [config.audio_bos_token_id]])
        after = 3 if len(self.cleaned(text).split()) <= 4 else 1
        draws = Draws(seed)
        with patched(torch, "randn", lambda *shape, **_: draws.signed(torch.empty(shape))):
            said = self.model.generate(
                input_ids=prompt, attention_mask=torch.ones_like(prompt), audio_prompt_latents=self.voice[None],
                audio_prompt_latents_mask=torch.ones(1, len(self.voice), dtype=torch.long), frames_after_eos=torch.tensor([after]),
                eos_threshold=self.threshold, min_frames_before_eos=0, num_flow_steps=1, do_sample=True, temperature=0.3,
                return_dict_in_generate=True, output_scores=True)
        latents = said.audio_latents[0].float()
        speech = self.codec.decode(latents[None]).audio_values[0, 0].float()
        print(text[:30], len(ids), "ids", len(latents), "frames, up to", speech.abs().max().item(),
              "ends", [round(x.item(), 2) for x in said.scores][-4:])
        return ids, latents, speech

    def golden(self, text, seed, stride):
        ids, latents, speech = self.say(text, seed)
        return {"text": text, "ids": ids, "seed": seed, "frames": len(latents), "stride": stride,
                "latents": rounded(latents.flatten(), KEPT_LATENTS), "samples": rounded(speech, stride)}


def mistakes(reference):
    _, latents, speech = reference.say(SAID[0], SEED)
    wrong = {}

    def moved(what, context, part=1):
        with context:
            ours = reference.say(SAID[0], SEED)
        n = min(len(ours[part]), len((latents, speech)[part - 1]))
        wrong[what] = pocket.moved(ours[part][:n], (latents, speech)[part - 1][:n])

    norm = modeling.GradiumPhononTTSTimestepNorm
    deviation = lambda self, x: x * self.weight * torch.rsqrt(x.var(-1, keepdim=True) + self.variance_epsilon)
    moved("the deviation of the times", patched(norm, "forward", deviation))
    nothing = lambda self, device: torch.zeros(HIDDEN)
    moved("no conditions", patched(modeling.GradiumPhononTTSModel, "get_condition_embeds", nothing))
    moved("one frame of the voice", patched(reference, "voice", reference.voice[:1]))
    return wrong


def published(root, codec):
    reference = Reference(root, PocketTTSAudioTokenizerModel.from_pretrained(codec, dtype=torch.float32, sliding_window=WINDOW))
    said = [reference.golden(text, SEED + 1000 * i, PUBLISHED_STRIDE) for i, text in enumerate(PUBLISHED)]
    (root / "speech.json").write_text(json.dumps({"said": said}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--published", type=Path)
    parser.add_argument("--codec", type=Path)
    args = parser.parse_args()
    if args.published:
        return published(args.published, args.codec)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    (FIXTURES / TOKENIZER).write_text(json.dumps(tok) + "\n")
    vocab = len(tok["model"]["vocab"])
    config = CONFIG | {"vocab_size": vocab}
    weights, tensors = draw({k: (v, scales(k, v)) for k, v in shapes(vocab).items()}, WEIGHTS_SEED)
    voice, voiced = draw({"speaker_wavs": ([1, SPEAKER, VOICE], 1.0)}, WEIGHTS_SEED + len(weights))
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work / "config.json").write_text(json.dumps(config))
        (work / TOKENIZER).write_text(json.dumps(tok))
        save_file(tensors, work / "model.safetensors")
        save_file(voiced, work / "default-voice.safetensors")
        codec = PocketTTSAudioTokenizerModel(PocketTTSAudioTokenizerConfig(**CODEC))
        codec.load_state_dict(codec_names(tensors), strict=True)
        reference = Reference(work, codec)
        golden = {"config": config, "weights": weights, "voice": voice,
                  "said": [reference.golden(text, SEED + 1000 * i, STRIDE) for i, text in enumerate(SAID)],
                  "cleaned": [[text, reference.cleaned(text)] for text in CLEANED], "wrong": mistakes(reference)}
    print({k: round(v, 3) for k, v in golden["wrong"].items()})
    (FIXTURES / "golden.json").write_text(json.dumps(golden) + "\n")
    sys.exit("\n".join(f"{name} moves only {by:.3g}" for name, by in golden["wrong"].items() if by < VISIBLE))


if __name__ == "__main__":
    main()
