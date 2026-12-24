#!/usr/bin/env python3
"""Regenerates tests/fixtures/pocket_tts_tiny, what tiny Pocket TTS checkpoints with drawn weights say.

Kyutai's `pocket_tts` package loads two checkpoints in the published layout, shrunk, with weights drawn from
`speech_reference.noise`: one like the languages' (two time conditions, the wide codec, voice cloning) and one like the
compact English one (a one-step head that adds to the noise, grouped-query attention, a low-rank text table, the narrow
codec). The fixture keeps their names, shapes and scales, a small tokenizer, and goldens of each part (text and its
chunks for every language's rules, a voice's keys and values, latents, the codec both ways) and of whole utterances, with
every random draw replaced by the same noise. It fails when a mistake from `mistakes` would be too small to see.

With `--published DIR` it speaks as the real checkpoints in `DIR/languages` instead, also in the voice of `--clip`, and
writes `DIR/speech.json` for the `speech_published` test.

`--package` is a checkout of github.com/kyutai-labs/pocket-tts. Read it first: it runs as you.

usage: pocket_tts_tiny_reference.py --package DIR [--published DIR --clip WAV]
"""

import argparse
import json
import queue
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from safetensors.torch import save_file

from speech_reference import Draws, clip, draw, fan_in_scale, patched, rounded

FIXTURES = Path(__file__).resolve().parent.parent / "crates/inference/tests/fixtures/pocket_tts_tiny"
STRIDE = 97
PUBLISHED_STRIDE = 997
DRAWS = 9000
# the least a mistake may move the largest latent or sample, as a part of it
VISIBLE = 0.05
WORDS = ["\u2581", "s", ",", ".", "'", "?", "!", ";", ":", "\"", "...", ".\"", "\u2581the", "\u2581tide", "\u2581turn", "\u2581turns", "\u2581at",
         "\u2581noon", "\u2581boat", "\u2581boats", "\u2581The", "\u2581Boats", "\u2581and", "\u2581meet", "\u2581Dr", "\u2581is", "\u2581costs", "ing", "ed", "(", ")",
         "-", "$", *"abcdefghijklmnopqrtuvwxyz", *"ABCDEFGHIJKLMNOPQRSTUVWXYZ", *"0123456789", "\u00e9", "\u00df"]
SEANET = {"dimension": 512, "channels": 1, "n_filters": 4, "n_residual_layers": 1, "ratios": [6, 5, 4], "kernel_size": 7,
          "residual_kernel_size": 3, "last_kernel_size": 3, "dilation_base": 2, "pad_mode": "constant", "compress": 2}
TRANSFORMER = {"d_model": 512, "num_heads": 8, "num_layers": 1, "layer_scale": 0.01, "context": 250, "dim_feedforward": 64,
               "input_dimension": 512, "output_dimensions": [512]}
MIMI = {"dtype": "float32", "sample_rate": 24000, "inner_dim": 8, "outer_dim": 512, "channels": 1, "frame_rate": 12.5,
        "seanet": SEANET, "transformer": TRANSFORMER, "quantizer": {"dimension": 8, "output_dimension": 512}}
NARROW = {"d_model": 128, "num_heads": 4, "num_layers": 2, "layer_scale": 0.01, "context": 50, "dim_feedforward": 48,
          "input_dimension": 128, "output_dimensions": [128]}
# by the folder each stands in for, whose text rules and thresholds it takes
CHECKPOINTS = {
    "german": {
        "flow_lm": {
            "insert_bos_before_voice": True, "dtype": "float32", "flow": {"depth": 2, "dim": 8},
            "transformer": {"d_model": 128, "hidden_scale": 1, "max_period": 10000, "num_heads": 2, "num_layers": 2},
            "lookup_table": {"dim": 128}},
        "mimi": MIMI},
    "english_2m_2026-10": {
        "flow_lm": {
            "insert_bos_before_voice": True, "dtype": "float32", "flow": {"depth": 2, "dim": 16, "type": "pointwise"},
            "transformer": {"d_model": 40, "hidden_scale": 1, "max_period": 10000, "num_heads": 3, "num_layers": 2,
                            "dim_feedforward": 32, "attn_dim": 192, "num_kv_heads": 1},
            "lookup_table": {"dim": 40, "rank": 12}, "z_dim": 20},
        "mimi": MIMI | {"outer_dim": 128, "quantizer": {"dimension": 8, "output_dimension": 128},
                        "decoder_seanet": SEANET | {"dimension": 128, "kernel_size": 3}, "decoder_transformer": NARROW}},
}
# frames of the drawn voice; its first `frames` positions only
VOICE = 5
# a voice to clone: `[samples, scale]` of noise at 22.05 kHz, its end quiet enough to be cut
CLIP = {"rate": 22050, "seed": 9900, "segments": [[9000, 0.4], [4000, 0.001], [11000, 0.3], [9000, 0.0008]]}
LONG = ("The tide turns at noon, says Dr. Low. It costs $3.14, and the boats meet at 4 p.m. or so; \"the tide turns.\" "
        "Boats meet at noon and the boats turn with the tide, and the boats meet at noon again, and turn again. No")
RULED = ["the tide turns", "\u201cthe tide,\u201d said \u2018no one\u2019 \u2013 at noon; or \u2014 (perhaps) later:", "  Boats\nmeet  at\r\nnoon... ",
         "\"Turns?\", at noon", "\u00abboats\u00bb [meet] at 17:45,", "\u00bfboats? \u00a1boats!", "\u00dfoats meet \"at noon.\""]
SPLIT = [LONG, "The tide turns. " * 20, "boats, and boats: " * 14, "The tide turns at noon and the boats meet " * 6,
         "Boats at 1,000. \u201cThe tide (at noon.)\u201d \u2019Boats\u2019 e.g. the tide! Prof. Low vs. Dr. Low."]
SAID = {
    "german": [{"text": "The tide turns at noon."}, {"text": "Boats turn", "clip": True, "steps": 3},
               {"text": "The tide turns at noon and the boats meet at noon; the tide turns and the boats turn at noon and at 4 p.m. "
                        "The boats meet and the tide turns again, at noon and at 4 p.m., and the boats turn."}],
    "english_2m_2026-10": [{"text": "The tide turns at noon and the boats meet."}],
}
PUBLISHED = {
    "english": [{"text": "The tide turns at noon."},
                {"text": "Platform 4, 17:45: is this seat taken? It costs $3.50, or 20% less after 9 p.m.", "voice": "marius"},
                {"text": "The harbor woke slowly. " + "Three boats left before dawn, and only two of them came back before the "
                         "storm did; the third was found a week later, a mile up the coast, with its sail neatly folded. " * 3},
                {"text": "Platform 4, 17:45: is this seat taken?", "clip": True}],
    "french": [{"text": "Trois bateaux ont laiss\u00e9 le port avant l'aube\u00a0; deux seulement sont revenus avant la temp\u00eate."},
               {"text": "La mar\u00e9e tourne \u00e0 midi.", "clip": True}],
    "english_2m_2026-10": [{"text": "We should be back before the storm, unless the wind turns."},
                           {"text": "The tide turns at noon.", "clip": True}],
}


def tokenizer():
    pieces = ["<unk>", "<s>", "</s>", "<pad>", *(f"<0x{i:02X}>" for i in range(256))]
    vocab = [[piece, 0.0] for piece in pieces] + [[word, -3.0 - 0.05 * i] for i, word in enumerate(WORDS)]
    space = {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": True}
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": pieces[i], "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for i in range(4)],
        "normalizer": {"type": "Prepend", "prepend": "\u2581"}, "pre_tokenizer": space, "post_processor": None,
        "decoder": {"type": "Sequence", "decoders": [space, {"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab, "byte_fallback": True}}


def scales(name, shape):
    if name.endswith("out_eos.bias"):
        return 6.0
    if "time_embed" in name and name.endswith("alpha"):
        return 3.0
    if "final_layer.linear.weight" in name:
        return fan_in_scale(shape, 0.6)
    if name.endswith(("emb_mean", "freqs", "emb_std", "scale")) or "embed.weight" in name or "bos" in name:
        return 1.0
    if name.endswith(("alpha", "norm1.weight", "norm2.weight", "norm.weight", "in_ln.weight")):
        return 1.5
    if name.endswith("bias"):
        return 0.1
    # each up-sampling step sums two kernels' worth of its inputs
    if "convtr" in name:
        return fan_in_scale([1, shape[0]], 1.6)
    return fan_in_scale(shape, 1.8)


class Reference:
    def __init__(self, name, config, directory, heard=None):
        from pocket_tts.models.tts_model import TTSModel
        from pocket_tts.utils.config import Config

        self.name = name
        config = Config(**config)
        self.model = TTSModel._from_pydantic_config_with_weights(
            config, config.default_temperature, 1, None, config.default_eos_threshold, origin=Path(f"{name}.yaml")).eval()
        self.directory = directory
        self.heard = heard

    def voice(self, script):
        if "clip" in script:
            samples, rate = self.heard or (clip(CLIP["segments"], CLIP["seed"]), CLIP["rate"])
            return self.model.get_state_for_audio_prompt(self.resampled(samples[None], rate))
        from pocket_tts.default_parameters import get_default_voice_for_language

        name = script.get("voice") or get_default_voice_for_language(self.name)
        return self.model.get_state_for_audio_prompt(self.directory / f"embeddings/{name}.safetensors")

    @staticmethod
    def resampled(samples, rate):
        from pocket_tts.data.audio_utils import convert_audio

        return convert_audio(samples, rate, 24000, 1)

    def say(self, script, seed):
        """Each chunk's latents as the codec reads them, and the speech."""
        model, latents = self.model, []
        model.sampler_decode_steps = script.get("steps", 1)
        worker = model._decode_audio_worker

        # the decoder thread batches what it finds queued: give it every frame at once, so runs do not differ
        def whole(frames, *args, **kwargs):
            taken = []
            while (frame := frames.get()) is not None:
                taken.append(frame)
            latents.append(torch.cat(taken, 1)[0] * model.flow_lm.emb_std + model.flow_lm.emb_mean)
            refilled = queue.Queue()
            for frame in [*taken, None]:
                refilled.put(frame)
            return worker(refilled, *args, **kwargs)

        draws = Draws(seed)

        def normal(tensor, mean=0.0, std=1.0):
            return tensor.copy_(draws.signed(tensor) * std)

        # the text alone draws noise too, and throws it away
        kept = model.flow_lm._sample_next_latent

        def sample(sequence, **kwargs):
            if sequence.shape[1] == 0:
                draws.next -= 1
            return kept(sequence=sequence, **kwargs)

        with patched(model, "_decode_audio_worker", whole), patched(torch.nn.init, "normal_", normal), \
                patched(model.flow_lm, "_sample_next_latent", lambda sequence, text_embeddings, **kwargs:
                        sample(sequence, text_embeddings=text_embeddings, **kwargs)):
            speech = model.generate_audio(self.voice(script), script["text"])
        return latents, speech


def text_goldens(config, tok):
    from pocket_tts.models.text_chunking import prepare_text_prompt, split_into_best_sentences
    from pocket_tts.modules.text_conditioner import JsonTokenizer

    tok = JsonTokenizer(len(json.loads(Path(tok).read_text())["model"]["vocab"]), str(tok))
    rules = dict(remove_semicolons=config.remove_semicolons, replace_characters=config.replace_characters)
    padded = config.pad_with_spaces_for_short_inputs
    return {"prepared": [[text, *prepare_text_prompt(text, padded, **rules)] for text in RULED],
            "chunks": [[text, split_into_best_sentences(tok, text, 50, padded, **rules)] for text in SPLIT]}


def moved(a, b):
    return 1.0 if a.shape != b.shape else ((a - b).abs().max() / b.abs().max()).item()


def mistakes(name, reference, golden):
    """How far each wrong way moves the first utterance's latents, or the codec's samples."""
    import pocket_tts.modules.attention as attention
    import pocket_tts.modules.mlp as mlp
    import pocket_tts.modules.rope as rope

    model = reference.model
    script, latents, samples, decoded, table = golden
    wrong = {}

    def on_latents(what, context):
        with context:
            ours, _ = reference.say(script, DRAWS)
        n = min(len(ours[0]), len(latents[0]))
        wrong[f"{name}: {what}"] = moved(ours[0][:n], latents[0][:n])

    def halves(q, k, offset=0, max_period=10_000):
        """RoPE that pairs a head's halves."""
        def paired(x):
            return x.unflatten(-1, (2, -1)).transpose(-1, -2).flatten(-2)

        def back(x):
            return x.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
        q, k = apply(paired(q), paired(k), offset, max_period)
        return back(q), back(k)

    apply = rope.apply_rope
    on_latents("a head's halves paired by RoPE", patched(rope, "apply_rope", halves))
    rms = lambda x, alpha, eps: x * alpha * torch.rsqrt(eps + x.square().mean(-1, keepdim=True))
    if model.flow_lm.flow_net.num_time_conds:
        on_latents("the root mean square of the times", patched(mlp, "_rms_norm", rms))
    else:
        on_latents("the head's output as the frame", patched(model.flow_lm, "flow_type", "drifting"))
    on_latents("each frame after the first frame's stand-in", feeding_first(model))
    on_latents("no text", patched(model.flow_lm.conditioner, "forward", lambda t: 0 * model.flow_lm.conditioner.embed(t).new_zeros(
        *t.shape, model.flow_lm.dim)))
    state = model.mimi.decoder_transformer.transformer
    for layer in state.layers:
        layer.self_attn.context = None
    wrong[f"{name}: the codec's transformer reading everything before"] = moved(decode(model, table), decoded)
    for layer in state.layers:
        layer.self_attn.context = state.context
    return wrong


def feeding_first(model):
    kept = model.flow_lm.input_linear.forward
    return patched(model.flow_lm.input_linear, "forward", lambda x: kept(model.flow_lm.bos_emb.expand_as(x)))


@torch.no_grad()
def decode(model, latents):
    from pocket_tts.modules.stateful_module import init_states

    return model.mimi.decode_from_latent(latents[None], init_states(model.mimi, 1, 16 * len(latents)))[0, 0]


def configured(name):
    import yaml
    from pocket_tts.utils.config import CONFIGS_DIR

    return yaml.safe_load((CONFIGS_DIR / f"{name}.yaml").read_text())


def state_after_clip(reference, layer, stride):
    """The keys, then the values, of a layer after the clip."""
    state = reference.voice({"clip": True})
    keys = state[f"transformer.layers.{layer}.self_attn"]["cache"][:, 0].transpose(1, 2).contiguous()
    return {"frames": keys.shape[2], "stride": stride, "samples": rounded(keys.flatten(), stride)}


def published(root, wav):
    import soundfile

    samples, rate = soundfile.read(wav, dtype="float32")
    samples = torch.from_numpy(samples)
    out = {}
    for i, (name, scripts) in enumerate(PUBLISHED.items()):
        directory = root / "languages" / name
        config = configured(name) | {"weights_path": str(directory / "model.safetensors")}
        config["flow_lm"]["lookup_table"] |= {"tokenizer": "tokenizers", "tokenizer_path": str(directory / "tokenizer.json")}
        reference = Reference(name, config, directory, (samples, rate))
        encoded = []
        encode = reference.model.mimi.encode_to_latent
        with patched(reference.model.mimi, "encode_to_latent", lambda x: encoded.append(encode(x)) or encoded[-1]):
            state = state_after_clip(reference, len(reference.model.flow_lm.transformer.layers) - 1, PUBLISHED_STRIDE)
        out[name] = {"heard": {"stride": 7, "samples": rounded(encoded[0].flatten(), 7)}, "state": state, "said": []}
        for j, script in enumerate(scripts):
            seed = DRAWS + 10000 * (10 * i + j)
            latents, speech = reference.say(script, seed)
            print(name, script["text"][:40], [len(x) for x in latents], "frames, up to", speech.abs().max().item())
            out[name]["said"].append(script | {"seed": seed, "frames": [len(x) for x in latents], "stride": PUBLISHED_STRIDE,
                                       "latents": [rounded(x.flatten(), 7) for x in latents],
                                       "samples": rounded(speech, PUBLISHED_STRIDE)})
    heard = {"samples": [round(x, 7) for x in samples.tolist()], "rate": rate}
    (root / "speech.json").write_text(json.dumps({"clip": heard, "languages": out}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--published", type=Path)
    parser.add_argument("--clip", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.package))
    if args.published:
        return published(args.published, args.clip)
    from pocket_tts.models.model_state import export_model_state
    from pocket_tts.models.tts_model import TTSModel
    from pocket_tts.utils.config import CONFIGS_DIR, Config

    golden, wrong = {"checkpoints": {}}, {}
    FIXTURES.mkdir(parents=True, exist_ok=True)
    tok = FIXTURES / "tokenizer.json"
    tok.write_text(json.dumps(tokenizer()) + "\n")
    golden["text"] = {path.stem: text_goldens(Config(**configured(path.stem)), tok) for path in sorted(CONFIGS_DIR.glob("*.yaml"))}
    seed = 1
    for name, shrunk in CHECKPOINTS.items():
        config = {k: v for k, v in configured(name).items() if "weights" not in k} | {"mimi": shrunk["mimi"]}
        table = {"tokenizer": "tokenizers", "tokenizer_path": str(tok), "n_bins": 260 + len(WORDS)}
        config["flow_lm"] = shrunk["flow_lm"] | {"lookup_table": shrunk["flow_lm"]["lookup_table"] | table}
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            blank = TTSModel._from_pydantic_config_with_weights(Config(**config), 0.3, 1, None, -4.0)
            shapes = {k: (list(v.shape), scales(k, v.shape)) for k, v in blank.state_dict().items()}
            weights, tensors = draw(shapes, seed)
            seed += len(weights)
            save_file(tensors, work / "model.safetensors")
            reference = Reference(name, config | {"weights_path": str(work / "model.safetensors")}, work)
            heads = shrunk["flow_lm"]["transformer"].get("num_kv_heads") or shrunk["flow_lm"]["transformer"]["num_heads"]
            layers = shrunk["flow_lm"]["transformer"]["num_layers"]
            keys = {f"transformer.layers.{i}.self_attn/cache": ([2, 1, VOICE, heads, 64], 1.0) for i in range(layers)}
            voice, state = draw(keys, seed)
            seed += len(voice)
            (work / "embeddings").mkdir()
            offsets = {k.replace("cache", "offset"): torch.tensor([VOICE]) for k in keys}
            from pocket_tts.default_parameters import get_default_voice_for_language
            spoken = get_default_voice_for_language(name)
            save_file(state | offsets, work / f"embeddings/{spoken}.safetensors")
            said, first = [], None
            for i, script in enumerate(SAID[name]):
                latents, speech = reference.say(script, DRAWS + 1000 * i)
                first = first or (script, latents, speech)
                print(name, script["text"][:30], [len(x) for x in latents], speech.abs().max().item())
                said.append(script | {"seed": DRAWS + 1000 * i, "frames": [len(x) for x in latents], "stride": STRIDE,
                                      "latents": [rounded(x.flatten(), 7) for x in latents], "samples": rounded(speech, STRIDE)})
            probe = clip([[8 * 20, 1.0]], 9950).reshape(20, 8)
            decoded = decode(reference.model, probe)
            wrong |= mistakes(name, reference, (*first, decoded, probe))
            golden["checkpoints"][name] = {
                "weights": weights, "voice": voice, "voice_name": spoken, "said": said,
                "decoded": {"seed": 9950, "frames": 20, "stride": STRIDE, "samples": rounded(decoded, STRIDE)},
                "clip": state_after_clip(reference, 1, 31)}
    print({k: round(v, 3) for k, v in wrong.items()})
    (FIXTURES / "golden.json").write_text(json.dumps(golden | {"clip": CLIP, "wrong": wrong}) + "\n")
    sys.exit("\n".join(f"{name} moves only {by:.3g}" for name, by in wrong.items() if by < VISIBLE))


if __name__ == "__main__":
    main()
