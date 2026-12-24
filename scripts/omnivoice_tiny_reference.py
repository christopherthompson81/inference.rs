#!/usr/bin/env python3
"""Regenerates tests/fixtures/omnivoice_tiny, what a tiny OmniVoice with drawn weights says.

The authors' `omnivoice` package loads a checkpoint in the published layout: Qwen3 and the Higgs Audio v2 tokenizer, both
shrunk, with weights drawn from `speech_reference.noise`. The fixture keeps their names, shapes and scales, a small
tokenizer, and goldens of each part (the prompt's ids, lengths, log-probabilities, codes, the codec both ways, the
clean-up of silence) and of whole utterances, with every random draw replaced by the same noise. It fails when a mistake
from `mistakes` would be too small to see.

With `--published DIR` it speaks as the real checkpoint `DIR` instead and writes `DIR/speech.json` for the
`speech_published` test; `--clip WAV TEXT` is a voice to clone there.

`--package` is a checkout of github.com/k2-fsa/OmniVoice. Read it first: it runs as you.

usage: omnivoice_tiny_reference.py --package DIR [--published DIR --clip WAV TEXT]
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from speech_reference import Draws, clip, draw, fan_in_scale, patched, rounded

FIXTURES = Path(__file__).resolve().parent.parent / "crates/inference/tests/fixtures/omnivoice_tiny"
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|denoise|>", "<|lang_start|>", "<|lang_end|>",
           "<|instruct_start|>", "<|instruct_end|>", "<|text_start|>", "<|text_end|>"]
# what the small tokenizer learns its merges from; it joins a tag's bracket to the space before it
CORPUS = ["The tide turns at noon [laughter] and the boats turn [sigh] with the tide [laughter] [sigh]",
          "None None en zh female, british accent male, low pitch",
          "Nice to meet you. The boats meet at noon.", "[laughter] [sigh] [question-en] " * 4] * 4
VOCAB = 340
STEPS = 4
DRAWS = 5000
STRIDE = 97
# the authors look audio codes up in the text table too, so it is no smaller than theirs
LLM = {"vocab_size": 1100, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2, "num_attention_heads": 4,
       "num_key_value_heads": 2, "head_dim": 16, "max_position_embeddings": 4096, "rms_norm_eps": 1e-06,
       "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"}, "tie_word_embeddings": True,
       "hidden_act": "silu", "model_type": "qwen3", "dtype": "float32"}
CONFIG = {"architectures": ["OmniVoice"], "model_type": "omnivoice", "num_audio_codebook": 8, "audio_vocab_size": 1025,
          "audio_mask_id": 1024, "eos_token_id": 2, "pad_token_id": 0, "dtype": "float32", "llm_config": LLM}
CODEC = {
    "architectures": ["HiggsAudioV2TokenizerModel"], "model_type": "higgs_audio_v2_tokenizer", "dtype": "float32",
    "acoustic_model_config": {"model_type": "dac", "encoder_hidden_size": 2, "decoder_hidden_size": 64, "hidden_size": 16,
                              "downsampling_ratios": [8, 5, 4, 2, 3], "upsampling_ratios": [8, 5, 4, 2, 3],
                              "hop_length": 960, "n_codebooks": 9, "sampling_rate": 16000},
    "semantic_model_config": {"model_type": "hubert", "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
                              "num_attention_heads": 2, "layer_norm_eps": 1e-05, "conv_dim": [16] * 7,
                              "conv_kernel": [10, 3, 3, 3, 3, 2, 2], "conv_stride": [5, 2, 2, 2, 2, 2, 2],
                              "num_conv_pos_embeddings": 16, "num_conv_pos_embedding_groups": 4, "conv_bias": False,
                              "feat_extract_norm": "group", "do_stable_layer_norm": False, "feat_proj_layer_norm": True,
                              "num_feat_extract_layers": 7},
    "block_dilations": [1, 1], "channel_ratios": [1, 1], "strides": [1, 1], "kernel_size": 3, "unit_kernel_size": 3,
    "codebook_dim": 8, "codebook_size": 1024, "downsample_factor": 320, "sample_rate": 24000,
    "semantic_sample_rate": 16000, "target_bandwidths": [0.5, 1, 1.5, 2],
}
PREPROCESSOR = {"feature_extractor_type": "DacFeatureExtractor", "sampling_rate": 24000, "hop_length": 960,
                "feature_size": 1, "padding_side": "right", "padding_value": 0.0, "return_attention_mask": True}
# a voice to clone: `[samples, scale]` of noise at 22.05 kHz, quiet, with silences long enough to be cut
CLIP = {"rate": 22050, "seed": 7010, "text": "The boats meet at noon",
        "segments": [[9000, 0.0], [12000, 0.12], [15000, 0.0005], [9000, 0.09], [11000, 0.0]]}
# speech to finish at 24 kHz, longer silences inside it
FINISH = {"seed": 7100, "segments": [[7000, 0.0005], [8000, 0.6], [26117, 0.001], [3000, 0.4], [9001, 0.0]]}
LONG = "The tide turns at noon, says Dr. Low. " + "Boats meet at noon; the boats turn with the tide! " * 11 + "No."
SCRIPTS = [
    {"text": "The tide turns at noon.", "language": "English"},
    {"text": "Turn [laughter] at [sigh] 17:45 (noon)\nthe tide [question-en]", "instruct": "Female, british accent",
     "language": "en"},
    {"text": "\u4f60\u597d \u4e16\u754c\uff08noon\uff09", "instruct": "male\uff0c low pitch", "language": "chinese"},
    {"text": "The tide", "instruct": "\u7537\uff0c\u56db\u5ddd\u8bdd"},
    {"text": " Boats  meet.", "language": "French", "clip": True},
]
TIMED = ["No.", "The tide turns at noon.", "\u4f60\u597d\uff0c\u4e16\u754c\u3002", "\ud55c\uad6d\uc5b4 17:45", "\u3072\u3089\u304c\u306a\u30ab\u30ca",
         "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e", "\u041f\u0440\u0438\u0432\u0435\u0442", "\u0645\u0640\u0631\u062d\u0628\u0627", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35", "x\u00b2 + 3 = \u2163 \u20ac5"]
SAID = [
    {"text": "The tide turns at noon [sigh].", "language": "en", "instruct": "male, low pitch", "speed": 1.25},
    {"text": "Boats turn.", "clip": True},
    {"text": LONG, "language": "English"},
]
# the least a mistake may change: this part of the codes or ids, or of the largest sample
VISIBLE = 0.05
PUBLISHED = [
    {"text": "The tide turns at noon.", "language": "English"},
    {"text": "Platform 4, 17:45: is this seat taken? It costs $3.50, or 20% less after 9 p.m.", "language": "en",
     "instruct": "female, british accent"},
    {"text": "Drei Boote verlie\u00dfen den Hafen in der D\u00e4mmerung, und nur zwei kamen zur\u00fcck.", "language": "German"},
    {"text": "\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u53bb\u6d77\u8fb9\u6563\u6b65\u5427\u3002", "language": "Chinese"},
    {"text": "The harbor woke slowly. " + "Three boats left before dawn, and only two of them came back before the storm "
     "did; the third was found a week later, a mile up the coast, with its sail neatly folded. " * 4, "language": "en"},
    {"text": "We should be back before the storm, unless the wind turns.", "language": "en", "clip": True},
]
PUBLISHED_STRIDE = 997


def tokenizer():
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    words = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(words), "isolated"),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(CORPUS, trainers.BpeTrainer(
        vocab_size=VOCAB, special_tokens=SPECIAL, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return tok


def scales(name, shape):
    if name == "codebook_layer_offsets":
        return None
    if name.endswith(("cluster_size", "embed_avg", "inited")):
        return None
    if "embed" in name and "pos_conv" not in name or name.endswith("alpha"):
        return 1.0
    if name.endswith("bias"):
        return 0.1
    if len(shape) < 2 or name.endswith("original0"):
        return 1.0
    if name.startswith("audio_heads"):
        return 0.5
    # so the samples come out near 1, and the encoder hears HuBERT beside the waveform
    if name.startswith("acoustic"):
        return fan_in_scale(shape, 0.8 if "conv_t1" in name else 0.5)
    return fan_in_scale(shape, 3.0 if "semantic" in name else 1.4)


def checkpoint(work):
    """The published layout under `work`, and what the fixture lists of its weights."""
    from omnivoice.models.omnivoice import OmniVoice, OmniVoiceConfig
    from transformers import HiggsAudioV2TokenizerConfig, HiggsAudioV2TokenizerModel

    listed, seed = {}, 1
    for part, model, config in [
        ("", OmniVoice(OmniVoiceConfig(**CONFIG)), CONFIG),
        ("audio_tokenizer", HiggsAudioV2TokenizerModel(HiggsAudioV2TokenizerConfig(**CODEC)), CODEC),
    ]:
        directory = work / part
        model.save_pretrained(directory)
        with safe_open(directory / "model.safetensors", "pt") as saved:
            shapes = {name: list(saved.get_slice(name).get_shape()) for name in saved.keys()}
            kept = {name: saved.get_tensor(name) for name in saved.keys() if scales(name, shapes[name]) is None}
        drawn = {name: (shape, scales(name, shape)) for name, shape in shapes.items() if name not in kept}
        listed[part or "model"], tensors = draw(drawn, seed)
        seed += len(drawn)
        save_file(tensors | kept, directory / "model.safetensors", metadata={"format": "pt"})
        (directory / "config.json").write_text(json.dumps(config))
    tokenizer().save(str(work / "tokenizer.json"))
    (work / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"}))
    (work / "audio_tokenizer/preprocessor_config.json").write_text(json.dumps(PREPROCESSOR))
    return listed


class Reference:
    def __init__(self, directory, device="cpu"):
        import omnivoice.models.omnivoice as module

        self.module, self.device = module, device
        self.model = module.OmniVoice.from_pretrained(directory, dtype=torch.float32, device_map=device).eval()

    def clip(self, samples, rate, text):
        return self.model.create_voice_clone_prompt((samples, rate), text)

    def task(self, script, voice):
        return self.model._preprocess_all(script["text"], language=script.get("language"), instruct=script.get("instruct"),
                                          voice_clone_prompt=voice if script.get("clip") else None,
                                          speed=script.get("speed"))

    def ids(self, script, voice):
        task = self.task(script, voice)
        clipped = task.ref_audio_tokens[0]
        ids = self.model._prepare_inference_inputs(task.texts[0], task.target_lens[0], task.ref_texts[0], clipped,
                                                   task.langs[0], task.instructs[0], True)["input_ids"][0, 0]
        audio = task.target_lens[0] + (0 if clipped is None else clipped.shape[-1])
        return ids[:len(ids) - audio].tolist()

    @torch.no_grad()
    def log_probs(self, script, codes):
        """Of `codes` after the script, and alone."""
        task = self.task(script, None)
        given = self.model._prepare_inference_inputs(task.texts[0], codes.shape[1], None, None, task.langs[0], None, True)
        ids, mask, frames = given["input_ids"].clone(), given["audio_mask"], codes.shape[1]
        ids[..., -frames:] = codes
        out = []
        for cut in (0, ids.shape[-1] - frames):
            n = ids.shape[-1] - cut
            logits = self.model(input_ids=ids[..., cut:], audio_mask=mask[..., cut:],
                                attention_mask=torch.ones(1, 1, n, n, dtype=torch.bool, device=ids.device)).logits
            out.append(torch.log_softmax(logits[0, :, -frames:].float(), -1))
        return out

    @torch.no_grad()
    def say(self, script, voice, seed, **options):
        """Codes, one list for each piece, and the finished speech."""
        model, config = self.model, self.module.OmniVoiceGenerationConfig(**options)
        task = self.task(script, voice)
        with patched(torch, "rand_like", Draws(seed).uniform):
            if task.target_lens[0] <= config.audio_chunk_threshold * model.audio_tokenizer.config.frame_rate:
                codes = model._generate_iterative(task, config)[0]
                pieces = [codes]
            else:
                codes = pieces = model._generate_chunked(task, config)[0]
        samples = model._decode_and_post_process(codes, task.ref_rms[0], config)
        return pieces, torch.from_numpy(samples).float()

    @torch.no_grad()
    def decode(self, codes):
        return self.model.audio_tokenizer.decode(codes[None]).audio_values[0, 0].cpu()

    @torch.no_grad()
    def encode(self, samples):
        return self.model.audio_tokenizer.encode(samples[None, None].to(self.device)).audio_codes[0]


def differ(a, b):
    """The part of two rows or tables that differs, a different length counting whole."""
    a, b = torch.as_tensor(a), torch.as_tensor(b)
    return 1.0 if a.shape != b.shape else (a != b).float().mean().item()


def moved(a, b):
    return 1.0 if a.shape != b.shape else ((a - b).abs().max() / b.abs().max()).item()


def mistakes(reference, voice, goldens):
    model, module = reference.model, reference.module
    codec = model.audio_tokenizer
    said, codes, table, speech, frames, encoded = goldens
    wrong = {}

    def on_codes(name, context=None, **options):
        with context or patched(module, "math", module.math):
            pieces, _ = reference.say(said, voice, DRAWS, **{"num_step": STEPS, **options})
        wrong[name] = differ(pieces[0], codes)

    scoring = type(model)._predict_tokens_with_scoring
    weaker = lambda c, u, config: scoring(model, c, u, type(config)(**(vars(config) | {"guidance_scale": config.guidance_scale - 1})))
    on_codes("guidance from the unguided pass up", patched(model, "_predict_tokens_with_scoring", weaker))
    on_codes("no penalty for the finer codebooks", layer_penalty_factor=0.0)
    on_codes("as many codes in each pass", t_shift=1.0)
    forward = model.forward
    causal = lambda **kw: forward(**(kw | {"attention_mask": kw["attention_mask"].tril()}))
    with patched(model, "forward", causal):
        on_codes("attention to what came before alone")
    with patched(model, "codebook_layer_offsets", torch.zeros_like(model.codebook_layer_offsets)):
        on_codes("one codebook's embeddings for all")
    plain = lambda text, tok: tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    ids = reference.ids(SCRIPTS[1], None)
    with patched(module, "_tokenize_with_nonverbal_tags", plain):
        wrong["tags read with the words around them"] = differ(reference.ids(SCRIPTS[1], None), ids)
    kept = codec.semantic_model.forward

    def states(change):
        def run(*args, **kwargs):
            out = kept(*args, **kwargs)
            out.hidden_states = change(out.hidden_states)
            return out
        return patched(codec.semantic_model, "forward", run)

    for name, change in {
        "HuBERT's last state alone": lambda hidden: hidden[-1:],
        "HuBERT's odd frames": lambda hidden: tuple(h.roll(-1, 1) for h in hidden),
    }.items():
        with states(change):
            wrong[name] = differ(reference.encode(frames), encoded)
    decoder = codec.acoustic_decoder.forward
    with patched(codec.acoustic_decoder, "forward", lambda x: decoder(x).tanh()):
        wrong["a tanh after the decoder"] = moved(reference.decode(table), speech)
    last = codec.acoustic_decoder.block[1].conv_t1
    with patched(last, "output_padding", (0,)):
        wrong["no sample for an odd stride"] = moved(reference.decode(table), speech)
    return wrong


def published(directory, wav, text):
    import soundfile

    reference = Reference(directory, "cuda" if torch.cuda.is_available() else "cpu")
    samples, rate = soundfile.read(wav, dtype="float32")
    voice = reference.clip(torch.from_numpy(samples), rate, text)
    said = []
    for i, script in enumerate(PUBLISHED):
        pieces, speech = reference.say(script, voice, DRAWS + 1000 * i)
        print(script["text"][:40], [piece.shape[1] for piece in pieces], "frames", len(speech), "samples up to",
              speech.abs().max().item())
        said.append(script | {"ids": reference.ids(script, voice), "seed": DRAWS + 1000 * i,
                              "codes": [piece.tolist() for piece in pieces],
                              "stride": PUBLISHED_STRIDE, "samples": rounded(speech, PUBLISHED_STRIDE)})
    (directory / "speech.json").write_text(json.dumps({
        "clip": {"samples": samples.tolist(), "rate": rate, "text": text, "codes": voice.ref_audio_tokens.tolist()},
        "said": said}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--published", type=Path)
    parser.add_argument("--clip", nargs=2, metavar=("WAV", "TEXT"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.package))
    if args.published:
        return published(args.published, *args.clip)
    from omnivoice.utils.lang_map import LANG_NAME_TO_ID  # noqa: F401  (fails early on a wrong --package)

    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        weights = checkpoint(work)
        reference = Reference(work)
        tokenizer_json = json.loads((work / "tokenizer.json").read_text())
    spoken = clip(CLIP["segments"], CLIP["seed"])
    voice = reference.clip(spoken, CLIP["rate"], CLIP["text"])
    model = reference.model
    table = torch.randint(0, 1024, (8, 23), generator=torch.Generator().manual_seed(3))
    masked = table.clone()
    masked[2:, 5:] = CONFIG["audio_mask_id"]
    after, alone = reference.log_probs(SCRIPTS[0], masked)
    speech = reference.decode(table)
    frames = clip([[960 * 19, 0.3]], 7200)
    encoded = reference.encode(frames)
    said = []
    for i, script in enumerate(SAID):
        pieces, samples = reference.say(script, voice, DRAWS + 1000 * i, num_step=STEPS)
        said.append(script | {"seed": DRAWS + 1000 * i, "codes": [piece.tolist() for piece in pieces], "stride": STRIDE,
                              "samples": rounded(samples, STRIDE)})
        print(script["text"][:30], [piece.shape[1] for piece in pieces], len(samples), samples.abs().max().item())
    raw = clip(FINISH["segments"], FINISH["seed"])
    finished = {}
    config = reference.module.OmniVoiceGenerationConfig()
    for name, level in [("even", None), ("quiet", 0.03), ("loud", 0.2)]:
        out = torch.from_numpy(model._post_process_audio(raw[None].numpy(), level, config)[0]).float()
        finished[name] = {"level": level, "len": len(out), "samples": rounded(out, STRIDE)}
    first = torch.tensor(said[0]["codes"][0])
    wrong = mistakes(reference, voice, (SAID[0], first, table, speech, frames, encoded))
    print({k: round(v, 3) for k, v in wrong.items()})
    print("clip", voice.ref_audio_tokens.shape, voice.ref_text, "encoded", encoded.unique().numel(), "speech up to",
          speech.abs().max().item())
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "tokenizer.json").write_text(json.dumps(tokenizer_json, ensure_ascii=True) + "\n")
    pick = lambda t: [round(x, 5) for x in t[..., ::61].flatten()[::7].tolist()]
    (FIXTURES / "golden.json").write_text(json.dumps({
        "config": CONFIG, "codec": CODEC, "weights": weights["model"], "codec_weights": weights["audio_tokenizer"],
        "steps": STEPS, "clip": CLIP | {"codes": voice.ref_audio_tokens.tolist(), "level": voice.ref_rms},
        "scripts": [script | {"ids": reference.ids(script, voice)} for script in SCRIPTS],
        "timed": [[text, model._estimate_target_tokens(text, None, None)] for text in TIMED],
        "log_probs": {"codes": masked.tolist(), "after": pick(after), "alone": pick(alone)},
        "decoded": {"codes": table.tolist(), "stride": STRIDE, "samples": rounded(speech, STRIDE)},
        "encoded": {"samples": len(frames), "scale": 0.3, "seed": 7200, "codes": encoded.tolist()},
        "finish": FINISH | {"stride": STRIDE, "finished": finished}, "said": said, "wrong": wrong,
    }) + "\n")
    sys.exit("\n".join(f"{name} changes only {by:.3g}" for name, by in wrong.items() if by < VISIBLE))


if __name__ == "__main__":
    main()
