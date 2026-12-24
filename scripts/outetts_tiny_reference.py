#!/usr/bin/env python3
"""Regenerates tests/fixtures/outetts_tiny, what tiny OuteTTS 0.2 and 0.3 checkpoints with drawn weights say.

OuteAI's `outetts` package writes the prompts and decodes WavTokenizer's codes, and transformers runs the Qwen2, shrunk, over
weights drawn from `speech_reference.noise`. The fixture keeps the weights' names, shapes and scales, a byte tokenizer to
which both sides add the published tokens, and goldens of the texts' words and prompts, the logits, the greedy tokens and
the samples. It fails when a mistake from `mistakes` would be too small to see.

With `--published DIR` it speaks as the checkpoints `DIR/OuteTTS-0.2-500M` and `DIR/OuteTTS-0.3-500M` through the codec
`DIR/interface/decoder/decoder_model.pt` instead, and writes `speech.json` beside each for the `speech_published` test.

`--package` is an unpacked `outetts` 0.3.3, the last release that writes 0.2's prompt too, and `--chunking` is
`outetts/utils/chunking.py` of a later checkout. Read them first: they run as you.

usage: outetts_tiny_reference.py --package DIR --chunking FILE [--published DIR]
"""

import argparse
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

sys.dont_write_bytecode = True

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from speech_reference import draw, fan_in_scale, patched, rounded

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "crates/inference/tests/fixtures/outetts_tiny"
VOICES = ROOT / "crates/inference-models-speech/src/outetts/voices"
STRIDE = 97
PUBLISHED_STRIDE = 997
KEPT_LOGITS = 211
# the least a mistake may move the largest logit or sample, as a part of it
VISIBLE = 0.05
# the approximate GELU is never further off than a thousandth: it shows against the CPU's rounding alone
SUBTLE, SUBTLY_VISIBLE = "the approximate GELU", 3e-4
MARKS = ["<|im_start|>", "<|im_end|>", "<|text_start|>", "<|text_end|>", "<|audio_start|>", "<|audio_end|>",
         "<|code_start|>", "<|code_end|>", "<|text_sep|>"]
MARKS_3 = ["<|space|>", "<|period|>", "<|exclamation_mark|>", "<|question_mark|>", "<|comma|>", "<|double_quote|>"]
CODES = 4100
TIMES = 1001
LAYERS = 2
CONFIG = {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"], "hidden_size": 64, "intermediate_size": 96,
          "num_hidden_layers": LAYERS, "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 5376,
          "max_position_embeddings": 32768, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "hidden_act": "silu",
          "tie_word_embeddings": True}
BACKBONE = {"input_channels": 16, "dim": 64, "intermediate_dim": 96, "num_layers": 2, "adanorm_num_embeddings": 4}
HEAD = {"dim": 64, "n_fft": 1280, "hop_length": 320, "padding": "same"}
ENGLISH = ["The tide turns at noon.", "Platform 4, 17:45 - is this seat taken?", "It costs $5.50, or 1,234 (50% off)!",
           "state-of-the-art, don't  you\nthink", "No. 101; 1000001 boats, 1100 or 20 of them: 007?"]
TEXTS = {"2": ENGLISH,
         "3": [*ENGLISH, "\"Boats?\" said Dr. Low; wait... what?!",
               "L'\u00e9t\u00e9 \u00e0 Paris, d\u00e9j\u00e0 vu: \u00e7a va\u00a0? O\u00f9 est la cl\u00e9, ma s\u0153ur\u00a0!",
               "Gr\u00f6\u00dfe \u00fcber Stra\u00dfe, \u201eHallo\u201c sagte er \u2013 3,5 km.", "He said \"no.\" (Yes), and: \"why?\" - \"so!\"", "\u00bfQu\u00e9? \u00a1Hola! It is 21\u00b0, 5 \u20ac \u00f8re.",
               "\u201cSo\u201d ! \u201eGut\u201c & ... \u00aboui\u00bb \u2026 a.m. ...- no ,? (yes)"]}
LONG = ("The harbor woke slowly. Three boats left before dawn, and only two of them came back before the storm did; the "
        "third was found a week later, a mile up the coast, with its sail neatly folded. Nobody asked why! ")
CHUNKED = ["One two three.", LONG, LONG * 2 + "And then", "word " * 75 + "end.", "a b c. " * 13 + "one " * 25 + "end. Yes",
           "Is it\u2026 half \u00bd? No"]
SAID = {"2": [{"text": "The tide turns.", "voice": "en_male_1", "tokens": 30}],
        "3": [{"text": "Boats, at noon!", "voice": "en_female_1", "tokens": 30}]}
PUBLISHED = {
    "2": [{"text": "The tide turns at noon.", "voice": "en_male_1"},
          {"text": "Platform 4, 17:45 - is this seat taken? It costs $5, or 20% less after 9.", "voice": "en_female_1"},
          {"text": LONG, "voice": "en_male_3"}],
    "3": [{"text": "The tide turns at noon.", "voice": "en_male_1"},
          {"text": "Platform 4, 17:45 - is this seat taken? It costs $5, or 20% less after 9.", "voice": "en_female_1"},
          {"text": LONG, "voice": "en_male_2"},
          {"text": "Trois bateaux ont laiss\u00e9 le port avant l'aube, deux seulement sont revenus.", "voice": "fr_male_1"},
          {"text": "Drei Boote lagen am Morgen im Hafen, bis der Sturm begann.", "voice": "de_male_1"}]}
# greedy speech that has not ended by here never does
PUBLISHED_TOKENS = 1200


def added(version):
    codes = [f"<|{i}|>" for i in range(CODES)]
    times = [f"<|t_{i / 100:.2f}|>" for i in range(TIMES)]
    return MARKS + codes + times + (MARKS_3 if version == "3" else [])


def byte_tokenizer():
    from tokenizers.pre_tokenizers import ByteLevel

    level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True}
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
            "pre_tokenizer": level, "post_processor": None, "decoder": level,
            "model": {"type": "BPE", "vocab": {c: i for i, c in enumerate(sorted(ByteLevel.alphabet()))}, "merges": []}}


def with_added(tokenizer, version):
    first = len(tokenizer["model"]["vocab"])
    return tokenizer | {"added_tokens": [
        {"id": first + i, "content": token, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
         "special": True} for i, token in enumerate(added(version))]}


def package(directory, chunking):
    """The package's parts by themselves: its own `__init__` loads every backend."""
    for name in ["outetts", "outetts.version", "outetts.version.v1", "outetts.version.v2"]:
        module = types.ModuleType(name)
        module.__path__ = [str(Path(directory, *name.split(".")))]
        sys.modules[name] = module
    sys.path.insert(0, str(Path(directory, "outetts/wav_tokenizer")))
    decoder = types.ModuleType("decoder")
    decoder.__path__ = [str(Path(directory, "outetts/wav_tokenizer/decoder"))]
    sys.modules["decoder"] = decoder
    spec = importlib.util.spec_from_file_location("chunking", chunking)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.chunk_text


def lm_scale(name, shape):
    if name.endswith("norm.weight") or "layernorm" in name:
        return 1.5
    if "embed_tokens" in name:
        return 0.3
    if name.endswith("bias"):
        return 0.5
    return fan_in_scale(shape, 2.0)


def codec_scale(name, shape):
    if name.endswith("head.out.bias"):
        return 3.0
    if name.endswith("gamma"):
        return 6.0
    if name.endswith(("scale.weight", "codebook_weights", "norm.weight", "norm1.weight", "norm2.weight", "net.5.weight")):
        return 1.5
    if name.endswith(("bias", "shift.weight")):
        return 0.3
    return fan_in_scale(shape, 2.0)


class Codec:
    def __init__(self, backbone, head, weights):
        from decoder.heads import ISTFTHead
        from decoder.models import VocosBackbone

        self.backbone = VocosBackbone(**backbone).eval()
        self.head = ISTFTHead(**head).eval()
        self.codebook = weights["codebook_weights"]
        for part, module in [("backbone.", self.backbone), ("head.", self.head)]:
            own = {k.removeprefix(part): v for k, v in weights.items() if k.startswith(part)}
            missing, extra = module.load_state_dict(own, strict=False)
            assert missing in ([], ["istft.window"]) and not extra, (missing, extra)

    @torch.inference_mode()
    def decode(self, codes, bandwidth=0):
        features = torch.nn.functional.embedding(torch.tensor([codes]), self.codebook).transpose(1, 2)
        return self.head(self.backbone(features, bandwidth_id=torch.tensor([bandwidth])))[0]


class Reference:
    def __init__(self, version, directory, model):
        self.version, self.model = version, model.eval()
        self.voices = json.loads((VOICES / f"0.{version}.json").read_text())
        if version == "2":
            from outetts.version.v1.prompt_processor import PromptProcessor

            self.processor = PromptProcessor(str(directory), ["en"])
        else:
            from outetts.version.v2.prompt_processor import PromptProcessor

            self.processor = PromptProcessor(str(directory))
        self.tokenizer = self.processor.tokenizer

    def words(self, text):
        if self.version == "2":
            return [[word, ""] for word in self.processor.process_text(text, "en")]
        words = self.processor.text_processor.process_text(text)
        assert not any(word["before"] for word in words)
        return [[word["word"], "".join(word["after"])] for word in words]

    def prompt(self, text, voice):
        voice = self.voices[voice]
        if self.version == "2":
            text = self.processor.get_completion_prompt(text, "en", voice | {"language": "en"})
        else:
            text = self.processor.get_completion_prompt(text, None, voice)
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.inference_mode()
    def greedy(self, prompt, most):
        """The tokens up to the end, and the unpenalized logits they were taken from."""
        out = self.model.generate(torch.tensor([prompt]), max_new_tokens=most, do_sample=False, repetition_penalty=1.1,
                                  output_logits=True, return_dict_in_generate=True)
        said = out.sequences[0, len(prompt):].tolist()
        ended = said[-1] == self.model.generation_config.eos_token_id
        return said[:-1] if ended else said, ended, torch.stack(out.logits)[:, 0]


def speak(reference, codec, chunk_text, said, stride, most):
    # by the token, so few of a long text's logits are kept
    kept = lambda logits: [rounded(row, KEPT_LOGITS if stride == STRIDE else 9973) for row in logits]
    parts, codes = [], []
    for chunk in chunk_text(said["text"]):
        prompt = reference.prompt(chunk, said["voice"])
        tokens, ended, logits = reference.greedy(prompt, most)
        found = [c for c in reference.processor.extract_audio_from_tokens(tokens) if c < len(codec.codebook)]
        codes += found
        parts.append({"text": chunk, "prompt": prompt, "tokens": tokens, "ended": ended, "logits": kept(logits)})
    samples = codec.decode(codes)
    print(f"{said['text'][:40]!r}: {[(len(p['prompt']), len(p['tokens']), p['ended']) for p in parts]} tokens, "
          f"up to {samples.abs().max():.3f}")
    return {k: said[k] for k in ("text", "voice")} | {"parts": parts, "stride": stride, "samples": rounded(samples, stride)}


def mistakes(reference, codec, said):
    from decoder.models import AttnBlock

    prompt, tokens = said["parts"][0]["prompt"], said["parts"][0]["tokens"]
    codes = [c for c in reference.processor.extract_audio_from_tokens(tokens) if c < len(codec.codebook)]
    right = codec.decode(codes)
    off = lambda wrong, right: round(((wrong - right).abs().max() / right.abs().max()).item(), 6)
    wrong = {"the norms of another bandwidth": off(codec.decode(codes, 1), right)}
    with patched(AttnBlock, "forward", lambda self, x: x):
        wrong["no attention in the codec"] = off(codec.decode(codes), right)
    with patched(torch.nn.GELU, "forward", lambda self, x: torch.nn.functional.gelu(x, approximate="tanh")):
        wrong[SUBTLE] = off(codec.decode(codes), right)
    with patched(torch, "clip", lambda x, max: x):
        wrong["magnitudes left as they are"] = off(codec.decode(codes), right)
    cos = torch.cos
    # what Kokoro's inverse STFT does: the angle's sine in its place
    sin = torch.sin
    with patched(torch, "cos", lambda x: cos(sin(x))), patched(torch, "sin", lambda x: sin(sin(x))):
        wrong["the sine of the phase"] = off(codec.decode(codes), right)

    def last(ids):
        with torch.inference_mode():
            return reference.model(torch.tensor([ids])).logits[0, -1]

    expected = last(prompt)
    wrong["no line after the audio's start"] = off(last(prompt[:-1]), expected)
    rotary = reference.model.model.rotary_emb
    with patched(rotary, "inv_freq", torch.ones(1) / 10000.0 ** (torch.arange(0, 32, 2) / 32)):
        wrong["another rotary base"] = off(last(prompt), expected)
    return wrong


def written(directory, config, tokenizer, version):
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "tokenizer.json").write_text(json.dumps(with_added(tokenizer, version)))
    (directory / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}))


def tiny(chunk_text):
    tokenizer = byte_tokenizer()
    from decoder.heads import ISTFTHead
    from decoder.models import VocosBackbone

    parts = {"backbone": VocosBackbone(**BACKBONE), "head": ISTFTHead(**HEAD)}
    shapes = {f"{part}.{name}": tuple(p.shape) for part, module in parts.items() for name, p in module.named_parameters()}
    shapes["codebook_weights"] = (4096, BACKBONE["input_channels"])
    listed, drawn = draw({name: (shape, codec_scale(name, shape)) for name, shape in shapes.items()}, 5000)
    codec = Codec(BACKBONE, HEAD, drawn)
    golden = {"codec": listed, "chunks": [[text, chunk_text(text)] for text in CHUNKED], "models": {}, "wrong": {}}
    first = len(tokenizer["model"]["vocab"])
    with tempfile.TemporaryDirectory() as root:
        for version, seed in [("2", 1000), ("3", 2000)]:
            end = first + added(version).index("<|im_end|>")
            config = CONFIG | {"eos_token_id": end, "bos_token_id": first}
            written(Path(root, version), config, tokenizer, version)
            model = Qwen2ForCausalLM(Qwen2Config(**config)).float()
            shapes = {name: (tuple(p.shape), lm_scale(name, p.shape)) for name, p in model.named_parameters()}
            weights, state = draw(shapes, seed)
            model.load_state_dict(state | {"lm_head.weight": state["model.embed_tokens.weight"]})
            model.generation_config.eos_token_id = model.generation_config.pad_token_id = end
            reference = Reference(version, Path(root, version), model)
            said = [speak(reference, codec, chunk_text, said, STRIDE, said["tokens"]) for said in SAID[version]]
            golden["models"][version] = {
                "config": config, "weights": weights, "said": said,
                "words": [[text, reference.words(text)] for text in TEXTS[version]]}
            for mistake, by in mistakes(reference, codec, said[0]).items():
                golden["wrong"][f"{mistake}, 0.{version}"] = by
    print(json.dumps(golden["wrong"], indent=1))
    hidden = {k: v for k, v in golden["wrong"].items() if v < (SUBTLY_VISIBLE if SUBTLE in k else VISIBLE)}
    assert not hidden, f"too small to see: {hidden}"
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "tokenizer.json").write_text(json.dumps(tokenizer, separators=(",", ":")) + "\n")
    (FIXTURES / "golden.json").write_text(json.dumps(golden, separators=(",", ":")) + "\n")


def published(root, chunk_text):
    weights = torch.load(root / "interface/decoder/decoder_model.pt", map_location="cpu", weights_only=True)["model_state_dict"]
    config = json.loads((root / "interface/decoder/config.json").read_text())
    codec = Codec(config["backbone_config"], config["head_config"], weights)
    for version, texts in PUBLISHED.items():
        directory = root / f"OuteTTS-0.{version}-500M"
        model = Qwen2ForCausalLM.from_pretrained(directory, dtype=torch.float32)
        reference = Reference(version, directory, model)
        said = [speak(reference, codec, chunk_text, said, PUBLISHED_STRIDE, PUBLISHED_TOKENS) for said in texts]
        (directory / "speech.json").write_text(json.dumps({"said": said}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", required=True)
    parser.add_argument("--chunking", required=True)
    parser.add_argument("--published", type=Path)
    args = parser.parse_args()
    chunk_text = package(args.package, args.chunking)
    if args.published:
        published(args.published, chunk_text)
    else:
        tiny(chunk_text)


if __name__ == "__main__":
    main()
