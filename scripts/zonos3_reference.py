#!/usr/bin/env python3
"""Regenerates tests/fixtures/zonos3_tiny, what a tiny ZONOS3-Mini with drawn weights says.

Hugging Face Transformers' `Zonos3MiniForConditionalGeneration` and `ZacModel` load checkpoints in the published layout,
shrunk, with weights drawn from `speech_reference.noise`. The fixture keeps their names, shapes and scales, a small
tokenizer, and goldens of each part (a clip's speaker embedding, its latents and codes, the codec's decoder) and of whole
utterances of the likeliest codes: the prompt's ids, the logits of each frame, the frames and the samples. It fails when a
mistake from `mistakes` would be too small to see.

With `--published DIR CODEC` it speaks as the real checkpoints instead, in f32, and writes `DIR/speech.json` for the
`speech_published` test; `--clip WAV` is a voice to clone there.

It needs a Transformers with `zonos3_mini` (5.28), torchaudio and soundfile.

usage: zonos3_reference.py [--published DIR CODEC --clip WAV]
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from safetensors.torch import load_file, save_file

from speech_reference import clip, draw, fan_in_scale, noise, patched, rounded

FIXTURES = Path(__file__).resolve().parent.parent / "crates/inference/tests/fixtures/zonos3_tiny"
CONDITIONS = {"loudness": [-24.0, -18.0], "fmax": [9000.0, 16000.0], "speaking_rate": [10.0, 15.0, 20.0]}
MARKS = ["<|zonos_pad|>", "<|zonos_unk|>", "<|zonos_bos|>", "<|zonos_eos|>"]
WORDS = ["the", " tide", " turns", " at", " noon", " boats"]
RATE = 24000
CODEBOOKS, CODES = 4, 64
LATENT, SEMANTIC = 24, 16
CODEC = {
    "sampling_rate": RATE, "frame_rate": 15, "num_codebooks": CODEBOOKS, "codebook_size": CODES, "codebook_dim": 4,
    "latent_size": LATENT, "semantic_hidden_size": SEMANTIC, "semantic_head_intermediate_size": 24,
    "semantic_head_num_layers": 2,
    "decoder_config": {
        "sampling_rate": RATE, "latent_size": LATENT, "upsampling_ratios": [2], "hidden_sizes": [32, 24],
        "depths": [2, 1], "sliding_windows": [20, 40], "head_dim": 8, "mlp_ratio": 2, "head_num_layers": 2,
        "head_intermediate_size": 32, "istft_hop_length": 184, "istft_n_ffts": [368, 1104]},
    "encoder_config": {
        "sampling_rate": RATE, "latent_size": LATENT, "semantic_hidden_size": SEMANTIC, "subsampling_conv_channels": 4,
        "downsampling_ratios": [2, 4], "patch_sizes": [23, 2], "hidden_sizes": [24, 32], "depths": [2, 1],
        "sliding_windows": [20, 10], "head_dim": 8, "mlp_ratio": 2, "chunk_length": 30, "chunk_stride": 15,
        "semantic_chunk_length": 99, "semantic_adapter_intermediate_size": 24, "semantic_adapter_num_layers": 2,
        "semantic_model_config": {
            "model_type": "wav2vec2-bert", "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
            "num_attention_heads": 4, "feature_projection_input_dim": 160, "conv_depthwise_kernel_size": 7,
            "left_max_position_embeddings": 12, "right_max_position_embeddings": 4, "apply_spec_augment": False}},
}
SPEAKER = {
    "num_mel_bins": 16, "in_channels": 4, "hidden_size": 16, "num_attention_heads": 2, "num_experts": 3,
    "bottleneck_size": 8, "embedding_size": 12, "num_conv_pos_embeddings": 9,
    "stage_block_specs": [[[2, 4, 1, 1, 2]], [[1, 8, 2, 1, 2], [2, 8, 1, 2, 1]]],
}
# at the codec's rate, and no whole number of frames; long enough for a second chunk
CLIP = {"rate": RATE, "seed": 8010, "segments": [[24000, 0.5], [18000, 0.05], [23111, 0.3]]}
TEXTS = ["the tide turns at noon", "boats 17:45 \u00e9\U0001f44b", "a\tb"]
SAID = [
    {"text": "the tide turns at noon"},
    {"text": "boats", "conditions": {"loudness": -20.0, "speaking_rate": 15.0}},
    {"text": "the tide turns", "voice": "embedding"},
    {"text": "at noon", "voice": "codes"},
    {"text": "the boats at noon", "voice": "codes", "guidance": 1.5, "conditions": {"fmax": 20000.0}},
]
# what the published checkpoint's generation config says
SAMPLING = {"silence_prefill_frames": 3, "repetition_penalty": 2.4, "repetition_window": 96, "repetition_codebooks": 6}
MOST = 40
DECODED_FRAMES = 170
STRIDES = [7, 97]
DIVISORS = ("running_var", "alpha")
# the least a mistake may change, as a part of the largest value
VISIBLE = 0.05
PUBLISHED = [
    {"text": "The tide turns at noon, and the boats turn with it."},
    {"text": "\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u53bb\u6d77\u8fb9\u6563\u6b65\u5427\u3002"},
    {"text": "We should be back before the storm.", "conditions": {"speaking_rate": 11.0}},
    {"text": "We should be back before the storm, unless the wind turns.", "voice": "embedding"},
    {"text": "We should be back before the storm, unless the wind turns.", "voice": "codes", "guidance": 1.5},
]
PUBLISHED_MOST = 40
PUBLISHED_STRIDES = [997, 997]


def tokenizer():
    """A byte-level BPE that splits as the published one does, with the control tokens where the model expects them."""
    from tokenizers.pre_tokenizers import ByteLevel

    vocab = {token: i for i, token in enumerate(MARKS)}
    for letter in sorted(ByteLevel.alphabet()):
        vocab[letter] = len(vocab)
    merges = []
    for word in WORDS:
        word = word.replace(" ", "\u0120")
        whole = word[0]
        for letter in word[1:]:
            if whole + letter not in vocab:
                merges.append([whole, letter])
                vocab[whole + letter] = len(vocab)
            whole += letter
    control = ["<|audio|>", "<|speaker|>"]
    for name, edges in CONDITIONS.items():
        control += [f"<|{name}_{bucket}|>" for bucket in [*range(len(edges) + 1), "unknown"]]
    added = [*enumerate(MARKS), *enumerate(control, len(vocab))]
    return {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": token, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for i, token in added],
        "normalizer": {"type": "Replace", "pattern": {"Regex": "\\s*[^\\S ]\\s*"}, "content": " "},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]{2,}[\\r\\n/]*| +(?!\\S)"},
             "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
        "post_processor": None, "decoder": None,
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": merges}}, len(vocab), len(vocab) + len(control)


def model_config(audio_token, vocab):
    return {
        "vocab_size": vocab, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 3,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "max_position_embeddings": 1024,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_num_key_heads": 2,
        "linear_num_value_heads": 2, "moe_intermediate_size": 24, "num_experts": 6, "num_experts_per_tok": 2,
        "moe_latent_size": 16, "layer_types": ["linear_attention", "full_attention", "linear_attention"],
        "mlp_layer_types": ["dense", "sparse", "sparse"], "num_codebooks": CODEBOOKS, "codebook_size": CODES,
        "audio_stream_eos_id": CODES, "audio_stream_bos_id": CODES + 1,
        "condition_bucket_counts": [len(edges) + 1 for edges in CONDITIONS.values()],
        "silence_frame": [11, 22, 33, 44], "final_logit_softcapping": 3.0, "audio_token_id": audio_token,
        "speaker_token_id": audio_token + 1, "speaker_encoder_config": SPEAKER}


def scale(name, shape):
    if name.endswith(("running_var", "norm.weight", "normalization.weight", "layernorm.weight", "alpha")):
        return 1.0
    if name.endswith("mixer.weight"):
        return 0.005
    if "distance_embedding" in name:
        return 3.0
    if "_norm" in name and name.endswith("weight") or name.endswith(("norm1.weight", "norm2.weight")):
        return 1.0
    if name.endswith("layer_scale.scale") or "stage_weights" in name or name.endswith("temperature"):
        return 1.5
    if "embed" in name or "codebook.weight" in name or "queries" in name:
        return 1.0
    if name.endswith("balancing_biases"):
        return 1.0
    if name.endswith("lm_head.weight"):
        return 0.6
    if len(shape) < 2:
        return 0.2
    return fan_in_scale(shape, 1.6)


def redrawn(directory, seed):
    """The checkpoint's weights drawn anew, those that others are divided by kept from 0, and what the fixture lists."""
    path = directory / "model.safetensors"
    kept = {k: v for k, v in load_file(path).items() if v.is_floating_point()}
    listed, tensors = draw({k: (v.shape, scale(k, v.shape)) for k, v in kept.items()}, seed)
    tensors = {k: v.abs() + 0.5 if k.endswith(DIVISORS) else v for k, v in tensors.items()}
    save_file({k: v.contiguous() for k, v in tensors.items()}, path, metadata={"format": "pt"})
    return listed


def checkpoint(work):
    """The published layout under `work`, and what the fixture lists of its weights."""
    from transformers import (PreTrainedTokenizerFast, ZacConfig, ZacFeatureExtractor, ZacModel, Zonos3MiniConfig,
                              Zonos3MiniFeatureExtractor, Zonos3MiniForConditionalGeneration, Zonos3MiniProcessor)

    written, audio_token, vocab = tokenizer()
    (work / "tokenizer.json").write_text(json.dumps(written))
    codec = work / "ZAC-1"
    ZacModel(ZacConfig(**CODEC)).to(torch.float32).save_pretrained(codec)
    Zonos3MiniForConditionalGeneration(Zonos3MiniConfig(**model_config(audio_token, vocab))).save_pretrained(work)
    listed = {"model": redrawn(work, 1), "codec": redrawn(codec, 10001)}
    parts = {
        "feature_extractor": Zonos3MiniFeatureExtractor(feature_size=SPEAKER["num_mel_bins"], sampling_rate=RATE),
        "tokenizer": PreTrainedTokenizerFast(tokenizer_file=str(work / "tokenizer.json"), bos_token="<|zonos_bos|>",
                                             eos_token="<|zonos_eos|>", pad_token="<|zonos_pad|>"),
        "codec_feature_extractor": ZacFeatureExtractor(sampling_rate=RATE, hop_length=RATE // 15, chunk_length=30,
                                                       chunk_stride=15),
        "audio_tokenizer": ZacModel.from_pretrained(codec, dtype=torch.float32)}
    processor = Zonos3MiniProcessor(
        **parts, num_codebooks=CODEBOOKS, audio_stream_eos_id=CODES, audio_stream_bos_id=CODES + 1,
        condition_bucket_counts=[len(edges) + 1 for edges in CONDITIONS.values()], condition_edges=CONDITIONS,
        reference_max_frames=36)
    configs = {
        "model": json.loads((work / "config.json").read_text()),
        "codec": json.loads((codec / "config.json").read_text()),
        "processor": {"condition_edges": CONDITIONS, "reference_max_frames": 36, "headroom_db": processor.headroom_db,
                      "output_limit_dbfs": processor.output_limit_dbfs}}
    return written, configs, listed, processor


class Reference:
    def __init__(self, directory, processor):
        from transformers import Zonos3MiniForConditionalGeneration

        self.model = Zonos3MiniForConditionalGeneration.from_pretrained(directory, dtype=torch.float32).eval()
        for name, value in SAMPLING.items():
            setattr(self.model.generation_config, name, value)
        self.processor = processor
        self.codec = processor.audio_tokenizer.eval()

    def prompt(self, script, clip):
        """What the processor makes of a script."""
        c = script.get("conditions", {})
        named = {name: c.get(name) for name in CONDITIONS}
        conditions = "".join(["<|loudness_unknown|>", "<|fmax_unknown|>", "<|speaking_rate_unknown|>"])
        voice = {"embedding": {"speaker_embeddings": self.embedded(clip)},
                 "codes": {"speaker_audio_codes": [self.codes(clip)]}} if clip is not None else {}
        text = f"{conditions}<|zonos_bos|>{script['text']}<|zonos_eos|>"
        voice = voice[script["voice"]] if script.get("voice") else {}
        return self.processor(text=[("<|audio|>" if voice else "") + text], text_normalization=False,
                              condition_values=named, **voice)

    def ids(self, script):
        plain = {k: v for k, v in script.items() if k != "voice"}
        return self.prompt(plain, None)["input_ids"][0].tolist()

    @torch.no_grad()
    def embedded(self, clip):
        read = self.processor.feature_extractor(clip.numpy(), sampling_rate=self.codec.config.sampling_rate,
                                                return_tensors="pt")
        return self.model.get_speaker_embeddings(read.input_features, read.input_features_mask).speaker_embeddings

    def codes(self, clip):
        return self.processor._process_audio(clip.numpy(), sampling_rate=self.codec.config.sampling_rate)[0]

    @torch.no_grad()
    def latents(self, clip):
        """The first chunk's latents and semantic latents, `(frames, width)`."""
        kept = []
        hook = self.codec.encoder.register_forward_hook(lambda _m, _a, out: kept.append(out))
        self.codes(clip)
        hook.remove()
        return kept[0].acoustic_latents[0].T, kept[0].semantic_latents[0].T

    @torch.no_grad()
    def decode(self, frames):
        return self.codec.decode(frames.T[None]).audio_values[0]

    @torch.no_grad()
    def say(self, script, clip, most):
        """The logits of each frame, both ways when guided, the delayed frames, and the samples."""
        inputs, logits = self.prompt(script, clip), []
        hook = self.model.register_forward_hook(lambda _m, _a, out: logits.append(out.logits[:, -1].float().clone()))
        out = self.model.generate(**inputs, do_sample=False, max_new_tokens=most, return_dict_in_generate=True,
                                  guidance_scale=script.get("guidance"))
        hook.remove()
        rows = out.audio_sequences[0]
        rows = rows[len(rows) - len(logits):]
        return {"logits": torch.stack(logits), "rows": rows,
                "samples": self.processor.decode(out.audio_sequences, out.sequences)[0]}


def moved(a, b):
    return 1.0 if a.shape != b.shape else ((a - b).abs().max() / b.abs().max()).item()


def golden(reference, clip, scripts, most, strides):
    said = []
    for script in scripts:
        out = reference.say(script, clip, most)
        logits, rows, samples = out["logits"], out["rows"], out["samples"]
        ends = (rows == reference.model.config.audio_stream_eos_id).any().item()
        print(script["text"][:40], len(rows), "frames, ends", ends, len(samples), "samples up to",
              samples.abs().max().item() if len(samples) else 0, "logits up to", logits.abs().max().item())
        said.append(script | {
            "ids": reference.ids(script), "rows": rows.tolist(), "strides": strides, "len": len(samples),
            "logits": rounded(logits.flatten(), strides[0]), "samples": rounded(samples, strides[1])})
    return said


def mistakes(reference, clip, embedded, latents, codes, frames, speech):
    from transformers.models.zonos3_mini import modeling_zonos3_mini as module

    model, codec, wrong = reference.model, reference.codec, {}
    script = SAID[0]
    # the first frame's logits: what follows a wrong code is another speech
    first = lambda script=script: reference.say(script, clip, 1)["logits"]
    right = first()

    def on_logits(name, target, attribute, value):
        with patched(target, attribute, value):
            wrong[name] = moved(first(), right)

    layers = model.model.layers
    attention, router = layers[1].self_attn, layers[1].mlp.gate
    on_logits("temperatures of one", attention.temperature, "data", torch.ones_like(attention.temperature))
    on_logits("no gate on the heads", attention.g_proj.weight, "data", torch.zeros_like(attention.g_proj.weight))
    biases = router.balancing_biases
    on_logits("experts chosen without their biases", biases, "data", torch.zeros_like(biases))
    residual = module.Zonos3MiniAttentionResidual
    on_logits("the outputs added up", residual, "forward", lambda self, sources, query: sources.sum(0))
    on_logits("the last output alone", residual, "forward", lambda self, sources, query: sources[-1])
    on_logits("no cap on the logits", model.config, "final_logit_softcapping", 1e6)
    silence = model.config.silence_frame
    on_logits("another silence", model.config, "silence_frame", silence[::-1])
    voiced = reference.say(SAID[3], clip, 1)["logits"]
    wrong["no voice"] = moved(first({"text": SAID[3]["text"]}), voiced)
    asked = reference.say(SAID[1], clip, 1)["logits"]
    wrong["the conditions left out"] = moved(first({"text": SAID[1]["text"]}), asked)

    wrong["half the clip, embedded"] = moved(reference.embedded(clip[:len(clip) // 2]), embedded)
    acoustic, semantic = latents
    other = reference.latents(clip.flip(-1))
    wrong["the clip backwards"] = moved(other[0], acoustic)
    wrong["the clip backwards to the teacher"] = moved(other[1], semantic)
    table = codec.encoder.semantic_model.encoder.layers[0].self_attn.distance_embedding.weight
    with patched(table, "data", torch.zeros_like(table)):
        wrong["no distances for the teacher"] = moved(reference.latents(clip)[1], semantic)
    wrong["frames in pieces with nothing kept between them"] = moved(
        torch.cat([reference.decode(piece) for piece in frames.split(150)]), speech)
    mixer = codec.decoder.head.mixer.weight
    with patched(mixer, "data", mixer.data.flip(-1)):
        wrong["the mixer backwards"] = moved(reference.decode(frames), speech)
    head = codec.quantizer.semantic_head
    with patched(type(head), "forward", lambda self, x: self.out_proj(x)):
        wrong["codes read without the semantic head's layers"] = moved(reference.decode(frames), speech)
    return wrong


def published(directory, codec, wav):
    import soundfile
    import torchaudio
    from transformers import AutoProcessor, ZacModel

    processor = AutoProcessor.from_pretrained(directory)
    processor.audio_tokenizer = ZacModel.from_pretrained(codec, dtype=torch.float32)
    reference = Reference(directory, processor)
    samples, rate = soundfile.read(wav, dtype="float32", always_2d=True)
    wanted = reference.codec.config.sampling_rate
    samples = torchaudio.functional.resample(torch.from_numpy(samples).mean(1), rate, wanted)
    said = golden(reference, samples, PUBLISHED, PUBLISHED_MOST, PUBLISHED_STRIDES)
    acoustic, semantic = reference.latents(samples)
    (directory / "speech.json").write_text(json.dumps({
        "clip": {"samples": samples.tolist(), "rate": wanted, "strides": [61, 61],
                 "embedding": rounded(reference.embedded(samples).flatten(), 1),
                 "latents": rounded(acoustic.flatten(), 61), "semantic": rounded(semantic.flatten(), 61),
                 "codes": reference.codes(samples).tolist()},
        "said": said, "most": PUBLISHED_MOST}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--published", type=Path, nargs=2, metavar=("DIR", "CODEC"))
    parser.add_argument("--clip", type=Path)
    args = parser.parse_args()
    if args.published:
        return published(*args.published, args.clip)
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        written, configs, weights, processor = checkpoint(work)
        reference = Reference(work, processor)
        heard = clip(CLIP["segments"], CLIP["seed"])
        embedded, latents, codes = reference.embedded(heard), reference.latents(heard), reference.codes(heard)
        frames = ((noise(8300, (DECODED_FRAMES, CODEBOOKS), 1.0) + 1) / 2 * CODES).long()
        speech = reference.decode(frames)
        said = golden(reference, heard, SAID, MOST, STRIDES)
        wrong = mistakes(reference, heard, embedded, latents, codes, frames, speech)
        ids = [[text, reference.ids({"text": text})] for text in TEXTS]
    print({k: round(v, 3) for k, v in wrong.items()})
    print("embedding up to", embedded.abs().max().item(), "latents up to", [x.abs().max().item() for x in latents],
          "decoded up to", speech.abs().max().item(), "codes", codes.shape, ids)
    acoustic, semantic = latents
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "tokenizer.json").write_text(json.dumps(written, ensure_ascii=True) + "\n")
    (FIXTURES / "golden.json").write_text(json.dumps({
        "configs": configs, "weights": weights["model"], "codec_weights": weights["codec"], "ids": ids, "most": MOST,
        "clip": CLIP | {"strides": [1, 1], "embedding": rounded(embedded.flatten(), 1),
                        "latents": rounded(acoustic.flatten(), 1), "semantic": rounded(semantic.flatten(), 1),
                        "codes": codes.tolist()},
        "decoded": {"frames": frames.tolist(), "stride": STRIDES[1], "samples": rounded(speech, STRIDES[1])},
        "said": said, "wrong": wrong,
    }) + "\n")
    sys.exit("\n".join(f"{name} changes only {by:.3g}" for name, by in wrong.items() if by < VISIBLE) or None)


if __name__ == "__main__":
    main()
