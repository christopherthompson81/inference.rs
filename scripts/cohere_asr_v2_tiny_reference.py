#!/usr/bin/env python3
"""Regenerates crates/inference/tests/fixtures/cohere_asr_v2_tiny, the tiny Cohere Transcribe 2 checkpoint and what
transformers makes of it.

A model of the published shape at toy widths is trained for a few seconds to write invented words over tones, so that its
greedy transcripts end and hang on the clip, the transcript mode and the language. The timing heads stay random but large,
so that a word's place depends on every part of them. The fixture holds the checkpoint under the release's tensor names, the
same weights in both GGUF layouts, and transformers' tensors, transcripts and word times for the clips.

The names and ranks are checked against the published header of `--published`, a downloaded checkpoint directory.

usage: cohere_asr_v2_tiny_reference.py <llama.cpp checkout with cohere_asr_v2> --published DIR
Needs transformers >= 5.27, torchaudio and gguf-py (taken from the checkout).
"""

import argparse
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor, CohereAsrV2Config, CohereAsrV2ForConditionalGeneration

FIXTURE = Path(__file__).resolve().parent.parent / "crates/inference/tests/fixtures/cohere_asr_v2_tiny"
SEED = 20261226
STEPS = 400
RATE = 16_000
WORD = "\u2581"
NI, HON = "\u65e5", "\u672c"
SPECIALS = [
    "<unk>", "<|nospeech|>", "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|startofcontext|>",
    "<|unklang|>", "<|en|>", "<|de|>", "<|ja|>", "<|verbatim|>", "<|clean|>",
]  # fmt: skip
MERGES = [(WORD, "b"), (WORD, "k"), ("o", "m"), (WORD + "b", "o"), ("i", "r"), (WORD + "k", "ir"), (NI, HON)]
LETTERS = [WORD, "b", "o", "m", "i", "r", "k", "K", "u", "1", "2", ".", ",", NI, HON]
# seven encoder blocks, since llama.cpp's converter maps the subsampling's layer numbers by them
MELS, HIDDEN, DECODER = 16, 24, 40
CONFIG = {
    "architectures": ["CohereAsrV2ForConditionalGeneration"],
    "model_type": "cohere_asr_v2",
    "dtype": "float32",
    "encoder_config": {
        "model_type": "cohere_asr_v2_encoder", "hidden_size": HIDDEN, "num_hidden_layers": 7, "num_attention_heads": 4,
        "intermediate_size": 32, "hidden_act": "silu", "attention_bias": False, "mlp_bias": True,
        "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "convolution_bias": True, "conv_kernel_size": 9, "subsampling_factor": 8, "subsampling_conv_channels": 8,
        "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2, "num_mel_bins": MELS,
        "attention_output_bias": True, "feed_forward_residual_scale": 0.5, "qk_norm": True, "subsampling_act": "silu",
    },
    "decoder_config": {
        "model_type": "cohere_asr_v2_decoder", "hidden_size": DECODER, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 48, "hidden_act": "silu",
        "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "attention_bias": False, "mlp_bias": False, "max_position_embeddings": 4096, "pad_token_id": 2,
        "bos_token_id": 4, "eos_token_id": 3, "encoder_hidden_size": HIDDEN,
    },
    "tie_word_embeddings": True, "is_encoder_decoder": True, "pad_token_id": 2, "bos_token_id": 4, "eos_token_id": 3,
}  # fmt: skip
ALIGNMENT = {
    "model_type": "cohere_asr_v2_alignment_head", "word_timestamp_layer": 3, "word_boundary_layer": 5,
    "hidden_size": 16, "kernel_size": 5, "word_boundary_dilations": [1, 2],
}  # fmt: skip
# 4 s chunks cut within their last second, so a few seconds of audio cover chunking
CHUNK_SECONDS, SEARCH_SECONDS = 4, 1
# (name, tones as (start, end, Hz)), seconds; silence between them
CLIPS = {
    "short": (2.3, [(0.2, 0.9, 300.0), (1.2, 2.0, 900.0)]),
    "long": (8.6, [(0.3, 1.4, 500.0), (1.8, 3.3, 1500.0), (3.6, 5.0, 700.0), (5.2, 7.0, 2500.0), (7.4, 8.3, 400.0)]),
}
# what the training writes: one text a chunk
TEXTS = [
    ("short", "en", "verbatim", ["bom, bom kir 12."]),
    ("short", "en", "clean", ["bo Kir."]),
    ("short", None, "verbatim", ["om om bom"]),
    ("long", "de", "verbatim", ["kir bom.", "bo 1.2 ruk", "mok, bom."]),
    ("long", "ja", "verbatim", [f"{NI}{HON}k", f"{HON}{NI}", f"bo{NI}{HON}."]),
]
# transcripts timed over the whole of a clip, as a forced aligner would
ALIGNED = [("long", "en", "Kir bom kir 1.2 bo mok"), ("short", None, f"{NI}{HON}bo{HON}")]


def tone_clip(seconds, tones):
    t = np.arange(round(seconds * RATE)) / RATE
    pcm = np.zeros(len(t))
    for start, end, hz in tones:
        inside = (t >= start) & (t < end)
        pcm[inside] = 0.4 * np.sin(2 * math.pi * hz * t[inside]) * (1 + 0.5 * np.sin(2 * math.pi * 7 * t[inside]))
    return pcm.astype(np.float32)


def empty_charsmap():
    """A SentencePiece character map that maps nothing: its trie's root alone."""
    trie = b"\0" * 1024
    return struct.pack("<I", len(trie)) + trie


def tokenizers(published):
    """The release's two tokenizer files around the toy vocabularies."""
    text = json.loads((published / "tokenizer.json").read_text())
    labels = json.loads((published / "alignment_tokenizer/tokenizer.json").read_text())
    import base64

    charsmap = base64.b64encode(empty_charsmap()).decode()
    for tokenizer in (text, labels):
        for step in tokenizer["normalizer"]["normalizers"]:
            if step["type"] == "Precompiled":
                step["precompiled_charsmap"] = charsmap
    pieces = SPECIALS + ["".join(m) for m in MERGES] + LETTERS
    text["model"]["vocab"] = {piece: i for i, piece in enumerate(pieces)}
    text["model"]["merges"] = [list(m) for m in MERGES]
    special = text["added_tokens"][0]
    text["added_tokens"] = [{**special, "id": i, "content": piece} for i, piece in enumerate(SPECIALS)]
    # the label vocabulary: every piece but the punctuation and what case folding makes of another, the marker last
    known = [p for p in pieces[len(SPECIALS):] if p not in (WORD, ",", "K")]
    known = ["<unk>", *known, WORD]
    labels["model"]["vocab"] = {piece: i for i, piece in enumerate(known)}
    labels["model"]["merges"] = [list(m) for m in MERGES]
    return text, labels, pieces, known


def write_checkpoint(out, published, state=None):
    out.mkdir(parents=True, exist_ok=True)
    (out / "alignment_tokenizer").mkdir(exist_ok=True)
    text, labels, pieces, known = tokenizers(published)
    dump = lambda path, value: path.write_text(json.dumps(value, ensure_ascii=True) + "\n")  # noqa: E731
    dump(out / "tokenizer.json", text)
    dump(out / "alignment_tokenizer/tokenizer.json", labels)
    for name in ("tokenizer_config.json", "alignment_tokenizer/tokenizer_config.json"):
        config = json.loads((published / name).read_text())
        if "extra_special_tokens" in config:
            config["extra_special_tokens"] = [s for s in SPECIALS if s in config["extra_special_tokens"]]
        dump(out / name, config)
    config = {**CONFIG, "vocab_size": len(pieces), "decoder_start_token_id": pieces.index(WORD)}
    config["decoder_config"] = {**config["decoder_config"], "vocab_size": len(pieces)}
    config["alignment_head_config"] = {**ALIGNMENT, "vocab_size": len(known)}
    dump(out / "config.json", config)
    processor = json.loads((published / "processor_config.json").read_text())
    processor["feature_extractor"] |= {
        "feature_size": MELS, "dither": 0.0, "max_audio_clip_s": CHUNK_SECONDS, "overlap_chunk_second": SEARCH_SECONDS,
    }  # fmt: skip
    processor["prompt_slots"]["language"]["values"] = ["de", "en", "ja"]
    dump(out / "processor_config.json", processor)
    generation = json.loads((published / "generation_config.json").read_text())
    dump(out / "generation_config.json", generation | {"decoder_start_token_id": pieces.index(WORD)})
    shutil.copy(published / "chat_template.jinja", out)
    if state is not None:
        save_file(state, out / "model.safetensors", metadata={"format": "pt"})
    return config, pieces, known


def initialize(model):
    """Weights large enough that every part of the model moves its outputs."""
    generator = torch.Generator().manual_seed(SEED)
    noise = lambda p: torch.randn(p.shape, generator=generator)  # noqa: E731
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2:
                p.copy_(noise(p) / math.sqrt(p[0].numel()))
            elif name.endswith("bias"):
                p.copy_(0.1 * noise(p))
            else:
                p.copy_(1 + 0.2 * noise(p))
        for name, b in model.named_buffers():
            if name.endswith("running_mean"):
                b.copy_(0.2 * noise(b))
            elif name.endswith("running_var"):
                b.copy_(0.5 + torch.rand(b.shape, generator=generator))
        for name, p in model.alignment_head.named_parameters():
            p.mul_(3.0 if p.ndim >= 2 else 1.0)


def rows(processor, clip, language, mode):
    return processor.apply_transcription_request(
        [tone_clip(*CLIPS[clip])], language=language, transcript_mode=mode, processor_kwargs={"sampling_rate": RATE}
    )


def train(model, processor):
    batches = []
    for clip, language, mode, texts in TEXTS:
        inputs = rows(processor, clip, language, mode)
        assert len(texts) == len(inputs["input_features"]), (clip, len(inputs["input_features"]))
        for row, text in enumerate(texts):
            frames = int(inputs["attention_mask"][row].sum())
            ids = processor.tokenizer(text, add_special_tokens=False)["input_ids"] + [3]
            assert 0 not in ids, text
            prompt = inputs["decoder_input_ids"][row]
            tokens = torch.cat([prompt, torch.tensor(ids)])[None]
            features = inputs["input_features"][row : row + 1, :frames]
            batches.append((features, tokens, len(prompt)))
    # the batch norm keeps its statistics and the timing heads stay as drawn
    model.eval()
    trained = [p for n, p in model.named_parameters() if "alignment_head" not in n]
    optimizer = torch.optim.Adam(trained, lr=3e-3)
    for step in range(STEPS):
        loss = 0.0
        for features, tokens, prompt in batches:
            logits = model(input_features=features, decoder_input_ids=tokens[:, :-1]).logits
            loss = loss + torch.nn.functional.cross_entropy(logits[0, prompt - 1 :], tokens[0, prompt:])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == STEPS - 1:
            print(f"step {step}: loss {loss.item():.4f}")


def check_names(state, published):
    """Every published tensor's name and rank, layers and widths aside, against the tiny checkpoint's."""
    with open(published / "model.safetensors", "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    layer = lambda name: re.sub(r"\.(layers|heads|blocks)\.\d+\.", r".\1.N.", name)  # noqa: E731
    skipped = ("__metadata__", "preprocessor.")
    theirs = {(layer(n), len(t["shape"])) for n, t in header.items() if not n.startswith(skipped)}
    ours = {(layer(n), t.ndim) for n, t in state.items()}
    assert ours == theirs, (sorted(ours - theirs), sorted(theirs - ours))
    print(f"{len(ours)} distinct tensor names match the published header")


def single_file_name(name):
    """transcribe.cpp's name of a tensor."""
    for pattern, to in [
        (r"^encoder\.layers\.", "enc.blocks."), (r"^encoder\.", "enc."),
        (r"^transf_decoder\._decoder\.encoder_bridge\.", "enc_dec_proj."),
        (r"^transf_decoder\._decoder\.embedding\.token_embedding\.", "dec.embed.token."),
        (r"^transf_decoder\._decoder\.layers\.", "dec.blocks."), (r"^transf_decoder\._decoder\.", "dec."),
        (r"^aux_ctc\.heads\.\d+\.net\.1\.", "ts.ctc."), (r"^aux_ctc\.boundary_head\.sub$", "ts.boundary.subframe_emb"),
        (r"^aux_ctc\.boundary_head\.out\.", "ts.boundary.classifier."), (r"^aux_ctc\.boundary_head\.", "ts.boundary."),
        (r"norm_feed_forward", "norm_ff"), (r"feed_forward", "ff"), (r"norm_self_att", "norm_attn"),
        (r"^(enc\.blocks\.\d+)\.self_attn\.", r"\1.attn."), (r"pointwise_conv", "pointwise"),
        (r"depthwise_conv", "depthwise"), (r"batch_norm", "bn"), (r"\.self_attention\.", ".self_attn."),
        (r"\.cross_attention\.", ".cross_attn."), (r"^(dec\.blocks\.\d+\.\w+_attn\.[qkv])_proj", r"\1"),
        (r"\.o_proj\.", ".out."), (r"\.self_norm\.", ".norm_self."), (r"\.cross_norm\.", ".norm_cross."),
        (r"\.ffn_norm\.", ".norm_ff."),
    ]:  # fmt: skip
        name = re.sub(pattern, to, name)
    return name


def write_single_file(path, state, config, processor, pieces, labels):
    """transcribe.cpp's layout: the tensor names and the keys its converter writes, as far as the model needs them."""
    import gguf

    writer = gguf.GGUFWriter(path, "cohere_v2")
    enc, dec, ts = config["encoder_config"], config["decoder_config"], config["alignment_head_config"]
    fe = processor["feature_extractor"]
    ints = {
        "cohere_v2.encoder": {
            "n_layers": enc["num_hidden_layers"], "d_model": enc["hidden_size"], "n_heads": enc["num_attention_heads"],
            "d_ff": enc["intermediate_size"], "conv_kernel": enc["conv_kernel_size"],
            "subsampling_factor": enc["subsampling_factor"], "subsampling_channels": enc["subsampling_conv_channels"],
            "subsampling_kernel": enc["subsampling_conv_kernel_size"],
            "subsampling_stride": enc["subsampling_conv_stride"], "num_mel_bins": enc["num_mel_bins"],
        },
        "cohere_v2.decoder": {
            "n_layers": dec["num_hidden_layers"], "d_model": dec["hidden_size"], "n_heads": dec["num_attention_heads"],
            "n_kv_heads": dec["num_key_value_heads"], "head_dim": dec["head_dim"], "d_ff": dec["intermediate_size"],
            "vocab_size": len(pieces),
        },
        "cohere_v2.ts": {
            "ctc.layer": ts["word_timestamp_layer"], "ctc.n_classes": ts["vocab_size"],
            "boundary.layer": ts["word_boundary_layer"], "boundary.hidden_size": ts["hidden_size"],
            "boundary.kernel_size": ts["kernel_size"], "window_frames": processor["word_boundary_window_frames"],
            "min_duration_frames": processor["word_boundary_min_duration_frames"],
        },
        "frontend": {
            "num_mels": fe["feature_size"], "sample_rate": fe["sampling_rate"], "n_fft": fe["n_fft"],
            "win_length": fe["win_length"], "hop_length": fe["hop_length"],
        },
    }  # fmt: skip
    for section, values in ints.items():
        for key, value in values.items():
            writer.add_uint32(f"stt.{section}.{key}", value)
    for key, value in {
        "cohere_v2.encoder.ffn_residual_scale": enc["feed_forward_residual_scale"],
        "cohere_v2.encoder.rms_norm_eps": enc["rms_norm_eps"], "cohere_v2.decoder.rms_norm_eps": dec["rms_norm_eps"],
        "cohere_v2.encoder.rope_theta": enc["rope_parameters"]["rope_theta"],
        "cohere_v2.decoder.rope_theta": dec["rope_parameters"]["rope_theta"],
        "cohere_v2.ts.penalty": processor["word_boundary_penalty"], "frontend.pre_emphasis": fe["preemphasis"],
        "cohere_v2.chunk.max_audio_clip_s": fe["max_audio_clip_s"],
        "cohere_v2.chunk.overlap_s": fe["overlap_chunk_second"],
    }.items():  # fmt: skip
        writer.add_float32(f"stt.{key}", float(value))
    int32 = gguf.GGUFValueType.INT32
    array = gguf.GGUFValueType.ARRAY
    writer.add_key_value("stt.cohere_v2.ts.boundary.dilations", ts["word_boundary_dilations"], array, sub_type=int32)
    slots = processor["prompt_slots"]
    writer.add_array("stt.cohere_v2.prompt.languages", slots["language"]["values"])
    writer.add_array("stt.cohere_v2.prompt.transcript_styles", slots["transcript_mode"]["values"])
    writer.add_string("tokenizer.ggml.model", "bpe")
    writer.add_token_list(pieces)
    writer.add_token_types([2] + [3] * (len(SPECIALS) - 1) + [1] * (len(pieces) - len(SPECIALS)))
    writer.add_token_merges([" ".join(m) for m in MERGES])
    writer.add_array("tokenizer.ggml.precompiled_charsmap", empty_charsmap())
    writer.add_array("stt.cohere_v2.ctc.vocab", labels[:-1])
    for name, tensor in state.items():
        if name.endswith("num_batches_tracked"):
            continue
        # 1x1 kernels lose their axis
        if re.search(r"pointwise_conv\d\.weight|\.pw\.weight|net\.1\.weight|boundary_head\.out\.weight", name):
            tensor = tensor.squeeze(2)
        writer.add_tensor(single_file_name(name), (tensor.half() if tensor.ndim > 1 else tensor.float()).numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def words(output):
    return [[chunk["text"], *chunk["timestamp"]] for chunk in output["chunks"]]


def goldens(model, processor):
    tensors, cases = {}, []
    for clip, language, mode, _ in TEXTS:
        inputs = rows(processor, clip, language, mode)
        out = model.generate(**inputs, return_alignment_logits=True)
        index = inputs["audio_chunk_index"]
        timed = processor.align_word_timestamps(
            processor.decode(out.sequences, skip_special_tokens=True), out.alignment_logits, inputs["attention_mask"],
            language=language, audio_chunk_index=index,
        )[0]  # fmt: skip
        text = processor.decode(out.sequences, skip_special_tokens=True, audio_chunk_index=index)[0]
        assert timed["alignment_error"] is None, timed
        cases.append({"clip": clip, "language": language, "mode": mode, "text": text, "words": words(timed)})
        print(cases[-1])
    aligned = []
    for clip, language, text in ALIGNED:
        inputs = rows(processor, clip, language, "verbatim")
        encoded = model.model.encoder(
            inputs["input_features"], attention_mask=inputs["attention_mask"], output_hidden_states=True
        )
        logits = model.get_alignment_logits(encoded, inputs["input_features"], inputs["attention_mask"])
        timed = processor.align_word_timestamps(
            [text], logits, inputs["attention_mask"], language=language, audio_chunk_index=inputs["audio_chunk_index"]
        )[0]
        assert timed["alignment_error"] is None, timed
        aligned.append({"clip": clip, "language": language, "text": text, "words": words(timed)})
        print(aligned[-1])
    clip, language, mode, texts = TEXTS[0]
    inputs = rows(processor, clip, language, mode)
    ids = processor.tokenizer(texts[0], add_special_tokens=False)["input_ids"]
    tokens = torch.cat([inputs["decoder_input_ids"][0], torch.tensor(ids)])[None]
    out = model(**{**inputs, "decoder_input_ids": tokens}, output_hidden_states=True)
    encoded = model.model.encoder(
        inputs["input_features"], attention_mask=inputs["attention_mask"], output_hidden_states=True
    )
    logits = model.get_alignment_logits(encoded, inputs["input_features"], inputs["attention_mask"])
    # the reference pads a masked frame after the clip
    frames = int(inputs["attention_mask"][0].sum())
    tensors["features"] = inputs["input_features"][0, :frames]
    tensors["encoder"] = encoded.last_hidden_state[0]
    tensors["tokens"] = tokens[0]
    tensors["logits"] = out.logits[0]
    tensors["ctc"] = logits.word_timestamp_logits[0]
    tensors["boundaries"] = logits.word_boundary_logits[0, :frames]
    return {"transcripts": cases, "aligned": aligned}, {k: v.contiguous().clone() for k, v in tensors.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("llama_cpp", type=Path)
    parser.add_argument("--published", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.llama_cpp / "gguf-py"))
    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp) / "tiny"
        config, pieces, labels = write_checkpoint(build, args.published)
        model = CohereAsrV2ForConditionalGeneration(CohereAsrV2Config(**config)).float().eval()
        initialize(model)
        processor = AutoProcessor.from_pretrained(build)
        train(model, processor)
        # stored in half precision to keep the fixture small, which the reference then reads
        with torch.no_grad():
            for p in (*model.parameters(), *(b for b in model.buffers() if b.is_floating_point())):
                p.copy_(p.half().float())
        model.save_pretrained(build / "saved")
        state = load_file(build / "saved/model.safetensors")
        # transformers saves its own prefix along
        state = {n.removeprefix("model."): t.half() if t.is_floating_point() else t for n, t in state.items()}
        check_names(state, args.published)

        FIXTURE.mkdir(parents=True, exist_ok=True)
        write_checkpoint(FIXTURE, args.published, state)
        model = CohereAsrV2ForConditionalGeneration.from_pretrained(FIXTURE, dtype=torch.float32, use_kernels=False).eval()
        with torch.no_grad():
            cases, tensors = goldens(model, processor)
        (FIXTURE / "goldens.json").write_text(json.dumps(cases, indent=1, ensure_ascii=True) + "\n")
        save_file(tensors, FIXTURE / "goldens.safetensors")

        settings = json.loads((FIXTURE / "processor_config.json").read_text())
        write_single_file(FIXTURE / "single-file-f16.gguf", state, config, settings, pieces, labels)
        # the converter takes the languages from the model card
        source = Path(tmp) / "source"
        shutil.copytree(FIXTURE, source, ignore=shutil.ignore_patterns("*.gguf", "goldens*"))
        (source / "README.md").write_text("---\nlanguage:\n- de\n- en\n- ja\n---\n")
        convert = [sys.executable, args.llama_cpp / "convert_hf_to_gguf.py", source, "--outtype", "f16", "--outfile"]
        subprocess.run([*convert, FIXTURE / "llama-cpp-f16.gguf"], check=True)
        subprocess.run([*convert, FIXTURE / "mmproj-llama-cpp-f16.gguf", "--mmproj"], check=True)
    for path in sorted(FIXTURE.rglob("*")):
        if path.is_file():
            path.chmod(0o644)
            print(f"{path.stat().st_size:8} {path.relative_to(FIXTURE)}")


if __name__ == "__main__":
    main()
