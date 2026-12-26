#!/usr/bin/env python3
"""Writes a `samples.json` for scripts/cohere_asr_v2_parity.sh, as the release's, from transformers in float32 without the
1e-5 dither the feature extractor adds from torch's generator, which this engine leaves out. The release's clips are taken
as they are, or with `--join N` those of each language are joined, N times over, into one recording past the 35 s a chunk
takes. The human transcripts are aligned over the audio too.

usage: cohere_asr_v2_reference.py CHECKPOINT OUT [--join 3] [--languages en ja] [--device cuda]
Needs transformers >= 5.27, torchaudio and soundfile.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile
import torch
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

RATE = 16_000
NO_SPACE = ("ja", "zh")


def words(output):
    return [[chunk["text"], *chunk["timestamp"]] for chunk in output["chunks"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--languages", nargs="+")
    parser.add_argument("--join", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(args.checkpoint)
    processor.feature_extractor.dither = 0.0
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        args.checkpoint, dtype=torch.float32, use_kernels=False
    )
    model = model.to(args.device).eval()
    samples = json.loads((args.checkpoint / "tests/samples.json").read_text())["samples"]
    args.out.mkdir(parents=True, exist_ok=True)
    written = []
    languages = args.languages or sorted({s["language"] for s in samples})
    if args.join:
        recordings = {f"{lang}-long": [s for s in samples if s["language"] == lang] * args.join for lang in languages}
    else:
        recordings = {s["sample_id"].strip('"'): [s] for s in samples if s["language"] in languages}
    for name, own in recordings.items():
        language = own[0]["language"]
        pcm = np.concatenate(
            [soundfile.read(args.checkpoint / "tests" / s["audio"], dtype="float32")[0] for s in own]
        )
        soundfile.write(args.out / f"{name}.wav", pcm, RATE, subtype="FLOAT")
        text = ("" if language in NO_SPACE else " ").join(s["reference"] for s in own)
        outputs = {}
        for mode in ("verbatim", "clean"):
            inputs = processor.apply_transcription_request([pcm], language=language, transcript_mode=mode)
            index = inputs["audio_chunk_index"]
            inputs = inputs.to(args.device)
            with torch.no_grad():
                out = model.generate(**inputs, return_alignment_logits=True)
            mask = inputs["attention_mask"].cpu()
            timed = processor.align_word_timestamps(
                processor.decode(out.sequences, skip_special_tokens=True), out.alignment_logits, mask,
                language=language, audio_chunk_index=index,
            )[0]  # fmt: skip
            transcript = processor.decode(out.sequences, skip_special_tokens=True, audio_chunk_index=index)[0]
            outputs[mode] = {"transcript": transcript, "words": words(timed)}
        aligned = processor.align_word_timestamps(
            [text], out.alignment_logits, mask, language=language, audio_chunk_index=index
        )[0]
        print(name, len(pcm) / RATE, "s", len(mask), "chunks", timed["alignment_error"], aligned["alignment_error"])
        written.append(
            {
                "sample_id": name, "language": language, "audio": f"{name}.wav", "outputs": outputs,
                "aligned": {"text": text, "words": words(aligned)},
            }  # fmt: skip
        )
    (args.out / "samples.json").write_text(json.dumps({"samples": written}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
