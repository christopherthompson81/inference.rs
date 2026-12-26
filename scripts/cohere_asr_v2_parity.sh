#!/usr/bin/env bash
# Parity check of our Cohere Transcribe 2 against transformers on the release's 28 public clips, two in each language:
# transcripts and word times in both modes, and the human transcripts aligned.
#
# Usage: scripts/cohere_asr_v2_reference.py <checkpoint dir> <reference dir> [--join 4 --languages en ja ar]
#        scripts/cohere_asr_v2_parity.sh <checkpoint dir | file.gguf> <reference dir> [example options]
#
# The options are the example's, such as --cpu, --dtype bf16, --max-differing 3. In f32 every transcript matches and
# every word time does to its 10 ms frame. The release's own answers (<checkpoint dir>/tests as the reference dir) were
# made with the feature extractor's dither, which moves a few. Needs CUDA unless --cpu is given.
set -euo pipefail
cd "$(dirname "$0")/.."

model=$1
reference=$2
shift 2
cargo build -q -p inference-models-speech --example cohere_asr_v2_parity --features cuda
target/debug/examples/cohere_asr_v2_parity --model "$model" --samples "$reference/samples.json" "$@"
