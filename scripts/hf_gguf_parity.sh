#!/usr/bin/env bash
# One-off parity check of the native HF-to-GGUF converter against llama.cpp's `convert_hf_to_gguf.py`: converts each
# checkpoint with both and compares metadata (order, types, values) and every tensor's name, type, dims and bytes,
# leaving out the model-card `general.*` keys llama.cpp takes from a README.
# Not part of local_ci.sh: it needs a llama.cpp checkout with its Python requirements, and verifies an adoption once.
#
# Usage: scripts/hf_gguf_parity.sh <llama.cpp dir> <tokenizer checkpoint> [checkpoint...]
#   tokenizer checkpoint  a real checkpoint whose tokenizer llama.cpp's table knows: the tiny checkpoints
#                         (scripts/hf_gguf_tiny.py, one per Nemotron-H variant) take its tokenizer and config fields
#   checkpoint            real checkpoints to compare as well (they need room for two float GGUFs)
set -euo pipefail

if [[ $# -lt 2 ]]; then
    sed -n '7,10p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
llama=$(realpath "$1")
tokenizer=$(realpath "$2")
shift 2
[[ -f $llama/convert_hf_to_gguf.py ]] || { echo "no convert_hf_to_gguf.py in $llama" >&2; exit 2; }
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

# the CLI as scripts/build_cli.sh builds it; INFERENCE_CLI_FEATURES (e.g. cuda) reuses a build of those features
"$root/scripts/build_cli.sh" "${INFERENCE_CLI_FEATURES:-}" >/dev/null
inference=$root/target/debug/inference

python3 "$root/scripts/hf_gguf_tiny.py" "$tokenizer" "$work/tiny" >/dev/null
checkpoints=("$work"/tiny/*/ "$@")
failed=0
for checkpoint in "${checkpoints[@]}"; do
    checkpoint=${checkpoint%/}
    name=$(basename "$checkpoint")
    python3 "$llama/convert_hf_to_gguf.py" "$checkpoint" --outfile "$work/$name.ref.gguf" >"$work/$name.ref.log" 2>&1 \
        || { echo "$name: llama.cpp's converter failed, see its log:"; tail -n 5 "$work/$name.ref.log"; failed=1; continue; }
    "$inference" quantize gguf --checkpoint "$checkpoint" -o "$work/$name.gguf" --cpu >"$work/$name.log" 2>&1 \
        || { echo "$name: the native converter failed:"; tail -n 5 "$work/$name.log"; failed=1; continue; }
    echo "== $name"
    python3 "$root/scripts/hf_gguf_compare.py" "$work/$name.ref.gguf" "$work/$name.gguf" || failed=1
    rm -f -- "$work/$name.ref.gguf" "$work/$name.gguf"
done
exit $failed
