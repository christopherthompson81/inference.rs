#!/usr/bin/env bash
# Deep checks on real checkpoints, run on request rather than by local_ci.sh: parity with recorded reference outputs
# (PaddleOCR-VL against transformers, IQ4_XS against llama.cpp) and end-to-end runs on real weights (Qwen3.5 MTP
# drafting, FLUX image generation, LFM2 encoders and speech, OmniVoice, Pocket TTS, Phonon, Chatterbox, OuteTTS, VoxCPM2,
# ZONOS3, Fish Audio S2, YuE2, MiniMax-Music3, layout detection through the C ABI). Each test skips unless its INFERENCE_TEST_* path is set in ~/.cargo/config.toml
# [env]; the set is the `deep` profile in .config/nextest.toml.
# --metal-bounds (macOS) needs no checkpoint: it runs the kernel crates' tests and the Metal model matrix under Metal's
# own validation, and fails on a kernel that goes past a buffer or on a wrong use of the API (scripts/metal_bounds.py).
# A test name after it narrows the run.
#
# Usage: scripts/deep_checks.sh [--metal-bounds] [nextest args...]   (e.g. `-E 'test(/^qwen3_5_mtp::/)'` to narrow)
set -euo pipefail
cd "$(dirname "$0")/.."

metal_bounds() {
    local packages=(-p inference-tensor -p inference-quant -p inference-paged-attn -p inference-nn -p inference)
    # the model tests beside the matrix here run kernels it does not; the other ones run no more
    local tests='(not package(inference) & not test(/cpu_.*matrix_matches_its_gap_list$/))
        | (package(inference) & test(/^model_matrix::(.*::)?metal_|^qwen3_5_text_tiny::metal_|^qwen4exp_text_tiny::.*metal|^engine_recovery_tiny::.*metal/))'
    local run=(cargo nextest run --profile metal --features metal "${packages[@]}") reports status=0
    "${run[@]}" --no-run
    reports=$(mktemp -d)
    # shellcheck disable=SC2064
    trap "rm -rf '$reports'" EXIT
    export CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER="$PWD/scripts/metal_bounds.py"
    # the kernels that go past their buffers on purpose: a run that cannot see them says nothing about the others
    INFERENCE_METAL_BOUNDS_EXPECT=1 "${run[@]}" --run-ignored only -E 'test(/::one_element_past_the_end/)'
    # the quantized op matrix alone holds 6 GB under shader validation, so few run at once
    INFERENCE_RS_REQUIRE_PAGED_ATTN=1 INFERENCE_METAL_BOUNDS_REPORTS=$reports "${run[@]}" --no-fail-fast -j 4 -E "$tests" "$@" || status=$?
    scripts/metal_bounds.py --summary "$reports"
    return $status
}
if [[ ${1:-} == --metal-bounds ]]; then
    shift
    metal_bounds "$@"
    exit
fi

# the CUDA build is what most of these check; without a toolkit they run on the CPU, where the GPU-only ones skip
features=()
if command -v nvcc >/dev/null 2>&1; then
    features=(--features cuda)
fi
cargo nextest run --no-fail-fast --profile deep "${features[@]}" --workspace --lib --bins --tests "$@"
