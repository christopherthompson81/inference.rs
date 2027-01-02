#!/usr/bin/env bash
# Canonical local checks with fixed package/feature sets: scripts/local_ci.sh [--lint] [--tests] [--cuda] [--metal]
# [--vulkan] [--gaps] [--slim] [--docs|--docs-all] [--bindings] [--size|--size-update] [--filter=EXPR]. Real-checkpoint
# tests are not run here: scripts/deep_checks.sh runs them on request.
# --metal is the macOS counterpart of --cuda: the metal-only code paths are invisible to a CPU or CUDA lint.
# --vulkan lints vulkan-kernel-kit, inference-vulkan, inference-tensor and the SDK with the `vulkan` feature and runs the
# Vulkan tests (needs glslc; the GPU tests skip without a device).
# --gaps checks the CUDA and Vulkan gap lists on every GPU model here, the cards side by side: the other modes test one
# card, and a list holds for all of a vendor's. Run it after changing a kernel, a gap list or a limit.
# --slim lints inference-core with no model families and with each family alone, so feature gates stay intact; it is
# skipped when nothing inference-core builds on differs from origin/master.
# With --cuda, the GPU-bound CUDA suite runs in the background while the CPU lint and tests run; the binding tests run
# in the background too, and the slim lint and docs check overlap both, since only cargo needs the build lock. With
# --tests, the --size bundle builds beside the suites too (under its own target/bundle lock).
# --bindings builds libinference_ffi and runs the C# (needs the .NET SDK) and Python binding tests on the tiny checkpoint.
# --docs checks the docs of the crates whose files differ from origin/master (rustdoc is never incremental), not their
# dependents; --docs-all checks every crate. Neither renders HTML; `cargo doc` does.
# --size (Linux) builds the CUDA C ABI library as the wheels do and fails when its file or a large section grew past
# scripts/bundle_size_baseline.json; --size-update rewrites the baseline (commit it with the change that moved it).
# Each passing mode records what it built (target/debug/.ledger, from a no-op replay), and every run deletes what no mode
# recorded in the last LEDGER_DAYS: cargo never removes a variant (another feature set or `-p` selection) itself. A
# build run by hand outside the modes is spared for GRACE_HOURS. --sweep deletes all but the selected modes' artifacts.
# --filter=EXPR narrows the test suites to a nextest filter expression (doctests skipped) while building exactly what
# the full suites build: iterating with `cargo nextest -p ...` builds another variant of every crate it touches.
# Build env (CC/CXX/NVCC) and INFERENCE_TEST_* paths belong in ~/.cargo/config.toml [env]; changing one rebuilds deps.
set -euo pipefail
cd "$(dirname "$0")/.."

lint=0
tests=0
cuda=0
metal=0
vulkan=0
gaps=0
slim=0
docs=0
docs_all=0
bindings=0
size=0
size_update=0
sweep=0
filter=
for arg in "$@"; do
    case $arg in
        --lint) lint=1 ;;
        --tests) tests=1 ;;
        --cuda) cuda=1 ;;
        --metal) metal=1 ;;
        --vulkan) vulkan=1 ;;
        --gaps) gaps=1 ;;
        --slim) slim=1 ;;
        --docs) docs=1 ;;
        --docs-all) docs=1 docs_all=1 ;;
        --bindings) bindings=1 ;;
        --size) size=1 ;;
        --size-update) size=1 size_update=1 ;;
        --sweep) sweep=1 ;;
        --filter=*) filter=${arg#--filter=} ;;
        *) echo "unknown option $arg" >&2; exit 2 ;;
    esac
done
[[ $((lint + tests + cuda + metal + vulkan + gaps + slim + docs + bindings + size)) -eq 0 ]] && lint=1 && tests=1

# --examples compile-checks the examples (tests only link the smoke set below); --bins checks bins without dev-deps, like CI.
CLIPPY=(clippy --workspace --bins --tests --examples)
TEST_TARGETS=(--workspace --lib --bins --tests)
# examples/rust links only on request (`-p inference-examples --example <name>`); clippy type-checks every example.
SLIM_FAMILIES=("" models-deepseek models-gemma models-llama models-other models-phi models-qwen models-ssm)
# --workspace keeps the tests' feature unification, so the cdylib reuses their artifacts instead of rebuilding deps.
BINDINGS=(build --workspace --lib --example tiny_checkpoint)
CSHARP=bindings/csharp
PYTHON=bindings/python
LEDGER=target/debug/.ledger
LEDGER_DAYS=3
GRACE_HOURS=24
# incremental dirs per crate kept past its recorded units: their names carry no hash a replay reports
INCREMENTAL_SLACK=4
slim_clippy() { cargo clippy -p inference-core -p inference-gguf --lib --tests --no-default-features ${1:+--features inference-core/$1} "${@:2}"; }

if [[ $lint -eq 1 ]]; then
    cargo fmt --all -- --check
    python3 -m unittest discover -s scripts -p "test_*.py" -q
    # CI's typos job; skipped with a note where the binary is missing so lint still runs everywhere.
    if command -v typos > /dev/null; then typos --config .typos.toml; else echo "typos not installed: cargo install typos-cli" >&2; fi
fi
if [[ $tests -eq 1 || $cuda -eq 1 || $metal -eq 1 || $gaps -eq 1 ]] && ! cargo nextest --version > /dev/null 2>&1; then
    # nextest runs each test in its own process (CUDA tests stop sharing a context) and schedules nextest.toml groups
    platform=linux; [[ $OSTYPE == darwin* ]] && platform=mac
    echo "cargo-nextest is required: curl -LsSf https://get.nexte.st/latest/$platform | tar zxf - -C ~/.cargo/bin" >&2
    exit 2
fi
# Idle pool workers park soon: while more test processes run than cores, a worker's spin takes another test's time.
export CANDLE_BARRIER_POOL_SPIN_LIMIT=${CANDLE_BARRIER_POOL_SPIN_LIMIT:-1000}
cpus=$(nproc 2> /dev/null || sysctl -n hw.ncpu 2> /dev/null || echo 4)
half_cpus=$((cpus > 1 ? cpus / 2 : 1))
# Per-test compute threads: keeps candle/barrier/rayon pools from multiplying by nextest's process count (and turns off
# smt_gemm_pool) without throttling build.rs kernel compiles, which run under --no-run before nextest().
test_rayon_threads=${RAYON_NUM_THREADS:-2}
# RLIMIT_NPROC counts every process the user runs, the llama_tiny ones read the device's free memory (which the Vulkan
# suite moves on the same GPU), and multi-GPU tests need every GPU visible, so these never share a partitioned run.
ALONE='(package(inference-sandbox) & test(rlimit_nproc_caps_processes))
    | (package(inference) & test(/^llama_tiny::(a_cuda_model_reports_its_memory|a_full_device_evicts_the_idle_model|a_removed_cuda_model_frees_its_memory_before_returning)$|^tensor_parallel_tiny::|^eagle3_tiny::a_drafter_drafts_for_a_target_split_across_two_gpus$/))
    | (package(inference-tensor) & test(/a_raw_stream_selects_its_gpu|a_copy_between_gpus_waits/))'
# What the CPU suite beside it covers, left out of the CUDA suite: crates no `cuda` feature reaches, whose test binaries
# are the same files, and heavy tests that load on the CPU alone. Tests of code a CUDA build changes on the CPU stay.
SAME_BINARY='package(inference-protocol) | package(inference-code-exec) | package(inference-sandbox)
    | package(inference-kernel-build) | package(inference-audio) | package(inference-json) | package(inference-mcp)
    | package(inference-xatlas) | package(vulkan-kernel-kit)'
CPU_ONLY="$SAME_BINARY"'
    | test(/cpu_.*_matrix_matches_its_gap_list$/)
    | (package(inference) & test(/^(whisper|reply_formats|silero|in_order|gguf_sweep|uqff_reload)_tiny::/))
    | (package(inference) & test(/^(measure_tiny::a_streamed_measurement_is_the_resident_one|batches_tiny::a_request_is_answered_beside_others_as_alone_[0-3]|isq_tiny::a_model_in_afq_scores_as_its_checkpoint|kept_prefix_tiny::deepseek_v4_kept_prefix_cpu_many_prompts|qwen4exp_text_tiny::flash_next_exact_cpu_gathered_prefill_scores_as_decode|lfm2_audio_reply_tiny::replies_are_what_the_published_code_says|lfm2_audio_mimi_tiny::mimi_replies_are_what_the_published_code_says|lfm3_speech_tiny::(omni|audio)_replies_are_what_the_published_code_says)$/))
    | (package(inference) & test(/^kokoro_tiny::/) & !test(on_the_default_device))
    | (package(inference) & test(/^image_sizes_tiny::/) & !test(a_kept_prefix))
    | (package(inference) & test(/^chatterbox_tiny::(an_audiocpp_package|it_is_detected)|^fish_s2_tiny::it_is_detected/))
    | (package(inference-core) & test(/^vision_models::image_processor_tests::/))
    | (package(inference-cli) & test(/^local_paths::/))
    | (package(inference-quant) & test(/^gguf::iq_quantize::/))'
# a suite's own expression narrowed by --filter; a filter matching none of a suite's tests passes it
narrowed() { if [[ -n $filter ]]; then echo "($1) & ($filter)"; else echo "$1"; fi; }
NO_TESTS=(--no-tests=pass)
cuda_pids=() cuda_logs=() bindings_pid= size_pid= gaps_pids= bindings_log= size_log= tiny=
# each nextest run's failed tests, from the JUnit report nextest.toml has it write, named again at the end
failures=$(mktemp)
# a test binary that dies on a signal leaves a core with systemd-coredump; its threads' stacks are kept from these
run_start=$(date '+%Y-%m-%d %H:%M:%S')
CORES_DIR=target/nextest/cores
nextest() {
    local profile=default status=0 args=("$@") i
    for ((i = 0; i + 1 < ${#args[@]}; i++)); do [[ ${args[i]} == --profile ]] && profile=${args[i + 1]}; done
    local report=target/nextest/$profile/junit.xml
    rm -f -- "$report"
    RAYON_NUM_THREADS=$test_rayon_threads cargo nextest run "$@" || status=$?
    if [[ $status -ne 0 && -f $report ]]; then scripts/junit_failures.py "$report" >> "$failures"; fi
    return $status
}
cleanup() {
    for pid in "${cuda_pids[@]}"; do kill "$pid" 2> /dev/null || true; done
    if [[ -n $bindings_pid ]]; then kill "$bindings_pid" 2> /dev/null || true; fi
    if [[ -n $size_pid ]]; then kill "$size_pid" 2> /dev/null || true; fi
    # shellcheck disable=SC2086
    if [[ -n $gaps_pids ]]; then kill $gaps_pids 2> /dev/null || true; fi
    rm -rf "${cuda_logs[@]}" "$bindings_log" "$size_log" "$tiny" "$failures"
}
# What the wheels bundle: the default model set, fat LTO, stripped, no host-specific codegen (build_wheels.py). Its
# fat LTO runs mostly on one core under target/bundle's own lock, so it builds while the suites run.
# set for the build too: cargo's config may name more archs than the one the baseline is for
if [[ $size -eq 1 && $OSTYPE == linux* ]]; then
    compute_cap=${CUDA_COMPUTE_CAP:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1)}
fi
size_build() { CUDA_COMPUTE_CAP=$compute_cap RUSTFLAGS= cargo build --profile bundle -p inference-ffi --features cuda; }
start_size_build() {
    if [[ $size -eq 1 && -z $size_pid && $OSTYPE == linux* ]]; then
        size_log=$(mktemp)
        size_build > "$size_log" 2>&1 &
        size_pid=$!
    fi
}
trap cleanup EXIT
builds=$((lint + tests + cuda + metal + vulkan + gaps + slim + docs + bindings))
if [[ $builds -gt 0 ]]; then start_size_build; fi
if [[ $cuda -eq 1 ]]; then
    cargo "${CLIPPY[@]}" --features cuda -- -D warnings
    # GPU tests skip themselves without a device
    cargo nextest run --no-run --features cuda "${TEST_TARGETS[@]}"
    # Discover visible CUDA GPUs so multi-GPU hosts can hash-partition the suite across cards.
    cuda_gpus=()
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
        IFS=',' read -ra _devs <<< "$CUDA_VISIBLE_DEVICES"
        for _d in "${_devs[@]}"; do [[ -n $_d && $_d != -1 ]] && cuda_gpus+=("$_d"); done
    elif command -v nvidia-smi > /dev/null 2>&1; then
        mapfile -t cuda_gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader 2> /dev/null || true)
    fi
    if [[ $lint -eq 1 || $tests -eq 1 || $vulkan -eq 1 ]]; then
        # The CUDA suite is GPU-bound, so it runs in the background while the CPU lint and tests use the cores.
        cuda_exclude="not ($ALONE)"
        cuda_only=0
        if [[ $tests -eq 1 ]]; then
            cuda_exclude="not (($ALONE) | ($CPU_ONLY))"
            # The CPU suite already runs the CPU half of dual-device tests (published_tiny, small_vlm_tiny).
            cuda_only=1
        fi
        if [[ ${#cuda_gpus[@]} -gt 1 ]]; then
            ngpus=${#cuda_gpus[@]}
            per_gpu_threads=$(( (half_cpus + ngpus - 1) / ngpus ))
            for ((gi = 0; gi < ngpus; gi++)); do
                log=$(mktemp)
                cuda_logs+=("$log")
                (
                    [[ $cuda_only -eq 1 ]] && export INFERENCE_TEST_CUDA_ONLY=1
                    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${cuda_gpus[gi]}"
                    RAYON_NUM_THREADS=$test_rayon_threads cargo nextest run --no-fail-fast "${NO_TESTS[@]}" \
                        --test-threads "$per_gpu_threads" --profile cuda --features cuda \
                        --partition "hash:$((gi + 1))/$ngpus" "${TEST_TARGETS[@]}" \
                        -E "$(narrowed "$cuda_exclude")"
                ) > "$log" 2>&1 &
                cuda_pids+=("$!")
            done
        else
            log=$(mktemp)
            cuda_logs+=("$log")
            (
                [[ $cuda_only -eq 1 ]] && export INFERENCE_TEST_CUDA_ONLY=1
                nextest --no-fail-fast "${NO_TESTS[@]}" --test-threads "$half_cpus" --profile cuda --features cuda "${TEST_TARGETS[@]}" \
                    -E "$(narrowed "$cuda_exclude")"
            ) > "$log" 2>&1 &
            cuda_pids+=("$!")
        fi
    else
        nextest --no-fail-fast "${NO_TESTS[@]}" --profile cuda --features cuda "${TEST_TARGETS[@]}" \
            -E "$(narrowed "all()")"
    fi
fi
failed=0
if [[ $metal -eq 1 ]]; then
    # Metal and the CPU suite share one chip, so this runs in series rather than beside them like the CUDA suite
    cargo "${CLIPPY[@]}" --features metal -- -D warnings || failed=1
    cargo nextest run --no-run --features metal "${TEST_TARGETS[@]}" || failed=1
    # a test that asks for paged attention fails here rather than passing without it
    INFERENCE_RS_REQUIRE_PAGED_ATTN=1 nextest --no-fail-fast "${NO_TESTS[@]}" --profile metal --features metal "${TEST_TARGETS[@]}" \
        -E "$(narrowed "all()")" || failed=1
fi
VULKAN_PACKAGES=(-p vulkan-kernel-kit -p inference-vulkan -p inference-tensor -p inference-paged-attn -p inference-nn -p inference-drafters -p inference)
VULKAN_FEATURES=vulkan,vulkan-kernel-kit/device-tests
# these compare every device a build has with the reference, under names that do not say Vulkan
VULKAN_MODELS='package(inference) & test(/^(chatterbox|lfm2_audio|lfm2_audio_mimi|lfm2_audio_reply|lfm2_bidirectional|minimax_m3|nemotron_decision|ocr_jev|omnivoice|outetts|phonon|pocket_tts)_tiny::/)'
if [[ $vulkan -eq 1 ]]; then
    # the kit is meant to leave the workspace: it may not depend on an inference crate
    if grep -qE '^inference-' crates/vulkan-kernel-kit/Cargo.toml; then
        echo "crates/vulkan-kernel-kit depends on an inference crate" >&2
        failed=1
    fi
    cargo clippy "${VULKAN_PACKAGES[@]}" --features "$VULKAN_FEATURES" --tests -- -D warnings || failed=1
    cargo nextest run --no-run "${VULKAN_PACKAGES[@]}" --features "$VULKAN_FEATURES" || failed=1
    # an iGPU's tests run a few at a time (nextest's igpu profile); without vulkaninfo, assume one
    vulkan_profile=igpu
    if vulkaninfo --summary 2> /dev/null | grep -q PHYSICAL_DEVICE_TYPE_DISCRETE_GPU; then vulkan_profile=default; fi
    run_vulkan_tests() {
        # after a shader edit each test process would compile the same pipelines at once, every one across every core
        # (load past 200, tests past their timeout): one process fills the pipeline cache first, the rest build on 2 threads.
        # It prunes a cache grown past half its cap, so the rest never find what it wrote past the cap
        VULKAN_KIT_PRUNE_PIPELINE_CACHE=1 nextest "${NO_TESTS[@]}" --profile "$vulkan_profile" "${VULKAN_PACKAGES[@]}" --features "$VULKAN_FEATURES" \
            -E 'package(inference-vulkan) & test(=kernels::tests::every_shader_fits_the_device_shared_memory)' || failed=1
        VULKAN_KIT_BUILD_THREADS=2 nextest --no-fail-fast "${NO_TESTS[@]}" --profile "$vulkan_profile" "${VULKAN_PACKAGES[@]}" --features "$VULKAN_FEATURES" \
            -E "$(narrowed "package(inference-vulkan) | package(vulkan-kernel-kit) | test(vulkan) | ($VULKAN_MODELS)")" || failed=1
    }
    # When CUDA is running in the background, defer Vulkan GPU tests until CUDA finishes so they do not thrash one GPU.
    if [[ ${#cuda_pids[@]} -eq 0 ]]; then run_vulkan_tests; fi
fi
if [[ $lint -eq 1 ]]; then
    cargo "${CLIPPY[@]}" -- -D warnings || failed=1
fi
if [[ $tests -eq 1 ]]; then
    cargo nextest run --no-run "${TEST_TARGETS[@]}"
    if [[ ${#cuda_pids[@]} -gt 0 ]]; then
        nextest --no-fail-fast "${NO_TESTS[@]}" --test-threads "$half_cpus" "${TEST_TARGETS[@]}" -E "$(narrowed "not ($ALONE)")" \
            || failed=1
    else
        nextest --no-fail-fast "${NO_TESTS[@]}" "${TEST_TARGETS[@]}" -E "$(narrowed "all()")" || failed=1
    fi
    # nextest does not run doctests
    if [[ -z $filter ]]; then cargo test --workspace --no-fail-fast --doc || failed=1; fi
fi
# The binding tests and the CUDA suite need no cargo lock, so the slim lint and the docs check run while they do.
if [[ $bindings -eq 1 ]]; then
    cargo "${BINDINGS[@]}"
    tiny=$(mktemp -d)
    target/debug/examples/tiny_checkpoint "$tiny" > /dev/null
    bindings_log=$(mktemp)
    run_binding_tests() {
        # The library just built, not a release build a resolver would prefer
        local native=$PWD/target/debug status=0
        INFERENCE_NATIVE_DIR=$native INFERENCE_TEST_TINY_CHECKPOINT=$tiny \
            python3 -m unittest discover -s "$PYTHON/tests" -t "$PYTHON" || status=1
        # A missing or broken .NET SDK fails the C# tests without skipping the Python ones above
        if dotnet build "$CSHARP/InferenceRs.slnx" -v quiet --disable-build-servers; then
            INFERENCE_NATIVE_DIR=$native dotnet run --project "$CSHARP/tests/InferenceRs.BindingCoverage" --no-build \
                || status=1
            INFERENCE_NATIVE_DIR=$native INFERENCE_TEST_TINY_CHECKPOINT=$tiny \
                dotnet run --project "$CSHARP/tests/InferenceRs.EngineTest" --no-build || status=1
        else
            status=1
        fi
        return $status
    }
    run_binding_tests > "$bindings_log" 2>&1 &
    bindings_pid=$!
fi
# Files that differ from origin/master, committed or not; fails when origin/master is unknown.
changed_since_master() {
    local base
    base=$(git merge-base HEAD origin/master 2> /dev/null) || return 1
    { git diff --name-only --no-renames "$base"; git ls-files --others --exclude-standard; }
}
# Exit 3 means nothing slim lints changed; any other failure, or no origin/master, runs it.
slim_skip=0
if [[ $slim -eq 1 ]] && changed=$(changed_since_master); then
    slim_status=0
    scripts/slim_needed.py <<< "$changed" || slim_status=$?
    if [[ $slim_status -eq 3 ]]; then
        slim_skip=1
        echo "--slim: nothing inference-core builds on differs from master, skipping"
    fi
fi
if [[ $slim -eq 1 && $slim_skip -eq 0 ]]; then
    for family in "${SLIM_FAMILIES[@]}"; do slim_clippy "$family" -- -D warnings || failed=1; done
fi
DOC_TARGETS=()
if [[ $docs -eq 1 ]]; then
    if [[ $docs_all -eq 1 ]]; then
        DOC_TARGETS=(--workspace)
    else
        if ! changed=$(changed_since_master); then
            echo "--docs needs origin/master to diff against; fetch it or pass --docs-all" >&2
            exit 2
        fi
        # An assignment, not `read <<< "$(...)"`, so a failed lookup stops the run instead of documenting nothing
        targets=$(scripts/doc_targets.py <<< "$changed")
        read -ra DOC_TARGETS <<< "$targets"
    fi
fi
# Checks without rendering: each crate's HTML merge takes target/doc's lock, which serialized the rustdoc runs.
doc_build() { RUSTDOCFLAGS="${RUSTDOCFLAGS:-} -D warnings --emit dep-info" cargo doc --no-deps "${DOC_TARGETS[@]}" "$@"; }
if [[ $docs -eq 1 ]]; then
    if [[ ${#DOC_TARGETS[@]} -eq 0 ]]; then
        echo "--docs: no crate differs from master, nothing to document"
    else
        doc_build || failed=1
    fi
fi
if [[ -n $bindings_pid ]]; then
    wait "$bindings_pid" || failed=1
    echo "---- binding tests ----"
    cat "$bindings_log"
fi
if [[ ${#cuda_pids[@]} -gt 0 ]]; then
    for ((gi = 0; gi < ${#cuda_pids[@]}; gi++)); do
        status=0
        wait "${cuda_pids[gi]}" || status=$?
        if [[ ${#cuda_pids[@]} -gt 1 ]]; then
            echo "---- CUDA suite (GPU ${cuda_gpus[gi]}, partition $((gi + 1))/${#cuda_pids[@]}) ----"
        else
            echo "---- CUDA suite ----"
        fi
        cat "${cuda_logs[gi]}"
        if [[ $status -ne 0 ]]; then
            failed=1
            if [[ ${#cuda_pids[@]} -gt 1 ]]; then
                grep -E '^ +(FAIL|TIMEOUT|SIG[A-Z]+) ' "${cuda_logs[gi]}" \
                    | sed -E 's/^ +[A-Z]+ \[[^]]*\] *(\([^)]*\) *)?//' | sort -u >> "$failures" || true
            fi
        fi
    done
    if [[ $vulkan -eq 1 ]]; then run_vulkan_tests; fi
    # Last and alone: it counts every process the user runs, the lint and binding tests above included.
    nextest --no-fail-fast "${NO_TESTS[@]}" --profile cuda --features cuda "${TEST_TARGETS[@]}" \
        -E "$(narrowed "$ALONE")" || failed=1
fi
cuda_pids=() bindings_pid=
GAPS_DIR=target/nextest/gaps
GAPS_THREADS=3
# one card's gap lists on one backend; a log of its own, since concurrent runs of a profile share its JUnit report
gap_run() {
    local label=$1 log="$GAPS_DIR/$1.log" status=0
    shift
    RAYON_NUM_THREADS=$test_rayon_threads cargo nextest run --no-fail-fast "${NO_TESTS[@]}" \
        --success-output immediate --test-threads "$GAPS_THREADS" "$@" > "$log" 2>&1 || status=$?
    # the lists' tables are on every line of the log; print the outcome and the differences
    grep -E '^ +Summary|^error' "$log" | sed "s/^ */$label: /" || true
    [[ $status -eq 0 ]] && return 0
    awk '/the gaps differ from/ { show = 1 } /note: run with|^ *$/ { show = 0 } show' "$log"
    grep -E '^ +(FAIL|TIMEOUT|SIG[A-Z]+) ' "$log" | sed -E "s/^ +([A-Z]+) \\[[^]]*\\] *(\\([^)]*\\) *)?/$label: \\1 /" \
        | sort -u >> "$failures" || true
    echo "$label: the tables are in $log"
    return 1
}
if [[ $gaps -eq 1 ]]; then
    mkdir -p "$GAPS_DIR"
    # vendor:device ids, one a GPU model: two of the same card answer alike
    cuda_cards=$(nvidia-smi --query-gpu=index,pci.device_id --format=csv,noheader 2> /dev/null \
        | awk -F', ' '!seen[$2]++ { print $1, tolower(substr($2, 7, 4) ":" substr($2, 3, 4)) }' || true)
    vulkan_cards=$(vulkaninfo --summary 2> /dev/null \
        | awk '/vendorID/ { v = substr($3, 3) } /deviceID/ { d = substr($3, 3) }
            /deviceType/ && /DISCRETE|INTEGRATED/ && !seen[v d]++ { print v ":" d, (/DISCRETE/ ? "default" : "igpu") }' || true)
    if [[ -z $cuda_cards && -z $vulkan_cards ]]; then
        echo "--gaps: neither nvidia-smi nor vulkaninfo lists a GPU" >&2
        exit 2
    fi
    if [[ -n $cuda_cards ]]; then cargo nextest run --no-run --features cuda "${TEST_TARGETS[@]}"; fi
    if [[ -n $vulkan_cards ]]; then cargo nextest run --no-run "${VULKAN_PACKAGES[@]}" --features "$VULKAN_FEATURES"; fi
    gap_card() {
        local card=$1 index profile status=0
        index=$(awk -v card="$card" '$2 == card { print $1 }' <<< "$cuda_cards")
        profile=$(awk -v card="$card" '$1 == card { print $2 }' <<< "$vulkan_cards")
        if [[ -n $profile ]]; then
            (
                # "!" hides the other devices, which our own order could put first
                export MESA_VK_DEVICE_SELECT="$card!" VULKAN_KIT_BUILD_THREADS=2
                if [[ $(vulkaninfo --summary 2> /dev/null | awk '/deviceID/ { print substr($3, 3); exit }') != "${card#*:}" ]]; then
                    echo "vulkan-${card/:/-}: cannot select the card (Mesa's device-select layer is missing?)" | tee -a "$failures"
                    exit 1
                fi
                gap_run "vulkan-${card/:/-}" --profile "$profile" "${VULKAN_PACKAGES[@]}" --features "$VULKAN_FEATURES" \
                    -E "$(narrowed 'test(/vulkan_.*matrix_matches_its_gap_list$/)')"
            ) || status=1
        fi
        if [[ -n $index ]]; then
            CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$index gap_run "cuda-${card/:/-}" --profile cuda --features cuda \
                "${TEST_TARGETS[@]}" -E "$(narrowed 'test(/cuda_.*matrix_matches_its_gap_list$/)')" || status=1
        fi
        return $status
    }
    echo "---- gap lists ----"
    for card in $({ awk '{ print $2 }' <<< "$cuda_cards"; awk '{ print $1 }' <<< "$vulkan_cards"; } | sort -u); do
        gap_card "$card" &
        gaps_pids="$gaps_pids $!"
    done
    for pid in $gaps_pids; do wait "$pid" || failed=1; done
    gaps_pids=
fi
if [[ -s $failures ]]; then
    echo "---- failed tests ----"
    sort -u "$failures"
fi
# Rare crashes (#1218's heap corruption at exit) are reviewed from the run that hit them: every thread's stack of each
# core this checkout's binaries dumped, saved before coredumpctl's retention drops the core
if command -v coredumpctl > /dev/null; then
    while read -r pid exe; do
        mkdir -p "$CORES_DIR"
        saved="$CORES_DIR/$(date '+%Y%m%d-%H%M%S')-$pid.txt"
        core=$(mktemp)
        # systemd's own trace stops after a few threads, unsymbolized; gdb gives every thread with our frames named
        if coredumpctl --no-pager dump "$pid" -o "$core" > /dev/null 2>&1 && command -v gdb > /dev/null; then
            gdb -q -batch -ex 'set debuginfod enabled off' -ex 'thread apply all bt' "$exe" "$core" > "$saved" 2> /dev/null
        else
            coredumpctl --no-pager info "$pid" > "$saved" 2>&1
        fi
        rm -f -- "$core"
        echo "core of $(basename "$exe") (pid $pid): stacks in $saved, core via coredumpctl dump $pid"
    done < <(coredumpctl --no-pager --no-legend list --since "$run_start" 2> /dev/null \
        | awk -v root="$PWD/target/" 'index($10, root) == 1 { print $5, $10 }')
fi
# A failed run records nothing (a replay would rebuild what failed) and deletes only what live units no longer read:
# renamed codegen units' split debug info and older incremental sessions, which need no replay to find.
if [[ $failed -ne 0 ]]; then
    if [[ $builds -gt 0 ]]; then scripts/sweep_target.py target/debug --superseded || true; fi
    exit 1
fi
if [[ $size -eq 1 ]]; then
    if [[ $OSTYPE != linux* ]]; then echo "--size measures the Linux CUDA library" >&2; exit 2; fi
    # the toolkit decides which kernels build (cuTile from 13.2), so the baseline holds for one; match cargo's [env]
    nvcc_bin=$(python3 -c 'import os, pathlib, sys, tomllib
cfg = pathlib.Path(sys.argv[1])
env = tomllib.loads(cfg.read_text()).get("env", {}) if cfg.is_file() else {}
def get(k):
    e = env.get(k)
    v = e.get("value") if isinstance(e, dict) else e
    force = isinstance(e, dict) and e.get("force", False)
    return (v if force else None) or os.environ.get(k) or v
nvcc = get("NVCC")
if not nvcc and (home := get("CUDA_HOME")):
    cand = pathlib.Path(home) / "bin/nvcc"
    if cand.is_file(): nvcc = str(cand)
print(nvcc or "nvcc")
' "${CARGO_HOME:-$HOME/.cargo}/config.toml" 2> /dev/null || echo nvcc)
    cuda_version=$("$nvcc_bin" --version | grep -o 'release [0-9.]*' | cut -d' ' -f2)
    if [[ -n $size_pid ]]; then
        size_status=0
        wait "$size_pid" || size_status=$?
        size_pid=
        echo "---- bundle build ----"
        cat "$size_log"
        [[ $size_status -eq 0 ]] || exit 1
    else
        size_build
    fi
    size_args=(target/bundle/libinference_ffi.so "$compute_cap" "$cuda_version")
    if [[ $size_update -eq 1 ]]; then size_args+=(--update); fi
    scripts/bundle_size.py "${size_args[@]}"
fi
# --size builds under target/bundle, which the sweep leaves alone
if [[ $builds -gt 0 ]]; then
    # No-op rebuilds of exactly what the modes above built; their JSON names every live artifact. A failed replay would
    # under-report, so it records nothing.
    mkdir -p "$LEDGER"
    recorded=()
    record() {
        local mode=$1
        shift
        if "$@" > "$LEDGER/$mode.json.new"; then
            mv "$LEDGER/$mode.json.new" "$LEDGER/$mode.json"
            recorded+=("$LEDGER/$mode.json")
        else
            rm -f "$LEDGER/$mode.json.new"
        fi
    }
    replay() { cargo "$@" --message-format=json; }
    # clippy's `-- -D warnings` is part of its fingerprint, so the replay passes it too or it rebuilds every lint unit
    lint_replay() { cargo "$@" --message-format=json -- -D warnings; }
    slim_replay() {
        for family in "${SLIM_FAMILIES[@]}"; do slim_clippy "$family" --message-format=json -- -D warnings || return 1; done
    }
    if [[ $lint -eq 1 ]]; then record lint lint_replay "${CLIPPY[@]}"; fi
    if [[ $tests -eq 1 ]]; then record tests replay test --no-run "${TEST_TARGETS[@]}"; fi
    if [[ $cuda -eq 1 ]]; then
        record cuda-lint lint_replay "${CLIPPY[@]}" --features cuda
        record cuda-tests replay test --no-run --features cuda "${TEST_TARGETS[@]}"
    fi
    if [[ $metal -eq 1 ]]; then
        record metal-lint lint_replay "${CLIPPY[@]}" --features metal
        record metal-tests replay test --no-run --features metal "${TEST_TARGETS[@]}"
    fi
    if [[ $gaps -eq 1 ]]; then
        if [[ -n $cuda_cards ]]; then record cuda-tests replay test --no-run --features cuda "${TEST_TARGETS[@]}"; fi
        if [[ -n $vulkan_cards ]]; then
            record vulkan-tests replay test --no-run "${VULKAN_PACKAGES[@]}" --features "$VULKAN_FEATURES"
        fi
    fi
    if [[ $vulkan -eq 1 ]]; then
        record vulkan-lint lint_replay clippy "${VULKAN_PACKAGES[@]}" --features "$VULKAN_FEATURES" --tests
        record vulkan-tests replay test --no-run "${VULKAN_PACKAGES[@]}" --features "$VULKAN_FEATURES"
    fi
    if [[ $slim -eq 1 && $slim_skip -eq 0 ]]; then record slim slim_replay; fi
    if [[ ${#DOC_TARGETS[@]} -gt 0 ]]; then record docs doc_build --message-format=json; fi
    if [[ $bindings -eq 1 ]]; then record bindings replay "${BINDINGS[@]}"; fi
    if [[ $sweep -eq 1 ]]; then
        ledgers=("${recorded[@]}")
        sweep_args=()
    else
        # no mapfile: macOS ships bash 3.2
        ledgers=()
        while IFS= read -r ledger; do ledgers+=("$ledger"); done \
            < <(find "$LEDGER" -name '*.json' -mtime -"$LEDGER_DAYS")
        sweep_args=(--grace-hours "$GRACE_HOURS" --slack "$INCREMENTAL_SLACK")
    fi
    if [[ ${#ledgers[@]} -gt 0 ]]; then
        cat "${ledgers[@]}" | scripts/sweep_target.py target/debug ${sweep_args[@]+"${sweep_args[@]}"} || true
    else
        scripts/sweep_target.py target/debug --superseded || true
    fi
fi
