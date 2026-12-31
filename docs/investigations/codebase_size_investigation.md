# Codebase size investigation

Motivation: `target/debug` settles at ~18.5 GB, and its floor is set by the size of inference-core. The workspace is
520k lines of first-party Rust plus 78k lines of first-party CUDA/C++/Metal. The goal is to find where that size is
duplication or vestigial features, not engine the fork needs.

## Run 1 - 2026-09-25 19:30

Question: where do the lines live?

Command: `wc -l` over `*.rs` per crate and per inference-core module, excluding `target/` and `third_party/`.

Finding:

| crate | lines |
|---|---|
| inference-core | 325,728 |
| inference-quant | 107,042 |
| inference-server-core | 25,126 |
| inference-cli | 17,051 |
| inference-paged-attn | 9,022 |
| inference (SDK) | 8,772 |
| inference-pyo3 | 6,293 |
| inference-layout | 4,540 |
| examples | 3,724 |
| everything else | ~12,000 |

In inference-core: `vision_models/` 84.4k (24 models, gemma4 alone 10.4k), `pipeline/` 58.0k (`loaders/` 21.9k),
`models/` 24.9k (26 text models), `paged_attention/` 17.2k, `cuda/` 16.4k, `gguf/` 14.3k, `speculative/` 9.6k,
`ops/` 8.6k, `xlora_models/` 8.4k. Core and quant together hold 2,106 unit tests.

The shape suggests parallel per-architecture trees: text models, X-LoRA copies, GGUF bindings, vision models with
their own text stacks, and per-model loaders. Four read-only surveys are quantifying the duplication (Run 2).

## Run 2 - 2026-09-25 20:00

Question: how much of the size is duplication, and which features are vestigial for this fork?

Method: four read-only surveys: model code, pipelines and loaders, inference-quant, and a feature inventory. Each
used `wc -l`, `diff -w` over matching regions, grep for call sites and `git log` per path.

### Duplication (no feature loss)

| area | removable | evidence | risk |
|---|---|---|---|
| per-model helpers: AnyMoE layer builders (17 copies), paged/SDPA dispatch (47), `NormalModel` impls (37), RoPE-per-device loop (45) | ~5k | `create_anymoe_layers` bodies are ~119 lines each; `qwen3.rs:226-270` dispatch repeated | low |
| per-arch loaders: `DeviceMappedModelLoader` size math, ISQ regexes (31 copies), config re-parsed 405 times, stub `load_xlora` (16) | ~6-7k | `normal_loaders/llama.rs` 210 lines could be ~15 declarative | low-med |
| Qwen-VL family (2 / 2.5 / 3 / 3-MoE / 3.5-MoE) processors, mod, text, vision | ~5.5k | qwen2_5_vl vs qwen2vl `text.rs` 585/600 lines common | med |
| shared dense GQA decoder for 12 text models (llama, mistral, qwen2/3, smollm3, glm4, hunyuan, starcoder2, phi2/3, gemma/2) | ~4k | pairwise 60-90% common (mistral vs qwen2 627/807) | high (parity per model) |
| vision models re-implementing text stacks: llava_llm, phi3-vision, phi4, gemma3 text | ~3.2k | `llava_llm/mod.rs` says "temporary solution"; base models already expose `forward_embeds` | med |
| inference-quant: ten `mmq_instance_*.cu` differing by one token, dead VectorFP8, duplicated `apply_isq` requantize arms, trait boilerplate | ~4.9k | `vector_fp8_linear_b` has no caller; "HQQ/AFQ/MXFP4 does not support imatrix" string appears 13 times | low |
| same load options in 4 places (CLI `ModelSelected`, TOML selector, pyo3 `Which`, SDK) | ~1.5-2k | pyo3 `Architecture` already drifted (missing `Qwen3_5`) | low |
| normal vs multimodal pipeline mixins, speculative ext, stateless pipelines | ~1.2-1.6k | mixins 31 of ~190 lines differ | med (CUDA graphs) |
| arch enum plumbing (11 touch points per new text arch) | ~0.8k | two identical dispatch matches `normal.rs:510`, `auto.rs:25` | low |
| duplicated SigLIP/CLIP encoders, deepseek2 vs 3, llava 1.5 vs next, misc | ~2.4k | `idefics3/vision.rs` 402/524 common with `siglip.rs` | low-med |

Total: roughly 35-40k lines (~7% of the Rust), all feature-preserving. No dead models: every model is reachable
from a loader.

### Feature weight (every one is upstream code the fork has only renamed or split)

| feature | lines | tests | note |
|---|---|---|---|
| Metal backend | ~30k Rust + 11k shaders | ~0 | only the macOS CI checks it |
| GGUF (core + quant + kernels) | ~42k | 162 | core format, keep |
| GDN / Qwen3-Next | ~24k | 81 | model-specific kernels |
| paged attention | ~26k Rust + 17k kernels | 281 | core |
| LoRA (legacy + dynamic multi-adapter) | ~15k | 109 | |
| cutile (Blackwell) | 14.4k | CI | sm_100+ only |
| tools / agents / skills | ~11k | 120+ | |
| speculative (MTP, DFlash) | 9.6k | 66 | draft-model mode already removed; stale TOMLs remain |
| X-LoRA (+ quantized, GGML variants) | ~10k | 0 | untested |
| distributed (NCCL, ring) | ~6.4k | 32 | |
| code exec + sandbox | ~5.6k | 31 | |
| UQFF | ~6k | 48 | |
| diffusion (FLUX) | ~3.7k | 0 | |
| speech (Dia) | ~3.5k | 5 | |
| embeddings | ~3.7k | 0 in core | |
| MCP client + server | ~3.6k | 0 | |
| HQQ, bitsandbytes | ~3.4k, ~1.4k | | overlap with GGUF/AFQ ISQ; bnb only for HF bnb checkpoints |
| AnyMoE | ~1.5k | 0 | SDK/pyo3 only, no CLI or server |
| GGML legacy | ~0.6k + variants | 0 | |
| web search | 0.8k | 1 | |

Vestigial files: `speculative.toml` and `toml-selectors/speculative-*.toml` (the draft-model mode is gone, and the
selector rejects them) and `/api/mistral` in server docs. `website/` (upstream landing page) and `releases/`
(upstream notes) are for the owner to decide. `ring_configs/` documents the ring backend, and
`scripts/production_soak.py` (14k lines) is the DFlash serving harness, so both stay.

Vendored code inside first-party crates, not labelled as such: FlashAttention-2 kernels, FlashInfer/vLLM paged
kernels, MLX-derived Metal kernels, exllamav2 GPTQ/Marlin, llama.cpp mmq/mmvq, vLLM cutlass MoE. That code is not
the fork's to shrink, but should be marked as vendored.

Implication: consolidation alone is worth ~35-40k lines. The larger lever is scope. The biggest removable blocks are
product decisions (Metal, cutile, X-LoRA, AnyMoE, diffusion/speech, MCP, code exec, HQQ/bnb, GGML), not engineering
ones.

## Run 3 - 2026-09-25 20:40

Question: what foldering changes would make the layout match the architecture?

Finding (from `ls` of the root and crate `src/` dirs, and the locations of `.cu`/`.metal` files):

- The root holds 17 crate dirs plus 14 data/config dirs. Runtime configs are scattered (`toml-selectors/`,
  `topologies/`, `orderings/`, `matformer_configs/`, `ring_configs/`, `calibration_data/`, configs in `examples/`).
- There are four kernel layouts: `kernels/` (flash-attn, quant), `src/cuda/` (core, paged-attn), `.metal` next to
  `.rs` (quant `src/metal_kernels`), and `src/metal/kernels` (paged-attn).
- Vendored kernels sit unlabelled in first-party dirs: FA2, FlashInfer/vLLM, exllamav2, llama.cpp mmq/mmvq, vLLM
  cutlass MoE and MLX Metal.
- inference-core has 25 loose root files, and parallel per-kind model trees (`models/`, `vision_models/`,
  `xlora_models/`, `speech_models/`, `diffusion_models/`, `embedding_models/`). Adapter code spans five dirs in two
  crates, and attention spans five dirs.

Plan: `crates/`, `configs/`, `docker/`; each crate's `third_party/` with provenance READMEs;
`kernels/{cuda,metal}/`; inference-core `request/`, `sampling/`, `layers/`, `selection/`,
`models/{text,vision,audio,diffusion,embedding,common}`, `adapters/`, `attention/{sdpa,paged,flashinfer,mla,gdn}`.
Do these as pure-rename PRs separate from logic changes, with each core regroup landing just before the
consolidation of that area.

## Run 4 - 2026-09-25 22:00

Change: top-level layout, as pure renames.

- The 17 crates move to `crates/`.
- `toml-selectors/`, `topologies/`, `orderings/`, `matformer_configs/` and `ring_configs/` move to `configs/`.
- The Dockerfiles move to `docker/` (the build context stays the root).
- `res/` moves to `docs/assets/`, and `sample_speech.wav` to `examples/assets/`.
- `scripts/` gets `bench/`, `release/`, `convert/` and `testgen/`. `local_ci.sh` and `sweep_target.py` stay at the top.
- `chat_templates/` and `calibration_data/` stay at the root. They are documented paths that users type and that
  Docker copies.

What had to change besides the moves:

- Root manifest members, default-members and path deps.
- Crate `readme = "../../README.md"`.
- Three `CARGO_MANIFEST_DIR` + `/../docs` paths (openapi, CLI reference, supported models) and the `include_str!`
  of the TOML selectors.
- CI path filters (docs, metal shaders), the Makefile clang-format `find`, `.gitignore`, `.gitattributes` and
  `.typos.toml`.
- `render_pyi.py` (a `Path` join the text rewrite could not see), `build_wheels.py` repo-root math, and the soak
  test's package import.
- Docs and examples that name moved paths.

The crate-path rewrite was token-based: `inference/cuda` is a feature and `distributed-inference/` is a docs slug,
so a blanket replace would have broken both. Manifests only had their `path =` values rewritten.

Follow-up (after the reorganization): the layout move forced a cold CUDA workspace build (~25 min of kernels). It
showed two things:
- `inference-flash-attn/build.rs` capped itself at `.thread_percentage(0.5)` (upstream). Under the jobserver that
  only bites when FA2 is the last crate compiling, which is the tail of every cold CUDA build. The cap is removed.
- The long TUs are FA2 `flash_fwd_*_hdim{192,256,512}` / `splitkv` and the FlashInfer FP8 decode TUs, 4-5 min of
  cicc each. Next: time every TU from a cold build and split the worst, as was done for gdn.cu and
  flashinfer_decode.cu.

## Run 5 - 2026-09-25 23:00

Change: kernel layout and provenance, as renames only.

- Every kernel source moves to `<crate>/kernels/{cuda,metal}/`: flash-attn `kernels/`, quant `kernels/<group>` and
  `src/metal_kernels/*.metal`, paged-attn and core `src/cuda` kernel files and `src/metal/kernels/*.metal`. That is
  276 renames, all 100% similar. The Rust bindings stay in `src/`.
- Build globs, watches, header hashes, FA3 include paths, the Metal `source_dir`s, core's two Metal `include_str!`
  and the Metal CI `xcrun` paths are updated.
- The quant and flash-attn watches narrow to `kernels/cuda`, which keeps Metal edits out of the CUDA build now that
  quant's shaders sit under `kernels/`.

Provenance: a survey of copyright headers, attribution comments, identifiers and first-add commits traced every
kernel directory to an upstream. The sources are FA2 via candle, FA3 via vLLM's fork, vLLM (paged attention, cache,
fp8, MoE, marlin, rotary), FlashInfer, exllamav2, IST-DASLab marlin, llama.cpp (mmq/mmvq/ssm, Metal flash-attn),
MLX Metal, HQQ, bitsandbytes, candle, attention.rs and DeepGEMM. The rest is original.

Deviation from the Run 3 plan: code that is adapted and maintained in-tree stays in `kernels/`, and only pristine
drops live wholly in `third_party/`. This follows core's existing convention of `third_party/<upstream>/` holding
the attribution for adapted in-tree files. Moving adapted code into `third_party/` would signal "do not edit", yet
this fork edits it (mmq templating, the FlashInfer decode split). Each kernel crate gets a `third_party/README.md`
index: upstream, in-tree paths, revision where recorded, license, and status. Guesses are marked unconfirmed:
vLLM MLA cache kernels, paged-attn Metal cache ports, exllamav2 `qdq_3.cuh`, the attention.rs license, and the
FlashInfer revision.

Gaps: most adapted code has no pinned upstream revision, and the MIT/BSD components have no verbatim license text in
the tree, only per-file headers.

## Run 6 - 2026-09-25 23:45

Question: which kernel TUs dominate a cold CUDA build? The Run 5 moves forced one.

Command: `scripts/local_ci.sh --lint --tests --cuda --sweep` (2133 s, green), with a `ps` sampler every 2 s logging
each `cicc`/`ptxas` process and its compile unit. Unit time is the sample span per PID.

Finding:

- The kernel phase was 31.8 min wall for 135 units and 320 unit-minutes of `cicc`. The sampler missed `ptxas`,
  whose arguments are quoted, so the totals are lower bounds. At 16-way parallelism, 320 unit-minutes needs 20 min.
- Sampled concurrency by 2-min bucket: 16 16 13 12 12 13 13 13 11 13 12 11 12 11 10 8, undercounted for the same
  reason.
- The slowest units are 5-6.4 min each: FA2 `flash_fwd_splitkv_hdim256_{fp16,bf16}` (382 s, 378 s),
  `flash_fwd_hdim{160,224,256,128}_*` (300-367 s), gdn `{f16,f32,bf16}_bk128_vmajor` (~320 s), and the FlashInfer FP8
  decode `*_fp8_hd{64,128,256,512}` (286-310 s).

Implication: no single TU dominates, and FA2 alone is 53 units of 4-6 min. Splitting is not meant to shrink the total.
It shortens the tail: wall time is about max(total work / threads, the chain of long units still running at the end).
With 5-6 min units starting late, concurrency tapers (8 in the last bucket) rather than dropping to zero at once. The
complement is longest-first scheduling. cudaforge compiles in source-glob order, so a 6-min unit can start last and
set the finish alone. Ordering jobs by expected cost (previous time or source size) packs the tail, and splitting the
heaviest units tightens it further. What would: fewer instantiations (head dims and dtypes nothing
uses), cheaper templates, or checking why concurrency sits at 10-13 instead of 16 after the first ~4 min. Before
trusting the concurrency numbers, fix the sampler's `ptxas` matching.

## Run 7 - 2026-09-25 23:59

Change: regroup inference-core root modules that are sub-parts of one concept.

- `layers.rs` becomes `layers/mod.rs`, with `layers_masker` and `layers_utils` as `layers::{masker,utils}`.
- `model_selected`, `toml_selector`, `model_loader` and `model_metadata` move to `selection/`.
- `prefix_cacher` moves to `kv_cache/`.

Not moved: `request`/`response`/`sequence` (`sequence` is scheduler state, not part of the request), `sampler` (a
group of one), and the small standalone files. The planned `request/` and `sampling/` groups would be churn without
clarity.

Method: a script rewrote `crate::old`, `$crate::old`, `inference_core::old`, root-level `super::old`, and old names
inside `use crate::{...}` groups (brace-aware). Moved files' own `super::` paths were meant to become `crate::`, but
every hit was a `mod tests { use super::*; }`, which must stay `super`, so those were reverted.

Fallout found by the compiler:
- the new `mod` lines were placed above an inner attribute;
- `include_str!` needed one more `../`;
- clippy flagged dead code because `model_metadata` (docs-check helpers, public before) had gone private. `selection`
  is `pub mod`, and its other submodules stay `pub(crate)`.

Result: green, with 2131 CPU and 2449 CUDA tests (unchanged counts).

## Run 8 - 2026-09-25 22:20

Change: first consolidation. `attention::AttentionDispatch` replaces the hand-written paged/SDPA dispatch in models
whose copy matches it exactly.

Survey: 42 model-side copies of the `match &self.paged_attn { ... dummy ... }` block, in 25 normalized shapes.
Token-diffing each against llama's copy sorted them into two groups.

Cosmetic differences, safe to share:
- a local `flash_params` instead of `ctx.flash_params()`;
- `mask` instead of `attention_mask`;
- `is_none()` instead of `matches!`;
- `_ =>` instead of `None =>`;
- `cache_k` names;
- `.contiguous()` on k/v in the paged branch (phi3, phi3-vision, phi4). Those callers keep passing it, so the SDPA
  append now gets contiguous k/v too. Values are unchanged. On CPU/CUDA the cost is the same, because
  `KvCache::append` already made them contiguous. On Metal these three now take the fused append kernel that every
  other model already uses.

Real differences, left bespoke:
- MLA pad and narrow (deepseek2/3, glm4_moe_lite);
- Gemma 3/3n/4 sliding-window and shared-KV paths;
- gemma2's separate SDPA mask;
- Qwen2-VL/2.5-VL f32 masks;
- PaddleOCR dtype casts;
- qwen3_5's optional cache;
- llava's copied LLMs;
- lfm2, which has no mask check;
- SDPA on a forced-contiguous KV cache (llama4, muse_glimmer, qwen3_vl, qwen3_vl_moe, mllama). Sharing that would
  copy the whole cache every step for the other models.

A script rewrote a site only if both paged calls agreed, the SDPA branch was exactly append-then-run with the same q,
mask, flash and sdpa arguments, and the dummy path checked the mask. 23 sites were rewritten; every other site was
reported and left alone. The one behavior change is that a missing mask on the metadata-less path now returns an
error instead of panicking; mllama and voxtral already did this.

Verification:
- `local_ci.sh --lint --tests --cuda` is green (2131 CPU, 2449 CUDA).
- The unit suite barely exercises these models' forward paths, so there was also an end-to-end check.
  Qwen2.5-Coder-3B Q4_K_M GGUF runs through `models/qwen2.rs`. The CUDA CLI was built from master and from the
  branch, served, and given two prompts at temperature 0 with 96 tokens, with `--paged-attn off` and `on`. All four
  outputs were byte-identical before and after. Paged on vs off differ from each other, as expected from different
  kernels.

Result: 24 files, +275 / -1102 lines.

## Run 9 - 2026-09-26 00:40

Change: `AnyMoeBaseModelMixin::create_anymoe_layers` becomes a shared default, replacing 15 per-model copies (~91-99
lines each).

The default builds experts read-only from `get_mlps()`, then swaps in `MoeMlp` layers through `get_mlps_mut()`.
Each model supplies two hooks:
- `amoe_lora_targets()`: the LoRA-targetable projections as `AnyMoeLoraTarget::{up,down}`, or a custom shape;
- `amoe_fine_tuned_expert()`: its original expert constructor (`Mlp::replicate`, `MLP::new(&Config{..})`, or
  phi3's `Mlp::new`).

Survey: 26 impls. Of those, 17 are dense builders, 7 are multimodal wrappers that forward to their text model, and
2 are stubs that bail. The dense builders differ only in field names, the expert constructor and the LoRA target
table. Converted: gemma, gemma2, glm4, hunyuan_v1_dense, llama, mistral, qwen2, qwen3, smollm3, phi2, starcoder2,
phi3, gemma3 text, muse_glimmer text and phi3 vision. Left bespoke: granite (custom `GraniteMlp` and `get_mlp`), and
llava's copied LLMs, which will be deleted when llava reuses the base models.

Two upstream bugs are fixed:
- **Explicit layer lists got the wrong experts, or none.** `experts` had one row per selected layer, but the loop
  tested `layers.contains(&row_index)`, and the final zip paired rows with layer ids.
  - With `layers = [5, 6]`, no row matched, and layers 5 and 6 became MoE layers holding only the base MLP.
  - With `[1, 2]`, row 1 built layer 1's experts and the zip gave them to layer 2.
  - `layers = []` ("all") was unaffected. muse_glimmer's copy already had the fix (`zip(&layers)`),
  and the shared default uses it.
- **phi3's `down_proj` LoRA shape.** phi3 (text and vision) loaded it as `(hidden, intermediate)`. PEFT builds
  `lora_A = nn.Linear(in_features, r)` (see huggingface/peft `tuners/lora/layer.py`), and `down_proj`'s input is the
  intermediate size. The old shape expected `lora_A` of `(rank, hidden)` and produced an `(intermediate, hidden)`
  delta for a `(hidden, intermediate)` weight, so phi3 LoRA-adapter AnyMoE could not load a real adapter. It now
  uses `down("down_proj")`, like every other model.

Tests: AnyMoE had none. Two unit tests with a fake model are added:
- an explicit subset `[1]` of 3 layers builds experts only for layer 1, one per extra VarBuilder, and only layer 1
  becomes MoE;
- LoRA targets are filtered by name, delivered in target order, and shaped as B*A.

Review follow-ups: repeated layer ids are deduplicated (`[0, 0]` would have nested an MoE layer inside another). phi3's
target table is a module constant with a test that pins its PEFT shapes, and phi3-vision reuses it.

Result: green, with 2133 CPU and 2451 CUDA tests (+2 each). Net about -830 lines.

## Run 10 - 2026-09-26 01:40

Change: `device_map::per_layer_device(mapper, num_layers, fallback, make)` builds one value per distinct device that
layers map to, with unmapped layers using `fallback`. It replaces the plain RoPE-per-device loops.

Survey: 51 `for layer in 0..n { let device = mapper.device_for(layer, false)... }` loops.
- 36 are the plain form: `ropes.insert(device.location(), Arc::new(ctor))`, rebuilding the RoPE for every layer and
  overwriting per device. These are rewritten.
- 7 already build once per device, with `contains_key`/`entry` skips around large model-specific bodies (llama,
  mistral, phi3, phi3_5_moe, smollm3, granite, gemma4 x2). They would save a few lines at more risk, so they are left.
- Also left: gpt_oss (picks a RoPE type in the loop), the two phi2 copies (inline comment, matcher declined), and
  four loops that collect per-layer device lists.

The rewrite skipped any site whose constructor used the layer index; there were none. `mapper.get_unique_devices()`
is not equivalent, because it ignores the `real_device` fallback for unmapped layers.

Verification:
- Green, with 2134 CPU and 2452 CUDA tests.
- Qwen2.5-Coder-3B GGUF (`models/qwen2.rs`, a converted site): greedy outputs are byte-identical to master with
  `--paged-attn off` and `on`.
- Server ready time is unchanged (1.378 s / 1.588 s before and after). Building a RoPE per layer instead of per device
  was not a measurable load cost at this size, so the change is line count and clarity only.

Result: 35 files, about -125 lines.

## Run 11 - 2026-09-26 03:00

Change: one table per model kind generates everything that names an architecture.

- `normal_loader_types!` rows: `Variant { cli, hf, model_type, loader }`.
- `multimodal_loader_types!` rows: `Variant { cli | aliases, hf | aliases, loader }`.

Generated from the rows: the enum with its serde renames, `causal_lm_name`, `model_type_name`, `from_causal_lm_name`,
`FromStr` (the error lists every CLI name), `Display`, and a new `loader()`. `loader()` replaces the two identical
dispatch matches per kind (`normal.rs`/`auto.rs`, `multimodal.rs`/`multimodal_loaders/auto.rs`), and
`model_metadata::config_arch` delegates to `causal_lm_name`.

Method: before emitting the tables, a script parsed all seven existing sources per kind and asserted they agreed.
All 26 text and 24 multimodal architectures did. Aliases (lfm2_vl, museglimmer, the Gemma3/Gemma4 HF classes) became
alias lists. Two new tests check the round trip for every variant (CLI name and HF class), name uniqueness, and the
aliases.

Adding a text architecture used to mean touching 11 places. It is now one row, plus the model, its loader and any
GGUF bindings. CLAUDE.md's "adding a model" steps say so.

Not in scope: the pyo3 duplicate enums (`Architecture` misses `Qwen3_5`; the `.pyi` misses HunYuan and misnames
gpt_oss). Python is moving onto the C ABI and pyo3 will be retired (issue #19), so they are left alone. The GGUF
registry is a separate schema table.

Result: green, with 2137 CPU and 2456 CUDA tests (+2). 12 code files, +300 / -569. The multimodal FromStr error now
lists names in table order (gemma4 and muse_glimmer moved after voxtral); nothing parses that message.

Still hand-written outside the tables, for later: the multimodal family subsets in `pipeline/auto.rs:685-703` and
`pipeline/gguf.rs:1665-1678`, which could become a table column, and the GGUF schema registry.

## Run 12 - 2026-09-26 03:40

Question: how do the model-loading front ends differ, and can they share one loading path?

Method: a read-only survey of `ModelSelected` and `model_loader.rs`, the TOML selector, the SDK builders, the server
builder, the CLI conversion, pyo3 and the FFI.

Inventory, by lines of loader-building code:

| front end | code | lines |
|---|---|---|
| core | `loader_from_model_selected` plus helpers | ~830 |
| TOML | `loader_from_selected` plus helpers | ~590 |
| SDK | 7 `build_*_pipeline` fns plus 5 wrappers | ~1300 |
| server | single-model and multi-model build (the latter twice over) | ~520 |
| CLI | `convert_to_model_selected` (serve, plus a quantize copy) | ~720 |
| pyo3 | `parse_which` (retiring, #19) | 473 |

Duplication: UQFF path splitting (13 copies), `Topology::from_option_path` (36), hand-built `NormalSpecificConfig`
(13) and `GGUFSpecificConfig` (15), ordering-file loading (15), and `load_model_from_hf` plus MTP attach (13).
`ModelSelected::Toml` and `::MultiModel` are never constructed. About 1,700 lines are removable, not counting pyo3.

Bugs found:
- **SDK reload does not rebuild what the first load built.** LoRA, X-LoRA, AnyMoE, GGUF-LoRA and GGUF-X-LoRA store
  `loader_config: None`, so they cannot reload at all. Embedding reload drops imatrix and calibration. Speech reload
  drops its `cfg`. An MTP draft head is ISQ'd on reload but not on first load. An inline `with_topology(Topology)`
  is lost on reload.
- **SDK first load:** `with_device` is ignored for text, multimodal, diffusion and speech (`resolve_device(force_cpu,
  None)`). Built-in MTP is never enabled on the LoRA, X-LoRA and AnyMoE paths. Multimodal drops its MCP and
  code-execution configs and hard-codes `no_kv_cache = false`.
- **core:** `max_model_len` is silently dropped for X-LoRA GGUF and legacy-LoRA GGUF (`GGUFSpecificConfig {
  topology, ..Default::default() }`), and `ModelSelected::Toml` drops `mtp`.
- **server:** `hf_revision` is always `None`, and additional models in multi-model mode skip MTP.
- **TOML:** matformer is not settable; Lora and X-LoRA lack organization, imatrix and calibration; Embedding ignores
  the top-level `tokenizer_json`.

Test coverage is thin. There are none for `model_loader.rs` or the server builder, the TOML tests only parse, and no
test checks that a reload equals the first load.

Design proposal:
- **Intermediate:** keep `ModelSelected` as the "which weights" enum. Drop `Toml` and `MultiModel`, and add an
  optional AnyMoE spec plus the missing fields.
- **Load spec:** promote `ModelLoaderConfig` to the single load spec, `{ model, overrides (inline topology /
  ordering / speech cfg), runtime }`.
- **Builders:** `build_loader(&ModelLoaderConfig)` and `load_pipeline(&ModelLoaderConfig)` in `selection/`. Reload
  becomes `load_pipeline(stored)`, so it matches the first load by construction.

Migration, one PR per step:
1. Core helpers, the `max_model_len` and TOML-MTP fixes, and `LoaderBuilder` tests (~-300).
2. TOML converts into `ModelSelected` (~-390).
3. `load_pipeline`, with reload and the server on it (~-300).
4. The SDK builders produce a `ModelLoaderConfig` and use `load_pipeline`. This fixes the device and reload bugs and
   adds a reload-equals-first-load test per builder (~-700).
5. The FFI engine surface builds on it (#19).

## Run 13 - 2026-09-26 04:30

Change: loading-path step 1, core helpers and fixes in `selection/model_loader.rs`.

- `uqff_paths`, `gguf_files` and `load_ordering` replace 8, 5 and 4 inline copies. A missing ordering file now
  returns an error naming the path instead of panicking.
- `SafetensorsOptions { .. }.normal() / .multimodal(max_edge) / .embedding()` builds the per-kind configs from one
  place. The `Run` and auto-`Lora` arms used to write the same eight fields out three times.
- Fixes:
  - **`--max-model-len` on text GGUF was silently ignored.** The native GGUF text path built its
    `NormalSpecificConfig` with `..Default::default()`, so the value never reached `runtime_config`. It now passes
    through. `max_model_len` is a per-architecture capability: only `qwen3_5_text` implements `runtime_config`, and
    every other text loader refuses it ("not supported by this model loader"). Text GGUF now behaves like safetensors
    text: honored where the architecture supports it, an explicit error otherwise. End-to-end, a Qwen2.5 GGUF served
    with `--max-model-len 256` now fails at startup with that error, where master ignored the flag.
  - **X-LoRA GGUF and legacy-LoRA GGUF can never honor it.** Their legacy adapter pipeline takes its length from the
    model and never reads the config. Validation now rejects `max_model_len` for them in the core and TOML paths,
    instead of accepting and dropping it. The first attempt passed the value into their `GGUFSpecificConfig`, which
    nothing reads on that path; review caught that it was a no-op.
  - **The TOML path never enabled MTP.** `TomlLoaderArgs` gains `mtp`, and TOML Plain and Multimodal call
    `with_mtp`, as core does.
- First tests for `LoaderBuilder` (4): the multi-file splitting, the ordering-file error, a Plain build (`get_id`),
  and `max_model_len` validation. That covers 0 rejected, Embedding rejected, and X-LoRA GGUF rejected; the last one
  fails on master, which accepted it.

Result: green, with 2142 CPU and 2461 CUDA tests (+5). 3 files, +361 / -222. The net line count rises here, because
the shared struct and the tests outweigh the copies removed. The TOML and SDK steps are where this pays off, since
they reuse these helpers instead of their own copies.

## Run 14 - 2026-09-26 05:30

Question: before converting the legacy TOML selector into `ModelSelected` (loading-path step 2), is it reachable?

Finding: no.
- Its only entry point is `ModelSelected::Toml { file }`. The CLI, server, SDK and pyo3 never construct it.
- The CLI parses its own `ModelType` subcommands, not `ModelSelected`.
- Nothing deserializes `ModelSelected` from user input; the server only builds `ModelSelected::Run` in code.
- The docs mention the selector's format only in migration notes pointing to `from-config`, a separate, live TOML
  format with its own parser in `inference-cli`.
- Upstream superseded it without deleting it.

Decision (owner): delete it rather than convert it.

Change:
- `ModelSelected::Toml` and its match arms (`model_loader.rs`, `tuning.rs`, the CLI `tune.rs`) are removed.
- `selection/toml_selector.rs` (1626 lines), its public re-exports (`get_toml_selected_model_dtype`,
  `get_toml_selected_model_device_map_params`) and `configs/toml-selectors/` are removed.
- inference-core no longer depends on the `toml` crate. `from-config` is untouched.

The Run 13 TOML-MTP fix went with it, since the path it fixed no longer exists.

Result: green, with 2129 CPU and 2448 CUDA tests, down 12 each from 2141 / 2460: the selector's own parsing tests.
15 code files, +4 / -1748.

## Run 15 - 2026-09-26 11:00

Change: loading-path step 3. `ModelLoaderConfig::build_loader(no_kv_cache)` and
`ModelLoaderConfig::load(&loader, mtp_runtime)` replace the four copies of the load sequence: server single-model,
server multi-model first model, server multi-model additional models, and `InferenceRs::reload`. The sequence is
build the loader, `load_model_from_hf`, then attach MTP with the draft-head ISQ.

The server now builds the `ModelLoaderConfig` first and loads from it. What reload rebuilds is the same value that
was loaded, instead of a second set of `*_for_config` clones assembled afterwards.

Survey corrections (Run 12 claimed two server bugs):
- **Additional multi-model models skip MTP.** This is by design. The server's MTP setting is global, an external MTP
  checkpoint belongs to one model, and the paged-KV plan reserves MTP memory for the first model only. It stays that
  way, with a comment.
- **`hf_revision` is always `None` in the server.** This is not a dropped value: `serve` has no revision option (the
  CLI's `--revision` exists only on the UQFF inspection commands). It is a missing feature, left as is.

Verification (Qwen2.5-Coder-3B GGUF on CUDA, `--paged-attn off`, greedy, 96 tokens):
- The branch's first load is byte-identical to master's output for the same prompt (from Run 10).
- After `POST /v1/models/unload` then `/v1/models/reload` (200 / 200, status `loaded`), the output is byte-identical
  to the first load.
- The first harness attempt used the `default` alias as the model id. Unload and reload returned 404, and the "same
  output" was a model that never left memory. The id must be the real one, not the alias. The harness now fails fast
  if the server dies.

A new unit test checks that a stored `ModelLoaderConfig` rebuilds its loader, and that its options reach the builder,
so reload validates like the first load.

Result: green, with 2130 CPU and 2449 CUDA tests (+1). 4 files, +182 / -202, including this entry.

## Run 16 - 2026-09-27 (evening)

Change: loading-path step 4 (first part). The seven SDK builders (text, multimodal, gguf, diffusion, speech,
embedding, auto) build their `ModelLoaderConfig` first and load through `build_loader` + `load`, the path the server
and reload already use. `ModelLoaderConfig` gains `overrides: LoadOverrides { topology, speech_cfg }` for values
`ModelSelected` cannot carry; `LoaderBuilder` prefers an inline topology over the path. LoRA, X-LoRA and AnyMoE
(`build_pipeline_from_{text,gguf}_loader`) are left for the next part: they need an ordering override and an AnyMoE
spec in the selection.

Fixes that come with it (Run 12 list): `with_device` is honored for text and multimodal; the MTP draft head is ISQ'd
on first load too; embedding reload keeps imatrix and calibration; speech reload keeps its cfg; an inline topology
survives reload. A review compared every config field the old direct construction set against the LoaderBuilder
arms: no unintended differences. `GgufModelBuilder::with_max_model_len(0)` now asserts like the other builders
(LoaderBuilder would reject it at load).

Tests:
- `inline_topology_is_used_over_the_path` (core): a missing topology path fails the build, an inline topology wins.
- `reload_decodes_like_the_first_load` (tiny PaddleOCR-VL), unload then reload then decode again:
  - First run failed on CPU and CUDA with "model `default` was not found". Suspected the Run 15 alias pitfall and
    switched the id to `list_models()`; it failed the same way, and `list_models()` itself held the one real id.
  - Cause: a real bug. `unload_model` resets `default_engine_id` to the next engine, which is `None` when the model was
    the only one, and `do_reload_model` never set it back. After unload/reload of a single model, every request that
    names no model (the SDK's `send_chat_request`, a server request without `model`) fails with that error.
  - Fix: `do_reload_model` restores the reloaded model as the default when there is none. The test now passes and
    would fail on master, so it pins this fix as well as the round trip.

## Run 17 - 2026-09-27 (night)

Change: loading-path step 4 (second part). The adapter builders (LoRA, X-LoRA, GGUF LoRA, GGUF X-LoRA, AnyMoE) load
through `ModelLoaderConfig` too, so all five can now reload (they stored `loader_config: None` before). The SDK text
and GGUF pipelines split into a selection plus `build_{text,gguf}_pipeline_as(builder, selection, overrides)`; the
loader-based helpers are gone.

- `LoadOverrides` gains `ordering` (inline adapter ordering over the `order` path) and `anymoe` (`build_loader` wraps
  the loader in `AnyMoeLoader`).
- `ModelSelected::XLora` gains `organization`; `XLoraGGUF` / `LoraGGUF` gain tokenizer_json, organization, write_uqff,
  imatrix, calibration_file, hf_cache_path and the matformer fields (serde defaults). Their LoaderBuilder arms used
  `GGUFSpecificConfig { topology, ..Default::default() }` and dropped everything else; the CLI dropped the same
  options for these paths.

Behavior changes a review traced (none regress a working setup):
- `LoraModelBuilder` without an arch now detects through `AutoLoaderBuilder` (as `serve --lora` does): text models
  load the same, multimodal ones load instead of failing "Unknown architecture".
- GGUF LoRA / X-LoRA with `max_model_len` now error; the legacy adapter path never read it (Run 13).
- CLI `--imatrix` / `--calibration-file` with legacy LoRA/X-LoRA GGUF now reach the loader, which refuses them (ISQ
  conversion is native-GGUF only) instead of silently dropping them.
- The AnyMoE text base carries the builder's imatrix, calibration, matformer and built-in MTP settings. A reload with
  `training: true` re-trains the gate.

Tests: `inline_ordering_is_used_over_the_order_path` (an empty order path fails, the override builds) and
`anymoe_override_wraps_the_stored_loader`.

## Run 18 - 2026-09-30 (time approximate)

Question: after the CLI-surface and multi-client work, where do build time, IR and organization stand, and what is the
next housekeeping order?

Commands: `cargo llvm-lines --lib -p <crate>` (CLI: `--bin inference`); `touch <file>` then `cargo build -p inference-cli
--bin inference`, timed; `cargo machete`; two read-only sweeps (duplication; layering, cruft, docs, tests, CI).

Raw findings:
- IR lines: inference-core 1,599,227; inference-cli (bin) 1,233,511; inference-api 1,137,108; inference-server-core
  707,573; inference-agent 358,655; inference-webui 326,731; inference-selection 249,896; inference-protocol 232,082;
  inference-ffi 105,304.
- Incremental rebuild of the `inference` binary: touching `inference-core/src/engine/mod.rs` 57.4 s; touching
  `inference-api/src/responses.rs` 3.8 s; touching `inference-server-core/src/auth.rs` 3.0 s. A core edit is the
  expensive iteration; above core the cycle is already short.
- machete: `either` unused in inference-server-core and inference-cli, `indexmap` in inference-cli, `anyhow` in
  third_party/cudaforge.
- Duplication (largest): X-LoRA model copies (~8k lines in 10 files; the top-level `forward` byte-identical in five);
  Normal vs Multimodal pipeline (~1.2k duplicated lines incl. the CUDA-graph driver and two `load_model_from_path`s of
  559 and 731 lines); `pipeline/macros.rs` (13 loader-macro expansions, `api_get_file!` ~40 times inside them);
  Qwen2-VL vs Qwen2.5-VL text (32 of 597 lines differ, a type rename of two identical rotary types); Qwen-VL input
  processors (~900); DeepSeek2/3/GLM4-MoE-lite MLA (~1.5k); per-loader sizing math (36 copies); local gated `Mlp`
  copies (~15) beside `inference_nn::layers::Mlp`; SigLIP copies (3); API stream collectors (4).
- Layering: the web UI holds `Arc<InferenceRs>` via `Engine::state()`; server-core's `tune_model` builds selections
  itself; ~80 raw `InferenceRs` uses in server-core handlers; the CLI names `inference_core::` 55 times, and the shared
  model conversion lives in `commands/serve.rs`, which `args/` imports.
- Tests: inference-quant has 8 integration binaries (paged-attn 2, sandbox 2) against the one-binary rule; tiny
  checkpoints are shared by cross-crate `#[path]`, and server-core now dev-depends on inference-webui.
- Cruft: `.github/workflows/tests.yml` is a stale manual `cargo test` list; `ci_cuda.yaml` runs plain `cargo test
  --features cuda` (CLAUDE.md: needs nextest); docs pin `"0.8"`, the embed-in-axum example lacks `ModelSelected`'s
  `quant`, cargo-features.md omits `all-models`/`models-*`; unreferenced `scripts/convert` and `testgen`; 45
  TODO/FIXME (several empty); stale blanket allows; style debt (246 banners, 184 non-ASCII comment lines, 480
  `too_many_arguments` allows).

Implication: core is where iteration time goes, so its duplication (pipelines, macros) is the first build-time item;
the model-family merges cut cold builds and IR; the Engine-only boundary is the next architecture item.

## Run 19 - 2026-09-30 (time approximate)

Change: Run 18's cruft list as one PR.
- Dependencies: drop unused `either` (server-core, CLI) and `indexmap` (CLI); the CLI's crossterm 0.28 -> 0.29 and the
  workspace's fancy-regex 0.14 -> 0.17 match what comfy-table and tokenizers pull, so `cargo tree -d` lists neither
  crate twice.
- CI: delete `tests.yml` (a manual `cargo test` over a stale crate list that `local_ci.sh --tests` replaces);
  `ci_cuda.yaml` runs nextest, as plain `cargo test` shares one CUDA context per binary; checkout v5.
- Docs: version pins 0.8 -> 0.9; the embed-in-axum guide rewritten on `Engine::load` + `with_engine` (its
  `ModelSelected::Plain` literal lacked `quant` and no longer compiled); cargo-features documents `all-models` and
  `models-*` and every crate's real defaults; the TOML reference gains the batching keys, `mtp` and the
  `[models.multimodal]` keys; environment variables gain `HF_ENDPOINT`, `INFERENCE_RS_CPU_KV_F32`,
  `INFERENCE_RS_FORCE_AVX2`, `INFERENCE_RS_CUDA_PHASE_TIMINGS` and `INFERENCE_RS_MAX_OUTPUT_BYTES`; README's "request a
  model" link points at this repo; `examples/cli-config.toml` uses `isq`; CLAUDE.md's stale test command points at
  `local_ci.sh --tests`.
- Code: drop the commented-out Dia forward and Llama4 unfold blocks (the Dia mask's Python reference becomes one line),
  `#![allow(dead_code, unused)]` on inference-nn's `utils/normal.rs` (now an allow under `accelerate` only, where the
  device probe compiles away; the import it hid is gated on `cuda`), empty `// TODO`
  markers, and the unused `configure_paged_attn_from_flags` (its `--no-paged-attn` flag is gone); the two bare
  `#[ignore]`s get reasons.

Sweep corrections: `scripts/convert` and `testgen` were reported unreferenced, but they are tooling for supported
features (AWQ to Marlin, GPTQ conversion, X-LoRA ordering, the NVFP4 fixture fetch a quant test names), so they stay;
`[models.format] direct_file_only` is `#[serde(skip)]`, not a TOML key. Left: `inference-sandbox/tests/linux.rs`
creates a per-process temp dir it never removes.

## Run 20 - 2026-09-30 (time approximate)

Question: Run 18's first build-time item, core's pipeline duplication. How much of it is the `pipeline/macros.rs`
macros, which expand fresh code at every call site?

Change: `macros.rs` (1,127 lines) is gone. Its path-lookup macros (`get_paths!`, `get_embedding_paths!`,
`get_paths_gguf!`, `get_uqff_paths!`) become functions in `pipeline/paths.rs` over a `RepoFiles` (one repository at one
revision: its listing and a fetch), with `PathsRequest`/`GgufPathsRequest` carrying the loader's fields; every branch
keeps its old order (tokenizer.json over tekken.json, params.json over config.json for safetensors and the reverse for
GGUF, the `.jinja` template fetching `tokenizer_config.json` beside it). The model-loader macros
(`normal_model_loader!`, `multimodal_normal_model_loader!`, the `_sharded` and embedding variants, `xlora_model_loader!`,
`lora_model_loader!`) become `loading::WeightFiles` (files, dtype, device, layer devices, UQFF reader, shared by every
branch of a load) with `load`/`load_xlora`, `loading::uqff_placeholders`, and per-pipeline `load_from_files`,
`load_with_dynamic_lora` and (normal) `load_xlora` methods; the existing `LoadMetadataParts::metadata` and
`finish_dynamic_lora_runtime` replace the macros' inline copies. `api_get_file!`/`api_dir_list!` become direct
`hf::get_file`/`hf::list_repo_files` calls. One behavior detail: the multimodal distributed path attached the UQFF
reader twice (once after the sharded mapper, again inside the macro); it now attaches it once.

Raw finding: `cargo llvm-lines --lib -p inference-core` 1,599,227 -> 1,571,814 (-27.4k, -1.7%).

Implication: the macro expansions were a small share of core; the larger duplication is the normal vs multimodal
pipeline bodies themselves (mixins, CUDA-graph driver, `load_model_from_path`), the next item.

Review: no regression on a real load path. Kept from it: X-LoRA's missing classifier or config fail before loading
again (the first version skipped a missing classifier and failed inside the model); the generation and processor
configs fetch in the macros' order again (`ProcessorConfigs`), so the first failing download is the same; the loaders'
`token_source`/`revision` locks lost their only reader (`get_uqff_paths!`) and are gone; the attention mode moves into
`LoadMetadataParts` so the new methods stay under six arguments. Trace wording changed slightly (the "(Mistral
tokenizer)" notes), and `hf` errors now keep their anyhow chain instead of a flattened candle message.

## Run 21 - 2026-10-01 (time approximate)

Question: before merging the normal and multimodal pipelines, what would it buy? Run 18 put a core edit at 57 s.

Commands: `cargo llvm-lines --lib -p inference-core` (top functions); `cargo build -p inference-cli --bin inference
--timings` after (a) `touch` of a core file, (b) a new `pub const` in core's `engine/mod.rs`, (c) a `trace!` added to
the body of core's `prompt_chunk_inputs`, (d) a `trace!` added to `RmsNorm::new` in inference-nn's `layers/mod.rs`;
each from a warm build of the same binary, each reverted after.

Raw findings:
- Core's IR is flat: the largest function is 0.5% (`prompt_chunk_inputs` 7.8k lines); the three safetensors
  `load_model_from_path`s are 7.5k (multimodal), 4.8k (normal) and 3.9k (embedding); the mixins are a few hundred lines
  each. Merging normal and multimodal would remove on the order of 10k of 1.57M lines (under 1%).
- Rebuild of the binary: (a) 5.8 s, (b) 6.9 s, (c) 7.1 s (core 2.2 s, then api, server-core, webui, link 1.9 s), (d)
  13.0 s (nn 4.6 s, then the five family crates in parallel, qwen longest at 7.8 s, then core 3.7 s).
- Negative result: Run 18's 57 s was an artifact. It ran right after `cargo llvm-lines`, whose build leaves the
  upstream crates built differently, so the timed build rebuilt inference-nn, protocol and every family crate (a first
  repeat measured 70 s the same way). A warm edit to core costs about 7 s.

Implication: the edit-compile loop is already short; the pipeline merge's value is maintenance (one copy of the
CUDA-graph driver and load path to keep right), not build time, and it carries the CUDA-graph risk. The family-crate
twins (X-LoRA, Qwen2/2.5-VL) are what an inference-nn edit waits on (7.8 s for qwen), and cold builds.

## Run 22 - 2026-10-01 (time approximate)

Change: normal vs multimodal mixins, kept for maintenance (Run 21). Fields stay on each pipeline (the CUDA forward
code reads them); the logic moves:
- `SpeculativePipelineExt` gains required `speculative_target`/`speculative_target_mut` (the model, upcast to
  `dyn SpeculativeTargetMixin`) and defaults for its eight proposer steps, so each pipeline's impl is the two
  accessors, its verify inputs and its CUDA workspace.
- `cache_manager::{clone_in,clone_out,set_none}_cache_by_kind` dispatch on the cache kind over `&dyn Pipeline`; GGUF
  and GGML call `FullCacheManager` through `dyn Pipeline` too. The managers, generic over the pipeline, now
  instantiate once instead of once per pipeline type.
- `isq_flow::requantize_tracked_modules` (runtime re-ISQ), `cuda_graph::clear_decode_graphs` and
  `cuda_graph::reclaim_decode_graphs` replace the copies in both pipelines.

Raw finding: `cargo llvm-lines --lib -p inference-core` 1,569,962 -> 1,559,236 (-10.7k), mostly the cache managers'
per-pipeline copies; source 179 insertions, 238 deletions (embedding's re-ISQ copy folded in too).

## Run 23 - 2026-10-01 (time approximate)

Question: how much of the normal and multimodal `load_model_from_path` (485 and 691 lines) is one load written twice?

Finding (diff of the two bodies): less than Run 18's 430 differing lines suggested. Most of the shared shape (device
mapping, the ISQ plan, weight loading, `finish_isq_load`, cache sizing) is already calls to shared functions with
per-pipeline arguments. The rest differs for real and is interleaved: the multimodal path adds the processor and
preprocessor configs, the encoder cache budget, a matformer-aware auto device map, block diffusion, the loader's default
chat template and bos/eos, layer devices for an MTP head, and Metal scratch release; the normal path adds X-LoRA and its
non-granular state. One function with hooks for these would read worse than two.

Change: the two blocks that were the same code move out. `RecurrentReservation::reserve` (recurrent state pools
reserved before the paged KV cache is sized, then a CUDA context sync if any grew) replaces both copies, and
`cache_layer_count` the cache-kind layer counts. `loading::generation_config` reads the generation config for both; the
multimodal path panicked on a malformed `generation_config.json` (and both on an unreadable one) where the normal path
warned and fell back to the model config; both now warn.

Tests: `a_malformed_generation_config_falls_back_to_the_model_config`.

## Run 24 - 2026-10-01 (time approximate)

Question: can the HTTP server and web UI run on `inference_api::Engine` alone (Run 18's layering item), and what does
`Engine` lack for that without changing what a client sees?

Finding (a map of every handler to its closest `Engine` method): every route had one or nearly one. Error bodies match
already: the server's `ModelError` responder sent `ApiError::model_error()` with no partial response, as `Engine::chat`
does, and validation and internal errors map through the same `ApiError::from_error`. The gaps were: no way to attach
the access-log tap (usage, TTFT/ITL) to an engine stream; no `count_tokens`, container-file or typed file/skill methods;
the `re_isq`/calibration request log lines lived in the handlers; metrics' model-label lookups and MCP's text-model and
permission checks read core directly; the web UI forked, exported and imported sessions and listed models and MCP tools
on `InferenceRs`. Dead ends found on the way: the router's agentic, skills-dir and LoRA setters had no callers (every
router is built `with_engine`), its skill-store fallback was unreachable (every loaded engine has one), and the public
`create_streamer(rx, state, ...)`/`match_responses` helpers were used only by the crate-docs example.

Change: the router's state is the `Engine`; `types::OwnedEngine` scopes it to the request's owner, and handlers call its
methods. `Engine` gains files and container files, `count_tokens`, `fork_session`, `mcp_tools`, `describe_models`,
`default_model_id`, `serves_model`, `agent_permission` and `chats_in_text`, and logs re-ISQ and calibration requests
itself; the stream types gain `with_tap`. `tune_model`'s parsing moves into `inference_api::system`. The responders
collapse to `Sse`/`Json`/`Error(ApiError)`, and `create_streamer` takes the engine's stream, keeping the documented
per-chunk and end hooks. Raw-state uses: server-core 67 -> 0 (the remaining matches are the `RouteKind::InferenceRs`
label), web UI 6 -> 0. Intended differences: an Anthropic prepare failure that is internal now logs, as the other
routes always did; re-ISQ and calibration requests log for C ABI callers too.

Review: no HTTP route changed status, envelope, framing, owner scoping or tap. It caught that the web UI's fork error
would collapse to the generic internal message (fork now maps the store's message to an invalid-request error, so the
UI shows it again), that a public `Engine::new` could hand the router an unprepared adapter root or no skill store (now
private: `Engine::load` is the only constructor, and it prepares both), and leftover re-exports (removed). Kept: the
UI's export and import logs print the `ApiError` message, and a save-chat on an unloaded default model is a 404 where
it was a 500.

Next: the CLI on inference-api re-exports, `quantize` through `Engine::shutdown`, then `Engine::state()` made
crate-private (server-core's integration tests still use it to seed files and drive `OpenResponsesStreamer`).

## Run 25 - 2026-10-01 (time approximate)

Question: what does the `inference` CLI still take from below inference-api, and can it go through inference-api alone?

Finding (every `inference_core::`, `inference_selection::`, `inference_quant::` and `inference_sandbox::` path in the
CLI's source): 71 names in five groups. The spec vocabulary (model selection, dtypes, loader types, ISQ, LoRA and agent
config, runtime defaults) is what `EngineSpec` already carries; tuning and the doctor; UQFF inspection and reports;
logging and the version; the reasoning controls and `File` a chat uses. The CLI called core with raw state in one
place, `quantize` shutting the engine down through `state()`.

Change: inference-api re-exports each group where it belongs (`engine`, `system`, a new `uqff`, the crate root,
`engine_chat`, `files`); the CLI imports from there, drops its inference-core, inference-selection, inference-sandbox and
inference-quant dependencies (quant stays a dev-dependency for the shared tiny-checkpoint support) and forwards its
features to inference-api. `quantize` uses `Engine::shutdown`, which fixes it: shutting down a clone of `state()` while
the engine still held the state always failed ("Cannot shutdown while InferenceRs is shared"), after the UQFF files were
written but before the README and upload hint.

Dead end: `Engine::state()` can't go crate-private yet. Its callers are server-core's engine-level tests (the Responses
streamer storing tool calls, session import keeping a stored file's body, container-file tagging), which seed and read
core state that no client operation exposes. They belong beside the code in inference-api, which needs the tiny
checkpoint support shared outside `#[path]`: the test-support crate item.

## Run 26 - 2026-10-01 (time approximate)

Question: the target is an integration package, where a second project in another language builds an equally capable
server on the bindings. Does our server use anything the C ABI doesn't export?

Finding (every `Engine` method server-core and the web UI call, against `include/inference.h`): owner scoping, chat,
completions, Anthropic messages, Responses, files, sessions, models, LoRA, re-ISQ, calibration, images, speech,
embeddings, approvals, skills, tokenize and the system reports are exported. Missing: Anthropic `count_tokens`,
container files (list, metadata, content), `fork_session`, the MCP tool list, the default model's id (metrics labels
and the UI's first model; nothing in the models list says which is the default), and model auto-tuning
(`/v1/models/tune`). Run 24's `describe_models` duplicated the models list, which already carries category,
modalities and generation defaults. What `state()` still serves (tagging a file into a container, storing a generated
image) happens inside code-execution and image-generation runs, so an integrator never calls it; it's a test shortcut,
not an integration gap. Left to the integrator by design: HTTP framing, keys and browser sign-in, the file-listing
policy, metrics.

Each gap was then held to whether an inference engine needs it; a server concern stays out of the engine. Engine
concerns: token counting (the chat template renders the request), container files (the store code-execution runs
fill), session fork (the agent session store), the MCP tool list (what the engine loaded), the default model (its
routing default) and model-name resolution (whether a `model`, adapter aliases included, routes; metrics label by it
and an integrator would otherwise re-derive the routing rules). Support tooling, needing no engine: auto-tuning, as the
doctor already is. Server concerns that Run 24 had put in `Engine`: `chats_in_text`, the MCP server's own policy, which
the server can read off the default model's card; `describe_models`, a duplicate. Rust-only by nature: the accessors
that echo the caller's own spec (`agent_permission`, `adapter_config`), stream taps (an ABI stream already hands the
caller every event) and the internals (`chat_engine`, `skill_store`, `state`).

Implication: export the engine concerns and tuning, mark the default on its model card, take `chats_in_text` and
`describe_models` out of `Engine`, and add a test that fails when an `Engine` method has neither an ABI entry nor a
listed reason, so the server can't get ahead of the ABI again.

Change (ABI 0.0.15): `inference_anthropic_count_tokens`, `inference_container_files_list`, `_file_get` and
`_file_content`, `inference_session_fork` (the engine names the new session, as the web UI did), `inference_mcp_tools_list`,
`inference_model_served` and `inference_model_tune`, each in C# and Python with tests; model cards carry `"default":
true` on the default model. The web UI builds its model list from the models list and forks and lists MCP tools through
the same calls; the MCP server reads text-in, text-out off the default model's card. `engine_coverage` (in the FFI's
integration binary) parses `impl Engine` and fails on a public method that no FFI entry calls, directly or as its
`_json` form, unless it is listed with a reason; its first run flagged nothing beyond the gaps above once it matched
methods handed on as paths (`Engine::delete_session_json`) as well as calls.

Review and the first CI run: `model_served("default")` was false (core's status lookup doesn't resolve the alias), which
the new tests in all three languages caught; the alias now counts when a default exists. Token counting returned
OpenAI-shaped errors where the HTTP route and the Messages entries use the Anthropic envelope; fixed. A reloading model
can be listed twice, so only its first card is marked default. Clean: every new signature agrees across the header, the
Rust externs, C# and ctypes; the web UI lists the same models in the same order; MCP's text check is equivalent.

## Run 27 - 2026-10-01 (time approximate)

Question: of the ~8.4k lines in the ten X-LoRA model files (Run 18's largest duplicate), how much is one thing written
ten times?

Finding (each method's body hashed per file, the model type name normalized): the attention, MLP and decoder layers are
model-specific, as in their plain twins; what repeats is the frame around them. The top-level `forward` (scaling pass,
then the scaled pass over the full sequence without a KV cache or the new tokens with one, then the head, ~70 lines) is
identical in seven files; Phi-3 differs only in passing its position ids, and the two quantized models only in calling
the head `output`. The `ScalingsMaker::forward` wrapper is identical in nine, the cache selection at the top of
`inner_forward` in all ten (up to the field name). No test ran any of it.

Change: `ScalingsMaker` asks each model for `classifier`, `dtype`, `get_cache`, `inner_forward(XLoraPass)` and
`lm_head`; `xlora_forward` and the scaling pass are free functions over `&dyn ScalingsMaker` in inference-nn, compiled
once rather than per model, and `pass_cache` is the cache selection. Every model's pass now receives the position ids;
only Phi-3 reads them, as before (the others ignored the context lens the old scaling pass handed them). The ten files go
from 7,922 to 6,939 lines. IR of inference-models-llama (four of the ten): 793,066 -> 786,043 lines, so the win is
the source and one tested copy of the control flow, not codegen.

Tests: `without_a_classifier_one_unscaled_pass_runs_on_the_new_tokens`,
`a_classifier_scores_a_scaling_pass_then_scales_the_new_tokens`,
`without_a_kv_cache_both_passes_run_over_the_whole_sequence` (a recording model with a real classifier).

Review: the conversion is faithful in all ten (branch for branch, the destructured names, each model's cache field and
head). It found a bug the duplication had hidden: X-LoRA Gemma2's pass already ended in `lm_head` and the final
softcap, and the frame applied `lm_head` again, so the classifier was fed logits and the head met vocab-sized input;
Gemma2 X-LoRA could not have run on a real checkpoint. The pass now ends at the final norm and `lm_head` applies the
head and the softcap, as the plain Gemma2 does. The tests also record offsets, position ids, no_kv_cache and which
flash params a pass got, and `pass_cache` has its own test.

## Run 28 - 2026-10-01 (time approximate)

Question: Run 18 listed Qwen2-VL vs Qwen2.5-VL text as 32 differing lines of 597. Is it one model?

Finding (`diff` of the two `text.rs` with the type names normalized): yes. The differences are a local renamed
`cos_sin_relocated`, an import moved, and the cache-layout test's values. The two configs' text fields, serde
defaults, `MRopeScaling`, `AttentionType` and the sliding-window resolution are identical too; only `VisionConfig`
differs (Qwen2.5-VL's windowed vision tower). The vision models and the model forward really differ and stay apart.

Change: `qwen2vl::config::QwenVlConfig<V>` holds the shared fields over the family member's vision config, each model
aliasing its own `Config`; Qwen2.5-VL builds `qwen2vl::text::Qwen2VLTextModel`, whose constructors take any
`QwenVlConfig<V>` (the forward isn't generic and compiles once; the constructors compile per vision config). `qwen2_5_vl/text.rs` (597 lines) goes, and the
config loses its copy of the shared half; its test cases join the Qwen2-VL ones
(`sliding_layers_around_a_full_one_keep_their_windows`, the 5-layer window resolution, sliding attention with no
window). `Qwen2_5VLRotaryEmbedding` in inference-nn, a copy of Qwen2-VL's that only this text model used, goes too. A type with a
default parameter (`Config<V = VisionConfig>`) was the first try: `json_config!`'s inherent `from_json` on two
instantiations made `Config::from_json` ambiguous, hence the named generic and one alias per model.

## Run 29 - 2026-10-01 (time approximate)

Question: does a test-support crate pay for itself, and can `Engine::state()` then go crate-private?

Finding: the shared support is 238 lines (the tiny PaddleOCR-VL, Llama and Qwen3-embedding checkpoints and the
recording backend), included by `#[path]` in five places; a crate would save a few seconds at most. `state()`'s callers
are tests that seed or read core state no request reaches on a random-weight model (a file tagged into a container, a
generated image). A first take stopped here, as if those tests set the boundary. The better question is what
`state()` gives a client. It hands out all of `InferenceRs`, about 100 methods: internals (the raw request channel,
loggers, request ids, builders, file-store bookkeeping), what `Engine` already wraps, and four capabilities nothing else
reaches: adding a model to a running engine, removing one, changing the default model and registering an alias. No
binding can call `state()`, so it adds nothing to the integration package; for Rust callers it is a hole beside the ABI
coverage test, since anything done through it never shows up as an `Engine` method.

Implication: export the four (Run 30), then make `state()` crate-private, moving the tests to where what they test
lives: store semantics into inference-api, HTTP framing kept in server-core.

## Run 30 - 2026-10-01 (time approximate)

Change (ABI 0.0.16): `Engine::add_model` (one entry of the spec's `models`, loaded with the runtime settings the engine
started with), `remove_model`, `set_default_model` and `add_model_alias`, as `inference_model_add`, `_remove`,
`_set_default` and `_alias`, in C# and Python, and over HTTP as `POST /v1/models/add`, `/remove`, `/default` and
`/alias`, served only with `--allow-model-management` (`with_model_management` on the router builder), since adding a
model reads any path or hub repo the server can reach. The settings live in `ModelLoadSettings`, which
`build_multi_model` now loads each model through too, so a runtime add and a startup load are one path.

Found on the way: a second copy of a checkpoint under another `model_id` failed at registration, at startup as well
as at runtime, because each copy claimed the pipeline's own name as an alias; a taken name is now left to the model
holding it.

Review: removing or defaulting to an unloaded model came back as a conflict "not found" (the existence check counted
unloaded models; core only looks at running ones), and every core string error read as a conflict; an unloaded model
now gets "reload it first". Core sent the removed engine's terminate while holding the engines lock, so a full request
channel would stall every lookup; it now sends after the locks drop. A named duplicate was refused only after the whole
model loaded; it is checked first now, and an alias or id can't take `default`, a model's or an adapter's name. An
engine whose first model is a non-granular X-LoRA kept 32 sequences in its saved settings though startup ran 1; an
added model of that kind now runs 1 without changing startup. A tensor-parallel engine refuses to add a model, since
its worker processes only load the models they started with.

Tests: `models_are_added_made_default_aliased_and_removed_at_runtime` (FFI), the C# and Python equivalents, and
`model_management_routes_are_served_only_when_enabled`.

## Run 31 - 2026-10-01 (time approximate)

Change: `Engine::state()` is crate-private, and `chat_engine()` exists only under `cfg(test)`. The engine-level tests
that read or seeded core state move beside it, into inference-api (`engine_tests`, sharing the tiny-checkpoint support
by `#[path]` as the other crates do): the Responses streamer storing tool calls, session import keeping a stored file's
body, a container listing and serving only the files its run cited, and a generated image's url resolving to its
bytes. server-core keeps the HTTP side: the container routes list nothing and answer 404 for a container that cited
nothing, and file content is already served in `files_upload_and_serve_their_content`. With `state` and `chat_engine`
gone from `engine_coverage`'s exceptions, everything a Rust client of inference-api can do is an `Engine` method the
ABI exports or one listed there with its reason. `inference_for_server_builder`, whose `build` returns the raw core
state too, goes crate-private (server-core stops re-exporting it; nothing outside used it), which surfaced 14 setters
nothing called, removed. The review then listed the operation layer under `Engine`: 57 public functions across
the modules (files, models, operations, responses, LoRA, dispatch, generation) took the raw state, so a Rust client
holding core's `InferenceRs` could still bypass `Engine` through inference-api. They are crate-private now, and
server-core's re-export of the raw-channel dispatch helpers (unused) goes. It also caught two coverage gaps from the
move, now covered again: a cited container file's metadata lookup succeeding, and a stored PNG served over HTTP with its
media type (`a_stored_image_is_served_as_its_media_type`, seeded by an upload so it runs on CPU).

## Run 32 - 2026-10-01 (time approximate)

Question: after Runs 19-31, what is left of Run 18's list, and what did a fresh pass find?

Commands: `cargo llvm-lines --lib -p <crate>`; `cargo machete`; three read-only sweeps (duplication; layering and API
surface; cruft, docs, CI, tests, style).

Raw findings:
- IR lines (Run 18 in brackets): inference-core 1,557,113 (1,599,227); inference-api 1,248,410 (1,137,108);
  inference-server-core 715,086 (707,573); inference-webui 326,222 (326,731); inference-ffi 114,111 (105,304). The handler logic that moved from the
  server into `Engine` methods (Runs 24, 26, 30) landed in inference-api without the server shrinking: its framing,
  extractors and per-route utoipa paths stay.
- machete: only `anyhow` in third_party/cudaforge, as in Run 18.
- Layering: server-core, webui and CLI reach core only for plain types: `ChatCompletionResponse` and the other
  response types, `CalibrationAction`/`CalibrationStatus`, `SerializedSession`, the core `Response` enum through
  `ResponseTap`, `FILE_PURPOSE_USER_DATA`, `REQUEST_QUEUE_DURATION_METRIC`, `sandbox_key`; the FFI's callbacks need the
  tool and search types `EngineCallbacks` exposes. All could come through inference-api; server-core and webui still
  carry core (and selection) dependencies only for them. The skills routes call `SkillStore` directly for their
  Anthropic shapes rather than an `Engine` method. The `inference` Rust SDK (7,712 lines, 22 files) builds on core
  directly (`Model` wraps `Arc<InferenceRs>`, `pub use inference_core::*`), a second public surface beside
  inference-api with its own builders, request types and agent loop; only `examples/rust` uses it. C# has no typed
  layer; Python's typed `Engine` matches its JSON one.
- Duplication (largest): DeepSeek2/3 and GLM4-MoE(-lite) ~2.5k lines (DS2 vs DS3 differ by the MoE gate; drift
  started: DS3 alone has `add_moe_gate_residual_tensors`); Qwen-VL `mod.rs` wrappers ~900 (qwen3_vl vs its MoE: 2 of
  349 forward lines differ; qwen3_5 vs its MoE: 8 of 318); Qwen-VL input processors ~950; the three
  `load_model_from_path` callers still ~600 (Run 23 shared only the identical blocks); per-loader sizing ~1.1k in 37
  files; SigLIP 3 copies ~630; Qwen3-Next vs Qwen3.5-MoE text ~430; Qwen2-VL vs 2.5 vision ~420; Gemma3n vs Gemma4
  audio ~470; local gated `Mlp` ~10 copies ~500, none with `inference_nn::layers::Mlp`'s merged gate-up fast path;
  LoRA vs QLoRA linear ~200. To verify: qwen2vl clears the MRoPE delta on every step, qwen3_vl only on a prompt.
- CI: GitHub runs check, clippy, rustfmt, typos and doc links, but no tests since `tests.yml` went in Run 19; the
  test suites run only through `local_ci.sh`. `ci_cuda.yaml` carries a PR guard on a dispatch-only workflow;
  `ci.yml` and `metal_shaders.yml` comments are stale.
- Cruft: CLAUDE.md's crate list misses five members and its CLI command list most commands, and it still describes
  the server over `InferenceRs`; docs reference a nonexistent `--multi-model-config`, the retired Python `Runner`, a
  missing `allowed_tools.mjs` and `banner.png`, a wrong examples path, and an architecture page that predates
  inference-api; 9 unreferenced scripts (a 4,651-line soak test never discovered); ~15 stale TODO/FIXMEs of 61;
  ~30 dead public items in core, nn and quant; 7 crates off the one-integration-binary layout (inference-quant 8).
- Style debt is unchanged: 229 banners, 187 non-ASCII comment lines, 458 `too_many_arguments` allows.

Implication: the API boundary work is done for the server, UI, CLI and bindings; the open architecture item is the
Rust SDK as a parallel surface. Code size is now model-family duplication; build time favors the core items.

## Run 33 - 2026-10-01 (time approximate)

Question: should the `inference` Rust SDK be rebuilt on inference-api, merged into it, or removed?

Finding (its public surface against inference-api's): nearly everything it does, `Engine` already does. Its model
builders all end in a `ModelSelected` (`plain_text_selection` and siblings), which is what `EngineSpec`/`ModelSpec`
carry; multi-model, AnyMoe, paged attention, MTP, MCP, code execution, search and tool callbacks all have spec or
`EngineCallbacks` fields. Its `RequestBuilder`/`TextMessages` build what `ChatCompletionRequest` holds (grammars,
response formats, tools, reasoning, files, sessions, adapters); `Model`'s 67 methods map onto `Engine`'s, and its
`BlockingModel` onto `BlockingEngine`. Its agent loop (`agent.rs`, 841 lines) runs tools client-side by re-sending chat
requests, a weaker twin of the engine's own loop that every other client uses. Only the SDK has: raw logits
(`send_raw_chat_request`, two examples), custom logits processors (`add_logits_processor`), typed `Device`/`Topology`
and `IsqBits` (the spec takes strings), typed structured output and `#[tool]`-derived schemas, image helpers over
`image::DynamicImage`, and per-request approval closures (the engine's form is the approval event plus
`resolve_approval`). About 50 of the 59 examples would port with little more than `use` changes; 9 need a missing
feature or redesign (perplexity, logits processor, device map, topology, the three agent examples, structured output,
the approval closure). The docs change (the Rust reference, two guides, 35 Rust tabs, 59 example pages) is about the
same whichever way it goes.

Implication: keep `inference` as the crate name Rust users depend on, but as a facade over inference-api, with the
builders producing `EngineSpec`/`EngineCallbacks` and requests producing `ChatCompletionRequest` plus media, and
`Model` wrapping `Engine`. The client-side agent loop goes. Raw logits and logits processors need a decision: an
explicit low-level escape hatch, engine support, or dropping them.

Decided: `inference` stays the Rust crate name as a thin layer over inference-api with no core dependency, holding the
Rust-only conveniences, so the crate the C ABI links takes no Rust-only dependencies. Raw logits and logits processors
become engine features on every surface, as do per-request tool callbacks and tool-result stream events; the SDK's
client-side agent loop then goes. Order: those engine features, the SDK rebuild on them, then a sweep of the core
public items the old SDK kept alive.

## Run 34 - 2026-10-01 (time approximate)

Change: Run 32's plain types come through inference-api: `response` (the protocol's chat, completion and image
responses and `Usage`), `operations::{CalibrationAction, CalibrationStatus, SerializedSession}`,
`engine_chat::Response` (what a `ResponseTap` sees), `files::FILE_PURPOSE_*`, the callback types `EngineCallbacks`
carries in `engine`, and `REQUEST_QUEUE_DURATION_METRIC` and `sandbox_key` at the root. server-core, the web UI and the
FFI drop their inference-core (and server-core its inference-selection) dependency, server-core keeping core only for
its tests, and their features forward through inference-api alone. Now every client crate builds on inference-api
the way an outside project would.

## Run 35 - 2026-10-01 (time approximate)

Change: GitHub CI gets a `Test` job: the CPU suite as `local_ci.sh --tests` runs it (`cargo nextest run --workspace
--lib --bins --tests`, the doctests, the examples smoke build). It runs on pushes to master, the weekly schedule and
dispatch, not per PR: the dev profile builds at opt-level 3 and a full test build of the workspace is the slowest thing
CI could do (local `target/debug` is 36 GB with the CUDA variants), so PRs keep the fast check, clippy, fmt and typos
jobs and a regression that local CI missed shows on master right after its merge. The job frees the runner's preinstalled
toolchains first to fit the build. The first run, dispatched on the branch, passed in 12 minutes.

## Run 36 - 2026-10-01 (time approximate)

Question: what are the SDK's raw logits, and what should the engine offer in their place?

Finding (the `return_raw_logits` path in core): one prefill pass over the prompt, every position kept, returning a
`[prompt_tokens, vocab]` tensor per chunk and the prompt's tokens; nothing is generated (the SDK's doc said "the first
token generated"). There is always one chunk, since raw-logits requests turn prompt chunking off. They run alone
(batch of one, `n` 1, no prefix cache, CUDA graph or speculation), and the whole prompt must fit one forward. The
perplexity example uses them only for each prompt token's log-probability, and it no longer runs: core now rejects its
`max_tokens: 0`, though a raw-logits request ends after the prefill whatever the limit.

Change (ABI 0.0.17): `Engine::prompt_logits` scores a prompt (text tokenized with the model's special tokens, or token
ids): each token's log-probability, and with `"output": "logits"` the row-major f32 logits. `inference_prompt_logits`
returns the scores as JSON and the logits as an `application/x-f32le` blob; C# returns them as a `float[]`, Python as an
`array('f')`. It refuses non-text models, one-token prompts and prompts longer than the model's context up front.
Planned next, in order: logits processors as named callbacks (a C callback editing the f32 logits in place, selected per
request), the engine's tool loop running every call of a round in parallel with each result tagged by its call id, and
tools registered after load. The design found the SDK's agent examples could already run on `Engine` by executing the
returned tool calls themselves, but the engine's loop runs only the first call of each round, which every client meets.

Review: the core path holds (no token is generated, a raw request always runs alone, no prefix cache). Fixed: a
row/token count mismatch or a token id past the vocabulary is an error rather than a short result or a panic, and a
non-finite score an error rather than a null that reads like the first token's; the log-probabilities come from tensor
ops, so the full logits are copied out only when asked for; an unloaded model gets "reload it first" and `default`
means the default model; the ABI nulls `*out_blob` on entry and refuses a missing one before the forward pass. Known
limits: logits past 2 GiB overflow C#'s byte arrays (about 3.5k tokens at a 152k vocabulary), and adapter aliases
don't route scoring as they route completions.

Tests: `a_prompt_is_scored_by_log_probabilities_and_its_logits_agree` (FFI: log-softmax of the logits blob equals the
scores), the C# and Python equivalents, `each_token_is_scored_by_the_row_before_it`,
`a_token_outside_the_vocabulary_is_an_error`.

## Run 37 - 2026-10-01 (time approximate)

Change (ABI 0.0.18): logits processors are an engine feature. A host registers one by name
(`Engine::register_logits_processor`, `inference_engine_register_logits_processor`, C# `RegisterLogitsProcessor`,
Python `register_logits_processor`) and a chat, completion, Responses or Anthropic messages request selects it with
`"logits_processors": ["name"]`. The registry lives beside the chat engine, shared by every owner's handle. The core
`CustomLogitsProcessor` trait is unchanged: `inference_api::logits_processors::in_place` adapts a
`Fn(&mut [f32], &[u32])`, and both sampler call sites hand processors the 1-D f32 CPU tensor `apply_penalties` builds,
so the adapter's conversions cost nothing. The C callback edits the floats in place and returns 0, or a status that
fails its request. A duplicate name is a conflict (INVALID_REQUEST with `logits_processor_conflict`); an unknown name in
a request is a 400 with param `logits_processors`.

First run of the FFI test: the forced-token half passed, and the failing-processor half's message check failed. A
host's failure surfaces as an internal error, whose detail the engine keeps out of error bodies, so the test checks
INFERENCE_ERR_RUNTIME instead. First full CI: everything passed except the Python coverage test, which had no mapping
for a callback-typed parameter; it now maps `inference_logits_processor_callback` to its CFUNCTYPE.

Review findings:
- A sampling error fails only its own sequence (`handle_seq_error_stateaware_ok!`), but the macro's `return Ok(())`
  left the loop in `sample_and_add_toks_inner`, so every later sequence in the batch lost that step's token while its
  KV cache advanced. Measured with a counting processor on a healthy request batched beside one whose processor fails
  at step 3: old code 7 samplings for 6 tokens in 2 of 3 runs (6/6 when the failing sequence sorted after it), fixed
  code 6/6 every run. The tiny model's greedy text matched either way, so the test asserts samplings == tokens. The
  loop now fails the one sequence and continues. This predates processors (any per-sequence sampling error hit it).
- Binding registrations released the engine when the handle that made them closed, so closing a scoped handle before
  the registration skipped the native unregister and left the name taken by a dead id. Both now hold an engine
  reference until closed, as streams do.
- Responses and Anthropic messages accepted the field and ignored it. Anthropic already ran through `ChatEngine::prepare`
  once the field was passed through; Responses builds its core request separately and now resolves the names too.
- Documented: a grammar request may run a processor twice in a step (the resample after masking), and the views the
  callback gets are valid only during the call.

Tests: `a_registered_logits_processor_steers_the_requests_that_name_it` (FFI),
`a_failing_processor_fails_its_request_and_spares_the_batch`, `responses_and_anthropic_requests_resolve_their_processors`,
the registry unit tests, and the C# and Python equivalents including a registration outliving its scoped handle.

## Run 38 - 2026-10-01 (time approximate)

Question: the engine's tool loop ran only the first call of each round (`agentic_loop.rs` logged "executing only the
first"). What does running every call take?

Finding: each tool's dispatcher appended its own assistant message and tool reply to the request, so a round could only
ever hold one call, and the streaming and non-streaming branches each carried a copy of the round. Progress events and
the non-streaming collector paired a call's two phases by (round, tool name), as did the Responses shell items and the
web UI, which two calls of one tool in a round would break.

Change:
- Dispatchers return a `ToolOutcome`; `run_round` (shared by both branches) resolves every call's dispatcher first, so
  a round with any client-side call goes back to the client whole, then sends each Calling event, runs approvals one at
  a time, runs the calls, and appends one assistant message with every call and a reply per call tagged
  `tool_call_id`. Host callbacks and the HTTP tool run on the blocking pool so they overlap.
- Calls into the session's sandbox (Python, reset, shell, surface outputs) run in the model's order; everything else
  runs alongside them. Found by review: concurrent `execute_python` calls race for the session lock, so `x=1` then
  `print(x)` could run backwards, and two shell calls in one work dir each claimed the other's new files.
- `tool_call_id` on progress events, `agentic_tool_calls` records, `FileSource` (serde default, so stored files load)
  and the Files API metadata; every pairing keys by it, and Responses shell items reuse the model's id.
- Semantic change: an unregistered (client) tool now goes to the client before approval, where it used to be approved
  or denied first.

Tests: the tiny model is scripted with a logits processor that forces a JSON array of calls token by token (the
tokenizer's byte fallback encodes any text but spaces). `every_call_of_a_round_runs_at_once_and_reports_its_own_id`
(two host tools sleeping 300 ms: most concurrent = 2), `a_streamed_round_pairs_each_calls_phases_by_its_id`, and
`calls_into_the_sandbox_keep_the_models_order` (`x=41` after a sleep, then `print(x+1)` must see 42). With the ordering
turned off that last test failed 1 run in 3: the session lock decides, so detection is weak but the race is real.

Known limits: approval prompts carry no `tool_call_id`, and several Ask-mode calls are prompted one after another (up
to the approval timeout each); the CLI prints every call's header before the results.

## Run 39 - 2026-10-01 (time approximate)

Change (ABI 0.0.19): host tools can be registered on a running engine and offered per request. `Engine::register_tool`
/ `unregister_tool`, `inference_engine_register_tool` (taking the existing `inference_host_tool`) /
`inference_engine_unregister_tool`, C# `RegisterTool` and Python `register_tool`. Tools given at load stay offered to
every chat request; a registered tool only to a chat, Responses or Anthropic messages request naming it in
`"host_tools"`. The names resolve in the API layer into a new core `NormalRequest.host_tools`, which also makes core
enter the agent loop; the loop takes them, refuses a name clashing with the request's declared, search, engine or
other host tools, offers their definitions every round and dispatches through the resolved callback, so
`execute_custom_tool` now takes the callback rather than looking the name up on the engine.

Logits processors and host tools share one `Registry<T: Registered>` (moved out of `logits_processors.rs`); the
bindings' registration objects became one generic `HostRegistration` each (Python's `LogitsProcessor` from Run 37
renamed, unreleased).

First full CI: the `inference` SDK and the perplexity example build `NormalRequest` literals I had not checked; both
fixed, and `cargo check --workspace --tests --examples` plus `-p inference-examples --examples` added to my pre-CI
checks.

Review: the header promised `host_tool_conflict` on a clashing request, but the loop's refusal is a plain validation
error with no code; header corrected (status only). Not fixed, documented: registering a name a tool given at load
already has succeeds, and every request naming it is then refused (the API layer does not see the engines' tool
tables); `tool_choice` sees only declared tools; a refused request leaves its input files in the store, as the existing
internal-tool clash check already did.

Tests: `a_tool_registered_after_load_answers_the_requests_that_name_it` in the engine (named: answered by the
callback; unnamed: never called; clashing with a declared tool: refused; unregistered: 400 on `host_tools`) and in the
ABI (registration through `inference_host_tool`, duplicate refused, chat answered, unregister twice NOT_FOUND), and the
C# and Python registration checks.

## Run 40 - 2026-10-01 (time approximate)

Question: what does moving the `inference` SDK onto inference-api take, and what has no route there yet?

Finding (a read-only mapping of every public SDK item onto inference-api): most of the SDK maps directly; `Model`
wraps `Engine`, the builders produce `EngineSpec` + `EngineCallbacks`, the message builders produce a
`ChatCompletionRequest` plus `MediaAttachments`, streaming reuses `ChatStream`/`ChatStreamEvent`, and agent.rs goes
(host tools, `max_tool_rounds`, the engine's parallel round). `examples/rust/Cargo.toml` has 59 examples.

Gaps with no inference-api route today:
- Engine (needs ABI and bindings): tokenizing chat messages (`TokenizeRequest` takes text only), a `model` on re-ISQ
  and calibration, `hf_revision`, inline topology and ordering (paths only), the speech generation config, a
  best-effort paged-cache size, stop token ids, a per-request `tool_dispatch_url`, sequential tool rounds
  (`parallel_tool_calls`), f32 speech samples (PCM16 today).
- Rust-only (no ABI form): decoded media attachments (`DynamicImage`, `AudioInput`, pre-decoded `VideoInput`),
  `Default` on the request types, a private field blocking `LoadLoraAdapterRequest` literals, custom `Pipeline`
  injection, `Model::inner()` access to core.
- Kept in the SDK as conveniences: an async tool adapter, `chat_with_approval` (stream, answer approvals through
  `resolve_approval`), `with_shell_skill(path)` (upload, then reference), `generate_structured`, `save_file`.

Behaviour changes the move brings: Ask permission needs streaming, the engine names forked sessions, sessions are
scoped by owner rather than model, the engine's throughput logging defaults on. `inference-macros` emits SDK agent
types, so it changes with `Model`. Planned phases: A engine additions, B builders to specs, C `Model` on `Engine`, D
remaining examples, E drop the core dependency, F docs.

## Run 41 - 2026-10-01 (time approximate)

Change (ABI 0.0.20), the engine gaps worth keeping from Run 40:
- `Engine::tokenize_chat` / `inference_tokenize_chat`: a chat request tokenized as its template renders it, with
  tools, reasoning controls and the generation prompt. The Anthropic count-tokens path now calls the same function.
- A `model` on `ReIsqRequest` and `CalibrationApplyRequest`, and `CalibrationTarget {model}` for calibration start
  and status; the ABI's start and status take a request (an ABI break, allowed at 0.0.x), HTTP takes `?model=`.
- `hf_revision` on `runtime` (the single `model`) and on each `ModelSpec`, through to `ModelLoaderConfig`, where both
  sites had hard-coded `None`; `runtime.hf_revision` with `models` is refused.
- `stop_token_ids` beside `stop`: core's `StopTokens` became `{seqs, ids}` so a request can carry both.
- `parallel_tool_calls: false` (chat, and Responses where it was accepted and ignored) runs a round's calls one at a
  time in the model's order, the only reading the engine can honour for calls it runs; the model may still make several.
- `ModelSelected::Speech { generation }`: Dia's sampling per load, each unset field keeping its default.
Dropped, as decided: inline topology and ordering, a best-effort paged cache size, a per-request dispatch URL, f32
speech samples.

Dead end: the scripted-token test helper tracked its position by context length and restarted when the engine sampled
the same context twice (output "aab" for "abcdefgh"); it now plays the longest start of its script the context ends
with, so it holds no state.

Review:
- `operations::send` had started checking the named model was loaded, which broke on-demand reload for tokenize and
  detokenize (409 instead of waking the model) and bought nothing, since `get_sender`'s `ModelNotFound` already maps
  to NOT_FOUND. Removed; the not-found tests still pass.
- Stop ids went through the prefix check meant for single-token stop strings, so a newline id was refused, and an
  id past the vocabulary got a message about an empty string. Ids now only have to be inside the vocabulary.
- Header: `tokenize_chat` cannot resolve `media://N` sources (the call takes no buffers).
Not fixed: the server has no `/tokenize` or `/detokenize` routes (it never did; count_tokens is Anthropic's).

Tests: `a_chat_tokenizes_as_its_template_renders_it_and_counts_the_same` (ABI: chat tokens wrap the text's, and match
count_tokens), calibration and re-ISQ of an unknown model are NOT_FOUND (ABI, C#, Python),
`a_stop_token_id_ends_the_generation_where_it_is_produced` (scripted tokens, stop on the third: 3 tokens, `stop`;
an out-of-vocabulary id refused), `a_request_that_turns_parallel_calls_off_runs_them_one_at_a_time` (most
concurrent = 1, model order kept), the hf_revision spec rules, `a_speech_generation_spec_overrides_only_what_it_sets`.

## Run 42 - 2026-10-01 (time approximate)

Change: the `inference` Rust SDK is rebuilt on inference-api. It depends on inference-api (and inference-macros) only:
no inference-core, inference-selection, inference-agent or candle outside its test fixtures.
- `Model` wraps `Engine` and derefs to it, so every engine operation is the same call the server and the C ABI make;
  `Model` adds Rust conveniences (builder-typed chat and streams, structured output, embeddings, generation,
  request-scoped logits processors registered and unregistered around the request, `upload_skill`, `re_isq_model`).
- `RequestBuilder` / `TextMessages` / `MultimodalMessages` build a `ChatCompletionRequest` (messages as JSON, since
  `MessageContent` has a private field) plus decoded `Media` attachments named `media://N`, a new Rust-only
  `inference_api::media_source::Media` the image, audio and video loaders take without decoding.
- Every builder produces an `EngineSpec` + `EngineCallbacks` (`into_spec()`), sharing `LoadOptions` and one
  `load_options_methods!` set; the old `model_builder_trait.rs` pipeline construction is gone.
- agent.rs (the client-side tool loop) is deleted; `#[tool]` emits a `ToolCallbackWithTool` for the engine's loop.
- Engine additions: `Engine::chat_with_approver` (Ask answered by an in-process handler, no stream needed),
  `inference_api::sdk` re-exports of the engine-internal types a Rust caller names, protocol constructors.
- 59 examples, the SDK's integration tests (all passing, the 7 real-checkpoint parity tests included) and the Rust
  docs are ported; the queue-drop test that reached core's request channel moved into inference-api's engine tests.
Net about 4.4k fewer lines.

Dead ends and catches:
- The SDK's old requests were greedy by default (`SamplingParams::deterministic()`, top-k 1); the first rebuild sent
  the engine's defaults, which silently changes outputs. `RequestBuilder::new` sets top-k 1 again.
- Review: with no `with_paged_attn` the engine turns paged attention on for CUDA and sizes it at 90% of memory, where
  the old SDK used a plain KV cache; `LoadOptions` now sets it off until asked. `with_device("cuda")` failed (the spec
  wants `cuda:0`); bare names now mean the first device. An approval callback on a stream was silently ignored; a
  stream with one is now refused. `blocking.rs` was never declared as a module, and the crate docs still showed
  `Response::Chunk`; both fixed (the doctests and rustdoc caught them in CI).
- Two example bugs the port found: the AnyMoE examples passed path, prefix and mlp in the wrong order; the streaming
  example's buffered stdout was never flushed.

Dropped, as decided or with a replacement: custom pipeline injection and `Model::inner()`; in-memory `Topology` and
`Ordering` (file paths); `DeviceMapSetting` (`with_device_layers`, `with_auto_map_sizing`); `MtpConfig`
(`with_mtp_model`, `with_builtin_mtp`, `with_mtp_draft_sampling`); f32 speech samples (WAV/PCM bytes); a per-request
dispatch URL; `with_shell_skill(path)` (`upload_skill(dir)` then the id). Changed, not dropped: per-model settings in
`MultiModelBuilder` are what `ModelSpec` carries (template, ISQ, device layers, revision, encoder cache); engine-wide
ones come from the multi-builder. Not reachable any more: the client loop's stop reason and per-tool OK/error status,
and its "calling N tools" / "round done" events; loads always log (the engine has no silent load).

## Run 43 - 2026-10-01 (time approximate)

Question: with the SDK off core (Run 42), what in core, nn and quant is now dead?

Method: an audit parsed every `inference_core::...` path outside core (crates/ and examples/) against core's re-exports,
and for nn and quant counted each public item's name outside its crate, cfg-gated code included. Candidates were then
cut and the CPU and CUDA builds (`--features inference-core/cuda`) checked after each step, since the dead-code lint
only sees what a narrowed visibility exposes.

Change (1288 lines removed):
- Dead functions: core's per-engine terminate flags (and their static) and `get_model_file`; 19 nn methods (KV cache
  views, masker helpers, `from_qparts`, topology helpers, a CUDA pool query, ...); 10 quant functions (the legacy ISQ
  rayon pool, `matmul_affine_div`, four Metal kernel wrappers, ...). Deleting them exposed a second layer: a private
  mask helper, the csv import, two LoRA runtime helpers.
- `Response::as_result` with `ResponseOk` / `ResponseErr` (about 150 lines): the old SDK's, now used only to log one
  error in distributed.rs, which matches the error variants directly.
- `InferenceRs` methods nothing calls, found iteratively (removing a wrapper left its delegate unused): the blocking
  and file-based LoRA variants, `with_agent_runner`, `with_no_prefix_cache`, `with_tool_callback_with_tool`,
  `list_unloaded_models`, `attach_file_to_session`.
- About 30 re-exports in core's lib.rs nobody reads through core (protocol reasoning and file helpers, nn logging
  filters, `layers`, code-exec approval types, `SpeculativeConfig` / `matformer` now private uses).
- `speculative` became `pub(crate)`, which surfaced dead trait methods (`begin`, `make_verify_input_metadata`,
  `build_speculative_verify_inputs` with their impls) and helpers; `speculative_prepare_propose` is CUDA-only and now
  says so. quant's `f8q8` and `gemv` became private: with `set_enabled` gone the GEMV controller could never be off,
  so it is removed, and the CPU stubs of `gemv` / `should_use_gemv` had no caller (every call site is CUDA-gated).

Dead end: `cargo fix` on the CPU build removed imports the CUDA build needed (`LazyLock` in gemv,
`SpeculativeProposePrepareCtx` in the driver); both restored behind `cfg(feature = "cuda")`. Metal-only deletions are
in `metal_kernels` files that import by glob, so the PR's metal check is the verification.

Not done: narrowing the remaining crate-only `pub` items (about 540 in nn, a few hundred in quant, the per-family
loaders in core) to `pub(crate)`; it deletes nothing by itself, though it would let the lint find more.

## Run 44 - 2026-10-01 (time approximate)

Question: how much of DeepSeek-V2, DeepSeek-V3, GLM4-MoE and GLM4-MoE-Lite (inference-models-other) is one model?

Finding (a read-only diff map):
- DS3 is DS2 with a different router: about 89 of 1117 lines differ, all in `MoeGate` (noaux_tc with an optional
  `e_score_correction_bias`, a different renormalisation rule).
- GLM4-MoE-Lite (GLM-4.7-Flash) is a DS3 clone with hard-coded choices (required q_lora and bias, no yarn mscale,
  replicated shared expert); plain GLM4-MoE shares the MoE half (router body, `Moe` skeleton, decoder forward).
- Four distinct renormalisation rules exist and must stay distinct: DS2 renormalises with `norm_topk_prob` and then
  skips the scale; DS3 renormalises only under sigmoid scoring and always scales (ignoring `norm_topk_prob`); Lite
  always renormalises; GLM renormalises on `norm_topk_prob` (default true) and scales.
- No test runs a forward pass of any of the four; coverage is loader predicates, residual names and MLA helpers.
- Two existing bugs: `GroupLimitedGreedy` masks with `masked_fill(&score_mask, ..)` where it should mask the scores,
  so expert choice within the allowed groups is arbitrary and every weight is 1.0 (full DeepSeek-V2/V2.5
  checkpoints); DS2's non-greedy renormalisation divides (n,k) by (n,1) without broadcasting, so it errors.
- Smaller drifts: loader memory sizing uses `intermediate_size * n_shared` for DS shared experts where the model uses
  `moe_intermediate_size`; loaders report a `Standard` KV layout while the models use MLA.

Plan: tests first (router goldens per variant; tiny random-weight checkpoints of each model with a CPU forward and
snapshotted logits; a check that every tensor a checkpoint provides is consumed), then a shared router in
inference-nn, a `deepseek_family` module the four delegate to, shared loader helpers, and the bug fixes last, each
on its own with its golden updated. Estimated saving about 2.4k lines after the tests.

## Run 45 - 2026-10-01 19:50

Question: lock today's behaviour of the four DeepSeek/GLM4-MoE models before the Run 44 refactor.

Command: `cargo nextest run -p inference-models-other -E 'test(/family_tests/)'` (26 tests; shared fixtures in
`src/deepseek_family_tests/mod.rs`, one `family_tests` file per model attached with `#[path]`). Router goldens use an
identity gate so the hidden states are the logits; the non-pinned goldens match a numpy reference to 1e-6. Each
forward test builds a 2-layer checkpoint (dense layer 0, MoE layer 1, 8 experts, hidden 32) through the model's
loader, asserts the provided and requested tensor name sets are equal, and snapshots 4 logits plus sum and L2.

Findings:
- Run 44 was wrong about the group-limited weights: they are 0.0, not 1.0. `1. - &score_mask.ne(0.)?` on a u8
  tensor does not invert (every element comes out 1), so `masked_fill` zeroes everything and `topk` lands on experts
  0 and 1 for every token with zero weight: the routed experts contribute nothing in DS2/DS3 group-limited models.
- CPU eager attention (`run_flash_attn_cpu`) sets `dv = d` from the query head, so any MLA model with
  `v_head_dim != qk_nope_head_dim + qk_rope_head_dim` (DeepSeek-V2/V3: 128 vs 192) produces
  rows of the wrong width and fails at `o_proj`. The tiny checkpoints use v_head_dim = 16 to get a forward at all;
  `forward_narrow_v_head_errors_on_cpu` pins the failure.
- The split `k_b_proj`/`v_b_proj` path only works with 3-D (GGUF-bound) weights. 2-D safetensors k_b/v_b load (the
  names are consumed) and then fail in `expanded_split_weights` with "unexpected rank"; pinned per MLA model. The
  absorbed path would also hit the CPU `dv = d` issue (q is kv_lora + rope wide, v is kv_lora wide).
- GLM4-MoE and Lite build the shared expert at `moe_intermediate_size` regardless of `n_shared_experts`; the tests
  use n_shared_experts = 2 so a fix to multiply would show up as a coverage failure.

Not covered: paged attention, the CUDA MLA decode/cache paths, yarn rope scaling, tied embeddings, and the GGUF
split-weight load; the forward tests are CPU F32 eager only.

## Run 46 - 2026-10-01 (time approximate)

Question: does the Run 44 consolidation (shared router, `deepseek_family` module, shared loader helpers) keep every
pinned behaviour of DeepSeek-V2/V3 and GLM4-MoE(-Lite)?

Commands: after each step `cargo nextest run -p inference-models-other`, `cargo check --workspace --tests`,
`cargo clippy -p inference-models-other -p inference-nn --tests -- -D warnings`, and
`cargo check -p inference-models-other --features cuda`; once at the end
`cargo nextest run -p inference-core -p inference-gguf -E '(package(inference-core) & test(/normal_loaders|loaders::/)) | package(inference-gguf)'`
(172 passed). For the loader step, a throwaway test dumped every loader output (promoted/ISQ/MoQE regex strings in
order, layer sizes at pack factors 1, 2 and 4, non-mapped size, model config) for 7 DeepSeek and 5 GLM config
variants before and after; the dumps were byte-identical. A smaller pin of the layer sizes was committed.

Findings:
- The family tests passed unchanged through all six steps; only the gate constructor's path moved
  (`deepseek_family::MoeGate::new(&cfg.family(), ..)`).
- Flake at the starting commit (8cb99e5e), before any change: `deepseek2::family_tests::forward_narrow_v_head_errors_on_cpu`
  failed twice (forward returned Ok instead of "shape mismatch in matmul"), both on the first run after a fresh
  build, then passed in about 20 runs since. Cause not found; worth a look before anyone leans on that pin.
- Differences that looked identical but are not, kept as switches: DS2's non-greedy renormalisation divides
  without broadcasting (DS3/GLM broadcast); DS2 lacks the `quantization` serde alias; Lite builds the paged MLA KV
  layout only on a CUDA device while DS2/DS3 build it whenever paged attention is on; the DS loaders size the q
  projections unpacked and write the dense up_proj ISQ pattern with bare dots; DS3's loader leaves the
  correction bias out of the layer size while Lite/GLM count it; GLM4-MoE ignores `moe_layer_freq`.
- Lines: the four models and their loaders went from 5401 to 2822, plus the 204-line router in inference-nn.

Next: the Run 44 bug fixes, each with its golden updated, and the flake above.

## Run 47 - 2026-10-01 (time approximate)

Fixes on top of the consolidation (Run 46), each against its own updated goldens:
- CPU attention read value rows at the query head width (`let dv = d` in the CPU flash kernels), so a model whose
  value heads are narrower than its query heads (DeepSeek-V2/V3: 128 vs 192) failed on CPU, or, depending on what
  lay past each row, returned a wrong answer. That was the flaky pin Run 46 saw (`forward_narrow_v_head_errors_on_cpu`
  passing about one run in ten after a fresh build). The kernels now use `v`'s width; a new kernel test against the
  naive reference fails without the fix, and the DS2 narrow-value forward is a snapshot now.
- Group-limited routing masked the 0/1 group mask instead of the scores, and DS2's `norm_topk_prob` division did not
  broadcast. The router now multiplies the scores by the mask (HF's `scores.masked_fill(~score_mask, 0.0)`) and
  broadcasts. The goldens are HF DeepSeek-V2 values computed independently, with `topk_group: 1` so the group limit
  changes the answer (with two groups kept on these logits it picks what plain greedy does).
- Shared experts: HF builds them `moe_intermediate_size * n_shared_experts` wide in all four models (checked in the
  GLM4-MoE and GLM4-MoE-Lite modeling files). GLM built one expert's width; the DeepSeek loaders sized them at
  `intermediate_size * n_shared` for the device map. The loader size changes were derived by hand (DeepSeek MoE layers
  -12288 bytes, GLM +3072 at the test's dims, F32, pack factor 2) and matched before the constants were updated.
Left as found, noted: Lite uses the MLA paged layout only on a CUDA device (DS2/DS3 whenever paged attention is on);
DS3's loader leaves the correction bias out of its size; the DS loaders do not divide q projection sizes by the pack
factor; the dense `up_proj` ISQ pattern has unescaped dots; loaders use `%` on `moe_layer_freq`, which panics at 0.

Review of the branch (subagent, against master and HF): no unintended change to weight paths, device mapping, ISQ
patterns, paged/MLA layout, rope, the GLM decode-graph flag or the GGUF-synthesised configs. Its findings, acted on:
- DS3 renormalised under sigmoid scoring only, ignoring `norm_topk_prob`; HF DeepSeek-V3 renormalises when
  `norm_topk_prob` (config default true) and always scales. DS3 now reads `norm_topk_prob` (default true) and shares
  GLM4-MoE's rule; the GGUF synthesis already writes the key from `expert_weights_norm`. Real V3/R1 configs (sigmoid,
  true) route as before; a softmax config now renormalises unless it says false. The new golden is the existing
  softmax one renormalised by hand (1.556148/0.943852, 1.61414/0.88586) and matched first time.
- The narrow-value kernel test only reached the tiled f32 path; two more cover mask, softcap (the full-qblock
  fallback) and bf16/f16 (`compute_full_row`). All three fail with the kernel fix reverted.
- Stale comments from before the fixes removed; `O_PROJ` named for the GLM GQA pattern; test-only items `pub(crate)`.
Also left as found: GLM4-MoE shards KV for tensor parallelism from `hidden_size / num_attention_heads` rather than
`head_dim`, which differs for GLM-4.5 dims; the loaders still report a `Standard` KV layout for MLA models (Run 44).
- CI `--cuda`: the three group-limited router tests panicked (`not implemented!`, `ops/topk.rs`). With the `cuda`
  feature built, `topk_unsorted` and the MoE gather backend's prefill sort always used the custom `ArgSort` op, whose
  CPU path panics, so a CPU-device DS2 group-limited model in a CUDA build crashed. `ArgSortOp` now sends non-CUDA
  tensors to candle's `arg_sort_last_dim`/`sort_last_dim`, and the callers' `cfg(feature = "cuda")` splits are gone.

Issues filed for what Run 47 left as found: #209 (MLA loaders report a Standard KV layout), #210 (GLM4-MoE KV shard
head dim), #211 (MLA paged layout device condition), #212 (`moe_layer_freq: 0`), #213 (loader sizing drifts), #214
(GLM4-MoE-Lite ignores `norm_topk_prob`). Writing #212 up showed the models use `is_multiple_of`, which treats only
layer 0 as MoE at frequency 0, so the loaders and models also disagree there.

## Run 48 - 2026-10-01 (time approximate)

Question: how much of the Qwen-VL family's wrapper and text code is one implementation in two copies?

Measured (`diff` line counts between the pairs):
- `qwen2vl/mod.rs` vs `qwen2_5_vl/mod.rs`: the wrappers differ only in the vision tower type; the text model and
  config were already generic over the vision config.
- `qwen3_vl/mod.rs` vs `qwen3_vl_moe/mod.rs`: the wrapper bodies differ only in the text model type.
- `qwen3_vl/text.rs` vs `qwen3_vl_moe/text.rs`: 196 lines. The MoE text config is a superset of the dense one, and
  with no experts the MoE layer selection builds every layer dense. The real differences: the dense model uses
  `F32RmsNorm` for the layer and final norms where the MoE one uses the fused `RmsNorm`, and the dense MLP casts its
  output back to the input dtype.
- `qwen3_5/mod.rs` vs `qwen3_5_moe/mod.rs`: 60 lines, but the dense model carries MTP speculative decoding and the
  DFlash drafter (text 3135 vs 1005 lines) and the two use different decode MRoPE position helpers. Not a type-level
  merge; left for its own investigation.

Pinning first: there were no model-level tests for any of these. `inference_nn::testing` now holds the tiny
random-weight fixtures the DeepSeek-family tests used (moved, not copied; those 27 tests pass unchanged), plus
`load_synthesized`, which makes up each tensor a loader asks for at the requested shape, seeded by name, with the
MLX-layout probes answered absent. Two snags: the quantised linear layers check `contains_tensor` before loading,
so presence is "everything but the listed prefixes", and MoE expert layout detection reads tensor shapes up front,
so the stacked expert shapes (HF's transposed `[E, H, 2I]` / `[E, I, H]`) are declared. Text-only prefill snapshots
for Qwen2-VL, Qwen2.5-VL, Qwen3-VL and Qwen3-VL-MoE; the Qwen2 pair give identical logits, as they should with the
vision tower idle. The Qwen2 snapshots also pass with the pre-refactor wrapper files checked out.

Changes:
- `QwenVlModel<V: QwenVlVision>`: Qwen2VLModel and Qwen2_5VLModel are aliases; `compute_rope_index` is a free function.
- One Qwen3-VL text config and text model; a model without experts keeps the F32 norms. Qwen3VLMoEModel is an alias.
- Lines: the four Qwen-VL modules went from 11122 to 9512; the branch is -2251/+958 including the moved fixtures
  and the new tests.

Next: the Qwen2-VL and Qwen3-VL input processors (1501 of ~1900 lines differ, so a spec-driven share, not a merge).

Review of the branch (subagent): no behaviour change for real checkpoints of the four models. Acted on:
- Defaulting the MoE fields turned a missing `num_experts_per_tok` into `top_k = 0` routing and a missing
  `num_experts` into a misleading dense-weights error, and let the dense loader take a MoE checkpoint (sized and
  ISQ'd as dense). `TextConfig::check_experts` now runs in both loaders: qwen3vl rejects experts, qwen3vlmoe
  requires nonzero experts, top-k, expert width and `decoder_sparse_step` (whose 0 already panicked the loader's `%`).
- The F32 snapshots could not see the norm choice (F32RmsNorm and the fused RmsNorm agree far inside 1e-4 in F32)
  or vision-side weight names (a text-only prefill never runs the tower). Added BF16 snapshots for dense and MoE,
  which fail when the norm choice is flipped, a pinned digest of every tensor name each load reads, and a check that
  every `residual_tensors()` name is one the load read (the names ISQ and UQFF serialise). With the pre-merge Qwen3-VL
  sources checked out, all of these pass unchanged; only the new validation test fails there, as it should.
- Narrating comments carried over from the MoE text file removed; the dense file's imatrix note restored as one
  line; unused `max_window_layers`/`use_sliding_window` dropped; `TextNorm::new` takes the config, not a flag.
Left: HF uses the F32-then-cast RMSNorm for Qwen3-VL-MoE too, so the fused norm there is a small BF16 rounding
difference from HF that predates the branch; a real-checkpoint parity run would say whether `TextNorm` can go (#215).
`inference_nn::testing` stays compiled into normal builds: a dev-dependency feature would build inference-nn and
everything above it twice (test and non-test feature sets).

## Run 49 - 2026-10-01 (time approximate)

Question: how much of the three `load_model_from_path` copies (normal 479, multimodal 664, embedding 339 lines) is
one load, and what actually differs?

Finding (`diff` of the function bodies): most single steps were already shared `super::loading` helpers; the
duplication was the orchestration around them. Two blocks repeat in all three:
- devices, weight sources, map setting, mapper, ISQ plan, attention choice, load metadata, the weight-mode log;
- the weight dispatch: tensor parallel or not, times plain, LoRA or X-LoRA, times prepared source or files.
The real differences, kept as explicit inputs:
- the config: normal sizes everything from the runtime config (after `max_model_len`); multimodal sizes devices,
  the device map, the ISQ plan and a tensor-parallel mapper from the source config but builds the model from the
  runtime config.
- matformer: both load the slice for the model, but only multimodal applies it to device-map sizing.
- `non_mapped_unpacked` (multimodal), the multimodal `auto_device_map_params` adjustment, embedding's fixed
  organization and no LoRA, prepared source or matformer.
- tensor-parallel X-LoRA uses the distributed mapper, and a tensor-parallel LoRA load with no prepared source reads
  the weight files (the sharded var builder is dropped). Both kept.
- multimodal's prepared-source LoRA path built a plain `LoraLayerRegistry` where everything else used
  `new_dynamic_lora_registry`; that only differs for the Qwen3-Next text architecture, so sharing it changes nothing.

Changes: `open_load_session` returns a `LoadSession` and the mapper; `load_model` (generic over a small
`BuildModel` trait implemented for the three loader trait objects) builds the model, with X-LoRA as a hook.
The per-pipeline `weights_vb`/`load_from_files`/`load_with_dynamic_lora` are gone. The three functions went from
1482 to 931 lines; core is -901/+611.

Checks: the tiny engine tests drive all three pipelines (plain, ISQ, UQFF write and reload, calibration, paged
multimodal) and pass. LoRA had no test, so `llama_tiny::a_lora_adapter_applies_only_when_a_request_selects_it`
pins it (no adapter decodes like the base model, the adapter moves the logits); it passes on master's loader too.
Still untested: X-LoRA, tensor parallel, prepared-source loads.

Drifts left as found: the normal pipeline ignores the matformer slice when sizing the device map; multimodal sizes
from the pre-`max_model_len` config; multimodal's LoRA qk-rope layout check ignores X-LoRA (it has no X-LoRA path).
Filed: #218 (the config drift, with the matformer note) and #219 (the untested load paths).

Review of the branch (subagent): every case matches master, across all 12 weight-dispatch combinations and each
step's config. Low items, accepted as they are: multimodal prepared-source LoRA now builds its registry with
`new_dynamic_lora_registry` (same result for every config that exists); kinds that hit `unreachable!()` now load as
plain, though no builder produces them; normal's matformer slice and the LoRA runtime `expect` now run before the
devices are set up, which only changes which error shows first; the config trace logs after the ISQ plan. Fixed: an
empty `impl`, a redundant destructure field, a doc on `open_load_session` that was wrong under tensor parallelism,
two comments restating field names. CI passed (CPU 2333, CUDA 2654) before these cosmetic fixes.

## Run 50 - 2026-10-01 (time approximate)

Question (#218): does the multimodal pipeline sizing from the pre-`max_model_len` config change any load?

Traced every consumer of the sizing config in `open_load_session` and the tensor-parallel mapper for the four
multimodal loaders that rewrite `max_position_embeddings` (Qwen3.5, Qwen3.5-MoE, Muse-Glimmer, Gemma 4):
- `get_device_layers` takes `max_seq_len` from the auto params; its paged-KV estimate hands `calculate_cache_config`
  an explicit `max_seq_len * max_batch_size`, so `model_config().max_seq_len()` (the fallback) is never read there.
- layer sizes, activation sizes (the params' `max_seq_len` again), the tensor-parallel decision (head counts) and
  the ISQ plan read nothing context-dependent.
Finding: latent, not live; no load changes today. The issue overstated it and got a correcting comment.

Change: the multimodal session, its auto device map adjustment and the tensor-parallel mapper now take the runtime
config, as normal's do; the UQFF artifact still keeps the source config. Every pipeline now sizes and builds from
one config, so `ModelLoadInputs::session_config` is gone. No test can see the difference, since nothing reads it.

## Run 51 - 2026-10-01 (time approximate)

Question: which of the model crates' local MLP structs are copies of `inference_nn::layers::Mlp`?

Survey: 56 MLP-like structs. Fingerprinting (fields, constructors, projection names, activation handling) the
gated text-model ones: six build exactly the shared Mlp's column/row-parallel `gate_proj`/`up_proj`/`down_proj`
with no bias and `act(gate) * up`: Qwen2-VL text, Qwen3-VL text (dense layers), Qwen3-MoE (dense layers),
PaddleOCR-VL text, the LLaVA Llama LLM and MLlama text. The rest differ in kind: merged `gate_up_proj` on
replicated layers (Phi-3, Phi-3-vision, Phi-4 with static LoRA), biases (Voxtral, Mistral3 vision), matformer and
activation sparsity (Gemma 3n), `QLinear` (Idefics2), `w1/w2/w3` naming (LFM2), Granite's fused `input_linear`, and
the X-LoRA copies, which are built on LoRA layers.

Pinned first: Qwen3-MoE (layer 0 dense, layer 1 MoE, per-expert shapes declared) and LLaVA 1.5 got synthesized
prefill snapshots plus name digests; the Qwen-VL tests and the PaddleOCR-VL engine tests covered the rest.

Change: five of the six now use the shared Mlp (MLlama's takes a `candle_nn::Activation`, so it stays). LLaVA's
AnyMoE expert path passes its SiLU and no quantization config explicitly, as before. Lines: the model code is
-350/+37. Every pin, F32 and BF16, is unchanged, and the `--cuda` run's real-checkpoint PaddleOCR-VL checks
(greedy ids against transformers, ISQ Q8_0 OCR text) pass.

Review of the branch (subagent), acted on:
- Which forward runs: for unquantized loads with no immediate ISQ or weight source, `ColumnParallelLayer::new_packed`
  succeeds and the gate/up run as one packed matmul into `split_mul_and_act`/`fused_split_glu`; `quantized_ffn`
  (fused CUDA/Metal gate-up, CPU shared-LHS gemv) only runs when packing is declined (immediate ISQ, UQFF or another
  weight source, GPTQ/AWQ, bias). Prequantized block-FP8 checkpoints now get the packed BlockwiseFp8 gate/up.
  PaddleOCR-VL alone did `silu(gate) * up` with two roundings, so its BF16 numerics moved by ulps; the GPU parity
  check above still passes.
- A fix this brings: master's Qwen3-MoE dense MLP built `up_proj` row-parallel and `down_proj` column-parallel
  (swapped), so tensor-parallel loads with dense layers (`mlp_only_layers`, `decoder_sparse_step > 1`) sharded them
  on the wrong axes. The shared Mlp shards them correctly; single-rank loads are unchanged.
- The dropped dtype cast in Qwen2-VL/Qwen3-VL was not always a no-op: on sm_89+ `FP8Linear`'s cuBLASLt path returns
  BF16 whatever the activation dtype, so an F16 model with F8E4M3 ISQ on its MLP would hand BF16 to the residual
  add. Fixed at the source: that path now returns the activation dtype, as the dequantize path and every other
  QuantMethod do. This machine is sm_86, where the path never runs; the test for it is `#[ignore]`d for sm_89+.
- Style: `Mlp` imported where it was spelled out; LLaVA's AnyMoE construction reuses its size locals.

## Run 52 - 2026-10-01 (time approximate)

Question: how much of the loaders' device-map sizing (`layer_sizes_in_bytes`, `non_mapped_size_in_bytes`) is one
calculation written out per loader, and does it agree with the models?

Measured: 53 loaders, about 5200 lines of sizing. `standard_non_mapped_size_in_bytes` already covers embeddings,
final norm and lm_head for 18 of them; the per-layer arithmetic is hand-written everywhere. Diffing each loader's
`layer_sizes_in_bytes` against Llama's: Mistral and SmolLM3 are identical (0 lines), Idefics2/3, Mistral3 and
MiniCPM-o differ by 1, LLaVA/LLaVA-Next by 3, Qwen2/Qwen2-VL/Qwen2.5-VL by 6 (q/k/v biases); Hunyuan dense, GLM-4,
Qwen3 (+ embedding, VL), Gemma/Gemma 2/EmbeddingGemma, PaddleOCR-VL, Mixtral, StarCoder2, Gemma 3 and the Phi-3
family differ by 9-24 (qk-norm, extra norms, explicit head_dim, merged gate_up, biases). MoE, hybrid and
vision-heavy loaders (Qwen3.5, Qwen3-Next, Gemma 3n/4, VLlama/VLlama4, Granite, LFM2) are 50-130 lines off.

Drift found while diffing (sizing vs model code vs the loader's own `model_config`):
- Mistral and Mistral3 size q/k/v/o with `hidden_size / num_attention_heads` while the models build them with
  `head_dim()`. For an explicit head_dim (Mistral-Nemo style: head_dim 128 where hidden/heads is 160) the device
  map overestimates every attention projection by 25%.
- Gemma 2 and GLM-4 size layers with the config's head_dim, but their loader `model_config` reports
  `hidden_size / num_attention_heads` as the K/V head dim, which the pre-load KV planning reads. Gemma 2 9B-style
  dims (head_dim 256, 3584/16 = 224) under-plan KV by 12.5%.

Next (proposed): a `DecoderLayerShape` in `inference_nn::loaders::sizing` (norm count, heads, KV heads, head_dim,
q/k/v and o biases, qk-norm, gated MLP width) that yields the per-layer elements and the `ModelConfigMetadata`, so
one struct feeds both and head_dim cannot disagree; pin every migrated loader's sizes and model_config at master
values first, so each value that moves is a drift to verify against the model code.

Run 52, results. `DecoderLayerShape` (norms, heads, KV heads, head_dim, q/k/v and o biases, qk-norm, gated or plain
MLP) now builds both `layer_sizes_in_bytes` (text decoder part) and `model_config` for 27 loaders: Llama, Mistral,
SmolLM3, Idefics2/3, Mistral3, LLaVA/LLaVA-Next; Qwen2, Qwen2-VL, Qwen2.5-VL, Qwen3, Qwen3-Embedding, Qwen3-VL,
MiniCPM-o; Gemma, Gemma 2, EmbeddingGemma, Gemma 3; Phi-2, Phi-3, Phi-3-vision, Phi-4-MM; GLM-4, StarCoder2,
Hunyuan dense, PaddleOCR-VL. Done by one agent per model crate after the Llama/Mistral pattern, each pinning master's
values first (configs with head_dim 32 against hidden/heads 16) and setting the flags from the model code.
Commands: per crate `cargo nextest run -p inference-models-<family> -E 'test(/sizing_tests/)'`, pins read from the
assertion output on unmodified loaders, then rerun after each migration.

Pins that moved (13), each against the model code:
- head dim: Mistral and Mistral3 sized q/k/v/o with hidden/heads (+40% at the test dims); Gemma 2, EmbeddingGemma,
  GLM-4, Qwen3 and Qwen3-Embedding planned KV with hidden/heads where the attention uses `head_dim`.
- norms: Gemma 2, EmbeddingGemma and Gemma 3 missed the pre/post feedforward norms; EmbeddingGemma and Gemma 3 missed
  q/k norms.
- biases: Qwen3 and Qwen3-Embedding counted q/k/v biases they don't load; Phi-3 counted an o_proj bias it doesn't
  load; GLM-4 counted q/k/v biases even without `attention_bias` (real configs set it, so unchanged for them);
  MiniCPM-o missed the q/k/v biases of its Qwen2 LLM; Phi-2 missed its fc1/fc2 biases and the q/k layernorm biases.
Unchanged: Llama, SmolLM3, Idefics2/3, LLaVA/LLaVA-Next, Qwen2/Qwen2-VL/Qwen2.5-VL, Qwen3-VL, Gemma, Phi-3-vision,
Phi-4-MM, StarCoder2, Hunyuan dense, PaddleOCR-VL. Hand checks: Mistral 172544, GLM-4 (no bias) 173056, Qwen3
172800 bytes per layer.

Noticed by the agents, not changed (model code or out of scope):
- tensor-parallel KV shard computed from hidden/heads instead of head_dim in GLM-4, Qwen3 and Qwen3-VL (as #210 is
  for GLM4-MoE); Phi-2 passes `num_attention_heads` where `compute_kv_shard` wants KV heads (no GQA Phi-2 exists).
- loaders report the config `sliding_window` where the models only use it under `use_sliding_window` past
  `max_window_layers` (Qwen2 family, Qwen3), or report none where the model has one (Gemma 2/3), or one where the
  Llama text stack has none (LLaVA).
- Idefics2's non-mapped sizing counts one vision layer instead of `num_hidden_layers` of them (Idefics3 multiplies).
- Phi-2's affine final LayerNorm bias and PaddleOCR-VL's quantization-blind non-mapped sizing.
Lines: -1200/+778 across the 27 loaders, with 34 sizing pins added.

Review of the branch (subagent): every loader's flags match the model code and all 13 moves are justified (it
recomputed each). Acted on:
- The pins only covered KV heads and head dims; `max_seq_len`, layer count, hidden size and attention heads are
  passed by hand and were unpinned. The shared helper (now `inference_nn::testing::loader_sizing`, replacing five
  copies) returns all of them. With master's 27 loader files checked out, the new pins fail in exactly the 11 tests
  that hold the 13 known moves, each only in layer bytes or head dims; the planning metadata matches master in all
  27. `sliding_window` is not pinned: `ModelConfigLike` has no accessor for it, so pre-load planning never reads
  the loader's value (the runtime reads come from the model's own metadata). That makes #223 latent; corrected
  there.
- The two test modules in `sizing.rs` merged; the `norms` field documented.
Expected visible change: small Qwen3 checkpoints (head_dim 128 where hidden/heads is 64 or 80) now plan KV with 128,
so their pre-load KV budgets grow by 60-100%, matching what the model allocates.

## Run 53 - 2026-10-01 (time approximate)

Question (#210, #222): which models shard K/V for tensor parallelism with a head dim other than the one their K/V
projections are built with?

Command: every `compute_kv_shard(` call in the model crates, paired with the K projection width in the same
function. 34 call sites: 9 already pass the projections' head dim; 4 (Llama, SmolLM3, Llama 4, the LLaVA Llama
stack) build K with `hidden_size / num_attention_heads` too, so they are consistent; 19 pass
`hidden_size / num_attention_heads` while K is built `num_kv_heads * head_dim` with `head_dim` from the config
(Gemma, Gemma 2, EmbeddingGemma, Gemma 3n, Mistral and the LLaVA Mistral stack, GLM-4, GLM4-MoE, Qwen3,
Qwen3-Embedding, Qwen3-MoE, Qwen3-VL, Phi-3.5-MoE, GPT-OSS) or with a local `head_dim` that equals it (Mixtral,
StarCoder2, Qwen2, Qwen2-VL, Phi-2). Phi-2 also passed `num_attention_heads` as the KV head count.

Finding: `compute_kv_shard` only uses the head dim for `Shard::Offset { offset: kv_shard_id * head_dim }`, the path
when the world size exceeds the KV heads, so the first group misread real checkpoints there: GPT-OSS (head_dim 64,
2880/64 = 45), Qwen3-MoE 30B-A3B-style (128 vs 64), Qwen3 0.6B-4B and 32B, Gemma 7B (256 vs 192), Gemma 2 9B (256
vs 224), Mistral-Nemo-style (128 vs 160), GLM-4.5-Air (128 vs 42).

Change: all 19 now pass the expression their K/V width uses (`head_dim` in scope, `cfg.head_dim` for Qwen3-VL),
and Phi-2 passes `num_key_value_heads()`. For the second group the value is unchanged. No test covers it: the dummy
`Comm` reports world size 1 whatever it is built with, and the ring backend needs live peers, so a shard offset
cannot be exercised on one CPU process; the check is the pairing above plus the build (each `head_dim` is the
function's own).

## Run 54 - 2026-10-02 (time approximate)

Question: how much of the Qwen2-VL (1947 lines) and Qwen3-VL (1854) input processors is one implementation, and
what differs by design versus by drift?

Commands: function-by-function `diff` of `qwen2vl/inputs_processor.rs` and `qwen3_vl/inputs_processor.rs`, plus the
other Qwen-family processors. Qwen3.5 has no processor (it reuses Qwen3-VL's); Muse-Glimmer's (1408) is shaped
differently (process_inputs 212 lines) and is not a third copy.
- `smart_resize` identical; `prepare_for_paged_prompt_planning` 55 of ~240 lines differ; `process_inputs` 216 of
  ~650; `preprocess_inner` 44 of ~110; `preprocess` 21 of ~85. Qwen3-VL already imports the shared helpers
  (`expand_media_placeholders`, `apply_mrope_position_delta`, ...) from qwen2vl.
Differences by design (model behaviour):
- video: Qwen3-VL reads a separate `video` preprocessor config, expands each video into timestamped per-frame spans
  (`expand_video_placeholders`), groups feature ranges per video and shifts whole video pad runs on prefix hits;
  Qwen2-VL treats a video as one placeholder run like an image.
- MRoPE: Qwen3-VL's prompt MRoPE takes the vision start/end tokens (`qwen3_prompt_mrope`) and its own packed layout;
  it applies per-sequence MRoPE deltas to decode positions here, where Qwen2-VL applies them in the model.
- Qwen3-VL picks the recurrent batch kind from the host's staged batch width, for Qwen3.5's GDN layers.
Checked, not drift: Qwen2-VL clears `mrope_position_delta` for grid-less sequences on every step and Qwen3-VL only on
prompts, but the grids are set once and never cleared, so both clear exactly the text-only sequences.
Unresolved: Qwen2-VL builds the text inputs (`host.prompt_inputs`) before the placeholder-expansion block, Qwen3-VL
after it. Equivalent only if paged prompt planning always expands first; needs an image-input test to settle.

Coverage: no test feeds an image or a video through either processor end to end (#219), so a shared core would be
refactored blind. The common surface is roughly 600-700 lines (images identical, the step skeleton shared, video and
MRoPE behind a per-model spec).

Next (proposed): tiny-checkpoint engine tests that run one image and one video through Qwen2-VL and Qwen3-VL (decode
greedy ids and the MRoPE positions pinned), then a spec-driven shared processor core.

## Run 55 - 2026-10-02 (time approximate)

Question: can the Qwen2-VL and Qwen3-VL image and video paths run end to end on tiny checkpoints, so a shared
processor core has something to be checked against?

Command: `cargo nextest run -p inference -E 'test(/qwen_vl_tiny/)'`, with fixtures from
`crates/inference/tests/fixtures/qwen_vl/make_tiny.py` (byte-fallback tokenizer with the Qwen vision specials, a
Qwen-format chat template written there, 2-layer configs, preprocessor min/max pixels holding images to a few
patches; Qwen3-VL also gets a `video_preprocessor_config.json`) and weights recorded from the model constructors.
Each test runs one 56x56 image, a 56x56 plus an 84x56 image, and a 4-frame video, pinning greedy ids and prompt
lengths.

Findings, in order:
- Qwen2-VL's config failed to parse: `Activation` accepted `quickgelu` but not `quick_gelu`, transformers' ACT2FN
  name and the one HF writes for the Qwen2-VL vision tower. Released Qwen2-VL configs omit `hidden_act` (the default
  is QuickGelu), so they parse; any config that spells it out did not. Fixed with a serde alias and a parse test.
- Qwen2-VL and Qwen2.5-VL could not take a video through chat messages: their processor flattens messages to text
  (`MessagesAction::FlattenOnlyText`) and relies on the prefixer for placeholders, but the prefixer only had
  `prefix_image`, so every video request failed with "Qwen Video has 0 placeholders but 1 media inputs". Added
  `prefix_video` (`<|vision_start|><|video_pad|><|vision_end|>`, as HF's Qwen2-VL chat template renders a video).
- Qwen3-VL ran first time (its chat template places the media).
- Prompt lengths check by hand for Qwen2-VL: 27 text tokens and a start/end pair per medium; 56x56 is 4 merged
  patches (33), the 84x56 image resizes to 28x56 under max_pixels (+2 patches, 37), the 4-frame video is 2 temporal
  by 2x2 (8, 37). Qwen3-VL's video prompt (61) adds a timestamp per temporal patch.
- Run 54's open question: on this (CPU, non-paged) path Qwen2-VL's placeholders are expanded before its text inputs
  are built, or the prompt lengths could not come out as above; the ordering difference does not change this path.

Next: the shared processor core, checked against these pins and the existing processor unit tests.

## Run 56 - 2026-10-02 (time approximate)

Question: does one spec-driven processor core for Qwen2-VL and Qwen3-VL hold the Run 55 pins?

Change: `qwen_vl_inputs.rs` holds `prepare_for_paged_prompt_planning` and `process_inputs` once (`QwenVlInputs`, over
a `&dyn QwenVlSpec`); each processor implements the spec (name, preprocess, resize-validation factors, merge size,
video placeholder expansion, video pad runs per item, whether packed text-only prefill takes processor MRoPE, the
MRoPE position source). Qwen3-VL's per-video grouping/shift/packed layout became the generic forms with runs per item
(all 1 for Qwen2-VL, which reduces them to the old Qwen2-VL behaviour). Text inputs are built after expansion (Qwen3-VL
order). Lines: qwen2vl 1947 -> 1037, qwen3_vl 1854 -> 848, new shared 1026 (3801 -> 2911).

Commands: `cargo nextest run -p inference -E 'test(/qwen_vl_tiny|paddleocr_vl_tiny|qwen3_5_text_tiny/)'` (7 passed),
`cargo nextest run -p inference-models-qwen` (144 passed), clippy `-D warnings` on both crates and fmt clean,
`cargo check -p inference-core` clean.

Not covered by any test: paged/chunked-prefill and packed-prefill media paths (pins run the CPU non-paged path).
Differences found while merging, and what was done:
- correction to Run 54: both processors already returned early on decode with the same path (MRoPE deltas applied in
  the processor, `recurrent_batch_kind_for_input`); the later `is_prompt` branches were dead in both.
- kept per model (spec hooks): resize validation (Qwen2-VL needs patch and merge size; Qwen3-VL defaults and checks
  videos against its video config), merge size (Qwen2-VL errors when missing), video expansion, the MRoPE source
  (Qwen2-VL narrows grids to completed items), and whether packed text-only prefill takes processor MRoPE.
- fixed: both copies named "MLlamaInputProcessor" in the missing-tokenizer error; Qwen2-VL panicked (`expect`,
  `unwrap`) on a missing merge size, on the host input calls and on encoding, now errors.
- taken from Qwen3-VL: all videos are checked for empty frames before sizes (only which validation error a request
  with both problems gets); Qwen2-VL's prompt MRoPE now reads the vision start/end ids from the tokenizer, which its
  feature recording already required; Qwen2-VL builds `input_ids_full` from the sequence when it has rope grids but no
  new media, which its model reads only when there are no prompt position ids (never, once grids exist).
Review of the branch (subagent): no behaviour change on paged and chunked prefill, prefix-cache hits, packed prefill,
mixed batches, MRoPE or decode for either model; it traced `prepare_for_paged_prompt_planning` running when a
request is added (`engine/add_request.rs`) and on every prompt step (`pipeline/step.rs`), so the text-input order
cannot differ in practice. Acted on: the panic-to-error change covered Qwen3-VL and Qwen3.5 too (their host input
calls, encoding and id tensors), and the last two `expect`s (detokenizing, the preprocessor config downcast) are now
errors; unit tests for the shared helpers (one run per video groups and shifts exactly like master Qwen2-VL's
`shift_media_spans` at every prefix length, multi-run items cache or keep whole, empty and split items error). Some
error texts changed with the generic helpers ("spans per video", "its items expect"); nothing matches on them.
Still untested end to end: paged, chunked and packed media prefill, and mixed text/media batches.

## Run 57 - 2026-10-02 (time approximate)

Question (#219): do the Qwen-VL media paths hold under prefix-cache hits, chunked prefill, mixed text/media batches
and the GPU paged path, which the image/video pins (Run 55) never ran?

Commands: `cargo nextest run -p inference -E 'test(/qwen_vl_tiny/)'` (CPU), and on GPU
`cargo nextest run --profile cuda --features cuda --workspace -E 'package(inference) & test(/qwen_vl_tiny/)'`.
New tests per model: same-size images must not be served each other's prefix blocks, a hit must decode like a fresh
request; a chunked prefill (`with_max_prefill_chunk_tokens(3)`, below one image's tokens) must decode like one
prefill, for two images and a video; a text-only request in the batch must leave the image output unchanged. GPU
builds load with paged attention. The SDK gained `with_max_num_batched_tokens`, `with_max_prefill_chunk_tokens` and
`with_max_decode_steps_before_prefill` (the engine's `RuntimeSpec` had them; no builder set them).

Findings, in order:
- Qwen2-VL and Qwen2.5-VL never enabled prefix caching (`supports_prefix_cacher` defaulted to false) although their
  processor registers media spans like Qwen3-VL's; enabled, and the cache test passes (hits decode like fresh
  requests, same-size images are kept apart).
- the non-paged prefix cacher refuses video hits by design (`search_for_matching_cache`, pinned by
  `normal_prefix_cache_rejects_video_hits`); the test expects video hits only with paged attention.
- short prompts got no image hit on CPU: the hit has to run past the media, so the cache test uses a longer prompt.
- every GPU run failed at first: the fixtures' head dim 16 is below the paged attention kernels' smallest (64; CUDA
  and Metal take 64-512). Fixtures regenerated at head dim 64 (hidden 128); prompt lengths unchanged, ids re-pinned.
- then, with engine logging switched on for the test (a temporary tracing subscriber, removed), three GPU failures,
  all present before #229 too (checked by running these tests on the pre-#229 processors):
  1. Qwen3-VL "video has 0 pad runs but grids expect 2": the paged scheduler prefills in chunks split at media,
     and a chunk before a video has none of its pad runs, but the expected runs came from the whole prompt's video
     grid. The spec now gives runs per video for the whole prompt (Qwen2-VL: one per grid row), and
     `video_runs_in_view` keeps the videos whose recorded token range lies inside the view's window; when no
     sequence in the batch has media no pad runs are collected, so none are expected either.
  2. Qwen3-VL "vision_start_token_id without matching vision_end_token_id": a chunk can end right after a vision
     start (the media feature begins at the pads), and `get_rope_index` required every start to close. A trailing
     start with no media pads after it is now text (the positions the full prompt gives); a span cut inside its pads
     still errors. Unit test added.
  3. Qwen2-VL mixed batch "apply-rotary expects rank 2 caches": `Qwen2VLRotaryEmbedding::compute_cos_sin` squeezes
     the batch dim, which only goes for batch 1, and the fused CUDA rotary takes one row per token. `forward` now
     flattens the caches with `flattened_mrope_cache`, as Qwen3-VL's qk-norm path already did.
- after these: all 8 Qwen-VL tests pass on CPU and on the GPU paged path, and the PaddleOCR-VL GPU parity tests
  still pass.
Review of the branch (subagent): the four source fixes are correct; three of the new tests were weaker than claimed
above, now fixed or removed:
- the "fresh" reference model had the prefix cache on (the SDK default), so image b's decode matched a model that
  could equally have served a's blocks; the reference is now built with the cache off.
- the chunked-prefill test never chunked: the setting only reaches the CUDA paged scheduler while other sequences
  decode (or hybrid models), and Qwen media features are unsplittable, so no boundary falls inside an image at any
  setting. Removed. What does cover chunked media prefill is the image/video pin passing on CUDA, whose paged path
  splits prompts at media boundaries (the path that hit failures 1 and 2), with CPU's single-prefill ids.
- the mixed-batch test let the batched image request hit the first run's cached media blocks, so no media prefilled
  next to text; the cache is now off there. It also covers batched MRoPE decode, where failure 3 lived; whether both
  prefills share one step depends on timing, and the CPU scheduler never batches different lengths.
Also from the review: `prompt_media` re-tokenized and re-committed text-only sequences in a media batch, resetting
their tokens, prefix length and KV slots mid-step (a real BPE tokenizer can change tokens on that round trip);
existed before #229 for Qwen3-VL and became reachable for Qwen2-VL with failure 3 fixed. Text-only sequences are now
skipped. The SDK doc for `with_max_prefill_chunk_tokens` now says when it applies.

## Run 58 - 2026-10-02 (time approximate)

Question: fix #224, #225 and #212, each pinned by a test that fails on master's code first.

- #224, Idefics2: the new test `idefics2_sizes_every_vision_layer` (1 vs 3 vision layers must differ by two
  hand-computed SigLIP layers, 60032 bytes) got 0 on master: `non_mapped_size_in_bytes` added the vision layer once.
  It now multiplies by `vision_config.num_hidden_layers`, which the encoder builds (`idefics2/mod.rs`).
- #225, Phi-2: checking the final LayerNorm bias against the model turned up a larger bug. transformers'
  `PhiForCausalLM` builds `lm_head = nn.Linear(..., bias=True)` and microsoft/phi-2's index ships `lm_head.bias`
  (and `model.final_layernorm.bias`), but our Phi-2 built its lm_head without a bias, so every logit was missing its
  learned bias. Test `phi2_loads_and_sizes_its_head_and_final_norm_biases` failed with "lm_head.bias is not loaded";
  the head is biased now (the X-LoRA Phi-2 already was; GGUF binds `lm_head.bias` to llama.cpp's `output.bias`), and
  the non-mapped size counts both biases.
- #225, PaddleOCR-VL: counting an untied lm_head matches the model, which always builds one; the real gap was that
  the embedding and head ignored the quantization argument. They now go through `language_model_pack_factors` like
  every other loader (no quantization: the same sizes).
- #212: `moe_layer_freq: 0` panicked in the DeepSeek-family loaders' `%` while the models' `is_multiple_of` treated
  only layer 0 as MoE. DeepSeek-V2, DeepSeek-V3 and GLM4-MoE-Lite configs now reject 0 at parse time ("moe_layer_freq
  must be at least 1", tested per model), so the loader uses the model's rule.

## Run 59 - 2026-10-02 (time approximate)

Question: what do Qwen3.5 dense (`qwen3_5/`, 6386 lines) and Qwen3.5-MoE (`qwen3_5_moe/`, 1790) share, and is
merging them worth it?

Commands: item-by-item `diff` of `qwen3_5/text.rs` and `qwen3_5_moe/text.rs`, the configs and wrappers; the
released Qwen/Qwen3.5-35B-A3B `config.json`.
- already shared: `GatedDeltaNet` (inference-nn), `qwen3_5::packed_gdn`, `qwen3_5::packed_visual`, `RopeParameters`;
  `impl GdnConfig for TextConfig` is identical in both (29 lines).
- the decoder layers differ only in the MLP (`Mlp` vs `SparseMoeBlock`) plus the dense model's quantized-input
  plumbing; the wrappers' `mod.rs` differ in 60 lines.
- `FullAttention` diverged: the dense one (317 lines) has merged QKV, grouped output-gate handling, activation-
  quantized fused input paths and speculative hooks; the MoE one (164) has none, an older snapshot.
- the text models: dense 1466 lines (MTP head, speculative verification, DFlash drafter, spec graph state), MoE 401.
Finding beyond duplication: the MoE config has no MTP fields, while Qwen3.5-35B-A3B ships
`"mtp_num_hidden_layers": 1` (and `attn_output_gate: true`, head_dim 256), so our MoE ignores the checkpoint's MTP
head; MTP speculation and DFlash exist only for the dense model.

Options weighed: (1) one text model generic over its MLP kind, including the MTP block (the MoE checkpoint's MTP
layer is MoE), with MoE pins first and MoE MTP as its own step: about 1000 lines and MoE gains the fast attention
paths and MTP, at the cost of changing MoE behaviour with no real-checkpoint check that fits a 24 GB GPU easily;
(2) move MoE onto the dense attention only (about 150 lines, the fast paths, no MTP); (3) leave it and file the gap.

## Run 60 - 2026-10-02 (time approximate)

Question: does Qwen3.5-MoE run on the dense Qwen3.5 text model and wrapper (option 1 of Run 59 without MoE MTP)
without moving its prefill pins?

Change: one `TextConfig` (MoE fields default to "no experts", `intermediate_size: Option`, `check_experts(moe)` per
loader, MoE consistency in `validate`); `qwen3_5/feed_forward.rs` holds `FeedForward::{Dense, Sparse}` with the moved
`SparseMoeBlock`; `qwen3_5_moe` is a 4-line re-export module. A MoE text model given the MTP flag is a load error.

Command: `cargo nextest run -p inference-models-qwen`.
- dense F32 pin and MoE F32 pin pass unchanged, both tensor-name digests unchanged.
- MoE BF16 pin moved: old probes [-1.1015625, -0.6640625, 4.3125, 6.625], sum 32.989548, l2 52.179066; new
  [-1.09375, -0.671875, 4.3125, 6.625], sum 32.894012, l2 52.16037.
- bisect 1: feeding the old 3-plane text MRoPE positions instead of the dense 2-D text positions: no change (still the
  new values). Not the cause.
- bisect 2: replacing the dense output gate `ops::mul_and_act(gate, y, Sigmoid)` (fused GLU kernel, which on CPU
  computes sigmoid(gate) * y in f32 and rounds once) with the old `y * sigmoid(gate)` (two BF16 roundings): all three
  pins pass. That is the whole move; reverted, pin left unedited for review.
Implication: the move is a rounding change from MoE now running the dense fused output gate, not a routing or
weight change (F32 is bit-stable within tolerance and names are unchanged).
Accepted: the BF16 pin is updated with master's values in its comment. The dense model already runs that fused gate
for dense checkpoints, so MoE now matches dense; HF computes the gate in the model dtype, so neither rounding is
HF-exact. Differences between the copies and how they went (from the merge):
- the MoE copy rejected dynamic LoRA on `language_model.model.*` names (its LoRA sites use the HF names, so adapters
  would silently not match); dense lacked the guard and now has it too.
- dense paged attention with no metadata and no mask panicked (`assert!`); it now errors, as MoE did.
- MoE wrote residual tensors under `model.language_model.*` even for `language_model.model.*` checkpoints; dense keeps
  the checkpoint's prefix, which is what the merge keeps.
- MoE gains merged QKV, grouped gating, the quantized fused input paths, fused add+norm and the fused output gate, and
  the speculative-target implementation (built-in MTP excepted); DFlash is allowed.
Lines: 277 added, 1835 removed. Not run: CUDA and Metal for MoE (the pins are CPU), a real MoE checkpoint, ISQ/UQFF.

## Run 61 - 2026-10-02 (time approximate)

Question: do Run 60's review findings hold up, and does Qwen3.5-MoE run on the GPU paged path?

Review corrections:
- the LoRA namespace guard Run 60 credited to the MoE copy was based on a false premise. `validate_consumption`
  already fails loudly when adapter tensors go unused, and the guard rejected a dense setup that used to load. Removed
  it, along with its test.
- the MoE MTP refusal now sits inside the "no MTP head loaded" branch, so a MoE model without `--mtp` gets the plain
  "not loaded" error.

New engine test: `qwen_vl_tiny::qwen3_5_moe_text_and_image`, run on a tiny synthesized Qwen3.5-MoE checkpoint
(`make_tiny.py` `qwen3_5_moe`, 4 layers, 4 experts, top-2). It decodes text and image prompts. On CPU it pins F32
traces; with CUDA it compares a GPU BF16 build with a CPU BF16 build. The recording support gained
`record_checkpoint_with_shapes`, because MoE expert layout detection reads the declared tensor shapes.

GPU findings, from a temporary tracing subscriber:
- `causal_conv1d_cuda` only takes F16/BF16, so the GPU side runs BF16.
- with 32-wide experts, `moe_gemm` threw a C++ exception that aborted the process. Its K tile is 64. The Rust wrapper
  now bails with an error when `size_k % 64 != 0` (`MOE_GEMM_K_TILE`). Before the fix, decode-graph precapture died;
  after it, precapture failed gracefully and graphs were captured lazily.
- the fixture experts were widened to 64, so that `moe_gemm` graph capture actually runs. This moved the F32 pins, as
  expected for new weights, and they were re-pinned.

BF16 calibration on the 32-wide fixture:
- GPU BF16 vs CPU BF16: the ids were equal at every step, with a largest logprob gap of 0.15 (text) and 0.17 (image).
- CPU BF16 vs CPU F32: the ids differ, with logprob gaps above 1.2.
- the tolerance is therefore 0.25 (`BF16_LOGPROB_TOLERANCE`).

Command: `cargo nextest run --profile cuda --features cuda --workspace -E 'package(inference) &
test(/qwen_vl_tiny|qwen3_5_text_tiny|paddleocr_vl/)'`.
Result: 14 passed, including the MoE test with 64-wide experts.

Implication: stage 2 is complete. Stage 3 is built-in MTP for MoE, whose MTP layer is an MoE `DecoderLayer`.

## Run 62 - 2026-10-02 (time approximate)

Question: does Qwen3.5-MoE built-in MTP work (stage 3), and does drafting keep greedy output on the CUDA paged path?

Change:
- The MTP layer now loads its feed-forward through `FeedForward::load`, which builds the sparse block for MoE.
- Both MoE refusals are removed.
- The MoE loader quantizes `mtp.*` (fc, attention, experts in both layouts, shared expert) and counts the MTP KV layer.
- Real checkpoint layout (published Qwen3.6-35B-A3B weight index): the MTP experts are stacked
  (`mtp.layers.0.mlp.experts.gate_up_proj` / `down_proj`, no `.weight`), like the main stack.

New tests:
- `qwen_vl_tiny::{qwen3_5,qwen3_5_moe}_builtin_mtp_keeps_greedy_output` (GPU only; MTP needs paged KV), run on tiny
  dense and MoE checkpoints with the MTP head recorded.
- A tiny sort padding test (CUDA).
- An ISQ regex test for `mtp.*`.

Findings, in order:
1. MoE MTP engine build aborted with "Rust cannot catch foreign exceptions".
   - gdb `catch throw`: `thrust::inclusive_scan` in `moe_gemm_wmma` during decode-graph precapture. The verify graph
     has several query tokens, so the MoE runs its prefill kernel.
   - compute-sanitizer: `cudaStreamSynchronize` during capture, from thrust's `par` policy.
   - Fix: the expert offsets are a lower-bound kernel over the sorted ids (no sync, temporary buffer or thrust).
2. Capture then succeeded, but replay hit `CUDA_ERROR_ILLEGAL_ADDRESS`.
   - memcheck: `bmul_bf16` wrote out of bounds on `cuGraphLaunch`.
   - Cause: `ArgSortOp::sort` (prefill MoE path) padded rows with H2D memcpys from malloc'd host buffers that are freed
     right after capture, so every replay reads freed host memory.
   - Fix: a device pad kernel. Restoring the old `sort.cu` makes the MoE MTP test fail again.
   - Latent: descending sorts padded with `numeric_limits<T>::min()` (smallest positive for floats; 0 for half/bf16,
     which have no `numeric_limits` specialization). The new test returned 1.17e-38 for a desc f32 row of negatives
     on the old kernel. Padding is now the typed infinity (half/bf16 spelled out), else max/lowest. Only ascending
     u32 MoE sorts use it today.
3. With graphs off, MoE MTP diverged from plain greedy at step 13 of 16. Probe with top-2 logprobs:
   - the plain run had an exact BF16 tie there (ids 18 and 74 at -1.4117); the MTP run picked 74;
   - the agreeing steps differ by up to 0.035 in logprob (wmma/chunked-GDN verify vs gemv/recurrent decode);
   - the dense run ties at step 1 as well.
   So exact text equality is the wrong check. The test now requires:
   - agreement up to the first id mismatch, at least 4 steps;
   - logprobs within 0.25 over the agreeing steps;
   - the mismatch only where the plain top two are within 0.1, or equal lengths if the runs never part.
   - Both pass with CUDA graphs on and off.
4. Review follow-ups: the length hole above, an ISQ regex test, the half/bf16 padding, and the regenerated
   supported-models doc row (it comes from `model_metadata.rs`).

Not covered:
- The test can't prove drafts were accepted (no speculative stats on the API).
- Neither Qwen3.5 loader sizes the MTP layer for device mapping; for MoE that is a whole expert layer.
- No real MoE checkpoint run.

Command: `./scripts/local_ci.sh --lint --tests --cuda --slim --bindings --docs --sweep`.
Result: exit 0, 2390 + 2712 + 1 tests passed.

## Run 63 - 2026-10-02 (time approximate)

Question: does device-map sizing count the built-in MTP head, and can the two Qwen3.5 multimodal loaders share one
implementation?

Finding before the change: neither Qwen3.5 loader sized the MTP head (fc, three norms, one full-attention decoder
layer). For MoE that layer holds the full expert set, and it loads on the non-mapped device. The two loader files
(about 400 lines each) differed only in the feed-forward ISQ patterns, the feed-forward sizing and `check_experts`.

Change:
- `loaders/qwen3_5.rs` generates `Qwen3_5Loader` and `Qwen3_5MoeLoader` from one `qwen3_5_loader!` with an MoE flag;
  `qwen3_5_moe.rs` is deleted. A type alias over a const-generic unit struct can't be used as a value
  (`Box::new(Qwen3_5Loader)`), so the two unit structs stay.
- ISQ patterns are shared lists placed under the main-stack prefix and under `mtp.layers.N`.
- Sizing is shared: `decoder_layer_elems`, with the feed-forward chosen by `is_moe`, is also used by the text loader.
  `non_mapped_size_in_bytes` adds `mtp_head_elems` when the injected `_inference_mtp` flag is set.
- `testing::load_synthesized` now returns each tensor read with its element count.

New tests: `qwen3_5{,_moe}_sizing_matches_the_loaded_weights`.
- Declared layer bytes equal the bytes loaded under `model.language_model.layers.`.
- The MTP non-mapped delta equals the bytes loaded under `mtp.`.
- Both pass exactly at pack 1. On master the MTP delta is 0, so that assertion fails there; the layer assertion is a
  regression guard only, since the formulas agree at pack 1.

Review notes, left as they are:
- ISQ: the multimodal path sizes the non-mapped device unpacked, so the MTP head is over-counted. That is
  conservative.
- `tune` and the doctor size from the raw `config.json` and have no MTP option, so they never count the head.

Command: `./scripts/local_ci.sh --lint --tests --cuda --slim --bindings --docs --sweep`.
Result: exit 0, 2392 + 2714 + 1 tests passed.

## Run 64 - 2026-10-02 (time approximate)

Question: can a bindings-based server read speculative decoding counters, and do the MTP tests actually draft?

Finding before the change: the engine logger kept `spec_*` atomics that the logging thread swapped to 0 each
interval, and it published the counts only through the Rust `metrics` facade. Only the Rust server installs a recorder
(Prometheus), so the C ABI, C# and Python had nothing.

Change:
- Core keeps one cumulative `SpeculativeStats` per model: drafts, proposed, accepted, accepted per position. The
  logging thread diffs it against its last snapshot, starting over when the counters fall below it after the warmup
  reset.
- Exposed as `Engine::speculative_stats`, `GET /v1/models/speculative_stats`, `inference_models_speculative_stats`
  (ABI 0.0.21), C# `SpeculativeStats()` and Python `speculative_stats()`, with a test at each layer.
- Staged drops stay Prometheus-only: they are counted in the scheduler and driver, which have no logger.

Finding: with the stats in place, the GPU MTP tests (tiny dense and MoE, n_predict 2, 16 tokens, two prompts)
verified 27 drafts and accepted 0 tokens, for both. A random-weight head is independent of the target, so with a
266-token vocabulary it agrees only by chance. The greedy-equivalence check therefore only exercises the reject path.
The tests now assert drafts were verified (and none for the plain model). Acceptance is left to a real checkpoint:
next, the Qwen3.8-27B GGUF's `nextn` layer.

Command: `./scripts/local_ci.sh --lint --tests --cuda --slim --bindings --docs --sweep`.
Result: exit 0, 2394 + 2716 + 1 tests passed, bindings included.

## Run 65 - 2026-10-02 (time approximate)

Question: does built-in MTP accept drafts on real weights, and does accepting them keep greedy output? The tiny
random-weight checkpoints only exercised the reject path (Run 64: 27 drafts, 0 accepted).

Survey first (GGUF MTP for the local Qwen3.8-27B IQ4_XS):
- The GGUF ships the head: `blk.64.*` (a full-attention layer) plus `blk.64.nextn.{eh_proj,enorm,hnorm,
  shared_head_norm}`, and `qwen35.nextn_predict_layers = 1`.
- llama.cpp's converter maps `mtp.layers.N` to `blk.{n_layers+N}` and fc / pre_fc_norm_embedding /
  pre_fc_norm_hidden / norm to eh_proj / enorm / hnorm / shared_head_norm.
- Our GGUF path subtracts the nextn layers and never loads them. The GGUF pipeline can't attach a speculative
  proposer, and MTP/DFlash are implemented only on the multimodal wrapper, not on `Qwen3_5TextModel`. That is a
  separate, larger change.
- Every published Qwen3.5 size ships `mtp.*` (15 tensors), so a cheaper check exists.

Command: `cargo nextest run --profile cuda --features cuda --workspace -E 'package(inference) & test(/qwen3_5_mtp/)'`
with `INFERENCE_TEST_QWEN3_5_MODEL=/mnt/data/models/Qwen3.5-0.8B` (BF16, paged, n_predict 2, two prose prompts,
thinking off).

Result:
- Greedy ids are identical with and without MTP: 40/40 and 25/25 (both end at EOS).
- Speculative stats: drafts 25, proposed 50, accepted 37 (0.74), accepted per position [22, 15].

Full CI: exit 0 (2395 + 2717 + 1); the test skips on CPU and passes on CUDA in 18.7 s.
Implication: the dense MTP accept path works on real weights. The test asserts exact greedy equality and an accept
rate of at least 0.3. MoE acceptance would need the 70 GB Qwen3.6-35B-A3B safetensors; not done. Next: GGUF MTP plus
moving speculative support to the text model.

## Run 66 - 2026-10-02 (time approximate)

Question: can Qwen3.5 speculative decoding (MTP, DFlash) live on the text model, so text-only checkpoints, and later
GGUF, get it too?

Finding: the wrapper's speculative impl (about 900 lines) used only `self.text` and four speculative fields
(mtp_n_predict, draft_lm_head, dflash, pending_prompt_tails), with no vision state. The text model meanwhile had only
the recurrent hooks.

Change:
- The impls moved onto `Qwen3_5TextModel`, along with the four fields. Four calls whose names collide with inherent
  methods are written as `Qwen3_5TextModel::X(self)`.
- The wrapper forwards the whole trait through a new `inference_nn::delegate_speculative_target!` placed beside the
  trait. Every method, defaults included, goes through `<Inner as Trait>::`, so an inherent method of the same name
  can't capture the call; e.g. the inherent `reserve_recurrent_decode_deferred_storage` lacks the proposer guard.
- `Qwen3_5TextModel::paged_kv_config` (full-attention layers plus the MTP layer) now backs both models' `model_config`.
- The text-only loader passes the injected MTP flag (it was hard-coded false), reports the hybrid paged-KV config
  (before, every layer got KV), and sizes the MTP head.

First text-only MTP run: "paged cache has no MTP layer". The normal pipeline built `layer_devices` for the cache's
layers only. The multimodal pipeline pads them to `model_config().num_layers()`, putting the MTP layer on the
non-mapped device; the normal pipeline now does the same.

Tests:
- `qwen3_5_mtp::text_only_builtin_mtp_accepts_drafts_and_keeps_greedy_output` builds a text-only view of the real
  Qwen3.5-0.8B (its text_config as `Qwen3_5ForCausalLM`, symlinked weights).
  Result: 40/40 and 25/25 greedy ids identical; 34 of 48 drafts accepted (0.71).
- The multimodal real test (37/50) and both tiny MTP tests are unchanged.
- A unit test checks that the text loader reserves the MTP layer and sizes the head as the multimodal loader does.

Command: `./scripts/local_ci.sh --lint --tests --cuda --slim --bindings --docs --sweep`.
Result: exit 0, 2397 + 2719 + 1 tests passed.
Next: GGUF bindings for `blk.{n}.*` / `nextn.*`, and speculative attach in the GGUF pipeline.

## Run 67 - 2026-10-02 (time approximate)

Question: does built-in MTP load and accept drafts from a GGUF checkpoint?

Survey:
- Native GGUF Qwen3.5 loads through a `NormalLoader` built over the prepared source, so it runs on the normal
  pipeline, which Run 66 made MTP-capable. No GGUF pipeline speculative work was needed.
- Missing pieces: the GGUF loader had no MTP flag, the bindings dropped the `nextn` blocks, and the synthesized config
  had no `mtp_num_hidden_layers`.

Change:
- `GGUFSpecificConfig.mtp` is set from selection and passed to the native normal and multimodal loaders.
- `bind_mtp` binds `blk.{n_layers+i}.*` to `mtp.layers.{i}.*` (the per-layer binding, factored out as `bind_layer`)
  and `blk.{n_layers}.nextn.{eh_proj,enorm,hnorm,shared_head_norm}` to `mtp.{fc,pre_fc_norm_embedding,
  pre_fc_norm_hidden,norm}`, with the Gemma norm offset. llama.cpp adds 1 to every `*norm.weight` after renaming the
  MTP tensors, the nextn ones included.
- The dense qwen35 config builder records `nextn_predict_layers`.
- qwen35moe GGUF resolves to Qwen3Next, which has no MTP, so it is left out.

Local Qwen3.8-27B IQ4_XS: not usable. It fails before MTP, because direct GGUF loading has no IQ4_XS
(`blk.0.attn_gate.weight uses dtype IQ4_XS`). That is a separate gap.

Instead: converted the real Qwen3.5-0.8B with llama.cpp's `convert_hf_to_gguf.py --outtype q8_0`, in a throwaway venv,
to an 834 MB file. The converter keeps `blk.24.*` plus the nextn tensors by default.

Command: `qwen3_5_mtp::gguf_builtin_mtp_accepts_drafts_and_keeps_greedy_output` with `INFERENCE_TEST_QWEN3_5_GGUF`.
First result:
- prompt 1: 40/40 ids agree;
- prompt 2: parts after 18 ids.
Probe (top-2 logprobs): at step 18 the plain run has an exact tie, ids 11 and 466 both at -1.3738525. MTP's verify
pass splits them by 0.125 and takes 466, the plain runner-up. The two paths move logprobs by up to ~0.12.

So all real-checkpoint MTP tests now use a tie-aware check:
- ids agree up to the first mismatch, and at least 16 agree;
- the swapped token must be the plain runner-up, within 0.25 of the top;
- equal lengths if the runs never part.

GGUF acceptance: 44 of 66 (0.67), per position [28, 16].

Review follow-ups:
- `--mmproj --mtp` now binds the head too. It had loaded without it and then failed with a misleading "pass --mtp".
- The Qwen3Next config no longer gets the key.
- `bind_mtp` checks `nextn_predict_layers` before reading `block_count`; tiny test archives have no block count.

Command: `./scripts/local_ci.sh --lint --tests --cuda --slim --bindings --docs --sweep`.
Result: exit 0, 2399 + 2721 + 1 tests passed.

## Run 68 - 2026-10-03 08:30

Question: can LLaVA 1.5 and LLaVA-NeXT run on the shared Llama and Mistral text models, instead of the
`llava/llava_llm/{llama,mistral}.rs` copies (705 + 848 lines)?

Survey:
- The copies have drifted a long way from the base models: `diff -w` gives 579 differing lines for Llama (606 + 705)
  and 692 for Mistral (690 + 848).
- The `LLaVALLM` trait only adds `embed` and `forward_input_embed`. The base models already have both:
  `get_input_embeddings` and `forward_embeds(input_ids, embeds, ctx)`.
- The constructors take the same arguments, load the same tensor names (`model.embed_tokens`, `model.layers.N.*`,
  `model.norm`, `lm_head`) and implement the same traits.

Pins first, committed on master's code:
- New `llava_tiny` integration tests: tiny LLaVA 1.5 (Llama text) and LLaVA-NeXT (Mistral text) checkpoints from
  `tests/fixtures/llava/make_tiny.py`, each running a text prompt and an image prompt, with greedy ids, logprobs and
  prompt-token counts pinned.
- `support/recording.rs` gained `record_checkpoint_seeded_by_name`, which seeds each tensor from a hash of its name, so
  a constructor that requests the same tensors in another order sees the same weights. The existing pins are
  unchanged.
- With identical name-seeded weights, the two text-only traces are identical. That is expected: Mistral without a
  sliding window is Llama.

Change: `LLaVALLM` is implemented for `llama::Llama` and `mistral::Model`, and the copies are deleted.
The `text_positions` tests that went through the copies' helper moved to `inference_nn::model::forward`.

Three findings along the way:

1. The base Llama constructor probes an optional `rope_freqs.weight` (GGUF-converted Llama 3). Both synthesized-weight
   harnesses list it as absent.
2. RoPE pairing:
   - Both LLaVA loaders reported `is_gptx = false` (adjacent pairing). The copies ignored the flag and always applied
     half-split RoPE, which is right for HF Llama and Mistral weights. The base models honor it, so the first run
     diverged (text-only first token 131 vs 149).
   - The loaders now report `true`, as the Llama and Mistral loaders do.
3. Images were spliced twice after a prefix-cache hit:
   - The copies used a `FullCache`, which prefix caching never reuses. On the base models' normal cache, the image
     prompt now reuses the text prompt's 7-token cached prefix, and the next decode step re-sent the pixel values:
     "LLaVA input has 0 image markers but 1 encoder outputs".
   - The LLaVA processors relied on `take_images` emptying the sequence, which a prefix hit does not. Like Qwen-VL's
     `!is_prompt` branch, both processors now attach media only on prompt steps.

Result:
- Every greedy id matches the master pins, on both models and both prompts.
- Logprobs moved by at most 2.5e-3, and `llava_llama_prefill`'s logit snapshot by at most 6e-4. The base path makes
  Q/K contiguous at different points and dispatches attention differently; the large tiny-model weights (std 0.5)
  amplify the rounding.
- Both pins now carry the shared path's values at the same tight tolerances. Run 68's old values are the ones above.

Lines: LLaVA's text stacks are gone. LLaVA now gets what the base text models have: prefix caching, fused paths, Llama
`rope_scaling` (the copies' plain RoPE ignored it), and the pre-quantized lm_head path (the Llama copy built lm_head
without the quantization config). CUDA decode graphs stay off, because the LLaVA wrapper keeps the trait default.

Review follow-ups:
- The loader test now asserts half-split RoPE for both LLaVA loaders.
- The tiny test asserts that the image prompt is partly served from the prefix cache, so the decode-after-hit path
  stays covered whatever order the requests run in.
- Not done: a Mistral sliding-window case. The fixture has no window, so the LLaVA-NeXT text trace equals LLaVA 1.5's.
Command: `./scripts/local_ci.sh --lint --tests --cuda --slim --bindings --docs --sweep`. Result: exit 0, 2408 + 2733 + 1 tests passed.

## Run 69 - 2026-10-03 09:40

Question: can Phi-3-Vision and Phi-4-MM build the shared Phi-3 text layers instead of their own copies?

Survey, `diff -w` of each model's Attention, Mlp and DecoderLayer against `phi3.rs`:
- Phi-3-Vision: 21 lines differ, all cosmetic (names and formatting).
- Phi-4-MM: 435 lines differ. It builds its linears through `linear_no_bias_static_lora` (the vision and speech LoRA
  merged at load), has its own `Phi4MMRotaryEmbedding` (partial rotary), and has no AnyMoE. Sharing it needs the layers
  to be parameterized over the linear builder and the rotary type. It is not done here.

Pin first, on master's code: `phi3v_tests::phi3v_text_prefill` is a synthesized-weight text prefill through
`Phi3VLoader`, pinned by its tensor-name digest and logit snapshot. The CLIP tower is fixed at ViT-L/14-336
(`PHI3V_CLIP_CONFIG`), so the test builds it at full size. It runs in about 1 s. An end-to-end tiny checkpoint like
LLaVA's would need ~300M random vision parameters, so that is not practical.

Change:
- `phi3::{Attention, Mlp, DecoderLayer}` are `pub(crate)`.
- Phi-3-Vision deletes its copies. `Config::text_config()` converts its config to `phi3::Config` (no attention
  scaling factor, no partial rotary, as its own RoPE config already had), and its layers and RoPE are built from that.
- The AnyMoE expert uses `phi3::Mlp`.
- The section banners in the file are gone.

Result: the pin holds exactly (same digest, same snapshot), and all 22 Phi crate tests pass. Lines: 295 removed, 119
added, 73 of them the new test.
- Review follow-ups: Phi-3-Vision's own `From<Config> for PhiRopeConfig` was dead once the RoPE is built from `text_config()`, so it is deleted. `Attention` and `DecoderLayer.self_attn` stay private; only the layer types, `Mlp::new` and the fields Phi-3-Vision reads are `pub(crate)`.
Command: `./scripts/local_ci.sh --lint --tests --cuda --slim --bindings --docs --sweep`. Result: exit 0, 2409 + 2734 + 1 tests passed.

## Run 70 - 2026-10-03 10:40

Question: can Idefics2 and Idefics3 use the shared SigLIP tower (`inference_nn::vision::siglip`) instead of their own
copies? The Idefics2 copy is about 450 lines inside `idefics2/mod.rs`; Idefics3 has `idefics3/vision.rs`.

Survey:
- `diff -w` of `idefics3/vision.rs` against `siglip.rs`: the algorithm is the same (patch-masked embeddings with
  bucketized positions, encoder, post layer norm). The shared tower adds `tgt_sizes` for MiniCPM-o. Everything else is
  names and config types.
- Both Idefics vision configs map field for field onto `SiglipVisionConfig`.

Pins first, on master's code: `idefics_vision_tests` builds each tower from synthesized weights and runs a fixed
two-image batch. The second image covers only 3x3 of its 4x4 patches, so the ragged position ids and the mask both
apply. Each tower is pinned by its tensor-name digest (identical for both) and an output snapshot.

Change: both models build `SiglipVisionTransformer` from a new `siglip()` config conversion. The copies are deleted;
the Idefics3 connector stays.

Result:
- First image:
  - Idefics3: matches master exactly.
  - Idefics2: moved by up to 1.5e-4 (probe -0.38771605 became -0.38786536). Its copy computed attention as its own
    matmul plus softmax; the shared tower uses `Sdpa`, the fused CPU path.
- Second, masked image: it moved (probes `[-0.795, -0.198]` became `[-0.877, -0.104]`).

Cause: the Idefics copies never masked padded patches.
- `CausalMasker::expand_mask` returns an additive mask: 0 for valid patches and `f32::MIN` for padded ones, as HF's
  `_prepare_4d_attention_mask` does.
- The copies cast that to U8, which makes both 0 and `f32::MIN` zero, then rebuilt a 0/-inf mask from it. The
  rebuilt mask was all zeros, so valid patches attended to padding.
- The shared tower uses the additive mask directly, which is HF's behavior.

New test: `padded_patches_do_not_reach_valid_ones` changes the pixels of the second image's padded patch row and
requires its 9 valid patches to stay bit-identical.
- With the mask it passes.
- With the mask dropped, a valid patch moves by 0.09, so the test catches the old behavior.

The tower pins are updated to the masked values; both models now pin the same ones, through one test.

Review follow-ups:
- The cast claim is confirmed for both backends: candle's CPU f32-to-u8 is a saturating `as`, and CUDA's
  `static_cast<uint8_t>` clamps under PTX. So Idefics2's `apply_mask_one_and_zero` was unmasked too.
- The tower tests share one config helper per model.
- Doc comments that only restated the function name are dropped.
Command: `./scripts/local_ci.sh --lint --tests --cuda --slim --bindings --docs --sweep`. Result: exit 0, 2411 + 2736 + 1 tests passed.

## Run 71 - 2026-10-07 15:35

Question (user): with the shared decoder (#324) merged and bundle shrinking set aside, what housekeeping is left
repo-wide, ranked?

Method: two read-only surveys (duplication outside the model crates, by `diff -w` of side-by-side blocks; hygiene:
`cargo machete`, uncalled pub functions, stale docs, style violations, open issues checked against the code), plus
incremental build timings after touching `inference-nn` and `inference-core`.

Build time (touch, then rebuild): workspace `cargo check --tests` 6.7 s after an `inference-nn` touch; the test build
(`nextest --no-run`) 12.2 s after `inference-nn`, 8.1 s after `inference-core`. Not the bottleneck; full local CI is
about 10 minutes, mostly CUDA tests and the clippy configurations.

Hygiene (done in this run's PR): 5 unused dependencies (`either` in inference-nn and examples, `tracing` in
inference-models-phi, `anyhow` in inference-kernel-build, and `derive_more`, unused once `ModelKind` lost its `From`); 16 uncalled pub functions in inference-nn and
inference-core plus the helpers only they used; `AdapterKind`, single-variant since the X-LoRA removal, folded into
`ModelKind::{Lora, GgufLora}`; CLAUDE.md's `FlashParams` pitfall showed fields that no longer exist; 59 banner lines
and the typographic non-ASCII in comments (box-drawing, dashes, arrows, smart quotes) replaced, keeping copyright
signs, quoted tokenizer tokens and names.

Open issues against the code: #223 is partly fixed (Qwen3's loader reads `decoder_spec().sliding_window()`; Qwen2,
Qwen2-VL/2.5-VL, Qwen3-embedding, MiniCPM-o, Gemma 2/3, LLaVA, Idefics2 and, not in the issue, Qwen3-VL/-MoE still
disagree with their models); #252's premise (the `flash-attn` feature) is gone; #219's X-LoRA item is gone. #209,
#211, #213, #214, #215 and #121 still hold.

Duplication outside the model crates, by duplicated lines (approximate, +/-30%):

```
NormalPipeline vs MultimodalPipeline (CUDA graphs, Pipeline impl, Loader, mixins)   ~1,100
C ABI extern wrappers (67 x ~18 lines) + hand-kept Python/C# declaration tables      ~1,000
ModelSelected: 9 variants re-declaring ~15 load options, destructured per consumer    ~800
inference-quant distributed layers: QuantMethod delegation x4, quant-config match x6  ~650
cuTile kernel scaffolding (config, registry, tuner, warm) per GEMM kind               ~600
vision Processor wrappers (12 near-identical files)                                   ~480
pipeline Loader boilerplate (load_model_from_hf x6, cacheless mixins)                 ~350
GGUF native loader paths and duplicated bindings helpers                              ~250
hand-written Sequence::new_waiting test calls                                         ~200
OpenAI request -> NormalRequest builders (chat, completion, core)                     ~150
paged-attention CUDA vs Metal host validation                                         ~150
```

Next, in order: this hygiene PR; #223 and the small loader fixes (#214, #209/#211/#213); `ModelSelected` common
options; the pipeline merge (pinned first, like the decoder); the C ABI table generating the binding declarations.

## Run 72 - 2026-10-07 17:13

Question: what do accessors on `ModelSelected` (option 1 of two; the owner chose it over flattening a shared struct,
which would keep the JSON but reshape the OpenAPI schema and the generated Python classes) actually recover?

Raw finding: 106 lines added, 130 removed, net -24. `dtype()`, `hf_cache_path()` and `sequence_limits()` replace the
per-variant matches in `get_auto_device_map_params` (six arms to one), `get_model_dtype`, tune's dtype mapping and
the quant module's cache-path helper. Negative result on Run 71's ~800 duplicated lines: nearly all of it is the
nine variants' field declarations and the per-variant construction in `serve.rs` and the SDK, which accessors cannot
reach; only the flatten (a public schema change) would. Recorded so the figure is not read as still on the table.

Check of the next item's figure before planning it (owner's request, after the ModelSelected miss): `normal.rs` vs
`multimodal.rs`, lines normalised (whitespace, comments, brace-only lines dropped), `difflib` matching blocks:

```
meaningful lines            1,577 (normal) vs 1,832 (multimodal)
in exact blocks >= 4 lines  961 (61% of normal.rs); >= 8: 823; >= 15: 637
raw normal.rs lines spanned 1,161 of 1,989
```

Largest blocks: a 66-line `too_many_arguments` helper, the CUDA-graph capture path (47 + 22 + 31), KV cache setup,
AnyMoE training hooks (41), `re_isq_model` (31), the chat-template load (28), `cleanup_cuda_graphs` (25), forward
input dispatch (41). Unlike ModelSelected this sits in function bodies, so a merge removes it; expected saving
~800-1,000 lines after hooks for the multimodal-only parts.

Next: the normal/multimodal pipeline merge, pinned first.

## Run 73 - 2026-10-07 17:31

Question: before the pipeline merge, which decode-graph behaviors do the two pipelines show on tiny checkpoints, and
can a test observe them? Command: `cargo nextest run --profile cuda --features cuda --workspace --lib --bins --tests
-E 'test(/gemma3_tiny::|qwen3_5_text_tiny::|llama_tiny::paged_gpu/)'`, with a `metrics-util` debugging recorder
reading `inference_cuda_graph_{events,dispatch}_total` per test process.

Raw findings:

- Head dims 16 and 32 decode through the gather path and report `model_unsupported`; graphs need a head dim the flash
  decode kernels serve (64 here). The Llama and Qwen3.5 text fixtures take `head_dim: 64` for these tests.
- f32 capture fails (`runtime_disabled` fallback); bf16 captures. Pins run bf16 paged.
- Llama text, rounds of 1, 3 and 5 concurrent prompts: 18 captures, 21 replays, no failures.
- Hybrid Qwen3.5 text (attention + recurrent layers): 18 captures, 27 replays. At head dim 64 the fixture first failed
  to load ("MRoPE sections span 8 dimensions, expected 16"): `mrope_section` must scale with the head dim.
- Text Qwen3.5 with builtin MTP: every verify step skips graphs with `speculative_conflict` (29 skips, no events);
  52 drafts. The multimodal pipeline graphs verify steps instead, so the merge must keep this split until it is
  deliberately changed (the plan's `GraphPolicy{speculative_verify}`).
- Gemma 3 (multimodal pipeline), image then text: 18 captures and 5 replays on the image request, 15 replays on the
  text rounds after it. Random weights settle on one token, so these pins mostly guard the path running at all.
- Graphs off (`INFERENCE_RS_CUDA_GRAPHS=0`): ids identical to graphs on in every case; first-step logprobs within
  0.03 (bf16, batch composition).
- Negative result: the Qwen3.5 text fixture was order-seeded, so adding the MTP layer moved every base weight and the
  MTP traces did not match the plain ones. Switched to name seeding; plain, graph and MTP runs then agree on ids.

Review of the first draft (negative findings kept): pinning only the first step's logprob pinned prefill, which never
takes a graph, so replay correctness rested on greedy ids alone; batch-1 bf16 logprobs move ~0.015 run to run, so a
tight tolerance is not available either. The pins now hold every step's logprob at 0.06, also assert no eager
dispatch, eager fallback or failed capture, and require every dispatch to stop at `disabled` when graphs are off.
`--stress-count 20` on the graph tests: 20/20 passed.

Implication: PR0a pins the graph behavior; PR0b (UQFF on the multimodal path, `re_isq`, encoder cache, text prefix
cache, mixed-length packed prefill) follows before any merge code.

## Run 74 - 2026-10-07 18:06

Question: the rest of the pins before the pipeline merge (UQFF write and reload on the multimodal path, in-place
re-ISQ, the encoder cache, the text prefix cache, mixed-length packed prefill). Command: the new
`gemma3_tiny::` and `llama_tiny::` tests under `cargo nextest run` with and without `--features cuda`.

Raw findings, including three defects the pins hit on the old code:

- Encoder cache on a repeated Gemma 3 image (prefix cache off, or the repeat never reaches the encoder): first
  request 0 hits / >0 misses, repeat >0 hits / same misses, same decode. Read through `Engine::cache_stats()`.
- Re-ISQ on a model loaded without ISQ fails ("requires the model to have been loaded with ISQ"), but
  `Request::ReIsq` had no reply channel: the engine logged a WARN and `Engine::re_isq` / `re_isq_model` returned
  Ok. Fixed: a `RequantizeRequest` responder the API awaits (`requantize_failed`), as calibration already did.
- Re-ISQ works from the loaded weights: Q4_0 then Q8_0 is not a Q8_0 load (first steps -3.6856 vs -3.6783), by
  design, so re-ISQ to a wider type keeps the narrower type's error at the wider type's size. The pins requantize
  downward (Gemma 3 Q8_0 then Q4_0, Llama Q8_0 then HQQ4) as recorded CPU traces, not against a direct load.
- Tiny Llama, Q4_0: sensitive tensors promote to Q6K, which cannot quantize 32-wide rows and falls back to Q5_1,
  whose CPU dot product debug-asserts an even block count (one block here). Test uses Q8_0 then HQQ4 instead.
- HQQ in a CUDA build: only the CUDA `dequantize` was compiled, so HQQ on the CPU failed with "Expected CUDA
  device". Fixed: dispatch by device, the ops-based path compiled in every build.
- Not fixed, owner's call: an ISQ load that writes UQFF loads the whole model unmapped onto the host
  (`materialize_device_mapper`, `resolve_map_setting`, `load_device`), so on a GPU the written model cannot run:
  Gemma 3 panics with a CPU QTensor under a CUDA matmul, Llama fails with a dtype mismatch (f32) or "rms_norm weight
  is on another device" (bf16/f16). `inference quantize` exits after writing, so only SDK/ABI callers that keep the
  model see it. Recording each tracked module's target device and swapping the runtime type onto it fixes the
  quantized layers only; norms and embeddings stay on the host. The UQFF pin runs on the CPU.
- HQQ host dequantization: 4-bit mean error 0.039, 8-bit 0.0023 on the unit-test weight. 3-bit returns padded
  output (3360 values for a 96x32 weight; 10 values per packed word, never trimmed), so 1-3 bit HQQ cannot
  dequantize here; those widths are commented out of `IsqType`, so only a pre-quantized checkpoint could reach it.
- Text prefix cache (Llama, paged on GPU builds): the repeat reports cached prompt tokens and decodes the same.
- Packed prefill has no observable of its own; the graph rounds (Run 73) already decode mixed-length concurrent
  prompts on the GPU with every step pinned, so a packing regression in output shows there. Whether packing stays
  enabled is a throughput question the pins do not cover.

Implication: pins complete for the merge. Next: PR1 (hybrid and graph helpers as free functions).

## Run 75 - 2026-10-07 19:03

Question: what does PR1 of the pipeline merge (the hybrid and graph helpers the two pipelines duplicated, as free
functions in `cuda_graph.rs`, and `recurrent_metadata` as an `EitherCache` method) recover?

```
git diff --stat                     5 files, 218 insertions, 324 deletions (net -106)
bundle (sm_86), parent vs PR1       file 105,469,168 -> 105,461,168 (-8,000); .text 55,252,562 -> 55,245,394 (-7,168)
```

Raw finding: the eight helpers (state-index snapshot and restore, recurrent checkpoint snapshot and restore, the
capture-attempt rollback, graph disable, the transition-log check, recurrent metadata) were the same code in both
files, differing only in `{err}` vs `{err:?}` in one warning. The bundle barely moves: fat LTO had already folded
most identical bodies, so the value is one copy to maintain. Not merged here, and kept apart on purpose: the text
pipeline's capture checks the transition log for `Decode`, multimodal's snapshot for `SpeculativeDecode`; and
only multimodal reclassifies a decode step as prefill from the paged metadata (`recurrent_batch_kind`). PR5
decides both.

Review follow-up: the repeated `with_recurrent_batch_kind(k).with_recurrent_metadata(cache.recurrent_metadata(k))`
chain (three times per pipeline) became `ModelForwardContext::with_recurrent_cache`; full CI rerun green.

The size check's +0.16 MiB against `scripts/bundle_size_baseline.json` predates this change (the baseline was
written several PRs ago); it is within tolerance.

## Run 76 - 2026-10-07 19:19

Question: what does step 2 of the pipeline merge (loader helpers) recover, and do the other loaders share it?

Raw finding: `load_model_from_path` in the text and multimodal loaders already ran through `loading.rs`; 232 of the
text version's 291 lines still matched multimodal's (difflib blocks >= 4), most of them calls with per-loader
projections of two identical prepared-source structs. One `PreparedSource` (multimodal's fields; the GGUF text
constructor sets the processor configs to None) lets `prepare_model_config`, `source_weight_files` and both load
inputs take it whole. The HF cache, Hub fetch and UQFF shards (`hub_model_paths`, with the fetch as a closure, since
embeddings return their own paths type), the chat template with prepared tokens, the LoRA runtime match and the UQFF
residual/generation-config choices became helpers; the embedding, GGUF and GGML loaders use the parts they repeated.

```
git diff --stat       6 files, 239 insertions, 284 deletions (net -45)
CI                    2489 CPU, 2873 CUDA tests pass; bindings pass
```

Negative result: the first cut (two-copy helpers only) was net -19; the gain came from the third and fourth users and
from taking the struct whole. Kept apart on purpose: the KV cache setup (the text pipeline sizes from the mapper's
unique devices, multimodal from the per-layer devices it materialized) and pipeline construction are step 3;
`generation_config` keeps its `Option<Option<_>>` argument, which its unit test builds directly; embeddings' UQFF
residuals ignore the MoQE organization and stay as they are.

## Run 77 - 2026-10-07 19:32

Question: step 3 of the pipeline merge: can both pipelines share one state struct and one constructor, and what
changes in behavior when the text pipeline adopts multimodal's KV layer devices?

Raw finding: the twelve fields both pipelines carried (tokenizer, template, id, metadata, mapper, graph state,
sparse-rejection workspace, generation defaults, tracked modules, source weights, dynamic LoRA) are now
`DecoderCore`; `DecoderCore::new` replaces `build_normal_pipeline` and multimodal's inline tail (CUDA drain,
recurrent reservation, paged KV config and engine, generation defaults with the block-diffusion cap, EOS, llg
factory, `GeneralMetadata`). Net +3 lines (4 files, 372 insertions, 369 deletions): the constructor's argument
struct costs what the duplicate saved; the payoff is step 5, where the two sets of mixin impls collapse.

Behavior found while merging the construction paths (review-verified):

- The text pipeline passed the mapper's unique devices to `calculate_cache_config`, whose FP8 `validate` indexes
  that slice by layer (`cache_engine.rs` ~60-80), so a multi-device map checked FP8 support against the wrong
  device for most layers. Both now pass the per-layer list. Sizing dedups devices, so single-device and ordinary
  multi-GPU sizing are unchanged; an MTP head on a device holding no mapped layer is now measured (it is where its
  KV is allocated).
- The text pipeline's `CacheEngine` took `model.device()`; it is `session.device` for every text model (the GGUF
  quantized Llama, which differs, is not a `NormalPipeline`).
- Multimodal's llg factory is built from the same final tokenizer, now inside the constructor.

CI: 2489 CPU, 2873 CUDA tests pass; bindings pass.

## Run 78 - 2026-10-07 19:52

Question: with the shared state in `DecoderCore`, can the two pipelines become one type, and does the text path keep
its behavior exactly?

Per-method comparison before writing it (difflib over each method pair): of 57 methods both pipelines had, 46 were
identical; the differences sat in the four CUDA-graph functions, `forward_step`, `requires_uniform_prompt_batch`,
`category`, `set_none_cache` and `get_input_processor_config`, plus eight methods only multimodal overrode (where
the text pipeline used the trait defaults). Planned steps 4 (one graph implementation) and 5 (one Pipeline impl)
merged into one: the graph code needs the model enum anyway.

Result: `DecoderPipeline` (`pipeline/decoder.rs`) over `DecoderModel { Text, Multimodal }` (Deref to
`SpeculativeTargetMixin`; `multimodal()` for the media-only hooks), `DecoderCore` and `Option<MediaState>`. Built from
the multimodal impls (the superset), with the text behavior kept where it differed: MTP verify steps skip graphs
with `speculative_conflict` at the same point in the check order, precapture bails with a drafter, no prefill
reclassification, no last-prompt attention, the text uniform-prompt rule, the trait-default processor, no media
state resets, no block diffusion. The loaders stay in `normal.rs`/`multimodal.rs` and build it.

```
git diff --stat                     5 files, 1743 insertions, 2548 deletions (net -805)
bundle (sm_86), master vs merge     file 105,453,744 -> 105,400,880 (-52,864); .text 55,239,890 -> 55,201,746
pins                                47 CUDA, 49 CPU tiny-model tests pass (graphs, text MTP skip, Gemma 3 graphs,
                                    re-ISQ, UQFF, encoder and prefix caches)
CI                                  2489 CPU, 2873 CUDA tests pass; bindings pass; size check passes
```

Review-verified: every Text method equals the old `NormalPipeline`'s (or the trait default it used); Multimodal is
unchanged apart from precapture asking `supports_cuda_decode_graphs()` instead of the same question with default
args (identical for every current model). Negative result on the expected "intended change": text now runs
`ensure_capacity(target_cuda_graph_cache_capacity(..))`, but with only q_len 1 shapes that computes 64, the default,
so graph cache capacity does not change. Removed in passing: a per-step clone of the paged metadata in the text
forward and a duplicated state-index restore during capture.

Implication: the pipeline merge's source goal is met (~1,100 duplicated lines estimated in Run 72; steps 1-4 net
about -850 with the helpers they added). The bundle gains little because LTO had folded the copies; the value is
one implementation. Optional next: graphed MTP verify steps for text models (plan step 6), now a one-line policy.

## Run 79 - 2026-10-07 20:10

Question: with one pipeline, can text MTP models graph their verify steps (plan step 6), and does anything text
lacks get in the way?

Change: `DecoderModel::graphs_speculative_verify()` and its two uses are gone, so text models with a drafter capture
and replay decode graphs for the fixed-width verify steps as multimodal ones did. A model that cannot hand over its
speculative graph state still skips with `speculative_conflict` (the guard after the shape checks).

Raw findings:

- Tiny Qwen3.5 text with builtin MTP: 29 captures, 30 replays, 49 drafts, greedy traces unchanged. The pin now
  asserts every skipped dispatch is a prompt (`prefill`), so verify steps themselves replay; `--stress-count 20`:
  20/20.
- Found in review, older than the merge: `speculative_prompt_chunk` never ran for text (the old text pipeline used
  the trait-default no-op; the merged one kept it behind the media state), so the MTP head never got the prompt's
  KV and DFlash never got its prompt context on text models. The last-prompt attention moved from `MediaState` onto
  the pipeline, and the drafter prefill now runs for text too.
- Real Qwen3.5-0.8B (`qwen3_5_mtp::`, deep profile), accepted/proposed draft tokens, with vs without the text prefill:

```
multimodal view        38/58 (0.66)   38/58 (0.66)   (unaffected, as expected)
text-only view         38/58 (0.66)   37/60 (0.62)
GGUF (text path)       37/50 (0.74)   36/50 (0.72)
```

  Greedy output identical in every case; text now matches the multimodal view. Random-weight tiny model: 1/98 vs
  0/98 accepted (no signal, as expected).

CI: 2489 CPU, 2873 CUDA tests pass; bindings pass.

## Run 80 - 2026-10-07 20:46

Question (owner: "fix those things"): make an ISQ load that writes UQFF servable on a GPU, and test DFlash on text.

Raw findings:

- UQFF on a GPU. The write builds the model unmapped on the host (CPU mapper and load device, layers captured on the
  CPU), so a GPU session failed at its first request. Recording each tracked layer's target device fixes only the
  quantized layers. Fix: the inner load returns `LoadOutcome::Written(shards)` after a GPU write, which drops the whole
  first load, and `loading::load_serving_written` loads the written shards onto the requested device (`UqffLoad::Reload`),
  for the text, multimodal and embedding loaders (embeddings had the same bug). `inference quantize` sets the new
  in-memory `UqffWriteConfig::artifact_only` and keeps its write-and-exit behavior. Review of the first cut found:
  - imatrix/calibration GPU writes would fail on the reload (the plan rejects them with `from_uqff`): a reload now
    drops them, the source ISQ type, and reads only the written shards;
  - the mode type had silently swallowed `write_uqff` + `from_uqff`: `UqffLoad::new` refuses it with the plan's message;
  - a GGUF (prepared) source would reload the GGUF weights, not the UQFF: it now errors after writing, pointing at
    `from_uqff`.
- Older bug found by the calibrated GPU test, also failing on master: calibration moved its inputs to
  `model.device()`, the requested GPU, while the write-mode weights sit on the host ("device mismatch in
  index-select"). A write-mode session now reports the host device; the dtype still follows the requested device,
  so the written files are unchanged.
- DFlash on text: a tiny v1 drafter fixture (`tiny_dflash`). Without windowed layers its own graphs never engage (no
  windowed KV pool); with `sliding_attention` layers the first request failed: `reshape_and_cache_flashinfer expects
  dense key heads, got [1, 27, 1, 64] / [1728, 64, 1728, 1]`, a one-head view whose head stride never addresses
  anything. The paged cache's layout check now ignores the head stride for one head. Then: target 29 captures / 26
  replays, drafter 11 captures / 29 replays, drafts > 0, greedy traces unchanged; `--stress-count 10` 10/10.
  Negative result: the tiny model cannot show whether the drafter got its prompt context (random weights accept 0
  either way, with or without the text prefill); the real-weights MTP numbers of Run 79 cover that dispatch.

CI: 2493 CPU, 2878 CUDA tests pass; bindings pass.

## Run 81 - 2026-10-07 20:57

Question: the C ABI table (housekeeping item 2, est. ~1,000 duplicated Rust lines plus hand-kept Python and C#
tables): measured before planning, as asked after the ModelSelected estimate missed.

```
entry points                 94 (#[unsafe(no_mangle)]): engine.rs 79, layout.rs 9, lib.rs 4, callbacks.rs 2
their lines (docs included)  1,939
  thin wrappers over a helper  55 fns, ~1,230 lines: json_call 29 (674), id_call 7 (191), stream_call 4 (89),
                               query_call 6 (68), response/file/session id 7 (142), engine_call 2 (65)
  custom bodies                32 fns, 710 lines (load, media, uploads, streams, blobs, strings, layout, callbacks)
copies of every signature    the Rust fn, inference.h (584 lines, the documented ABI), Python _native.py SIGNATURES
                             (~100 lines), C# NativeMethods.cs (373 lines, 94 LibraryImport declarations)
```

Raw finding: the estimate holds (~1,000 lines from the wrapper table). Not an undetected-bug class, though: the
header test checks names against the Rust exports, and the Python and C# coverage tests check names and C types
against the header, so drift already fails CI; generating the bindings removes the hand edits, not silent errors.

Plan: the header stays the single hand-written source (it carries the ABI's documentation). Step 1: a generator
renders Python's SIGNATURES and C#'s P/Invoke declarations from it, with a committed-matches check (docs-regen /
docs-check pattern). Step 2: a macro table for the 55 shaped Rust wrappers.

## Run 82 - 2026-10-07 21:10

Question: do the two ABI steps deliver what Run 81 measured, and does the generator hold against header changes?

Raw findings:

- Generator: the rendered Python table is identical in meaning to the hand-written one (same 94 names and ctypes;
  header order instead of the old grouping); C# differs only in `string?` on every string parameter and `IntPtr`
  for `nint` (the same type). The C# build needed two fixes found on the first compile: a header parameter named
  `string` (keywords now get `@`) and `#nullable enable`, which `<auto-generated>` files turn off.
- Review of the generator: correct for today's header, but rules that would silently declare a future one wrong:
  declarations with other whitespace were skipped (now the parse must account for every `INFERENCE_API`), any
  `out_` scalar pointer became a C# `out` (a counted array now stays a pointer), every `T **` was an out handle (an
  input array is now `IntPtr*`), and any `size_t` after a char pointer made a buffer (it must now be named `len` or
  `*_len`). `scripts/test_generated_bindings.py` pins these on synthetic headers and checks staleness in `--lint`.
  Re-rendering with the stricter rules changed no declaration, only C# line wrapping.
- Rust table: 39 of the 55 shaped wrappers fit one `entry_points!` line (the rest take media, uploads, a second id or
  several outputs); engine.rs 1,921 -> 1,368 lines (-553). The estimated ~1,000 counted the extra-parameter shapes,
  which stay written out.

Still hand-written and unchecked against the header, as before: the bindings' struct layouts (Python `Structure`s,
C# `Native*`) and the Python callback `CFUNCTYPE`s; the generator already parses both and could render them next.

## Run 83 - 2026-10-07 21:29

Question: does the ~650-line estimate for inference-quant's distributed layers hold, and what shape removes it?

Measured `crates/inference-quant/src/distributed/layers.rs` (4,304 lines):
- Four wrappers implement `QuantMethod` by hand over one inner layer: `RuntimeOutputLinear` (`inner`),
  `RowParallelLayer` and `ColumnParallelLayer` (`weight`), `ReplicatedLayer` (`0`). 92 of their methods (plus 11
  `QuantizedSerde` ones) are exact pass-throughs; the rest add a bias, all-reduce, remap rows or gate on the reduce.
- Four copies of the checkpoint quant-config match (GPTQ/FP8/BNB/AFQ/MXFP4), two of them behind the same
  tensor-parallel rejection, plus two more in `lib.rs` (`linear` and `linear_no_bias`, which differ only in the bias).

Finding while sharing the match: Row/Column passed `bias` to the BNB/AFQ/MXFP4 loaders, which load and add the bias,
and then loaded and added it again in the wrapper (the FP8 arm already passed `false`). Any BNB or AFQ checkpoint with
attention bias (Qwen2-style q/k/v) got the bias twice at world size 1. The review found GPTQ/AWQ does the same:
`gptq_linear` took no bias flag and loaded any bias tensor present, so GPTQ q/k/v (which fall back from the packed
loader to these layers) were doubled too. Separately, the CPU GPTQ loader's fallback for a module left unquantized
called `linear_b(.., false, ..)`, dropping a requested bias. MXFP4 also loads whole matrices (no shard), so it
now joins the tensor-parallel rejection; no model reaches that path today (GPT-OSS passes `&None` for attention).

Change:
- `delegate_to!(field: methods or groups)` generates the pass-throughs; groups `tracking`, `activations`,
  `raw_weights`, `dynamic_lora`, `serde`. Methods with logic stay written out.
- `checkpoint_linear(in, out, conf, bias, shard, vb)` in `lib.rs` is the one match; `checkpoint_parallel_linear`
  adds the rejection and passes `bias: false`. `linear_b` is the one body, `linear`/`linear_no_bias` call it.
- `gptq_linear` takes `bias` like the other loaders; its CPU unquantized fallback passes it on.
- Test `checkpoint_linears_add_their_bias_once`: an all-zero AFQ checkpoint with a bias, and (CPU builds) a GPTQ
  config over an unquantized module, through each wrapper output the bias once. With the old `bias` pass-through the
  AFQ case fails; with the old `false` fallback the GPTQ case outputs `[0.0, 0.0]` for `[1.0, 2.0]`. The quantized GPTQ
  path forwards only on CUDA and is not covered.

Result: 300 insertions, 722 deletions in the crates, test included (-422 net, against ~650 estimated: the macro
itself is ~110 lines).

## Run 84 - 2026-10-07 21:42

Question: does the ~600-line estimate for cuTile scaffolding (config, registry, tuner, warm per GEMM kind) hold?

Command: a scratch script counting normalized lines (comments and lone braces dropped) that sit in a 6-line window
repeated elsewhere under `crates/inference-quant/src/cutile/` (15.3k lines).

Raw finding: 2,956 lines sit in repeated windows. Largest regions:
- `nvfp4_matmul.rs` (658 of 1,602): bf16 and f16 copies of the same entries (`quantize_*`, `matmul_*`,
  `route_quantize_*`, `routed_matmul_*`), 60-90 line blocks each.
- `fused_moe.rs` / `fused_moe_fp8.rs` (407 / 435): kernel parameter lists and epilogues (75-81 line blocks), launch
  plumbing.
- `fp8_w8a16.rs` / `fp8_w8a8.rs` / `fp8_gemm.rs` (397 / 382 / 132): kernel bodies (34-44 lines), plus host code: the
  same 8-field tile config with identical `to_config`/`from_config`/`compile_options` three times, `gemm_space`
  differing only in the candidate lists and policy, and `warm` loops differing in the shape key and probe operands.
- `nvfp4_gemv.rs`, `nvfp4_glu.rs`: self-repeats (bf16/f16 again) and quantize epilogues shared with nvfp4_matmul.

So the estimate split two ways:
- Host scaffolding (one GEMM tile config, a shared space builder, a generic tune-and-warm loop): ~150-200 lines.
  Ordinary Rust, compiled by the CUDA 13.4 clippy check.
- Kernel bodies: most of the 2,956. cutile 0.3.1 supports `E: ElementType` generics on entries and inlines plain helper
  functions (its `basics_and_inlining` test), so bf16/f16 twins can be one generic entry and shared epilogues helpers.
  This box has no Blackwell GPU, so the kernels cannot run here; cutile's test support compiles a module to Tile IR
  offline (`compile_to_ir`), which would let a merge be checked by IR equality per instantiation.

Next: owner decision on scope (host only vs. kernel merge with IR-equality checks).

## Run 85 - 2026-10-07 22:02

Owner chose: host scaffolding and the kernel merges, checked by Tile IR equality.

Harness: `compile_tile_ir` (test-only, `cutile/mod.rs`) compiles one entry with `cutile::compile_api::KernelCompiler`
for `sm_120` offline; each kernel file has `kernels_compile_to_tile_ir` covering its entries at the policy configs
(contiguous strides). Built under CUDA 13.4 in a scratch target (`cargo clippy/nextest -p inference-quant --features
cuda,cutile`); this box is an RTX 3090 (sm_86), so nothing runs, it only compiles.

Raw findings:
- `nvfp4_glu` `quantize_*` failed to compile for SiLU/GELU: "Unexpected dense value" at `constant(LOG2_E, ..)`, where
  `LOG2_E = std::f32::consts::LOG2_E`; the compiler folds only literals. Every non-ReLU fused GLU quantize would fail
  to JIT on Blackwell. Fixed with the literal (`#[allow(clippy::approx_constant)]`).
- `routed_lora` (existing test `one_shot_kernel_compiles_to_tile_ir`) fails under cutile 0.3.1: "`return` is only
  supported at the top level of a function body" (four early returns inside the kernel's `unsafe` block, since the
  0.3.1 bump). Not fixed here: the rewrite nests ~350 lines under the guards and has no compiling baseline to compare
  IR against. Seven `nvfp4_glu` tests need a Blackwell device and fail instead of skipping elsewhere. No CI job builds
  the `cutile` feature, which is how both went unnoticed.
- The nine bf16/f16 entry pairs (nvfp4 quantize/matmul/route_quantize/routed_matmul/gemv/glu quantize, fp8 w8a8,
  w8a16 post/block) were identical after `s/bf16|f16/T/`. Each became one entry `<E: ElementType, ...>`; launches pass
  `element_type(dtype)` as the first generic. All 40 instantiations (both dtypes, the policy configs, the bool/flag
  variants) produce identical Tile IR before and after, once the entry symbol is normalized (`quantize_bf16_entry` vs
  `quantize_entry`).
- Host: the three FP8 GEMMs' identical 8-field tile configs and tuning spaces became `gemm_tile::GemmTileConfig` and
  `tile_space`; each GEMM keeps its own policies, buckets and candidate lists.
- Left alone: the fused MoE bf16/FP8 kernels (75-81 line shared parameter and epilogue blocks) and the nvfp4
  quantize epilogue shared by GLU and matmul. Sharing them needs a const-flag merge or cross-module helpers whose IR
  cannot be shown identical; ~250 lines.

Result: 650 insertions, 1,272 deletions in `crates/` (-622 net, of which ~260 lines are the new IR tests).

Review (subagent, read-only): every launch passes the element type first and from the dtype `E` binds to (output for
w8a8, activation for w8a16/nvfp4, gate for GLU); merged bodies match both master variants token for token; policies
and spaces unchanged; `1.442_695f32 == LOG2_E` (0x3fb8aa3b). Fixed from it: `element_type` returns an error instead
of `unreachable!` (its call sites run before the old `bail!` arms), one-line docs, one import path for the test
helpers. Noted, not changed: the IR tests use contiguous strides, so the stride-0 tensor-scale `ws` variant of
w8a8/w8a16 is not compiled by them. Full local CI passed (2,494 CPU, 2,879 CUDA); the default build does not compile
`cutile`, which is checked by `cargo clippy -p inference-quant --all-targets --features cuda,cutile -- -D warnings`
and the IR tests under CUDA 13.4.

## Run 86 - 2026-10-07 22:16

Question: can the routed LoRA one-shot kernel compile under cutile 0.3.1 again?

Change: its four early `return;`s (index range, naive-assignment route bound, invalid descriptor, zero adapter scale)
became guards wrapping the rest of the kernel, each the negation of the old exit condition (`adapter_scale != 0.0`
keeps NaN on the same side as before). `git diff -w` shows only the guards; the rest is re-indentation. The existing
test now goes through `compile_tile_ir` (sm_120).

Raw finding: `one_shot_kernel_compiles_to_tile_ir` passes for its three generic sets (it failed before with
"`return` is only supported at the top level of a function body"); all 11 Tile IR tests pass; clippy `cuda,cutile`
clean. No IR baseline exists (the kernel never compiled under 0.3.1), and no Blackwell GPU here, so the guards are
checked by review only, not by IR equality or a run.

Review (subagent, read-only): each guard is the exact negation of its exit (NaN and -0.0 keep their old side),
statement placement and the three closing braces check out, no `return` remains, the whitespace-ignored diff has no
other token changes. Full local CI passed (2,494 CPU, 2,879 CUDA).

## Run 87 - 2026-10-07 22:34

Question: does the ~480-line estimate for the vision `Processor` wrappers hold?

Measured: 18 `vision_models/<model>/processor.rs` files, 1,390 lines. 15 of them only hold an inputs processor (or
the config to build one), return fixed special tokens and a fixed `MessagesAction`; every file also spells out a
10-line `MultimodalProcessorFactory::get_processor` per loader (24 impls). idefics2, mllama and paddleocr_vl override
`process` or `retain_prefix_cached_images`.

Change:
- `media_host::media_processor(inputs, special_tokens, template_action)` is the one `Processor` for the 15.
- `processor_factory!(Loaders.. => |model_config, processor_config, preprocessor_config, max_edge| body)` writes the
  factory impls (all 18 files).
- Gemma4's processor copied all 13 fields of `Gemma4ImageProcessor` to rebuild it per call;
  `Gemma4ProcessorSettings::image_processor()` builds it once. Voxtral's per-call `new_from_processor` copy is gone.
- Seven processors (gemma3, gemma3n, gemma4, idefics3, llama4, mistral3, voxtral) built a new inputs processor on
  every `inputs_processor()` call; they now share one.

Result: 331 insertions, 1,021 deletions in `crates/` (-690 net, against ~480 estimated: the factory impls were not in
the estimate).

Review (subagent, read-only): no correctness findings. None of the seven newly shared inputs processors has interior
mutability (grep for Mutex, RefCell, Cell, atomics, RwLock, OnceLock, LazyLock, thread_local); every default, token
list, template action, argument order and unwrap matches HEAD; `IMAGE_TOKEN.repeat(n)` equals the old join. Applied
its style points: `vision_geometry` takes `Gemma4VisionConfig` (both configs share it), constants for the gemma4
fallback patch size and template action, a one-line macro doc, CLAUDE.md step 1 wording.

## Run 88 - 2026-10-07 22:49

Question: what is left of Run 71's "pipeline Loader boilerplate (~350)" after the pipeline merge?

Command: the scratch 6-line-window duplicate finder over `crates/inference-core/src/pipeline/*.rs`.

Raw finding: `normal.rs`/`multimodal.rs` still share ~250 lines; the largest block (62 lines, all ten `Loader`
impls) is the `load_model_from_hf`/`load_model_from_path` signatures (eight and seven loose parameters) plus the
seven-argument forwarding from one to the other; GGUF's two native arg structs repeat the same six fields.

Change: `LoadOptions<'a> { dtype, device, silent, mapper, in_situ_quant, paged_attn_config }` (exported) is the one
parameter for both trait methods; impls destructure it or forward it whole; AnyMoE `take()`s paged attention with
its warning, Auto rebuilds it with the detected mapper; GGUF's native arg structs hold it; the stale
`too_many_arguments` allows are gone.

Result: 199 insertions, 400 deletions in `crates/` (-201 net). The rest of the normal/multimodal overlap is the
load-session setup and the two `load_model_from_path` bodies, which differ in the model build step.

Review (subagent, read-only): no correctness findings; every forwarded value matches HEAD (AnyMoE's paged-attention
drop, Auto's detected mapper on both paths, the GGUF native paths, speech ignoring paged attention, the embedder's
`silent: cached`), progress guards keep their value and lifetime, no impl or caller outside core. Applied: imports in
their `crate::` groups (dropped the redundant one in `config.rs`), `mut options` in AnyMoE's signatures.

## Run 89 - 2026-10-08 05:52

Question: what is in Run 71's "GGUF native loader paths and duplicated bindings helpers (~250)"?

Raw finding (6-line-window finder over `crates/inference-gguf/src` and `pipeline/gguf.rs`):
- 14 copies of "for (target, role) in [..] { bind_required_linear(.., {native}.{target}, {source}.{role}) }" across
  eight bindings files (two in llama4's MoE caught by review), each with its own table.
- The SigLIP vision tower binding written out three times (gemma3, idefics3 identical apart from the root;
  lfm2_vl differs only in the patch embedding), and its one-layer test fixture three times.
- `pipeline/gguf.rs`: the three native loaders (text, Gemma 3 text, multimodal) each build the weight source,
  tokenizer, generation config, chat template and `PreparedSource` the same way (~25 lines each).

Change: `bind_required_linears(native, source, pairs)`, `bind_siglip_vision` / `bind_siglip_encoder` and the
test-only `siglip_test_tensors` in `multimodal_binding_utils`; `GGUFLoader::prepare_source`, with the multimodal
path overriding the processor configs and weight files by struct update.

Result: 317 insertions, 418 deletions (-101 net, against ~250 estimated: each table stays, only the loop goes). The
inference-gguf binding tests (complete-inventory maps per family) pass unchanged.

Review (subagent, read-only): no correctness findings; every pair table, native/source string, required-vs-optional
binding and family name matches HEAD; `prepare_source` keeps the order of fallible steps and each loader's
rope pairing, weight files and processor configs. Applied: the two llama4 MoE loops it found, one import group in
lfm2_vl.

## Run 90 - 2026-10-08 06:01

Question: Run 71's "hand-written Sequence::new_waiting test calls (~200)".

Raw finding: four test helpers (sequence.rs, pipeline/sampling.rs x2, default_scheduler.rs, paged_scheduler/tests.rs)
spell out all 30 `new_waiting` arguments, and four of them the same 12-argument greedy `Sampler::new`.

Change: test-only `sequence::TestSequence` holds the fields tests vary (tokens, id, layers, responder, sampler,
stop tokens, max len, group, media, block size, ignore_eos, seed) with `TestSequence::new(tokens, responder)`
defaults and `build()`; each helper sets its own fields by struct update.

Result: 127 insertions, 224 deletions (-97 net, against ~200 estimated); the 157 sequence, sampling and scheduler
tests pass.

Review (subagent, read-only): no changed arguments (the `id as u128` timestamp equals the old literal 0 where id was
0); applied its comment and blank-line nits. Full CI passed (2,494 CPU, 2,879 CUDA).

## Run 91 - 2026-10-08 06:19

Question: Run 71's "OpenAI request -> NormalRequest builders (chat, completion, core) (~150)".

Raw finding: five `NormalRequest` literals (chat, completion, two embedding requests, the core startup probe) list
all ~45 fields, most of them the defaults `NormalRequest::new_simple` already sets.

Change: each literal names only its non-default fields and takes the rest by `..NormalRequest::new_simple(messages,
sampling_params, response, id, tools, tool_choice)`; the two embedding requests and the probe become plain
`new_simple` calls plus their few fields. Chat and completion hoist their `SamplingParams` (and completion its
prompt) into a `let`. The only evaluation-order change is `state.next_request_id()`, which now runs after the other
fields (a counter; no other side effects).

Result: 81 insertions, 181 deletions (-100 net, against ~150 estimated); inference-api tests (104) pass. Left as is:
the chat and completion `SamplingParams` mappings are field-for-field the same apart from the logprobs source, but
over two different request types.

Review (subagent, read-only): no findings; every non-default field kept, `new_simple` arguments in order, the
later `next_request_id()` and the partial moves change nothing. Full CI passed (2,494 CPU, 2,879 CUDA).

## Run 92 - 2026-10-08 06:28

Question: Run 71's "paged-attention CUDA vs Metal host validation (~150)".

Command: the 6-line-window duplicate finder over `crates/inference-paged-attn/src/*/backend/*.rs`.

Raw finding: 887 lines sit in repeated windows, but almost all repeat within one file: bf16/f16 (and dtype)
dispatch arms in `cuda/backend/mla.rs` (43+27 lines twice), `gather_kv.rs` in both backends, fa3 test setup. What
CUDA and Metal actually share is `validate_kv_cache_scales` (18 lines, `cuda/backend/reshape_cache.rs` and
`metal/backend/mod.rs`) and the k/v shape checks of reshape-and-cache (17 lines): ~35 lines, not ~150.

Decision: not taken. Sharing the 35 lines touches Metal code this machine cannot build (only GitHub's macOS jobs
see it), for ~20 lines net; the in-file dispatch repeats are the dtype-generic launch pattern each kernel family
writes once per dtype. This closes Run 71's list.

## Run 93 - 2026-10-29 10:44

Question: three weeks and many model ports after Run 71's list closed, where do IR, incremental build time,
duplication and dependencies stand? First round with the committed tooling (`scripts/housekeeping.sh`).

Commands: `scripts/housekeeping.sh --dups --deps --ir --incremental`; `scripts/dup_scan.py --pair A B` on the top
pairs; `cargo llvm-lines -p inference-api --lib` grouped by module and by serde type.

Raw findings:
- IR lines (CPU test features): inference-api 1,916,996; inference-core 1,767,510; inference-server-core 1,170,517;
  inference-quant 867,100; inference-nn 839,182; models-qwen 757,866; models-other 630,478; models-llama 549,284;
  models-gemma 549,069; models-phi 300,695. inference-api was 1,093,479 after the boxed-async change
  (core_responsibilities Run 9) and 1,248,410 in Run 18's follow-up.
- inference-api by kind: serde 668,686 (35%), of which 314,107 sit under `serde_path_to_error` (`request_body::parse_json`,
  every `JsonRequest` type) and 79,424 under `serde_json::Value`; utoipa schemas 119,133; `ModelSelected`'s
  deserializer alone 67,273 (12 variants, each compiled for both the plain and the path-to-error map/seq access).
  By module: `engine_decision_labels` 56,487, `engine` 43,696, `jobs` 40,758, `responses` 39,201, `anthropic` 27,152;
  the image decoders (image, exr, zune_jpeg, webp, tiff) ~141k together.
- Incremental rebuild (s, workspace `cargo check --tests` / nextest test build): touch inference-nn 8 / 16, core 9 / 10,
  models-other 8 / 12. Run 71: nn 6.7 / 12.2, core - / 8.1.
- Duplication (12-line windows over `crates/`, no third_party): 1,364 files, 483,074 normalized lines, 29,118
  duplicated. By crate: quant 6,712, nn 3,425, models-qwen 3,120, models-llama 3,064, tensor 2,856, models-gemma 1,757,
  core 1,693, models-other 1,631.
- Verified spans (`--pair`):
  - `loaders/qwen3vl.rs:89-262` = `loaders/qwen3vl_moe.rs:108-281`, 174 lines, identical but for comments (the
    device-map sizing impl).
  - `blockwise_fp8/mod.rs:928-1078` vs `pertensor_fp8/mod.rs:525-668`: the `apply_isq` requantize match, identical but
    for stale comments; `unquantized/mod.rs` shares ~40 lines of it and `hqq` the HQQ arm.
  - `qwen3_5/mod.rs` vs `qwen3_vl/mod.rs`: 8 spans, ~255 lines (deepstack merge of image and video features,
    `forward`, the media helpers).
  - `qwen2_5_vl/vision.rs` vs `qwen2vl/vision.rs`: 8 spans, ~260 lines; `qwen2vl` vs `qwen3_vl` inputs processors:
    10 spans, ~280 lines.
  - Still listed but not yet diffed: llava15 vs llava_next (95 windows), Normal vs Multimodal pipeline (83), the
    llava/llava_next/phi3_vision inputs processors (57-83), gemma3n vs gemma4 audio (76), phi3_vision vs phi4 image
    embedding (63).
- machete: `rubato` unused in inference-models-llama (removed in this run's PR).

Implication: incremental builds grew ~20% and stay short. inference-api is now the heaviest crate by IR, and a
third of it is serde: the path-to-error copy of every request deserializer is the largest single item, but it is what
puts the failing field in a 400's message, so cutting it means another way to report the path, not dropping it.
Ranked next items: (1) Qwen3-VL loader sizing share, (2) FP8 `apply_isq` through the unquantized path, (3) Qwen3.5 /
Qwen3-VL multimodal wrapper share, (4) Qwen2-VL / Qwen2.5-VL vision, (5) inference-api serde: one `ModelSelected`
access flavor, then the path-to-error question.

## Run 94 - 2026-10-29 16:01

Question (user): with serde gone from the IR, are there big functions in the large crates worth splitting or moving
out?

Commands: `cargo llvm-lines -p <crate> --lib --sort lines` for core, api, server-core, nn, quant, selection, agent,
models-qwen and recon; the largest functions per copy, then IR grouped by module and by the crate a function
belongs to.

Raw findings:
- No single function dominates: the largest are 5-10k lines (core `prompt_chunk_inputs` 7.7k, `finish_or_add_toks`
  closure 7.7k; api `parse_request_inner` 9.9k; qwen `Qwen3VLModel::forward` 6.7k), under 0.7% of their crate. The
  one outlier is nn's `cuda::ffi::kernel_table` closure at 26k. Splitting them would not shorten a build: each crate
  compiles in 16 codegen units and the total stays the same.
- The image decoders were 10% of inference-api: `image`, `exr`, `zune_jpeg`, `image_webp`, `tiff` ~140k lines,
  101k of them instantiated for `BufReader<File>` by the one `image::open(panorama)` in `reconstruction.rs`
  (`image::open` is generic over the path, so every decoder compiles in the caller). `load_from_memory` is not, so
  its decoders compile in the image crate once.
- inference-recon (1.12M lines, beside core in the graph: it depends on nn, quant, diffusion, vision, not core) had six
  more `image::open` calls.

Change: `inference_recon::read_image(&Path)` reads the bytes and decodes them with `load_from_memory`; the seven
calls (api's and recon's) go through it.

Result: inference-api 1,384,072 -> 1,173,510 (-210,562, -15.2%), image-family code left in it 4.6k. inference-recon
1,122,843 -> 1,120,169: it keeps its file-reader decoders through `image::image_dimensions` (splatting data) and the
`save`s; routing those through `&Path` helpers too saved 600 lines, so that was reverted. CPU suite 3006 passed.

What is left in api by module: jobs 70k, responses 66k, anthropic 61k, engine_decision_labels 57k, files 11k,
video 7.5k, media_source 6.8k.

## Run 95 - 2026-10-29 20:38

Question: after #701 and #707 moved server-level work and the decision formats out of inference-api (#702-#708), where
do IR, build time, duplication and dependencies stand against Run 93, and what is next?

Commands: `scripts/housekeeping.sh` (dups, deps); `scripts/housekeeping.sh --ir --incremental --crate-time`;
`scripts/dup_scan.py --pair` on the Qwen3-VL loaders and Qwen3.5 vs Qwen3-VL loaders; `cargo machete` after the fixes.

Raw findings:
- IR lines (CPU test features), Run 93 -> now: inference-api 1,916,996 -> 800,511; inference-core 1,767,510 ->
  1,586,857; inference-server-core 1,170,517 -> 982,954; inference-quant 867,100 -> 871,825; inference-nn 839,182 ->
  849,832; models-qwen 757,866 -> 664,260; models-other 630,478 -> 523,904; models-llama 549,284 -> 484,984;
  models-gemma 549,069 -> 480,609; models-phi 300,695 -> 253,916 (the model crates' drops are the FromJson configs).
  inference-api is no longer the heaviest crate: core, server-core and quant are above it.
- Incremental rebuild (s, workspace `cargo check --tests` / test build): touch inference-nn 7 / 14, core 6 / 10,
  models-other 6 / 10 (Run 93: 8 / 16, 9 / 10, 8 / 12).
- Whole-crate compile (s): core 16, api 8, server-core 10, web UI 4 (api 17.7 before #694).
- Duplication: 1,377 files, 484,117 normalized lines, 29,070 duplicated (Run 93: 29,118). Top pairs unchanged:
  qwen3_5 vs qwen3_vl mod 133 windows, qwen3vl vs qwen3vl_moe loaders 126, qwen2_5_vl vs qwen2vl vision 117, cutile
  fused_moe vs fused_moe_fp8 111, blockwise vs pertensor FP8 107, qwen2vl vs qwen3_vl inputs processors 104,
  llava15 vs llava_next 95.
- Verified: the dense and MoE Qwen3-VL loaders parse the same `Config` (qwen3_vl_moe re-exports qwen3_vl's) and differ
  only in the model they build, the MoE ISQ regexes and the MoE layer sizes; the vision tower's sizing (patch and
  deepstack mergers, patch and position embeddings, encoder layers, merged image tokens, encoder attention) is copied
  in the Qwen3-VL, Qwen3-VL MoE and Qwen3.5 loaders over one `VisionConfig`.
- machete: `inference-json` unused in inference-audio, inference-gguf and inference-vision (left by the FromJson
  migration), `hf-hub` and `inference-recon` in inference-api (left by the jobs and media moves), `indexmap` in
  inference-models-decision, `serde` in inference-cli (its `#[serde]` attributes are FromJson's, whose bridge names
  serde through inference-json); the SDK's `inference-json` serves only its doctest. All removed (the SDK's moved to
  dev-dependencies); inference-jobs gained the `metal` feature api had been forwarding to inference-recon. Workspace
  check and SDK doctests pass; machete clean.

Implication: the API work is done; the remaining weight is in core, server-core and quant, and duplication is in the
Qwen vision models. Ranked next: (1) Qwen3 vision sizing onto `VisionConfig` and one Qwen3-VL loader body for dense
and MoE, (2) FP8 `apply_isq` through the unquantized path, (3) Qwen3.5 / Qwen3-VL multimodal wrapper, (4) Qwen2-VL /
Qwen2.5-VL vision, (5) qwen2vl / qwen3_vl inputs processors; then a look at what weighs most in core and server-core.

## Run 96 - 2026-10-29 20:43

Question: Run 95's first item: can the Qwen3 vision tower's sizing live once, and the dense and MoE Qwen3-VL loaders
share one body?

Change: `VisionConfig` (inference-nn) gains `merged_image_tokens`, `encoder_attention_elems` and `weight_elems`;
the Qwen3-VL loaders become one `qwen3vl_loader!` body over shared functions (the model type and `moe` are its
arguments; `qwen3vl_moe.rs` is gone), MoE layers sized as the attention of a `DecoderLayerShape` plus router and
experts; Qwen3.5's loader takes the vision activation and weight sizing from the same functions.

Commands: `cargo nextest run -p inference-models-qwen`; `cargo llvm-lines -p inference-models-qwen --lib`;
`scripts/dup_scan.py`.

Finding:
- New tests: both Qwen3-VL loaders' layer sizes sum to the bytes the load reads under the layers, and the non-mapped
  size equals every other byte it reads (embeddings, head, final norm, the whole vision tower); the activation sizes
  pinned against their formulas; the MoE ISQ patterns reach the router and experts, the dense ones do not. Qwen3.5's
  sizing-vs-weights tests and the existing Qwen3-VL sizing pin pass unchanged; 172 models-qwen tests pass.
- models-qwen IR 664,260 -> 663,711 (-549); a first cut with a generic `impl IntoIterator` regex helper measured
  664,918, so the helper takes a slice.
- Duplication 29,070 -> 28,694 lines (-376); the diff is -375 lines net with ~110 lines of new tests.

Implication: done. Next per Run 95: FP8 `apply_isq` through the unquantized path.

## Run 97 - 2026-10-29 21:00

Question: Run 95's second item: blockwise and per-tensor FP8 each keep a copy of the unquantized layer's ISQ target
match (~150 lines each); can they requantize through `UnquantLinear::apply_isq` as the other formats do?

Change: both dequantize and hand the weight and bias to `UnquantLinear::apply_isq` (bitsandbytes, FP8, F8Q8, HQQ,
AFQ, MXFP4, NVFP4 and GGUF already did). The copies had drifted from it: they lacked its AFQ check for a group size
that does not divide the last dim, which now keeps such a weight unquantized as everywhere else.

Commands: `cargo nextest run -p inference-quant`; `cargo llvm-lines -p inference-quant --lib`; `scripts/dup_scan.py`.

Finding:
- New tests requantize a per-tensor and a blockwise FP8 layer to no target, AFQ4 on a 32-wide weight (stays
  unquantized) and Q8_0, checking weight, bias and type; 380 quant tests pass.
- inference-quant IR 871,825 -> 866,237 (-5,588). Duplicated lines 29,070 -> 28,799 with this change alone, 28,423
  on top of #709.
- Diff: about -300 lines of code, +60 of tests.

Implication: done. Next per Run 95: Qwen3.5 / Qwen3-VL multimodal wrapper share.

## Run 98 - 2026-10-29 21:15

Question: Run 95's third item: Qwen3.5's and Qwen3-VL's multimodal wrappers share ~255 lines (133 windows); what can
they share without merging their different packed-prefill paths?

Change: `qwen3_vl` gains `VisionTokens` (merge size and the four token ids, with `prompt_position_ids` over
`get_rope_index`), `encode_media` (one medium through the tower or the encoder cache, to the text device and dtype),
`splice_media` (features over the placeholder spans, with the mask) and `merge_visual_deepstack` (image and video
deepstack rows in prompt order); Qwen3.5 and Qwen3-VL call them. `Qwen2VLVisionSpecificArgs::split_pixels` replaces the
argument shuffle Qwen2-VL, Qwen3-VL and Qwen3.5 each did, and their inherent `forward`s take the args struct instead
of 16 parameters.

Commands: `cargo nextest run -p inference-models-qwen`; `cargo nextest run -p inference -E
'test(/^(qwen_vl_tiny|qwen3_5_text_tiny|qwen4exp_text_tiny)::/)'`; `cargo llvm-lines -p inference-models-qwen --lib`;
`scripts/dup_scan.py`.

Finding:
- A new unit test splices an image and a video into one row and merges their deepstack rows. It failed at first:
  `nonzero()` returns U32 on every device (the CPU op builds a `Vec<u32>`), and the merge read the indices as `i64`,
  so any unpacked forward with both images and videos (one request with both, or a mixed batch) errored in Qwen3-VL and
  Qwen3.5 alike. Reading `u32` fixes it; LLaVA-NeXT already reads `u32`. No test had sent both media to one forward.
- 173 models-qwen tests and the 50 Qwen-VL / Qwen3.5 / qwen4exp integration tests (pinned image and video decodes)
  pass.
- models-qwen IR 663,711 (after Run 96) -> 653,885 (-9,826). Duplication 28,423 -> 28,125 (-298). Diff -204 lines
  net with the new test.
- The pair still shares 5 spans (~135 lines): the vision tower load, each medium's encode-and-splice call, and the
  `MultimodalModel` boilerplate (cache counters, default args); left as is.

Implication: done, with a bug fix. Next per Run 95: Qwen2-VL / Qwen2.5-VL vision, then the qwen2vl / qwen3_vl inputs
processors.

## Run 99 - 2026-10-29 21:32

Question: Run 95's fourth item: the Qwen2-VL and Qwen2.5-VL vision towers share ~260 lines (8 spans); which parts are
the same model, and which differ?

Change: a new `qwen_vl_vision` module holds the tower both build: patch embedding, rotary angles over the merge
windows, attention, block, patch merger, the per-item block-diagonal mask (Qwen2.5-VL built it twice, for its full and
window layers) and the residual-tensor walk. What differs is data: `NormKind` (LayerNorm or RMSNorm), `MlpKind` (plain
`fc1`/`fc2` or gated) and Qwen2.5-VL's window index, which stays in its model. Qwen2-VL now lays its rotary angles out
as Qwen2.5-VL does (`(seq, head_dim)`, the cos and sin broadcast over heads), the same values.

Commands: `cargo nextest run -p inference -E 'test(/^qwen_vl_tiny::/)'`; `cargo nextest run -p inference-models-qwen`;
`cargo llvm-lines -p inference-models-qwen --lib`; `scripts/dup_scan.py`.

Finding:
- First run: every pinned Qwen2-VL and Qwen2.5-VL decode moved, single images included. Not numerics: the tiny
  checkpoints (`record_checkpoint`) draw each tensor's values from one stream in the order the loader asks for them,
  and the shared code loaded the block's MLP before its norms and the merger's norm before its MLP. With the old load
  order restored the 14 Qwen-VL integration decodes match their pins exactly, so the towers compute what they did.
  The module notes the constraint.
- models-qwen IR 653,885 -> 647,009 (-6,876); duplication 28,125 -> 27,752 (-373); diff -278 lines.

Implication: done. The load-order coupling is worth remembering for later sharing: a refactor that reorders loads
moves these pins without changing the model, while `record_checkpoint_seeded_by_name` fixtures do not have that
problem. Next per Run 95: the qwen2vl / qwen3_vl inputs processors.

## Run 100 - 2026-10-29 21:48

Question: Run 95's fifth item: the Qwen2-VL and Qwen3-VL input processors share ~280 lines (10 spans) beside the
`QwenVlSpec` machinery they already share.

Change: `qwen_vl_inputs` gains `qwen_vl_inputs_processor!` (the `MultimodalInputsProcessor` impl both wrote out,
forwarding to `QwenVlInputs`), `smart_resize` (identical in both; Muse-Glimmer's is another algorithm and stays),
`frames_to_patches` (resize, normalize, temporal pad and patch layout, given a `PatchLayout` and the size each frame
resizes to) and `preprocessed_media` (the `PreprocessedImages` of images or videos). Qwen3-VL keeps its video
`smart_resize_video`; Qwen2-VL gains the zero-size checks Qwen3-VL had instead of dividing by zero.

Commands: `cargo nextest run -p inference-models-qwen`; `cargo nextest run -p inference -E
'test(/^(qwen_vl_tiny|qwen3_5_text_tiny|qwen4exp_text_tiny)::/)'`; `cargo llvm-lines -p inference-models-qwen --lib`;
`scripts/dup_scan.py`.

Finding:
- The 50 Qwen-VL / Qwen3.5 / qwen4exp integration decodes (pinned on image and video patches) and 173 unit tests pass.
- A first cut built the per-item patches with `map(..).collect::<Result<Vec<_>>>()` in each `preprocess`: models-qwen
  IR rose 647,009 -> 649,173, four closures each instantiating ~600 lines of in-place-collect machinery. Plain loops,
  as the code had before: 645,260 (-1,749).
- Duplication 27,752 -> 27,410 (-342); diff -183 lines.

Implication: Run 95's ranked list is done (#709-#713). This round: duplication 29,070 -> 27,410 (-1,660 lines),
models-qwen IR 664,260 -> 645,260, quant 871,825 -> 866,237, and a fixed image-and-video merge in Qwen3-VL / Qwen3.5.
A `collect` over a closure per call site is its own instantiation; in a crate others link, a loop is cheaper.

## Run 101 - 2026-10-30 07:52

Question: the next duplication candidate after Run 100: LLaVA 1.5 and LLaVA-Next (95 windows). Their models share
the projector, the CLIP tower, the constructor, the ISQ residuals and every trait method but `forward`; their input
processors the prompt expansion, marker restore and packed layout; their loaders all but the model type and the
image token count (~680 shared lines in 19 spans).

Change: one `llava::model::Model` and one `llava::inputs_processor::LLaVAInputProcessor`, each taking `anyres`
(LLaVA-Next), and one `llava_loader!` for `LLaVALoader` and `LLaVANextLoader` with one prefixer.
- Model: Next alone loads `image_newline` (in the same load order) and merges the base view with its unpadded tile
  grid; 1.5 takes the base view. Both encode through Next's per-image sample cache (1.5 is one sample an image, where
  it used `cached_encode_images`) and splice through 1.5's batch-aware splice, now with a token count per image
  (Next's assumed a batch of one row).
- Inputs: one `LLaVAVisionSpecificArgs` (sizes, token and sample counts, hashes, packed layout); 1.5 pads each image
  to a square, one sample; Next adds the anyres tiles. Marker restore is 1.5's stricter one for both: it also rejects
  a query that covers part of an image placeholder or misses an image, which Next skipped; image features are not
  splittable, so a scheduler never cuts one.
- Fixed in passing: the projector error said "Unsupporg".

Commands: `cargo nextest run -p inference -p inference-models-llama -p inference-core -E
'test(/llava|LLaVA|multimodal_loaders/)'` and `-E 'test(/^llava_tiny::/)'`, CPU and `--profile cuda --features cuda`;
`cargo llvm-lines -p inference-models-llama --lib` before and after; `scripts/dup_scan.py`.

Finding:
- `llava_tiny` (both models, a text prompt then an image prompt served partly from the prefix cache, pinned on prompt
  lengths, greedy ids and logprobs) and the 1.5 text-prefill snapshot pass unchanged, CPU and CUDA, with the 48
  LLaVA / multimodal loader unit tests.
- models-llama IR 484,984 -> 464,875 (-20,109); duplication 27,691 -> 26,572 (-1,119); normalized lines
  483,709 -> 482,199.

Implication: next duplication candidates are gemma3n/gemma4 audio (76 windows) and phi3v/phi4 image embedding (63).

## Run 102 - 2026-10-30 08:27

Question: the next candidate, the Gemma 3n and Gemma 4 audio encoders (76 windows): ~240 lines in 9 spans, all in
the conformer's chunked local attention and its relative position bias.

Change: no test covered either audio encoder, so the first commit pins each attention module: made-up weights, an
11-frame clip with 3 padded frames, four output probes plus sum and L2 (Gemma 4 with `use_clipped_linears` off, or
the random clip bounds flatten its projections to one value). Then `audio_attention` holds
`RelativePositionEmbedding` (sinusoidal timing signal, projection, content and position logits, relative shift)
and `LocalAttention` (the causal reach mask, blocks and their context windows, soft cap, padding mask, softmax and
the value product). Each model keeps its projections, query and key scaling, `per_dim_scale` and timescales (Gemma
3n's in f32 on the device, Gemma 4's in f64), and their load order. Dropped as unreachable: re-padding or truncating
context windows, the mask reshape fallbacks and padding key blocks, since the context windows are always
`ceil(T / chunk)` blocks of `context_size` frames. Gemma 3n's ISQ residuals still write its derived buffers.

Commands: `cargo nextest run -p inference-models-gemma`, CPU and `--profile cuda --features cuda`; `cargo
llvm-lines -p inference-models-gemma --lib` before and after; `scripts/dup_scan.py`.

Finding:
- Both pins pass unchanged through the shared code (Gemma 3n's position logits now take Gemma 4's 3D batched matmul);
  60 gemma tests pass on CPU and CUDA.
- models-gemma IR 480,609 -> 470,150 (-10,459); duplication 26,572 -> 26,222 (-350).

Implication: next is phi3v/phi4 image embedding (63 windows).

## Run 103 - 2026-10-30 08:42

Question: the next candidate, Phi-3-V's `ImageEmbedding` and Phi-4-MM's (63 windows): ~200 lines in 6 spans.

Change: both files carried the same `QuantMethodWrapper` / `ModuleWithMetadata`, `BigShapeWithOneHole` (the 6-D
reshape of the HD crops), `EmbeddingLayers`, and a three-arm `img_projection` builder (linear; GELU MLP with the
HD transform's widened input; GELU MLP without), differing only in that input width (`4 * image_dim_out` for
Phi-3-V, `image_dim_out * base_feat_height_reduction^2` for Phi-4-MM). `image_projection` now holds them, the
builder as one function with that width as an argument; the load order (`img_projection`, or `.0` then `.2`)
and the residual tensors it records are unchanged.

Commands: `cargo nextest run -p inference-models-phi`, CPU and `--profile cuda --features cuda`; `cargo
llvm-lines -p inference-models-phi --lib` before and after; `scripts/dup_scan.py`.

Finding:
- The 32 phi tests pass on CPU and CUDA; Phi-3-V's text prefill pins its read tensor names (the HD MLP projection
  among them) and its logits. No test loads Phi-4-MM's image embedding: its prefill tests set `image_embd_layer` to
  null, and its SigLIP tower is fixed at the full 27-layer 1152-wide size, too large for a made-up checkpoint.
- models-phi IR 253,916 -> 251,144 (-2,772); duplication 26,222 -> 26,008 (-214); diff -286 lines.

Implication: the remaining Phi pair is the two input processors (38 windows). After it, the list's cuTile fused MoE
FP8 arms (111, likely deliberate per-dtype) and the core / server-core IR.

## Run 104 - 2026-10-30 09:04

Question: Run 103's last Phi pair, the Phi-3-V and Phi-4-MM input processors (38 windows in 5 spans). Read closely,
their shared spans are not Phi-specific: the `process_inputs` signature, the text-only fallback wrapped into
`ModelInputs`, and the `prompt_inputs` / `completion_inputs` branch with its `TextInputs` written out twice. That
branch is in 19 input processors, the fallback wrap in 3.

Change: `InputsHost::step_inputs` (a provided method: `prompt_inputs` on a prompt step, else `completion_inputs`
with no decode window) and `TextOnlyInputs::into_output(model_specific_args)`. A bracket-matching rewrite replaced
the branch only where both arms passed the same tokens, sequences and `TextInputs`, with the same trailing `?` or
`.unwrap()`: 17 of the 19 sites. Left as written: Gemma 4 (its decode window) and the Qwen-VL inputs (a different
shape). The three fallbacks (Phi-3-V, Phi-4-MM, LLaVA) call `into_output`.

Commands: `cargo clippy --workspace --tests` with and without `cuda`; `scripts/dup_scan.py`; the full local CI.

Finding: duplication 26,008 -> 25,679 (-329); 18 files, +261 / -584.

Implication: the remaining list is cuTile's fused MoE FP8 arms (111 windows, per-dtype by design until shown
otherwise) and core / server-core IR.

## Run 105 - 2026-10-30 10:12

Question (user): would segregating core's churning parts from its stable parts shorten builds?

Commands: `git log --since=2026-09-30 --no-merges --name-only -- crates/inference-core/src` (commits per module);
`cargo llvm-lines -p inference-core --lib` grouped by the first `inference_core::` path in each function; a
one-line edit inside `NormalLoader::load_from_paths`, then `cargo test --no-run --workspace --lib --bins --tests
--timings` (the nextest build), reverted after.

Finding:
- Churn: 169 commits touched core in 30 days, concentrated in `pipeline/mod` 44, loaders 35, `loading` 31, `gguf`
  31, `engine/add_request` 30, `normal` / `multimodal` 29, `embedding` 27, `sequence` 24, `request` 22.
- IR by module (1,586,726): 40.4% is other crates' generics instantiated in core (std, tokio, serde) with no core
  path; the heavy modules that barely churn, `distributed` 2.7%, `speculative` 2.5%, `prefix_store` 2.3%,
  `adapter` 2.1%, `isq` + `isq_flow` 3.7%, `prefix_cacher` 1.4%, `amoe` 1.3%, add up to ~16%.
- The edit's test build: 11.4 s wall. inference-core 3.0 s (its test build 3.7 s), done at 3.3 s; then a serial chain
  inference-api (done 5.2 s) -> inference-server-core (7.9 s) -> inference-webui (8.6 s) -> server-core's tests and the
  CLI binary (11.3 s); the SDK, ffi, jobs, coder and chat-protocols build beside it. Core is ~a quarter of the cycle.
- The web UI waits on server-core for its auth middleware (`Auth`, `Guard`, `Owner`, `require`,
  `require_admin`, `Admin`), metrics (`ObservabilityConfig` / `State`, `observe_http`), the route registry types,
  `DEFAULT_MAX_BODY_LIMIT` and `configure_ui_upload_dir`.
- Linking already uses rust-lld (the x86_64-linux-gnu default since Rust 1.90); no linker lever.

Implication: splitting core's stable modules out would trim part of its 3 s at most, since incremental codegen already
reuses unchanged units; the rest of a core edit is the downstream chain, which rebuilds whenever core's rlib changes.
The chain's one removable link is web UI -> server-core (~1 s if those items moved below both). A core edit's
build is 11 s, while the CUDA suite alone is 52 s, so the cycle's larger lever stays test time.

## Run 106 - 2026-10-31 07:46

Question: the DeepSeek V2/V3 and Idefics2/3 pairs led the duplicated-code scan; how much of each pair can be shared
without changing what either model computes?

Change:
- DeepSeek: one `DeepSeekConfig` (`deepseek.rs`) with a `DeepSeekVersion` argument for the two differences, the
  `norm_topk_prob` default (V3 true) and whether the renormalized top-k skips the scale (V2). The configs differed
  only there and in V3's extra variants (`noaux_tc`, sigmoid scoring), which V2 configs now also parse; the GGUF V2
  synthesis still rejects sigmoid gating. The two loaders are one macro over a shared `spec`.
- Idefics: `idefics_common.rs` holds the padding sub-image drop, the patch mask sums, per-image cached encoding of
  sub-images and the normalize-and-pad loop. Idefics3 now rejects an image with no sub-images and checks the
  encoder's row count like Idefics2; it still falls back to uncached encoding when hashes and counts disagree, which
  its prefix trimming produces. The two loaders share their activation sizing.
- SigLIP tower sizing: five identical copies (Idefics2/3, Gemma 3, Phi-4-MM, MiniCPM-o loaders) became
  `SiglipVisionConfig::weight_elems`. A test pinning it to the tower's loaded tensors found the copies missed the
  patch conv bias and the post-layernorm bias (2 x hidden per tower), now counted.

Commands: `scripts/dup_scan.py` on master and on the branch; clippy on the touched crates; the touched crates'
tests; the full local CI.

Finding: duplication 25,828 -> 25,276 (-552); 28 files, +635 / -1,045. Neither pair is in the scan's top list now.

Implication: next in the list are the input processors' trait boilerplate (Idefics3 vs Mistral 3, Gemma 3n vs
Idefics2, 14-20 lines each) and Phi-3-V vs Phi-4-MM loaders.

## Run 107 - 2026-10-31 08:29

Question: Run 105 found the web UI waiting on server-core for its auth middleware, metrics, route names, body limit
and upload dir; does moving those below both take the link out of a core edit's build?

Change: a new crate, `inference-http`, below server-core and the web UI. It holds `handler_core`, `auth`, `metrics`,
`streaming` and `route_registry` (moved whole, since auth and metrics need the others), the TCP listener (the orphan
rule keeps `Peer`'s `Connected` impl beside `Peer`), the UI uploads directory and `DEFAULT_MAX_BODY_LIMIT`. Server-core
re-exports the modules under their old names. The handlers' `utoipa::path` items were `cfg(test)`, which does not
reach across crates; they are behind an `openapi-paths` feature that server-core enables only as a dev-dependency.
The first cut also depended on inference-chat-protocols for the 401's Anthropic envelope, which held the crate
0.8 s behind chat-protocols; auth builds that one envelope itself, pinned to `anthropic_error_body` by a test that
uses chat-protocols as a dev-dependency.

Commands: as Run 105, a one-line edit inside `NormalLoader::load_from_paths`, then `cargo test --no-run --workspace
--lib --bins --tests --timings` (warm, twice), reverted after.

Finding:
- Test build 11.4 s -> 10.5 s (10.46, 10.48).
- inference-http starts at 4.5 s with inference-api's metadata; the web UI runs 5.3-7.1 s beside server-core
  5.6-7.7 s, where it used to start after server-core; the CLI binary (7.7-10.4 s) is now the tail, after
  server-core.

Implication: the server chain is api -> http -> server-core -> CLI. What's left of a core edit's cycle is
server-core's own build and the CLI link, and the CUDA suite's 52 s is still the bigger cost.

## Run 108 - 2026-11-18 01:40

**Round** (with `cuda_build_time_investigation.md` Runs 52-53, which took the kernel build items: #993, #994).

`scripts/housekeeping.sh`: 28,929 duplicated lines (Run 106: 25,276 after #733); top pairs are the cuTile fused-MoE
fp8 copy (deliberate dtype arms), tiny recurrent-model tests, and six audio input processors sharing a ~92-line span
(MERaLiON-2, GLM-ASR, Voxtral, Qwen2-Audio, and 54 + 33 lines with Ultravox and Nemotron Transcribe).

- **Unused dependencies** (`cargo machete`, each checked by hand): removed inference-models-qwen's `inference-fattn` and
  `inference-paged-attn` (they only forwarded `cuda` features inference-nn already enables), `metrics`, `rand`, and
  inference-server-core's `http-body`, `metrics-exporter-prometheus` (the recorder moved to inference-http), `sha2`.
  Three are real and now listed under `[package.metadata.cargo-machete]`: inference-tensor's `gemm-f32` (switches on
  its x86-v4 kernels), inference-models-speech's `libz-sys` (static zlib), inference-drafters' `serde` (`FromJson`'s
  derive implements `Deserialize` through it). Machete is clean.
- **Audio input processors**: the shared steps moved to `inference_nn::media_inputs::audio_prompt` behind an
  `AudioPrompt` trait (model name, sample rate, prompt expansion), as three non-generic functions: `plan_audio_prompts`,
  `step_audio_clips` (the checks, each prompt's expansion, the clips the step encodes) and `audio_step_output`. Each
  processor keeps its clip encoding and its args type. -112 lines; the scan reads 28,845 (what still matches is the
  trait methods' signatures and the `TextInputs` literal).
- **Quant headers** (Run 52: `gguf_iq_tables.cuh` reaches 56 files, the MMQ headers 35): commits touching them since
  2026-09-18 are 1 and 1-6, against 14-18 for the fattn headers, so no restructuring.

## Run 109 - 2026-12-21 15:19

**Round** (PRs #1517, #1518, #1519, #1520). Baseline taken at `c6cd0c9ed` (`inference-models-other` had grown to
65,599 LOC and 1,481,197 IR lines, roughly 2x `inference-models-qwen`), post-round measured at `8c830a7d6`.

Commands: `scripts/housekeeping.sh`, `scripts/housekeeping.sh --ir --incremental --crate-time`, and `wc -l` over
`crates/inference-models-{deepseek,ssm,other}/src/**/*.rs`.

Changes:
- **#1517** — migrated remaining `#[derive(serde::Deserialize)]` configs (`glm5_next`, `glm5_next_vl`, `glm4v`,
  `kimi_k3`) to `inference_json::FromJson`. `inference-models-other` IR: `1,481,197 -> 1,437,353` (`-43,844`,
  `-3.0%`), copies `28,379 -> 27,786` (`-593`), zero `serde_core::de` visitor entries left.
- **#1518** — split `inference-models-other` into `inference-models-deepseek`, `inference-models-ssm`, and
  `inference-models-other`, moving shared `DecisionBlock` + `select_markers` to `inference-nn::decision` and
  dropping 6 unused deps from `models-other` (`drafters`, `inference-audio`, `inference-models-speech`, `itertools`,
  `unicode-normalization`, `unicode_categories`).
- **#1519** — extracted shared vision preprocessing and prompt helpers (`vision_common`, `glm_vision_common`,
  `moonvit_inputs`) and Kimi/MiniMax sibling helpers (`kda_mla_common`, `minimax_common`). Net `-659` LOC (`+1,709 /
  -2,368` across 18 files); duplication dropped `-952` lines.
- **#1520** — extracted `crates/inference/tests/integration/tiny_harness.rs` (1,174 lines) across 19 `*_tiny.rs`
  integration tests (plus `glm5_next_tiny` / `minimax_m3_tiny` text builders shared with their VL siblings) and
  seeded `decision_tiny.rs` deterministically (`0xD3C1_5101`). Net `-2,398` LOC (`+1,830 / -4,228` across 21 files).

Duplication (`scripts/dup_scan.py`) and unused dependencies (`cargo machete`, clean before and after):

| metric | before (`c6cd0c9ed`) | after (`8c830a7d6`) | delta |
|---|---:|---:|---:|
| files / normalized lines | 1,941 / 724,618 | 1,952 / 722,408 | +11 / -2,210 |
| total duplicated lines | 41,402 | 37,187 | -4,215 (-10.2%) |
| `inference` | 6,711 | 3,448 | -3,263 (-48.6%) |
| `inference-models-other` (combined split) | 6,307 | 5,342 (`2,761 + 1,304 + 1,277`) | -965 (-15.3%) |
| `inference-nn` | 3,997 | 4,010 | +13 |

Split model crate LOC: `inference-models-other` `65,599` -> `inference-models-deepseek` `21,395` (69 files),
`inference-models-ssm` `27,350` (61 files), `inference-models-other` `15,894` (63 files); combined `64,639`
(`-960` LOC, largest crate `-58.3%`).

LLVM IR lines (`cargo llvm-lines -p <crate> --lib`):

| crate | before (`c6cd0c9ed`) | after (`8c830a7d6`) |
|---|---:|---:|
| `inference-core` | 2,050,009 | 2,050,009 |
| `inference-nn` | 1,353,536 | 1,358,359 |
| `inference-quant` | 1,154,891 | 1,154,891 |
| `inference-api` | 935,217 | 935,217 |
| `inference-server-core` | 984,397 | 984,397 |
| `inference-models-llama` | 529,676 | 529,676 |
| `inference-models-qwen` | 753,653 | 753,653 |
| `inference-models-gemma` | 512,236 | 512,236 |
| `inference-models-phi` | 279,451 | 279,451 |
| `inference-models-deepseek` | (in `other`) | 529,439 |
| `inference-models-ssm` | (in `other`) | 710,563 |
| `inference-models-other` | 1,481,197 | 401,971 |
| `inference-drafters` | 189,881 | 189,881 |

The largest model crate in the serial tail dropped `1,481,197 -> 710,563` (`-52.0%`; `-50.6%` vs post-#1517
`1,437,353`).

Incremental rebuilds (`check --tests` / nextest `--no-run`, s) and whole-crate compile (`--crate-time`, s):
- `crates/inference-nn/src/lib.rs`: `7 / 15` -> `7 / 14`
- `crates/inference-core/src/lib.rs`: `8 / 12` -> `8 / 11`
- `crates/inference-models-other/src/lib.rs`: `6 / 11` -> `6 / 11`
- whole-crate compile: `inference-core` `20 -> 21`, `inference-api` `9 -> 9` (the remaining crates in `TIMED_CRATES`
  do not emit output from `housekeeping.sh`).

Implication: top remaining non-deliberate duplication pairs are `inference-core/src/pipeline/{multimodal,normal}.rs`
(73 windows), `glm5v`/`kimi_vl` `inputs_processor.rs` (72), `kimi_k3`/`kimi_linear` (63),
`qwen3_asr`/`vibevoice_asr` `inputs_processor.rs` (48), `inference-quant`/`inference-tensor` `safetensors.rs` (48),
`deepseek_v32_tiny`/`glm_moe_dsa_tiny` (47), `qwen2vl`/`qwen3_vl` `mod.rs` (46), `responses.rs`/`events.rs` (45),
and `gpt_oss`/`hunyuan_v1_moe` (38). `cutile/fused_moe{,_fp8}` (111) and `accelerate`/`mkl` (53) remain deliberate
per-dtype/per-backend arms. `inference-core` (2.05M IR lines) stays the largest IR crate.

## Run 110 - 2026-12-31 10:20

**Round** (PRs #1988, #1989, #1990, #1991, #1992). Baseline taken at `3807d03b1` (354 commits after Run 109).

Commands: `scripts/housekeeping.sh`, `scripts/housekeeping.sh --ir --incremental --crate-time`,
`cargo llvm-lines -p <crate> --lib`, and `scripts/local_ci.sh --size`.

Changes:
- **#1988** - removed unused deps (`tokenizers` from `inference-recon`, `serde_plain` from `inference-models-diffusion`
  and workspace `Cargo.toml`/`Cargo.lock`), ignored `serde` in `inference-models-diffusion`'s `cargo-machete` metadata,
  and migrated the remaining runtime `#[derive(Deserialize)]` configs (`deci`, `hrm_text`, `openelm`, `voxlingua`,
  `pocket_tts`, `gguf_imatrix`) to `inference_json::FromJson`. `cargo machete` is clean.
  `inference-models-other` IR: `865,498 -> 848,026` (`-17,472`, `-2.0%`); `inference-core`: `2,278,723 -> 2,272,766`
  (`-5,957`).
- **#1989** - de-monomorphized `DecoderLayer<A, F>::forward` via private object-safe traits (`layer_dyn`) into a single
  `forward_layer_dyn`, and made `MtpHead` non-generic over `Box<dyn MtpBlock>` (removing `BuiltinMtpHead` and
  `ChainHead`). Combined `-115,597` LLVM IR lines across 4 crates (`inference-models-deepseek` `998,213 -> 927,038`
  `-7.1%`, `inference-models-ssm` `946,347 -> 923,825` `-2.4%`, `inference-nn` `1,796,324 -> 1,778,235` `-1.0%`,
  `inference-models-other` `865,498 -> 861,687`). Bundle `copies`: `5.63 MiB -> 5.56 MiB`, `.text`: `82.74 -> 82.70 MiB`.
- **#1990** - extracted `preprocess_moonvit_media`, `MoonVitProcessor`, `prepare_moonvit_prompts`, and
  `impl_moonvit_inputs_processor!` in `moonvit_inputs.rs` (`glm5v`, `kimi_vl`, `kimi_k3_vl`), and migrated `qwen3_asr`,
  `vibevoice_asr`, and `granite_speech` to `inference_nn::media_inputs::audio_prompt`. Net `-166` lines (`+426 / -592`);
  duplication `39,412 -> 39,119` (`-293`), removing all 6 input-processor pairs from the top-20.
- **#1992** - de-monomorphized `requantize_source`, `requantize_gguf`, and `write_safetensors_gguf` in
  `inference-quant/src/gguf/requantize.rs` via `&mut dyn FnMut` / `&dyn Fn` inner bodies, and extracted `load_with_uqff`
  and `written_outcome` in `inference-core/src/pipeline/loading.rs` for `multimodal.rs` and `normal.rs`.
  `inference-core` IR: `2,272,766 -> 2,197,081` (`-75,685`, `-3.3%`); `inference-api`: `1,227,198 -> 1,190,267`
  (`-36,931`, `-3.0%`); `inference-quant`: `1,336,425 -> 1,376,621` (`+40,196`; net `-72,420`). `multimodal.rs <->
  normal.rs` dropped `67 -> 46` duplicated windows.

Baseline -> post-round measurements (`-230,445` net LLVM IR lines across all 13 tracked crates):
- Duplication: `2,625` files, `889,197` normalized lines, `39,412` duplicated (`39,087` after #1990/#1992).
- LLVM IR lines (`3807d03b1` -> post-#1988/#1989/#1992):
  - `inference-core`: `2,278,723 -> 2,197,081` (`-81,642`, `-3.6%`)
  - `inference-nn`: `1,796,324 -> 1,778,235` (`-18,089`, `-1.0%`)
  - `inference-quant`: `1,336,425 -> 1,376,621` (`+40,196`)
  - `inference-api`: `1,227,198 -> 1,190,267` (`-36,931`, `-3.0%`)
  - `inference-server-core`: `1,078,995`
  - `inference-models-deepseek`: `998,213 -> 927,038` (`-71,175`, `-7.1%`)
  - `inference-models-ssm`: `946,347 -> 923,825` (`-22,522`, `-2.4%`)
  - `inference-models-qwen`: `927,270 -> 923,451` (`-3,819`)
  - `inference-models-other`: `865,498 -> 844,215` (`-21,283`, `-2.5%`)
  - `inference-models-llama`: `615,843 -> 608,335` (`-7,508`, `-1.2%`)
  - `inference-models-gemma`: `544,227 -> 540,394` (`-3,833`)
  - `inference-models-phi`: `268,993 -> 265,154` (`-3,839`)
  - `inference-drafters`: `239,544`

Implication: top remaining non-deliberate duplication pairs are `inference-core/src/pipeline/{multimodal,normal}.rs`
(67 windows), `ricursive_tiny`/`zaya1_tiny` (49), `responses.rs`/`events.rs` (45), `glm4v_tiny`/`glm5_next_vl_tiny`
(40), and `gpt_oss`/`hunyuan_v1_moe` (38).
