---
title: Deep checks and parity references
description: Real-checkpoint tests, the paths they read, and how to rebuild the llama.cpp references and test GGUFs.
---

`scripts/local_ci.sh` runs on tiny checkpoints built at test time. Tests on real weights, and parity checks against
other implementations, run on request.

## Deep checks

`scripts/deep_checks.sh` runs the `deep` nextest profile (`.config/nextest.toml`). Each test skips unless its path is
set in `~/.cargo/config.toml` under `[env]` (build scripts track those variables, so keep them out of the command line):

| Variable | Points at | Read by |
|---|---|---|
| `INFERENCE_TEST_PADDLEOCR_VL_MODEL` | PaddleOCR-VL Hugging Face directory | `paddleocr_vl` |
| `INFERENCE_TEST_PADDLEOCR_VL_GGUF` | a directory holding PaddleOCR-VL-1.6's official GGUF and its mmproj | `paddleocr_vl` |
| `INFERENCE_TEST_QWEN3_5_MODEL` | Qwen3.5-0.8B Hugging Face directory | `qwen3_5_mtp` |
| `INFERENCE_TEST_INKLING2_MODEL` | Inkling 2 Mini Hugging Face directory | `inkling2_dflash2` |
| `INFERENCE_TEST_INKLING2_DFLASH2` | its DFlash 2 drafter (`incoai/Inkling-2-Mini-DFlash2`) | `inkling2_dflash2` |
| `INFERENCE_TEST_QWEN3_5_GGUF` | a Q8_0 GGUF of the same model | `qwen3_5_mtp`, `qwen3_5_tool_call` (CUDA only) |
| `INFERENCE_TEST_KIMI_VL_THINKING_GGUF` | a folder holding a Kimi-VL-A3B-Thinking GGUF and its mmproj | `kimi_vl_thinking` (CUDA only) |
| `INFERENCE_TEST_DOTS3_NOTE_TOWERS` | a folder with dots3-note's `config.json`, the files of its towers and the reference `scripts/dots3_note_tiny_reference.py --towers` writes there | `dots3_note_published` |
| `INFERENCE_TEST_QWEN3_5_MOE_GGUF` | a Qwen3.5-MoE GGUF that keeps its MTP (`nextn`) block, such as unsloth's Qwen3.6-35B-A3B-MTP | `qwen3_5_mtp` |
| `INFERENCE_TEST_IQ4_XS_GGUF` | a Qwen3.8-27B IQ4_XS GGUF file | `gguf_iq::iq4_xs_greedy_continuation_matches_llama_cpp` |
| `INFERENCE_TEST_LAYOUT_MODEL` | PP-DocLayoutV3 safetensors directory | `inference-ffi` `detections` tests |
| `INFERENCE_TEST_LAYOUT_IMAGE` | a document page image | `inference-ffi` `detections` tests |
| `INFERENCE_TEST_FLUX_DIR` | a single-file FLUX layout | `flux` (CUDA only) |
| `INFERENCE_TEST_WORLDGEN_MODELS` | a folder holding the world-generation checkpoints under their repository names | `inference-jobs` `world_job` |
| `INFERENCE_TEST_WORLDGEN_PANORAMA` | a 2:1 panorama image | `inference-jobs` `world_job` |
| `INFERENCE_TEST_WORLDMIRROR_MODEL` | WorldMirror 2.0 checkpoint folder | `inference-jobs` `worldmirror_job` |
| `INFERENCE_TEST_WORLDMIRROR_IMAGES` | a folder of photos of one scene | `inference-jobs` `worldmirror_job` |
| `INFERENCE_TEST_JOVOX_MODEL` | JoVox-64 checkpoint folder | `inference-jobs` `voxels_job` |
| `INFERENCE_TEST_DINOV3_MODEL` | DINOv3 ViT-L/16 checkpoint folder | `inference-jobs` `voxels_job`, `refine_mesh_job` |
| `INFERENCE_TEST_BIREFNET_MODEL` | BiRefNet checkpoint folder | `inference-jobs` `voxels_job`, `image_to_mesh_job`, `refine_mesh_job` |
| `INFERENCE_TEST_TRELLIS2_MODEL` | TRELLIS.2-4B folder (`pipeline.json`, `ckpts/`) | `inference-jobs` `voxels_job`, `image_to_3d_job`, `refine_mesh_job` |
| `INFERENCE_TEST_TRELLIS_LARGE_MODEL` | TRELLIS-image-large folder (its `ckpts/` structure decoder, and for LATO.2 its structure flow) | `inference-jobs` `image_to_3d_job`, `image_to_mesh_job`, `refine_mesh_job` |
| `INFERENCE_TEST_LATO2_MODEL` | LATO.2 folder (`0x4c48/LATO.2`'s `.pt` checkpoints) | `inference-jobs` `image_to_mesh_job` |
| `INFERENCE_TEST_DINOV2_REG_MODEL` | `facebook/dinov2-with-registers-large` folder | `inference-jobs` `image_to_mesh_job` |
| `INFERENCE_TEST_JOVOX_IMAGE` | a photo of one object on an opaque background | `inference-jobs` `voxels_job`, `image_to_splat_job`, `image_to_mesh_job`, `refine_mesh_job` |
| `INFERENCE_TEST_HI3D_MODEL` | Hi3D v1.0 folder (`transformer_512`, `transformer_1024`, `vae`) | `inference-jobs` `refine_mesh_job` |
| `INFERENCE_TEST_DINOV2_LARGE_MODEL` | `facebook/dinov2-large` transformers folder | `inference-jobs` `refine_mesh_job` |
| `INFERENCE_TEST_CLIP_LARGE_MODEL` | `openai/clip-vit-large-patch14` transformers folder | `inference-jobs` `refine_mesh_job` |
| `INFERENCE_TEST_IDOL_MODEL` | Idol folder (`denoiser`, `decoder`, `decoder_gs`, `birefnet` safetensors) | `inference-jobs` `image_to_splat_job` |
| `INFERENCE_TEST_DINOV3_HPLUS_MODEL` | DINOv3 ViT-H+/16 `model.safetensors` | `inference-jobs` `image_to_splat_job` |
| `INFERENCE_TEST_FLUX2_VAE` | a FLUX.2 VAE's `diffusion_pytorch_model.safetensors` | `inference-jobs` `image_to_splat_job` |

`iq4_xs_greedy_continuation_matches_llama_cpp` compares against a continuation recorded with mainline `llama-simple
-n 32` on the same file, so it needs no reference build.

## Metal buffer bounds

`scripts/deep_checks.sh --metal-bounds` (macOS) runs the Metal tests under Metal's own validation and fails on a kernel
that reads or writes past a buffer or its threadgroup memory. The tests compare results, which such a kernel can leave
right. It needs no checkpoint. Run it after changing a Metal kernel, its dispatch or the size of a buffer it takes. A
test name after the flag narrows it: `scripts/deep_checks.sh --metal-bounds paged`.

It covers `inference-tensor`, `inference-quant`, `inference-paged-attn` and `inference-nn`, the Metal model matrix and
the few model tests that run kernels the matrix does not. On an M5 the tests take one and a half to three minutes, and
about eight when macOS has not yet compiled the instrumented kernels. The largest, the quantized op matrix, holds 6 GB
instead of 1.

Metal only logs what it finds, so `scripts/metal_bounds.py` runs each test, reads its log and fails it on a report that
is not in its `KNOWN` list, which gives the reason for each entry. The first tests it runs go past a buffer on purpose,
and the run stops if Metal does not report them.

- `INFERENCE_RS_METAL_EXACT_BUFFERS`, which the script sets, gives each buffer only the bytes asked for. Buffers are
  otherwise rounded up to a power of two and reused for smaller tensors, which hides an overrun inside the spare room.
- A failed comparison fails the run, except in GGUF matrix products with F16, Q4_0, Q4_1 and Q8_0 weights, which Metal
  miscompiles when shader validation is on: it loses components written one at a time to an uninitialized vector in a
  loop. The kernels are right, and give the same results with validation once that vector is zeroed first. The script's
  `MISCOMPILED` pattern names these weights as the tests do, and the summary lists the tests that differ only there.
- It cannot see an access that stays inside a buffer but outside the tensor, such as one past a slice of a larger tensor
  or a KV cache block, an uninitialized read, or a kernel no test runs. Metal reports the first bad access of a dispatch.

## GGUF perplexity parity

`scripts/gguf_perplexity_parity.sh <llama-perplexity> <gguf-dir> [text] [tolerance]` scores every `*.gguf` in a
directory with the reference's `llama-perplexity` and with inference.rs, and fails past a relative drift (2% by default).

The references and the scored GGUFs are rebuilt from pinned inputs:

1. `scripts/build_gguf_references.sh [dir]` builds llama.cpp and ik_llama.cpp at the commits the recorded results used,
   with CUDA when `nvcc` is found (for the GPU it finds, so build where the GPU is visible), and a Python venv with mainline's pinned conversion requirements. `dir` defaults to
   `$INFERENCE_REFERENCE_DIR`, else `~/.local/share/inference-rs/references`; the binaries land in
   `<dir>/llama.cpp/build/bin` and `<dir>/ik_llama.cpp/build/bin`, the venv in `<dir>/venv`.
2. `scripts/make_gguf_test_dirs.sh <qwen3.5-0.8b hf dir> <out> [dir]` converts the checkpoint to F16 (without its MTP
   layer), computes an imatrix with each reference (ik cannot read mainline's format), and writes:

   | Directory | Types | Reference |
   |---|---|---|
   | `<out>/iq` | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S | mainline |
   | `<out>/kt` | IQ1_KT to IQ4_KT, `--pure --token-embedding-type q8_0` | ik_llama.cpp |
   | `<out>/iqk` | IQ2_K to IQ6_K and IQ2_KT, in ik's default mixes | ik_llama.cpp |
3. Score each directory against its reference, from the repository root:

   ```bash
   refs=${INFERENCE_REFERENCE_DIR:-~/.local/share/inference-rs/references}
   scripts/gguf_perplexity_parity.sh $refs/llama.cpp/build/bin/llama-perplexity <out>/iq README.md 0.05
   scripts/gguf_perplexity_parity.sh $refs/ik_llama.cpp/build/bin/llama-perplexity <out>/kt
   scripts/gguf_perplexity_parity.sh $refs/ik_llama.cpp/build/bin/llama-perplexity <out>/iqk
   ```

The iq directory gets 5%: IQ1_S and IQ1_M score near perplexity 300 to 800 here, where mainline's own CPU and CUDA
paths already differ by up to 3.2%. Results are recorded in `docs/investigations/gguf_reference_builds_investigation.md`.
