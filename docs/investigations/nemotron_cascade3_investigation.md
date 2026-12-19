# Nemotron-Labs Cascade-3 30B-A3B

nvidia/Nemotron-Labs-Cascade-3-30B-A3B: a post-train of NVIDIA-Nemotron-3-Nano-30B-A3B-Base (`nemotron_h`: 23 Mamba-2,
6 attention and 23 MoE layers, hidden 2688, 128 routed experts 1856 wide with 6 active plus a shared one, ReLU^2), the
layout of Nemotron 3.5 Lightning (`nemotron_lightning_cpu_investigation.md`) without its MTP layer. Chat template:
`<think>` reasoning (`enable_thinking`, `truncate_history_thinking`), Qwen3-Coder XML tool calls. Checkpoint (BF16,
59 GiB) in /mnt/data/models/nemotron-labs-cascade-3-30b-a3b. Goals: run it, then a 3090 recipe judged by KLD vs BF16.

## Run 1 - 2026-12-18 20:12

**Question:** does it load and chat on the existing Nemotron-H support?

**Commands:** `scripts/build_cli.sh cuda` (master be2c90ee7); `inference run -m <dir> --isq q4_0 -i "<fibonacci prompt>"`,
then the same with `--pa-context-len 32768`.

**Findings:**
- Without a context length the load fails: "not enough memory is left for the KV cache on Cuda after the weights (0 MB
  available for it)". About 1.4 GiB of desktop use, ~17 GB of Q4_0 weights; the model's own context is 1M (6 KB of
  BF16 K/V a token over its 6 attention layers, 6 GiB at 1M), so a shorter fitted context should have loaded.
- At 32K it loads and answers correctly: reasoning, then a short iterative `fib`. Prompt 33 tokens at 846 tok/s,
  decode 506 tokens at 320 tok/s.

**Implies:** the architecture, template and tokenizer need nothing. Next: why the default load sizes no KV.

## Run 2 - 2026-12-18 20:14

**Question:** why does the default load (no `--pa-context-len`) find no room for the K/V?

**Commands:** the same `--isq q4_0` load with temporary planner logs in `auto_device_map.rs` (removed after) and
`nvidia-smi` sampled every 300-500 ms.

**Findings:**
- It fails in the device-map plan before any weight reaches the GPU (VRAM stays at the desktop's 1.45 GB).
- The plan sizes the weights at 21,298,659,968 bytes; the default memory mode is
  `BestEffortMbAmount { target_mb: 6144 }`. 21.3 GB plus the 1.5 GB post-load reservation passes the ~22.4 GB free,
  so the budget is 0 MB.
- The 32K load peaks at 18.98 GB with the desktop: the process holds ~17.5 GB, weights, cache and reservations
  included. The checkpoint is 31.58 B parameters (29.4 B in routed experts), all BF16: Q4_0 at 4.5 bpw is ~17.8 GB.
- The estimate divides BF16 bytes by `block_pack_factor`, a whole number rounded down: Q4_0's 64 -> 18 bytes a block
  is 3.56, counted as 3 (63.2 GB / 3 = 21.1 GB). Q8_0's 1.88 counts as 1, sized as BF16. `with_source_ends` corrects
  this for the embedding and head only.

**Implies:** an engine-wide over-estimate for every ISQ load (~19% at 4-bit, ~88% at Q8_0), not a Cascade-3 issue.
GGUF loads size from their files, so the recipe work does not hit it. No existing issue.

## Run 3 - 2026-12-18 22:16

**Question:** can we write the BF16 KL-divergence base (WikiText test, 512-token chunks, 40 of them) from the native
GGUF (PR #1435's converter; llama.cpp's BF16 conversion deleted)?

**Commands:** `inference quantize kld -m Cascade-3-BF16-native.gguf --kld-base bf16-wiki-c512-ch40.kld --text
wiki.test.raw` from the GGUF's directory.

**Findings:**
- First try: "Could not find `` on Hugging Face". A bare GGUF filename's parent is `""`, which `quantize kld` passed on
  as the model ID. Fixed as the run path already does it (an empty parent is `.`).
- Second try ran on the CPU (~6 cores, 75 GB RSS, GPU idle) and logged "Collecting Hessians for 164 layers ... (29
  tokens) in 46 pass(es)". The streamed base writer only fires when the model implements `LayerStream`; Nemotron-H
  (the bespoke `granite` hybrid) did not, so the job file was read as 29 tokens of calibration text and the run wrote
  100 GB of Hessians into a directory named like the base. Stopped and deleted.
- The container was not the problem: a GGUF loads through the same normal loader with its tensors bound to HF names,
  and the streamed runners read either container.

**Changes:**
- `LayerStream` for the granite hybrid model (Nemotron-H, Granite 4 hybrids): each block rebuilt on the GPU from the
  checkpoint or another checkpoint of it, run alone over whole sequences (Mamba from zero state, attention over a fresh
  cache); the host load builds no blocks while streaming. A model whose logits are scaled (Granite's
  `logits_scaling`) does not stream, since the runners read the head's logits as they are. Parallel blocks (Falcon-H1)
  bail.
- `LayerStream::checkpoint_layers`: a granite block holds two checkpoint layers (a mixer and the MoE after it), so the
  read-ahead takes the block's checkpoint layers, not its index.
- A base job or base handed to a model that cannot stream now fails, naming `--resident`, instead of collecting
  Hessians over the job file.
- `GgufModelBuilder::with_hessians_out` (the SDK could not stream from a GGUF).
- Tests (CUDA): the tiny Nemotron-H's F32 base streamed from the checkpoint and from its converted GGUF scores against
  the host model at mean KLD ~7.6e-6 (tolerance 2e-5); with the streamed Mamba blocks' output scaled 1.01 it reads
  8.2e-5, so the test sees a 1% error. A first tolerance of 1e-4 passed that break.

**Implies:** rerun the base streamed.
