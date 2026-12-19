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
