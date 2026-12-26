# Device splits and quantized loads over every tiny checkpoint

Three sweeps over the models of `tiny_models.rs`: layers divided between the GPU and the CPU, and experts in host memory
(`device_split_tiny`), and Q4_K and Q8_0 while loading (`isq_tiny`).

What the split setup does, from the code: `--device-layers` puts the first layers on the GPU and the rest on the CPU,
a topology file can name any device a layer, and embeddings, final norm and head stay on the GPU. A GPU build has no paged
attention on the CPU, so `materialize_device_mapper` turns it off for the whole model with a warning, and drafting,
which needs it, goes with it. CPU layers run in F32 whatever the model's type.

## Run 1 - 2026-12-25 10:54

`cargo nextest run -p inference --test integration --features cuda -E 'test(/^device_split_tiny::|^isq_tiny::/)'`, first
version: the split against the GPU alone, largest difference of raw logits. What breaks?

254 split faults and 232 quantization faults (and 19 with offloaded experts), most of them from three causes that hide the rest:

| seen | cause |
|---|---|
| nearly every model with its first layers on the CPU: "Internal bug, layer out of range!" | a topology that names fewer layers than the model has leaves the others without a device |
| Q4_K on the CPU: "vec_dot_q4_1_q8_1: 32, nb is not divisible by 2" | rows that are no multiple of 256 fall back to Q4_1, whose CPU kernel asserts an even number of blocks it does not need (debug builds only; the sum is right) |
| unquantized CPU loads: "prompt scoring did not return logits" | after a kernel panicked in a pool worker the pool's lock stayed poisoned, and every later CPU op of the process failed |

## Run 2 - 2026-12-25 10:57

The same with those three fixed. The largest raw difference turns out to measure the models' logit scale and the
expert routing of single positions as much as faults: Q8_0 is off by 0.4 in the median model. From here on a position's
difference is taken as a share of the spread of its logits, and a split position has to agree with either device alone.

## Run 3 - 2026-12-25 11:09

The same with the relative metric. What still fails, and with what error (each case alone, `RUST_LOG=error`)?

GPU alone against CPU alone, by model: 0.0003 to 0.005 for most, 0.01 to 1 for 15 (FP8 layers, which round to BF16 on
CUDA, and experts routed at a near tie). Splits land on one side or the other of that, position by position.

| models | direction | error | cause |
|---|---|---|---|
| rwkv7, arwkv | both | device mismatch | the first layer's value, which every later layer mixes in, stays on the first device |
| 16 vision models | CPU first | matmul lhs Cuda, rhs Cpu, inside the vision tower | the default placement takes `vision_tower...layers.N` for decoder layer N; muse_glimmer's own pattern is anchored, and there a topology's layer range did the same through the ISQ overrides |
| qwen3_5_moe | CPU first | device mismatch in scatter-add | deepstack positions are on the model's device, the first layers are not |
| inkling2, inkling2_text | both | "the fused attention did not take these inputs" | see Run 5 |
| nanbeige | both | "a stack that loops over its layers runs on one device" | a refusal, as it should be |

Quantized loads, GPU only, both types:

| models | error | cause |
|---|---|---|
| deepseek_v32, glm5_next, glm5_next_vl, glm5v_built, glm_moe_dsa, hy4, llama4, qwen3_vl_moe | device mismatch in index-select | experts stored as `gate_up_proj` and `down_proj` stacks: the model's patterns name `down_proj` and `gate_proj`, so gate and up were not quantized (silently on the CPU), and stayed in host memory where they had been read for it |
| mistral4 | unexpected rank, expected 3, got 2 | split MLA K/V projections of a safetensors checkpoint, stored flat, once quantized took the per-head kernel of GGUF's stacked ones |

## Run 4 - 2026-12-25 11:14

After excluding the towers and moving `v_first`: all vision models and both RWKV models split.

## Run 5 - 2026-12-25 11:18

After the other fixes, one case per line of Run 3. No load or request fails any more. Inkling 2's every layer mixes the
outputs of all earlier ones, and its fused kernels, step inputs and rollback buffers are made once a step for one
device; carrying all that over a border is more than this asks, so a split is refused at load by a message.

Left over a tolerance of max(0.002, the GPU alone against the CPU alone): gemma4 with the first layers on the GPU, 1.5
at some position. All positions but the last are off at every border, so not rounding: the attention replaced the
"causal" mask by none, which CUDA's kernel makes up for and the CPU's does not. A CPU layer let each prompt token see
the ones after it: wrong answers without an error. After the fix 0.0008.

## Run 6 - 2026-12-25 11:20

Which matrices does a quantized load pick? The keys of the tracked layers against the checkpoint's layer matrices, for
every model. After the experts fix nothing is missing but routers, gates, small LoRA and residual projections, a
speech encoder and draft-head layers that are not loaded. No model quantizes a media tower, so a picture request adds
nothing to this sweep. The test holds the count of the tracked layers against the checkpoint's `*_proj` matrices.

Outliers in Q8_0 against the unquantized model (median position, 0.034 for the median model): kimi_k3_text 0.50,
inkling2 0.25, flash_next 0.24, plamo2 0.17, k2_horizon_mova 0.17, kolibri 0.14, the rest below.

## Run 7 - 2026-12-25 11:22

Are those rounding? The unquantized checkpoint in BF16 instead of F32, which rounds about as much as 8-bit activations:
kimi_k3_text 0.31, inkling2 0.10, flash_next 0.10, against 0.01 to 0.04 for the others. Those models move that much by
rounding alone: they get wider tolerances, everything else 0.2.

## Run 8 - 2026-12-25 11:30

Offloaded experts by the same metric: afmoe 0.78, cohere2_moe 0.32, dots1 0.32, ling 0.22, all others below 0.02. The
set changes from run to run, and any of them alone in the process is right 14 times of 14. So a race between models:
the two staging buffers a prompt's experts pass through are one pair per GPU for the whole process, and each engine
fills and reads them on its own stream. Two offloaded models answering prompts at once overwrote each other's experts.

Now a layer queues its passes under a lock and its stream waits for the buffer's last readers: 1 outlier in 31 sweeps
(step3p5 0.25), an earlier one 0.027. The rest: new staging is zeroed on the stream of the engine that made it, and
another engine could fill it before that ran. After waiting for it, 32 sweeps without an outlier (the next 90 had 9: see
Run 9).

## Run 9 - 2026-12-25 11:36 to 12:12

Offloaded experts, again and again: 9 outliers in 90 sweeps are left. Scoring the prompt three times on each load, only
the first answer is wrong, and wrong the same way each time (hy3 0.3627 twice).

- Probe: after every pass read back the slots and the staging against the host's experts, and run the pass again. No
  difference in either, in a sweep with three wrong models. The passes are right; something about their set is not.
- Checksums of every layer's input, routes and output (11:59, an outlier in sweep 39): step3p5's first MoE layer has the
  same input and routes in all three passes, and another output in the first, the only one that read a prefetched group.

The prefetch takes the experts without a slot at that moment. One whose cache fill lands before the layer's own pass is
in a slot and in the group, and ran twice. It now runs from its slot only: 100 sweeps, no outlier (12:12). The unit test
of the prefetch lands a fill between the two and fails without the fix.

The fill comes from decode steps just before the prompt, so one offloaded model alone can meet this. The staging race of
Run 8 takes two offloaded models on one GPU reading prompts at once.

## Run 10 - 2026-12-25 12:17

Is the ordering of Run 8 needed beside that? Without it (lock, wait and first synchronize taken out), 60 sweeps: about
every sweep has outliers, most of them several. Two separate faults.

## Run 11 - 2026-12-25 12:20

Do the sweeps see the faults? One build with Gemma 4's mask, RWKV's first value and the experts' predicates as before
the fixes, and square matrices transposed before they are quantized: gemma4 GpuFirst 1.4 off, rwkv7 and arwkv fail both
ways, the nine models with fused experts fail on the GPU, and 106 models' Q8_0 scores are 0.2 to 1.4 from the checkpoint.

Chameleon had looked unquantized: it rules tokens out with the lowest logit of the dtype, whose size swamped the spread.
Such logits are now left out of the measure.

## Run 12 - 2026-12-25 12:26 to 12:50

The sweeps beside their neighbours (`-j 4`, 170 tests, 7 times). The ISQ sweep fails in 3 of 7, one MoE model each time:
granite_moe's request (logits not finite), gpt_oss 1.1 off, minimax_m2_fp8 1.3 off, on the GPU only. Alone it passed 30 of
30, and 4 at a time 20 of 20. With only the other table sweeps beside it, 3 of 6.

`batches_tiny` also failed in 3 of 6, mimo_v2_fp8 at 1.2e-3 against its 1e-3, with the same two values each time.

## Run 13 - 2026-12-25 12:52 to 13:02

gpt_oss alone in its process, other sweeps keeping the GPU busy: wrong in 103 of 132 runs; on an idle GPU in 3 of 12. So
one model, no second engine.

- Five prompts on one load agree with each other to the last digit: the weights are wrong from the load on.
- The blocks of every GPU encode against the CPU quantizer's, which they match byte for byte: some `[2, 64, 64]` stacks
  (Q8_0 and Q4_1) are wrong right after the encode, while their source reads back right. A wrong one holds bytes of
  another stack of the layer at the same offsets.
- Dead end: does `cuMemAllocAsync` hand memory freed on one thread's default stream (handle 0x2, which is what the device
  runs on) to another thread while a kernel still uses it? 0 of 50 on either kind of stream.

## Run 14 - 2026-12-25 13:22 to 13:26

Which step of the encode? gpt_oss beside other work, with a wait or a lock put at one step (runs with a wrong answer):
none 7 of 14, after the kernel 9 of 23, the whole context after the kernel 12 of 21, before the kernel 1 of 8, one
encode at a time 2 of 24, one at a time and a wait after it 0 of 13. So the input is not ready when the kernel reads it.

Dead ends, a probe each: the driver's and the kernels' runtime's handle 0x2 are the same stream (a query after long
kernels says not ready); 8 threads that upload, copy and read back through one device never see a wrong byte (72,000).

What is left: the upload is another thread's. gpt_oss, Granite MoE and the FP8 models give the quantizer layers that are
already on the GPU, so the worker's `to_device` does nothing, and the bytes may still be queued on the loading thread's
stream. The way back was covered (`settled`), the way in was not. `spawn_pending_isq` and `requantize_tracked` now wait for
their own stream when the layer is on CUDA; layers read on the host, which is most, wait for nothing.

## Run 15 - 2026-12-25 13:40

The same load with the fix: gpt_oss 0 of 29, granite_moe 0 of 22, minimax_m2_fp8 0 of 26. The unit test queues 20 matrix
products in front of the weight and fails without the wait. Its first version passed without it: a kernel's first use
waits for the queue, which has to be warmed up first.

## Run 16 - 2026-12-25 13:33 to 13:51

The sweeps beside their neighbours again (173 tests, 6 times): the three sweeps pass every time. `batches_tiny` on CUDA
fails in 3 of 6, always mimo_v2_fp8's paged stream, 1.2e-3 off where 1e-3 is allowed. That case beside a prefix sweep:
33 of 86 runs on this branch, 29 of 75 on the commit it starts from. Not from these changes, and not looked into here.

## Run 17 - 2026-12-25 21:25

What would it take to draft when layers are split between a GPU and the CPU? Read, not run.

- Drafting over the normal cache: every proposer and the verify step take the paged cache (`SpeculativeKvCache` has no
  other variant), so each needs a second path with rollback. About a week or more. Not this.
- Keeping PagedAttention: the cache engine already allocates each layer's K/V on the layer's device, a CUDA build's paged
  kernels already send CPU tensors to the CPU's own, and a Vulkan build already runs such a split. No new kernels. About a
  day: the check that drops PagedAttention, the cache's size (CPU layers counted against host memory, not VRAM), and
  decode graphs, which cannot hold a CPU layer.
- A Metal build has no CPU paged kernels: there the load goes on failing, naming the CPU layers.

Kept to loads with a drafter: whether the paged cache or the normal one is faster for a split without one is unmeasured.

## Run 18 - 2026-12-25 21:46 to 22:05

Tiny Llama with an EAGLE-3 drafter and tiny Qwen3.5 with its MTP head, half their layers on the CPU, PagedAttention kept.
Both fail on the first request:

- EAGLE-3 joins the target's taps, f32 from a CPU layer and bf16 from the GPU's. Cast to the drafter's dtype.
- Qwen3.5: "prompt KV gather requires 177876 bytes, exceeding its preflight workspace limit of 90038 bytes". The limit is
  the VRAM set aside for the GPU's gathers, and the CPU layer's was held to it. It no longer is.

The CPU layers also decoded by gathering their whole K/V each step; they now take the CPU's paged decode.

## Run 19 - 2026-12-25 22:07 to 22:12

Every tiny model split both ways with PagedAttention kept (a temporary switch, no drafter): 138 of the 168 checked models
answer as on one device. 55 faults in the rest, all errors rather than wrong answers, of two kinds:

- MLA (DeepSeek V3, GLM-5, Kimi, Ling 3, MiniCPM3, Mistral 4, ...): a CUDA build plans the latent cache for the whole model,
  which only CUDA's MLA kernels read ("unexpected rank, expected: 5, got: 3").
- Sparse attention's indexer keys (Qwen4, GLM-5 Next, MiniMax-M3, Hy4): written by a CUDA kernel alone ("key must be a cuda
  tensor", "unexpected rank, expected: 3, got: 4").

A drafter for either is refused with an error that names the CPU layers. Serving them needs a per-device cache layout and
CPU indexer writes in CUDA builds: not done.

With the decode graphs' check for CPU layers taken out, answers stay right: the capture fails and the engine goes on
without graphs, so the check saves the failed captures and their warnings.

## Run 20 - 2026-12-25 22:41

With the fixes of Run 18: the EAGLE-3 drafter (CPU layers first and last) and Qwen3.5's MTP head draft for a split model,
and their greedy tokens and logprobs are plain decoding's on the same split. Without PagedAttention kept, both loads fail as
before. Speed is not measured, and automatic mapping was not run: no tiny model spills by itself.

## Run 21 - 2026-12-25 23:12 to 23:15

Is a drafter faster on a split? `inference serve -n 0:27` with an 8B Qwen3 Q4_K_M: 27 of 36 layers on a 24 GB CUDA card, 9
on an 8-core CPU. Plain, then with the model's EAGLE-3 drafter (3 drafts), then plain with `--paged-attn on`. Two prompts,
greedy, 200 tokens each, twice. Dev build, so the CPU layers are slower than a release build's.

| | tok/s, decode | mean |
|---|---|---|
| plain | 19.0, 19.3, 17.5, 18.7 | 18.6 |
| EAGLE-3 | 27.0, 24.5, 27.2, 25.1 | 26.0 |
| plain, `--paged-attn on` | 18.5, 19.0, 18.3, 18.9 | 18.7 |

Faster by 1.39, with 390 of 1212 drafts accepted (about one per step). One pair of model and drafter, one split: a MoE or a
larger share on the CPU is unmeasured. The guide needs no correction; it now gives the number.
