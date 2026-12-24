# Mid-size MoE repair investigation

AFMoE (Trinity), Laguna, Kolibri-1 (Bienenelfe-1), K2 Horizon, SmallThinker, GroveMoE and Spark 2.5, which were merged
with tests on synthetic weights under names of our own. The aim is to run each as its publisher ships it.

## Run 1 - 2026-12-24 05:07

Question: what do the published files say, against what our ports read? Read each repository's config, safetensors header
(names, dtypes, shapes), tokenizer files, chat template and modeling code, and llama.cpp's converter and graph.

Faults confirmed by reading, all seven families:

- All five loaders passed `is_gptx = false`, the adjacent RoPE pairing. Every one of these models pairs half-splits.
- A batch took its first sequence's position, there was no paged attention, sliding layers had a plain cache, and the
  lists of residual tensors were empty.

| Family | What the published files have that ours did not read |
|---|---|
| AFMoE | `mlp.router.gate`, `mlp.expert_bias`, `num_shared_experts`; positions on sliding layers alone; embeddings times sqrt(hidden) |
| Kolibri-1 | four norms under names of their own (`post_attention_layernorm` comes before the feed-forward), `moe.router.expert_bias` outside `mlp`, choice by biased logits and weight by their sigmoids, no `intermediate_size`; also published as `Bienenelfe1ForCausalLM` with `model_type` `bienenelfe1` |
| Laguna | `self_attn.g_proj` softplus gate, by head or by element; `mlp.shared_expert`; `mlp.experts.e_score_correction_bias`; head counts that differ between full and sliding layers; YaRN over half of each head on full layers beside plain RoPE on sliding ones |
| K2 Horizon | norms over groups of features; `rope_head_dim`; `router_scaling_factor`; a `log2(1 + 2^x)` gate; in MoVA models `v_router` and `v_experts` in place of `v_proj`. Its GGUF schema also asked MoE metadata of the dense models |
| SmallThinker | `block_sparse_moe.primary_router` over the layer's raw input, experts named `gate`, `up`, `down`, `rope_layout` and `sliding_window_layout`, `moe_*` config keys, no `model_type` in the 21B's config |
| GroveMoE | `mlp.chunk_experts`, no config key for their size, group or scale; `architectures` holds `modeling_grove_moe.GroveMoeForCausalLM` |
| Spark 2.5 | `model.embedding`, fused `q_k_v_proj`, `out_proj`, `g_proj` by head, a RoPE for each kind of layer, a tied head |

`Kolibri1_1ForCausalLM` (Bienenelfe-1.1) is another architecture and stays out of this.

Implication: rewrite the seven as specs of the shared decoder, with what they need as spec fields, not as decoders of
their own.

## Run 2 - 2026-12-24 05:27

Command: `python3 -P scripts/published_tiny_reference.py <llama.cpp> <build> --remote-code DIR --only NAME`

Question: do the publishers' own code and llama.cpp agree on tiny checkpoints in the published layout? References:
transformers 5.19 (AFMoE, Laguna), 5.27.1 (Kolibri-1), repository code for the others. Largest logit difference between
Python and llama.cpp over a 24-token prompt and six cached steps:

| Case | Difference |
|---|---|
| afmoe | 2.9e-6 |
| kolibri | 2.8e-6 |
| laguna, laguna_m (by element, no windows) | 4.3e-6, 3.5e-6 |
| k2_horizon (dense, 4 norm groups, YaRN) | 2.5e-6 |
| k2_horizon_mova (2 norm groups, gate, value experts) | 2.2e-6 |
| k2_horizon_moe (`rope_head_dim` 8 of 16) | 4.0 |
| smallthinker (21B layout, window 6) | 3.5 |
| smallthinker_4b | 3.3e-6 |
| grove_moe | 2.0e-6 |
| spark2_5 | 5.7e-6 |

The two that differ, isolated by changing one field: SmallThinker with a window of 4096 agrees to 1.5e-6, as llama.cpp
sets the window to 4096 whatever the file says (harmless for the published models, whose window that is). K2 Horizon's MoE
with `rope_head_dim` equal to `head_dim` agrees to 2.8e-6. With half of it, the repository's code computes the frequencies
of a rotation of the whole head and applies the first 32 of them, pairing feature `i` with `i + 64`; llama.cpp makes a
rotation 64 wide, pairing `i` with `i + 32`. The 375B is the one published model with such a config.

llama.cpp's GroveMoE converter writes `head_dim` as the chunk experts' size. The two are 128 in the published model, so
the fixture keeps that head size.

Implication: the fixtures take Python's logits. The K2 Horizon difference is worth a report to llama.cpp, by a person.

## Run 3 - 2026-12-24 05:41

Command: `scripts/local_ci.sh --tests --filter='test(/^published_tiny::/)'` on the CPU, once the seven were specs of the
shared decoder.

Question: do the published layouts load from safetensors, and does each test see its own config fields?

Finding: AFMoE, Kolibri-1, both Lagunas and the dense K2 Horizon match on the first run. Spark 2.5 matches too, but the
`gelu_pytorch_tanh` edit moved its logits by only 4e-3, too little to see a wrong activation; `silu` moves them enough.

Implication: on to GGUF, which these families read through near-empty config builders.

## Run 4 - 2026-12-24 05:47

Command: a script that cuts 30000 random strings with the published `tokenizer.json` and with our GGUF pre-tokenizer.

Question: `afmoe`, `laguna`, `k2-horizon` and `spark2_5` are pre-tokenizer names of their own; do ours cut the same?

Finding: 0 differences for Trinity Mini, Laguna XS 2.1, K2 Horizon 3.7B, Spark 1.7B, Kolibri-1 and GroveMoE. Laguna's
first expression first differed on 247 strings, all with a stray `\r`.

Implication: a test keeps a few of the strings that tell the expressions apart.

## Run 5 - 2026-12-24 05:51

Command: 168 chats (plain, several turns, tools, tool results; thinking unset, on, off) rendered by transformers from the
published templates and by ours.

Question: do prompts come out the same?

Finding: not for two of them.

- Trinity and K2 Horizon wrap the assistant's turn in `{% generation %}`. We cut the two tags out before rendering, and
  with them the control over the newlines around them. This reached every template that has the tags.
- K2 Horizon raises an error when an assistant message has no reasoning field, and takes no effort but `low`, `medium` and
  `high`.

Kept as blocks (`{% if true %}`), the tags leave the lines alone, and all 168 agree.

No family but Trinity, Kolibri-1, SmallThinker and GroveMoE had a reader for its calls: Laguna and Spark 2.5 write a name
and then `<arg_key>` and `<arg_value>` pairs, as GLM does, and K2 Horizon the same in tags of its own.

## Run 6 - 2026-12-24 06:00

Command: `scripts/local_ci.sh --tests --cuda --filter='test(/^published_tiny::/) | package(inference-gguf) | ...'`

Finding: all pass but SmallThinker from GGUF, both layouts: `dummy does not support gather_forward`. The bindings gave the
stacked experts SmallThinker's own names (`experts.gate`), while the loader looks for a stack under `experts.gate_proj`
whatever the checkpoint calls one expert. With that name both layouts pass, on the CPU and CUDA.

## Run 7 - 2026-12-24 06:13

Command: `llama-perplexity --kl-divergence-base` on the CPU and then the `perplexity` example with `--kld-base` on CUDA,
over this repository's own guides, 4 chunks of 512 tokens and then one longer chunk, past each model's window.

Question: do real weights match llama.cpp?

| Model | Context | PPL ours | PPL llama.cpp | KLD mean | KLD median | Same top token |
| --- | --- | --- | --- | --- | --- | --- |
| Spark 2.5 1.7B Q8_0 | 512 | 10.9075 | 10.7655 | 0.0042 | 0.0011 | 97.16% |
| the same, F32 activations | 512 | 10.8167 | 10.7655 | 0.0013 | 0.0007 | 98.04% |
| | 4096 | 6.2451 | 6.2307 | 0.0029 | 0.0003 | 97.70% |
| K2 Horizon 0.9B Q8_0 | 512 | 10.0768 | 10.0993 | 0.0019 | 0.0011 | 97.75% |
| | 4096 | 7.0813 | 7.0883 | 0.0014 | 0.0006 | 96.48% |
| Bienenelfe-Mini IQ4_XS | 512 | 10.9092 | 10.7247 | 0.0245 | 0.0130 | 94.12% |
| | 4096 | 6.0594 | 6.0353 | 0.0270 | 0.0053 | 93.16% |
| Trinity Nano Q4_K_M | 512 | 26.4169 | 26.2592 | 0.0269 | 0.0156 | 92.25% |
| | 6144 | 7.6255 | 7.6877 | 0.0161 | 0.0054 | 94.72% |
| SmallThinker 4B Q4_K_M | 512 | 20.5357 | 20.5490 | 0.0108 | 0.0055 | 95.69% |
| | 5120 | 10.2363 | 10.2561 | 0.0065 | 0.0024 | 94.80% |
| GroveMoE IQ2_M, experts offloaded | 512 | 9.5732 | 9.5379 | 0.0061 | 0.0032 | 95.29% |

Bienenelfe-Mini and Trinity Nano stay at 0.023 to 0.026 with F32 activations and on the CPU. llama.cpp's own CUDA run
against its own CPU run gives a mean of 0.0223 and a median of 0.0127 for Bienenelfe-Mini, 0.0237 and 0.0137 for Trinity
Nano: that is how far rounding alone takes them.

Peak GPU memory was 10084 MiB, in Trinity Nano's 6144-token pass; the others stayed under 9.3 GiB.

## Run 8 - 2026-12-24 06:17

Command: tiny FP8 cases of Kolibri-1, Laguna and Spark 2.5, as their publishers store them, in the same test.

Question: Kolibri-1 is only published in blockwise FP8, and the others also are; do those files load right?

Finding: on the CPU all three are within 8e-6 of the reference. On CUDA the first try was off by 0.03, 0.03 and 0.10.

- Guess: the values under a block's scale do not fit bf16. With scales that are powers of two they do, and the differences
  did not shrink (0.07 for Kolibri-1). Wrong.
- The FP8 kernels read and write bf16. The reference moves by 0.108, 0.022 and 0.123 when its own FP8 linears round their
  inputs and outputs to bf16, which is as far as ours are off.

Implication: the CUDA tolerance of the FP8 cases is that of the GLM FP8 test, 0.15.

## Run 9 - 2026-12-24 06:23

Command: the server on each model of Run 7, asked for a sum, a sum with thinking off and on, a tool call, an answer to a
tool's result and a required call; the same requests to `llama-server`.

Question: do chats, thinking and tools work?

Finding: chats and thinking do. Around tools there were six faults, only the first of them K2 Horizon's own:

- K2 Horizon's GGUF names `<|endoftext|>` as its end, not `<|ifm|im_end|>`, which then showed in the text. llama.cpp knows
  that one by name; so do we now.
- SmallThinker repeated `get_weather` with no arguments until the token limit, where llama.cpp makes one good call. The
  call grammar took a newline after `<tool_call>` only before a call in tags, so it shut out the `{` the model wanted. The
  XML form had the same effect before the new form was added; the published templates all put JSON on a line of its own.
- After a required call, a grammar that takes further calls did not end at the end-of-turn token, whose text was shown.
- A required call forced while the prompt had left a `<think>` block open was written into the reasoning, and the request
  failed. The grammar now closes the block first.
- A required call failed when streamed, as soon as any text came before it.
- Trinity has no token for `<tool_call>`: a stream showed the marker's first pieces before it was recognised.

With these, Spark 2.5, K2 Horizon, SmallThinker, Trinity Nano and Bienenelfe-Mini make the calls llama.cpp makes.
Bienenelfe-Mini still fails a required call under 900 tokens: skipping its reasoning, it rambles inside a string up to the
limit.

## Run 10 - 2026-12-24 06:42

Command: Laguna XS 2.1 Q4_K_M with its experts offloaded against llama.cpp's CPU run on the same file.

Question: is it as close as the others?

Finding: no. Mean KLD 0.162, median 0.046, same top token 84.7%, with F32 activations 0.149, on the CPU without
offloading 0.168. llama.cpp's own CUDA run is at 0.052, 0.011 and 92.2%, so this is more than rounding.

- Guess: the file's `rope.scaling.yarn_attn_factor` is 1 where the published config has 1.3466. Forcing 1.3466 in
  llama.cpp changed nothing, so it seemed not to matter.
- It does, on our side. llama.cpp works the factor out from the YaRN scale itself, whatever the key says; we took the
  key at its word and left the full-attention layers unscaled. The tiny model missed this because the converter writes
  no such key.

Without the key (07:01) the 512-token run has a median of 0.0116 and 90.8%, which is llama.cpp's own spread. The mean of
0.071 comes from a few tokens: over 4 chunks of 2048 tokens ours are 0.033, 0.068, 0.185 and 0.146 (running means), and
llama.cpp's CUDA run has 0.035, 0.073, 0.155 and 0.124 in the same chunks.

## Run 11 - 2026-12-24 07:00

Command: the server on Laguna XS 2.1 and GroveMoE with 32 experts a layer cached, and Trinity Nano again.

Finding: Trinity's stream no longer shows its markers. GroveMoE answers a request for the tool with nothing, as llama.cpp
does with the same file; a required call works. Laguna failed every request: "KV cache exhausted".

- Offloading lets prompt chunks grow to 8192 tokens, but the K/V pool of the windowed layers was sized for the default
  512: 137 blocks where one sequence keeps 273. Any model with a window and offloaded experts was affected. The planned
  chunk now reaches the pool, and the plan counts what the pool takes for it.
- Then Laguna repeated a required call 25 times, to the token limit. A grammar could only end at the first of a model's
  end tokens, and Laguna ends its turns with the second. All of them end it now.

A first test for the pool, on Kolibri-1's tiny file, passed with the fix taken out: only quantized experts are offloaded,
and its are BF16. Beam's, stored as Q8_0 by the test, do see it.

## Run 12 - 2026-12-24 07:00

Command: `perplexity` over the published safetensors, against the bases of Run 7 at 4 chunks of 512 tokens.

| Checkpoint | PPL ours | PPL llama.cpp (GGUF) | KLD mean | Same top token |
| --- | --- | --- | --- | --- |
| K2 Horizon 0.9B, BF16 | 10.0782 | 10.0993 | 0.0027 | 97.84% |
| Spark 2.5 1.7B, BF16 | 10.9118 | 10.7655 | 0.0060 | 96.57% |
| Trinity Nano, blockwise FP8 | 21.6925 | 26.2592 | 0.3305 | 72.16% |

Trinity's difference is between two quantizations, and the FP8 file is the better one. Bienenelfe-Mini in blockwise FP8
is too slow on the CPU: no chunk in 15 minutes, stopped.

Scored on 2 chunks of 64 tokens instead (07:24), Bienenelfe-Mini's FP8 file gives a perplexity of 7.9030 where llama.cpp's
run of the IQ4_XS file gives 7.9021, with a mean KLD of 0.046.

## Run 13 - 2026-12-24 07:33

Command: a script that undoes one fix at a time (several at once where different tests watch them) and lists the tests
that fail.

Question: does a test see each fix?

Finding: all but these on the first try.

- The end token of K2 Horizon's GGUFs, the marker spelled over several tokens, and text before a streamed required call
  had no test of their own. They do now.
- The pool of the windowed layers: Beam's loader does not say what a prompt token takes, so no longer chunk is planned for
  it, and the scoring request does not go through the scheduler. Kolibri-1's tiny experts, now 64 wide, are stored as Q8_0
  and the test generates.
- Nothing saw a forced grammar that stays on past the end token. It is needed: that token is never fed to the grammar.
  A test biases the end token, so that the tiny model stops after one call.
- K2 Horizon's q/k norms (`query_key_norm`) are read but no published config turns them on, and no test does either.

## Run 14 - 2026-12-24 07:55

Command: K2 Horizon MoVA 36B Q4_K_M (routed value experts) with 8 experts a layer cached against llama.cpp's CPU run, 4
chunks of 512 tokens; then the server with 4.

Finding: perplexity 7.5132 against 7.5480, mean KLD 0.0104, median 0.0054, same top token 95.59%, at 9898 MiB. It answers,
thinks and calls the tool, streamed too. The thinking-on request alone timed out in the test client while other builds
held the CPU, and was not repeated.

## Run 15 - 2026-12-24 08:35

Command: the server on Laguna XS 2.1 again, with all of a model's end tokens ending a grammar.

Finding: the required call is made once, in 38 tokens (before: 25 calls in 900). Plain, streamed and thinking chats are as
in Run 11.

## Run 16 - 2026-12-24 08:52

Command: `cargo nextest run` over the crates touched, with CUDA, for the models that share the changed code.

Finding: 1188 of 1190 pass. The list of supported models has to be regenerated. The other failure, a Gemma 4 drafter test
that found no free GPU memory, ran beside a test that fills the device; alone it passes.

## State

All seven families run as published, from safetensors and from GGUF, and are listed. Each has had one real run:
AFMoE as Trinity Nano, Kolibri-1 as Bienenelfe-Mini, Laguna as XS 2.1, K2 Horizon as 0.9B and as the 36B MoVA, SmallThinker as
4B, GroveMoE and Spark 2.5 1.7B.

Not run on real weights: Trinity Mini and Large, Kolibri-1's large model, Laguna M, K2 Horizon's plain MoE and its largest
model, SmallThinker 21B.

Not covered: Bienenelfe-1.1, another architecture; Spark 2.5 in INT8; Laguna with several kinds of gate, or with
`moe_apply_router_weight_on_input`; K2 Horizon with sliding attention, or with scaled RoPE over part of a head; MoVA across
tensor-parallel ranks. The config options among these are refused by name; the INT8 file was not tried.

llama.cpp differs from the reference in two places that no model run here reaches: it takes SmallThinker's window as 4096
whatever the file says, and it leaves out K2 Horizon's `rope_head_dim` where that is below `head_dim`.
