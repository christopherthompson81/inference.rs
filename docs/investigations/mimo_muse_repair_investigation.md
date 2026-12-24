# MiMo V2 and Muse Spark repair

Both were merged from descriptions of the models, without their published files. Method as in
`ling_sarvam_repair_investigation.md`: published names, dtypes and config in a tiny checkpoint, an outside reference,
then real weights where they fit.

## Run 1 - 2026-12-24 13:34

**Command:** remote safetensors headers and configs of MiMo-V2-Flash, V2.5, V2.5-Pro and V2.6-Flash; reading of
transformers 5.19, llama.cpp, vLLM and SGLang against our port.

**Question:** what do the published files hold, and where does our port differ?

**Finding:**

- V2-Flash writes `n_shared_experts` and `routed_scaling_factor` as null, which our config refuses. The rest of the
  family is `MiMoV2ForCausalLM`, text-only (V2.5-Pro) or with towers (V2.5, V2.6); only the config's `vision_config`
  and `audio_config` tell them apart. Our multimodal loader is registered for two classes that no checkpoint names.
- Sinks are published as `self_attn.attention_sink_bias`, on sliding layers only. We looked for `attention_sinks` and
  carried on without them.
- V2.5 fuses `qkv_proj` per rank of the tensor parallelism it was trained with (4 ranks, Pro 8): each rank's rows are
  Q, then K, then V, and its FP8 scale rows are ceil(rows / 128) of its own. llama.cpp, vLLM and SGLang regroup the
  rows. The checkpoint's own modeling code cuts it once as Q, K, V, which mixes the ranks; so did we.
- V2.6 packs its experts as MXFP4 (`weight` and `weight_scale`, `store_dtype: mxfp4`).
- The three MTP heads sit under `model.mtp.layers.N`, which the config does not count. We never ran them.
- MTP input: SGLang (which holds the authors' support; `multi_layer_eagle_worker_v2` asks for
  `return_hidden_states_before_norm`) and llama.cpp feed a head the hidden state before the final norm, and the next
  head the previous one's state before its norm. vLLM feeds the normed state to the first head only. Taken: the former.
- Vision sinks: llama.cpp adds a key of zero value; the checkpoint's modeling code adds the sink to the logit of key 0.
  To settle when the tower is done.

**Implies:** the text model goes onto the shared decoder, which needs a value width apart from the key's, sliding layers
with their own K/V head count, a value scale and sinks.

## Run 2 - 2026-12-24 13:56

Command: `published_tiny_reference.py --only mimo_v2_flash | mimo_v2 | mimo_v2_fp8` (CPU).
Question: do the references agree on checkpoints in the published layouts?
Finding: llama.cpp is within 1.2e-6 (Flash), 1.9e-6 (V2.5) and 2.5e-6 (V2.5 as FP8 with packed MXFP4 experts) of the Python
reference with the same tokens. The authors' own code splits a fused `qkv_proj` naively; SGLang, vLLM and llama.cpp undo the
layout of the ranks it was saved from, and the published files are in that layout. llama.cpp's converter only finds the
ranks with 4 or 8 K/V heads and blocks of 128, so the fixture has both.
Implication: goldens stand. The FP8 lists of excluded layers leave out `lm_head`, `eh_proj` and the MTP `o_proj`, which
are stored in BF16: a loader that trusts the list refuses every published file.

## Run 3 - 2026-12-24 14:04

Command: the same for `mimo_v2_fp8` with trained MTP heads.
Finding: 25 minutes of training on CPU; llama.cpp's server takes 18 of 18 drafts and answers with the same tokens.

## Run 4 - 2026-12-24 14:07

Command: `cargo nextest run -p inference --test integration`, CPU, `published_tiny::(mimo|mtp|uqff|answers)`, GLM's FP8 tests
and every omni test, the omni modules moved to inference-nn.
Finding: 21 of 21 pass. Flash 1.8e-6, V2.5 2.9e-6 off at most. `swa_rope_theta` of 5e6 moved logits only 0.06, too little to
show a mistake; the test now tries 10.
Implication: text is done on the CPU; the shared omni model still answers as Transformers for both Qwen models.

## Run 5 - 2026-12-24 14:25

Command: `scripts/small_vlm_tiny_reference.py --only mimo_v2_mm --remote <authors' code>`, then the test
`small_vlm_tiny::mimo_v2_mm_answers_as_published` on the CPU.

Question: do the rewritten eyes, ears and prompt of the multimodal loader answer as the authors' code does?

- First run: a chat with images only was 7.6e-6 off, every chat with a clip 0.08 to 0.26. The clips were pure tones. The
  mel of a tone is mostly the rounding of the FFT: the reference's own mel in single and double precision differed by 1.04
  and its codes with it. A clip now has a hiss (n^2 mod a prime, flat over all frequencies) and the two agree to 1.5e-6.
- Then only clips of two segments were off (up to 1.5). The authors encode a clip's segments as one batch padded to the
  longest, and the first convolution writes its bias into the frame past the end of the last segment, which the second
  reads when that segment has an odd number of frames. Matched. llama.cpp encodes each segment alone and lacks this.
- One chat stayed wrong because the script put the features of clips before those of videos, not in the order of the
  prompt. A mistake of the script.
- After that all seven chats are within 2.5e-5, alone and together, paged attention on and off.
- UQFF: the written config carries the codec's own config; the test copied the checkpoint's config over it and went deaf.
  The helper keeps the written one now.
- An antialiased resize moved the logits by 0.255 only until an image shrank less evenly; the fixture's weights were
  redrawn until each wrong reading shows by more than 0.3 (table in `golden.json`).
- GGUF pair (`mimo2` beside `mimovl`): bound and equal to the reference with segments of a minute, the only length
  llama.cpp knows.

Implication: the tower code is right where the reference can say so; CUDA next.

## Run 6 - 2026-12-24 14:26

Command: the MiMo tests and their neighbours (`mtp_heads_draft_as_trained`, `answers_the_same_in_a_batch`,
`uqff_reloads_with_its_heads`, both Qwen omni thinkers, Hy3, Hy4, Step 3.5) with `--features cuda`; the three published
chat templates (V2-Flash, V2.5, V2.6) through the prompt tests with tools; the unit tests of every crate touched.

Question: does CUDA agree, and did the shared changes move another model?

- CUDA: 12 of 12 pass, paged attention on and off, sliding layers with 192-wide keys and 128-wide values on fattn.
- Templates: 103 of 103 prompt tests pass with the three added as goldens (not committed). All three write tool calls the
  parser already reads.
- Unit tests: `qwen1_tests::qwen1_prefill` failed, its names moved from `c_attn` to `q_proj`. Not from this work: the same
  fix is on master already. The lines were taken over as master has them and 739 of 739 pass in the nn, qwen and other crates.

## Run 7 - 2026-12-24 14:51

Command: `undo.py` in the scratch folder: one fix taken out at a time, the test run, the file put back.

Question: does each fix have a test that fails without it?

| taken out | test | result |
| --- | --- | --- |
| attention sinks of the sliding layers | `published_tiny::mimo_v2*` | 3 of 3 fail, prefill off by 0.63 to 1.29 |
| tensor-parallel ranks of the fused `qkv_proj` | `mimo_v2_fp8` | fails, off by 8.2 |
| padding of a clip's last segment | `mimo_v2_mm` | fails, off by 0.38 |
| value width of the paged cache | `mimo_v2_flash` | fails, the request errors |
| plain load of a wide module without an FP8 scale | `mimo_v2_fp8` | passes: the fixture lists its plain modules |

The last one is held by the unit test `unlisted_missing_scale_is_an_error_for_fp8_values_only`, and by the real files.

## Run 8 - 2026-12-24 15:01

Command: the MiMo tests once more with `--features cuda`, after taking over master's fix of `AttentionBlock::new`.

Question: is the tree ready to commit?

- `uqff_reloads_with_its_heads` failed for `mimo_v2_fp8` on CUDA alone: a matmul of F32 with F8E4M3. After writing, the
  model in memory reads the UQFF over the checkpoint, so both `q_proj` (from the UQFF) and `qkv_proj` (from the
  checkpoint) exist. Master's condition takes the fused one whenever it exists, here the raw codes without their scales.
- A projection saved over ranks is always written taken apart, so for it `q_proj` wins. 9 of 9 pass again.

Implication: merging master over this branch must keep the longer condition.
