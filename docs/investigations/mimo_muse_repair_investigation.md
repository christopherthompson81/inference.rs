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

## Run 9 - 2026-12-24 15:28

Command: `scripts/small_vlm_tiny_reference.py --only muse_spark` with the Transformers 5.22.2 of the vLLM environment (5.19
has no Muse Spark), then `small_vlm_tiny::muse_spark_answers_as_transformers`. The tensor names are those of the published
index, all of them and no others, in BF16.

Question: does the rewritten Muse Spark answer as Transformers?

- Text agreed at the first try (3.2e-4). Every chat with an image or a video was off by 6.5 to 11.6.
- The wave and the audio features agreed to 7 digits, the pixels did not: Transformers resizes with Pillow's Lanczos, and
  our Muse Glimmer processor used the `image` crate's. With `pil_resize` all six chats pick the reference's tokens.
- Differences of up to 8e-3 were left. Stage by stage against an f64 run, our tower was as near as the reference's own
  f32 one. Moving the embeddings by 1e-5 moved the fixture's logits by 8.4e-3.

Implication: the rest is the fixture, whose weights amplify rounding.

## Run 10 - 2026-12-24 15:49

Command: the published chat template through Transformers and through us, with tool definitions; the reply format read
against vLLM's `muse_reasoning_parser.py` and llama.cpp's `muse-spark.cpp`.

Question: do the prompts and the replies agree?

- The prompts agree in all 6 cases. The template prints the date, so it was compared with the date left out.
- We dropped messages to `commentary`. The template calls them user-visible updates and writes the text before a tool call
  there; vLLM and llama.cpp both return them as content, and so do we now.
- The two disagree on a message without a recipient: reasoning in vLLM, the answer in llama.cpp and here. Left alone.

## Run 11 - 2026-12-24 15:50

Command: the first two layers, both towers and the codec of the published V2.5 (FP8, F32 on the CPU) on seven chats with
published media sizes, against the authors' code on the same truncated files; then the same under `gdb`.

Question: does anything differ at published sizes that the tiny checkpoint hides?

- Chat 0 is off by 1.41e-4 and chat 1 (an image and a clip) by 8.96e-5. Chat 2, 1185 tokens, aborts: `memory allocation
  of 312727306240 bytes failed`.
- 312727306240 is 1165 tokens x 8 experts x 2048 x 4096 x 4 bytes. `BlockwiseFP8Linear::gather_forward_raw`, where the
  FP8 kernel does not run (the CPU, or f32 inputs on CUDA), copied the whole weight of an expert for every routed token.
- It now hands its dequantized weight to `UnquantLinear`, which multiplies each expert once by all of its rows. Chat 2
  gives 1.21e-4, chat 3 (an image, a clip and a video with sound) 8.58e-5, and chats 4 to 6 at most 1.53e-4.

Implication: every block-wise FP8 mixture on the CPU had this, not MiMo alone. A tiny prompt cannot show it.

## Run 12 - 2026-12-24 15:50

Command: the same with `--features cuda`; the reference in bf16 against itself in f32, over several initial weights.

Question: why is CUDA off by 0.3 to 1.2, with a wrong token in one chat?

- The reference in bf16 was off by 0.8 to 4.1 from its own f32 run, more than we were. A routing choice that flips moves
  everything after it, and the norms without weights undo any scaling down.
- Tried and not enough: a smaller head (too many near ties, 164 seeds without a fixture), a smaller query scale, calmer
  tower weights alone, a calmer router alone. Gates around -0.4, which let less of each branch in, with calmer tower
  weights bring the reference's own drift to 0.1 to 0.25.
- "Features as the towers leave them" was then hidden (0.108), so the audio tower's last norm has a gain of about 5.

| | not paged | paged |
| --- | --- | --- |
| CPU, safetensors | 2.0e-5 | 2.0e-5 |
| CPU, GGUF pair | 2.5e-5 | 2.5e-5 |
| CUDA, safetensors | 1.6e-2 | 6.5e-3 |
| CUDA, GGUF pair | 1.3e-2 | 4.9e-3 |

The logits reach 9.2, and each of the 18 mistakes moves them by 1.1 to 13. The UQFF reload passes too. The tolerances of
the test are the shared ones.

## Run 13 - 2026-12-24 15:58

Command: one fix taken out at a time, the test run, the file put back.

| taken out | result |
| --- | --- |
| norm of each head's output | off by 4.3 |
| norm of the embeddings | another token, off by 9.0 |
| query scale | another token, off by 5.7 |
| router scale | another token, off by 5.0 |
| Pillow's Lanczos | another token, off by 1.1 |
| causal padding of the audio convolutions | off by 2.4 |
| separators between video frames | 179 prompt tokens for 180 |
| router scale of the GGUF binding | another token, off by 5.9 |

The residual shares are held by the unit test `shares_keep_the_length`, the commentary by
`atem_commentary_before_a_call_is_content`. The FP8 gather's memory has no test: one that fails without the fix has to ask
for more memory than the machine has. `routed_rows_match_each_expert_alone` holds its values.

## Run 14 - 2026-12-25 04:13

Command: the config, tensor index, tokenizer and chat template of MiMo-V2.6-Distill-Qwen-9B against those of Qwen3.5-9B; its config
through our parser; a call rendered by its template and read by our tool parser.

Question: does the distilled 9B load, and do its tool calls come back as written?

- It is Qwen3.5-9B: the config differs in fields at their defaults, the 760 tensors are Qwen's 775 without the MTP layer. The config
  still says `mtp_num_hidden_layers: 1`; `--mtp` answers that the checkpoint has no built-in MTP head. The weights were not downloaded.
- Its template is that of V2.6, not Qwen's. A value stands between its tags as it is, where Qwen puts a newline on either side.
  We took those newlines off MiMo's values too: a text that begins or ends with a line break lost it. So "the parser already reads"
  them in Run 6 held for the names and most values only. V2-Flash and V2.5 say in their prompt that a value is preserved
  exactly, newlines included, and vLLM's MiMo parser keeps them.
- The template also has `custom` tools, whose input is raw text in place of the parameters. Requests here have function
  tools only, for every model, so there is nothing to attach it to.
- `tokenizer.json` splits words by `\p{L}+`, while `tokenizer_config.json` and Qwen's own file have `[\p{L}\p{M}]+`. We follow
  `tokenizer.json`; text with combining marks is split otherwise. Which one the model was trained with is not published.

Implication: a format of its own for MiMo in the shared XML parser, chosen by whether the template writes a newline after
the parameter tag.
