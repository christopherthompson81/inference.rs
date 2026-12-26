# GGUFs over every tiny checkpoint

A sweep over the tiny generative checkpoints of `tiny_models.rs`: does a model's GGUF give the scores its safetensors do?
The published-config fixtures come with the GGUF llama.cpp's converter wrote from them (`published_tiny_reference.py`,
`small_vlm_tiny_reference.py`); for the others the sweep writes one with our own converter (`hf_convert`,
`mmproj_writer`), in F32. The GGUF is loaded alone, without its checkpoint's `config.json`.

## Run 1 - 2026-12-25 13:09

`INFERENCE_GGUF_SWEEP_KEEP=<dir> cargo nextest run -p inference --test integration -E 'test(/^gguf_sweep_tiny::/)'`, 167
models on the CPU: which GGUFs are written, read and scored alike? 11.7 s.

71 agree within 1e-4. 96 faults, few of them about scores:

| what | models |
|---|---|
| the pre-tokenizer name the harness gives (`default`) is not read back from a GGUF alone | 34 |
| the reader wants the original `config.json` (documented: multimodal GGUFs whose base model is not named) | 9 |
| our converter does not write the class, or its projector | 25 |
| our converter refuses the checkpoint | 24 |
| `deepseek2` has two loaders and the file does not say which | `deepseek_v3` |
| wrong scores | `plamo2` 4.9, `small_vlm/sarashina2_vision` with a picture 1.1 |

Next: a pre-tokenizer the reader knows, `config.json` where it is asked for, then each refusal and the two wrong scores.

## Run 2 - 2026-12-25 13:13 to 13:22

The same sweep after each harness fix: a pre-tokenizer the reader knows (`gpt-2`), the checkpoint's own `tokenizer.json`
beside the GGUF (tiny vocabularies have no merges, which the reader refuses), a SentencePiece or RWKV vocabulary where the
converter wants the file, and `config.json` for the nine that ask for it. What is left, and which of it is ours?

96 faults, 88, 82, 46, 45. Of ours, found on the way:

| fault | reaches |
|---|---|
| a text GGUF of Gemma 4 or Muse Glimmer without a projector fails with "at least one GGUF file is required": the search for LFM2-Audio's speech files opens the empty list of projectors | every such load by repository or path; since #1675 |
| `quantize gguf --checkpoint` cannot read a `config.json` with a bare `Infinity` | Mamba-Codestral |
| a `deepseek2` GGUF with sigmoid routing, named neither DeepSeek V3, R1 nor GLM-4, is refused as ambiguous between DeepSeek V3 and GLM-4.7-Flash, though the latter's decoder is the former's with fewer options | fine-tunes and other families of that architecture (Kimi K2, GigaChat 3, Cogito) |
| the converter wants fields transformers fills in: `moe_layer_interval` (ERNIE), `linear_conv_kernel_dim` (Qwen3-Next, Qwen3.5), `first_k_dense_replace` (K-EXAONE, written as 0 and then not read back) | checkpoints saved without the defaults |

The Whisper towers with a clip are off by 4e-4 to 2.4e-3: their convolutions are written in F16, as llama.cpp's are.

## Run 3 - 2026-12-25 13:24

`scripts/gguf_sweep_parity.py`: does llama.cpp, on our GGUF and on the one its own converter writes, give the
safetensors' scores? Every number was NaN: the script lost the first row of logits, an empty line of tokens stripped before
it. Fixed, run again.

The second run (13:30, 4 min 51 s) is analysed in Run 9.

## Run 4 - 2026-12-25 13:34 to 13:36

The sweep over the files llama.cpp's converter wrote (`INFERENCE_GGUF_SWEEP_FILES`), and again over ours after the last
harness fixes (a tokenizer's tokens past the vocabulary dropped, none copied beside a GGUF with a vocabulary of its own).

llama.cpp's files: 42 faults, all of them refusals: made-up tokenizers, pairs without a projector, `--tok-model-id`. No
score is off but `small_vlm/sarashina2_vision`'s. Ours: what is left of the 45 is 35 gaps with a reason each, and Whisper
towers within 5e-3 for their F16 convolutions. 2.7 s.

Found on the way: Gemma 3's GGUF said nothing of a sliding period other than 6, so a reader took 6.

## Run 5 - 2026-12-25 13:41 to 13:45

Part 2. The three Vulkan sweeps on `deepseek_v4_vl`, `glm_moe_dsa`, `kimi_k3_text` and `small_vlm/ling3_vl` with the matrix
cores left on (`KEEP_CORES=1`, a debugging aid): plain, with every expert taken, with every token taken by the sparse
attention, and on the CPU with each matmul's operands rounded to f16.

All four part by a token somewhere. Taking all experts does not mend `deepseek_v4_vl` or `glm_moe_dsa`; taking all tokens
does more for both. But a checkpoint with another `top_k` is another model, so this ranks causes and proves none. The CPU
with f16 operands moves `kimi_k3_text` by 9e-2 and `ling3_vl` by 4e-2, about as far as Vulkan, without swapping a token.

## Run 6 - 2026-12-25 13:50 to 13:51

A scratch tape on every descending sort, which both the experts' and the sparse attention's choices go through: record the
choices of one run, compare them with another's, then give them to it. Prompts of 41 and 29 tokens and 9 steps, on the CPU
in f32, on Vulkan with matrix cores, and there in chunks of 8.

| model | first choice that differs | scored apart by | the row's scores are off by | answers apart | with the other's choices |
|---|---|---|---|---|---|
| `deepseek_v4_vl` | sparse attention's token 7 or 1, at decode | 1.9e-4 | 3.3e-4 | another token | 1.5e-3 |
| `glm_moe_dsa` | sparse attention's token 0 or 25 | 1.6e-3 | 8.9e-3 | another token | 9.4e-3 |
| `kimi_k3_text` | experts 2 and 5 | 1.4e-3 | 3.4e-3 | another token | 1.2e-1 |
| `kimi_k3_text`, whole or in chunks | experts 5 and 2 | 2.6e-3 | 3.4e-3 | another token | 1.2e-1 |
| `small_vlm/ling3_vl`, whole or in chunks | experts 4 and 11, at decode | 1.1e-3 | 1.0e-3 | another token | 2.8e-2 |

Every first difference is a pair nearer to each other than the rounding of their scores, and every later one follows from
it. The assumption holds for `kimi_k3_text` and `ling3_vl`; for `deepseek_v4_vl` and `glm_moe_dsa` the pair is of tokens the
sparse attention keeps, not of experts. What is left of `kimi_k3_text` is the f16 rounding of Run 5. No fault, no change.

## Run 7 - 2026-12-25 13:53

`plamo2` was 4.9 off from its GGUF alone, and passes with its `config.json`. What does the file leave out, and do published
files leave it out too?

llama.cpp writes no window, no RoPE base of the windowed layers and no list of full-attention layers. We filled in the
config class's defaults, 2048 and 10000. The published configs: the 1B has both at the defaults, the translate models have
a window of 32768, a base of 1000000 for all layers and no full-attention layer. The headers of the published GGUFs of the
translate models and of the 2.1 2B say `rope.freq_base = 1000000`. So **every attention layer of a PLaMo 2 Translate GGUF ran
on the wrong RoPE base**, and saw 2048 tokens. llama.cpp gives all layers the one base; it is no reference otherwise, as it
aborts on a graph this small.

Now all layers take the file's base, and a base other than 10000 means the window of 32768, a guess from those two
families. The fixture as such a model: 3.6 off before, below 2e-4 after. The fixture proper has a base and a window of its
own, so the sweep keeps giving it its config.

## Run 8 - 2026-12-25 13:56

All fixes taken out at once: which tests notice?

Seven faults in the sweep (`deepseek_v3`, `ernie4_5_moe`, `gemma4`, `k_exaone`, `mamba2`, `qwen3_5_moe`, `qwen3_5_text`), the
new test of a text GGUF without its projector, by path and by repository name, and the one of `plamo2`. Gemma 3's period has
a unit test.

An empty list of projectors comes only from the load of a Gemma 4 or Muse Glimmer text GGUF. Of the other places that open
projectors, two check for it, d1-omni's is reached only with a projector named, and an encoder's has just fetched one.

## Run 9 - 2026-12-25 13:57 to 14:02

`scripts/gguf_sweep_parity.py` again over fresh files: does llama.cpp agree on ours? 55 s, as the imports are now made
once and a llama.cpp that hangs on the made-up RWKV vocabulary is stopped after 10 s.

54 of our files give a score there, 40 of them ours within 1e-4. The others:

| model | off by | why |
|---|---|---|
| `minimax_m3`, `minimax_m3_vl` | 1.8, 1.3 | llama.cpp runs its sparse attention only with flash attention on, else dense; with it 1e-3 |
| `granite_speech` | 3.5 | transformers does not divide Granite Speech's logits by `logits_scaling`, nor do we; llama.cpp does. A temperature |
| `glm5_next` | 0.25 in one row of 40 | the rest within 6e-6. Sparse attention cuts scores to 0; assumed to be a tie, as seen before in batches |
| `qwen3_vl`, `qwen3_vl_moe`, `qwen3_5_moe` | 5e-2 to 8e-3 | the tiny M-RoPE sections leave pairs llama.cpp does not rotate; with even ones 2e-5 to 4e-4 |
| `olmo3` | 1.6e-2 | llama.cpp takes YaRN's own factor in place of a stated one, here 1.1 for 1.07; published ones state YaRN's |
| `gemma2`, `gemma3`, `meralion2`, `starcoder2` | 1e-3 to 2e-3 | its GELU is a table in f16 |
| `kimi_k3`, `kimi_k3_text` | 5e-4, 1.5e-3 | not looked into; the rounding of Run 5 moves these models further |

`gemma3` was 4.4 off before its period was written.

Our reader on llama.cpp's fresh files (14:02): refusals as in Run 4, no score off. One is a file without a tensor: its
converter writes an empty projector for `small_vlm/internvl_hf`, whose names lack the `model.` it looks for.

`small_vlm/sarashina2_vision` with a picture: llama.cpp's converter drops `norm.*`, the norm after the merger. The fixture's
Python without that norm gives what we do from the file, so the reader is right and the file is not.

## Run 10 - 2026-12-25 23:15 to 23:29

The converter's gaps, part 1. Which of the refused classes can be written as llama.cpp writes them? Read first, then
`cargo nextest run -p inference-gguf -E 'test(/hf_convert/)'`, a new test holding our conversion to the GGUFs llama.cpp's
converter made of 12 committed checkpoints: the same metadata, types, shapes and bytes.

Written now: Mistral Small 4, Kolibri, Laguna, Ling 3 (and its VL), MiMo V2, Spark 2.5, Nemotron-H Puzzle, Nemotron
Transcribe's decoder, and FP8 weights of every class. FP8 becomes floats: scales a block, a row, a tensor or, in MiMo V2, a
training rank at a time.

First run: 12 of 12 the same, but for DeepSeek's sparse attention `indexer.proj`, which llama.cpp keeps in F32 and we wrote
in the checkpoint's type. Fixed for GLM-5 and DeepSeek V3.2 too.

llama.cpp has two answers for FP8: floats, or, without `--outtype` and with a scale a tensor or a row, E4M3 as stored beside
its `.scale`. We write the first only. Blockwise scales, the common kind, it turns into floats as well.

Not written:

| class | why |
|---|---|
| LLaVA 1.5, LLaVA-NeXT | not registered in `convert_hf_to_gguf.py`; only the legacy scripts write them, and we have no reader for that layout |
| CogVLM2 | llama.cpp's CogVLM has a fused qkv with as many keys as queries, which this decoder has not |
| Sarvam's MLA model | llama.cpp has the 30B class only |
| Ultravox's text half | llama.cpp refuses it: the text model's own GGUF goes beside the projector |

## Run 11 - 2026-12-25 23:29 to 23:47

Part 2: the projectors, and Llama 4's text GGUF alone. The sweep over all models, then the tiny tests that had written these
projectors by hand and now call the writer.

New: DeepSeek V4 Vision, GLM-4V, GLM-4.5V, GLM-OCR, GLM-5V, GLM-5.x-Flash, Kimi-VL, Kimi K2.5 and K3, Ling 3 VL, InternVL
`-HF`, Nemotron Omni V3. First sweep: 3 faults, all of the fixtures. The two Nemotrons had no expert layer, so their text
GGUF took the dense architecture, which no published pair has; the tiny Omni has one now. The tiny Mistral 4 has K and V of
its MLA already split, as no published file does; the committed Mistral Small 4 covers the class.

llama.cpp loads a Llama 4 text GGUF without a projector, so we do too, as with Gemma 4: 0 off from the whole checkpoint within
1e-4, by path and by repository name. The config still has to come from the base model.

llama.cpp's converter gives InternVL `-HF` a projector without a tensor (Run 9). Ours has the original InternVL's layout,
which our reader loads; llama.cpp's was not run on it.

## Run 12 - 2026-12-25 23:54 to 2026-12-26 00:14

The same comparison for the checkpoints built in code: `scripts/gguf_sweep_parity.py`, then metadata and bytes of both files.

- FP8 GGUFs of Kolibri, Laguna, Ling 3, MiMo V2, MiniMax M2 and Spark 2.5: identical, and they score alike in llama.cpp.
- Projectors of GLM-4V and GLM-OCR: identical. GLM-5.x-Flash: `clip.vision.image_size` 192 for 336, transformers' default
  where the config is silent. Fixed.
- llama.cpp's converter gives up on tiny towers: it maps numbered projector tensors only up to the tower's number of layers.
  With a third layer (eight for the Omni): GLM-5V identical, DeepSeek V4 Vision but for our chat template, Kimi-VL and Kimi
  K2.5 the same tensors. There llama.cpp states an image size of 896 whatever the patch size, and for K2.5 the published
  tower's sizes in place of the tiny one's; the same numbers for the published models.
- Nemotron Omni V3: we wrote Nano Omni's layout, with Q, K and V apart, where llama.cpp keeps them fused. Now the same
  tensors. llama.cpp says nothing of the sound tower in the metadata though it writes its tensors; we describe it.
- Nemotron-H Puzzle and Nemotron Transcribe, given the config keys the published ones have: identical text GGUFs.
- `kimi_k3`: the text GGUF lacks the chat template llama.cpp ships for it. The checkpoint has none.
  As before this work; not changed.
- Not compared, as llama.cpp's converter refuses the tiny checkpoint: the text half of `deepseek_v4_vl` (experts named
  otherwise) and of `glm5v_built`, whose committed twin is identical (Run 10).
