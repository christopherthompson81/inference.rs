# Repairing the dense models and Maple

Models merged without a run of their published checkpoints: Maple, then Arcee, Jais 2, Jais 1, PLaMo 1 to 3, Apertus,
Nanbeige 4.2 and Beam. Each needs a tiny checkpoint in the published layout that matches a reference, with a test shown
to fail on the likely mistakes, and a run of the real weights against a reference.

## Run 1 - 2026-12-23 10:26

**Question:** why does Maple's GGUF stop at layer 13, and what does its forward pass do that the reference does not?

**Command:** read `crates/inference-models-other/src/maple/mod.rs` beside modeling_maple.py, llama.cpp's
`src/models/maple.cpp`, the published `config.json`, the tensor list and the GGUF's metadata.

**Finding:**
- The loader asks for the stacked experts as dense tensors, 1 GB for each projection in F32. The allocation fails at
  layer 13, `if let Ok(..)` drops the error, and the per-expert names it tries next are not in the file.
- The embedding is `model.word_embeddings` in the checkpoint; the model read `model.embed_tokens`.
- The gate was clamped at -7 too; the reference clamps it at 7 only.
- The layer pattern was hardcoded, positions came from the first sequence of a batch, there was no paged attention or
  device map, and each token ran its experts one by one after a copy of the router's output to the host.

**Implies:** nothing in the copy is worth keeping: `DecoderSpec` has the partial RoPE, NoPE layers, windows, q/k norm, and
`Activation::ClampedSilu` is this clamp.

## Run 2 - 2026-12-23 10:35

**Question:** do deepgrove's Python code and llama.cpp agree on a tiny checkpoint, so either can be the reference?

**Command:** `scripts/published_tiny_reference.py <llama.cpp> <build> --remote-code <dir> --only maple`

**Finding:** the first try differed by 4.22. transformers 5 builds a model on the meta device, where this code's
`inv_freq` buffer is lost; building it directly gave 6e-3. The rest is llama.cpp's flash attention on the CPU, which is off
by that much even with F32 weights and cache: with it disabled the two agree within 5e-6, and Python in F64 is
within 5e-6 of F32.

**Implies:** `llama_cpp_logits.cpp` disables flash attention, and the script fails when the two references differ by 1e-4.
The two differ on purpose in one place: FlashAttention's window `(512, 0)` is 512 keys behind the token, 513 with
itself, where llama.cpp and our kernels count 512 with it. The stand-in for `flash_attn` follows llama.cpp.

## Run 3 - 2026-12-23 10:39

**Question:** does the rewritten Maple match the reference on the tiny checkpoint, and does the fixture see mistakes?

**Command:** `scripts/local_ci.sh --tests [--cuda] --filter='test(/^published_tiny::/)'`

**Finding:** three steps to a pass.
- Off by 4.5 at first: the fixture kept one row more than the harness counts, so every row was compared with its neighbour.
- Then off by 4e-3 with the right tokens. The CPU cache holds keys and values in F16; the same rounding in the Python
  reference moves it by 6e-3. The test sets `INFERENCE_RS_CPU_KV_F32=1`.
- Now, largest difference over the prompt's last 8 rows and 6 decode steps, safetensors and GGUF, eager and paged:
  5.7e-6 on the CPU, 9.0e-3 on CUDA (its prompt kernel takes 16-bit operands).
- With one config field wrong: adjacent RoPE 3.2, full rotary width 3.7, window 9 for 8 4.0, no global layer 1.2, no
  clamp 2.8.

**Implies:** the tests of the other models here run zero weights and check the shape of the output, so they see none of
this. Each is replaced by a case of `published_tiny`.

## Run 4 - 2026-12-23 10:46

**Question:** does the published Maple GGUF (TQ1_0 experts, Q4_K head) load, and does it match llama.cpp?

**Command:** `llama-perplexity -f README.md -c 512 --chunks 6 -ngl 99 -fa off --save-all-logits <base>`, then
`inference quantize kld -m <gguf> --kld-base <base> --resident`; the same with `-c 2048 --chunks 2`, past the window of 512.

**Finding:** it loads in 4.4 s, where it stopped at layer 13 before. KL divergence from that base:

| run | 512: mean / median / PPL | 2048: mean / median / PPL |
| --- | --- | --- |
| llama.cpp CUDA, flash attention off (the base) | - / - / 46.3 | - / - / 77.9 |
| llama.cpp CUDA, flash attention on | 0.087 / 0.031 / 47.5 | 0.128 / 0.031 / 80.9 |
| llama.cpp CPU | 0.096 / 0.040 / 47.9 | 0.147 / 0.039 / 82.1 |
| ours, F32 | 0.084 / 0.031 / 46.4 | 0.132 / 0.030 / 79.7 |
| ours, default dtype | 0.093 / 0.036 / 47.9 | 0.164 / 0.035 / 81.5 |

Greedy text: "The capital of France is" -> " Paris. Paris is known for the Eiffel Tower, the Louvre Museum, and the Notre
Dame Cathedral ...", the same facts as llama.cpp in other words. Both fall into a loop on a Japanese prompt.

**Implies:** 1.7-bit experts behind a 256-way router amplify rounding, so llama.cpp is this far from itself and this file
cannot show a difference under about 0.1. The exact check is the tiny one; the BF16 checkpoint is the next.

## Run 5 - 2026-12-23 10:55

**Question:** are the reported faults of Arcee and Jais 2 real?

**Command:** the `arcee` and `jais2` cases of `published_tiny` on the unchanged models.

**Finding:** both fail. The loaders passed `false` for the pairing, so safetensors rotated adjacent pairs: Arcee is off by
3.1 (its YaRN scaling was ignored too), Jais 2 by 2.3. For the GGUFs it is the other way round: llama.cpp's converter
permutes Arcee's Q and K and leaves Jais 2's alone, while the schema table had half-split for both. Not in the reports:
- a published Jais 2 GGUF does not load at all, because the `jais-2` pre-tokenizer was unknown (`jais` too);
- Jais 2 ignored transformers 5's `rope_parameters`, so its base fell back to 10000;
- both config readers dropped `head_dim`, and Jais 2's dropped the LayerNorm epsilon.

**Implies:** a shared `RopeParameters` reads `rope_scaling` and `rope_parameters` into the decoder's `RopeKind`. After the
fix the largest difference is 3.4e-6 on the CPU, 2.9e-3 on CUDA. Wrong pairing 2.5 and 2.3, no YaRN 1.8, wrong base 0.6.

## Run 6 - 2026-12-23 10:59

**Question:** does the real AFM-4.5B match llama.cpp, from its safetensors and from its published GGUF?

**Command:** the published safetensors converted to a BF16 GGUF, `llama-perplexity` on that as the base (512 tokens, 6
chunks), then `inference quantize kld --resident`.

**Finding:** base PPL 18.02.

| run | mean KLD | median | PPL |
| --- | --- | --- | --- |
| ours, safetensors | 0.00089 | 0.00048 | 18.08 |
| ours, BF16 GGUF | 0.00083 | 0.00051 | 18.11 |
| ours, published Q4_K_M | 0.05442 | 0.02488 | 18.58 |
| llama.cpp, published Q4_K_M | 0.05444 | 0.02452 | 18.63 |

Greedy text over 48 tokens is the same as llama.cpp's for two of four prompts and splits late on the others, such as
" Paris. is a true statement. True. The Eiffel Tower is located in London. False ...".

**Implies:** AFM is proven and listed again.

## Run 7 - 2026-12-23 11:03

**Question:** can Jais 2 be run on its published weights?

**Finding:** no. Both official repositories (safetensors and GGUF) sit behind an access form, so not even the config is
readable here. A public fine-tune in the same layout is the nearest thing; it says nothing about the official config.

**Implies:** Jais 2 stays off the page until someone with access runs the official file.

## Run 8 - 2026-12-23 11:23

**Question:** which of the reported Jais 1 faults are real, and does the 590M model match llama.cpp?

**Command:** the `jais` case of `published_tiny`, first on the unchanged model; then the published safetensors and GGUFs
against `llama-perplexity` on our F32 conversion of the same checkpoint (512 tokens, 6 chunks).

**Finding:** all four reports hold: the checkpoint's GPT-2 `Conv1D` weights are transposed, the muP scale of the scores is
`1/head_dim` and not `1/sqrt(head_dim)`, SiLU belongs on `c_fc2` and not on `c_fc`, and heads that are not a power of two take
every second slope of twice as many. Not reported:
- `alibi_scaling` was ignored;
- the GGUF has the muP scales multiplied in, and a `config.json` beside it applied them a second time.

The model is now the shared decoder with an ALiBi switch and transposed weights. Tiny: 1.4e-6 on the CPU, 4.3e-4 on CUDA; wrong
variants 0.26 (no `alibi_scaling`) to 2.9 (no embedding scale). Real, base PPL 16.18:

| run | mean KLD | median | PPL |
| --- | --- | --- | --- |
| ours, safetensors | 0.00084 | 0.00058 | 16.22 |
| ours, F16 GGUF | 0.00072 | 0.00051 | 16.23 |
| ours, Q8_0 GGUF | 0.00138 | 0.00105 | 16.25 |
| llama.cpp, Q8_0 GGUF | 0.00078 | 0.00067 | 16.24 |

Greedy text is llama.cpp's on two of four prompts and splits after 20 tokens on the others.

**Implies:** Jais 1 is proven. It stays without paged attention, whose kernels take slopes but no scaling.

## Run 9 - 2026-12-23 11:28

**Question:** PLaMo 1: the reported names and K/V groups, and anything else?

**Finding:** `model.layers.layers.N` and the groups are both real. The checkpoint's five K/V heads serve heads 0 and 5, 1 and 6
and so on: they are tiled over the heads, not repeated next to each other, so a grouped attention needs Q and the output
projection reordered. llama.cpp's converter does that to the file, which is why only the safetensors need it here
(`StoredLayout::TiledHeads`). RoPE was on adjacent pairs, the reference rotates halves. Dead end: the tiny GGUF first failed on
its pre-tokenizer, which was the fixture's fault and not the model's.

Tiny: 2.9e-6 on the CPU, 2.7e-3 on CUDA; wrong pairing 3.0, neighbouring groups 4.8. Real 13B, Q4_K_M, against llama.cpp on the
same file: mean KLD 0.00043, median 0.00026, PPL 16.32 to 16.33. Three of four greedy texts are identical over 48 tokens.

**Implies:** the GGUF is proven; the safetensors have to be loaded once.

## Run 10 - 2026-12-23 11:45

**Question:** PLaMo 3: the reported norm offsets and YaRN, and why do the GGUFs differ?

**Finding:** the old model read Hugging Face's common names (`self_attn`, `input_layernorm`), of which the checkpoint has none.
Its norms store what is added to 1, 0.2, 1 and 1/5^1.5; YaRN was ignored; RoPE was on adjacent pairs. Two dead ends on the GGUF:
1. it did not load, because the converter leaves `.weight` off the post norms;
2. then it was off by 5.5: the converter has already added the offsets and we added them again. Stored layouts are now ignored
   when the weights come from a GGUF or a UQFF.

llama.cpp has no `truncate: false` for YaRN's range. With the same truncation in Python the two agree to 3.3e-6, without it they
differ by 0.10, so that is the only difference; we follow Python for safetensors and for GGUFs.

The GGUFs and the safetensors both need PLaMo's own tokenizer, a unigram model with byte fallback, which neither loader had.

## Run 11 - 2026-12-23 11:48

**Question:** the issue says no fault was found in Apertus and Nanbeige from safetensors. And their GGUFs?

**Finding:** right for the safetensors. The Apertus GGUF needed names for its q/k norms and the `xielu.*` arrays, which a
`config.json` beside the file does not have either. The Nanbeige GGUF rotated halves where the converter had permuted Q and K to
adjacent pairs, and a file without a config ran GELU for SiLU (off by 0.82). Both models had copies of the decoder and no
paged attention; both now run on the shared one, with an xIELU MLP and with loops over the layers.

An Apertus checkpoint without its xIELU parameters used to run on made-up ones; now it is an error.

## Run 12 - 2026-12-23 12:04

**Question:** the tiny tests on CUDA.

**Finding:** seven of eight pass; Apertus is off by 2.4e-2 with 2e-2 allowed. Rounding only the attention's inputs and output to
f16 in transformers moves the same logits by 2.5e-2 (Arcee's and Jais 2's by about 1e-3), so the fixture amplifies rounding: its
second layer had a positive `alpha_p` of 2 before softplus. With 0.25 there the same rounding moves it by 6.8e-3.

**Implies:** the fixture was regenerated rather than the tolerance widened. Largest differences since, on every format, paged or
not:

| model | CPU | CUDA | smallest wrong variant |
| --- | --- | --- | --- |
| Apertus | 2.4e-6 | 7.6e-3 | 1.3 |
| Nanbeige | 1.9e-6 | 2.1e-3 | 0.40 |
| PLaMo 3 | 3.3e-6 | 3.2e-3 | 0.89 |

## Run 13 - 2026-12-23 12:09

**Question:** do the real PLaMo 3, Nanbeige 4.2 and Apertus match llama.cpp?

**Command:** a BF16 conversion of each checkpoint as the base (512 tokens, 6 chunks), then `inference quantize kld --resident`.

**Finding:**

| run | PLaMo 3 0.8B mean / median | Nanbeige 4.2 3B | Apertus 8B |
| --- | --- | --- | --- |
| ours, safetensors | 0.0035 / 0.0012 | 0.0069 / 0.0007 | 0.00066 / 0.00051 |
| ours, BF16 GGUF | 0.0036 / 0.0013 | 0.0075 / 0.0008 | 0.00066 / 0.00051 |
| ours, published Q4_K_M | 0.141 / 0.063 | 0.121 / 0.027 | 0.0297 / 0.0178 |
| llama.cpp, published Q4_K_M | 0.137 / 0.060 | 0.115 / 0.026 | 0.0294 / 0.0177 |

PLaMo 3's published model only translates, so its perplexity on this text is meaningless (29000) and the match is what counts.
Its translations of three sentences are llama.cpp's but for one comma. Nanbeige's and Apertus's texts are sensible and share
long prefixes with llama.cpp's.

**Implies:** the three are proven.

## Run 14 - 2026-12-23 12:09

**Question:** does our PLaMo tokenizer give the Python tokenizer's ids?

**Command:** a scratch test over the published `tokenizer.jsonl` and GGUF vocabularies of PLaMo 2 and 3: English and Japanese
sentences, a README, a C source, emoji and rare scripts, runs of spaces.

**Finding:** the same ids on all prose, and every text decodes to itself. The scores were summed as floats, so ties fell either
way; Python sums integers of 1e-4, and so do we now. What is left is ties: of two splits with equal scores Python takes the one
whose first token is longer, the unigram model of the `tokenizers` crate the one whose last token is. That changes the order of
the tokens in runs of spaces and repeated characters: 214 of 10234 ids in the C source for PLaMo 3, none in its README.

**Implies:** kept; the pieces and their total score are the same. An exact match needs a unigram model of our own.

## Run 15 - 2026-12-23 12:15

**Question:** PLaMo 2: the reported faults, and which reference can be trusted?

**Finding:** the old model was a dense decoder with a Mamba-2 guess in it: none of the checkpoint's names matched, the window, the
local RoPE base and the per-head Mamba 1 (normed B, C and dt) were missing. PLaMo 2 now runs on the Granite hybrid stack, which
already had both layer kinds, a scan and the caches.

llama.cpp is no reference here. It knows neither the window nor the local RoPE base, it aborts on a graph as small as the
fixture, and on a published Q8_0 GGUF of the 1B model its perplexity is 1275 where the model's Python has 13.3 on the same tokens.
The bases below were therefore written from the Python code in `llama-perplexity`'s format. Its two CUDA packages are replaced by
their own reference step functions, a token at a time.

## Run 16 - 2026-12-23 12:21

**Command:** `inference quantize kld --resident` for the 1B model against the Python base, then greedy text.

**Finding:** the scores match, the text does not come:

| run | 512 tokens: mean / median, PPL | 4096 tokens |
| --- | --- | --- |
| Python | PPL 13.27 | 9.01 |
| ours, safetensors | 0.00045 / 0.00034, 13.29 | 0.00052 / 0.00025, 9.00 |
| ours, Q8_0 GGUF | 0.0036 / 0.0027, 13.36 | 0.0031 / 0.0021, 9.05 |

The Q8_0 file answers most prompts with NaN logits, and so does the CPU with the safetensors. All tiny tests had passed. Two
faults, both from numbers that random weights do not reach:
1. dt reaches 201, and the CPU's scan took `ln(1 + e^x)` of it, infinite in f32. The CUDA and Metal scans already have the
   identity above 20; the Vulkan shaders and the tensor fallback had the CPU's fault. All now agree.
2. what enters the Mamba `out_proj` passes 8e6, where an int8 activation block's scale leaves f16. PLaMo 2 norms after
   `out_proj` alone, so nothing before it bounds this. The row's largest value is now taken out before the projection and
   multiplied back after it.

With both, safetensors on CUDA and the CPU, Q8_0 and Q4_K loads all answer the seven prompts; the first tokens agree but for one of Q4_K.

**Implies:** the fixture has such weights now: a dt bias of 100 in one layer and of 1e8 in another. Undoing the first fails three
tests on the CPU; undoing the second fails the quantized load. A dead end on the way: scaling the conv's weight instead drove
`bcdt_proj`'s input out of range too, which the published weights do not do.

## Run 17 - 2026-12-23 12:47

**Question:** the same runs with both faults fixed.

**Finding:** the scores stay (safetensors 0.00044 and 0.00050, Q8_0 0.0035 and 0.0031). On the CPU all four greedy texts are
Python's to the last of 48 tokens; on CUDA in BF16 three are, and the fourth lists the sights of Paris in another order. The
Q8_0 file's text is fluent, but it puts the boiling point of water at 1000 degrees, which its KLD does not explain (Run 22).

Tiny: 4.4e-6 on the CPU, 2.1e-3 on CUDA; wrong variants 0.85 (RoPE base) to 2.7 (pairing).

**Implies:** PLaMo 2 is proven.

## Run 18 - 2026-12-23 12:49

**Question:** do the published safetensors of PLaMo 1 (26 GB) and Maple (38 GB) load?

**Command:** `inference serve -m <dir> --isq q8_0` (Maple `--isq q4k`), four greedy prompts.

**Finding:** Maple does, and writes what its GGUF writes: Paris with the Eiffel Tower, the Louvre and Notre Dame; water at 100
degrees; a loop on Japanese. PLaMo 1 does not: the repository has SentencePiece's `tokenizer.model` and no `tokenizer.json`.

**Implies:** PLaMo 1 needs that file read. It is a unigram model with byte fallback, an NFKC table and no rewriting of
spaces, which the `tokenizers` crate can hold.

## Run 19 - 2026-12-23 12:59

**Question:** what does Beam's forward pass lack, and does it match the reference on a tiny checkpoint?

**Command:** the model beside vLLM's Beam, llama.cpp's `src/models/beam.cpp`, the published config and tensor headers; then the
`beam` case of `published_tiny`.

**Finding:** the old model read other config keys than the published ones and failed at several places:
- `gate_proj` was one value a head, where the checkpoint has one for each of the heads' dimensions, and `gate_bias` was unread;
- the router took a softmax without the selection bias, groups or scale, where Beam sorts sigmoid scores with a bias and
  chooses within the best groups; its experts ran token by token;
- `layer_types`, `mlp_layer_types` and the base in `rope_parameters` were ignored, so which layers slide, have RoPE or are
  dense came from keys the config does not have;
- the query scale was a logarithm of the position, off unless a key the config lacks turns it on;
- the GGUF's config had only two expert counts, and its norms and gate had no binding;
- decode was eager only.

No Python is published, so the golden is vLLM's code rewritten in plain
PyTorch, with llama.cpp within 1.4e-5 of it. On the shared decoder: 2.8e-5 on the CPU, 8.3e-3 on CUDA, the same from
safetensors, from the GGUF and from the GGUF beside its config, paged and not.

| wrong variant | off by |
| --- | --- |
| adjacent RoPE pairs | 13 |
| every layer sliding | 11 |
| window 9 for 8 | 7.0 |
| no expert groups / 3 groups kept for 2 | 8.3 / 7.3 |
| no soft cap | 0.87 |

Two dead ends. The first fixture had logits up to 28 and was 0.028 off on CUDA, past the tolerance of 0.02; relative to their size
that is a quarter of Maple's error, so the head is smaller now and the tolerance is as it was. And I first misread the query scale as `1 + x^0.1`.

**Implies:** the published model has 501B parameters, so this is all the evidence there is here.

## Run 20 - 2026-12-23 13:04

**Question:** does the fixture see the parts of Beam no config field turns off?

**Command:** the same test with each part taken out of the code.

**Finding:** without the query scale 0.047 off (CPU only: CUDA's tolerance is 0.02 and the logits have since become smaller); without the
gate's bias every layout fails; without the depth-scaled residual sums it passes.

**Implies:** the last is no blind spot. The reference makes its `n`th sum `out / sqrt(n) + residual * sqrt((n - 1) / n)`, which times
`sqrt(n)` is the plain sum, and an RMS norm stands before everything that reads it. The scaling is out of the code again.

## Run 21 - 2026-12-23 13:27

**Question:** does the tokenizer built from `tokenizer.model` give sentencepiece's ids?

**Command:** a throwaway test over 769 texts (code, documentation, Japanese, 400 of random pieces) against sentencepiece 0.2.2.

**Finding:** at first 60 texts differ, in runs of more than 16 spaces. The score I gave user-defined pieces (-0.1) was wrong: tiny
models bisected in Python show 0.1 for each byte past the first, whatever the other scores are. With that, 732 are equal, 33
split a run of spaces another way of the same score (sentencepiece adds in f32), and 4 differ otherwise: two hold a special token's
name, which transformers splits off too; one is another tie; one has a half-width kana with a separate voicing mark, which the
crate's NFKC table does not join. All 769 decode alike.

The published weights, Q4_K at load: "Paris. The capital of the United States is Washington, D.C. ..."; a recursive Fibonacci;
100 degrees Celsius at 1.01325 atmospheres; and on the Japanese prompt, that Tokyo is the capital.

**Implies:** both layouts of PLaMo 1 run. The unit test pins the score.

## Run 22 - 2026-12-23 13:38

**Question:** why does the Q8_0 file of PLaMo 2 say 1000 degrees where a Q8_0 load of the safetensors says 212?

**Command:** the prompt token counts of both.

**Finding:** 5 against 6. The file has no `add_bos_token` key, and the checkpoint's tokenizer adds the token. KLD runs on token ids, so
it could not show this. llama.cpp drops the token too.

**Implies:** a `plamo2` vocabulary without the key adds it now, and the file writes the checkpoint's text: 212 degrees Fahrenheit
(100 degrees Celsius). Compare text as well as scores.

## Run 23 - 2026-12-23 13:51

**Question:** does Jais 2 agree with llama.cpp on trained weights, when the official ones are gated?

**Command:** a public fine-tune's Q4_K_M GGUF, `llama-perplexity` base and `inference quantize kld`, four greedy prompts.

**Finding:** 0.00091 mean, 0.00069 median, PPL 23.195 for 23.190, and all four texts are the same.

**Implies:** the GGUF path holds on trained weights. The official files, and trained weights in the safetensors layout, are still
unseen, so Jais 2 stays off the page.

## Run 24 - 2026-12-23 14:11

**Question:** do the published safetensors of PLaMo 1 and Maple score as their GGUFs do?

**Command:** `inference quantize kld -m <dir> --kld-base <base> --resident --device cpu --dtype bf16`, against llama.cpp's logits
from the quantized GGUF.

**Finding:**

| model | safetensors, BF16 | the base's own GGUF in this engine | base PPL |
| --- | --- | --- | --- |
| PLaMo 1 (6 chunks) | 0.0101 / 0.0050, PPL 16.66 | 0.00043, PPL 16.32 | 16.33 (Q4_K_M) |
| Maple (2 chunks) | 0.096 / 0.042, PPL 30.5 | 0.078 / 0.023, PPL 33.0 | 32.8 (TQ1_0) |

Maple's took 20 minutes, and its 6 chunks passed a limit of 50, on a busy CPU.

**Implies:** PLaMo 1's distance is what Q4_K_M rounds off. Maple's is within what llama.cpp differs from itself (Run 4). Both
layouts of both models hold.

## Run 25 - 2026-12-23 14:46

**Question:** does Jais 2 run on its official safetensors?

**Command:** `inference quantize kld -m <dir> --kld-base <base> --resident` on CUDA, also with `--decode`, against logits
transformers wrote in f32 on the CPU; then greedy text of four prompts and a chat, transformers in BF16.

**Finding:**

| text | mean / median KLD | PPL, transformers |
| --- | --- | --- |
| 6 chunks of 512 | 0.0027 / 0.0011 | 39.36, 39.31 |
| the same, by decode steps | 0.0026 / 0.0012 | 39.22, 39.31 |
| 1 chunk of 4096 | 0.0025 / 0.0008 | 14.45, 14.39 |

Prompt token counts and all five texts are the same. The config has `rope_theta` at its root.

**Implies:** Jais 2 is proven on its published weights, so it goes back on the page.
