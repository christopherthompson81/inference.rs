# Text in messages that turns into control tokens

The engine renders a chat template to one string and encodes it whole, so an added token's spelling in a message
becomes the token. This log is about keeping the joined encoding while only the template can write control tokens.

## Run 1 - 2026-12-23 11:28

**Question:** which added tokens exist, and does the "special" flag tell a control token from text?

**Command:** a script over the `added_tokens` of every `tokenizer.json` in the local caches (27 distinct lists).

**Finding:** the flag does not tell. Not flagged: `<think>`, `<tool_call>`, DeepSeek's `<|User|>` (fullwidth bars) and
Kimi K3's `<|open|>`. But added tokens are also ordinary text: the digits `0` to `9` (ERNIE, Parakeet), runs of
newlines, tabs and spaces (Gemma 3, OLMo, ModernBERT), HTML tags (`<table>`, `<h1>`: Gemma 3), `\begin{` and `\boxed{`
(Apertus), words such as `python` (LFM2.5's encoder). Refusing every added token in text would change the ids of
ordinary prompts.

**Implication:** the rule needs the spelling as well as the flag, and those ordinary ones have to stay as they are.

## Run 2 - 2026-12-23 11:43

**Question:** what does the unchanged renderer write for every template we ship and llama.cpp's?

**Command:** `INFERENCE_UPDATE_PROMPT_PINS=1 INFERENCE_TEST_PROMPT_DUMP=<file> INFERENCE_TEST_PROMPT_TEMPLATES=<llama.cpp>/models/templates
scripts/local_ci.sh --tests --filter='test(/prompt_sweep_tests/)'` before any change to rendering.

**Finding:** 117 templates (28 in the repository without a date, which are pinned in `prompt_sweep_pins.json`) and 12
conversations each: 1237 prompts and 167 refusals (templates that refuse a role order, parts, or are not chat
templates). The full strings stay outside the repository for the comparison.

**Implication:** the plain render has to stay as it is; what is added has to run beside it.


## Run 3 - 2026-12-23 11:32

(Read while Run 2 was being set up.)

**Question:** which mechanism follows the text through a template?

**Command:** reading minijinja 2.14 (its value, filter and operator hooks) and the 117 templates.

**Finding:** a string object of our own does not work: `==`, `in`, `[...]`, `~` and `is string` are not hookable, so a
template would take other branches. Placeholders for spelled tokens change what `split('</think>')` and `in` see.
Sentinels inside the text can be written by a tool result. What works is a second render. The plain one stays as it
was and gives the prompt. In the second every character of the conversation is moved to a private plane of Unicode, one
for one, and the operators that inspect text (rewritten to filters, since they cannot be hooked) see the originals. Moved
back it has to be the first prompt; the moved characters are then the conversation's. minijinja's AST positions are
wrong for binary operators, so the template is written out again from its AST rather than edited.

**Implication:** the prompt text cannot change. The origin is either proven or unknown, and unknown text that spells a
control token is refused.

## Run 4 - 2026-12-23 12:08

**Question:** does the second render follow every template, and do ordinary prompts keep their ids?

**Command:** `INFERENCE_TEST_PROMPT_TEMPLATES=<llama.cpp>/models/templates INFERENCE_TEST_PROMPT_TOKENIZERS=<files>
scripts/local_ci.sh --tests --filter='test(/prompt_sweep_tests/)'`

**Finding:** all rendered prompts are the ones of Run 2. 5 of 1237 have an unknown origin: IFM-K2-Horizon and Gemma 4 with
tools. Maps they build with keys from the conversation (`dict(...)`) no longer had them by name, and lists print the moved
characters escaped, as `{:?}` does. The id comparison stopped at `<unk>`: tokenizers write it
for characters they lack, and it was taken for a control token made of text.

**Implication:** maps built by a template find their keys by the original spelling. `<unk>` counts only where it is
spelled.

## Run 5 - 2026-12-23 12:27

**Question:** the same after both fixes, and with llama.cpp's vocabulary GGUFs added.

**Command:** as in Run 4.

**Finding:** no unknown origin in 1237 prompts, and the dump of all rendered prompts equals the one of the unchanged code.
131,620 encodings (56 tokenizer files, with and without the tokenizer's own special tokens) have the ids of `encode_fast`
on the joined prompt. Not compared: K3's template, which now asks for breaks, and the `history` conversation of the 93
templates that pass a `</think>` in an assistant message through, under the 10 tokenizers that have it as a token. That
one is text now, as intended. Five of llama.cpp's vocabulary files are not among the 56: the engine's GGUF converter
refuses them.

On the way IFM-K2-Horizon still had an unknown origin: its `v is sameas true` had been made an equality, under which 1 is
true. The first mismatch, printed, showed `True` for `1`.

**Implication:** ordinary prompts are as they were.

## Run 6 - 2026-12-23 12:33

**Question:** does K3's template with breaks give the ids of its encoder, and can text write a marker, in K3 and V4?

**Command:** `scripts/prompt_format_reference.py --kimi-k3 <files>` for the encoder's segments, then
`scripts/local_ci.sh --tests --filter='test(/prompt_text_tests/) | test(/^prompt_formats_tiny::/)'`

**Finding:** K3 gives its encoder's ids for names that start with punctuation or end in a space and for markers in
every text, with the published vocabulary and with a small one that merges across each boundary. In V4 every marker in every
text gives the ids of the harmless conversation with the marker's characters in place of the word. This replaces what
Runs 62 and 63 of `large_model_loading_investigation.md` recorded: a marker in user text came out as the control token.

My first expectation for V4 was wrong: detokenizing the prompt writes U+2581 inside its markers as a space.

**Implication:** `token_break` is enough for an encoder that tokenizes in segments.

## Run 7 - 2026-12-23 12:39

**Question:** what does it cost, and does every published tokenizer keep each of its added tokens out of the text?

**Command:** `prompt_text_tests` with the 56 tokenizer files; a conversation of 201 messages, 155,000 to 180,000 tokens
with most vocabularies, in the dev profile (opt-level 3), other tests running beside it.

**Finding:** both renders together take 9 to 20 ms. Encoding takes as long as `encode_fast` (240 to 700 ms). Looking for
spelled tokens adds 8 to 45 ms where the tokenizer has no slow normalizer, 135 ms at most (PaddleOCR-VL, 133 ms to encode).
So preparing takes 3 to 15% longer for the chat models and about twice as long for PaddleOCR-VL and ERNIE.

One BERT tokenizer's normalizer turns every character it does not know into `[UNK]`, the guard inside a spelled token
too, so such text reads back with an extra `[UNK]`. It still gives no control token.

**Implication:** under 1 us per token; prefill takes far longer.

## Run 8 - 2026-12-23 12:45

**Question:** do the new tests fail without the fix?

**Command:** the small-model tests with one part of `prompt_text.rs` broken at a time.

**Finding:** without the guard 12 of 18 fail: all of `prompt_text_tests` that spell a token, both end-to-end ones of K3 and
V4, and every spelled-placeholder case (LLaVA, DeepSeek V4 VL, Kimi K3 VL, Gemma 3, Qwen VL, PaddleOCR-VL). Without the
breaks only K3's comparison with its encoder fails; the tiny checkpoints merge nothing. Without encoding again when the
model itself makes a control token of text, only the small tokenizers fail (Unigram, whose vocabulary holds them).

## Run 9 - 2026-12-23 12:50

**Question:** the whole suite, and every added token of the published tokenizers spelled in each kind of message text.

**Command:** `scripts/local_ci.sh --lint --tests`; then `prompt_text_tests` and `prompt_sweep_tests` with the 57 tokenizer
files (K3's added), repeated until 13:03.

**Finding:** the suite passes (3894 tests). None of the 22,475 added tokens of the 55 tokenizers that have two control
tokens for the markup gives a control token from text. The first tries failed on the test's own expectations about reading
the text back: a vocabulary without `<` or `|` (speech models) and BERT's `[UNK]` normalizer cannot give it back, with
or without this change, and CLIP writes `</w>` after every piece.

**Implication:** done on the CPU; the CUDA suite is still to run.

## Run 10 - 2026-12-23 13:07

**Question:** which control tokens do people write into messages on purpose?

**Command:** a search of the docs, examples, prefixers and processors, and the added tokens of the docling checkpoints.

**Finding:** DeepSeek-OCR's documented prompts (`<|grounding|>`, `<|ref|>`, `<|/ref|>`) and the instructions of the docling
models (`<formula>`, `<code>`, `<otsl>`, `<chart>`, `<loc_...>`), which the first commit had turned to text. None of them
opens or ends a turn, so both models' processors list them as allowed. `/think` and `/no_think` are plain text. Granite
Switch's adapter tokens and Gemma 4's `<|think|>` cannot be told from an attack and are text.

**Implication:** a model whose prompts need such a token names it in its processor.

## Run 11 - 2026-12-25 03:44

**Question:** which prompts that are not chat messages let a user's text write control tokens, and what does the published
code do there?

**Command:** reading the prompt code of the decision, speech and image models and llama.cpp's `server-decision.cpp`; then a test
for each fix, run without it.

**Finding:**

| Prompt | Published code | Here before | Now |
|---|---|---|---|
| kev, d1-omni, h2o-lightning decisions | escape the spellings, each its own way | the same | unchanged |
| the other GGUF decision families | parse them as control tokens | the same | text |
| decision heads on encoders | remove the mask token only, so `[SEP]` ends a field | the same | text |
| Qwen3-TTS text, instructions, transcript | control tokens (inside a chat turn) | the same | text |
| HiDream-O1 caption | control tokens (inside a chat turn) | the same | text |
| Wan, FLUX | plain encoder input, no template | the same | unchanged |

HiDream's caption could also spell `<|image_pad|>`; the references come first, so it never took a reference's place.

The decision templates are rendered away from the tokenizer, so the guard goes into the request's strings and keys before the
template, and the tokenizer drops it. JSON that escapes non-ASCII characters lets the guard through.

**Implication:** a text that spells no control token has the ids it had. OmniVoice and OuteTTS put text between tags of
their own the same way, and Whisper's prompt is encoded whole; they are not changed here.

## Run 12 - 2026-12-25 04:48

**Question:** which other speech and OCR models encode a user's string whole inside a layout of their own?

**Command:** reading each model's prompt code; then a test for each fix, run with the guard taken out: all of them fail.

**Finding:**

| Prompt | A user's text could | Now |
|---|---|---|
| OmniVoice text | close the text block and open another | text; its sound tags still work |
| LFM2-Audio speech text | end the turn and write the answer's start | text |
| Whisper `prompt` | write `<\|endoftext\|>`, a language or a task | text |
| VibeVoice-ASR context | end the turn, or write the audio's own tokens | text |
| Chatterbox text | end the text (`[STOP]`) or name another language (`[de]`) | text; sounds (`[laughter]`) stay |
| OuteTTS text | nothing: words keep the letters a to z only | unchanged |
| Dia, Kokoro, Pocket TTS, Qwen3-ASR and the other recognizers | nothing, or tags that are the user's to write | unchanged |
| OCR models | nothing: their chat templates are guarded | unchanged |

Chatterbox's golden has a user's `[SPACE]` as the space token, as published, so that one stays a token: it only is a space.
Its control tokens are therefore chosen by name, not all of them guarded.

**Implication:** every existing golden keeps its ids.
