# Speech model repair: OmniVoice, Pocket TTS, Chatterbox, WavTokenizer with OuteTTS

The four were merged against synthetic tests alone. Question for each: does it speak from its published checkpoint, and
does it speak what the authors' code speaks?

## Run 1 - 2026-12-23 16:55

Question: what do the published checkpoints hold, and what does our code read?

Command: safetensors headers fetched by range (`k2-fsa/OmniVoice`, `kyutai/pocket-tts-without-voice-cloning`), the
authors' code at its current head, transformers 5.19's `HiggsAudioV2TokenizerModel`.

Finding (OmniVoice):

- `audio_embeddings.weight` and `audio_heads.weight` are one `[8200, 1024]` table each; ours asked for eight of each.
  Config keys are `num_audio_codebook` and `rope_parameters.rope_theta`; ours read others.
- Text was fed as raw bytes. The reference tokenizes with the Qwen2 tokenizer, the style tags apart from the text and
  every nonverbal tag alone.
- Guidance: reference `log_softmax(c + g (c - u))`, ours `u + g (c - u)`, one step of guidance weaker. Schedule: shifted
  linear time in the reference, a power law here. No penalty for the finer codebooks here. The unguided pass is the
  target frames alone; ours put a text id before them.
- The codec's weights are a second file in `audio_tokenizer/` that the loader never fetched, and ours had no HuBERT, no
  semantic encoder and no DAC encoder, so a clip could not be read either.
- The duration estimator's weights were invented.

Implication: nothing of the module but the Qwen3 shape is worth keeping. Rewrite over `DecoderStack`, with Dia's DAC
decoder generalized to transformers' names.

Finding (Pocket TTS): the repo with the voice cloning weights is gated and the token here has not accepted its terms.
The ungated one has the same model without the speaker encoder's projection, plus voices already encoded.

Implication: cloning from a clip can only be checked on a tiny checkpoint.

## Run 2 - 2026-12-23 18:01

Question: does the rewritten OmniVoice match its authors' code on a tiny checkpoint, part by part?

Command: `scripts/omnivoice_tiny_reference.py --package <checkout>`, then
`scripts/local_ci.sh --tests --cuda --filter='test(/^omnivoice_tiny::/)'`.

Finding:

- The first run was wrong by 0.2 of a log-probability. Layer by layer against a replica of the forward pass: the inputs to
  layer 0 were equal, what its attention gave was not. `DecoderStack`'s attention chose whether to swap heads and tokens
  back by whether there was a mask, not by whether there was more than one token, so a pass with no mask over many tokens
  scrambled the heads. Only `forward_bidirectional` makes such a pass: OmniVoice, and the masked diffusion models
  on the shared stack (Dream, LLaDA-MoE, RND1; LLaDA has its own attention). Their tiny tests only run a forward pass, and
  passed before and after.
- After it: log-probabilities within 5e-7 (CPU) and 6e-5 (CUDA) of the largest, the codec within 6e-7, speech within 7e-5.
- Codes: equal on the CPU but for the long text, 0.4% of whose codes differ. The reference's own margins, printed for every
  code it commits, explain it. In the first piece the one code that differs (codebook 3, frame 242) was chosen by 2.4e-6
  over the code ours took (634, 923). The other two pieces are read after the first, so their scores move too: they differ
  first where the reference's margins are smallest (736 over 699 by 5e-4, 815 over 574 by 1e-5, 736 over 482 by 4e-5), and
  a code committed early changes others in its frame. CUDA adds 830 over 881 by 2.5e-5 in the first text and 877 over 970
  by 9.5e-5 in the long one.
- Mistakes tried in the reference change 19% to 100% of the codes, ids or samples; the test allows 2%.

Implication: near ties, not a fault. On to the published weights.

## Run 3 - 2026-12-23 18:22

Question: does the published OmniVoice say what its authors' code says, and does its default sampling speak clearly?

Commands: `scripts/omnivoice_tiny_reference.py --package <checkout> --published <checkpoint> --clip <wav> <text>`;
`INFERENCE_TEST_OMNIVOICE=<checkpoint> scripts/local_ci.sh --tests --cuda --filter='test(/^speech_published::/)'`;
`inference serve` with `/v1/audio/speech`, transcribed back by `inference serve -m nvidia/parakeet-tdt-0.6b-v3`.

Finding, six utterances (short, numbers with a voice design, German, Chinese, 340 characters in three pieces, cloned), F32,
32 passes, the same noise:

- CPU: four of the five short ones have every code equal, the fifth 98%. Decoded from the reference's codes, the largest
  difference of a sample is 1e-3 of the largest (2e-3 for the long one). The clip's codes: 98.3% equal; the authors' code
  gives itself 98.5% between CPU and CUDA.
- CUDA: every code equal in one, 3% to 22% differ in the other short ones, up to 81% in the long one. Not a fault of the
  port: with its attention in f16, as our CUDA kernel's is, the authors' code differs from its own F32 run by the same parts
  (0, 21%, 27%, 0, 3%, and 32% to 79% in the long one). Each pass picks the codes the next one reads, so a rounding grows.
  The test holds one pass of the CUDA run to the CPU's instead of the codes.
- Default sampling, BF16 on CUDA: English, numbers, French, German, a cloned voice and 31 s of speech in three pieces all
  transcribe back word for word (numbers as words). "Hello there." with no language or voice was noise or silence for
  every seed; so it is in the authors' code (4 seeds, F32 and F16: never the words), while "Good morning." works in 6 of 8.
  With a voice design it is right for 3 of 3 seeds.
- Speed (dev profile): RTF 0.09 to 0.16 on an RTX 3090 (cloning 0.27, a short clip), 10.6 on a desktop CPU (30 cloning).

Implication: OmniVoice is listed. An utterance of only silence is an error, not an empty file.

## Run 4 - 2026-12-23 18:41

Question: does the attention fix of Run 2 leave every other model alone?

Command: `scripts/local_ci.sh --tests --cuda` over the speech, decoder, drafter and Gemma tests.

Finding: no. The fix swapped heads and tokens back for every pass of more than one token, and
`gemma3_tiny::gemma3_paged_prompt_past_the_window_matches_the_non_paged_one` failed on CUDA, each time by the same amount
(log-probabilities off by up to 0.013). The paged cache already gives its output tokens first when there is no mask, which
is what a later piece of a long prompt has, so that prompt was swapped twice.

Implication: the swap belongs to the pass with neither a mask nor a cache, the only one that lacked it. Moved there; the
old condition is back for all others.

Rerun after moving it: 964 tests pass on the CPU and 1011 in the CUDA suite (every decoder, drafter, paged-cache and speech
test), the Gemma one among them.
