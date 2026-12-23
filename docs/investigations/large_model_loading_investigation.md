# Loading large models

What stops the models too big to run here from loading, each proven on a tiny model of the same architecture.

# MiniMax-M3 and the encoders' attention (#557)

## Run 1 - 2026-12-23 07:47

Question: `Sdpa::run_attention` with no mask and no flash params means causal on CUDA (`causal = seq_len > 1` in
`backends/flash.rs`) and bidirectional on the CPU. Which encoders in the model crates pass neither, and does it show?

Command: a script over every `run_attention` call in the model crates, then `encoder_attention_tiny` (each encoder on
random weights, head size 64 so the CUDA kernels take it, CPU against CUDA):
`scripts/local_ci.sh --cuda --filter='test(/^encoder_attention_tiny::/)'`

Finding: 12 encoders pass neither: the 7 reported besides M3's, and also `hunyuan_vl`, `mimo_v2` audio and vision, and
`step3p5` (Step 3.7). All 11 in the test were wrong on CUDA, by the largest difference over the largest value:

| encoder | before | with `FlashParams::empty(false)` |
| --- | --- | --- |
| internvl | 0.272 | 1.39e-4 |
| hunyuan_vl | 0.400 | 1.47e-4 |
| mimo_v2 vision | 0.431 | 2.02e-4 |
| mimo_v2 audio | 0.826 | 3.14e-7 |
| step3p5 | 0.447 | 1.85e-4 |
| phi4_vision | 0.476 | 1.84e-4 |
| dots ocr | 0.515 | 1.95e-4 |
| minicpm_v | 0.233 | 1.54e-4 |
| lfm2_bidirectional | 0.683 | 3.07e-4 |
| embedding_gemma2 | 0.956 | 4.55e-4 |
| lfm2_audio encoder | 1.60 | 8.21e-4 |

The Voxtral encoder is causal by design, and `minimax_m3.rs` passes neither only for a single query, so both stay.

Implication: M3's own test missed it because its head size (16) is none a flash kernel is built for, so CUDA fell back
to the eager path. An encoder test needs a head size of 64 or 80. This test compares our CPU path with
our CUDA path; only M3's tower is also compared with transformers here.

## Run 2 - 2026-12-23 07:52

Question: does the M3 tower agree with transformers at the published head size (80), on CPU and CUDA?

Command: `INFERENCE_UPDATE_TRANSFORMERS_GOLDENS=1` once for the golden, then
`scripts/local_ci.sh --cuda --filter='test(/^minimax_m3_vl_tiny::/)'`

Finding: largest difference of the tower's output, image 1.7e-7 (CPU) and 2.3e-5 (CUDA), video 1.9e-7 and 1.7e-5. With
the old `vision.rs` the image tower is off by 5.6e-2 on CUDA and the CPU still agrees.

## Run 3 - 2026-12-23 07:59

Question: which published preprocessor files does our parser refuse, and what happens then?

Command: a script reading `preprocessor_config.json` and `processor_config.json` of about 150 published repositories
against the fields' types; the M3 tests with the old parser.

Finding: M3 and MiniMax-VL-01 write `size` as a list, InternVL 2 to 3 and OpenAI's CLIP write `size` and `crop_size` as
one integer, Pixtral 12B writes `patch_size` as `{height, width}`. None of these parse, and the caller unwraps: M3's
load panicked at `pipeline/multimodal.rs:362`. A `processor_config.json` that did not parse was replaced by defaults with a warning.

M3's `[672, 672]` is not a bound: the published `smart_resize` works between 3136 and 451584 pixels and does not read
`size`. It also rounds half to even (Python's `round`), where ours rounded half up: 70x70 is 56x56, ours gave 84x84.

Implication: the parser takes all these forms, an unreadable file is an error that names it, and M3 keeps its own bounds.
