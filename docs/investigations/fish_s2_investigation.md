# Fish Audio S2 Pro, text to speech with voice cloning

`fishaudio/s2-pro` (revision 1de9996b). Reference: llama.cpp at 6e5718293 (MIT), which speaks it from a GGUF pair of its
own. Fish Audio's Python code is under their research license and was not opened: what is here comes from llama.cpp, the
config, the tensor names and the model card. Runs on an i7-10700K (AVX2) and an RTX 3090.

## Run 1 - 2026-12-30 08:22

Question: what is the model, what do we have already, and what do its files hold?

```
license   weights: Fish Audio Research License, research and non-commercial use; products show "Built with Fish Audio"
files     two safetensors shards (bf16, 9.1 GB), codec.pth 1.87 GB (f32), tokenizer.json 12 MB, config.json
speaks    44.1 kHz mono, frames of 2048 samples (21.5 Hz) of 10 codes: one of 4096, nine of 1024
```

| part | what it is | here already |
|---|---|---|
| `text_model` | Qwen3 of 36 layers by 2560, says the first code | `DecoderStack` with one q/k/v matrix and adjacent RoPE |
| `audio_decoder` | 4 layers of the same width, says the other nine, greedily, from the first model's hidden state | the same |
| `quantizer.post_module`, `pre_module` | 8 causal layers each, window 128 | Mimi's transformer, once it takes RMS norms and gated MLPs |
| `quantizer.upsample`, `downsample` | strided convolution and a ConvNeXt block, twice | Qwen3-TTS's block |
| `decoder` | causal Descript decoder, strides 8 8 4 2 | VoxCPM2's residual units, Snake |
| `encoder` | its mirror, with 4 layers of window 512 after the last block | the same |

- `codec.pth` is not wrapped in a `state_dict`. Beside its weights it holds a causal mask of 16384 x 16384 flags for each
  transformer (most of the 578 MB under `encoder.block`) and rotary tables rounded to bf16. We skip both and compute the
  rotations in f32, as llama.cpp does.
- The published names load as they are: our decoder already splits fused q/k/v matrices and rotates adjacent pairs.
- llama.cpp's converter permutes q and k for its half-split rotation, folds the weight norms, folds each codebook's
  output projection into a table, and stores the encoder's kernels tap by tap. The GGUF loader undoes the last two.
- `<|speaker:0|>` is ordinary text to the tokenizer, so a request may name speakers itself.

## Run 2 - 2026-12-30 08:30

Question: can llama.cpp give goldens for a tiny checkpoint?

`python3 scripts/fish_s2_reference.py ~/Programming/llama.cpp ~/Programming/llama.cpp/build_cuda --published <checkpoint>`

It converts and speaks at the first attempt. The tiny codec has the published file's names, all of them and no others.
Three things had to be shaped:

- random logits never repeat a code, so neither the repetition penalty nor the bolder draw after a repeat would be
  tested. Thirteen rows of the embedding are three times longer, the end's among them: the draws fall on a few codes, and
  the third text ends by itself after 23 of 90 frames;
- the last tanh saturated (peaks of 1.0), which hides errors. The last kernel's norm is a tenth of the others';
- the converter forces the encoder's transformers to F16, whose products llama.cpp rounds; the script keeps them F32. The
  decoder's kernels must stay F16 (`ggml_conv_1d`), so samples can only agree to about 1e-3.
