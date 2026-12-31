---
title: GGUF compatibility
description: Model families, multimodal projectors, and storage formats supported for GGUF files.
---

This page is the compatibility reference for GGUF models. For commands and workflows, see
[Run GGUF models](/guides/models/run-gguf/).

## Text model families

The `GGUF architecture` column is the value stored in the file's `general.architecture` metadata.
Fine-tunes and model sizes within a family use the same entry.

| Model family | GGUF architecture |
|---|---|
| Llama, Mistral, Mixtral | `llama` |
| Mistral 3 text weights | `mistral3` |
| Gemma | `gemma` |
| Gemma 2 | `gemma2` |
| Gemma 3 text weights | `gemma3` |
| Phi-2 | `phi2` |
| Phi-3 and Phi-3.5 | `phi3` |
| Phi-3.5 MoE | `phimoe` |
| Qwen (Qwen 1) | `qwen` |
| Qwen2 and Qwen2.5 | `qwen2` |
| Qwen1.5-MoE and Qwen2-MoE | `qwen2moe` |
| Qwen3 | `qwen3` |
| Qwen3 MoE | `qwen3moe` |
| Qwen3-Next and Qwen3-Coder-Next | `qwen3next` |
| Qwen3.5 and Qwen3.6 dense | `qwen35` |
| Qwen3.5 and Qwen3.6 MoE | `qwen35moe` |
| Qwen3.8-Flash-Next | `qwen4exp` |
| StarCoder2 | `starcoder2` |
| DeepSeek-V2, DeepSeek-V3, DeepSeek-R1 (non-distill), GLM-4 MoE Lite | `deepseek2` |
| GLM-4 dense | `glm4` |
| GLM-4 MoE, Solar Open | `glm4moe` |
| SmolLM3 | `smollm3` |
| Granite dense | `granite` |
| Granite MoE | `granitemoe` |
| Granite hybrid | `granitehybrid` |
| Granite SWA (swash) dense and MoE | `granite_swa` |
| Nemotron-H dense and MoE | `nemotron_h`, `nemotron_h_moe` |
| Falcon-H1 | `falcon-h1` |
| Mamba-2 (Mamba-Codestral) | `mamba2` |
| Mamba and Falcon-Mamba | `mamba` |
| Jamba (Jamba 1.x, Jamba Reasoning, Jamba2) | `jamba` |
| RWKV-6 | `rwkv6` |
| RWKV-7 | `rwkv7` |
| ARWKV (RWKV-7 time-mixes in Qwen2) | `arwkv7` |
| QRWKV6 (RWKV-6 time-mixes in Qwen2) | `rwkv6qwen2` |
| Kimi-Linear (KDA and MLA hybrid MoE) | `kimi-linear` |
| OLMo 1 | `olmo` |
| OLMo 2 and Olmo 3 | `olmo2` |
| OLMoE | `olmoe` |
| ERNIE 4.5 dense | `ernie4_5` |
| ERNIE 4.5 MoE | `ernie4_5-moe` |
| GPT-OSS | `gpt-oss` |
| Hunyuan dense | `hunyuan-dense` |
| Hunyuan MoE | `hunyuan-moe` |
| Hy3 | `hy_v3` |
| Hy4 | `hy_v4` |
| Step-3.5-Flash | `step35` |
| LFM2 and LFM2.5 dense | `lfm2` |
| LFM2 and LFM2.5 MoE | `lfm2moe` |
| LFM3 | `lfm3` |
| Seed-OSS | `seed_oss` |
| EXAONE 3.0 and 3.5 | `exaone` |
| EXAONE 4.0 | `exaone4` |
| K-EXAONE | `exaone-moe` |
| GPT-2 and ruGPT-3 XL | `gpt2` |
| GPT-NeoX and Pythia | `gptneox` |
| Bloom | `bloom` |
| MPT and Replit Code | `mpt` |
| Refact | `refact` |
| Baichuan 1 and 2 | `baichuan` |
| Falcon 1 and 2 | `falcon` |
| StarCoder 1 | `starcoder` |
| CodeShell | `codeshell` |
| Orion | `orion` |
| openPangu Embedded | `pangu-embedded` |
| Domyn Edge | `domynedge` |
| Quark | `quark` |
| Limite | `limite` |
| Metis 1.6 | `metis16` |
| MiniCPM5 MoE | `minicpm5_moe` |
| XVERSE | `xverse` |
| StableLM 3B and StableLM 2 | `stablelm` |
| ChatGLM 2 and 3, and GLM-4 9B of 2024 | `chatglm` |
| Maincoder | `maincoder` |
| Grok 1 | `grok` |
| Flint | `flint` |
| Mellum 2 | `mellum` |
| Aion 1.0, Relic-Y2K | `aion` |
| MAI-Code-1.1-Flash | `maion-coder` |
| InternLM 2 and 2.5 | `internlm2` |
| InternLM 3 | `llama` |
| MiniCPM 1, 2 and 4 | `minicpm` |
| MiniCPM 3 | `minicpm3` |
| T5, FLAN-T5, mT5 and UMT5 | `t5` |

Some GGUF architectures cover more than one model family. Repository files and GGUF metadata are
used together to select the family. For a standalone file that cannot be identified unambiguously,
pass the original model with `--tok-model-id`.

GLM GGUFs configured for multimodal input are not supported as text-only models.

## Multimodal model families

Multimodal GGUF requires a compatible companion projector. Depending on the family, the loader may
also need the original configuration or processor assets. Repository loading selects supporting
files when the repository and GGUF metadata identify them unambiguously. The direct local
`-f /path/model.gguf` shorthand also selects an unambiguous projector stored beside the model.

| Model family | GGUF architecture |
|---|---|
| DeepSeek-OCR, DeepSeek-OCR-2 | `deepseek2-ocr` (projector `deepseekocr`, `deepseekocr2`) |
| dots.ocr | `qwen2` (projector `dots_ocr`) |
| Gemma 3 | `gemma3` |
| Gemma 3n | `gemma3n` |
| Gemma 4 dense and MoE | `gemma4` |
| Granite 4 Vision | `granite` (projector `granite4_vision`) |
| Granite Speech | `granite` (projector `granite_speech`) |
| HunyuanVL and HunyuanOCR | `hunyuan_vl` (projector `hunyuanvl`) |
| Idefics3 and SmolVLM | `llama` |
| InternVL 2.5, 3 and 3.5 | `internlm2`, `llama`, `qwen2`, `qwen3`, `qwen3moe` (projector `internvl`) |
| Mage-VL and Mage-VL-Cowork | `qwen3` (projector `magevl`) |
| MiniCPM-V 4.6 and 4.7, MiniCPM-OCR 1.0 | `qwen35`, `qwen35moe` (projectors `minicpmv4_6`, `minicpmv4_7`, `minicpm_ocr_1_0`) |
| Mistral 3 and Pixtral | `mistral3` |
| Llama 4 | `llama4` |
| Kimi-K3 | `kimi-k3` (projector `kimik3`) |
| LFM2-Audio and LFM2.5-Audio | `lfm2` (projector `lfm2a`; LFM2.5-Audio speaks with its `vocoder-*` and `tokenizer-*` files) |
| LFM2-VL and LFM2.5-VL | `lfm2` |
| LFM3-VL | `lfm3` (projector `lfm3vl`) |
| LFM3-Audio | `lfm3` (projectors `lfm3a` and `lfm3a_gen`) |
| LFM3-Omni | `lfm3` (projectors `lfm3vl`, `lfm3a` and `lfm3a_gen`) |
| Muse Glimmer | `muse-glimmer` |
| Nemotron 3.5 Bolt (Nemotron-H Omni) | `nemotron_h_moe` (projector `nemotron_omni`) |
| Nemotron 3.5 Super VL (Nemotron-H Omni) | `nemotron_h_moe` (projector `nemotron_omni`) |
| Nemotron 3 Nano Omni (Nemotron-H Omni) | `nemotron_h_moe` (the checkpoint's safetensors shard as projector) |
| Nemotron Nano 12B v2 VL (Nemotron-H Omni) | `nemotron_h` (projector `nemotron_v2_vl`, or the checkpoint's shard) |
| PaddleOCR-VL (1.5, 1.6) | `paddleocr` |
| Phi-4 Reasoning Vision | `phi3` (projector `phi4`) |
| Qwen2-VL and Qwen2.5-VL | `qwen2vl` |
| Qwen2.5-Omni | `qwen2vl` (projector `qwen2.5o`) |
| Qwen3-VL | `qwen3vl` |
| Qwen3-ASR | `qwen3vl` (projector `qwen3a`) |
| Qwen3-VL MoE | `qwen3vlmoe` |
| Qwen3-Omni | `qwen3vlmoe` (projector `qwen3vl_merger` with `qwen3a`) |
| Qwen3.5 and Qwen3.6 multimodal dense | `qwen35` |
| Qwen3.5 and Qwen3.6 multimodal MoE | `qwen35moe` |
| Step3-VL | `qwen3` (projector `step3vl`) |
| Step-3.7-Flash | `step35` (projector `step3vl`) |
| Audio Flamingo 3 and Music Flamingo | `qwen2` (projector `musicflamingo`) |
| GLM-ASR | `llama` (projector `glma`) |
| Fish Audio Realtime 1 mini | `qwen35moe` (projector `fish_rt_a`) |
| Fish Audio Drama 3 (text to speech) | `qwen35moe` (projector `drama3_gen`) |
| Higgs Audio v3 STT | `qwen3` (projector `higgs_audio`) |
| MERaLiON-2 | `gemma2` (projector `meralion`) |
| Qwen2-Audio | `qwen2` (projector `qwen2a`) |
| Ultravox | `llama` (projector `ultravox`) |
| Voxtral Mini and Small | `llama` (projector `voxtral`) |

Input modalities depend on the model. A listed family does not imply that every checkpoint accepts
image, audio, and video. Use the model card and [multimodal input guide](/guides/models/multimodal-input/)
for its supported request types.

Multimodal Qwen3.5 and Qwen3.6 accept image and video input, but not audio. Gemma 4 accepts
image/video and audio when the matching components are present in the model configuration and
projector files.

The audio GGUFs (Voxtral, Ultravox, Qwen2-Audio, Audio Flamingo 3, GLM-ASR, Fish Audio Realtime, Higgs Audio, MERaLiON-2) load with no base repository: the config comes
from the text and projector GGUFs' metadata. For Voxtral and GLM-ASR the loader's chat template replaces the one the
published GGUFs embed (another Mistral model's; GLM-ASR's original, which writes no audio markers). llama.cpp converts
GLM-ASR's original checkpoint, so its GGUFs load onto transformers' layout, as the safetensors loader reads it.
MERaLiON-2's official GGUFs come from the repo's patched llama.cpp (`meralion` projector). A GGUF's end-of-turn and
end-of-message tokens end a generation as its EOS does.

NVIDIA's Nemotron 3.5 Bolt GGUF and its `mmproj` load with no base repository: the config comes from the two files'
metadata, and the projector holds the checkpoint's C-RADIO tower and projector unchanged. Images and video are
supported (a video's tokens pruned with EVS at the released checkpoints' rate, 0.7). Nemotron 3.5 Super VL's GGUF and
mmproj (`ggml-org/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF`) load the same way, its tower's final LayerNorm from
the projector's `v.post_ln`. On a 24 GB GPU the text GGUF and the tower
together do not fit: map a few blocks to the CPU (`-n "0:43"`), as Bolt's IQ2_XXS experts cannot stay in host memory
on their own.

Nemotron 3 Nano Omni takes images and audio, but no published projector carries its sound encoder, and the published
`nemotron_v2_vl` projectors keep its position table cut to one 512-pixel image. Its towers load from NVIDIA's own
checkpoint instead: the first safetensors shard of `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` (4 GB) holds
the whole C-RADIO tower, the Parakeet sound encoder and both projectors. Pass it as the projector beside a text GGUF,
with that repository (or a directory with its `config.json`, tokenizer and processor files) as `--tok-model-id`:

```bash
inference serve --format gguf -m lmstudio-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF \
  -f Nemotron-3-Nano-Omni-30B-A3B-Reasoning-Q4_K_M.gguf \
  --mmproj /path/to/model-00001-of-00017.safetensors \
  --tok-model-id nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16
```

Images run at the checkpoint's dynamic resolution, as with Bolt; each clip takes one token per encoder frame (one per
80 ms). Video is not yet supported.

`inference quantize mmproj` writes the same towers as one llama.cpp-style projector, so the pair then loads with no
base repository and runs in llama.cpp too: C-RADIO with its full position table under Bolt's `nemotron_omni` projector
type, the sound encoder as llama.cpp's `parakeet`, and the checkpoint's chat template (the published text GGUF's has no
media parts). It reads a checkpoint directory with only the shards that hold the towers present:

```bash
inference quantize mmproj -m /path/to/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 -o mmproj-nano-omni.gguf
inference serve --format gguf -m lmstudio-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-GGUF \
  -f Nemotron-3-Nano-Omni-30B-A3B-Reasoning-Q4_K_M.gguf --mmproj mmproj-nano-omni.gguf
```

Nemotron Nano 12B v2 VL loads the same way from a dense `nemotron_h` text GGUF: its first safetensors shard
(`nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16`, 3.8 GB) holds the C-RADIO tower and `mlp1`. Images are cut into InternVL's
tiles (up to 12 of 512 pixels on the closest aspect ratio, and a thumbnail), as the checkpoint's processor does. A
`nemotron_v2_vl` projector loads too, the published ones included, and its images are tiled the same way (llama.cpp
runs that projector as one fixed 512-pixel image). `inference quantize mmproj` writes Nano VL's as `nemotron_v2_vl` with
the checkpoint's CLIP normalization (the published files carry ImageNet's), its position table resized for a 512-pixel
tile as RADIO resizes it, and its tile count.

Matrices keep the checkpoint's float type unless `--matrix-type` names another (`f16`, `q8_0`, ...); norms, biases,
convolutions and embeddings stay f32, as llama.cpp's converter keeps them.

`inference quantize mmproj` writes the projectors of these families from their Hugging Face checkpoints, and NemoChonk's
from Mistral's:

- images: DeepSeek V4 Vision, DeepSeek-OCR and OCR 2, EXAONE 4.5, Gemma 3, 3n and 4, GLM-4V, GLM-4.5V and GLM-OCR, GLM-5V,
  GLM-5.x-Flash, Granite 4 Vision, Idefics3 and SmolVLM, Inkling 2, InternVL in transformers' layout (`-HF`), Kimi-VL,
  Kimi K2.5 and K3, LFM2-VL, LFM3-VL and LFM3-Omni, Ling 3.0 VL, Llama 4, MiniMax M3, Mistral 3 and Pixtral, Muse Glimmer, Nemotron-H Omni and
  Nano VL, PaddleOCR-VL, Qwen2-VL to Qwen4
- audio: Audio Flamingo 3, Fish Audio Realtime, GLM-ASR, Granite Speech, Higgs Audio v3 STT, LFM3-Audio and LFM3-Omni, MERaLiON-2, Qwen2-Audio,
  Qwen2.5 and Qwen3 Omni, Qwen3-ASR, Ultravox, Voxtral

`inference quantize gguf --checkpoint` writes the text model as llama.cpp's converter does. FP8 weights become floats
(BF16 by default). A checkpoint in Mistral's own format (`params.json`, `consolidated*.safetensors`, `tekken.json`, and
no `config.json`) converts too if it is NemoChonk's: its MTP layer is included and its MXFP4 experts stay as they are.
Other models need their Hugging Face files. The converter refuses LLaVA 1.5 and LLaVA-NeXT, CogVLM2, Sarvam's MLA model
and Ultravox's text half (use the text model's own GGUF).

Text GGUFs of Gemma 4, Llama 4 and Muse Glimmer also load without their projector, as text models; their configuration
comes from the base model (`--tok-model-id`).

For images, Muse Glimmer GGUFs require a companion `muse-glimmer` projector. Current published GGUF
repositories also require `--tok-model-id meta-models/Muse-Glimmer-30B` because they do not carry
enough base-model configuration metadata for standalone loading. Image input is supported. Video
input is rejected because the llama.cpp conversion irreversibly sums each pair of temporal patch
weights in the projector.

The `gemma3n`, `gemma4`, `llama4`, `qwen2vl`, `qwen3vl`, and `qwen3vlmoe` architectures always need a
projector. Architectures that appear in both tables above, including `gemma3`, `llama`, `mistral3`,
`lfm2`, `lfm3`, `qwen35`, and `qwen35moe`, load as text models when no projector is supplied.

## Storage formats

inference.rs accepts GGUF files using the following storage types. A file can mix types, as common
`_K_M` and `_K_S` artifacts do.

| Category | Supported storage types |
|---|---|
| Floating point | `F32`, `F16`, `BF16` |
| Legacy block quants | `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1` |
| K-quants | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` |
| IQ quants | `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` |
| ik_llama.cpp trellis quants | `IQ1_KT`, `IQ2_KT`, `IQ3_KT`, `IQ4_KT` |
| AgentionAI trellis quants | `TQ2_T`, `TQK6`, `TQK7`, `TQP5`, `TQP6`, `TQP7` (128 values as a bit stream under one F16 scale, in files with an `agention.trellis.state_bits` key of 15, as the Gyro files) |
| ik_llama.cpp IQK quants | `IQ2_K`, `IQ3_K`, `IQ4_K`, `IQ5_K`, `IQ6_K`, `IQ2_KS`, `IQ3_KS`, `IQ4_KS`, `IQ5_KS`, `IQ4_KSS`, `IQ2_KL` |
| FP4 | `NVFP4` (64-value blocks of E2M1 with a UE4M3 scale per 16, and the tensor-wide F32 `.scale` llama.cpp pairs with it), `NVFP4_KS` (ik_llama.cpp's, with an F32 scale a row), `MXFP4` (32-value blocks of E2M1 with an E8M0 scale; any architecture's tensors, as llama.cpp's `MXFP4_MOE` files store experts) |
| FP8 | `F8_E4M3` (one E4M3 byte per weight, times the F32 `.scale` stored beside each weight: one per tensor, per output row, per expert, or per output row of each expert), and ik_llama.cpp's `F8_E4M3_KS` and `F8_E4M3_B128`, which keep an F32 scale before each row or each 128 values |
| Symmetric low-bit | `Q1_0` (128 signs under one F16 scale, as 1-bit Bonsai files), `Q2_0` (64 values of -1 to 2 times one F16 scale) |
| Ternary | `TQ1_0`, `TQ2_0` (256 values of -1, 0 or 1 under one F16 scale, as BitNet b1.58 and Maple files), `PTQ1_0`, `PQ2_0` (the same packings with a scale for every 128 values, as Prism's Ternary-Bonsai files; `PQ2_0` is read as `Q2_0`), and the BitNet b1.58 types `I2_S` (Microsoft's `bitnet.cpp`), `IQ1_BN` and `IQ2_BN` (ik_llama.cpp), read as `Q2_0` too, their F32 scale kept |
| GPT-OSS | The GPT-OSS MXFP4 representation |

The AgentionAI trellis types run on CUDA through the same matvec, tiled and expert kernels as the other types; on the CPU
their rows are decoded for each matmul, which is slow, and Vulkan and Metal dequantize them while loading.
The IQ, `IQ*_KT` and IQK types run on CUDA, Vulkan and Metal; on the CPU they are dequantized for each matmul. On CUDA, MoE
expert stacks of these types run through the expert-indexed matvec kernels. Experts kept in host memory by
[expert offload](/guides/perf/moe-expert-offload/) run on the CPU kernels for IQ3_S, IQ4_XS, IQ4_KSS and IQ4_NL (and
Q2_K-Q6_K, Q8_0). `NVFP4` and `MXFP4` run on CUDA (any GPU with dp4a, through the same matvec and tiled kernels as
the legacy block quants), Vulkan and Metal, and are dequantized on the CPU. `F8_E4M3` matrices run through the
FP8 kernels that safetensors FP8 checkpoints use on CUDA and Vulkan, and so do expert stacks on CUDA with BF16 or F16
activations; everywhere else they are dequantized while loading. Activations stay unquantized, so an `.input_scale` is
not read. `Q1_0` and `Q2_0`
run on CUDA, Vulkan and Metal and on the CPU kernels (offloaded experts included), and so do `TQ1_0`, `TQ2_0`
and `PTQ1_0`. The Ternary-Bonsai 2 and 2.5 files store Hadamard-rotated weights
(`prism.hadamard.*` metadata): their layers rotate the activations to match, on every backend, and tensor parallelism
cannot split such a weight by its columns. Expert stacks rotated this way (the Gyro files') rotate the experts' inputs. The first Ternary-Bonsai `*-Q2_0.gguf` files hold `PQ2_0` blocks under the type
id of `Q2_0`; the tensors' offsets show it, and they are read as `PQ2_0`. Tensor parallelism cannot split the rows of the `IQ*_KT` and `IQ*_KS` / `_KSS` / `_KL` types, since each of their rows keeps one
scale. llama-quantize's IQ mixes (`IQ2_M`, `IQ3_XS`, `IQ3_M`) and ik_llama.cpp's default mixes use only the types above.
ik_llama.cpp's CPU-repacked `_R4` / `_R8` layouts of the types above are unpacked while loading, except `IQ1_S_R4` and
`IQ1_M_R4`, and so are `BF16_R16`, `IQ4_KS_R16` and `IQ5_KS_R16`. `IQ4_KS_R16` takes rows of any whole number of 32-value
blocks; those `IQ4_KS`, with blocks of 256, cannot hold are read as `Q8_0`. `Q6_0` (and `Q6_0_R4`) is read as `Q8_0` too.
Files with other storage types are refused with the type's name: `IQ3_KS_R16`, `IQ4_NT` and
`IQ3_NT`. Big-endian GGUF files are not supported.

A Qwen4 file published without its n-gram table (`per_layer_token_embd.weight`, the `*-noPLE.gguf` files) loads with the
table's own file listed after it: `-f "model.gguf;table.gguf"`.

## Feature compatibility

| Capability | GGUF support |
|---|---|
| Local exact-file loading | Yes, with `-f` |
| Hugging Face exact-file loading | Yes, with `-m` and `-f` |
| Automatic artifact selection | Yes, with `-m` and `--quant` |
| Tokenizer and chat-template discovery | From embedded GGUF metadata or supplied model assets |
| Multimodal projector discovery | From an unambiguous GGUF repository, or an adjacent projector with the direct local `-f` shorthand |
| Serving, tool calling, and agents | Same runtime paths as other loads; checkpoint and chat-template support still apply |
| Dynamic LoRA | Language-model adapters; the architectures below are rejected |
| Multimodal LoRA | Language-model adapters only; projector, vision, and audio adapters are not supported |
| ISQ requantization | Yes, for compatible weights selected with `-f` |
| Offline loading | Yes, when every required file is local or cached |

Text GGUF models whose converter reordered Q/K rows into adjacent rotary pairs (`llama`,
`mistral3`, `smollm3`, `granite`, `granitemoe`, `granitehybrid`) accept dynamic LoRA: adapter rows
are mapped onto that order when the adapter loads. Dynamic LoRA is rejected for `deepseek2` and
`glm4`, which rotate only part of each head, and for multimodal models routed through
adjacent-RoPE architectures, including Idefics3, Mistral 3/Pixtral, Llama 4, and Muse Glimmer.
Base-model loading is unaffected.

Beyond the text and multimodal families above, GGUF also loads:

- Encoder embedders and rerankers as llama.cpp's converter writes them (`bert`, `nomic-bert`, `jina-bert-v3`, `eurobert`, `gemma-embedding2` and others); see [embeddings](/guides/models/use-embeddings/#gguf-embedders).
- Speech: Parakeet ASR GGUFs (NVIDIA's own, or written by `inference quantize asr`), Qwen3-ASR from a `qwen3vl` text GGUF with its `qwen3a` projector, Cohere Transcribe 2.0 (transcribe.cpp's `cohere_v2` file, or llama.cpp's `cohere_asr_v2` text GGUF with its projector), Silero VAD, llama.cpp's pairs (a text GGUF with its projector) of Kokoro, Chatterbox (multilingual), Chatterbox Turbo and Hibiki, audio.cpp's Kokoro GGUF, and audio.cpp's checkpoint GGUFs (architecture `audiocpp`) for VibeVoice-ASR (offline and streaming), Parakeet, Nemotron-3.5 streaming ASR, Cohere Transcribe, Qwen3-ASR, Qwen3-ForcedAligner, Voxtral Realtime, Kokoro, Qwen3-TTS, Chatterbox (and Turbo) and Nemotron-3 Diarization; see [speech models](/guides/models/use-speech-models/). Whisper does not load from GGUF.
- Image generation: FLUX transformers (with a T5 encoder GGUF) and HiDream-O1 in ComfyUI-GGUF's layout; see [image generation](/guides/models/use-image-generation/).
- World generation: WorldStereo-2 and the umT5 text encoder; see [3D worlds](/guides/models/generate-3d-worlds/).
- Decision models, from llama.cpp's GGUFs of them; see [decision models](/guides/models/use-decision-models/).
- PP-DocLayoutV3 and PP-DocLayoutV4 layout detection (written by the `pp_doclayout_v3_gguf` example of `inference-layout` from either's HF directory; f16 keeps the detections, q8_0 moves boxes a few pixels).
