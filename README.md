<a name="top"></a>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
    <img src="docs/assets/logo-light.png" alt="inference.rs" width="360">
  </picture>
</p>

<p align="center"><b>One Rust engine for text, vision, speech, images, video and 3D.</b><br>
Serve it over OpenAI- and Anthropic-compatible HTTP, or embed it from Rust, Python, C# or C.</p>

<p align="center">
  <a href="https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/quickstart.mdx"><b>Quickstart</b></a> |
  <a href="https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/index.mdx"><b>Documentation</b></a> |
  <a href="https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/supported-models.md"><b>Supported models</b></a> |
  <a href="https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/http-api.md"><b>HTTP API</b></a> |
  <a href="https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/python/getting-started.mdx"><b>Python</b></a> |
  <a href="https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/rust/getting-started.mdx"><b>Rust</b></a> |
  <a href="bindings/csharp/README.md"><b>C#</b></a>
</p>

<p align="center">
  <a href="https://github.com/christopherthompson81/inference.rs/stargazers">
    <img src="https://img.shields.io/github/stars/christopherthompson81/inference.rs?style=social&label=Star" alt="GitHub stars">
  </a>
</p>

---

inference.rs loads a model from a Hugging Face repo, a local directory or a GGUF file. It works out the architecture,
weight format and chat template itself, and runs on CUDA, Metal, Vulkan or the CPU. The same engine sits behind the
`inference` CLI, the HTTP server, the built-in web UI, the Rust SDK and a C ABI. The Python and C# packages are
bindings over that ABI, so every surface does the same things.

## What it runs

| | |
|---|---|
| **Text** | Llama, Qwen 1-3.8, Qwen3-Next, Qwen3.8-Flash-Next and Qwen4, Gemma 1-4, Mistral, Mistral Large 4 and NemoChonk, Phi, DeepSeek V2/V3/R1/V3.2/V4/V4.1, GLM-4 and GLM-5/5.3-Flash/5.4, GPT-OSS, Inkling 2 (Inkling-2-Mini, the varloop research checkpoint, and Fermion Research's Neutrino-2, from thinkingmachines' NVFP4 checkpoint, a GGUF, or a packed Neutrino-2 GGUF), ERNIE 4.5, EXAONE 3/3.5/4 and K-EXAONE, Command R/A/A Plus, MiniMax M1/M2/M3, Seed-OSS, Ling 2.0/3.0, MiMo-V2/V2.5, Step-3.5-Flash, Kimi-Linear and Kimi-K3, Raon-1, Ripple, ZAYA1, K2 Horizon, BitNet b1.58, GPT-2, GPT-NeoX and Pythia, Bloom, MPT, Refact, Baichuan 1 and 2, Falcon 1 and 2, StarCoder 1 and 2, CodeShell, Orion, XVERSE, StableLM 2, ChatGLM 3, Maincoder, Grok 1, IQuest-Coder, KORMo, openPangu Embedded, Solar Open, Domyn Edge, Quark, Limite, Metis 1.6, MiniCPM5 MoE, Flint, Mellum 2, Aion 1.0, Relic-Y2K, OLMo 1-3 and OLMoE, Granite 3/4/4.1, Nemotron-H (Nemotron 3 Nano), Falcon-H1, Jamba 1/2, Mamba, Falcon-Mamba, Mamba-2 (Mamba-Codestral), RWKV-6, RWKV-7, ARWKV and QRWKV6, HunYuan and Hy3/Hy4, PLaMo 1-3, LFM2/2.5/3, T5/FLAN-T5/UMT5 and more, dense and MoE; block- and masked-diffusion text with DiffusionGemma, LLaDA, LLaDA-MoE, Dream and RND1 |
| **Vision and video** | Qwen-VL 2-3.6, Qwen2.5/3-Omni, Qwen3.8-Flash-Next and Qwen4, Inkling 2, Gemma 3/3n/4, DeepSeek-V4/V4.1 Vision, GLM-4.5V/4.6V/5V and GLM-OCR, Kimi-VL/K2.5/K3, EXAONE 4.5, Granite 4 Vision, Llama 3.2 Vision and Llama 4, Mistral Small 3/4 and NemoChonk, Muse Glimmer and Muse Spark, LFM2/2.5/3-VL, InternVL 2.5/3/3.5, LLaVA, Idefics 2/3, SmolVLM, Phi-4-multimodal, MiniCPM-o, MiniCPM-V 4.6/4.7 and MiniCPM-OCR, Mage-VL, Command A Vision, Step3-VL, MiMo-V2.5/V2.6, MiniMax-M3, HunyuanVL and HunyuanOCR, LightOnOCR 1/3, PaddleOCR-VL 1.5/1.6/1.8, DeepSeek-OCR 1/2 and Unlimited-OCR, Nemotron 3.5 Bolt and Super VL, Nemotron 3 Nano Omni (images and video through C-RADIO, from NVIDIA's checkpoint or a GGUF and mmproj) |
| **Speech recognition** | OpenAI Whisper (tiny to large-v3-turbo) with word timestamps and translation to English; Cohere Transcribe 1 and 2 (14 languages; 2 with word timestamps, from safetensors or GGUF); AI4Bharat IndicConformer (22 Indian languages, from its `.nemo`); VibeVoice-ASR (timed, speaker-attributed segments in one pass, and its streaming checkpoints live with speaker turns; safetensors or audio.cpp GGUF); NVIDIA Parakeet (CTC, RNN-T, TDT) and Nemotron streaming ASR, from transformers, `.nemo` or GGUF, with word timestamps and beam search; Nemotron 3.5 Transcribe (30B-A4B), with word timestamps from its CTC head and its own speaker attribution, from NVIDIA's checkpoint or a GGUF pair that fits one 24 GB GPU; Qwen3-ASR (word times from Qwen3-ForcedAligner), GLM-ASR, Higgs Audio v3 STT, Granite Speech and Granite Speech Plus, Voxtral and Voxtral Realtime; Hibiki (French speech to English text and speech, GGUF); TelegramMessenger TinyASR (Zipformer2 and Zapformer TDT checkpoints, 75 languages, streaming, `.tzf.gz` or safetensors, with optional TinyPar paragraph segmentation); audio.cpp's GGUFs of these families load as their checkpoints |
| **Audio understanding** | Qwen2-Audio, Qwen2.5-Omni and Qwen3-Omni, Audio Flamingo 3 and Music Flamingo, MERaLiON-2, Ultravox, LFM2-Audio, LFM3-Audio and LFM3-Omni, Voxtral and Fish Audio Realtime 1 mini: questions about speech, sound and music through chat |
| **Speaker, language and voice activity** | Nemotron-3 Diarization and Streaming Sortformer v2 (who speaks when), VoxLingua107 and TinyLID (78-language spoken language identification), Silero VAD |
| **Speech synthesis** | Kokoro (9 languages), Qwen3-TTS (preset, described and cloned voices, 10 languages; safetensors and GGUF, including audio.cpp's for both), Fish Audio S2 Pro (voice cloning), Fish Audio Drama 3 (multi-speaker synthesis), Pocket TTS, Phonon, OmniVoice, OuteTTS, VoxCPM2, ZONOS3-Mini, Chatterbox (GGUF), Hibiki, LFM2/2.5/3-Audio and LFM3-Omni, and Dia |
| **Music** | Whole songs with vocals from a style and lyrics: YuE2, 48 kHz stereo (weights CC BY-NC 4.0; individuals may sell their songs), and MiniMax-Music3, 44.1 kHz stereo (its own license, with terms for products) |
| **Image generation** | FLUX.1, HiDream-O1-Image, and Ideogram 4.6 (text to image, editing and subject references; Diffusers BF16, ComfyUI BF16/INT8-convrot, or GGUF) |
| **Video generation** | Lightricks LTX-2.5 synchronized audio-video generation (distilled 2-stage text-to-video and image-to-video with x2 spatial latent upsampler, Conv Video VAE, Audio VAE and stereo BigVGAN vocoder; BF16, INT8-convrot and ISQ, via `inference generate-video` or `/v1/jobs`) |
| **Embeddings and documents** | EmbeddingGemma and EmbeddingGemma 2, Qwen3 Embedding, Jina Embeddings v5, BERT-family, ModernBERT, NeoBERT, EuroBERT, Nomic, Sentence-T5 and LFM2.5 encoders (with Matryoshka dimension selection); cross-encoder rerankers; PP-DocLayoutV3, PP-DocLayoutV4 and DocLayout-YOLO document layout detection |
| **Decisions** | Laya, Julia-1, d1-omni, d1-2B, Clef / Clef 2 / Clef Omni, Nemotron 3.5 Decision and MiniCPM-OCR-Jev: typed questions about text or images (choose, score, true or false), answered in one forward pass with probabilities over the options |
| **3D** | WorldMirror 2.0 reconstruction (cameras, depth, normals, points and 3D Gaussian splats from photos or a video); HY-World 2.0 world generation from one panorama with WorldStereo-2; 3D models from one image: TRELLIS.2 textured meshes (GLB with baked base color and metallic-roughness textures, or per-vertex colors; a 1024 cascade in about 40 s on one RTX 3090), TRELLIS.2's texturing of a mesh you supply from an image, Hi3D's refinement of a coarse mesh under an image (up to 1536^3, on one 24 GB GPU), LATO.2 low-poly meshes with artist-like topology, Idol 3D Gaussian splats with the input's camera, and JoVox 64^3 voxel structures meshed by TRELLIS.2's second stage, backgrounds removed with BiRefNet |

The **[supported models reference](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/supported-models.md)** lists every architecture
with a copy-paste command. It is generated from the engine's loader registry.

## Quick start

**Install** a prebuilt binary (Metal on Apple Silicon, CUDA or CPU on Linux, CPU on Windows):

```bash
curl -fsSL https://raw.githubusercontent.com/christopherthompson81/inference.rs/master/install.sh | sh
```

```powershell
irm https://raw.githubusercontent.com/christopherthompson81/inference.rs/master/install.ps1 | iex
```

The installer falls back to a source build when no binary matches. Standard acceleration needs neither Rust nor the
CUDA toolkit: the CUDA kernels ship as one library per GPU architecture, and any that are missing download on first
use (`inference kernels` fetches them ahead of time for offline machines). [Manual installation and other platforms](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/quickstart.mdx).

**Chat**, interactively or with one prompt:

```bash
inference run -m Qwen/Qwen3-4B
inference run -m google/gemma-4-E4B-it --image photo.jpg -i "Describe this image"
inference run -m unsloth/Qwen3.5-4B-GGUF --quant 4          # a published 4-bit GGUF
inference run --agent -m Qwen/Qwen3-4B                      # with web search, Python and a shell
```

**Code** with a local model, in the terminal or through an existing coding agent:

```bash
inference agent -m Qwen/Qwen3-4B                            # read, write, edit, bash, grep and glob in this directory
inference launch claude                                     # Claude Code (or opencode, codex) against localhost:1234
```

**Serve** a model, then use any OpenAI or Anthropic client against `http://localhost:1234/v1`:

```bash
inference serve -m google/gemma-4-E4B-it
```

The [web UI](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/serve/with-web-ui.md)
at `http://localhost:1234/ui` has a tab per job: chat, a coding agent, speech to text, text to speech, images,
document OCR and 3D (objects and voxels from an image, a mesh textured from an image, worlds from a panorama, scenes from photos, each opened in a viewer), each with its own model. Started with no `-m`, the server loads nothing until you pick models in the UI's
model manager, which also downloads from the Hugging Face Hub.

The same command serves the other model kinds through their OpenAI-style endpoints:

```bash
# speech recognition
inference serve -m nvidia/parakeet-tdt-0.6b-v3
curl localhost:1234/v1/audio/transcriptions -F file=@meeting.wav -F response_format=verbose_json

# text to speech
inference serve -m hexgrad/Kokoro-82M
curl localhost:1234/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model": "default", "input": "Hello world.", "voice": "af_heart"}' --output hello.wav

# image generation
inference serve -m black-forest-labs/FLUX.1-schnell
curl localhost:1234/v1/images/generations -H "Content-Type: application/json" \
  -d '{"prompt": "a lighthouse at dusk", "width": 1024, "height": 1024, "response_format": "b64_json"}'
```

Video and 3D run from the CLI, or as server jobs:

```bash
# synchronized audio-video generation with Lightricks LTX-2.5 (weights fetched from Hugging Face)
inference generate-video --prompt "A lighthouse beam sweeps across stormy waves at dusk, ocean surf crashing" --int8 --out lighthouse/

# photos or a video to cameras, depth, a point cloud and 3D Gaussian splats
inference reconstruct --model HY-WorldMirror-2.0 --input walk.mp4 --fps 1 --max-frames 32 --out recon/

# one object's photo to a textured 3D model (weights fetched from Hugging Face)
inference image-to-3d --image chair.jpg --out chair/

# or its 64^3 voxel structure, meshed
inference voxels --image chair.jpg --out chair-voxels/

# or paint a mesh you already have from the photo
inference texture-mesh --mesh chair.glb --image chair.jpg --out chair-painted/
```

[3D reconstruction](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/use-3d-reconstruction.mdx) and
[3D worlds from a panorama](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/generate-3d-worlds.mdx) and
[3D models from an image](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/image-to-3d.mdx) list the weights each needs.

## Web UI demo

**Chat:** Qwen3.8-27B answers a question, then describes an attached picture.

https://github.com/user-attachments/assets/c547167d-19e3-48ff-8160-aa0c8fe52d8d

**Audio in chat:** Qwen3-ASR hears a recording attached to the message.

https://github.com/user-attachments/assets/08e86e7e-5715-4478-a297-a8ee1c78cde2

**Speech to text:** Whisper and Nemotron-3 Diarization transcribe a two-speaker clip, and playback follows the words.

https://github.com/user-attachments/assets/f1752118-8061-44e8-9d33-0511283f5d9e

**Text to speech:** Kokoro reads markdown, highlighting each word as it plays.

https://github.com/user-attachments/assets/8ae4b318-f7ad-4fa4-b2ad-4f9ce83ba693

**Images:** HiDream-O1 draws a scene from a prompt (the generation sped up 4x).

https://github.com/user-attachments/assets/fe9413c7-2896-4a7c-b5e9-bbb84086d930

**Documents:** PP-DocLayoutV4, PP-DocLayoutV3 or DocLayout-YOLO finds a page's regions and PaddleOCR-VL reads them, tables included.

https://github.com/user-attachments/assets/ecfffb43-e2dd-4b67-8e23-e5d8c13930fe

**Code:** the coding agent fixes a small package until its tests pass (sped up 2x).

https://github.com/user-attachments/assets/aafef4aa-109a-4938-8c3e-7c5a49e37db2

**Worlds:** a panorama becomes a 3D world of Gaussian splats (about 45 minutes, sped up 200x), then explored in the viewer.

https://github.com/user-attachments/assets/28b2b0f4-75c5-4d2f-975d-b3817efc6984

## Serving

`inference serve` exposes one HTTP API per process, for as many models as you load. You can add, unload and alias
models at runtime.

| Area | Endpoints |
|---|---|
| Chat and text | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, Anthropic `/v1/messages` and `count_tokens` |
| Audio | `/v1/audio/transcriptions` (and `/stream`), `/v1/audio/translations`, `/v1/audio/speech`, `/v1/audio/music` (and `/stream`), `/v1/audio/diarization`, `/v1/audio/language`, `/v1/audio/vad`, `/v1/audio/buffers`, Realtime WebSocket transcription at `/v1/realtime` |
| Images, documents and embeddings | `/v1/images/generations`, `/v1/images/edits`, `/v1/layout/detect`, `/v1/embeddings`, `/v1/rerank` |
| Decisions | `/v1/decisions` (also answered at `/v1/systemone`) |
| Agents and files | `/v1/files`, `/v1/containers`, `/v1/skills`, `/v1/sessions`, agent approvals |
| Long-running jobs | `/v1/jobs` (audio-video generation, 3D reconstruction, world generation, image to 3D, image to mesh, image to splat, mesh texturing, mesh refinement and image to voxels, queued beside the models, with progress events and cancel) |
| Operations | `/v1/models` (add, unload, reload, alias, tune), `/v1/manager` (inventory, download, load), LoRA adapters (`/v1/lora_adapters`, load and unload), `/metrics` (Prometheus), `/v1/system/doctor` |

- **API keys:** keyed mode gives each client its own sessions and files. Without keys, admin actions are open to
  browsers on the server's own machine.
- **Config files:** `inference from-config` starts a server from a TOML file, with any number of models or none.
- **MCP:** the server can expose itself as an MCP server, and it can call out to MCP tools.
- **Details:** the [HTTP API reference](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/http-api.md) and the
  [OpenAI compatibility notes](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/openai-compatibility.md) say what each endpoint
  accepts.

## Embedding the engine

| | |
|---|---|
| **Rust** | `cargo add inference --git https://github.com/christopherthompson81/inference.rs`. Builders for every model kind and typed requests. [Get started](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/rust/getting-started.mdx), [examples](examples/rust) |
| **Python** | A pure-Python package (`inference_rs`) over the C ABI; the wheel bundles the engine for CPU, CUDA or Metal. [Get started](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/python/getting-started.mdx), [examples](examples/python) |
| **C#** | .NET bindings with streaming, host tools and the document layout model. [README](bindings/csharp/README.md) |
| **C** | `libinference_ffi` with [`include/inference.h`](crates/inference-ffi/include/inference.h): JSON in, JSON out, for any language with a C FFI |

The C ABI is the top-level surface: a test fails when a public engine method has no ABI entry. A host program in
another language gets everything the HTTP server can do.

## Performance and quantization

- **Batching and caching:** continuous batching everywhere. [PagedAttention](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/perf/paged-attention.mdx) and prefix caching (multimodal included) on CUDA and Apple Silicon.
- **Attention kernels:** FlashAttention on CUDA, including FP8 and paged variants; Metal kernels on macOS.
- **[Vulkan](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/hardware-support.md#vulkan):** a `vulkan` build runs with `--vulkan` on discrete GPUs and unified-memory iGPUs, with paged attention and MTP drafting; text models from GGUF (Qwen, including Qwen4 with its sparse attention, Gemma 4, Inkling 2) and the speech models; a MoE GGUF larger than the card keeps its experts in host memory there too. Gemma 4 26B-A4B decodes at about 26 tok/s on a Radeon 780M iGPU, and 35 with its MTP assistant. Ops without a Vulkan kernel run on the CPU.
- **Speculative decoding:** [DFlash, DFlash 2 and DSpine block drafters, EAGLE-3 drafters and built-in MTP heads](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/perf/speculative-decoding.mdx) for Qwen3.5/3.8, Qwen3.8-Flash-Next, Gemma 4, Inkling 2, gpt-oss and the Llama and Qwen3 families, with drafting, sampling and verification on the GPU, and an optional depth autotuner. A 27B Qwen3.8 decodes at about 100 tok/s across a 262K window on one RTX 3090, and Inkling-2-Mini at about 117 tok/s with its own drafter, its full 262K context fitting on the same card.
- **Long context:** a [quantized KV cache](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/perf/paged-attention.mdx#kv-cache-quantization) at 2-8 bits, K and V set separately and per layer. A prefix cache in host memory and on disk lets agent sessions resume after eviction and restarts, including the recurrent state of hybrid models.
- **MoE offload:** a GGUF MoE model's (Qwen4, Qwen3.6/3.8, Qwen3.8-Flash-Next and others) [experts can stay in host memory](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/perf/moe-expert-offload.mdx) behind a GPU cache, chosen automatically when they would crowd out the context. Missed experts run on the CPU while the GPU runs the cached ones: the 180B Qwen3.8-Flash-Next decodes at about 50 tok/s on one RTX 3090 with one MTP draft.
- **Scaling:** [multi-GPU and distributed inference](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/perf/distributed-inference.mdx) (tensor parallel, layer mapping, multi-node).
- **Quantization:**
  - [GGUF](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/gguf-support.md) at 2-8 bits, including the IQ and trellis types and ik_llama.cpp's IQ_K family (IQ4_KS, IQ4_KSS, ...);
  - [EXL3](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/quantization-types.md) trellis quants at any bitrate, loaded and converted;
  - FV510 trellis quantization (1-8 bpw Viterbi encoding to UQFF, plus community packed Neutrino-2 GGUFs, with CUDA Tensor Core kernels);
  - NVFP4 and MXFP8 checkpoints, GPTQ, AWQ, HQQ, FP8 and bitsandbytes;
  - [in-situ quantization](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/quantization/quantize-a-model.mdx) of any Hugging Face model at load;
  - prebuilt [UQFF](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/uqff-format.md) files.
  
  `inference quantize gguf` writes GGUFs byte-identical to ik_llama.cpp's (or llama.cpp's) quantizer, with GPTQ-style error feedback. `--quant` picks the right one for a repo. [Per-layer topology](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/perf/topology.mdx) sets the quantization layer by layer.
- **Tuning:** `inference tune` recommends quantization and device mapping for your model and hardware, and `inference bench` measures it.

## Agents and tools

- **Tool calls:** [tool calling](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/agents/tool-calling-basics.mdx) with grammar-constrained arguments and strict schemas. Structured output through JSON Schema, regex or Lark grammars.
- **Agentic loop:** a server-side [agentic loop](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/agents/index.md) that runs tools and feeds results back. It comes with sandboxed [Python](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/agents/enable-code-execution.mdx) and [shell](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/agents/enable-shell.mdx) sessions, [web search](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/agents/web-search.mdx), approvals and persistent sessions.
- **Compatible features:** OpenAI-compatible [Skills](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/agents/skills.mdx) and [file inputs](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/agents/file-inputs.mdx), and an [MCP client](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/agents/connect-mcp-server.mdx).
- **Coding agents:** [`inference agent`](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/agents/coding-agent.md) is a terminal coding agent over a local model or a server, the same one the web UI's Code tab runs. [`inference launch`](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/serve/coding-agents.md) runs Claude Code, opencode or Codex against a server without touching their config files.
- **Steering:** [control vectors](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/customize/control-vectors.md) from llama.cpp files or derived on the loaded model from contrasting texts, set at load or live; loop guidance (LoopCD) and a chosen pass count (`--loop-passes`) for looped models such as Inkling 2.
- **Adapters:** [LoRA adapters](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/customize/lora-adapters.mdx), chosen per request and hot-swapped live.

## Building from source

```bash
cargo build --release --features cuda      # or: --features metal, or neither for CPU
cargo install --path crates/inference-cli --features cuda
```

[Building from source](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/developer/from-source.md) covers feature flags, toolchains and the
CUDA build. [Architecture](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/developer/architecture.md) maps the crates. A
[Docker guide](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/deploy/docker.md) covers containers.

## Documentation

- [Quickstart](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/quickstart.mdx): install, first run, first server
- [CLI reference](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/cli/index.md): `run`, `serve`, `agent`, `launch`, `generate-video`, `reconstruct`, `worldgen`, `image-to-3d`, `image-to-mesh`, `image-to-splat`, `texture-mesh`, `refine-mesh`, `voxels`, `bench`, `tune`, `quantize`, `kernels`, `doctor` and the rest
- [Speech models](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/use-speech-models.mdx), [image generation](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/use-image-generation.mdx), [multimodal input](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/multimodal-input.mdx), [embeddings and reranking](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/use-embeddings.mdx), [decision models](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/use-decision-models.mdx)
- [3D reconstruction](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/use-3d-reconstruction.mdx), [3D worlds](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/generate-3d-worlds.mdx) and [3D models from an image](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/guides/models/image-to-3d.mdx)
- [Quantization types](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/quantization-types.md) and [hardware support](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/hardware-support.md)
- [Troubleshooting](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/troubleshooting.md) and [environment variables](https://github.com/christopherthompson81/inference.rs/blob/master/docs/src/content/docs/reference/environment-variables.md)

## Origins and credits

inference.rs began as a fork of [mistral.rs](https://github.com/EricLBuehler/mistral.rs) by Eric Buehler, and its
engine still builds on that work. Its tensor layer derives from Hugging Face's
[Candle](https://github.com/huggingface/candle). It was renamed because it outgrew language models: speech, image,
diarization, document and 3D models now sit beside the LLMs, behind a C ABI for other languages.

Crates are `inference-*` (the Rust SDK is `inference`), the binary is `inference`, the Python package is
`inference_rs`, and environment variables use `INFERENCE_RS_*`. inference.rs is not affiliated with Mistral AI. See
[LICENSE](LICENSE); the portions derived from mistral.rs remain under its MIT license and Eric Buehler's copyright
([LICENSES/mistral.rs-MIT.txt](LICENSES/mistral.rs-MIT.txt)), and [NOTICE](NOTICE) lists the vendored code and its
licenses. To cite inference.rs, use [CITATION.cff](CITATION.cff), which also credits mistral.rs.

Issues and contributions are welcome: [open an issue](https://github.com/christopherthompson81/inference.rs/issues)
to report a bug, propose a feature or ask for a model.

<p align="right"><a href="#top">Back to top</a></p>
