---
title: "inference generate-video"
description: "Generate a synchronized audio-video clip with Lightricks LTX-2.5 (video.mp4, audio.wav, preview.png, meta.json)"
sidebar:
  order: 20
---

<!-- Generated from clap definitions by inference-cli docgen. Do not edit. -->

Generate a synchronized audio-video clip with Lightricks LTX-2.5 (video.mp4, audio.wav, preview.png, meta.json)

```
inference generate-video [OPTIONS] --prompt <PROMPT> --out <OUT>
```

| Option | Default | Description |
|---|---|---|
| `--prompt <PROMPT>` | required | Text prompt describing the video and synchronized audio |
| `--out <OUT>` | required | The output folder, created if missing |
| `--image <IMAGE>` |  | Optional conditioning image for image-to-video (png, jpg, webp) |
| `--width <WIDTH>` | `768` | Output width in pixels (snapped to 64 for 2-stage, 32 for 1-stage) |
| `--height <HEIGHT>` | `512` | Output height in pixels (snapped to 64 for 2-stage, 32 for 1-stage) |
| `--frames <FRAMES>` | `121` | Number of frames (snapped to 8*k + 1) |
| `--fps <FPS>` | `24` | Frame rate in fps |
| `--seed <SEED>` | `42` |  |
| `--single-stage` | `false` | Skip the Stage 2 x2 spatial latent upsampler |
| `--no-audio` | `false` | Disable audio generation |
| `--int8` | `false` | Prefer the official ComfyUI INT8-convrot checkpoints |
| `--isq <ISQ>` |  | Optional on-the-fly ISQ quantization type (e.g. Q4K, Q8_0) |
| `--ltx2 <LTX2>` |  | Local folder holding Lightricks/LTX-2.5 weights; fetched from Hugging Face when unset |
| `--magi2 <MAGI2>` |  | Local folder holding MAGI-2 (BF16 or AtomicChat W3A8) sharded weights |
| `--turbo-vae <TURBO_VAE>` |  | Local folder holding sand-ai/MAGI-2-TurboVAED video decoder weights (for --magi2) |
| `--audio-vae <AUDIO_VAE>` |  | Local path to EAR_VAE audio decoder .safetensors weights (for --magi2) |
| `--text-embeds <TEXT_EMBEDS>` |  | Local path to precomputed Qwen3.5-27B prompt embeddings .safetensors (for --magi2) |
| `--resident` | `false` | Keep full MAGI-2 transformer resident in VRAM/RAM instead of streaming layers/experts |
| `--cpu` | `false` | Run on CPU instead of CUDA |

