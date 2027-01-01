---
title: Supported models
description: Architectures supported by inference.rs, and how to tell if yours is one of them.
---

<!-- Generated from the loader registry by inference-selection model_metadata. Do not edit by hand. -->

## Is my model supported?

inference.rs auto-detects the architecture from a repo's `config.json`. To check yours:

1. Open the model's `config.json` on Hugging Face and read the `architectures` field (e.g. `"Qwen3ForCausalLM"`, `"Gemma4ForConditionalGeneration"`).
2. Find the matching row below. Each architecture covers every checkpoint that reports that class, including future fine-tunes and sizes, so the families and examples here are a sample, not the full list.
3. Some registered architectures are left out because they do not work with their published checkpoints yet; their issues are open.
4. If the architecture is not listed, check the [GGUF compatibility reference](/reference/gguf-support/) or [request model support](https://github.com/christopherthompson81/inference.rs/issues/new). Use `--arch` only when the checkpoint matches a known architecture.

```bash
inference run -m <model>     # interactive
inference serve -m <model>   # OpenAI-compatible server
```

Expand a listed example to copy a ready-to-run command. One loader often serves several brand names (Qwen 3.5 and 3.6 share `Qwen3_5`; LFM2 and LFM2.5 share `Lfm2`) - the `Model families` column lists them. Behavior that differs from the defaults is collected in [model family notes](/guides/models/model-family-notes/).

The `Architecture` column is the `config.json` `architectures` value. Per-family quantization, thinking, gated-repo, and tool-calling details live in [model family notes](/guides/models/model-family-notes/).

## Text models

| Architecture | Model families | Example |
|---|---|---|
| `MistralForCausalLM` | Mistral, Nemotron 3.5 Decision | <details><summary><code>mistralai/Mistral-7B-Instruct-v0.3</code>, <code>nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16</code></summary><code>inference run -m mistralai/Mistral-7B-Instruct-v0.3</code><br><code>inference run -m nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16</code></details> |
| `GemmaForCausalLM` | Gemma | <details><summary><code>google/gemma-7b-it</code></summary><code>inference run -m google/gemma-7b-it</code></details> |
| `MixtralForCausalLM` | Mixtral | <details><summary><code>mistralai/Mixtral-8x7B-Instruct-v0.1</code></summary><code>inference run -m mistralai/Mixtral-8x7B-Instruct-v0.1</code></details> |
| `LlamaForCausalLM` | Llama 2, Llama 3.x, IQuest-Coder, openPangu Embedded | <details><summary><code>meta-llama/Llama-3.1-8B-Instruct</code>, <code>IQuestLab/IQuest-Coder-V1-14B-Thinking</code>, <code>FreedomIntelligence/openPangu-Embedded-1B-V1.1</code></summary><code>inference run -m meta-llama/Llama-3.1-8B-Instruct</code><br><code>inference run -m IQuestLab/IQuest-Coder-V1-14B-Thinking</code><br><code>inference run -m FreedomIntelligence/openPangu-Embedded-1B-V1.1</code></details> |
| `PhiForCausalLM` | Phi-2 | <details><summary><code>microsoft/phi-2</code></summary><code>inference run -m microsoft/phi-2</code></details> |
| `Phi3ForCausalLM` | Phi-3, Phi-3.5 | <details><summary><code>microsoft/Phi-3-medium-4k-instruct</code></summary><code>inference run -m microsoft/Phi-3-medium-4k-instruct</code></details> |
| `QWenLMHeadModel` | Qwen | <details><summary><code>Qwen/Qwen-7B-Chat</code></summary><code>inference run -m Qwen/Qwen-7B-Chat</code></details> |
| `Qwen2ForCausalLM` | Qwen2, Qwen2.5, KORMo | <details><summary><code>Qwen/Qwen2.5-7B-Instruct</code> (2.5), <code>Qwen/Qwen2-7B-Instruct</code> (2), <code>KORMo-Team/KORMo-10B-base</code> (KORMo)</summary><code>inference run -m Qwen/Qwen2.5-7B-Instruct</code><br><code>inference run -m Qwen/Qwen2-7B-Instruct</code><br><code>inference run -m KORMo-Team/KORMo-10B-base</code></details> |
| `Qwen2MoeForCausalLM` | Qwen1.5-MoE, Qwen2-MoE | <details><summary><code>Qwen/Qwen2-57B-A14B-Instruct</code> (2), <code>Qwen/Qwen1.5-MoE-A2.7B-Chat</code> (1.5)</summary><code>inference run -m Qwen/Qwen2-57B-A14B-Instruct</code><br><code>inference run -m Qwen/Qwen1.5-MoE-A2.7B-Chat</code></details> |
| `Gemma2ForCausalLM` | Gemma 2 | <details><summary><code>google/gemma-2-9b-it</code></summary><code>inference run -m google/gemma-2-9b-it</code></details> |
| `Starcoder2ForCausalLM` | Starcoder2 | <details><summary><code>bigcode/starcoder2-7b</code></summary><code>inference run -m bigcode/starcoder2-7b</code></details> |
| `PhiMoEForCausalLM` | Phi-3.5-MoE | <details><summary><code>microsoft/Phi-3.5-MoE-instruct</code></summary><code>inference run -m microsoft/Phi-3.5-MoE-instruct</code></details> |
| `BailingMoeV3ForCausalLM` | Ling 3.0 | <details><summary><code>inclusionAI/Ling-3.0-tiny</code></summary><code>inference run -m inclusionAI/Ling-3.0-tiny</code></details> |
| `DeepseekV2ForCausalLM` | DeepSeek-V2 | <details><summary><code>deepseek-ai/DeepSeek-V2-Chat</code></summary><code>inference run -m deepseek-ai/DeepSeek-V2-Chat</code></details> |
| `MistralLarge4ForConditionalGeneration` | Mistral Large 4 | <details><summary><code>mistralai/Mistral-Large-4</code></summary><code>inference run -m mistralai/Mistral-Large-4</code></details> |
| `MistralLarge5ForCausalLM` | NemoChonk | <details><summary><code>mistralai/NemoChonk-Nano-95B-A7B-Preview</code> (Nano 95B), <code>mistralai/NemoChonk-Flash-422B-A24B-Preview</code> (Flash 422B)</summary><code>inference run -m mistralai/NemoChonk-Nano-95B-A7B-Preview</code><br><code>inference run -m mistralai/NemoChonk-Flash-422B-A24B-Preview</code></details> |
| `DeepseekV3ForCausalLM` | DeepSeek-V3, DeepSeek-R1 | <details><summary><code>deepseek-ai/DeepSeek-V3</code> (V3), <code>deepseek-ai/DeepSeek-R1</code> (R1)</summary><code>inference run -m deepseek-ai/DeepSeek-V3</code><br><code>inference run -m deepseek-ai/DeepSeek-R1</code></details> |
| `DeepseekV32ForCausalLM` | DeepSeek-V3.2 | <details><summary><code>deepseek-ai/DeepSeek-V3.2-Exp</code></summary><code>inference run -m deepseek-ai/DeepSeek-V3.2-Exp</code></details> |
| `DeepseekV4ForCausalLM` | DeepSeek-V4, DeepSeek-V4.1 (text) | <details><summary><code>deepseek-ai/DeepSeek-V4-Flash</code> (DeepSeek-V4-Flash), <code>deepseek-ai/DeepSeek-V4-Pro</code> (DeepSeek-V4-Pro), <code>deepseek-ai/DeepSeek-V4-Flash-DSpark</code> (DeepSeek-V4-Flash-DSpark)</summary><code>inference run -m deepseek-ai/DeepSeek-V4-Flash</code><br><code>inference run -m deepseek-ai/DeepSeek-V4-Pro</code><br><code>inference run -m deepseek-ai/DeepSeek-V4-Flash-DSpark</code></details> |
| `Qwen3ForCausalLM` | Qwen3 | <details><summary><code>Qwen/Qwen3-4B</code></summary><code>inference run -m Qwen/Qwen3-4B</code></details> |
| `Glm4ForCausalLM` | GLM-4 | <details><summary><code>zai-org/GLM-4-32B-0414</code></summary><code>inference run -m zai-org/GLM-4-32B-0414</code></details> |
| `Glm4MoeLiteForCausalLM` | GLM-4.7-Flash | <details><summary><code>zai-org/GLM-4.7-Flash</code></summary><code>inference run -m zai-org/GLM-4.7-Flash</code></details> |
| `Glm4MoeForCausalLM` | GLM-4.7, Solar Open | <details><summary><code>zai-org/GLM-4.7</code>, <code>upstage/Solar-Open-100B</code> (Solar Open)</summary><code>inference run -m zai-org/GLM-4.7</code><br><code>inference run -m upstage/Solar-Open-100B</code></details> |
| `GlmMoeDsaForCausalLM` | GLM-5 | <details><summary><code>zai-org/GLM-5</code> (GLM-5), <code>zai-org/GLM-5.3</code> (GLM-5.3)</summary><code>inference run -m zai-org/GLM-5</code><br><code>inference run -m zai-org/GLM-5.3</code></details> |
| `GlmLoopForConditionalGeneration` | GLM-5.4 | <details><summary><code>zai-org/GLM-5.4-BF16</code></summary><code>inference run -m zai-org/GLM-5.4-BF16</code></details> |
| `Glm5NextForConditionalGeneration` | GLM-5.3-Flash | <details><summary><code>zai-org/GLM-5.3-Flash</code></summary><code>inference run -m zai-org/GLM-5.3-Flash</code></details> |
| `Dots1ForCausalLM` | dots.llm1 | <details><summary><code>dots-studio/dots.llm1.inst</code></summary><code>inference run -m dots-studio/dots.llm1.inst</code></details> |
| `Qwen3MoeForCausalLM` | Qwen3 MoE | <details><summary><code>Qwen/Qwen3-30B-A3B</code></summary><code>inference run -m Qwen/Qwen3-30B-A3B</code></details> |
| `SmolLM3ForCausalLM` | SmolLM3 | <details><summary><code>HuggingFaceTB/SmolLM3-3B</code></summary><code>inference run -m HuggingFaceTB/SmolLM3-3B</code></details> |
| `GraniteMoeHybridForCausalLM` | Granite 4.0 | <details><summary><code>ibm-granite/granite-4.0-micro</code></summary><code>inference run -m ibm-granite/granite-4.0-micro</code></details> |
| `GraniteForCausalLM` | Granite 3.x, Granite 4.1 | <details><summary><code>ibm-granite/granite-4.1-3b</code></summary><code>inference run -m ibm-granite/granite-4.1-3b</code></details> |
| `GraniteMoeForCausalLM` | Granite 3.x MoE | <details><summary><code>ibm-granite/granite-3.1-1b-a400m-instruct</code></summary><code>inference run -m ibm-granite/granite-3.1-1b-a400m-instruct</code></details> |
| `GraniteMoeSharedForCausalLM` | Granite MoE (shared expert) | <details><summary><code>ibm-research/moe-7b-1b-active-shared-experts</code></summary><code>inference run -m ibm-research/moe-7b-1b-active-shared-experts</code></details> |
| `GraniteSWAForCausalLM` | Granite SWA (swash) | <details><summary><code>ibm-granite/granite-swash-2b</code></summary><code>inference run -m ibm-granite/granite-swash-2b</code></details> |
| `GraniteMoeSWAForCausalLM` | Granite MoE SWA (swash) | <details><summary><code>ibm-granite/granite-swash-3b-a600m</code></summary><code>inference run -m ibm-granite/granite-swash-3b-a600m</code></details> |
| `GptOssForCausalLM` | GPT-OSS | <details><summary><code>openai/gpt-oss-20b</code> (20b), <code>openai/gpt-oss-120b</code> (120b)</summary><code>inference run -m openai/gpt-oss-20b</code><br><code>inference run -m openai/gpt-oss-120b</code></details> |
| `FalconH1ForCausalLM` | Falcon-H1, Falcon-H1R, Falcon-H1-Tiny | <details><summary><code>tiiuae/Falcon-H1-7B-Instruct</code>, <code>tiiuae/Falcon-H1-7B-Instruct-GGUF</code> (GGUF), <code>tiiuae/Falcon-H1-34B-Instruct-GGUF</code> (GGUF), <code>tiiuae/Falcon-H1R-7B</code>, <code>tiiuae/Falcon-H1-Tiny-90M-Instruct</code></summary><code>inference run -m tiiuae/Falcon-H1-7B-Instruct</code><br><code>inference run -m tiiuae/Falcon-H1-7B-Instruct-GGUF</code><br><code>inference run -m tiiuae/Falcon-H1-34B-Instruct-GGUF</code><br><code>inference run -m tiiuae/Falcon-H1R-7B</code><br><code>inference run -m tiiuae/Falcon-H1-Tiny-90M-Instruct</code></details> |
| `JambaForCausalLM` | Jamba, Jamba Reasoning, Jamba2 | <details><summary><code>ai21labs/AI21-Jamba-Reasoning-3B</code>, <code>ai21labs/AI21-Jamba-Reasoning-3B-GGUF</code> (GGUF), <code>ai21labs/AI21-Jamba-Mini-1.7</code></summary><code>inference run -m ai21labs/AI21-Jamba-Reasoning-3B</code><br><code>inference run -m ai21labs/AI21-Jamba-Reasoning-3B-GGUF</code><br><code>inference run -m ai21labs/AI21-Jamba-Mini-1.7</code></details> |
| `Rwkv6ForCausalLM` | RWKV-6 | <details><summary><code>RWKV/v6-Finch-1B6-HF</code></summary><code>inference run -m RWKV/v6-Finch-1B6-HF</code></details> |
| `RWKV7ForCausalLM` | RWKV-7 | <details><summary><code>fla-hub/rwkv7-1.5B-world</code></summary><code>inference run -m fla-hub/rwkv7-1.5B-world</code></details> |
| `RwkvHybridForCausalLM` | ARWKV | <details><summary><code>RWKV-Red-Team/ARWKV-R1-1B5</code>, <code>mradermacher/ARWKV-R1-1B5-GGUF</code> (GGUF)</summary><code>inference run -m RWKV-Red-Team/ARWKV-R1-1B5</code><br><code>inference run -m mradermacher/ARWKV-R1-1B5-GGUF</code></details> |
| `KimiLinearForCausalLM` | Kimi-Linear | <details><summary><code>moonshotai/Kimi-Linear-48B-A3B-Instruct</code>, <code>bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF</code> (GGUF)</summary><code>inference run -m moonshotai/Kimi-Linear-48B-A3B-Instruct</code><br><code>inference run -m bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF</code></details> |
| `KimiK3ForConditionalGeneration` | Kimi-K3 | <details><summary><code>moonshotai/Kimi-K3</code>, <code>unsloth/Kimi-K3-GGUF</code> (GGUF)</summary><code>inference run -m moonshotai/Kimi-K3</code><br><code>inference run -m unsloth/Kimi-K3-GGUF</code></details> |
| `RWKV6Qwen2ForCausalLM` | QRWKV6 | <details><summary><code>recursal/QRWKV6-7B-Instruct</code>, <code>mradermacher/QRWKV6-7B-Instruct-GGUF</code> (GGUF)</summary><code>inference run -m recursal/QRWKV6-7B-Instruct</code><br><code>inference run -m mradermacher/QRWKV6-7B-Instruct-GGUF</code></details> |
| `MambaForCausalLM` | Mamba | <details><summary><code>state-spaces/mamba-2.8b-hf</code></summary><code>inference run -m state-spaces/mamba-2.8b-hf</code></details> |
| `FalconMambaForCausalLM` | Falcon-Mamba | <details><summary><code>tiiuae/falcon-mamba-7b-instruct</code></summary><code>inference run -m tiiuae/falcon-mamba-7b-instruct</code></details> |
| `Mamba2ForCausalLM` | Mamba-2, Mamba-Codestral | <details><summary><code>mistralai/Mamba-Codestral-7B-v0.1</code>, <code>AntonV/mamba2-2.7b-hf</code></summary><code>inference run -m mistralai/Mamba-Codestral-7B-v0.1</code><br><code>inference run -m AntonV/mamba2-2.7b-hf</code></details> |
| `NemotronHForCausalLM` | Nemotron-H | <details><summary><code>nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16</code></summary><code>inference run -m nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16</code></details> |
| `NemotronHPuzzleForCausalLM` | Nemotron-H | <details><summary><code>nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-BF16</code></summary><code>inference run -m nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-BF16</code></details> |
| `HunYuanDenseV1ForCausalLM` | HunYuan | <details><summary><code>tencent/Hunyuan-7B-Instruct</code></summary><code>inference run -m tencent/Hunyuan-7B-Instruct</code></details> |
| `HunYuanMoEV1ForCausalLM` | HunYuan MoE | <details><summary><code>tencent/Hunyuan-A13B-Instruct</code></summary><code>inference run -m tencent/Hunyuan-A13B-Instruct</code></details> |
| `HYV3ForCausalLM` | Hy3 | <details><summary><code>tencent/Hy3</code></summary><code>inference run -m tencent/Hy3</code></details> |
| `HYV4ForCausalLM` | Hy4 | <details><summary><code>tencent/Hy4-preview</code></summary><code>inference run -m tencent/Hy4-preview</code></details> |
| `HYV4FlashForCausalLM` | Hy4-flash | <details><summary><code>tencent/Hy4-flash</code>, <code>tencent/Hy4.1-flash</code></summary><code>inference run -m tencent/Hy4-flash</code><br><code>inference run -m tencent/Hy4.1-flash</code></details> |
| `Xing4_0ForCausalLM` | Xing 4.0 | <details><summary><code>XingChen-AGI/Xing4.0-29B-A4B</code></summary><code>inference run -m XingChen-AGI/Xing4.0-29B-A4B</code></details> |
| `Raon1MiniForCausalLM` | Raon-1 | <details><summary><code>KRAFTON/Raon-1-mini-preview</code></summary><code>inference run -m KRAFTON/Raon-1-mini-preview</code></details> |
| `Qwen3NextForCausalLM` | Qwen3-Next, Qwen3-Coder-Next | <details><summary><code>Qwen/Qwen3-Next-80B-A3B-Instruct</code></summary><code>inference run -m Qwen/Qwen3-Next-80B-A3B-Instruct</code></details> |
| `Qwen3_5ForCausalLM` | Qwen3.5 | No published example |
| `Qwen3_5MoeForCausalLM` | Qwen3.5 MoE | No published example |
| `Qwen4ExpForCausalLM` | Qwen3.8-Flash-Next, Qwen4 MoE, Clef 2 (decisions) | No published example |
| `CloverMoeModelLM` | Clover | <details><summary><code>Diffuspace/Clover-35B-A3B-Preview</code></summary><code>inference run -m Diffuspace/Clover-35B-A3B-Preview</code></details> |
| `OlmoForCausalLM` | OLMo 1 | <details><summary><code>allenai/OLMo-1B-0724-hf</code></summary><code>inference run -m allenai/OLMo-1B-0724-hf</code></details> |
| `Olmo2ForCausalLM` | OLMo 2 | <details><summary><code>allenai/OLMo-2-0425-1B-Instruct</code></summary><code>inference run -m allenai/OLMo-2-0425-1B-Instruct</code></details> |
| `Olmo3ForCausalLM` | Olmo 3 | <details><summary><code>allenai/Olmo-3-7B-Instruct</code></summary><code>inference run -m allenai/Olmo-3-7B-Instruct</code></details> |
| `ErgoForCausalLM` | Ergo | No published example |
| `Ernie4_5ForCausalLM` | ERNIE 4.5 | <details><summary><code>baidu/ERNIE-4.5-0.3B-PT</code></summary><code>inference run -m baidu/ERNIE-4.5-0.3B-PT</code></details> |
| `Ernie4_5_MoeForCausalLM` | ERNIE 4.5 MoE | <details><summary><code>baidu/ERNIE-4.5-21B-A3B-PT</code></summary><code>inference run -m baidu/ERNIE-4.5-21B-A3B-PT</code></details> |
| `OlmoeForCausalLM` | OLMoE | <details><summary><code>allenai/OLMoE-1B-7B-0125-Instruct</code></summary><code>inference run -m allenai/OLMoE-1B-7B-0125-Instruct</code></details> |
| `Lfm2ForCausalLM` | LFM2, LFM2.5 | <details><summary><code>LiquidAI/LFM2.5-1.2B-Instruct</code> (LFM2.5), <code>LiquidAI/LFM2-1.2B</code> (LFM2)</summary><code>inference run -m LiquidAI/LFM2.5-1.2B-Instruct</code><br><code>inference run -m LiquidAI/LFM2-1.2B</code></details> |
| `Lfm3ForCausalLM` | LFM3 | <details><summary><code>LiquidAI/LFM3-1.7B</code> (LFM3)</summary><code>inference run -m LiquidAI/LFM3-1.7B</code></details> |
| `Lfm2MoeForCausalLM` | LFM2 MoE, LFM2.5 MoE | <details><summary><code>LiquidAI/LFM2.5-8B-A1B</code> (LFM2.5), <code>LiquidAI/LFM2-8B-A1B</code> (LFM2)</summary><code>inference run -m LiquidAI/LFM2.5-8B-A1B</code><br><code>inference run -m LiquidAI/LFM2-8B-A1B</code></details> |
| `Inkling2LoopForCausalLM` | Inkling 2 | <details><summary><code>thinkingmachines/Inkling-2-Mini</code></summary><code>inference run -m thinkingmachines/Inkling-2-Mini</code></details> |
| `ExaoneForCausalLM` | EXAONE 3.0, EXAONE 3.5 | <details><summary><code>LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct</code></summary><code>inference run -m LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct</code></details> |
| `ExaoneMoeForCausalLM` | K-EXAONE | <details><summary><code>LGAI-EXAONE/K-EXAONE-236B-A23B</code></summary><code>inference run -m LGAI-EXAONE/K-EXAONE-236B-A23B</code></details> |
| `Exaone4ForCausalLM` | EXAONE 4.0 | <details><summary><code>LGAI-EXAONE/EXAONE-4.0-1.2B</code></summary><code>inference run -m LGAI-EXAONE/EXAONE-4.0-1.2B</code></details> |
| `MiniMaxText01ForCausalLM` | MiniMax-Text-01, MiniMax-M1 | <details><summary><code>MiniMaxAI/MiniMax-M1-40k</code></summary><code>inference run -m MiniMaxAI/MiniMax-M1-40k</code></details> |
| `MiniMaxM2ForCausalLM` | MiniMax-M2 | <details><summary><code>MiniMaxAI/MiniMax-M2.5</code></summary><code>inference run -m MiniMaxAI/MiniMax-M2.5</code></details> |
| `MiniMaxM3SparseForCausalLM` | MiniMax-M3 | <details><summary><code>MiniMaxAI/MiniMax-M3</code></summary><code>inference run -m MiniMaxAI/MiniMax-M3</code></details> |
| `CohereForCausalLM` | Command R | <details><summary><code>CohereLabs/c4ai-command-r-v01</code></summary><code>inference run -m CohereLabs/c4ai-command-r-v01</code></details> |
| `Cohere2ForCausalLM` | Command R7B, Command A | <details><summary><code>CohereLabs/c4ai-command-r7b-12-2024</code> (R7B), <code>CohereLabs/c4ai-command-a-03-2025</code> (Command A)</summary><code>inference run -m CohereLabs/c4ai-command-r7b-12-2024</code><br><code>inference run -m CohereLabs/c4ai-command-a-03-2025</code></details> |
| `Cohere2MoeForCausalLM` | Cohere2 MoE, North-Mini-Code, Command A Plus | <details><summary><code>CohereLabs/North-Mini-Code-1.0</code> (North-Mini-Code), <code>CohereLabs/command-a-plus-05-2026-bf16</code> (Command A Plus)</summary><code>inference run -m CohereLabs/North-Mini-Code-1.0</code><br><code>inference run -m CohereLabs/command-a-plus-05-2026-bf16</code></details> |
| `SeedOssForCausalLM` | Seed-OSS | <details><summary><code>ByteDance-Seed/Seed-OSS-36B-Instruct</code></summary><code>inference run -m ByteDance-Seed/Seed-OSS-36B-Instruct</code></details> |
| `BailingMoeForCausalLM` | Ling 1.x | <details><summary><code>inclusionAI/Ling-lite-1.5</code></summary><code>inference run -m inclusionAI/Ling-lite-1.5</code></details> |
| `BailingMoeV2ForCausalLM` | Ling 2.0 | <details><summary><code>inclusionAI/Ling-mini-2.0</code></summary><code>inference run -m inclusionAI/Ling-mini-2.0</code></details> |
| `SarvamMoEForCausalLM` | Sarvam MoE | <details><summary><code>sarvamai/sarvam-30b</code></summary><code>inference run -m sarvamai/sarvam-30b</code></details> |
| `SarvamMLAForCausalLM` | Sarvam MLA | <details><summary><code>sarvamai/sarvam-105b</code></summary><code>inference run -m sarvamai/sarvam-105b</code></details> |
| `Step3p5ForCausalLM` | Step-3.5-Flash | <details><summary><code>stepfun-ai/Step-3.5-Flash</code></summary><code>inference run -m stepfun-ai/Step-3.5-Flash</code></details> |
| `MiMoV2ForCausalLM` | MiMo-V2-Flash, MiMo-V2.5-Pro | <details><summary><code>XiaomiMiMo/MiMo-V2-Flash</code> (MiMo-V2-Flash), <code>XiaomiMiMo/MiMo-V2.5-Pro</code> (MiMo-V2.5-Pro)</summary><code>inference run -m XiaomiMiMo/MiMo-V2-Flash</code><br><code>inference run -m XiaomiMiMo/MiMo-V2.5-Pro</code></details> |
| `InternLM2ForCausalLM` | InternLM 2, InternLM 2.5 | <details><summary><code>internlm/internlm2_5-7b-chat</code></summary><code>inference run -m internlm/internlm2_5-7b-chat</code></details> |
| `InternLM3ForCausalLM` | InternLM 3 | <details><summary><code>internlm/internlm3-8b-instruct</code></summary><code>inference run -m internlm/internlm3-8b-instruct</code></details> |
| `LLaDAModelLM` | LLaDA | <details><summary><code>GSAI-ML/LLaDA-8B-Instruct</code></summary><code>inference run -m GSAI-ML/LLaDA-8B-Instruct</code></details> |
| `ArceeForCausalLM` | Arcee AFM | <details><summary><code>arcee-ai/AFM-4.5B</code></summary><code>inference run -m arcee-ai/AFM-4.5B</code></details> |
| `ApertusForCausalLM` | Apertus, Apertus 1.5 | <details><summary><code>swiss-ai/Apertus-8B-Instruct-2509</code></summary><code>inference run -m swiss-ai/Apertus-8B-Instruct-2509</code></details> |
| `NanbeigeForCausalLM` | Nanbeige 4.2 | <details><summary><code>Nanbeige/Nanbeige4.2-3B</code></summary><code>inference run -m Nanbeige/Nanbeige4.2-3B</code></details> |
| `Jais2ForCausalLM` | Jais 2 | <details><summary><code>inception42/Jais-2-8B-Chat</code></summary><code>inference run -m inception42/Jais-2-8B-Chat</code></details> |
| `AfmoeForCausalLM` | AFMoE (Trinity), Laguna, Kolibri-1 (Bienenelfe-1) | <details><summary><code>arcee-ai/Trinity-Mini</code>, <code>poolside/Laguna-XS-2.1</code>, <code>Aleph-Alpha/Bienenelfe-Mini</code></summary><code>inference run -m arcee-ai/Trinity-Mini</code><br><code>inference run -m poolside/Laguna-XS-2.1</code><br><code>inference run -m Aleph-Alpha/Bienenelfe-Mini</code></details> |
| `Spark2_5ForCausalLM` | Spark 2.5 and 2.6 | <details><summary><code>XHToken/Spark-X2.5-4B</code></summary><code>inference run -m XHToken/Spark-X2.5-4B</code></details> |
| `SmallThinkerForCausalLM` | SmallThinker | <details><summary><code>Tiiny/SmallThinker-21BA3B-Instruct</code></summary><code>inference run -m Tiiny/SmallThinker-21BA3B-Instruct</code></details> |
| `GroveMoeForCausalLM` | GroveMoE | <details><summary><code>inclusionAI/GroveMoE-Inst</code></summary><code>inference run -m inclusionAI/GroveMoE-Inst</code></details> |
| `GPT2LMHeadModel` | GPT-2 | <details><summary><code>openai-community/gpt2</code></summary><code>inference run -m openai-community/gpt2</code></details> |
| `BloomForCausalLM` | Bloom, Bloomz | <details><summary><code>bigscience/bloom-560m</code></summary><code>inference run -m bigscience/bloom-560m</code></details> |
| `MPTForCausalLM` | MPT | <details><summary><code>replit/replit-code-v1_5-3b</code></summary><code>inference run -m replit/replit-code-v1_5-3b</code></details> |
| `GPTRefactForCausalLM` | Refact | <details><summary><code>refactai/Refact-1_6B-fim</code></summary><code>inference run -m refactai/Refact-1_6B-fim</code></details> |
| `FalconForCausalLM` | Falcon 1, Falcon 2 | <details><summary><code>tiiuae/falcon-7b</code>, <code>tiiuae/falcon-11B</code></summary><code>inference run -m tiiuae/falcon-7b</code><br><code>inference run -m tiiuae/falcon-11B</code></details> |
| `GPTBigCodeForCausalLM` | StarCoder 1, CodeShell | <details><summary><code>bigcode/tiny_starcoder_py</code>, <code>WisdomShell/CodeShell-7B</code></summary><code>inference run -m bigcode/tiny_starcoder_py</code><br><code>inference run -m WisdomShell/CodeShell-7B</code></details> |
| `StableLmForCausalLM` | StableLM | <details><summary><code>stabilityai/stablelm-2-1_6b</code>, <code>stabilityai/stablelm-2-12b</code></summary><code>inference run -m stabilityai/stablelm-2-1_6b</code><br><code>inference run -m stabilityai/stablelm-2-12b</code></details> |
| `XverseForCausalLM` | XVERSE | <details><summary><code>xverse/XVERSE-7B-Chat</code>, <code>xverse/XVERSE-13B-Chat</code></summary><code>inference run -m xverse/XVERSE-7B-Chat</code><br><code>inference run -m xverse/XVERSE-13B-Chat</code></details> |
| `OrionForCausalLM` | Orion | <details><summary><code>OrionStarAI/Orion-14B-Chat</code></summary><code>inference run -m OrionStarAI/Orion-14B-Chat</code></details> |
| `GrokForCausalLM` | Grok 1 | <details><summary><code>keyfan/grok-1-hf</code></summary><code>inference run -m keyfan/grok-1-hf</code></details> |
| `NemotronForCausalLM` | Nemotron 4, Minitron | <details><summary><code>nvidia/Minitron-4B-Base</code></summary><code>inference run -m nvidia/Minitron-4B-Base</code></details> |
| `DbrxForCausalLM` | DBRX | <details><summary><code>databricks/dbrx-instruct</code></summary><code>inference run -m databricks/dbrx-instruct</code></details> |
| `ArcticForCausalLM` | Snowflake Arctic | <details><summary><code>Snowflake/snowflake-arctic-instruct</code></summary><code>inference run -m Snowflake/snowflake-arctic-instruct</code></details> |
| `TalkieForCausalLM` | Talkie | <details><summary><code>lewtun/talkie-1930-13b-it-hf</code></summary><code>inference run -m lewtun/talkie-1930-13b-it-hf</code></details> |
| `OpenELMForCausalLM` | OpenELM | <details><summary><code>apple/OpenELM-270M</code></summary><code>inference run -m apple/OpenELM-270M</code></details> |
| `DeciLMForCausalLM` | DeciLM, Nemotron NAS | <details><summary><code>Deci/DeciLM-7B</code></summary><code>inference run -m Deci/DeciLM-7B</code></details> |
| `PLMForCausalLM` | PLM | <details><summary><code>PLM-Team/PLM-1.8B-Instruct</code></summary><code>inference run -m PLM-Team/PLM-1.8B-Instruct</code></details> |
| `HrmTextForCausalLM` | HRM-Text | <details><summary><code>danish-foundation-models/DFM-Mimir</code></summary><code>inference run -m danish-foundation-models/DFM-Mimir</code></details> |
| `MaincoderForCausalLM` | Maincoder | <details><summary><code>Maincode/Maincoder-1B</code></summary><code>inference run -m Maincode/Maincoder-1B</code></details> |
| `MaionCoderForCausalLM` | MAI-Code-1.1-Flash | No published example |
| `ChatGLMModel` | ChatGLM 2 and 3, GLM-4 9B (`THUDM/glm-4-9b-chat`) | <details><summary><code>THUDM/chatglm3-6b</code>, <code>THUDM/glm-4-9b-chat</code></summary><code>inference run -m THUDM/chatglm3-6b</code><br><code>inference run -m THUDM/glm-4-9b-chat</code></details> |
| `BaichuanForCausalLM` | Baichuan 1, Baichuan 2 | <details><summary><code>baichuan-inc/Baichuan2-7B-Chat</code></summary><code>inference run -m baichuan-inc/Baichuan2-7B-Chat</code></details> |
| `GPTNeoXForCausalLM` | GPT-NeoX, Pythia | <details><summary><code>EleutherAI/pythia-160m</code></summary><code>inference run -m EleutherAI/pythia-160m</code></details> |
| `FlintForCausalLM` | Flint | <details><summary><code>RecursiveSI/flint</code></summary><code>inference run -m RecursiveSI/flint</code></details> |
| `MellumForCausalLM` | Mellum 2 | <details><summary><code>JetBrains/Mellum2-12B-A2.5B-Instruct</code></summary><code>inference run -m JetBrains/Mellum2-12B-A2.5B-Instruct</code></details> |
| `AionInstructForCausalLM` | Aion 1.0, Relic-Y2K | <details><summary><code>microsoft/Aion-1.0-Instruct-2.3B</code>, <code>GeneralReasoning/Relic-Y2K-20B-Chat</code></summary><code>inference run -m microsoft/Aion-1.0-Instruct-2.3B</code><br><code>inference run -m GeneralReasoning/Relic-Y2K-20B-Chat</code></details> |
| `DomynEdgeForCausalLM` | Domyn Edge | <details><summary><code>domyn/Domyn-Edge-Base</code></summary><code>inference run -m domyn/Domyn-Edge-Base</code></details> |
| `MiniCPM5MoEForCausalLM` | MiniCPM5 MoE | <details><summary><code>openbmb/MiniCPM5-15B-A2.5B</code></summary><code>inference run -m openbmb/MiniCPM5-15B-A2.5B</code></details> |
| `RicursiveForCausalLM` | Ripple | <details><summary><code>ricursiveAI/Ripple-65B-Preview</code></summary><code>inference run -m ricursiveAI/Ripple-65B-Preview</code></details> |
| `Metis16ForCausalLM` | Metis 1.6 | <details><summary><code>Lernex/Metis-1.6-Praxis</code></summary><code>inference run -m Lernex/Metis-1.6-Praxis</code></details> |
| `LimiteForCausalLM` | Limite | <details><summary><code>paradigma-inc/limite-1b-violetto</code></summary><code>inference run -m paradigma-inc/limite-1b-violetto</code></details> |
| `QuarkForCausalLM` | Quark | <details><summary><code>empero-ai/Quark-150M-128K-Base</code></summary><code>inference run -m empero-ai/Quark-150M-128K-Base</code></details> |
| `ZayaForCausalLM` | ZAYA1 | <details><summary><code>Zyphra/ZAYA1-8B</code></summary><code>inference run -m Zyphra/ZAYA1-8B</code></details> |
| `K2HorizonForCausalLM` | K2 Horizon | <details><summary><code>IFM/K2-Horizon-7B</code></summary><code>inference run -m IFM/K2-Horizon-7B</code></details> |
| `PlamoForCausalLM` | PLaMo 1 | <details><summary><code>pfnet/plamo-13b</code></summary><code>inference run -m pfnet/plamo-13b</code></details> |
| `Plamo2ForCausalLM` | PLaMo 2 | <details><summary><code>pfnet/plamo-2-1b</code></summary><code>inference run -m pfnet/plamo-2-1b</code></details> |
| `Plamo3ForCausalLM` | PLaMo 3 | <details><summary><code>pfnet/plamo-3-translate-0.8b</code></summary><code>inference run -m pfnet/plamo-3-translate-0.8b</code></details> |
| `JAISLMHeadModel` | Jais 1 | <details><summary><code>inception42/jais-family-590m</code></summary><code>inference run -m inception42/jais-family-590m</code></details> |
| `BeamForCausalLM` | Beam | <details><summary><code>reflection/Beam-1.0-501B-A23B</code></summary><code>inference run -m reflection/Beam-1.0-501B-A23B</code></details> |
| `MapleForCausalLM` | Maple | <details><summary><code>deepgrove/maple-preview</code></summary><code>inference run -m deepgrove/maple-preview</code></details> |
| `BitnetForCausalLM` | BitNet b1.58 | <details><summary><code>microsoft/bitnet-b1.58-2B-4T</code></summary><code>inference run -m microsoft/bitnet-b1.58-2B-4T</code></details> |
| `DreamModel` | Dream | <details><summary><code>Dream-org/Dream-v0-Instruct-7B</code></summary><code>inference run -m Dream-org/Dream-v0-Instruct-7B</code></details> |
| `LLaDAMoEModel` | LLaDA-MoE | <details><summary><code>inclusionAI/LLaDA-MoE-7B-A1B-Instruct</code></summary><code>inference run -m inclusionAI/LLaDA-MoE-7B-A1B-Instruct</code></details> |
| `RND1` | RND1 | <details><summary><code>radicalnumerics/RND1-Base-0910</code></summary><code>inference run -m radicalnumerics/RND1-Base-0910</code></details> |
| `MiniCPMForCausalLM` | MiniCPM 1, MiniCPM 4 | <details><summary><code>openbmb/MiniCPM4.1-8B</code></summary><code>inference run -m openbmb/MiniCPM4.1-8B</code></details> |
| `MiniCPM3ForCausalLM` | MiniCPM 3 | <details><summary><code>openbmb/MiniCPM3-4B</code></summary><code>inference run -m openbmb/MiniCPM3-4B</code></details> |
| `T5ForConditionalGeneration` | T5, FLAN-T5, mT5, UMT5 | <details><summary><code>google-t5/t5-small</code> (T5), <code>google/flan-t5-small</code> (FLAN-T5), <code>google/mt5-small</code> (mT5), <code>google/umt5-small</code> (UMT5)</summary><code>inference run -m google-t5/t5-small</code><br><code>inference run -m google/flan-t5-small</code><br><code>inference run -m google/mt5-small</code><br><code>inference run -m google/umt5-small</code></details> |

## Multimodal models

| Architecture | Model families | Example |
|---|---|---|
| `Phi3VForCausalLM` | Phi-3.5-Vision | <details><summary><code>microsoft/Phi-3.5-vision-instruct</code></summary><code>inference run -m microsoft/Phi-3.5-vision-instruct</code></details> |
| `Idefics2ForConditionalGeneration` | Idefics2 | <details><summary><code>HuggingFaceM4/idefics2-8b</code></summary><code>inference run -m HuggingFaceM4/idefics2-8b</code></details> |
| `InternVLChatModel` | InternVL 2.5, InternVL 3, InternVL 3.5 | <details><summary><code>OpenGVLab/InternVL3_5-8B</code></summary><code>inference run -m OpenGVLab/InternVL3_5-8B</code></details> |
| `LlavaNextForConditionalGeneration` | LLaVA-NeXT | <details><summary><code>llava-hf/llava-v1.6-mistral-7b-hf</code></summary><code>inference run -m llava-hf/llava-v1.6-mistral-7b-hf</code></details> |
| `LlavaForConditionalGeneration` | LLaVA 1.5 | <details><summary><code>llava-hf/llava-1.5-7b-hf</code></summary><code>inference run -m llava-hf/llava-1.5-7b-hf</code></details> |
| `BailingMoeV3VLForConditionalGeneration` | Ling 3.0 VL | <details><summary><code>inclusionAI/Ling-3.0-flash-VL</code></summary><code>inference run -m inclusionAI/Ling-3.0-flash-VL</code></details> |
| `DeepseekOCRForCausalLM` | DeepSeek-OCR, DeepSeek-OCR-2, Unlimited-OCR | <details><summary><code>deepseek-ai/DeepSeek-OCR</code> (DeepSeek-OCR), <code>deepseek-ai/DeepSeek-OCR-2</code> (DeepSeek-OCR-2), <code>baidu/Unlimited-OCR</code> (Unlimited-OCR)</summary><code>inference run -m deepseek-ai/DeepSeek-OCR</code><br><code>inference run -m deepseek-ai/DeepSeek-OCR-2</code><br><code>inference run -m baidu/Unlimited-OCR</code></details> |
| `Granite4VisionForConditionalGeneration` | Granite 4 Vision | <details><summary><code>ibm-granite/granite-vision-4.1-4b</code></summary><code>inference run -m ibm-granite/granite-vision-4.1-4b</code></details> |
| `Nemotron3_5TranscribeForConditionalGeneration` | Nemotron 3.5 Transcribe | <details><summary><code>nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B</code></summary><code>inference run -m nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B</code></details> |
| `NemotronH_Omni_Reasoning_V3` | Nemotron-H Omni (Nemotron 3.5 Bolt, Nemotron 3.5 Super VL, Nemotron 3 Nano Omni, Nemotron Nano 12B v2 VL) | <details><summary><code>nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16</code>, <code>nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF</code> (GGUF), <code>nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16</code>, <code>ggml-org/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF</code> (GGUF), <code>nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16</code></summary><code>inference run -m nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16</code><br><code>inference run -m nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF</code><br><code>inference run -m nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16</code><br><code>inference run -m ggml-org/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF</code><br><code>inference run -m nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16</code></details> |
| `GraniteSpeechForConditionalGeneration` | Granite Speech, Granite Speech Plus | <details><summary><code>ibm-granite/granite-speech-4.1-2b</code></summary><code>inference run -m ibm-granite/granite-speech-4.1-2b</code></details> |
| `Lfm2VlForConditionalGeneration` | LFM2-VL, LFM2.5-VL | <details><summary><code>LiquidAI/LFM2.5-VL-1.6B</code> (1.6B), <code>LiquidAI/LFM2.5-VL-450M</code> (450M)</summary><code>inference run -m LiquidAI/LFM2.5-VL-1.6B</code><br><code>inference run -m LiquidAI/LFM2.5-VL-450M</code></details> |
| `Lfm3VlForConditionalGeneration` | LFM3-VL, d1-2B (decisions) | <details><summary><code>LiquidAI/LFM3-VL-2B</code></summary><code>inference run -m LiquidAI/LFM3-VL-2B</code></details> |
| `Lfm3AudioForConditionalGeneration` | LFM3-Audio | <details><summary><code>LiquidAI/LFM3-Audio-2B</code></summary><code>inference run -m LiquidAI/LFM3-Audio-2B</code></details> |
| `Lfm3OmniForConditionalGeneration` | LFM3-Omni | <details><summary><code>LiquidAI/LFM3-Omni-2B</code></summary><code>inference run -m LiquidAI/LFM3-Omni-2B</code></details> |
| `Lfm2AudioForConditionalGeneration` | LFM2-Audio, LFM2.5-Audio | <details><summary><code>LiquidAI/LFM2.5-Audio-1.5B</code> (LFM2.5-Audio-1.5B), <code>LiquidAI/LFM2-Audio-1.5B</code> (LFM2-Audio-1.5B)</summary><code>inference run -m LiquidAI/LFM2.5-Audio-1.5B</code><br><code>inference run -m LiquidAI/LFM2-Audio-1.5B</code></details> |
| `DeepseekV4ForCausalLM` | DeepSeek-V4 Vision, DeepSeek-V4.1 | <details><summary><code>deepseek-ai/DeepSeek-V4-Flash-Vision-Exp</code>, <code>deepseek-ai/DeepSeek-V4.1-Flash</code></summary><code>inference run -m deepseek-ai/DeepSeek-V4-Flash-Vision-Exp</code><br><code>inference run -m deepseek-ai/DeepSeek-V4.1-Flash</code></details> |
| `KimiK3ForConditionalGeneration` | Kimi-K3 | <details><summary><code>moonshotai/Kimi-K3</code></summary><code>inference run -m moonshotai/Kimi-K3</code></details> |
| `Inkling2LoopForConditionalGeneration` | Inkling 2 | <details><summary><code>thinkingmachines/Inkling-2-Mini</code></summary><code>inference run -m thinkingmachines/Inkling-2-Mini</code></details> |
| `MllamaForConditionalGeneration` | Llama 3.2 Vision | <details><summary><code>meta-llama/Llama-3.2-11B-Vision-Instruct</code></summary><code>inference run -m meta-llama/Llama-3.2-11B-Vision-Instruct</code></details> |
| `DotsOCRForCausalLM` | dots.ocr | <details><summary><code>dots-studio/dots.ocr</code></summary><code>inference run -m dots-studio/dots.ocr</code></details> |
| `Qwen2VLForConditionalGeneration` | Qwen2-VL | <details><summary><code>Qwen/Qwen2-VL-7B-Instruct</code></summary><code>inference run -m Qwen/Qwen2-VL-7B-Instruct</code></details> |
| `Idefics3ForConditionalGeneration` | Idefics3, SmolVLM | <details><summary><code>HuggingFaceM4/Idefics3-8B-Llama3</code></summary><code>inference run -m HuggingFaceM4/Idefics3-8B-Llama3</code></details> |
| `MiniCPMO` | MiniCPM-o | <details><summary><code>openbmb/MiniCPM-o-2_6</code></summary><code>inference run -m openbmb/MiniCPM-o-2_6</code></details> |
| `MiniCPMV4_6ForConditionalGeneration` | MiniCPM-V 4.6, MiniCPM-V 4.7, MiniCPM-OCR 1.0 | <details><summary><code>openbmb/MiniCPM-V-4.7-35B-A3B</code> (MiniCPM-V-4.7-35B-A3B), <code>openbmb/MiniCPM-V-4.7-1B</code> (MiniCPM-V-4.7-1B)</summary><code>inference run -m openbmb/MiniCPM-V-4.7-35B-A3B</code><br><code>inference run -m openbmb/MiniCPM-V-4.7-1B</code></details> |
| `LightOnOCRForConditionalGeneration` | LightOnOCR | <details><summary><code>lightonai/LightOnOCR-2-1B</code></summary><code>inference run -m lightonai/LightOnOCR-2-1B</code></details> |
| `MageVLForConditionalGeneration` | Mage-VL, Mage-VL-Cowork, LLaVA-OneVision-2 | <details><summary><code>microsoft/Mage-VL</code> (Mage-VL), <code>microsoft/Mage-VL-Cowork</code> (Mage-VL-Cowork)</summary><code>inference run -m microsoft/Mage-VL</code><br><code>inference run -m microsoft/Mage-VL-Cowork</code></details> |
| `JanusForConditionalGeneration` | Janus Pro | <details><summary><code>deepseek-community/Janus-Pro-1B</code></summary><code>inference run -m deepseek-community/Janus-Pro-1B</code></details> |
| `Sarashina2VisionForCausalLM` | Sarashina2-Vision | <details><summary><code>sbintuitions/sarashina2-vision-8b</code></summary><code>inference run -m sbintuitions/sarashina2-vision-8b</code></details> |
| `YoutuVLForConditionalGeneration` | Youtu-VL | <details><summary><code>tencent/Youtu-VL-4B-Instruct</code></summary><code>inference run -m tencent/Youtu-VL-4B-Instruct</code></details> |
| `NEOChatModel` | SenseNova U1 | <details><summary><code>sensenova/SenseNova-U1.5-8B-MoT</code></summary><code>inference run -m sensenova/SenseNova-U1.5-8B-MoT</code></details> |
| `Phi4MMForCausalLM` | Phi-4-multimodal | <details><summary><code>microsoft/Phi-4-multimodal-instruct</code></summary><code>inference run -m microsoft/Phi-4-multimodal-instruct</code></details> |
| `Phi4ForCausalLMV` | Phi-4 Reasoning Vision | <details><summary><code>microsoft/Phi-4-reasoning-vision-15B</code></summary><code>inference run -m microsoft/Phi-4-reasoning-vision-15B</code></details> |
| `Qwen2_5_VLForConditionalGeneration` | Qwen2.5-VL | <details><summary><code>Qwen/Qwen2.5-VL-7B-Instruct</code></summary><code>inference run -m Qwen/Qwen2.5-VL-7B-Instruct</code></details> |
| `Qwen2_5OmniForConditionalGeneration` | Qwen2.5-Omni | <details><summary><code>Qwen/Qwen2.5-Omni-7B</code></summary><code>inference run -m Qwen/Qwen2.5-Omni-7B</code></details> |
| `Exaone4_5_ForConditionalGeneration` | EXAONE 4.5 | <details><summary><code>LGAI-EXAONE/EXAONE-4.5-33B</code></summary><code>inference run -m LGAI-EXAONE/EXAONE-4.5-33B</code></details> |
| `Gemma3ForConditionalGeneration` | Gemma 3 | <details><summary><code>google/gemma-3-12b-it</code></summary><code>inference run -m google/gemma-3-12b-it</code></details> |
| `Mistral3ForConditionalGeneration` | Mistral Small 3 | <details><summary><code>mistralai/Mistral-Small-3.2-24B-Instruct-2506</code></summary><code>inference run -m mistralai/Mistral-Small-3.2-24B-Instruct-2506</code></details> |
| `MistralSmall4ForConditionalGeneration` | Mistral Small 4 | <details><summary><code>mistralai/Mistral-Small-4-119B-2603</code></summary><code>inference run -m mistralai/Mistral-Small-4-119B-2603</code></details> |
| `MistralLarge5ForConditionalGeneration` | NemoChonk | <details><summary><code>mistralai/NemoChonk-Nano-95B-A7B-Preview</code> (Nano 95B), <code>mistralai/NemoChonk-Flash-422B-A24B-Preview</code> (Flash 422B)</summary><code>inference run -m mistralai/NemoChonk-Nano-95B-A7B-Preview</code><br><code>inference run -m mistralai/NemoChonk-Flash-422B-A24B-Preview</code></details> |
| `Llama4ForConditionalGeneration` | Llama 4 | <details><summary><code>meta-llama/Llama-4-Scout-17B-16E-Instruct</code></summary><code>inference run -m meta-llama/Llama-4-Scout-17B-16E-Instruct</code></details> |
| `Gemma3nForConditionalGeneration` | Gemma 3n | <details><summary><code>google/gemma-3n-E4B-it</code></summary><code>inference run -m google/gemma-3n-E4B-it</code></details> |
| `Qwen3VLForConditionalGeneration` | Qwen3-VL | <details><summary><code>Qwen/Qwen3-VL-4B-Instruct</code></summary><code>inference run -m Qwen/Qwen3-VL-4B-Instruct</code></details> |
| `Qwen3VLMoeForConditionalGeneration` | Qwen3-VL MoE | <details><summary><code>Qwen/Qwen3-VL-235B-A22B-Instruct</code></summary><code>inference run -m Qwen/Qwen3-VL-235B-A22B-Instruct</code></details> |
| `Qwen3OmniMoeForConditionalGeneration` | Qwen3-Omni, Clef Omni (decisions) | <details><summary><code>Qwen/Qwen3-Omni-30B-A3B-Instruct</code></summary><code>inference run -m Qwen/Qwen3-Omni-30B-A3B-Instruct</code></details> |
| `Qwen3ASRForConditionalGeneration` | Qwen3-ASR | <details><summary><code>Qwen/Qwen3-ASR-1.7B</code></summary><code>inference run -m Qwen/Qwen3-ASR-1.7B</code></details> |
| `Qwen2AudioForConditionalGeneration` | Qwen2-Audio | <details><summary><code>Qwen/Qwen2-Audio-7B-Instruct</code>, <code>mradermacher/Qwen2-Audio-7B-Instruct-GGUF</code> (GGUF)</summary><code>inference run -m Qwen/Qwen2-Audio-7B-Instruct</code><br><code>inference run -m mradermacher/Qwen2-Audio-7B-Instruct-GGUF</code></details> |
| `AudioFlamingo3ForConditionalGeneration` | Audio Flamingo 3, Music Flamingo | <details><summary><code>nvidia/audio-flamingo-3-hf</code>, <code>mradermacher/music-flamingo-hf-GGUF</code> (GGUF)</summary><code>inference run -m nvidia/audio-flamingo-3-hf</code><br><code>inference run -m mradermacher/music-flamingo-hf-GGUF</code></details> |
| `HiggsAudio3Model` | Higgs Audio v3 STT | <details><summary><code>bosonai/higgs-audio-v3-stt</code>, <code>ggml-org/higgs-audio-v3-stt-GGUF</code> (GGUF)</summary><code>inference run -m bosonai/higgs-audio-v3-stt</code><br><code>inference run -m ggml-org/higgs-audio-v3-stt-GGUF</code></details> |
| `FishOmniModel` | Fish Audio Realtime 1 mini (speech in, text out) | <details><summary><code>fishaudio/realtime1-mini-thinker</code>, <code>ggml-org/Realtime1-Mini-Thinker-GGUF</code> (GGUF)</summary><code>inference run -m fishaudio/realtime1-mini-thinker</code><br><code>inference run -m ggml-org/Realtime1-Mini-Thinker-GGUF</code></details> |
| `VibeVoiceAsrForConditionalGeneration` | VibeVoice-ASR (speaker-attributed, timed transcripts) | <details><summary><code>microsoft/VibeVoice-ASR-HF</code></summary><code>inference run -m microsoft/VibeVoice-ASR-HF</code></details> |
| `Qwen3_5ForConditionalGeneration` | Qwen 3.5, Qwen 3.6, LightOnOCR-3 4B, MiniCPM-OCR-Jev (decisions), Clef (decisions) | <details><summary><code>Qwen/Qwen3.5-27B</code> (3.5), <code>Qwen/Qwen3.6-27B</code> (3.6), <code>lightonai/LightOnOCR-3-4B</code> (LightOnOCR-3-4B)</summary><code>inference run -m Qwen/Qwen3.5-27B</code><br><code>inference run -m Qwen/Qwen3.6-27B</code><br><code>inference run -m lightonai/LightOnOCR-3-4B</code></details> |
| `Qwen3_5MoeForConditionalGeneration` | Qwen 3.5 MoE, Qwen 3.6 MoE | <details><summary><code>Qwen/Qwen3.5-35B-A3B</code> (3.5), <code>Qwen/Qwen3.6-35B-A3B</code> (3.6)</summary><code>inference run -m Qwen/Qwen3.5-35B-A3B</code><br><code>inference run -m Qwen/Qwen3.6-35B-A3B</code></details> |
| `Qwen4ExpForConditionalGeneration` | Qwen3.8-Flash-Next, Qwen4 MoE | <details><summary><code>Qwen/Qwen4-35B-A3B</code> (Qwen4), <code>Qwen/Qwen3.8-Flash-Next</code></summary><code>inference run -m Qwen/Qwen4-35B-A3B</code><br><code>inference run -m Qwen/Qwen3.8-Flash-Next</code></details> |
| `VoxtralRealtimeForConditionalGeneration` | Voxtral Realtime | <details><summary><code>mistralai/Voxtral-Mini-4B-Realtime-2602</code></summary><code>inference run -m mistralai/Voxtral-Mini-4B-Realtime-2602</code></details> |
| `VoxtralForConditionalGeneration` | Voxtral Mini, Voxtral Small | <details><summary><code>mistralai/Voxtral-Mini-3B-2507</code> (Mini 3B), <code>mistralai/Voxtral-Small-24B-2507</code> (Small 24B)</summary><code>inference run -m mistralai/Voxtral-Mini-3B-2507</code><br><code>inference run -m mistralai/Voxtral-Small-24B-2507</code></details> |
| `MERaLiON2ForConditionalGeneration` | MERaLiON-2 | <details><summary><code>MERaLiON/MERaLiON-2-3B</code>, <code>MERaLiON/MERaLiON-2-3B-GGUF</code> (GGUF)</summary><code>inference run -m MERaLiON/MERaLiON-2-3B</code><br><code>inference run -m MERaLiON/MERaLiON-2-3B-GGUF</code></details> |
| `UltravoxModel` | Ultravox | <details><summary><code>fixie-ai/ultravox-v0_5-llama-3_2-1b</code>, <code>ggml-org/ultravox-v0_5-llama-3_2-1b-GGUF</code> (GGUF)</summary><code>inference run -m fixie-ai/ultravox-v0_5-llama-3_2-1b</code><br><code>inference run -m ggml-org/ultravox-v0_5-llama-3_2-1b-GGUF</code></details> |
| `GlmAsrForConditionalGeneration` | GLM-ASR | <details><summary><code>zai-org/GLM-ASR-Nano-2512</code>, <code>concedo/GLM-ASR-Nano-2512-GGUF</code> (GGUF)</summary><code>inference run -m zai-org/GLM-ASR-Nano-2512</code><br><code>inference run -m concedo/GLM-ASR-Nano-2512-GGUF</code></details> |
| `Gemma4ForConditionalGeneration` | Gemma 4 | <details><summary><code>google/gemma-4-E4B-it</code> (E4B), <code>google/gemma-4-26B-A4B-it</code> (26B-A4B MoE), <code>google/gemma-4-31B-it</code> (31B dense)</summary><code>inference run -m google/gemma-4-E4B-it</code><br><code>inference run -m google/gemma-4-26B-A4B-it</code><br><code>inference run -m google/gemma-4-31B-it</code></details> |
| `MuseGlimmerForConditionalGeneration` | Muse Glimmer | <details><summary><code>meta-models/Muse-Glimmer-30B</code></summary><code>inference run -m meta-models/Muse-Glimmer-30B</code></details> |
| `MuseSparkForConditionalGeneration` | Muse Spark | <details><summary><code>meta-models/Muse-Spark-Open-816B-A42B</code></summary><code>inference run -m meta-models/Muse-Spark-Open-816B-A42B</code></details> |
| `DiffusionGemmaForBlockDiffusion` | DiffusionGemma | <details><summary><code>google/diffusiongemma-26B-A4B-it</code></summary><code>inference run -m google/diffusiongemma-26B-A4B-it</code></details> |
| `PaddleOCRVLForConditionalGeneration` | PaddleOCR-VL 1.5, PaddleOCR-VL 1.6, PaddleOCR-VL 1.8 | <details><summary><code>PaddlePaddle/PaddleOCR-VL-1.8</code> (1.8), <code>PaddlePaddle/PaddleOCR-VL-1.6</code> (1.6), <code>PaddlePaddle/PaddleOCR-VL-1.5</code> (1.5)</summary><code>inference run -m PaddlePaddle/PaddleOCR-VL-1.8</code><br><code>inference run -m PaddlePaddle/PaddleOCR-VL-1.6</code><br><code>inference run -m PaddlePaddle/PaddleOCR-VL-1.5</code></details> |
| `KimiVLForConditionalGeneration` | Kimi-VL | <details><summary><code>moonshotai/Kimi-VL-A3B-Instruct</code> (Instruct), <code>moonshotai/Kimi-VL-A3B-Thinking-2506</code> (Thinking)</summary><code>inference run -m moonshotai/Kimi-VL-A3B-Instruct</code><br><code>inference run -m moonshotai/Kimi-VL-A3B-Thinking-2506</code></details> |
| `KimiK25ForConditionalGeneration` | Kimi K2.5 | <details><summary><code>moonshotai/Kimi-K2.5</code></summary><code>inference run -m moonshotai/Kimi-K2.5</code></details> |
| `Glm4vForConditionalGeneration` | GLM-4.1V, GLM-4.6V-Flash, GLM-OCR | <details><summary><code>zai-org/GLM-4.1V-9B-Thinking</code> (4.1V), <code>zai-org/GLM-4.6V-Flash</code> (4.6V-Flash), <code>zai-org/GLM-OCR</code> (OCR)</summary><code>inference run -m zai-org/GLM-4.1V-9B-Thinking</code><br><code>inference run -m zai-org/GLM-4.6V-Flash</code><br><code>inference run -m zai-org/GLM-OCR</code></details> |
| `Glm4vMoeForConditionalGeneration` | GLM-4.5V, GLM-4.6V | <details><summary><code>zai-org/GLM-4.5V</code> (4.5V), <code>zai-org/GLM-4.6V</code> (4.6V)</summary><code>inference run -m zai-org/GLM-4.5V</code><br><code>inference run -m zai-org/GLM-4.6V</code></details> |
| `Glm5vForConditionalGeneration` | GLM-5V | <details><summary><code>baseten/GLM-5.2-Vision-FP8</code></summary><code>inference run -m baseten/GLM-5.2-Vision-FP8</code></details> |
| `Glm5NextForConditionalGeneration` | GLM-5.3-Flash | <details><summary><code>zai-org/GLM-5.3-Flash</code></summary><code>inference run -m zai-org/GLM-5.3-Flash</code></details> |
| `Cohere2VisionForConditionalGeneration` | Command A Vision | <details><summary><code>CohereLabs/command-a-vision-07-2025</code></summary><code>inference run -m CohereLabs/command-a-vision-07-2025</code></details> |
| `Step3p7ForConditionalGeneration` | Step-3.7-Flash | <details><summary><code>stepfun-ai/Step-3.7-Flash</code></summary><code>inference run -m stepfun-ai/Step-3.7-Flash</code></details> |
| `StepVLForConditionalGeneration` | Step3-VL | <details><summary><code>stepfun-ai/Step3-VL-10B</code></summary><code>inference run -m stepfun-ai/Step3-VL-10B</code></details> |
| `Dots3NoteForCausalLM` | dots3-note | <details><summary><code>dots-studio/dots3-note-prev</code></summary><code>inference run -m dots-studio/dots3-note-prev</code></details> |
| `MiMoV2ForCausalLM` | MiMo-V2.5, MiMo-V2.6 | <details><summary><code>XiaomiMiMo/MiMo-V2.5</code>, <code>XiaomiMiMo/MiMo-V2.6-Flash-RL</code></summary><code>inference run -m XiaomiMiMo/MiMo-V2.5</code><br><code>inference run -m XiaomiMiMo/MiMo-V2.6-Flash-RL</code></details> |
| `HunYuanVLForConditionalGeneration` | HunyuanVL, HunyuanOCR | <details><summary><code>tencent/HunyuanOCR</code></summary><code>inference run -m tencent/HunyuanOCR</code></details> |
| `HYV4FlashForConditionalGeneration` | Hy4-flash | <details><summary><code>tencent/Hy4-flash</code>, <code>tencent/Hy4.1-flash</code></summary><code>inference run -m tencent/Hy4-flash</code><br><code>inference run -m tencent/Hy4.1-flash</code></details> |
| `MiniMaxM3SparseForConditionalGeneration` | MiniMax-M3 | <details><summary><code>MiniMaxAI/MiniMax-M3</code></summary><code>inference run -m MiniMaxAI/MiniMax-M3</code></details> |

## Image generation

| Architecture | Model families | Example |
|---|---|---|
| `Flux` | FLUX.1 | <details><summary><code>black-forest-labs/FLUX.1-schnell</code></summary><code>inference run -m black-forest-labs/FLUX.1-schnell</code></details> |
| `FluxOffloaded` | FLUX.1 (offloaded) | <details><summary><code>black-forest-labs/FLUX.1-schnell</code></summary><code>inference run -m black-forest-labs/FLUX.1-schnell</code></details> |
| `HiDreamO1` | HiDream-O1-Image | <details><summary><code>HiDream-ai/HiDream-O1-Image</code></summary><code>inference run -m HiDream-ai/HiDream-O1-Image</code></details> |
| `HiDreamO1Dev` | HiDream-O1-Image-Dev | <details><summary><code>HiDream-ai/HiDream-O1-Image-Dev</code></summary><code>inference run -m HiDream-ai/HiDream-O1-Image-Dev</code></details> |
| `Ideogram46` | Ideogram 4.6 | <details><summary><code>ideogram-ai/Ideogram-4.6-dev</code>, <code>ideogram-ai/Ideogram-4.6-dev-Comfy</code></summary><code>inference run -m ideogram-ai/Ideogram-4.6-dev</code><br><code>inference run -m ideogram-ai/Ideogram-4.6-dev-Comfy</code></details> |
| `Ideogram46Int8` | Ideogram 4.6 (INT8-convrot) | <details><summary><code>ideogram-ai/Ideogram-4.6-dev-Comfy</code></summary><code>inference run -m ideogram-ai/Ideogram-4.6-dev-Comfy</code></details> |

## Speech

| Architecture | Model families | Example |
|---|---|---|
| `Dia` | Dia | <details><summary><code>nari-labs/Dia-1.6B</code></summary><code>inference run -m nari-labs/Dia-1.6B</code></details> |
| `Kokoro` | Kokoro | <details><summary><code>hexgrad/Kokoro-82M</code></summary><code>inference run -m hexgrad/Kokoro-82M</code></details> |
| `Qwen3Tts` | Qwen3-TTS | <details><summary><code>Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice</code></summary><code>inference run -m Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice</code></details> |
| `PocketTts` | Pocket TTS, Phonon | <details><summary><code>kyutai/pocket-tts-without-voice-cloning</code>, <code>gradium/phonon-31m-en</code></summary><code>inference run -m kyutai/pocket-tts-without-voice-cloning</code><br><code>inference run -m gradium/phonon-31m-en</code></details> |
| `OmniVoice` | OmniVoice | <details><summary><code>k2-fsa/OmniVoice</code></summary><code>inference run -m k2-fsa/OmniVoice</code></details> |
| `Chatterbox` | Chatterbox | <details><summary><code>ResembleAI/chatterbox</code>, <code>ResembleAI/chatterbox-turbo</code>, <code>ResembleAI/chatterbox-nano</code>, <code>ResembleAI/chatterbox-flash</code></summary><code>inference run -m ResembleAI/chatterbox</code><br><code>inference run -m ResembleAI/chatterbox-turbo</code><br><code>inference run -m ResembleAI/chatterbox-nano</code><br><code>inference run -m ResembleAI/chatterbox-flash</code></details> |
| `OuteTts` | OuteTTS | <details><summary><code>OuteAI/OuteTTS-0.3-500M</code></summary><code>inference run -m OuteAI/OuteTTS-0.3-500M</code></details> |
| `VoxCpm2` | VoxCPM2 | <details><summary><code>openbmb/VoxCPM2</code></summary><code>inference run -m openbmb/VoxCPM2</code></details> |
| `Zonos3` | ZONOS3-Mini | <details><summary><code>Zyphra/ZONOS3-Mini</code></summary><code>inference run -m Zyphra/ZONOS3-Mini</code></details> |
| `FishS2` | Fish Audio S2 Pro | <details><summary><code>fishaudio/s2-pro</code></summary><code>inference run -m fishaudio/s2-pro</code></details> |
| `Drama3` | Fish Audio Drama 3 | <details><summary><code>ggml-org/drama-3-GGUF</code></summary><code>inference run -m ggml-org/drama-3-GGUF</code></details> |
| `Lfm2Audio` | LFM2-Audio, LFM2.5-Audio, LFM3-Audio, LFM3-Omni | <details><summary><code>LiquidAI/LFM2.5-Audio-1.5B</code>, <code>LiquidAI/LFM2-Audio-1.5B</code>, <code>LiquidAI/LFM3-Audio-2B</code>, <code>LiquidAI/LFM3-Omni-2B</code></summary><code>inference run -m LiquidAI/LFM2.5-Audio-1.5B</code><br><code>inference run -m LiquidAI/LFM2-Audio-1.5B</code><br><code>inference run -m LiquidAI/LFM3-Audio-2B</code><br><code>inference run -m LiquidAI/LFM3-Omni-2B</code></details> |

## Music

| Architecture | Model families | Example |
|---|---|---|
| `Yue2` | YuE2 | <details><summary><code>m-a-p/YuE2-3B</code></summary><code>inference run -m m-a-p/YuE2-3B</code></details> |
| `MiniMaxMusic3` | MiniMax-Music3 | <details><summary><code>MiniMaxAI/MiniMax-Music3</code></summary><code>inference run -m MiniMaxAI/MiniMax-Music3</code></details> |

## Transcription

| Architecture | Model families | Example |
|---|---|---|
| `Parakeet` | Parakeet (CTC, RNN-T, TDT), Nemotron streaming ASR (English, and 3.5 multilingual), FastConformer hybrid RNN-T/CTC (`.nemo`), IndicConformer (22 Indian languages, `.nemo`) | <details><summary><code>nvidia/parakeet-tdt-0.6b-v3</code>, <code>nvidia/nemotron-speech-streaming-en-0.6b</code>, <code>nvidia/nemotron-3.5-asr-streaming-0.6b</code>, <code>nvidia/stt_en_fastconformer_hybrid_large_pc</code>, <code>ai4bharat/IndicConformer</code></summary><code>inference run -m nvidia/parakeet-tdt-0.6b-v3</code><br><code>inference run -m nvidia/nemotron-speech-streaming-en-0.6b</code><br><code>inference run -m nvidia/nemotron-3.5-asr-streaming-0.6b</code><br><code>inference run -m nvidia/stt_en_fastconformer_hybrid_large_pc</code><br><code>inference run -m ai4bharat/IndicConformer</code></details> |
| `Whisper` | Whisper (large-v3-turbo, large-v3, tiny to large, `.en`) | <details><summary><code>openai/whisper-large-v3-turbo</code>, <code>openai/whisper-small</code></summary><code>inference run -m openai/whisper-large-v3-turbo</code><br><code>inference run -m openai/whisper-small</code></details> |
| `CohereAsr` | Cohere Transcribe (14 languages, named per request) | <details><summary><code>CohereLabs/cohere-transcribe-03-2026</code></summary><code>inference run -m CohereLabs/cohere-transcribe-03-2026</code></details> |
| `CohereAsrV2` | Cohere Transcribe 2.0 (2B, nano; 14 languages, word times) | <details><summary><code>CohereLabs/cohere-transcribe-2.0</code>, <code>CohereLabs/cohere-transcribe-2.0-nano</code></summary><code>inference run -m CohereLabs/cohere-transcribe-2.0</code><br><code>inference run -m CohereLabs/cohere-transcribe-2.0-nano</code></details> |
| `VibeVoiceStreaming` | VibeVoice-ASR Streaming (1.5B, 7B; speaker turns as audio arrives) | <details><summary><code>microsoft/VibeVoice-ASR-Streaming-1.5B</code>, <code>microsoft/VibeVoice-ASR-Streaming-7B</code></summary><code>inference run -m microsoft/VibeVoice-ASR-Streaming-1.5B</code><br><code>inference run -m microsoft/VibeVoice-ASR-Streaming-7B</code></details> |
| `Hibiki` | Hibiki (French speech to English text and speech, GGUF) | <details><summary><code>ggml-org/hibiki-1b-GGUF</code></summary><code>inference run --format gguf -m ggml-org/hibiki-1b-GGUF -f hibiki-1b-BF16.gguf</code></details> |
| `TinyAsr` | TinyASR (Zipformer2 / Zapformer, 75 languages, streaming, `.tzf.gz` or safetensors) | <details><summary><code>TelegramMessenger/TinyASR</code></summary><code>inference run -m TelegramMessenger/TinyASR</code></details> |

## Diarization

| Architecture | Model families | Example |
|---|---|---|
| `Nemotron3` | Nemotron-3 Diarization (streaming Sortformer) | <details><summary><code>nvidia/Nemotron-3-Diarization</code></summary><code>inference run -m nvidia/Nemotron-3-Diarization</code></details> |
| `Sortformer` | Streaming Sortformer v2 (`.nemo`) | <details><summary><code>nvidia/diar_streaming_sortformer_4spk-v2.1</code></summary><code>inference run -m nvidia/diar_streaming_sortformer_4spk-v2.1</code></details> |

## Embedding

| Architecture | Model families | Example |
|---|---|---|
| `Gemma3TextModel` | EmbeddingGemma | <details><summary><code>google/embeddinggemma-300m</code></summary><code>inference run -m google/embeddinggemma-300m</code></details> |
| `EmbeddingGemma2Model` | EmbeddingGemma 2 | <details><summary><code>google/embeddinggemma-2</code></summary><code>inference run -m google/embeddinggemma-2</code></details> |
| `Qwen3ForCausalLM` | Qwen3 Embedding, Jina Embeddings v5 | <details><summary><code>Qwen/Qwen3-Embedding-0.6B</code></summary><code>inference run -m Qwen/Qwen3-Embedding-0.6B</code></details> |
| `BertModel` | BERT, RoBERTa, XLM-RoBERTa, CamemBERT, DistilBERT, Jina BERT v2 | <details><summary><code>sentence-transformers/all-MiniLM-L6-v2</code></summary><code>inference run -m sentence-transformers/all-MiniLM-L6-v2</code></details> |
| `NomicBertModel` | Nomic Embed, Nomic Embed MoE | <details><summary><code>nomic-ai/nomic-embed-text-v1.5</code></summary><code>inference run -m nomic-ai/nomic-embed-text-v1.5</code></details> |
| `ModernBertModel` | ModernBERT | <details><summary><code>ibm-granite/granite-embedding-english-r2</code></summary><code>inference run -m ibm-granite/granite-embedding-english-r2</code></details> |
| `NeoBERT` | NeoBERT | <details><summary><code>chandar-lab/NeoBERT</code></summary><code>inference run -m chandar-lab/NeoBERT</code></details> |
| `LlamaBidirectionalModel` | EuroBERT, Llama bidirectional, Jina Embeddings v5 nano | <details><summary><code>nvidia/llama-embed-nemotron-8b</code></summary><code>inference run -m nvidia/llama-embed-nemotron-8b</code></details> |
| `ModernBertDecisionModel` | Laya, Julia-1 | <details><summary><code>convaiinnovations/laya</code></summary><code>inference run -m convaiinnovations/laya</code></details> |
| `Lfm2DecisionModel` | d1-omni | <details><summary><code>LiquidAI/d1-omni-600M-GGUF</code></summary><code>inference run -m LiquidAI/d1-omni-600M-GGUF</code></details> |
| `Lfm2BidirectionalModel` | LFM2.5-Embedding, LFM2.5-Encoder | <details><summary><code>LiquidAI/LFM2.5-Embedding-350M</code> (LFM2.5-Embedding-350M), <code>LiquidAI/LFM2.5-Encoder-350M</code> (LFM2.5-Encoder-350M)</summary><code>inference run -m LiquidAI/LFM2.5-Embedding-350M</code><br><code>inference run -m LiquidAI/LFM2.5-Encoder-350M</code></details> |
| `T5EncoderModel` | Sentence-T5 | <details><summary><code>sentence-transformers/sentence-t5-base</code></summary><code>inference run -m sentence-transformers/sentence-t5-base</code></details> |

## Format and quantization notes

Text, multimodal, speech, and embedding models support ISQ at load time. Diffusion models (FLUX) do not; they load at native precision. See [GGUF support](/reference/gguf-support/) for GGUF compatibility; availability of [UQFF](/reference/uqff-format/), GPTQ, and AWQ artifacts varies by model on Hugging Face.

## Speculative decoding

| Mode | Target architecture | Assistant checkpoint family | Guide |
|---|---|---|---|
| MTP | `Gemma4` | Gemma 4 assistant checkpoints, PagedAttention required | [Speculative decoding (MTP)](/guides/perf/speculative-decoding/) |
| MTP | `Qwen3_5`, `Qwen3_5Moe`, `Qwen3.8` | Built-in `mtp.*` head (`--mtp`), PagedAttention required | [Speculative decoding (MTP)](/guides/perf/speculative-decoding/) |
| MTP | `Ernie4_5_MoeForCausalLM` | Built-in `mtp_*` layer (`--mtp`), PagedAttention required | [Speculative decoding (MTP)](/guides/perf/speculative-decoding/) |
| MTP | `BailingMoeV3ForCausalLM`, `BailingMoeV3VLForConditionalGeneration` | Built-in layer after the stack's (`--mtp`), PagedAttention required | [Speculative decoding (MTP)](/guides/perf/speculative-decoding/) |
| DSpark | `DeepseekV4ForCausalLM` | Built-in `mtp.*` drafter (`--mtp`), PagedAttention required | [Speculative decoding (DSpark)](/guides/perf/speculative-decoding/) |
| DFlash | `HunYuanVLForConditionalGeneration` | The checkpoint's `dflash/` directory (`--mtp-model`), PagedAttention required | [Speculative decoding (DFlash)](/guides/perf/speculative-decoding/) |
| DFlash / DSpark / DSpine | `Qwen3_5`, `Qwen3_5Moe`, `Qwen3.8` | DFlash, DFlash 2, DSpark and DSpine drafters (`--mtp-model`), PagedAttention required | [Speculative decoding (DFlash)](/guides/perf/speculative-decoding/) |
| DSpark | `Cohere2MoeForCausalLM`, `Spark2_5ForCausalLM` | DSpark drafters (`--mtp-model`), PagedAttention required | [Speculative decoding (DSpark)](/guides/perf/speculative-decoding/) |
| LiLiCorr | `NemotronHForCausalLM` (Bolt) | LiLiCorr drafters (`--mtp-model`), PagedAttention required | [Speculative decoding (LiLiCorr)](/guides/perf/speculative-decoding/) |
