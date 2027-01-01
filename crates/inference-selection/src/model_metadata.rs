//! Static per-architecture metadata powering the supported-models reference.
//! One architecture often serves several brand names (Qwen 3.5/3.6, LFM2/LFM2.5);
//! `families` carries those names while the loader enum stays the machine-matchable key.
//! `supported_models_matches_committed` keeps docs/.../reference/supported-models.md in sync;
//! refresh with `cargo test -p inference-selection regenerate_supported_models -- --ignored`.

use std::fmt::Write as _;

use strum::IntoEnumIterator;

use inference_core::SupportedModality;
use inference_core::{DiarizationLoaderType, SpeechLoaderType, TranscriptionLoaderType};
use inference_core::{
    DiffusionLoaderType, EmbeddingLoaderType, MultimodalLoaderType, NormalLoaderType,
};

use SupportedModality::{Audio, Embedding, Text, Video, Vision};

#[derive(Clone, Copy)]
pub struct ModelExample {
    pub repo: &'static str,
    pub label: &'static str,
    /// The file of a repository that holds GGUFs.
    gguf: Option<&'static str>,
}

// A macro so each call expands to a struct literal, which const-promotes to `&'static`
// (a `const fn` call in an `&[..]` literal would not promote).
macro_rules! ex {
    ($repo:expr) => {
        ModelExample {
            repo: $repo,
            label: "",
            gguf: None,
        }
    };
    ($repo:expr, gguf: $file:expr) => {
        ModelExample {
            repo: $repo,
            label: "",
            gguf: Some($file),
        }
    };
    ($repo:expr, $label:expr) => {
        ModelExample {
            repo: $repo,
            label: $label,
            gguf: None,
        }
    };
}

const NEMOCHONK_REPOS: &[ModelExample] = &[
    ex!("mistralai/NemoChonk-Nano-95B-A7B-Preview", "Nano 95B"),
    ex!("mistralai/NemoChonk-Flash-422B-A24B-Preview", "Flash 422B"),
];

trait SupportedArch {
    fn arch_metadata(&self) -> ArchMetadata;

    /// False for a model known not to work with its published checkpoint; the page leaves it out.
    fn is_listed(&self) -> bool {
        true
    }
}

pub struct ArchMetadata {
    pub families: &'static [&'static str],
    pub modalities: &'static [SupportedModality],
    pub examples: &'static [ModelExample],
}

impl SupportedArch for NormalLoaderType {
    fn is_listed(&self) -> bool {
        !matches!(self, Self::Mistral4 | Self::Chameleon | Self::Dots3Note)
    }

    fn arch_metadata(&self) -> ArchMetadata {
        let m = &[Text][..];
        match self {
            Self::Mistral => ArchMetadata {
                families: &["Mistral", "Nemotron 3.5 Decision"],
                modalities: m,
                examples: &[
                    ex!("mistralai/Mistral-7B-Instruct-v0.3"),
                    ex!("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"),
                ],
            },
            Self::Gemma => ArchMetadata {
                families: &["Gemma"],
                modalities: m,
                examples: &[ex!("google/gemma-7b-it")],
            },
            Self::Mixtral => ArchMetadata {
                families: &["Mixtral"],
                modalities: m,
                examples: &[ex!("mistralai/Mixtral-8x7B-Instruct-v0.1")],
            },
            Self::Llama => ArchMetadata {
                families: &["Llama 2", "Llama 3.x", "IQuest-Coder", "openPangu Embedded"],
                modalities: m,
                examples: &[
                    ex!("meta-llama/Llama-3.1-8B-Instruct"),
                    ex!("IQuestLab/IQuest-Coder-V1-14B-Thinking"),
                    ex!("FreedomIntelligence/openPangu-Embedded-1B-V1.1"),
                ],
            },
            Self::Phi2 => ArchMetadata {
                families: &["Phi-2"],
                modalities: m,
                examples: &[ex!("microsoft/phi-2")],
            },
            Self::Phi3 => ArchMetadata {
                families: &["Phi-3", "Phi-3.5"],
                modalities: m,
                examples: &[ex!("microsoft/Phi-3-medium-4k-instruct")],
            },
            Self::Ernie4_5 => ArchMetadata {
                families: &["ERNIE 4.5"],
                modalities: m,
                examples: &[ex!("baidu/ERNIE-4.5-0.3B-PT")],
            },
            Self::Ernie4_5Moe => ArchMetadata {
                families: &["ERNIE 4.5 MoE"],
                modalities: m,
                examples: &[ex!("baidu/ERNIE-4.5-21B-A3B-PT")],
            },
            Self::Qwen => ArchMetadata {
                families: &["Qwen"],
                modalities: m,
                examples: &[ex!("Qwen/Qwen-7B-Chat")],
            },
            Self::Qwen2 => ArchMetadata {
                families: &["Qwen2", "Qwen2.5", "KORMo"],
                modalities: m,
                examples: &[
                    ex!("Qwen/Qwen2.5-7B-Instruct", "2.5"),
                    ex!("Qwen/Qwen2-7B-Instruct", "2"),
                    ex!("KORMo-Team/KORMo-10B-base", "KORMo"),
                ],
            },
            Self::Qwen2Moe => ArchMetadata {
                families: &["Qwen1.5-MoE", "Qwen2-MoE"],
                modalities: m,
                examples: &[
                    ex!("Qwen/Qwen2-57B-A14B-Instruct", "2"),
                    ex!("Qwen/Qwen1.5-MoE-A2.7B-Chat", "1.5"),
                ],
            },
            Self::Gemma2 => ArchMetadata {
                families: &["Gemma 2"],
                modalities: m,
                examples: &[ex!("google/gemma-2-9b-it")],
            },
            Self::Starcoder2 => ArchMetadata {
                families: &["Starcoder2"],
                modalities: m,
                examples: &[ex!("bigcode/starcoder2-7b")],
            },
            Self::Phi3_5MoE => ArchMetadata {
                families: &["Phi-3.5-MoE"],
                modalities: m,
                examples: &[ex!("microsoft/Phi-3.5-MoE-instruct")],
            },
            Self::BailingMoeV3 => ArchMetadata {
                families: &["Ling 3.0"],
                modalities: m,
                examples: &[ex!("inclusionAI/Ling-3.0-tiny")],
            },
            Self::Dots3Note => ArchMetadata {
                families: &["dots3-note"],
                modalities: m,
                examples: &[ex!("dots-studio/dots3-note-prev")],
            },
            Self::DeepSeekV2 => ArchMetadata {
                families: &["DeepSeek-V2"],
                modalities: m,
                examples: &[ex!("deepseek-ai/DeepSeek-V2-Chat")],
            },
            Self::Mistral4 => ArchMetadata {
                families: &["Mistral 4", "Mistral Small 4"],
                modalities: m,
                examples: &[ex!("mistralai/Mistral-Small-4-119B-2603")],
            },
            Self::MistralLarge4 => ArchMetadata {
                families: &["Mistral Large 4"],
                modalities: m,
                examples: &[ex!("mistralai/Mistral-Large-4")],
            },
            Self::NemoChonk => ArchMetadata {
                families: &["NemoChonk"],
                modalities: m,
                examples: NEMOCHONK_REPOS,
            },
            Self::DeepSeekV3 => ArchMetadata {
                families: &["DeepSeek-V3", "DeepSeek-R1"],
                modalities: m,
                examples: &[
                    ex!("deepseek-ai/DeepSeek-V3", "V3"),
                    ex!("deepseek-ai/DeepSeek-R1", "R1"),
                ],
            },
            Self::DeepSeekV32 => ArchMetadata {
                families: &["DeepSeek-V3.2"],
                modalities: m,
                examples: &[ex!("deepseek-ai/DeepSeek-V3.2-Exp")],
            },
            Self::DeepSeekV4 => ArchMetadata {
                families: &["DeepSeek-V4", "DeepSeek-V4.1 (text)"],
                modalities: m,
                examples: &[
                    ex!("deepseek-ai/DeepSeek-V4-Flash", "DeepSeek-V4-Flash"),
                    ex!("deepseek-ai/DeepSeek-V4-Pro", "DeepSeek-V4-Pro"),
                    ex!(
                        "deepseek-ai/DeepSeek-V4-Flash-DSpark",
                        "DeepSeek-V4-Flash-DSpark"
                    ),
                ],
            },
            Self::Qwen3 => ArchMetadata {
                families: &["Qwen3"],
                modalities: m,
                examples: &[ex!("Qwen/Qwen3-4B")],
            },
            Self::GLM4 => ArchMetadata {
                families: &["GLM-4"],
                modalities: m,
                examples: &[ex!("zai-org/GLM-4-32B-0414")],
            },
            Self::GLM4MoeLite => ArchMetadata {
                families: &["GLM-4.7-Flash"],
                modalities: m,
                examples: &[ex!("zai-org/GLM-4.7-Flash")],
            },
            Self::GLM4Moe => ArchMetadata {
                families: &["GLM-4.7", "Solar Open"],
                modalities: m,
                examples: &[
                    ex!("zai-org/GLM-4.7"),
                    ex!("upstage/Solar-Open-100B", "Solar Open"),
                ],
            },
            Self::GlmMoeDsa => ArchMetadata {
                families: &["GLM-5"],
                modalities: m,
                examples: &[
                    ex!("zai-org/GLM-5", "GLM-5"),
                    ex!("zai-org/GLM-5.3", "GLM-5.3"),
                ],
            },
            Self::GlmLoop => ArchMetadata {
                families: &["GLM-5.4"],
                modalities: m,
                examples: &[ex!("zai-org/GLM-5.4-BF16")],
            },
            Self::Glm5Next => ArchMetadata {
                families: &["GLM-5.3-Flash"],
                modalities: m,
                examples: &[ex!("zai-org/GLM-5.3-Flash")],
            },
            Self::Dots1 => ArchMetadata {
                families: &["dots.llm1"],
                modalities: m,
                examples: &[ex!("dots-studio/dots.llm1.inst")],
            },
            Self::Qwen3Moe => ArchMetadata {
                families: &["Qwen3 MoE"],
                modalities: m,
                examples: &[ex!("Qwen/Qwen3-30B-A3B")],
            },
            Self::SmolLm3 => ArchMetadata {
                families: &["SmolLM3"],
                modalities: m,
                examples: &[ex!("HuggingFaceTB/SmolLM3-3B")],
            },
            Self::GraniteMoeHybrid => ArchMetadata {
                families: &["Granite 4.0"],
                modalities: m,
                examples: &[ex!("ibm-granite/granite-4.0-micro")],
            },
            Self::Granite => ArchMetadata {
                families: &["Granite 3.x", "Granite 4.1"],
                modalities: m,
                examples: &[ex!("ibm-granite/granite-4.1-3b")],
            },
            Self::GraniteMoe => ArchMetadata {
                families: &["Granite 3.x MoE"],
                modalities: m,
                examples: &[ex!("ibm-granite/granite-3.1-1b-a400m-instruct")],
            },
            Self::GraniteMoeShared => ArchMetadata {
                families: &["Granite MoE (shared expert)"],
                modalities: m,
                examples: &[ex!("ibm-research/moe-7b-1b-active-shared-experts")],
            },
            Self::GraniteSwa => ArchMetadata {
                families: &["Granite SWA (swash)"],
                modalities: m,
                examples: &[ex!("ibm-granite/granite-swash-2b")],
            },
            Self::GraniteMoeSwa => ArchMetadata {
                families: &["Granite MoE SWA (swash)"],
                modalities: m,
                examples: &[ex!("ibm-granite/granite-swash-3b-a600m")],
            },
            Self::Olmo => ArchMetadata {
                families: &["OLMo 1"],
                modalities: m,
                examples: &[ex!("allenai/OLMo-1B-0724-hf")],
            },
            Self::Olmo2 => ArchMetadata {
                families: &["OLMo 2"],
                modalities: m,
                examples: &[ex!("allenai/OLMo-2-0425-1B-Instruct")],
            },
            Self::Olmo3 => ArchMetadata {
                families: &["Olmo 3"],
                modalities: m,
                examples: &[ex!("allenai/Olmo-3-7B-Instruct")],
            },
            Self::Olmoe => ArchMetadata {
                families: &["OLMoE"],
                modalities: m,
                examples: &[ex!("allenai/OLMoE-1B-7B-0125-Instruct")],
            },
            Self::GptOss => ArchMetadata {
                families: &["GPT-OSS"],
                modalities: m,
                examples: &[
                    ex!("openai/gpt-oss-20b", "20b"),
                    ex!("openai/gpt-oss-120b", "120b"),
                ],
            },
            Self::FalconH1 => ArchMetadata {
                families: &["Falcon-H1", "Falcon-H1R", "Falcon-H1-Tiny"],
                modalities: m,
                examples: &[
                    ex!("tiiuae/Falcon-H1-7B-Instruct"),
                    ex!("tiiuae/Falcon-H1-7B-Instruct-GGUF", "GGUF"),
                    ex!("tiiuae/Falcon-H1-34B-Instruct-GGUF", "GGUF"),
                    ex!("tiiuae/Falcon-H1R-7B"),
                    ex!("tiiuae/Falcon-H1-Tiny-90M-Instruct"),
                ],
            },
            Self::Jamba => ArchMetadata {
                families: &["Jamba", "Jamba Reasoning", "Jamba2"],
                modalities: m,
                examples: &[
                    ex!("ai21labs/AI21-Jamba-Reasoning-3B"),
                    ex!("ai21labs/AI21-Jamba-Reasoning-3B-GGUF", "GGUF"),
                    ex!("ai21labs/AI21-Jamba-Mini-1.7"),
                ],
            },
            Self::Rwkv6 => ArchMetadata {
                families: &["RWKV-6"],
                modalities: m,
                examples: &[ex!("RWKV/v6-Finch-1B6-HF")],
            },
            Self::Rwkv7 => ArchMetadata {
                families: &["RWKV-7"],
                modalities: m,
                examples: &[ex!("fla-hub/rwkv7-1.5B-world")],
            },
            Self::Arwkv => ArchMetadata {
                families: &["ARWKV"],
                modalities: m,
                examples: &[
                    ex!("RWKV-Red-Team/ARWKV-R1-1B5"),
                    ex!("mradermacher/ARWKV-R1-1B5-GGUF", "GGUF"),
                ],
            },
            Self::KimiLinear => ArchMetadata {
                families: &["Kimi-Linear"],
                modalities: m,
                examples: &[
                    ex!("moonshotai/Kimi-Linear-48B-A3B-Instruct"),
                    ex!(
                        "bartowski/moonshotai_Kimi-Linear-48B-A3B-Instruct-GGUF",
                        "GGUF"
                    ),
                ],
            },
            Self::KimiK3 => ArchMetadata {
                families: &["Kimi-K3"],
                modalities: m,
                examples: &[
                    ex!("moonshotai/Kimi-K3"),
                    ex!("unsloth/Kimi-K3-GGUF", "GGUF"),
                ],
            },
            Self::Qrwkv6 => ArchMetadata {
                families: &["QRWKV6"],
                modalities: m,
                examples: &[
                    ex!("recursal/QRWKV6-7B-Instruct"),
                    ex!("mradermacher/QRWKV6-7B-Instruct-GGUF", "GGUF"),
                ],
            },
            Self::Mamba => ArchMetadata {
                families: &["Mamba"],
                modalities: m,
                examples: &[ex!("state-spaces/mamba-2.8b-hf")],
            },
            Self::FalconMamba => ArchMetadata {
                families: &["Falcon-Mamba"],
                modalities: m,
                examples: &[ex!("tiiuae/falcon-mamba-7b-instruct")],
            },
            Self::Mamba2 => ArchMetadata {
                families: &["Mamba-2", "Mamba-Codestral"],
                modalities: m,
                examples: &[
                    ex!("mistralai/Mamba-Codestral-7B-v0.1"),
                    ex!("AntonV/mamba2-2.7b-hf"),
                ],
            },
            Self::NemotronH => ArchMetadata {
                families: &["Nemotron-H"],
                modalities: m,
                examples: &[ex!("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16")],
            },
            Self::NemotronHPuzzle => ArchMetadata {
                families: &["Nemotron-H"],
                modalities: m,
                examples: &[ex!("nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-BF16")],
            },
            Self::HunYuanDenseV1 => ArchMetadata {
                families: &["HunYuan"],
                modalities: m,
                examples: &[ex!("tencent/Hunyuan-7B-Instruct")],
            },
            Self::HunYuanMoEV1 => ArchMetadata {
                families: &["HunYuan MoE"],
                modalities: m,
                examples: &[ex!("tencent/Hunyuan-A13B-Instruct")],
            },
            Self::Hy3 => ArchMetadata {
                families: &["Hy3"],
                modalities: m,
                examples: &[ex!("tencent/Hy3")],
            },
            Self::Hy4 => ArchMetadata {
                families: &["Hy4"],
                modalities: m,
                examples: &[ex!("tencent/Hy4-preview")],
            },
            Self::Hy4Flash => ArchMetadata {
                families: &["Hy4-flash"],
                modalities: m,
                examples: &[ex!("tencent/Hy4-flash"), ex!("tencent/Hy4.1-flash")],
            },
            Self::Xing4_0 => ArchMetadata {
                families: &["Xing 4.0"],
                modalities: m,
                examples: &[ex!("XingChen-AGI/Xing4.0-29B-A4B")],
            },
            Self::Raon1Mini => ArchMetadata {
                families: &["Raon-1"],
                modalities: m,
                examples: &[ex!("KRAFTON/Raon-1-mini-preview")],
            },
            Self::Qwen3Next => ArchMetadata {
                families: &["Qwen3-Next", "Qwen3-Coder-Next"],
                modalities: m,
                examples: &[ex!("Qwen/Qwen3-Next-80B-A3B-Instruct")],
            },
            Self::Qwen3_5 => ArchMetadata {
                families: &["Qwen3.5"],
                modalities: m,
                examples: &[],
            },
            Self::Qwen3_5Moe => ArchMetadata {
                families: &["Qwen3.5 MoE"],
                modalities: m,
                examples: &[],
            },
            Self::Qwen4Exp => ArchMetadata {
                families: &["Qwen3.8-Flash-Next", "Qwen4 MoE", "Clef 2 (decisions)"],
                modalities: m,
                examples: &[],
            },
            Self::CloverMoe => ArchMetadata {
                families: &["Clover"],
                modalities: m,
                examples: &[ex!("Diffuspace/Clover-35B-A3B-Preview")],
            },
            Self::Lfm2 => ArchMetadata {
                families: &["LFM2", "LFM2.5"],
                modalities: m,
                examples: &[
                    ex!("LiquidAI/LFM2.5-1.2B-Instruct", "LFM2.5"),
                    ex!("LiquidAI/LFM2-1.2B", "LFM2"),
                ],
            },
            Self::Lfm3 => ArchMetadata {
                families: &["LFM3"],
                modalities: m,
                examples: &[ex!("LiquidAI/LFM3-1.7B", "LFM3")],
            },
            Self::Lfm2Moe => ArchMetadata {
                families: &["LFM2 MoE", "LFM2.5 MoE"],
                modalities: m,
                examples: &[
                    ex!("LiquidAI/LFM2.5-8B-A1B", "LFM2.5"),
                    ex!("LiquidAI/LFM2-8B-A1B", "LFM2"),
                ],
            },
            Self::Inkling2Loop => ArchMetadata {
                families: &["Inkling 2"],
                modalities: m,
                examples: &[ex!("thinkingmachines/Inkling-2-Mini")],
            },
            Self::Exaone => ArchMetadata {
                families: &["EXAONE 3.0", "EXAONE 3.5"],
                modalities: m,
                examples: &[ex!("LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct")],
            },
            Self::ExaoneMoe => ArchMetadata {
                families: &["K-EXAONE"],
                modalities: m,
                examples: &[ex!("LGAI-EXAONE/K-EXAONE-236B-A23B")],
            },
            Self::Exaone4 => ArchMetadata {
                families: &["EXAONE 4.0"],
                modalities: m,
                examples: &[ex!("LGAI-EXAONE/EXAONE-4.0-1.2B")],
            },
            Self::Minimax01 => ArchMetadata {
                families: &["MiniMax-Text-01", "MiniMax-M1"],
                modalities: m,
                examples: &[ex!("MiniMaxAI/MiniMax-M1-40k")],
            },
            Self::MinimaxM2 => ArchMetadata {
                families: &["MiniMax-M2"],
                modalities: m,
                examples: &[ex!("MiniMaxAI/MiniMax-M2.5")],
            },
            Self::MinimaxM3 => ArchMetadata {
                families: &["MiniMax-M3"],
                modalities: m,
                examples: &[ex!("MiniMaxAI/MiniMax-M3")],
            },
            Self::Cohere => ArchMetadata {
                families: &["Command R"],
                modalities: m,
                examples: &[ex!("CohereLabs/c4ai-command-r-v01")],
            },
            Self::Cohere2 => ArchMetadata {
                families: &["Command R7B", "Command A"],
                modalities: m,
                examples: &[
                    ex!("CohereLabs/c4ai-command-r7b-12-2024", "R7B"),
                    ex!("CohereLabs/c4ai-command-a-03-2025", "Command A"),
                ],
            },
            Self::Cohere2Moe => ArchMetadata {
                families: &["Cohere2 MoE", "North-Mini-Code", "Command A Plus"],
                modalities: m,
                examples: &[
                    ex!("CohereLabs/North-Mini-Code-1.0", "North-Mini-Code"),
                    ex!("CohereLabs/command-a-plus-05-2026-bf16", "Command A Plus"),
                ],
            },
            Self::SeedOss => ArchMetadata {
                families: &["Seed-OSS"],
                modalities: m,
                examples: &[ex!("ByteDance-Seed/Seed-OSS-36B-Instruct")],
            },
            Self::BailingMoe => ArchMetadata {
                families: &["Ling 1.x"],
                modalities: m,
                examples: &[ex!("inclusionAI/Ling-lite-1.5")],
            },
            Self::BailingMoeV2 => ArchMetadata {
                families: &["Ling 2.0"],
                modalities: m,
                examples: &[ex!("inclusionAI/Ling-mini-2.0")],
            },
            Self::SarvamMoe => ArchMetadata {
                families: &["Sarvam MoE"],
                modalities: m,
                examples: &[ex!("sarvamai/sarvam-30b")],
            },
            Self::SarvamMla => ArchMetadata {
                families: &["Sarvam MLA"],
                modalities: m,
                examples: &[ex!("sarvamai/sarvam-105b")],
            },
            Self::Step3p5 => ArchMetadata {
                families: &["Step-3.5-Flash"],
                modalities: m,
                examples: &[ex!("stepfun-ai/Step-3.5-Flash")],
            },
            Self::MimoV2 => ArchMetadata {
                families: &["MiMo-V2-Flash", "MiMo-V2.5-Pro"],
                modalities: m,
                examples: &[
                    ex!("XiaomiMiMo/MiMo-V2-Flash", "MiMo-V2-Flash"),
                    ex!("XiaomiMiMo/MiMo-V2.5-Pro", "MiMo-V2.5-Pro"),
                ],
            },
            Self::InternLm2 => ArchMetadata {
                families: &["InternLM 2", "InternLM 2.5"],
                modalities: m,
                examples: &[ex!("internlm/internlm2_5-7b-chat")],
            },
            Self::InternLm3 => ArchMetadata {
                families: &["InternLM 3"],
                modalities: m,
                examples: &[ex!("internlm/internlm3-8b-instruct")],
            },
            Self::Llada => ArchMetadata {
                families: &["LLaDA"],
                modalities: m,
                examples: &[ex!("GSAI-ML/LLaDA-8B-Instruct")],
            },
            Self::Dream => ArchMetadata {
                families: &["Dream"],
                modalities: m,
                examples: &[ex!("Dream-org/Dream-v0-Instruct-7B")],
            },
            Self::LladaMoe => ArchMetadata {
                families: &["LLaDA-MoE"],
                modalities: m,
                examples: &[ex!("inclusionAI/LLaDA-MoE-7B-A1B-Instruct")],
            },
            Self::Rnd1 => ArchMetadata {
                families: &["RND1"],
                modalities: m,
                examples: &[ex!("radicalnumerics/RND1-Base-0910")],
            },
            Self::Chameleon => ArchMetadata {
                families: &["Chameleon"],
                modalities: m,
                examples: &[ex!("facebook/chameleon-7b")],
            },
            Self::Arcee => ArchMetadata {
                families: &["Arcee AFM"],
                modalities: m,
                examples: &[ex!("arcee-ai/AFM-4.5B")],
            },
            Self::Apertus => ArchMetadata {
                families: &["Apertus", "Apertus 1.5"],
                modalities: m,
                examples: &[ex!("swiss-ai/Apertus-8B-Instruct-2509")],
            },
            Self::Nanbeige => ArchMetadata {
                families: &["Nanbeige 4.2"],
                modalities: m,
                examples: &[ex!("Nanbeige/Nanbeige4.2-3B")],
            },
            Self::Jais2 => ArchMetadata {
                families: &["Jais 2"],
                modalities: m,
                examples: &[ex!("inception42/Jais-2-8B-Chat")],
            },
            Self::Afmoe => ArchMetadata {
                families: &["AFMoE (Trinity)", "Laguna", "Kolibri-1 (Bienenelfe-1)"],
                modalities: m,
                examples: &[
                    ex!("arcee-ai/Trinity-Mini"),
                    ex!("poolside/Laguna-XS-2.1"),
                    ex!("Aleph-Alpha/Bienenelfe-Mini"),
                ],
            },
            Self::Spark2_5 => ArchMetadata {
                families: &["Spark 2.5 and 2.6"],
                modalities: m,
                examples: &[ex!("XHToken/Spark-X2.5-4B")],
            },
            Self::SmallThinker => ArchMetadata {
                families: &["SmallThinker"],
                modalities: m,
                examples: &[ex!("Tiiny/SmallThinker-21BA3B-Instruct")],
            },
            Self::GroveMoe => ArchMetadata {
                families: &["GroveMoE"],
                modalities: m,
                examples: &[ex!("inclusionAI/GroveMoE-Inst")],
            },
            Self::Gpt2 => ArchMetadata {
                families: &["GPT-2"],
                modalities: m,
                examples: &[ex!("openai-community/gpt2")],
            },
            Self::Bloom => ArchMetadata {
                families: &["Bloom", "Bloomz"],
                modalities: m,
                examples: &[ex!("bigscience/bloom-560m")],
            },
            Self::Mpt => ArchMetadata {
                families: &["MPT"],
                modalities: m,
                examples: &[ex!("replit/replit-code-v1_5-3b")],
            },
            Self::Falcon => ArchMetadata {
                families: &["Falcon 1", "Falcon 2"],
                modalities: m,
                examples: &[ex!("tiiuae/falcon-7b"), ex!("tiiuae/falcon-11B")],
            },
            Self::BigCode => ArchMetadata {
                families: &["StarCoder 1", "CodeShell"],
                modalities: m,
                examples: &[
                    ex!("bigcode/tiny_starcoder_py"),
                    ex!("WisdomShell/CodeShell-7B"),
                ],
            },
            Self::StableLm => ArchMetadata {
                families: &["StableLM"],
                modalities: m,
                examples: &[
                    ex!("stabilityai/stablelm-2-1_6b"),
                    ex!("stabilityai/stablelm-2-12b"),
                ],
            },
            Self::Xverse => ArchMetadata {
                families: &["XVERSE"],
                modalities: m,
                examples: &[ex!("xverse/XVERSE-7B-Chat"), ex!("xverse/XVERSE-13B-Chat")],
            },
            Self::Orion => ArchMetadata {
                families: &["Orion"],
                modalities: m,
                examples: &[ex!("OrionStarAI/Orion-14B-Chat")],
            },
            Self::Grok => ArchMetadata {
                families: &["Grok 1"],
                modalities: m,
                examples: &[ex!("keyfan/grok-1-hf")],
            },
            Self::Nemotron => ArchMetadata {
                families: &["Nemotron 4", "Minitron"],
                modalities: m,
                examples: &[ex!("nvidia/Minitron-4B-Base")],
            },
            Self::Dbrx => ArchMetadata {
                families: &["DBRX"],
                modalities: m,
                examples: &[ex!("databricks/dbrx-instruct")],
            },
            Self::Arctic => ArchMetadata {
                families: &["Snowflake Arctic"],
                modalities: m,
                examples: &[ex!("Snowflake/snowflake-arctic-instruct")],
            },
            Self::Talkie => ArchMetadata {
                families: &["Talkie"],
                modalities: m,
                examples: &[ex!("lewtun/talkie-1930-13b-it-hf")],
            },
            Self::OpenElm => ArchMetadata {
                families: &["OpenELM"],
                modalities: m,
                examples: &[ex!("apple/OpenELM-270M")],
            },
            Self::Deci => ArchMetadata {
                families: &["DeciLM", "Nemotron NAS"],
                modalities: m,
                examples: &[ex!("Deci/DeciLM-7B")],
            },
            Self::Plm => ArchMetadata {
                families: &["PLM"],
                modalities: m,
                examples: &[ex!("PLM-Team/PLM-1.8B-Instruct")],
            },
            Self::HrmText => ArchMetadata {
                families: &["HRM-Text"],
                modalities: m,
                examples: &[ex!("danish-foundation-models/DFM-Mimir")],
            },
            Self::Maincoder => ArchMetadata {
                families: &["Maincoder"],
                modalities: m,
                examples: &[ex!("Maincode/Maincoder-1B")],
            },
            Self::ChatGlm => ArchMetadata {
                families: &["ChatGLM 2 and 3", "GLM-4 9B (`THUDM/glm-4-9b-chat`)"],
                modalities: m,
                examples: &[ex!("THUDM/chatglm3-6b"), ex!("THUDM/glm-4-9b-chat")],
            },
            Self::Refact => ArchMetadata {
                families: &["Refact"],
                modalities: m,
                examples: &[ex!("refactai/Refact-1_6B-fim")],
            },
            Self::Baichuan => ArchMetadata {
                families: &["Baichuan 1", "Baichuan 2"],
                modalities: m,
                examples: &[ex!("baichuan-inc/Baichuan2-7B-Chat")],
            },
            Self::GptNeoX => ArchMetadata {
                families: &["GPT-NeoX", "Pythia"],
                modalities: m,
                examples: &[ex!("EleutherAI/pythia-160m")],
            },
            Self::Flint => ArchMetadata {
                families: &["Flint"],
                modalities: m,
                examples: &[ex!("RecursiveSI/flint")],
            },
            Self::Mellum => ArchMetadata {
                families: &["Mellum 2"],
                modalities: m,
                examples: &[ex!("JetBrains/Mellum2-12B-A2.5B-Instruct")],
            },
            Self::Ergo => ArchMetadata {
                families: &["Ergo"],
                modalities: m,
                examples: &[],
            },
            Self::Aion => ArchMetadata {
                families: &["Aion 1.0", "Relic-Y2K"],
                modalities: m,
                examples: &[
                    ex!("microsoft/Aion-1.0-Instruct-2.3B"),
                    ex!("GeneralReasoning/Relic-Y2K-20B-Chat"),
                ],
            },
            Self::MaionCoder => ArchMetadata {
                families: &["MAI-Code-1.1-Flash"],
                modalities: m,
                examples: &[],
            },
            Self::MiniCpm5Moe => ArchMetadata {
                families: &["MiniCPM5 MoE"],
                modalities: m,
                examples: &[ex!("openbmb/MiniCPM5-15B-A2.5B")],
            },
            Self::Metis16 => ArchMetadata {
                families: &["Metis 1.6"],
                modalities: m,
                examples: &[ex!("Lernex/Metis-1.6-Praxis")],
            },
            Self::Limite => ArchMetadata {
                families: &["Limite"],
                modalities: m,
                examples: &[ex!("paradigma-inc/limite-1b-violetto")],
            },
            Self::Quark => ArchMetadata {
                families: &["Quark"],
                modalities: m,
                examples: &[ex!("empero-ai/Quark-150M-128K-Base")],
            },
            Self::DomynEdge => ArchMetadata {
                families: &["Domyn Edge"],
                modalities: m,
                examples: &[ex!("domyn/Domyn-Edge-Base")],
            },
            Self::Ricursive => ArchMetadata {
                families: &["Ripple"],
                modalities: m,
                examples: &[ex!("ricursiveAI/Ripple-65B-Preview")],
            },
            Self::Zaya1 => ArchMetadata {
                families: &["ZAYA1"],
                modalities: m,
                examples: &[ex!("Zyphra/ZAYA1-8B")],
            },
            Self::K2Horizon => ArchMetadata {
                families: &["K2 Horizon"],
                modalities: m,
                examples: &[ex!("IFM/K2-Horizon-7B")],
            },
            Self::Plamo => ArchMetadata {
                families: &["PLaMo 1"],
                modalities: m,
                examples: &[ex!("pfnet/plamo-13b")],
            },
            Self::Plamo2 => ArchMetadata {
                families: &["PLaMo 2"],
                modalities: m,
                examples: &[ex!("pfnet/plamo-2-1b")],
            },
            Self::Plamo3 => ArchMetadata {
                families: &["PLaMo 3"],
                modalities: m,
                examples: &[ex!("pfnet/plamo-3-translate-0.8b")],
            },
            Self::Jais => ArchMetadata {
                families: &["Jais 1"],
                modalities: m,
                examples: &[ex!("inception42/jais-family-590m")],
            },
            Self::Beam => ArchMetadata {
                families: &["Beam"],
                modalities: m,
                examples: &[ex!("reflection/Beam-1.0-501B-A23B")],
            },
            Self::Maple => ArchMetadata {
                families: &["Maple"],
                modalities: m,
                examples: &[ex!("deepgrove/maple-preview")],
            },
            Self::BitNet => ArchMetadata {
                families: &["BitNet b1.58"],
                modalities: m,
                examples: &[ex!("microsoft/bitnet-b1.58-2B-4T")],
            },
            Self::MiniCpm => ArchMetadata {
                families: &["MiniCPM 1", "MiniCPM 4"],
                modalities: m,
                examples: &[ex!("openbmb/MiniCPM4.1-8B")],
            },
            Self::MiniCpm3 => ArchMetadata {
                families: &["MiniCPM 3"],
                modalities: m,
                examples: &[ex!("openbmb/MiniCPM3-4B")],
            },
            Self::T5 => ArchMetadata {
                families: &["T5", "FLAN-T5", "mT5", "UMT5"],
                modalities: m,
                examples: &[
                    ex!("google-t5/t5-small", "T5"),
                    ex!("google/flan-t5-small", "FLAN-T5"),
                    ex!("google/mt5-small", "mT5"),
                    ex!("google/umt5-small", "UMT5"),
                ],
            },
        }
    }
}

impl SupportedArch for MultimodalLoaderType {
    fn is_listed(&self) -> bool {
        !matches!(self, Self::CogVlm)
    }

    fn arch_metadata(&self) -> ArchMetadata {
        match self {
            Self::Phi3V => ArchMetadata {
                families: &["Phi-3.5-Vision"],
                modalities: &[Text, Vision],
                examples: &[ex!("microsoft/Phi-3.5-vision-instruct")],
            },
            Self::Idefics2 => ArchMetadata {
                families: &["Idefics2"],
                modalities: &[Text, Vision],
                examples: &[ex!("HuggingFaceM4/idefics2-8b")],
            },
            Self::LLaVANext => ArchMetadata {
                families: &["LLaVA-NeXT"],
                modalities: &[Text, Vision],
                examples: &[ex!("llava-hf/llava-v1.6-mistral-7b-hf")],
            },
            Self::LLaVA => ArchMetadata {
                families: &["LLaVA 1.5"],
                modalities: &[Text, Vision],
                examples: &[ex!("llava-hf/llava-1.5-7b-hf")],
            },
            Self::GraniteSpeech => ArchMetadata {
                families: &["Granite Speech", "Granite Speech Plus"],
                modalities: &[Text, Audio],
                examples: &[ex!("ibm-granite/granite-speech-4.1-2b")],
            },
            Self::BailingMoeV3Vl => ArchMetadata {
                families: &["Ling 3.0 VL"],
                modalities: &[Text, Vision],
                examples: &[ex!("inclusionAI/Ling-3.0-flash-VL")],
            },
            Self::DeepseekOcr => ArchMetadata {
                families: &["DeepSeek-OCR", "DeepSeek-OCR-2", "Unlimited-OCR"],
                modalities: &[Text, Vision],
                examples: &[
                    ex!("deepseek-ai/DeepSeek-OCR", "DeepSeek-OCR"),
                    ex!("deepseek-ai/DeepSeek-OCR-2", "DeepSeek-OCR-2"),
                    ex!("baidu/Unlimited-OCR", "Unlimited-OCR"),
                ],
            },
            Self::Granite4Vision => ArchMetadata {
                families: &["Granite 4 Vision"],
                modalities: &[Text, Vision],
                examples: &[ex!("ibm-granite/granite-vision-4.1-4b")],
            },
            Self::DeepSeekV4Vl => ArchMetadata {
                families: &["DeepSeek-V4 Vision", "DeepSeek-V4.1"],
                modalities: &[Text, Vision],
                examples: &[
                    ex!("deepseek-ai/DeepSeek-V4-Flash-Vision-Exp"),
                    ex!("deepseek-ai/DeepSeek-V4.1-Flash"),
                ],
            },
            Self::KimiK3Vl => ArchMetadata {
                families: &["Kimi-K3"],
                modalities: &[Text, Vision],
                examples: &[ex!("moonshotai/Kimi-K3")],
            },
            Self::Inkling2Vl => ArchMetadata {
                families: &["Inkling 2"],
                modalities: &[Text, Vision],
                examples: &[ex!("thinkingmachines/Inkling-2-Mini")],
            },
            Self::Lfm2Vl => ArchMetadata {
                families: &["LFM2-VL", "LFM2.5-VL"],
                modalities: &[Text, Vision],
                examples: &[
                    ex!("LiquidAI/LFM2.5-VL-1.6B", "1.6B"),
                    ex!("LiquidAI/LFM2.5-VL-450M", "450M"),
                ],
            },
            Self::Lfm3Vl => ArchMetadata {
                families: &["LFM3-VL", "d1-2B (decisions)"],
                modalities: &[Text, Vision, Video],
                examples: &[ex!("LiquidAI/LFM3-VL-2B")],
            },
            Self::Lfm3Audio => ArchMetadata {
                families: &["LFM3-Audio"],
                modalities: &[Text, Audio],
                examples: &[ex!("LiquidAI/LFM3-Audio-2B")],
            },
            Self::Lfm3Omni => ArchMetadata {
                families: &["LFM3-Omni"],
                modalities: &[Text, Vision, Video, Audio],
                examples: &[ex!("LiquidAI/LFM3-Omni-2B")],
            },
            Self::Lfm2Audio => ArchMetadata {
                families: &["LFM2-Audio", "LFM2.5-Audio"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("LiquidAI/LFM2.5-Audio-1.5B", "LFM2.5-Audio-1.5B"),
                    ex!("LiquidAI/LFM2-Audio-1.5B", "LFM2-Audio-1.5B"),
                ],
            },
            Self::VLlama => ArchMetadata {
                families: &["Llama 3.2 Vision"],
                modalities: &[Text, Vision],
                examples: &[ex!("meta-llama/Llama-3.2-11B-Vision-Instruct")],
            },
            Self::DotsOcr => ArchMetadata {
                families: &["dots.ocr"],
                modalities: &[Text, Vision],
                examples: &[ex!("dots-studio/dots.ocr")],
            },
            Self::Qwen2VL => ArchMetadata {
                families: &["Qwen2-VL"],
                modalities: &[Text, Vision, Video],
                examples: &[ex!("Qwen/Qwen2-VL-7B-Instruct")],
            },
            Self::Idefics3 => ArchMetadata {
                families: &["Idefics3", "SmolVLM"],
                modalities: &[Text, Vision],
                examples: &[ex!("HuggingFaceM4/Idefics3-8B-Llama3")],
            },
            Self::InternVl => ArchMetadata {
                families: &["InternVL 2.5", "InternVL 3", "InternVL 3.5"],
                modalities: &[Text, Vision],
                examples: &[ex!("OpenGVLab/InternVL3_5-8B")],
            },
            Self::JanusPro => ArchMetadata {
                families: &["Janus Pro"],
                modalities: &[Text, Vision],
                examples: &[ex!("deepseek-community/Janus-Pro-1B")],
            },
            Self::LightOnOcr => ArchMetadata {
                families: &["LightOnOCR"],
                modalities: &[Text, Vision],
                examples: &[ex!("lightonai/LightOnOCR-2-1B")],
            },
            Self::MageVl => ArchMetadata {
                families: &["Mage-VL", "Mage-VL-Cowork", "LLaVA-OneVision-2"],
                modalities: &[Text, Vision, Video],
                examples: &[
                    ex!("microsoft/Mage-VL", "Mage-VL"),
                    ex!("microsoft/Mage-VL-Cowork", "Mage-VL-Cowork"),
                ],
            },
            Self::Sarashina2Vision => ArchMetadata {
                families: &["Sarashina2-Vision"],
                modalities: &[Text, Vision],
                examples: &[ex!("sbintuitions/sarashina2-vision-8b")],
            },
            Self::YoutuVl => ArchMetadata {
                families: &["Youtu-VL"],
                modalities: &[Text, Vision],
                examples: &[ex!("tencent/Youtu-VL-4B-Instruct")],
            },
            Self::CogVlm => ArchMetadata {
                families: &["CogVLM", "CogVLM2"],
                modalities: &[Text, Vision],
                examples: &[
                    ex!("zai-org/cogvlm-chat-hf", "CogVLM"),
                    ex!("zai-org/cogvlm2-llama3-chat-19B", "CogVLM2"),
                ],
            },
            Self::SenseNovaU1 => ArchMetadata {
                families: &["SenseNova U1"],
                modalities: &[Text, Vision],
                examples: &[ex!("sensenova/SenseNova-U1.5-8B-MoT")],
            },
            Self::MiniCpmO => ArchMetadata {
                families: &["MiniCPM-o"],
                modalities: &[Text, Vision, Audio],
                examples: &[ex!("openbmb/MiniCPM-o-2_6")],
            },
            Self::MiniCpmV => ArchMetadata {
                families: &["MiniCPM-V 4.6", "MiniCPM-V 4.7", "MiniCPM-OCR 1.0"],
                modalities: &[Text, Vision, Video],
                examples: &[
                    ex!("openbmb/MiniCPM-V-4.7-35B-A3B", "MiniCPM-V-4.7-35B-A3B"),
                    ex!("openbmb/MiniCPM-V-4.7-1B", "MiniCPM-V-4.7-1B"),
                ],
            },
            Self::Phi4MM => ArchMetadata {
                families: &["Phi-4-multimodal"],
                modalities: &[Text, Vision, Audio],
                examples: &[ex!("microsoft/Phi-4-multimodal-instruct")],
            },
            Self::Step3Vl => ArchMetadata {
                families: &["Step3-VL"],
                modalities: &[Text, Vision],
                examples: &[ex!("stepfun-ai/Step3-VL-10B")],
            },
            Self::Phi4Vision => ArchMetadata {
                families: &["Phi-4 Reasoning Vision"],
                modalities: &[Text, Vision],
                examples: &[ex!("microsoft/Phi-4-reasoning-vision-15B")],
            },
            Self::Qwen2_5VL => ArchMetadata {
                families: &["Qwen2.5-VL"],
                modalities: &[Text, Vision, Video],
                examples: &[ex!("Qwen/Qwen2.5-VL-7B-Instruct")],
            },
            Self::Exaone4_5 => ArchMetadata {
                families: &["EXAONE 4.5"],
                modalities: &[Text, Vision, Video],
                examples: &[ex!("LGAI-EXAONE/EXAONE-4.5-33B")],
            },
            Self::Gemma3 => ArchMetadata {
                families: &["Gemma 3"],
                modalities: &[Text, Vision],
                examples: &[ex!("google/gemma-3-12b-it")],
            },
            Self::Mistral3 => ArchMetadata {
                families: &["Mistral Small 3"],
                modalities: &[Text, Vision],
                examples: &[ex!("mistralai/Mistral-Small-3.2-24B-Instruct-2506")],
            },
            Self::MistralSmall4 => ArchMetadata {
                families: &["Mistral Small 4"],
                modalities: &[Text, Vision],
                examples: &[ex!("mistralai/Mistral-Small-4-119B-2603")],
            },
            Self::NemoChonkVl => ArchMetadata {
                families: &["NemoChonk"],
                modalities: &[Text, Vision],
                examples: NEMOCHONK_REPOS,
            },
            Self::Llama4 => ArchMetadata {
                families: &["Llama 4"],
                modalities: &[Text, Vision],
                examples: &[ex!("meta-llama/Llama-4-Scout-17B-16E-Instruct")],
            },
            Self::Gemma3n => ArchMetadata {
                families: &["Gemma 3n"],
                modalities: &[Text, Vision, Audio, Video],
                examples: &[ex!("google/gemma-3n-E4B-it")],
            },
            Self::Qwen3Asr => ArchMetadata {
                families: &["Qwen3-ASR"],
                modalities: &[Text, Audio],
                examples: &[ex!("Qwen/Qwen3-ASR-1.7B")],
            },
            Self::Qwen3VL => ArchMetadata {
                families: &["Qwen3-VL"],
                modalities: &[Text, Vision, Video],
                examples: &[ex!("Qwen/Qwen3-VL-4B-Instruct")],
            },
            Self::Qwen3VLMoE => ArchMetadata {
                families: &["Qwen3-VL MoE"],
                modalities: &[Text, Vision, Video],
                examples: &[ex!("Qwen/Qwen3-VL-235B-A22B-Instruct")],
            },
            Self::Qwen3OmniMoe => ArchMetadata {
                families: &["Qwen3-Omni", "Clef Omni (decisions)"],
                modalities: &[Text, Vision, Video, Audio],
                examples: &[ex!("Qwen/Qwen3-Omni-30B-A3B-Instruct")],
            },
            Self::Qwen2_5Omni => ArchMetadata {
                families: &["Qwen2.5-Omni"],
                modalities: &[Text, Vision, Video, Audio],
                examples: &[ex!("Qwen/Qwen2.5-Omni-7B")],
            },
            Self::Qwen3_5 => ArchMetadata {
                families: &[
                    "Qwen 3.5",
                    "Qwen 3.6",
                    "LightOnOCR-3 4B",
                    "MiniCPM-OCR-Jev (decisions)",
                    "Clef (decisions)",
                ],
                modalities: &[Text, Vision],
                examples: &[
                    ex!("Qwen/Qwen3.5-27B", "3.5"),
                    ex!("Qwen/Qwen3.6-27B", "3.6"),
                    ex!("lightonai/LightOnOCR-3-4B", "LightOnOCR-3-4B"),
                ],
            },
            Self::Qwen3_5Moe => ArchMetadata {
                families: &["Qwen 3.5 MoE", "Qwen 3.6 MoE"],
                modalities: &[Text, Vision],
                examples: &[
                    ex!("Qwen/Qwen3.5-35B-A3B", "3.5"),
                    ex!("Qwen/Qwen3.6-35B-A3B", "3.6"),
                ],
            },
            Self::Qwen4Exp => ArchMetadata {
                families: &["Qwen3.8-Flash-Next", "Qwen4 MoE"],
                modalities: &[Text, Vision],
                examples: &[
                    ex!("Qwen/Qwen4-35B-A3B", "Qwen4"),
                    ex!("Qwen/Qwen3.8-Flash-Next"),
                ],
            },
            Self::Voxtral => ArchMetadata {
                families: &["Voxtral Realtime"],
                modalities: &[Text, Audio],
                examples: &[ex!("mistralai/Voxtral-Mini-4B-Realtime-2602")],
            },
            Self::AudioFlamingo3 => ArchMetadata {
                families: &["Audio Flamingo 3", "Music Flamingo"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("nvidia/audio-flamingo-3-hf"),
                    ex!("mradermacher/music-flamingo-hf-GGUF", "GGUF"),
                ],
            },
            Self::HiggsAudio => ArchMetadata {
                families: &["Higgs Audio v3 STT"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("bosonai/higgs-audio-v3-stt"),
                    ex!("ggml-org/higgs-audio-v3-stt-GGUF", "GGUF"),
                ],
            },
            Self::FishRealtime => ArchMetadata {
                families: &["Fish Audio Realtime 1 mini (speech in, text out)"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("fishaudio/realtime1-mini-thinker"),
                    ex!("ggml-org/Realtime1-Mini-Thinker-GGUF", "GGUF"),
                ],
            },
            Self::VibeVoiceAsr => ArchMetadata {
                families: &["VibeVoice-ASR (speaker-attributed, timed transcripts)"],
                modalities: &[Text, Audio],
                examples: &[ex!("microsoft/VibeVoice-ASR-HF")],
            },
            Self::Qwen2Audio => ArchMetadata {
                families: &["Qwen2-Audio"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("Qwen/Qwen2-Audio-7B-Instruct"),
                    ex!("mradermacher/Qwen2-Audio-7B-Instruct-GGUF", "GGUF"),
                ],
            },
            Self::GlmAsr => ArchMetadata {
                families: &["GLM-ASR"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("zai-org/GLM-ASR-Nano-2512"),
                    ex!("concedo/GLM-ASR-Nano-2512-GGUF", "GGUF"),
                ],
            },
            Self::MERaLiON2 => ArchMetadata {
                families: &["MERaLiON-2"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("MERaLiON/MERaLiON-2-3B"),
                    ex!("MERaLiON/MERaLiON-2-3B-GGUF", "GGUF"),
                ],
            },
            Self::NemotronOmni => ArchMetadata {
                families: &[
                    "Nemotron-H Omni (Nemotron 3.5 Bolt, Nemotron 3.5 Super VL, Nemotron 3 Nano Omni, Nemotron Nano 12B v2 VL)",
                ],
                modalities: &[Text, Vision, Video, Audio],
                examples: &[
                    ex!("nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16"),
                    ex!("nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF", "GGUF"),
                    ex!("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"),
                    ex!(
                        "ggml-org/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GGUF",
                        "GGUF"
                    ),
                    ex!("nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"),
                ],
            },
            Self::NemotronTranscribe => ArchMetadata {
                families: &["Nemotron 3.5 Transcribe"],
                modalities: &[Text, Audio],
                examples: &[ex!("nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B")],
            },
            Self::Ultravox => ArchMetadata {
                families: &["Ultravox"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("fixie-ai/ultravox-v0_5-llama-3_2-1b"),
                    ex!("ggml-org/ultravox-v0_5-llama-3_2-1b-GGUF", "GGUF"),
                ],
            },
            Self::VoxtralChat => ArchMetadata {
                families: &["Voxtral Mini", "Voxtral Small"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("mistralai/Voxtral-Mini-3B-2507", "Mini 3B"),
                    ex!("mistralai/Voxtral-Small-24B-2507", "Small 24B"),
                ],
            },
            Self::Gemma4 => ArchMetadata {
                families: &["Gemma 4"],
                modalities: &[Text, Vision, Audio, Video],
                examples: &[
                    ex!("google/gemma-4-E4B-it", "E4B"),
                    ex!("google/gemma-4-26B-A4B-it", "26B-A4B MoE"),
                    ex!("google/gemma-4-31B-it", "31B dense"),
                ],
            },
            Self::MuseGlimmer => ArchMetadata {
                families: &["Muse Glimmer"],
                modalities: &[Text, Vision, Video],
                examples: &[ex!("meta-models/Muse-Glimmer-30B")],
            },
            Self::MuseSpark => ArchMetadata {
                families: &["Muse Spark"],
                modalities: &[Text, Vision, Video, Audio],
                examples: &[ex!("meta-models/Muse-Spark-Open-816B-A42B")],
            },
            Self::DiffusionGemma => ArchMetadata {
                families: &["DiffusionGemma"],
                modalities: &[Text, Vision],
                examples: &[ex!("google/diffusiongemma-26B-A4B-it")],
            },
            Self::PaddleOcrVl => ArchMetadata {
                families: &["PaddleOCR-VL 1.5", "PaddleOCR-VL 1.6", "PaddleOCR-VL 1.8"],
                modalities: &[Text, Vision],
                examples: &[
                    ex!("PaddlePaddle/PaddleOCR-VL-1.8", "1.8"),
                    ex!("PaddlePaddle/PaddleOCR-VL-1.6", "1.6"),
                    ex!("PaddlePaddle/PaddleOCR-VL-1.5", "1.5"),
                ],
            },
            Self::KimiVl => ArchMetadata {
                families: &["Kimi-VL"],
                modalities: &[Text, Vision],
                examples: &[
                    ex!("moonshotai/Kimi-VL-A3B-Instruct", "Instruct"),
                    ex!("moonshotai/Kimi-VL-A3B-Thinking-2506", "Thinking"),
                ],
            },
            Self::KimiK25 => ArchMetadata {
                families: &["Kimi K2.5"],
                modalities: &[Text, Vision, Video],
                examples: &[ex!("moonshotai/Kimi-K2.5")],
            },
            Self::Glm4v => ArchMetadata {
                families: &["GLM-4.1V", "GLM-4.6V-Flash", "GLM-OCR"],
                modalities: &[Text, Vision, Video],
                examples: &[
                    ex!("zai-org/GLM-4.1V-9B-Thinking", "4.1V"),
                    ex!("zai-org/GLM-4.6V-Flash", "4.6V-Flash"),
                    ex!("zai-org/GLM-OCR", "OCR"),
                ],
            },
            Self::Glm4vMoe => ArchMetadata {
                families: &["GLM-4.5V", "GLM-4.6V"],
                modalities: &[Text, Vision, Video],
                examples: &[
                    ex!("zai-org/GLM-4.5V", "4.5V"),
                    ex!("zai-org/GLM-4.6V", "4.6V"),
                ],
            },
            Self::Glm5v => ArchMetadata {
                families: &["GLM-5V"],
                modalities: &[Text, Vision, Video],
                examples: &[ex!("baseten/GLM-5.2-Vision-FP8")],
            },
            Self::Glm5NextVl => ArchMetadata {
                families: &["GLM-5.3-Flash"],
                modalities: &[Text, Vision, Video],
                examples: &[ex!("zai-org/GLM-5.3-Flash")],
            },
            Self::Cohere2Vision => ArchMetadata {
                families: &["Command A Vision"],
                modalities: &[Text, Vision],
                examples: &[ex!("CohereLabs/command-a-vision-07-2025")],
            },
            Self::Step3p7 => ArchMetadata {
                families: &["Step-3.7-Flash"],
                modalities: &[Text, Vision],
                examples: &[ex!("stepfun-ai/Step-3.7-Flash")],
            },
            Self::Dots3NoteMm => ArchMetadata {
                families: &["dots3-note"],
                modalities: &[Text, Vision, Audio],
                examples: &[ex!("dots-studio/dots3-note-prev")],
            },
            Self::MimoV2Mm => ArchMetadata {
                families: &["MiMo-V2.5", "MiMo-V2.6"],
                modalities: &[Text, Vision, Audio, Video],
                examples: &[
                    ex!("XiaomiMiMo/MiMo-V2.5"),
                    ex!("XiaomiMiMo/MiMo-V2.6-Flash-RL"),
                ],
            },
            Self::HunYuanVL => ArchMetadata {
                families: &["HunyuanVL", "HunyuanOCR"],
                modalities: &[Text, Vision],
                examples: &[ex!("tencent/HunyuanOCR")],
            },
            Self::Hy4FlashVl => ArchMetadata {
                families: &["Hy4-flash"],
                modalities: &[Text, Vision],
                examples: &[ex!("tencent/Hy4-flash"), ex!("tencent/Hy4.1-flash")],
            },
            Self::MinimaxM3Vl => ArchMetadata {
                families: &["MiniMax-M3"],
                modalities: &[Text, Vision, Video],
                examples: &[ex!("MiniMaxAI/MiniMax-M3")],
            },
        }
    }
}

impl SupportedArch for EmbeddingLoaderType {
    fn arch_metadata(&self) -> ArchMetadata {
        match self {
            Self::EmbeddingGemma => ArchMetadata {
                families: &["EmbeddingGemma"],
                modalities: &[Embedding],
                examples: &[ex!("google/embeddinggemma-300m")],
            },
            Self::EmbeddingGemma2 => ArchMetadata {
                families: &["EmbeddingGemma 2"],
                modalities: &[Embedding],
                examples: &[ex!("google/embeddinggemma-2")],
            },
            Self::Qwen3Embedding => ArchMetadata {
                families: &["Qwen3 Embedding", "Jina Embeddings v5"],
                modalities: &[Embedding],
                examples: &[ex!("Qwen/Qwen3-Embedding-0.6B")],
            },
            Self::Bert => ArchMetadata {
                families: &[
                    "BERT",
                    "RoBERTa",
                    "XLM-RoBERTa",
                    "CamemBERT",
                    "DistilBERT",
                    "Jina BERT v2",
                ],
                modalities: &[Embedding],
                examples: &[ex!("sentence-transformers/all-MiniLM-L6-v2")],
            },
            Self::NomicBert => ArchMetadata {
                families: &["Nomic Embed", "Nomic Embed MoE"],
                modalities: &[Embedding],
                examples: &[ex!("nomic-ai/nomic-embed-text-v1.5")],
            },
            Self::ModernBert => ArchMetadata {
                families: &["ModernBERT"],
                modalities: &[Embedding],
                examples: &[ex!("ibm-granite/granite-embedding-english-r2")],
            },
            Self::NeoBert => ArchMetadata {
                families: &["NeoBERT"],
                modalities: &[Embedding],
                examples: &[ex!("chandar-lab/NeoBERT")],
            },
            Self::LlamaEmbedding => ArchMetadata {
                families: &["EuroBERT", "Llama bidirectional", "Jina Embeddings v5 nano"],
                modalities: &[Embedding],
                examples: &[ex!("nvidia/llama-embed-nemotron-8b")],
            },
            Self::ModernBertDecision => ArchMetadata {
                families: &["Laya", "Julia-1"],
                modalities: &[Embedding],
                examples: &[ex!("convaiinnovations/laya")],
            },
            Self::Lfm2Decision => ArchMetadata {
                families: &["d1-omni"],
                modalities: &[Embedding],
                examples: &[ex!("LiquidAI/d1-omni-600M-GGUF")],
            },
            Self::Lfm2Bidirectional => ArchMetadata {
                families: &["LFM2.5-Embedding", "LFM2.5-Encoder"],
                modalities: &[Embedding],
                examples: &[
                    ex!("LiquidAI/LFM2.5-Embedding-350M", "LFM2.5-Embedding-350M"),
                    ex!("LiquidAI/LFM2.5-Encoder-350M", "LFM2.5-Encoder-350M"),
                ],
            },
            Self::T5Encoder => ArchMetadata {
                families: &["Sentence-T5"],
                modalities: &[Embedding],
                examples: &[ex!("sentence-transformers/sentence-t5-base")],
            },
        }
    }
}

impl SupportedArch for DiffusionLoaderType {
    fn arch_metadata(&self) -> ArchMetadata {
        match self {
            Self::Flux => ArchMetadata {
                families: &["FLUX.1"],
                modalities: &[Text, Vision],
                examples: &[ex!("black-forest-labs/FLUX.1-schnell")],
            },
            Self::FluxOffloaded => ArchMetadata {
                families: &["FLUX.1 (offloaded)"],
                modalities: &[Text, Vision],
                examples: &[ex!("black-forest-labs/FLUX.1-schnell")],
            },
            Self::HiDreamO1 => ArchMetadata {
                families: &["HiDream-O1-Image"],
                modalities: &[Text, Vision],
                examples: &[ex!("HiDream-ai/HiDream-O1-Image")],
            },
            Self::HiDreamO1Dev => ArchMetadata {
                families: &["HiDream-O1-Image-Dev"],
                modalities: &[Text, Vision],
                examples: &[ex!("HiDream-ai/HiDream-O1-Image-Dev")],
            },
            Self::Ideogram46 => ArchMetadata {
                families: &["Ideogram 4.6"],
                modalities: &[Text, Vision],
                examples: &[
                    ex!("ideogram-ai/Ideogram-4.6-dev"),
                    ex!("ideogram-ai/Ideogram-4.6-dev-Comfy"),
                ],
            },
            Self::Ideogram46Int8 => ArchMetadata {
                families: &["Ideogram 4.6 (INT8-convrot)"],
                modalities: &[Text, Vision],
                examples: &[ex!("ideogram-ai/Ideogram-4.6-dev-Comfy")],
            },
        }
    }
}

impl SupportedArch for TranscriptionLoaderType {
    fn arch_metadata(&self) -> ArchMetadata {
        match self {
            Self::Parakeet => ArchMetadata {
                families: &[
                    "Parakeet (CTC, RNN-T, TDT)",
                    "Nemotron streaming ASR (English, and 3.5 multilingual)",
                    "FastConformer hybrid RNN-T/CTC (`.nemo`)",
                    "IndicConformer (22 Indian languages, `.nemo`)",
                ],
                modalities: &[Audio, Text],
                examples: &[
                    ex!("nvidia/parakeet-tdt-0.6b-v3"),
                    ex!("nvidia/nemotron-speech-streaming-en-0.6b"),
                    ex!("nvidia/nemotron-3.5-asr-streaming-0.6b"),
                    ex!("nvidia/stt_en_fastconformer_hybrid_large_pc"),
                    ex!("ai4bharat/IndicConformer"),
                ],
            },
            Self::Whisper => ArchMetadata {
                families: &["Whisper (large-v3-turbo, large-v3, tiny to large, `.en`)"],
                modalities: &[Audio, Text],
                examples: &[
                    ex!("openai/whisper-large-v3-turbo"),
                    ex!("openai/whisper-small"),
                ],
            },
            Self::CohereAsr => ArchMetadata {
                families: &["Cohere Transcribe (14 languages, named per request)"],
                modalities: &[Audio, Text],
                examples: &[ex!("CohereLabs/cohere-transcribe-03-2026")],
            },
            Self::CohereAsrV2 => ArchMetadata {
                families: &["Cohere Transcribe 2.0 (2B, nano; 14 languages, word times)"],
                modalities: &[Audio, Text],
                examples: &[
                    ex!("CohereLabs/cohere-transcribe-2.0"),
                    ex!("CohereLabs/cohere-transcribe-2.0-nano"),
                ],
            },
            Self::Hibiki => ArchMetadata {
                families: &["Hibiki (French speech to English text and speech, GGUF)"],
                modalities: &[Audio, Text],
                examples: &[ex!("ggml-org/hibiki-1b-GGUF", gguf: "hibiki-1b-BF16.gguf")],
            },
            Self::VibeVoiceStreaming => ArchMetadata {
                families: &["VibeVoice-ASR Streaming (1.5B, 7B; speaker turns as audio arrives)"],
                modalities: &[Audio, Text],
                examples: &[
                    ex!("microsoft/VibeVoice-ASR-Streaming-1.5B"),
                    ex!("microsoft/VibeVoice-ASR-Streaming-7B"),
                ],
            },
            Self::TinyAsr => ArchMetadata {
                families: &[
                    "TinyASR (Zipformer2 / Zapformer, 75 languages, streaming, `.tzf.gz` or safetensors)",
                ],
                modalities: &[Audio, Text],
                examples: &[ex!("TelegramMessenger/TinyASR")],
            },
        }
    }
}

impl SupportedArch for DiarizationLoaderType {
    fn arch_metadata(&self) -> ArchMetadata {
        match self {
            Self::Nemotron3 => ArchMetadata {
                families: &["Nemotron-3 Diarization (streaming Sortformer)"],
                modalities: &[Audio, Text],
                examples: &[ex!("nvidia/Nemotron-3-Diarization")],
            },
            Self::Sortformer => ArchMetadata {
                families: &["Streaming Sortformer v2 (`.nemo`)"],
                modalities: &[Audio, Text],
                examples: &[ex!("nvidia/diar_streaming_sortformer_4spk-v2.1")],
            },
        }
    }
}

impl SupportedArch for SpeechLoaderType {
    fn arch_metadata(&self) -> ArchMetadata {
        match self {
            Self::Dia => ArchMetadata {
                families: &["Dia"],
                modalities: &[Text, Audio],
                examples: &[ex!("nari-labs/Dia-1.6B")],
            },
            Self::Kokoro => ArchMetadata {
                families: &["Kokoro"],
                modalities: &[Text, Audio],
                examples: &[ex!("hexgrad/Kokoro-82M")],
            },
            Self::Qwen3Tts => ArchMetadata {
                families: &["Qwen3-TTS"],
                modalities: &[Text, Audio],
                examples: &[ex!("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")],
            },
            Self::PocketTts => ArchMetadata {
                families: &["Pocket TTS", "Phonon"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("kyutai/pocket-tts-without-voice-cloning"),
                    ex!("gradium/phonon-31m-en"),
                ],
            },
            Self::OmniVoice => ArchMetadata {
                families: &["OmniVoice"],
                modalities: &[Text, Audio],
                examples: &[ex!("k2-fsa/OmniVoice")],
            },
            Self::Chatterbox => ArchMetadata {
                families: &["Chatterbox"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("ResembleAI/chatterbox"),
                    ex!("ResembleAI/chatterbox-turbo"),
                    ex!("ResembleAI/chatterbox-nano"),
                    ex!("ResembleAI/chatterbox-flash"),
                ],
            },
            Self::OuteTts => ArchMetadata {
                families: &["OuteTTS"],
                modalities: &[Text, Audio],
                examples: &[ex!("OuteAI/OuteTTS-0.3-500M")],
            },
            Self::VoxCpm2 => ArchMetadata {
                families: &["VoxCPM2"],
                modalities: &[Text, Audio],
                examples: &[ex!("openbmb/VoxCPM2")],
            },
            Self::Zonos3 => ArchMetadata {
                families: &["ZONOS3-Mini"],
                modalities: &[Text, Audio],
                examples: &[ex!("Zyphra/ZONOS3-Mini")],
            },
            Self::FishS2 => ArchMetadata {
                families: &["Fish Audio S2 Pro"],
                modalities: &[Text, Audio],
                examples: &[ex!("fishaudio/s2-pro")],
            },
            Self::Drama3 => ArchMetadata {
                families: &["Fish Audio Drama 3"],
                modalities: &[Text, Audio],
                examples: &[ex!("ggml-org/drama-3-GGUF")],
            },
            Self::Yue2 => ArchMetadata {
                families: &["YuE2"],
                modalities: &[Text, Audio],
                examples: &[ex!("m-a-p/YuE2-3B")],
            },
            Self::MiniMaxMusic3 => ArchMetadata {
                families: &["MiniMax-Music3"],
                modalities: &[Text, Audio],
                examples: &[ex!("MiniMaxAI/MiniMax-Music3")],
            },
            Self::Lfm2Audio => ArchMetadata {
                families: &["LFM2-Audio", "LFM2.5-Audio", "LFM3-Audio", "LFM3-Omni"],
                modalities: &[Text, Audio],
                examples: &[
                    ex!("LiquidAI/LFM2.5-Audio-1.5B"),
                    ex!("LiquidAI/LFM2-Audio-1.5B"),
                    ex!("LiquidAI/LFM3-Audio-2B"),
                    ex!("LiquidAI/LFM3-Omni-2B"),
                ],
            },
        }
    }
}

const HEADER: &str = r#"---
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

"#;

const FOOTER: &str = r#"## Format and quantization notes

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
"#;

fn md_cell(s: &str) -> String {
    s.replace('|', "\\|")
}

fn families_cell(meta: &ArchMetadata) -> String {
    md_cell(&meta.families.join(", "))
}

fn examples_cell(meta: &ArchMetadata) -> String {
    if meta.examples.is_empty() {
        return "No published example".to_string();
    }
    let label = |e: &ModelExample| {
        if e.label.is_empty() {
            format!("<code>{}</code>", e.repo)
        } else {
            format!("<code>{}</code> ({})", e.repo, e.label)
        }
    };
    let summary = meta
        .examples
        .iter()
        .map(label)
        .collect::<Vec<_>>()
        .join(", ");
    let body = meta
        .examples
        .iter()
        .map(|e| {
            let from = match e.gguf {
                Some(file) => format!("--format gguf -m {} -f {file}", e.repo),
                None => format!("-m {}", e.repo),
            };
            format!("<code>inference run {from}</code>")
        })
        .collect::<Vec<_>>()
        .join("<br>");
    md_cell(&format!(
        "<details><summary>{summary}</summary>{body}</details>"
    ))
}

fn simple_table(md: &mut String, rows: impl Iterator<Item = (String, ArchMetadata)>) {
    md.push_str("| Architecture | Model families | Example |\n|---|---|---|\n");
    for (name, meta) in rows {
        writeln!(
            md,
            "| `{name}` | {} | {} |",
            families_cell(&meta),
            examples_cell(&meta),
        )
        .unwrap();
    }
    md.push('\n');
}

fn listed<T: IntoEnumIterator + SupportedArch>() -> impl Iterator<Item = T> {
    T::iter().filter(SupportedArch::is_listed)
}

fn variant_name<T: std::fmt::Debug>(v: &T) -> String {
    format!("{v:?}")
}

/// Render the full `supported-models.md` page from the loader registry.
pub fn render_supported_models_markdown() -> String {
    let mut md = String::new();
    md.push_str(HEADER);

    md.push_str("## Text models\n\n");
    simple_table(
        &mut md,
        listed::<NormalLoaderType>().map(|t| (t.causal_lm_name().to_string(), t.arch_metadata())),
    );

    md.push_str("## Multimodal models\n\n");
    simple_table(
        &mut md,
        listed::<MultimodalLoaderType>()
            .map(|t| (t.causal_lm_name().to_string(), t.arch_metadata())),
    );

    md.push_str("## Image generation\n\n");
    simple_table(
        &mut md,
        listed::<DiffusionLoaderType>().map(|t| (variant_name(&t), t.arch_metadata())),
    );

    md.push_str("## Speech\n\n");
    simple_table(
        &mut md,
        listed::<SpeechLoaderType>()
            .filter(|t| !t.writes_music())
            .map(|t| (variant_name(&t), t.arch_metadata())),
    );

    md.push_str("## Music\n\n");
    simple_table(
        &mut md,
        listed::<SpeechLoaderType>()
            .filter(|t| t.writes_music())
            .map(|t| (variant_name(&t), t.arch_metadata())),
    );

    md.push_str("## Transcription\n\n");
    simple_table(
        &mut md,
        listed::<TranscriptionLoaderType>().map(|t| (variant_name(&t), t.arch_metadata())),
    );

    md.push_str("## Diarization\n\n");
    simple_table(
        &mut md,
        listed::<DiarizationLoaderType>().map(|t| (variant_name(&t), t.arch_metadata())),
    );

    md.push_str("## Embedding\n\n");
    simple_table(
        &mut md,
        listed::<EmbeddingLoaderType>().map(|t| (t.config_arch().to_string(), t.arch_metadata())),
    );

    md.push_str(FOOTER);
    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const COMMITTED: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/src/content/docs/reference/supported-models.md"
    );
    const REGEN_HINT: &str =
        "cargo test -p inference-selection regenerate_supported_models -- --ignored";

    #[test]
    fn supported_models_matches_committed() {
        let rendered = render_supported_models_markdown();
        // Windows runners check out with autocrlf, so normalize before comparing.
        let on_disk = std::fs::read_to_string(COMMITTED)
            .expect("supported-models.md exists")
            .replace("\r\n", "\n");
        assert!(
            on_disk == rendered,
            "committed supported-models.md is out of date; regenerate with: {REGEN_HINT}",
        );
    }

    #[test]
    #[ignore = "writes the committed supported-models.md"]
    fn regenerate_supported_models() {
        std::fs::write(Path::new(COMMITTED), render_supported_models_markdown()).unwrap();
    }

    #[test]
    fn config_archs_round_trip() {
        for t in NormalLoaderType::iter() {
            assert_eq!(
                NormalLoaderType::from_causal_lm_name(t.causal_lm_name()).unwrap(),
                t,
                "{t:?} causal_lm_name does not map back through from_causal_lm_name",
            );
        }
        for t in MultimodalLoaderType::iter() {
            assert_eq!(
                MultimodalLoaderType::from_causal_lm_name(t.causal_lm_name()).unwrap(),
                t,
                "{t:?} causal_lm_name does not map back through from_causal_lm_name",
            );
        }
        for t in EmbeddingLoaderType::iter() {
            assert_eq!(
                EmbeddingLoaderType::from_causal_lm_name(t.config_arch()).unwrap(),
                t,
                "{t:?} config_arch does not map back through from_causal_lm_name",
            );
        }
    }
}
