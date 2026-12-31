//! The loader-type enums. One table row per architecture names it for the CLI, config detection and dispatch.

use std::{fmt::Display, str::FromStr};

use anyhow::Result;

macro_rules! normal_loader_types {
    ($($variant:ident {
        cli: $cli:tt,
        hf: $hf:literal $(| $hf_alias:literal)*,
        model_type: $model_type:literal $(| $model_type_alias:literal)*,
        loader: $loader:ident
        $(, feature: $feature:literal)? $(,)?
    }),* $(,)?) => {
        #[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
        #[derive(Clone, Debug, inference_json::FromJson, serde::Serialize, PartialEq, strum::EnumIter)]
        /// The architecture to load the normal model as.
        pub enum NormalLoaderType {
            $(#[serde(rename = $cli)] $variant,)*
        }

        // https://github.com/huggingface/transformers/blob/cff06aac6fad28019930be03f5d467055bf62177/src/transformers/models/auto/modeling_auto.py#L448
        impl NormalLoaderType {
            const CLI_NAMES: &'static [&'static str] = &[$($cli),*];

            pub fn causal_lm_name(&self) -> &'static str {
                match self {
                    $(Self::$variant => $hf,)*
                }
            }

            pub fn model_type_name(&self) -> &'static str {
                match self {
                    $(Self::$variant => $model_type,)*
                }
            }

            pub fn from_causal_lm_name(name: &str) -> Result<Self> {
                match name {
                    $($hf $(| $hf_alias)* => Ok(Self::$variant),)*
                    other => anyhow::bail!(
                        "Unsupported Hugging Face Transformers -CausalLM model class `{other}`. Please raise an issue."
                    ),
                }
            }

            /// The loader for a config that names no `architectures`, as transformers' Auto classes take its
            /// `model_type` (early HF conversions such as state-spaces' Mamba-2 write only that).
            pub fn from_model_type(model_type: &str) -> Option<Self> {
                match model_type {
                    $($model_type $(| $model_type_alias)* => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }

        impl FromStr for NormalLoaderType {
            type Err = String;
            fn from_str(s: &str) -> Result<Self, Self::Err> {
                match s {
                    $($cli => Ok(Self::$variant),)*
                    a => Err(format!(
                        "Unknown architecture `{a}`. Possible architectures: {}.",
                        Self::CLI_NAMES.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ")
                    )),
                }
            }
        }

        impl Display for NormalLoaderType {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                match self {
                    $(Self::$variant => f.write_str($cli),)*
                }
            }
        }
    };
}

macro_rules! multimodal_loader_types {
    ($($variant:ident {
        cli: $cli:tt $(| $cli_alias:tt)*,
        hf: $hf:literal $(| $hf_alias:literal)*,
        loader: $loader:ident
        $(, feature: $feature:literal)? $(,)?
    }),* $(,)?) => {
        #[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
        #[derive(Clone, Debug, inference_json::FromJson, serde::Serialize, PartialEq, strum::EnumIter)]
        /// The architecture to load the multimodal model as.
        pub enum MultimodalLoaderType {
            $(#[serde(rename = $cli)] $variant,)*
        }

        // https://github.com/huggingface/transformers/blob/cff06aac6fad28019930be03f5d467055bf62177/src/transformers/models/auto/modeling_auto.py#L448
        impl MultimodalLoaderType {
            const CLI_NAMES: &'static [&'static str] = &[$($cli),*];

            pub fn causal_lm_name(&self) -> &'static str {
                match self {
                    $(Self::$variant => $hf,)*
                }
            }

            pub fn from_causal_lm_name(name: &str) -> Result<Self> {
                match name {
                    $($hf $(| $hf_alias)* => Ok(Self::$variant),)*
                    other => anyhow::bail!(
                        "Unsupported Hugging Face Transformers -CausalLM model class `{other}`. Please raise an issue."
                    ),
                }
            }
        }

        impl FromStr for MultimodalLoaderType {
            type Err = String;
            fn from_str(s: &str) -> Result<Self, Self::Err> {
                match s {
                    $($cli $(| $cli_alias)* => Ok(Self::$variant),)*
                    a => Err(format!(
                        "Unknown architecture `{a}`. Possible architectures: {}.",
                        Self::CLI_NAMES.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ")
                    )),
                }
            }
        }

        impl std::fmt::Display for MultimodalLoaderType {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                match self {
                    $(Self::$variant => f.write_str($cli),)*
                }
            }
        }
    };
}

/// Hands the text architecture table to `$callback`; core expands its loader dispatch from the same rows.
#[macro_export]
macro_rules! normal_loader_table {
    ($callback:ident) => {
        $callback! {
            Mistral { cli: "mistral", hf: "MistralForCausalLM" | "Ministral3ForCausalLM" | "NemotronForDecision", model_type: "mistral", loader: MistralLoader, feature: "models-llama" },
            Gemma { cli: "gemma", hf: "GemmaForCausalLM", model_type: "gemma", loader: GemmaLoader, feature: "models-gemma" },
            Mixtral { cli: "mixtral", hf: "MixtralForCausalLM", model_type: "mixtral", loader: MixtralLoader, feature: "models-llama" },
            Llama { cli: "llama", hf: "LlamaForCausalLM" | "IQuestCoderForCausalLM" | "PanguEmbeddedForCausalLM", model_type: "llama" | "iquestcoder" | "PanguEmbedded", loader: LlamaLoader, feature: "models-llama" },
            Phi2 { cli: "phi2", hf: "PhiForCausalLM", model_type: "phi", loader: Phi2Loader, feature: "models-phi" },
            Phi3 { cli: "phi3", hf: "Phi3ForCausalLM", model_type: "phi3", loader: Phi3Loader, feature: "models-phi" },
            Qwen { cli: "qwen", hf: "QWenLMHeadModel", model_type: "qwen", loader: QwenLoader, feature: "models-qwen" },
            Qwen2 { cli: "qwen2", hf: "Qwen2ForCausalLM" | "KORMoForCausalLM", model_type: "qwen2" | "kormo", loader: Qwen2Loader, feature: "models-qwen" },
            Qwen2Moe { cli: "qwen2moe", hf: "Qwen2MoeForCausalLM", model_type: "qwen2_moe", loader: Qwen2MoeLoader, feature: "models-qwen" },
            Gemma2 { cli: "gemma2", hf: "Gemma2ForCausalLM", model_type: "gemma2", loader: Gemma2Loader, feature: "models-gemma" },
            Starcoder2 { cli: "starcoder2", hf: "Starcoder2ForCausalLM", model_type: "starcoder2", loader: Starcoder2Loader, feature: "models-other" },
            Phi3_5MoE { cli: "phi3.5moe", hf: "PhiMoEForCausalLM", model_type: "phimoe", loader: Phi3_5MoELoader, feature: "models-phi" },
            BailingMoeV3 {
                cli: "bailing_moe_v3",
                hf: "BailingMoeV3ForCausalLM",
                model_type: "bailing_moe_v3",
                loader: BailingMoeV3Loader,
                feature: "models-deepseek",
            },
            Dots3Note {
                cli: "dots3_note",
                hf: "Dots3NoteForCausalLM" | "Dots3NoteTextForCausalLM",
                model_type: "dots3_note",
                loader: Dots3NoteLoader,
                feature: "models-deepseek",
            },
            DeepSeekV2 {
                cli: "deepseekv2",
                hf: "DeepseekV2ForCausalLM",
                model_type: "deepseek_v2",
                loader: DeepSeekV2Loader, feature: "models-deepseek",
            },
            Mistral4 {
                cli: "mistral4",
                hf: "Mistral4ForCausalLM",
                model_type: "mistral4",
                loader: Mistral4Loader,
                feature: "models-deepseek",
            },
            MistralLarge4 {
                cli: "mistral_large4",
                hf: "MistralLarge4ForConditionalGeneration",
                model_type: "mistral_large4",
                loader: MistralLarge4Loader,
                feature: "models-deepseek",
            },
            NemoChonk {
                cli: "nemochonk",
                hf: "MistralLarge5ForCausalLM",
                model_type: "mistral_large5",
                loader: NemoChonkLoader,
                feature: "models-deepseek",
            },
            DeepSeekV3 {
                cli: "deepseekv3",
                hf: "DeepseekV3ForCausalLM",
                model_type: "deepseek_v3",
                loader: DeepSeekV3Loader, feature: "models-deepseek",
            },
            DeepSeekV32 {
                cli: "deepseekv32",
                hf: "DeepseekV32ForCausalLM",
                model_type: "deepseek_v32",
                loader: DeepSeekV32Loader, feature: "models-deepseek",
            },
            DeepSeekV4 {
                cli: "deepseekv4",
                hf: "DeepseekV4ForCausalLM" | "DeepseekV41ForCausalLM",
                model_type: "deepseek_v4" | "deepseek_v41_text",
                loader: DeepSeekV4Loader, feature: "models-deepseek",
            },
            Qwen3 { cli: "qwen3", hf: "Qwen3ForCausalLM", model_type: "qwen3", loader: Qwen3Loader, feature: "models-qwen" },
            GLM4 { cli: "glm4", hf: "Glm4ForCausalLM", model_type: "glm4", loader: GLM4Loader, feature: "models-deepseek" },
            GLM4MoeLite {
                cli: "glm4moelite",
                hf: "Glm4MoeLiteForCausalLM",
                model_type: "glm4_moe_lite",
                loader: GLM4MoeLiteLoader, feature: "models-deepseek",
            },
            GLM4Moe { cli: "glm4moe", hf: "Glm4MoeForCausalLM" | "SolarOpenForCausalLM", model_type: "glm4_moe" | "solar_open", loader: GLM4MoeLoader, feature: "models-deepseek" },
            GlmMoeDsa {
                cli: "glm_moe_dsa",
                hf: "GlmMoeDsaForCausalLM",
                model_type: "glm_moe_dsa",
                loader: GlmMoeDsaLoader, feature: "models-deepseek",
            },
            GlmLoop {
                cli: "glm_loop",
                hf: "GlmLoopForConditionalGeneration",
                model_type: "glm_loop",
                loader: GlmLoopLoader, feature: "models-deepseek",
            },
            Glm5Next {
                cli: "glm5_next",
                hf: "Glm5NextForConditionalGeneration",
                model_type: "glm5_next" | "glm5_next_text",
                loader: Glm5NextLoader, feature: "models-deepseek",
            },
            Dots1 {
                cli: "dots1",
                hf: "Dots1ForCausalLM",
                model_type: "dots1",
                loader: Dots1Loader,
                feature: "models-qwen",
            },
            Qwen3Moe { cli: "qwen3moe", hf: "Qwen3MoeForCausalLM", model_type: "qwen3_moe", loader: Qwen3MoELoader, feature: "models-qwen" },
            SmolLm3 { cli: "smollm3", hf: "SmolLM3ForCausalLM", model_type: "smollm3", loader: SmolLm3Loader, feature: "models-llama" },
            GraniteMoeHybrid {
                cli: "granitemoehybrid",
                hf: "GraniteMoeHybridForCausalLM",
                model_type: "granitemoehybrid",
                loader: GraniteMoeHybridLoader, feature: "models-ssm",
            },
            Granite { cli: "granite", hf: "GraniteForCausalLM", model_type: "granite", loader: GraniteMoeHybridLoader, feature: "models-ssm" },
            GraniteMoe { cli: "granitemoe", hf: "GraniteMoeForCausalLM", model_type: "granitemoe", loader: GraniteMoeHybridLoader, feature: "models-ssm" },
            GraniteMoeShared {
                cli: "granitemoeshared",
                hf: "GraniteMoeSharedForCausalLM",
                model_type: "granitemoeshared",
                loader: GraniteMoeHybridLoader, feature: "models-ssm",
            },
            GraniteSwa { cli: "granite_swa", hf: "GraniteSWAForCausalLM", model_type: "granite_swa", loader: GraniteMoeHybridLoader, feature: "models-ssm" },
            GraniteMoeSwa {
                cli: "granitemoe_swa",
                hf: "GraniteMoeSWAForCausalLM",
                model_type: "granitemoe_swa",
                loader: GraniteMoeHybridLoader, feature: "models-ssm",
            },
            GptOss { cli: "gpt_oss", hf: "GptOssForCausalLM", model_type: "gpt_oss", loader: GptOssLoader, feature: "models-other" },
            FalconH1 { cli: "falcon_h1", hf: "FalconH1ForCausalLM", model_type: "falcon_h1", loader: FalconH1Loader, feature: "models-ssm" },
            Jamba { cli: "jamba", hf: "JambaForCausalLM", model_type: "jamba", loader: JambaLoader, feature: "models-ssm" },
            Rwkv6 { cli: "rwkv6", hf: "Rwkv6ForCausalLM", model_type: "rwkv6", loader: Rwkv6Loader, feature: "models-ssm" },
            Rwkv7 { cli: "rwkv7", hf: "RWKV7ForCausalLM" | "Rwkv7ForCausalLM", model_type: "rwkv7", loader: Rwkv7Loader, feature: "models-ssm" },
            Arwkv { cli: "arwkv", hf: "RwkvHybridForCausalLM", model_type: "rwkv_hybrid", loader: ArwkvLoader, feature: "models-ssm" },
            KimiLinear { cli: "kimi_linear", hf: "KimiLinearForCausalLM", model_type: "kimi_linear", loader: KimiLinearLoader, feature: "models-deepseek" },
            KimiK3 { cli: "kimi_k3", hf: "KimiK3ForConditionalGeneration" | "KimiK31ForConditionalGeneration", model_type: "kimi_k3" | "kimi_k31", loader: KimiK3Loader, feature: "models-deepseek" },
            Qrwkv6 { cli: "qrwkv6", hf: "RWKV6Qwen2ForCausalLM", model_type: "rwkv6qwen2", loader: Qrwkv6Loader, feature: "models-ssm" },
            Mamba { cli: "mamba", hf: "MambaForCausalLM", model_type: "mamba", loader: MambaLoader, feature: "models-ssm" },
            FalconMamba { cli: "falcon_mamba", hf: "FalconMambaForCausalLM", model_type: "falcon_mamba", loader: MambaLoader, feature: "models-ssm" },
            Mamba2 { cli: "mamba2", hf: "Mamba2ForCausalLM", model_type: "mamba2", loader: Mamba2Loader, feature: "models-ssm" },
            NemotronH { cli: "nemotron_h", hf: "NemotronHForCausalLM", model_type: "nemotron_h", loader: NemotronHLoader, feature: "models-ssm" },
            NemotronHPuzzle {
                cli: "nemotron_h_puzzle",
                hf: "NemotronHPuzzleForCausalLM",
                model_type: "nemotron_h_puzzle",
                loader: NemotronHLoader, feature: "models-ssm",
            },
            HunYuanDenseV1 {
                cli: "hunyuanv1dense",
                hf: "HunYuanDenseV1ForCausalLM",
                model_type: "hunyuan_v1_dense",
                loader: HunYuanDenseV1Loader, feature: "models-other",
            },
            HunYuanMoEV1 {
                cli: "hunyuanv1moe",
                hf: "HunYuanMoEV1ForCausalLM",
                model_type: "hunyuan_v1_moe",
                loader: HunYuanMoEV1Loader, feature: "models-other",
            },
            Hy3 {
                cli: "hy_v3",
                hf: "HYV3ForCausalLM",
                model_type: "hy_v3",
                loader: Hy3Loader,
                feature: "models-other",
            },
            Hy4 {
                cli: "hy_v4",
                hf: "HYV4ForCausalLM",
                model_type: "hy_v4",
                loader: Hy4Loader,
                feature: "models-deepseek",
            },
            Hy4Flash {
                cli: "hy_v4_flash",
                hf: "HYV4FlashForCausalLM",
                model_type: "hy_v4_flash",
                loader: Hy4FlashLoader,
                feature: "models-deepseek",
            },
            Xing4_0 {
                cli: "xing4_0",
                hf: "Xing4_0ForCausalLM",
                model_type: "xing4_0",
                loader: Xing4_0Loader,
                feature: "models-deepseek",
            },
            Raon1Mini {
                cli: "raon1",
                hf: "Raon1MiniForCausalLM",
                model_type: "raon1_mini",
                loader: Raon1MiniLoader,
                feature: "models-deepseek",
            },
            Qwen3Next { cli: "qwen3next", hf: "Qwen3NextForCausalLM", model_type: "qwen3_next", loader: Qwen3NextLoader, feature: "models-qwen" },
            Qwen3_5 { cli: "qwen3_5", hf: "Qwen3_5ForCausalLM", model_type: "qwen3_5_text", loader: Qwen3_5TextLoader, feature: "models-qwen" },
            Qwen3_5Moe { cli: "qwen3_5moe", hf: "Qwen3_5MoeForCausalLM", model_type: "qwen3_5_moe_text", loader: Qwen3_5MoeTextLoader, feature: "models-qwen" },
            Qwen4Exp {
                cli: "qwen4exp",
                hf: "Qwen4ExpForCausalLM" | "Qwen4MoeForCausalLM",
                // the release renamed the preview's model type
                model_type: "qwen4_exp_text" | "qwen4_moe_text",
                loader: Qwen3_5MoeTextLoader, feature: "models-qwen",
            },
            CloverMoe {
                cli: "clover_moe",
                hf: "CloverMoeModelLM",
                model_type: "clover_moe",
                loader: Qwen3_5MoeTextLoader,
                feature: "models-qwen",
            },
            Olmo { cli: "olmo", hf: "OlmoForCausalLM", model_type: "olmo", loader: OlmoLoader, feature: "models-other" },
            Olmo2 { cli: "olmo2", hf: "Olmo2ForCausalLM", model_type: "olmo2", loader: Olmo2Loader, feature: "models-other" },
            Olmo3 { cli: "olmo3", hf: "Olmo3ForCausalLM", model_type: "olmo3", loader: Olmo2Loader, feature: "models-other" },
            Ergo {
                cli: "ergo",
                hf: "ErgoForCausalLM",
                model_type: "ergo",
                loader: ErgoLoader,
                feature: "models-other",
            },
            Ernie4_5 { cli: "ernie4.5", hf: "Ernie4_5ForCausalLM", model_type: "ernie4_5", loader: Ernie4_5Loader, feature: "models-other" },
            Ernie4_5Moe { cli: "ernie4.5moe", hf: "Ernie4_5_MoeForCausalLM", model_type: "ernie4_5_moe", loader: Ernie4_5MoeLoader, feature: "models-other" },
            Olmoe { cli: "olmoe", hf: "OlmoeForCausalLM", model_type: "olmoe", loader: OlmoeLoader, feature: "models-other" },
            Lfm2 { cli: "lfm2", hf: "Lfm2ForCausalLM", model_type: "lfm2", loader: Lfm2Loader, feature: "models-ssm" },
            Lfm3 { cli: "lfm3", hf: "Lfm3ForCausalLM", model_type: "lfm3", loader: Lfm2Loader, feature: "models-ssm" },
            Lfm2Moe { cli: "lfm2_moe", hf: "Lfm2MoeForCausalLM", model_type: "lfm2_moe", loader: Lfm2Loader, feature: "models-ssm" },
            Inkling2Loop { cli: "inkling2_loop", hf: "Inkling2LoopForCausalLM", model_type: "inkling2_loop_text", loader: Inkling2Loader, feature: "models-ssm" },
            Exaone { cli: "exaone", hf: "ExaoneForCausalLM", model_type: "exaone", loader: ExaoneLoader, feature: "models-other" },
            ExaoneMoe { cli: "exaone_moe", hf: "ExaoneMoeForCausalLM", model_type: "exaone_moe", loader: ExaoneMoeLoader, feature: "models-other" },
            Exaone4 { cli: "exaone4", hf: "Exaone4ForCausalLM", model_type: "exaone4", loader: Exaone4Loader, feature: "models-other" },
            Minimax01 { cli: "minimax_01", hf: "MiniMaxText01ForCausalLM" | "MiniMaxM1ForCausalLM" | "MiniMaxForCausalLM", model_type: "minimax_text_01" | "minimax_m1" | "minimax", loader: Minimax01Loader, feature: "models-other" },
            MinimaxM2 { cli: "minimax_m2", hf: "MiniMaxM2ForCausalLM", model_type: "minimax_m2", loader: MinimaxM2Loader, feature: "models-other" },
            MinimaxM3 { cli: "minimax_m3", hf: "MiniMaxM3SparseForCausalLM" | "MiniMaxM3VLForCausalLM", model_type: "minimax_m3" | "minimax_m3_vl_text", loader: MinimaxM3Loader, feature: "models-other" },
            Cohere {
                cli: "cohere",
                hf: "CohereForCausalLM",
                model_type: "cohere",
                loader: CohereLoader,
                feature: "models-other",
            },
            Cohere2 {
                cli: "cohere2",
                hf: "Cohere2ForCausalLM",
                model_type: "cohere2",
                loader: Cohere2Loader,
                feature: "models-other",
            },
            Cohere2Moe {
                cli: "cohere2_moe",
                hf: "Cohere2MoeForCausalLM",
                model_type: "cohere2_moe",
                loader: Cohere2Loader,
                feature: "models-other",
            },
            SeedOss { cli: "seed_oss", hf: "SeedOssForCausalLM", model_type: "seed_oss", loader: SeedOssLoader, feature: "models-other" },
            BailingMoe {
                cli: "bailing_moe",
                hf: "BailingMoeForCausalLM",
                model_type: "bailing_moe",
                loader: BailingMoeLoader,
                feature: "models-other",
            },
            BailingMoeV2 {
                cli: "bailing_moe_v2",
                hf: "BailingMoeV2ForCausalLM",
                model_type: "bailing_moe_v2",
                loader: BailingMoeV2Loader,
                feature: "models-other",
            },
            SarvamMoe {
                cli: "sarvam_moe",
                hf: "SarvamMoEForCausalLM",
                model_type: "sarvam_moe",
                loader: SarvamMoeLoader,
                feature: "models-other",
            },
            SarvamMla {
                cli: "sarvam_mla",
                hf: "SarvamMLAForCausalLM",
                model_type: "sarvam_mla",
                loader: SarvamMlaLoader,
                feature: "models-deepseek",
            },
            Step3p5 {
                cli: "step3p5",
                hf: "Step3p5ForCausalLM",
                model_type: "step3p5",
                loader: Step3p5Loader,
                feature: "models-other",
            },
            MimoV2 {
                cli: "mimo_v2",
                hf: "MiMoV2ForCausalLM" | "MiMoV2FlashForCausalLM",
                model_type: "mimo_v2" | "mimo_v2_flash",
                loader: MimoV2Loader,
                feature: "models-other",
            },
            InternLm2 {
                cli: "internlm2",
                hf: "InternLM2ForCausalLM",
                model_type: "internlm2",
                loader: InternLm2Loader,
                feature: "models-llama",
            },
            InternLm3 {
                cli: "internlm3",
                hf: "InternLM3ForCausalLM",
                model_type: "internlm3",
                loader: InternLm3Loader,
                feature: "models-llama",
            },
            Llada {
                cli: "llada",
                hf: "LLaDAModelLM",
                model_type: "llada",
                loader: LladaLoader,
                feature: "models-llama",
            },
            Chameleon {
                cli: "chameleon",
                hf: "ChameleonForCausalLM" | "ChameleonForConditionalGeneration",
                model_type: "chameleon",
                loader: ChameleonLoader,
                feature: "models-llama",
            },
            Arcee {
                cli: "arcee",
                hf: "ArceeForCausalLM",
                model_type: "arcee",
                loader: ArceeLoader,
                feature: "models-llama",
            },
            Apertus {
                cli: "apertus",
                hf: "ApertusForCausalLM"
                    | "Apertus1p5ForConditionalGeneration"
                    | "Apertus1p5TextForCausalLM",
                model_type: "apertus" | "apertus1p5" | "apertus1p5_text",
                loader: ApertusLoader,
                feature: "models-llama",
            },
            Nanbeige {
                cli: "nanbeige",
                hf: "NanbeigeForCausalLM",
                model_type: "nanbeige",
                loader: NanbeigeLoader,
                feature: "models-llama",
            },
            Jais2 {
                cli: "jais2",
                hf: "Jais2ForCausalLM",
                model_type: "jais2",
                loader: Jais2Loader,
                feature: "models-other",
            },
            Afmoe {
                cli: "afmoe",
                hf: "AfmoeForCausalLM" | "LagunaForCausalLM" | "Kolibri1ForCausalLM" | "Bienenelfe1ForCausalLM",
                model_type: "afmoe",
                loader: AfmoeLoader,
                feature: "models-other",
            },
            Spark2_5 {
                cli: "spark2_5",
                hf: "Spark2_5ForCausalLM",
                model_type: "spark2_5",
                loader: Spark2_5Loader,
                feature: "models-other",
            },
            SmallThinker {
                cli: "smallthinker",
                hf: "SmallThinkerForCausalLM",
                model_type: "smallthinker",
                loader: SmallThinkerLoader,
                feature: "models-other",
            },
            GroveMoe {
                cli: "grovemoe",
                hf: "GroveMoeForCausalLM" | "modeling_grove_moe.GroveMoeForCausalLM",
                model_type: "grovemoe",
                loader: GroveMoeLoader,
                feature: "models-qwen",
            },
            Gpt2 {
                cli: "gpt2",
                hf: "GPT2LMHeadModel" | "RuGPT3XLForCausalLM",
                model_type: "gpt2" | "rugpt3xl",
                loader: Gpt2Loader,
                feature: "models-other",
            },
            Bloom {
                cli: "bloom",
                hf: "BloomForCausalLM" | "BloomModel",
                model_type: "bloom",
                loader: BloomLoader,
                feature: "models-other",
            },
            Mpt {
                cli: "mpt",
                hf: "MPTForCausalLM" | "MptForCausalLM",
                model_type: "mpt",
                loader: MptLoader,
                feature: "models-other",
            },
            Refact {
                cli: "refact",
                hf: "GPTRefactForCausalLM",
                model_type: "gpt_refact",
                loader: RefactLoader,
                feature: "models-other",
            },
            Falcon {
                cli: "falcon",
                hf: "FalconForCausalLM" | "RWForCausalLM",
                model_type: "falcon" | "RefinedWeb" | "RefinedWebModel",
                loader: FalconLoader,
                feature: "models-other",
            },
            BigCode {
                cli: "gpt_bigcode",
                hf: "GPTBigCodeForCausalLM" | "CodeShellForCausalLM",
                model_type: "gpt_bigcode" | "kclgpt" | "codeshell",
                loader: BigCodeLoader,
                feature: "models-other",
            },
            StableLm {
                cli: "stablelm",
                hf: "StableLmForCausalLM",
                model_type: "stablelm",
                loader: StableLmLoader,
                feature: "models-other",
            },
            Xverse {
                cli: "xverse",
                hf: "XverseForCausalLM",
                model_type: "xverse",
                loader: XverseLoader,
                feature: "models-other",
            },
            Orion {
                cli: "orion",
                hf: "OrionForCausalLM",
                model_type: "orion",
                loader: OrionLoader,
                feature: "models-other",
            },
            Grok {
                cli: "grok",
                hf: "GrokForCausalLM" | "Grok1ForCausalLM",
                model_type: "grok",
                loader: GrokLoader,
                feature: "models-other",
            },
            Nemotron {
                cli: "nemotron",
                hf: "NemotronForCausalLM",
                model_type: "nemotron",
                loader: NemotronLoader,
                feature: "models-other",
            },
            Dbrx {
                cli: "dbrx",
                hf: "DbrxForCausalLM",
                model_type: "dbrx",
                loader: DbrxLoader,
                feature: "models-other",
            },
            Arctic {
                cli: "arctic",
                hf: "ArcticForCausalLM",
                model_type: "arctic",
                loader: ArcticLoader,
                feature: "models-other",
            },
            Talkie {
                cli: "talkie",
                hf: "TalkieForCausalLM",
                model_type: "talkie",
                loader: TalkieLoader,
                feature: "models-other",
            },
            OpenElm {
                cli: "openelm",
                hf: "OpenELMForCausalLM",
                model_type: "openelm",
                loader: OpenElmLoader,
                feature: "models-other",
            },
            Deci {
                cli: "deci",
                hf: "DeciLMForCausalLM",
                model_type: "deci",
                loader: DeciLoader,
                feature: "models-other",
            },
            Plm {
                cli: "plm",
                hf: "PLMForCausalLM",
                model_type: "plm",
                loader: PlmLoader,
                feature: "models-deepseek",
            },
            HrmText {
                cli: "hrm-text",
                hf: "HrmTextForCausalLM",
                model_type: "hrm_text",
                loader: HrmTextLoader,
                feature: "models-other",
            },
            Maincoder {
                cli: "maincoder",
                hf: "MaincoderForCausalLM",
                model_type: "maincoder",
                loader: MaincoderLoader,
                feature: "models-other",
            },
            MaionCoder {
                cli: "maion_coder",
                hf: "MaionCoderForCausalLM",
                model_type: "maion_coder",
                loader: MaionCoderLoader,
                feature: "models-other",
            },
            ChatGlm {
                cli: "chatglm",
                hf: "ChatGLMModel" | "ChatGLMForConditionalGeneration",
                model_type: "chatglm",
                loader: ChatGlmLoader,
                feature: "models-other",
            },
            Baichuan {
                cli: "baichuan",
                hf: "BaichuanForCausalLM" | "BaiChuanForCausalLM",
                model_type: "baichuan",
                loader: BaichuanLoader,
                feature: "models-other",
            },
            GptNeoX {
                cli: "gpt_neox",
                hf: "GPTNeoXForCausalLM",
                model_type: "gpt_neox",
                loader: GptNeoXLoader,
                feature: "models-other",
            },
            Flint {
                cli: "flint",
                hf: "FlintForCausalLM",
                model_type: "flint",
                loader: FlintLoader,
                feature: "models-other",
            },
            Mellum {
                cli: "mellum",
                hf: "MellumForCausalLM",
                model_type: "mellum",
                loader: MellumLoader,
                feature: "models-other",
            },
            Aion {
                cli: "aion",
                // Relic-Y2K's `model_type` is Qwen3's
                hf: "AionInstructForCausalLM" | "Y2kSwaForCausalLM" | "RelicForCausalLM",
                model_type: "aion_instruct",
                loader: AionLoader,
                feature: "models-other",
            },
            DomynEdge {
                cli: "domyn_edge",
                hf: "DomynEdgeForCausalLM",
                model_type: "domynedge",
                loader: DomynEdgeLoader,
                feature: "models-other",
            },
            MiniCpm5Moe {
                cli: "minicpm5_moe",
                hf: "MiniCPM5MoEForCausalLM",
                model_type: "minicpm5_moe",
                loader: MiniCpm5MoeLoader,
                feature: "models-other",
            },
            Ricursive {
                cli: "ricursive",
                hf: "RicursiveForCausalLM",
                model_type: "ricursive",
                loader: RicursiveLoader,
                feature: "models-other",
            },
            Metis16 {
                cli: "metis16",
                hf: "Metis16ForCausalLM",
                model_type: "metis16",
                loader: MetisLoader,
                feature: "models-ssm",
            },
            Limite {
                cli: "limite",
                hf: "LimiteForCausalLM",
                model_type: "limite",
                loader: LimiteLoader,
                feature: "models-other",
            },
            Quark {
                cli: "quark",
                hf: "QuarkForCausalLM",
                model_type: "quark",
                loader: QuarkLoader,
                feature: "models-ssm",
            },
            Zaya1 {
                cli: "zaya1",
                hf: "ZayaForCausalLM",
                model_type: "zaya1",
                loader: Zaya1Loader,
                feature: "models-ssm",
            },
            K2Horizon {
                cli: "k2_horizon",
                hf: "K2HorizonForCausalLM",
                model_type: "k2_horizon",
                loader: K2HorizonLoader,
                feature: "models-other",
            },
            Plamo {
                cli: "plamo",
                hf: "PlamoForCausalLM",
                model_type: "plamo",
                loader: PlamoLoader,
                feature: "models-other",
            },
            Plamo2 {
                cli: "plamo2",
                hf: "Plamo2ForCausalLM",
                model_type: "plamo2",
                loader: Plamo2Loader,
                feature: "models-ssm",
            },
            Plamo3 {
                cli: "plamo3",
                hf: "Plamo3ForCausalLM",
                model_type: "plamo3",
                loader: Plamo3Loader,
                feature: "models-other",
            },
            Jais {
                cli: "jais",
                hf: "JAISLMHeadModel",
                model_type: "jais",
                loader: JaisLoader,
                feature: "models-other",
            },
            Beam {
                cli: "beam",
                hf: "BeamForCausalLM",
                model_type: "beam",
                loader: BeamLoader,
                feature: "models-other",
            },
            Maple {
                cli: "maple",
                hf: "MapleForCausalLM",
                model_type: "maple",
                loader: MapleLoader,
                feature: "models-other",
            },
            BitNet {
                cli: "bitnet",
                hf: "BitnetForCausalLM" | "BitNetForCausalLM",
                model_type: "bitnet",
                loader: BitNetLoader,
                feature: "models-other",
            },
            Dream {
                cli: "dream",
                hf: "DreamModel",
                model_type: "dream",
                loader: DreamLoader,
                feature: "models-qwen",
            },
            LladaMoe {
                cli: "llada_moe",
                hf: "LLaDAMoEModel",
                model_type: "llada_moe",
                loader: LladaMoeLoader,
                feature: "models-qwen",
            },
            Rnd1 {
                cli: "rnd1",
                hf: "RND1",
                model_type: "rnd1",
                loader: Rnd1Loader,
                feature: "models-qwen",
            },
            MiniCpm {
                cli: "minicpm",
                hf: "MiniCPMForCausalLM",
                model_type: "minicpm",
                loader: MiniCpmLoader,
                feature: "models-llama",
            },
            MiniCpm3 {
                cli: "minicpm3",
                hf: "MiniCPM3ForCausalLM",
                model_type: "minicpm3",
                loader: MiniCpm3Loader,
                feature: "models-deepseek",
            },
            T5 {
                cli: "t5",
                hf: "T5ForConditionalGeneration"
                    | "T5WithLMHeadModel"
                    | "MT5ForConditionalGeneration"
                    | "UMT5ForConditionalGeneration"
                    | "UMT5Model",
                model_type: "t5",
                loader: T5Loader,
                feature: "models-other",
            },
        }
    };
}

/// Hands the multimodal architecture table to `$callback`; the first `cli` name is canonical, the rest aliases.
#[macro_export]
macro_rules! multimodal_loader_table {
    ($callback:ident) => {
        $callback! {
            Phi3V { cli: "phi3v", hf: "Phi3VForCausalLM", loader: Phi3VLoader, feature: "models-phi" },
            Idefics2 { cli: "idefics2", hf: "Idefics2ForConditionalGeneration", loader: Idefics2Loader, feature: "models-llama" },
            InternVl {
                cli: "internvl",
                hf: "InternVLChatModel" | "InternVLForConditionalGeneration",
                loader: InternVlLoader,
                feature: "models-qwen",
            },
            LLaVANext { cli: "llava_next", hf: "LlavaNextForConditionalGeneration", loader: LLaVANextLoader, feature: "models-llama" },
            LLaVA { cli: "llava", hf: "LlavaForConditionalGeneration", loader: LLaVALoader, feature: "models-llama" },
            BailingMoeV3Vl {
                cli: "bailing_moe_v3_vl",
                hf: "BailingMoeV3VLForConditionalGeneration",
                loader: BailingMoeV3VlLoader,
                feature: "models-deepseek",
            },
            DeepseekOcr { cli: "deepseek_ocr", hf: "DeepseekOCRForCausalLM" | "UnlimitedOCRForCausalLM" | "DeepseekOCR2ForCausalLM", loader: DeepseekOcrLoader, feature: "models-deepseek" },
            Granite4Vision { cli: "granite4_vision", hf: "Granite4VisionForConditionalGeneration", loader: Granite4VisionLoader, feature: "models-ssm" },
            NemotronTranscribe { cli: "nemotron_transcribe", hf: "Nemotron3_5TranscribeForConditionalGeneration", loader: NemotronTranscribeLoader, feature: "models-ssm" },
            NemotronOmni {
                cli: "nemotron_omni",
                hf: "NemotronH_Omni_Reasoning_V3" | "NemotronH_Nano_Omni_Reasoning_V3" | "NemotronH_Nano_VL_V2",
                loader: NemotronOmniLoader, feature: "models-ssm",
            },
            GraniteSpeech {
                cli: "granite_speech",
                hf: "GraniteSpeechForConditionalGeneration" | "GraniteSpeechPlusForConditionalGeneration",
                loader: GraniteSpeechLoader, feature: "models-ssm",
            },
            Lfm2Vl { cli: "lfm2vl" | "lfm2_vl", hf: "Lfm2VlForConditionalGeneration", loader: Lfm2VlLoader, feature: "models-ssm" },
            Lfm3Vl { cli: "lfm3_vl", hf: "Lfm3VlForConditionalGeneration" | "D1Model", loader: Lfm3VlLoader, feature: "models-ssm" },
            Lfm3Audio { cli: "lfm3_audio", hf: "Lfm3AudioForConditionalGeneration", loader: Lfm3VlLoader, feature: "models-ssm" },
            Lfm3Omni { cli: "lfm3_omni", hf: "Lfm3OmniForConditionalGeneration", loader: Lfm3VlLoader, feature: "models-ssm" },
            Lfm2Audio { cli: "lfm2_audio", hf: "Lfm2AudioForConditionalGeneration", loader: Lfm2AudioLoader, feature: "models-ssm" },
            DeepSeekV4Vl { cli: "deepseek_v4_vl", hf: "DeepseekV4ForCausalLM" | "DeepseekV41ForCausalLM", loader: DeepSeekV4VlLoader, feature: "models-deepseek" },
            KimiK3Vl { cli: "kimi_k3_vl", hf: "KimiK3ForConditionalGeneration" | "KimiK31ForConditionalGeneration", loader: KimiK3VlLoader, feature: "models-deepseek" },
            Inkling2Vl { cli: "inkling2_vl", hf: "Inkling2LoopForConditionalGeneration", loader: Inkling2VlLoader, feature: "models-ssm" },
            VLlama { cli: "vllama", hf: "MllamaForConditionalGeneration", loader: VLlamaLoader, feature: "models-llama" },
            DotsOcr {
                cli: "dots_ocr",
                hf: "DotsOCRForCausalLM",
                loader: DotsOcrLoader,
                feature: "models-qwen",
            },
            Qwen2VL { cli: "qwen2vl", hf: "Qwen2VLForConditionalGeneration", loader: Qwen2VLLoader, feature: "models-qwen" },
            Idefics3 { cli: "idefics3", hf: "Idefics3ForConditionalGeneration", loader: Idefics3Loader, feature: "models-llama" },
            MiniCpmO { cli: "minicpmo", hf: "MiniCPMO", loader: MiniCpmOLoader, feature: "models-qwen" },
            MiniCpmV {
                cli: "minicpm_v",
                hf: "MiniCPMV4_6ForConditionalGeneration"
                    | "MiniCPMV4_7ForConditionalGeneration"
                    | "MiniCPMOcrForConditionalGeneration",
                loader: MiniCpmVLoader,
                feature: "models-qwen",
            },
            LightOnOcr {
                cli: "lighton_ocr",
                hf: "LightOnOCRForConditionalGeneration",
                loader: LightOnOcrLoader,
                feature: "models-qwen",
            },
            MageVl {
                cli: "mage_vl",
                hf: "MageVLForConditionalGeneration" | "LlavaOnevision2ForConditionalGeneration",
                loader: MageVlLoader,
                feature: "models-qwen",
            },
            JanusPro {
                cli: "janus_pro",
                hf: "JanusForConditionalGeneration",
                loader: JanusProLoader,
                feature: "models-llama",
            },
            Sarashina2Vision {
                cli: "sarashina2_vision",
                hf: "Sarashina2VisionForCausalLM",
                loader: Sarashina2VisionLoader,
                feature: "models-llama",
            },
            YoutuVl {
                cli: "youtu_vl",
                hf: "YoutuVLForConditionalGeneration",
                loader: YoutuVlLoader,
                feature: "models-deepseek",
            },
            CogVlm {
                cli: "cogvlm",
                hf: "CogVLMForCausalLM",
                loader: CogVlmLoader,
                feature: "models-llama",
            },
            SenseNovaU1 {
                cli: "sensenova_u1",
                hf: "NEOChatModel",
                loader: SenseNovaU1Loader,
                feature: "models-qwen",
            },
            Phi4MM { cli: "phi4mm", hf: "Phi4MMForCausalLM", loader: Phi4MMLoader, feature: "models-phi" },
            Phi4Vision { cli: "phi4_vision", hf: "Phi4ForCausalLMV", loader: Phi4VisionLoader, feature: "models-phi" },
            Qwen2_5VL { cli: "qwen2_5vl", hf: "Qwen2_5_VLForConditionalGeneration", loader: Qwen2_5VLLoader, feature: "models-qwen" },
            Qwen2_5Omni {
                cli: "qwen2_5_omni",
                hf: "Qwen2_5OmniForConditionalGeneration" | "Qwen2_5OmniModel",
                loader: Qwen2_5OmniLoader,
                feature: "models-qwen",
            },
            Exaone4_5 { cli: "exaone4_5", hf: "Exaone4_5_ForConditionalGeneration", loader: Exaone4_5Loader, feature: "models-qwen" },
            Gemma3 { cli: "gemma3", hf: "Gemma3ForConditionalGeneration" | "Gemma3ForCausalLM", loader: Gemma3Loader, feature: "models-gemma" },
            Mistral3 { cli: "mistral3", hf: "Mistral3ForConditionalGeneration", loader: Mistral3Loader, feature: "models-llama" },
            MistralSmall4 {
                cli: "mistral4_vl",
                hf: "MistralSmall4ForConditionalGeneration",
                loader: MistralSmall4Loader,
                feature: "models-deepseek",
            },
            NemoChonkVl {
                cli: "nemochonk_vl",
                hf: "MistralLarge5ForConditionalGeneration",
                loader: NemoChonkVlLoader,
                feature: "models-deepseek",
            },
            Llama4 { cli: "llama4", hf: "Llama4ForConditionalGeneration", loader: VLlama4Loader, feature: "models-llama" },
            Gemma3n { cli: "gemma3n", hf: "Gemma3nForConditionalGeneration", loader: Gemma3nLoader, feature: "models-gemma" },
            Qwen3VL { cli: "qwen3vl", hf: "Qwen3VLForConditionalGeneration", loader: Qwen3VLLoader, feature: "models-qwen" },
            Qwen3VLMoE { cli: "qwen3vlmoe", hf: "Qwen3VLMoeForConditionalGeneration", loader: Qwen3VLMoELoader, feature: "models-qwen" },
            Qwen3OmniMoe { cli: "qwen3_omni_moe", hf: "Qwen3OmniMoeForConditionalGeneration", loader: Qwen3OmniMoeLoader, feature: "models-qwen" },
            Qwen3Asr {
                cli: "qwen3_asr",
                hf: "Qwen3ASRForConditionalGeneration" | "Qwen3ASRForTokenClassification",
                loader: Qwen3AsrLoader, feature: "models-qwen",
            },
            Qwen2Audio { cli: "qwen2_audio", hf: "Qwen2AudioForConditionalGeneration", loader: Qwen2AudioLoader, feature: "models-qwen" },
            AudioFlamingo3 { cli: "audioflamingo3", hf: "AudioFlamingo3ForConditionalGeneration", loader: AudioFlamingo3Loader, feature: "models-qwen" },
            HiggsAudio { cli: "higgs_audio", hf: "HiggsAudio3Model", loader: HiggsAudioLoader, feature: "models-qwen" },
            FishRealtime { cli: "fish_realtime", hf: "FishOmniModel", loader: FishRealtimeLoader, feature: "models-qwen" },
            VibeVoiceAsr {
                cli: "vibevoice_asr",
                hf: "VibeVoiceAsrForConditionalGeneration" | "VibeVoiceForASRTraining",
                loader: VibeVoiceAsrLoader, feature: "models-qwen",
            },
            Qwen3_5 { cli: "qwen3_5", hf: "Qwen3_5ForConditionalGeneration" | "Qwen3_5ForSequenceClassification", loader: Qwen3_5Loader, feature: "models-qwen" },
            Qwen3_5Moe { cli: "qwen3_5moe", hf: "Qwen3_5MoeForConditionalGeneration", loader: Qwen3_5MoeLoader, feature: "models-qwen" },
            Qwen4Exp {
                cli: "qwen4exp" | "qwen4moe",
                hf: "Qwen4ExpForConditionalGeneration" | "Qwen4MoeForConditionalGeneration",
                loader: Qwen3_5MoeLoader, feature: "models-qwen",
            },
            Voxtral { cli: "voxtral", hf: "VoxtralRealtimeForConditionalGeneration", loader: VoxtralLoader, feature: "models-llama" },
            VoxtralChat { cli: "voxtral-chat", hf: "VoxtralForConditionalGeneration", loader: VoxtralChatLoader, feature: "models-llama" },
            MERaLiON2 { cli: "meralion2", hf: "MERaLiON2ForConditionalGeneration", loader: MERaLiON2Loader, feature: "models-gemma" },
            Ultravox { cli: "ultravox", hf: "UltravoxModel", loader: UltravoxLoader, feature: "models-llama" },
            GlmAsr { cli: "glm_asr", hf: "GlmAsrForConditionalGeneration", loader: GlmAsrLoader, feature: "models-llama" },
            Gemma4 {
                cli: "gemma4",
                hf: "Gemma4ForConditionalGeneration"
                    | "Gemma4ForCausalLM"
                    | "Gemma4UnifiedForConditionalGeneration"
                    | "Gemma4UnifiedForCausalLM",
                loader: Gemma4Loader, feature: "models-gemma",
            },
            MuseGlimmer {
                cli: "muse_glimmer" | "museglimmer",
                hf: "MuseGlimmerForConditionalGeneration",
                loader: MuseGlimmerLoader,
                feature: "models-qwen",
            },
            MuseSpark {
                cli: "muse_spark",
                hf: "MuseSparkForConditionalGeneration",
                loader: MuseSparkLoader,
                feature: "models-qwen",
            },
            DiffusionGemma { cli: "diffusiongemma", hf: "DiffusionGemmaForBlockDiffusion", loader: DiffusionGemmaLoader, feature: "models-gemma" },
            PaddleOcrVl { cli: "paddleocr_vl", hf: "PaddleOCRVLForConditionalGeneration", loader: PaddleOcrVlLoader, feature: "models-other" },
            KimiVl { cli: "kimi_vl", hf: "KimiVLForConditionalGeneration", loader: KimiVlLoader, feature: "models-deepseek" },
            KimiK25 {
                cli: "kimi_k25",
                hf: "KimiK25ForConditionalGeneration" | "Kimi_K25ForConditionalGeneration",
                loader: KimiK25Loader,
                feature: "models-deepseek",
            },
            Glm4v {
                cli: "glm4v" | "glm46v" | "glm_ocr" | "glm-ocr",
                hf: "Glm4vForConditionalGeneration"
                    | "Glm46VForConditionalGeneration"
                    | "GlmOcrForConditionalGeneration",
                loader: Glm4vLoader,
                feature: "models-deepseek",
            },
            Glm4vMoe {
                cli: "glm4v_moe" | "glm4v-moe",
                hf: "Glm4vMoeForConditionalGeneration",
                loader: Glm4vMoeLoader,
                feature: "models-deepseek",
            },
            Glm5v {
                cli: "glm5v",
                hf: "Glm5vForConditionalGeneration",
                loader: Glm5vLoader,
                feature: "models-deepseek",
            },
            Glm5NextVl {
                cli: "glm5_next_vl",
                hf: "Glm5NextForConditionalGeneration",
                loader: Glm5NextVlLoader,
                feature: "models-deepseek",
            },
            Cohere2Vision {
                cli: "cohere2_vision",
                hf: "Cohere2VisionForConditionalGeneration",
                loader: Cohere2VisionLoader,
                feature: "models-other",
            },
            Step3p7 {
                cli: "step3p7",
                hf: "Step3p7ForConditionalGeneration",
                loader: Step3p7Loader,
                feature: "models-other",
            },
            Step3Vl {
                cli: "step3vl",
                hf: "StepVLForConditionalGeneration",
                loader: Step3VlLoader,
                feature: "models-other",
            },
            Dots3NoteMm {
                cli: "dots3_note_mm",
                hf: "Dots3NoteForCausalLM" | "Dots3NoteForConditionalGeneration",
                loader: Dots3NoteMmLoader,
                feature: "models-deepseek",
            },
            MimoV2Mm {
                cli: "mimo_v2_mm",
                hf: "MiMoV2ForCausalLM",
                loader: MimoV2MmLoader,
                feature: "models-other",
            },
            HunYuanVL {
                cli: "hunyuan_vl",
                hf: "HunYuanVLForConditionalGeneration",
                loader: HunYuanVLLoader,
                feature: "models-other",
            },
            Hy4FlashVl {
                cli: "hy_v4_flash_vl",
                hf: "HYV4FlashForConditionalGeneration",
                loader: Hy4FlashVlLoader,
                feature: "models-deepseek",
            },
            MinimaxM3Vl {
                cli: "minimax_m3_vl",
                hf: "MiniMaxM3SparseForConditionalGeneration"
                    | "MiniMaxM3VLForConditionalGeneration",
                loader: MinimaxM3VlLoader,
                feature: "models-other",
            },
        }
    };
}

normal_loader_table!(normal_loader_types);
multimodal_loader_table!(multimodal_loader_types);

/// Whether `config` is NemoChonk's `params.json`, which names no architecture.
pub fn is_nemochonk_params(config: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(config).is_ok_and(|config| {
        config.get("architectures").is_none()
            && config.get("hybrid_layer_pattern").is_some()
            && config.get("gdp").is_some()
    })
}

impl NormalLoaderType {
    /// Checkpoints too large to have been run: a tiny model in their layout agrees with a reference, and that is all.
    pub fn is_unproven_on_published_weights(&self) -> bool {
        matches!(
            self,
            Self::DeepSeekV32
                | Self::DeepSeekV4
                | Self::GlmMoeDsa
                | Self::GlmLoop
                | Self::Glm5Next
                | Self::KimiK3
                | Self::Minimax01
                | Self::MinimaxM2
                | Self::MinimaxM3
                | Self::Beam
                | Self::Mistral4
                | Self::MistralLarge4
                | Self::Zaya1
                | Self::Dots1
                | Self::Dots3Note
                | Self::Rnd1
                | Self::Hy3
                | Self::Hy4
                | Self::Hy4Flash
                | Self::Step3p5
                | Self::SarvamMla
                | Self::MimoV2
                | Self::Dbrx
                | Self::Arctic
        )
    }
}

impl MultimodalLoaderType {
    /// Checkpoints too large to have been run: a tiny model in their layout agrees with a reference, and that is all.
    pub fn is_unproven_on_published_weights(&self) -> bool {
        matches!(
            self,
            Self::DeepSeekV4Vl
                | Self::KimiK3Vl
                | Self::KimiK25
                | Self::Glm4vMoe
                | Self::Glm5v
                | Self::Glm5NextVl
                | Self::Hy4FlashVl
                | Self::MinimaxM3Vl
                | Self::MistralSmall4
                | Self::Cohere2Vision
                | Self::Step3p7
                | Self::MimoV2Mm
                | Self::Dots3NoteMm
                | Self::MuseSpark
        )
    }
}

/// The multimodal loader of a config that names its class in `text_config` alone, as Mage-VL-Cowork's does.
pub fn loader_named_by_text_config(config: &str) -> Option<MultimodalLoaderType> {
    let config: serde_json::Value = serde_json::from_str(config).ok()?;
    if config
        .get("architectures")
        .is_some_and(|named| !named.is_null())
    {
        return None;
    }
    let class = config["text_config"]["architectures"][0].as_str()?;
    MultimodalLoaderType::from_causal_lm_name(class).ok()
}
