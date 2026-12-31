mod routed_decoders;

use self::routed_decoders::{
    build_afmoe_family, build_aion, build_bailing_moe, build_bailing_moe_v3, build_domyn_edge,
    build_flint, build_grovemoe, build_k2_horizon, build_maion_coder, build_mellum,
    build_minicpm5_moe, build_ricursive, build_smallthinker, build_spark2_5,
};
use super::normal_registry::{
    CanonicalGgufArchitecture, GGUF_LOADER_COUNT, GgufDescriptor, schema_for,
};
#[cfg(test)]
use super::normal_registry::{NORMAL_MODEL_ADAPTERS, NativeModelAdapter};
use inference_nn::{
    gdn::GDN_V_HEAD_LAYOUT_CONFIG_KEY, loaders::NormalLoaderType, t5::gguf_names::T5_GGUF_GATE,
};
use inference_tensor::quantized::gguf_file::Value as GgufValue;
use serde_json::{Map as JsonMap, Value as JsonValue, json};
use std::{collections::HashMap, error::Error, fmt, num::TryFromIntError};

// llama.cpp's converter folds these muP multipliers into the weights, so a checkpoint's config beside its GGUF must not
// apply them again
const FALCON_H1_FOLDED_MULTIPLIERS: [&str; 9] = [
    "embedding_multiplier",
    "lm_head_multiplier",
    "attention_in_multiplier",
    "attention_out_multiplier",
    "key_multiplier",
    "ssm_in_multiplier",
    "ssm_out_multiplier",
    "ssm_multipliers",
    "mlp_multipliers",
];
const KORMO_ARCHITECTURE: &str = "KORMoForCausalLM";
const INTERNLM_ARCHITECTURES: [&str; 2] = ["InternLM2ForCausalLM", "InternLM3ForCausalLM"];
const DOTS3_LATENT_RESCALE_KEY: &str = "apply_mla_qkv_lora_rescale";
const JAIS_FOLDED_MULTIPLIERS: [&str; 5] = [
    "mup_embeddings_scale",
    "embeddings_scale",
    "mup_output_alpha",
    "mup_width_scale",
    "width_scale",
];
const DEFAULT_ROPE_THETA: f64 = 10_000.0;
const GEMMA2_27B_LAYER_COUNT: usize = 46;
const GPT_OSS_ALPHA: f64 = 1.702;
const GPT_OSS_SWIGLU_LIMIT: f64 = 7.0;
const GPT_OSS_SWA_PERIOD: usize = 2;
const SMOLLM3_NO_ROPE_INTERVAL: usize = 4;
/// Mistral Small 4's published query temperature, which llama.cpp's converter leaves out of the file.
const MISTRAL4_TEMPERATURE_SCALE: f64 = 0.1;

type BuilderFn = fn(&MetadataView<'_>) -> SynthesisResult<JsonValue>;
type SynthesisResult<T> = Result<T, NormalConfigSynthesisError>;

#[derive(Debug)]
pub struct NormalConfigSynthesisError {
    message: String,
}

impl NormalConfigSynthesisError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for NormalConfigSynthesisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for NormalConfigSynthesisError {}

#[derive(Debug)]
pub struct NormalConfigBuilder {
    pub loader: NormalLoaderType,
    build: BuilderFn,
}

pub const NORMAL_CONFIG_BUILDERS: &[NormalConfigBuilder; GGUF_LOADER_COUNT] = &[
    NormalConfigBuilder {
        loader: NormalLoaderType::Mistral,
        build: build_mistral,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Gemma,
        build: build_gemma,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Mixtral,
        build: build_mixtral,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Llama,
        build: build_llama,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Phi2,
        build: build_phi2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Phi3,
        build: build_phi3,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Qwen2,
        build: build_qwen2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Gemma2,
        build: build_gemma2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Starcoder2,
        build: build_starcoder2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Phi3_5MoE,
        build: build_phi3_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::DeepSeekV2,
        build: build_deepseek_v2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Mistral4,
        build: build_mistral4,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::MistralLarge4,
        build: build_mistral_large4,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::DeepSeekV3,
        build: build_deepseek_v3,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::DeepSeekV32,
        build: build_deepseek_v32,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::DeepSeekV4,
        build: build_deepseek_v4,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Qwen3,
        build: build_qwen3,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GLM4,
        build: build_glm4,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GLM4MoeLite,
        build: build_glm4_moe_lite,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GLM4Moe,
        build: build_glm4_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GlmMoeDsa,
        build: build_glm_moe_dsa,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GlmLoop,
        build: build_glm_loop,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Qwen,
        build: build_qwen1,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Qwen2Moe,
        build: build_qwen2_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Qwen3Moe,
        build: build_qwen3_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::SmolLm3,
        build: build_smollm3,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Granite,
        build: build_granite,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GraniteMoe,
        build: build_granite,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GraniteMoeShared,
        build: build_granite,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GraniteMoeHybrid,
        build: build_granite,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GraniteSwa,
        build: build_granite,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GraniteMoeSwa,
        build: build_granite,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Olmo,
        build: build_olmo,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Olmo2,
        build: build_olmo2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Olmo3,
        build: build_olmo2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Ernie4_5,
        build: build_ernie4_5,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Ernie4_5Moe,
        build: build_ernie4_5_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Olmoe,
        build: build_olmoe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GptOss,
        build: build_gpt_oss,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::HunYuanDenseV1,
        build: build_hunyuan_dense,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::HunYuanMoEV1,
        build: build_hunyuan_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Qwen3Next,
        build: build_qwen3_next,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Qwen3_5,
        build: build_qwen35,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Qwen3_5Moe,
        build: build_qwen35_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Qwen4Exp,
        build: build_qwen4exp,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::CloverMoe,
        build: build_clover_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Lfm2,
        build: build_lfm2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Lfm3,
        build: build_lfm3,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Lfm2Moe,
        build: build_lfm2_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Inkling2Loop,
        build: build_inkling2_loop,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::NemotronH,
        build: build_nemotron_h,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::NemotronHPuzzle,
        build: build_nemotron_h,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::FalconH1,
        build: build_falcon_h1,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Mamba2,
        build: build_mamba2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Mamba,
        build: build_mamba,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::FalconMamba,
        build: build_mamba,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Jamba,
        build: build_jamba,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Rwkv7,
        build: build_rwkv7,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Rwkv6,
        build: build_rwkv6,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Arwkv,
        build: build_arwkv7,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Qrwkv6,
        build: build_rwkv6qwen2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::KimiLinear,
        build: build_kimi_linear,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Raon1Mini,
        build: build_raon1_mini,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::KimiK3,
        build: build_kimi_k3,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::NemoChonk,
        build: build_nemochonk,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Glm5Next,
        build: build_glm5_next,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::SeedOss,
        build: build_seed_oss,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::T5,
        build: build_t5,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Llada,
        build: build_llada,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Dream,
        build: build_dream,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::LladaMoe,
        build: build_llada_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Rnd1,
        build: build_rnd1,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Chameleon,
        build: build_chameleon,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Afmoe,
        build: build_afmoe_family,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Spark2_5,
        build: build_spark2_5,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::SmallThinker,
        build: build_smallthinker,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GroveMoe,
        build: build_grovemoe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Gpt2,
        build: build_gpt2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Bloom,
        build: build_bloom,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Mpt,
        build: build_mpt,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Falcon,
        build: build_falcon,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::BigCode,
        build: build_bigcode,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::StableLm,
        build: build_stablelm,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Xverse,
        build: build_xverse,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Orion,
        build: build_orion,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Grok,
        build: build_grok,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Nemotron,
        build: build_nemotron,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Dbrx,
        build: build_dbrx,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Arctic,
        build: build_arctic,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Talkie,
        build: build_talkie,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::OpenElm,
        build: build_openelm,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Deci,
        build: build_deci,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Plm,
        build: build_plm,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::HrmText,
        build: build_hrm_text,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Maincoder,
        build: build_maincoder,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::MaionCoder,
        build: build_maion_coder,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::MiniCpm5Moe,
        build: build_minicpm5_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Metis16,
        build: build_metis16,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Limite,
        build: build_limite,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Quark,
        build: build_quark,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::DomynEdge,
        build: build_domyn_edge,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::ChatGlm,
        build: build_chatglm,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Refact,
        build: build_refact,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Baichuan,
        build: build_baichuan,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::GptNeoX,
        build: build_gpt_neox,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Flint,
        build: build_flint,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Mellum,
        build: build_mellum,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Aion,
        build: build_aion,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Ricursive,
        build: build_ricursive,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Zaya1,
        build: build_zaya1,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Ergo,
        build: build_ergo,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::K2Horizon,
        build: build_k2_horizon,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::BailingMoe,
        build: build_bailing_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::BailingMoeV2,
        build: build_bailing_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::SarvamMoe,
        build: build_bailing_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::BailingMoeV3,
        build: build_bailing_moe_v3,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::MiniCpm,
        build: build_minicpm,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::MiniCpm3,
        build: build_minicpm3,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Arcee,
        build: build_arcee,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Apertus,
        build: build_apertus,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Nanbeige,
        build: build_nanbeige,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Jais2,
        build: build_jais2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Plamo,
        build: build_plamo,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Plamo2,
        build: build_plamo2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Plamo3,
        build: build_plamo3,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Jais,
        build: build_jais,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Beam,
        build: build_beam,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Maple,
        build: build_maple,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::BitNet,
        build: build_bitnet,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Exaone,
        build: build_exaone,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Cohere,
        build: build_cohere,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Cohere2,
        build: build_cohere2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Cohere2Moe,
        build: build_cohere2_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Dots1,
        build: build_dots1,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Dots3Note,
        build: build_dots3_note,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Hy4,
        build: build_hy4,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Hy4Flash,
        build: build_hy4_flash,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Xing4_0,
        build: build_xing4_0,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Hy3,
        build: build_hy3,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Step3p5,
        build: build_step35,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::MimoV2,
        build: build_mimo2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::ExaoneMoe,
        build: build_exaone_moe,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Exaone4,
        build: build_exaone4,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::Minimax01,
        build: build_minimax_01,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::MinimaxM2,
        build: build_minimax_m2,
    },
    NormalConfigBuilder {
        loader: NormalLoaderType::MinimaxM3,
        build: build_minimax_m3,
    },
];

pub fn synthesize_normal_config(
    loader: &NormalLoaderType,
    metadata: &HashMap<String, GgufValue>,
    tensor_names: &[String],
) -> SynthesisResult<String> {
    let value = synthesize_normal_config_value(loader, metadata, tensor_names)?;
    serde_json::to_string(&value).map_err(|error| {
        NormalConfigSynthesisError::new(format!(
            "Failed to serialize synthesized `{loader}` config: {error}"
        ))
    })
}

pub fn synthesize_normal_config_value(
    loader: &NormalLoaderType,
    metadata: &HashMap<String, GgufValue>,
    tensor_names: &[String],
) -> SynthesisResult<JsonValue> {
    let view = MetadataView::new(loader, metadata, tensor_names)?;
    let builder = NORMAL_CONFIG_BUILDERS
        .iter()
        .find(|builder| &builder.loader == loader)
        .ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "No standalone GGUF config builder is registered for `{loader}`"
            ))
        })?;
    let value = (builder.build)(&view)?;
    with_reload_identity(loader, value)
}

fn with_reload_identity(
    loader: &NormalLoaderType,
    mut value: JsonValue,
) -> SynthesisResult<JsonValue> {
    let object = value.as_object_mut().ok_or_else(|| {
        NormalConfigSynthesisError::new(format!(
            "Synthesized `{loader}` config must be a JSON object"
        ))
    })?;
    object.insert(
        "architectures".to_string(),
        json!([loader.causal_lm_name()]),
    );
    set_model_type(object, loader);
    Ok(value)
}

/// Names the loader's own model type, but in AFMoE's config, whose reader tells the layouts it covers apart by it.
fn set_model_type(config: &mut JsonMap<String, JsonValue>, loader: &NormalLoaderType) {
    if !matches!(loader, NormalLoaderType::Afmoe) || !config.contains_key("model_type") {
        config.insert("model_type".to_string(), json!(loader.model_type_name()));
    }
}

pub fn normal_loader_hint_from_external_config(
    config: &str,
) -> anyhow::Result<Option<NormalLoaderType>> {
    let value: JsonValue = serde_json::from_str(config)
        .map_err(|error| anyhow::anyhow!("External model config is not valid JSON: {error}"))?;
    let object = value.as_object().ok_or_else(|| {
        anyhow::anyhow!("External model config must be a JSON object, got {value}")
    })?;
    loader_hint_from_config_object(object)
}

pub fn normalize_external_normal_config(
    loader: &NormalLoaderType,
    architecture: CanonicalGgufArchitecture,
    config: &str,
) -> anyhow::Result<String> {
    let value: JsonValue = serde_json::from_str(config)
        .map_err(|error| anyhow::anyhow!("External model config is not valid JSON: {error}"))?;
    let object = value.as_object().ok_or_else(|| {
        anyhow::anyhow!("External model config must be a JSON object, got {value}")
    })?;
    let hint = loader_hint_from_config_object(object)?;
    if let Some(hint) = hint.as_ref() {
        anyhow::ensure!(
            hint == loader,
            "External config selects native `{hint}` but GGUF resolution selected `{loader}`"
        );
    }

    let Some(shape) = external_config_shape(object)? else {
        let mut text_config = object.clone();
        text_config.insert("quantization_config".to_string(), JsonValue::Null);
        if matches!(
            architecture,
            CanonicalGgufArchitecture::Qwen35 | CanonicalGgufArchitecture::Qwen35Moe
        ) {
            text_config.insert(GDN_V_HEAD_LAYOUT_CONFIG_KEY.to_string(), json!("tiled"));
        }
        let folded: &[&str] = match architecture {
            CanonicalGgufArchitecture::FalconH1 => &FALCON_H1_FOLDED_MULTIPLIERS,
            CanonicalGgufArchitecture::Jais => &JAIS_FOLDED_MULTIPLIERS,
            _ => &[],
        };
        for key in folded {
            text_config.remove(*key);
        }
        if architecture == CanonicalGgufArchitecture::Dots3Note {
            text_config.insert(DOTS3_LATENT_RESCALE_KEY.to_string(), json!(false));
        }
        // their dynamic scaling acts past the context only, and Llama's config has no such type
        if first_config_architecture(object)?
            .is_some_and(|name| INTERNLM_ARCHITECTURES.contains(&name))
        {
            text_config.remove("rope_scaling");
        }
        if first_config_architecture(object)? == Some(KORMO_ARCHITECTURE) {
            text_config.insert("qkv_bias".to_string(), json!(false));
        }
        text_config.insert(
            "architectures".to_string(),
            json!([loader.causal_lm_name()]),
        );
        set_model_type(&mut text_config, loader);
        return serde_json::to_string(&text_config)
            .map_err(|error| anyhow::anyhow!("Failed to serialize native text config: {error}"));
    };
    let expected_loader = shape.loader();
    anyhow::ensure!(
        &expected_loader == loader,
        "{} external config requires native `{expected_loader}`, not `{loader}`",
        shape.label()
    );

    let mut text_config = match shape {
        ExternalConfigShape::Nested(_) => object
            .get("text_config")
            .and_then(JsonValue::as_object)
            .cloned()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "{} external config requires an object-valued `text_config` for native text loading",
                    shape.label()
                )
            })?,
        ExternalConfigShape::Qwen35Text | ExternalConfigShape::Qwen35MoeText => object.clone(),
    };
    if let Some(nested_hint) = loader_hint_from_config_object(&text_config)? {
        anyhow::ensure!(
            &nested_hint == loader,
            "{} text config selects native `{nested_hint}` instead of `{loader}`",
            shape.label()
        );
    }

    text_config.insert("quantization_config".to_string(), JsonValue::Null);
    if matches!(
        shape,
        ExternalConfigShape::Nested(NestedTextConfig::Qwen35 | NestedTextConfig::Qwen35Moe)
            | ExternalConfigShape::Qwen35Text
            | ExternalConfigShape::Qwen35MoeText
    ) && let Some(tie_word_embeddings) = object.get("tie_word_embeddings")
    {
        text_config.insert(
            "tie_word_embeddings".to_string(),
            tie_word_embeddings.clone(),
        );
    }
    if matches!(
        architecture,
        CanonicalGgufArchitecture::Qwen35 | CanonicalGgufArchitecture::Qwen35Moe
    ) {
        text_config.insert(GDN_V_HEAD_LAYOUT_CONFIG_KEY.to_string(), json!("tiled"));
    }
    text_config.insert(
        "architectures".to_string(),
        json!([loader.causal_lm_name()]),
    );
    set_model_type(&mut text_config, loader);

    serde_json::to_string(&text_config).map_err(|error| {
        anyhow::anyhow!(
            "Failed to serialize {} native text config: {error}",
            shape.label()
        )
    })
}

/// An external config over a GGUF's tensors. An `output.weight` is the head whatever the config ties, as in llama.cpp:
/// a checkpoint that ties its head may still store one (Qwen3-0.6B). An untied config needs it.
pub fn tie_head_as_stored(config: String, tensor_names: &[String]) -> anyhow::Result<String> {
    const TIED: &str = "tie_word_embeddings";
    let mut value: JsonValue = serde_json::from_str(&config)
        .map_err(|error| anyhow::anyhow!("Native model config is not valid JSON: {error}"))?;
    let Some(tied) = value.get(TIED).and_then(JsonValue::as_bool) else {
        return Ok(config);
    };
    let has_output = tensor_names.iter().any(|name| name == "output.weight");
    anyhow::ensure!(
        tied || has_output,
        "Model config has `{TIED}=false`, but the GGUF has no `output.weight`"
    );
    if tied && has_output {
        value[TIED] = json!(false);
        return Ok(value.to_string());
    }
    Ok(config)
}

fn loader_hint_from_config_object(
    object: &JsonMap<String, JsonValue>,
) -> anyhow::Result<Option<NormalLoaderType>> {
    if let Some(architecture) = first_config_architecture(object)? {
        return normal_loader_from_architecture(architecture).map(Some);
    }

    match config_model_type(object)? {
        Some("mistral3") => Ok(Some(NormalLoaderType::Mistral)),
        Some("lfm2_vl") => Ok(Some(NormalLoaderType::Lfm2)),
        Some("lfm3_vl" | "lfm3_omni") => Ok(Some(NormalLoaderType::Lfm3)),
        Some("qwen3_5" | "qwen3_5_text") => Ok(Some(NormalLoaderType::Qwen3_5)),
        Some("qwen3_5_moe" | "qwen3_5_moe_text") => Ok(Some(NormalLoaderType::Qwen3_5Moe)),
        _ => Ok(None),
    }
}

fn normal_loader_from_architecture(architecture: &str) -> anyhow::Result<NormalLoaderType> {
    match architecture {
        "Mistral3ForConditionalGeneration" => return Ok(NormalLoaderType::Mistral),
        "Lfm2VlForConditionalGeneration" => return Ok(NormalLoaderType::Lfm2),
        "Lfm3VlForConditionalGeneration" | "Lfm3OmniForConditionalGeneration" => {
            return Ok(NormalLoaderType::Lfm3);
        }
        "Qwen3_5ForConditionalGeneration" | "Qwen3_5ForCausalLM" => {
            return Ok(NormalLoaderType::Qwen3_5);
        }
        "Qwen3_5MoeForConditionalGeneration" | "Qwen3_5MoeForCausalLM" => {
            return Ok(NormalLoaderType::Qwen3_5Moe);
        }
        // converted to Llama's layout
        name if INTERNLM_ARCHITECTURES.contains(&name) => return Ok(NormalLoaderType::Llama),
        _ => {}
    }
    NormalLoaderType::from_causal_lm_name(architecture).map_err(|_| {
        anyhow::anyhow!(
            "External config architecture `{architecture}` is not a supported native text model"
        )
    })
}

#[derive(Clone, Copy)]
enum NestedTextConfig {
    Mistral3,
    Lfm2Vl,
    Lfm3Vl,
    Qwen35,
    Qwen35Moe,
}

#[derive(Clone, Copy)]
enum ExternalConfigShape {
    Nested(NestedTextConfig),
    Qwen35Text,
    Qwen35MoeText,
}

impl ExternalConfigShape {
    fn loader(self) -> NormalLoaderType {
        match self {
            Self::Nested(NestedTextConfig::Mistral3) => NormalLoaderType::Mistral,
            Self::Nested(NestedTextConfig::Lfm2Vl) => NormalLoaderType::Lfm2,
            Self::Nested(NestedTextConfig::Lfm3Vl) => NormalLoaderType::Lfm3,
            Self::Nested(NestedTextConfig::Qwen35) | Self::Qwen35Text => NormalLoaderType::Qwen3_5,
            Self::Nested(NestedTextConfig::Qwen35Moe) | Self::Qwen35MoeText => {
                NormalLoaderType::Qwen3_5Moe
            }
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Nested(NestedTextConfig::Mistral3) => "Mistral3",
            Self::Nested(NestedTextConfig::Lfm2Vl) => "LFM2-VL",
            Self::Nested(NestedTextConfig::Lfm3Vl) => "LFM3-VL or LFM3-Omni",
            Self::Nested(NestedTextConfig::Qwen35) | Self::Qwen35Text => "Qwen3.5",
            Self::Nested(NestedTextConfig::Qwen35Moe) | Self::Qwen35MoeText => "Qwen3.5 MoE",
        }
    }
}

fn external_config_shape(
    object: &JsonMap<String, JsonValue>,
) -> anyhow::Result<Option<ExternalConfigShape>> {
    let architecture = first_config_architecture(object)?;
    let model_type = config_model_type(object)?;
    if architecture == Some("Mistral3ForConditionalGeneration") || model_type == Some("mistral3") {
        return Ok(Some(ExternalConfigShape::Nested(
            NestedTextConfig::Mistral3,
        )));
    }
    if architecture == Some("Lfm2VlForConditionalGeneration") || model_type == Some("lfm2_vl") {
        return Ok(Some(ExternalConfigShape::Nested(NestedTextConfig::Lfm2Vl)));
    }
    if matches!(
        architecture,
        Some("Lfm3VlForConditionalGeneration" | "Lfm3OmniForConditionalGeneration")
    ) || matches!(model_type, Some("lfm3_vl" | "lfm3_omni"))
    {
        return Ok(Some(ExternalConfigShape::Nested(NestedTextConfig::Lfm3Vl)));
    }
    if architecture == Some("Qwen3_5ForConditionalGeneration") || model_type == Some("qwen3_5") {
        return Ok(Some(ExternalConfigShape::Nested(NestedTextConfig::Qwen35)));
    }
    if architecture == Some("Qwen3_5ForCausalLM") || model_type == Some("qwen3_5_text") {
        return Ok(Some(ExternalConfigShape::Qwen35Text));
    }
    if architecture == Some("Qwen3_5MoeForConditionalGeneration")
        || model_type == Some("qwen3_5_moe")
    {
        return Ok(Some(ExternalConfigShape::Nested(
            NestedTextConfig::Qwen35Moe,
        )));
    }
    if architecture == Some("Qwen3_5MoeForCausalLM") || model_type == Some("qwen3_5_moe_text") {
        return Ok(Some(ExternalConfigShape::Qwen35MoeText));
    }
    Ok(None)
}

fn first_config_architecture(object: &JsonMap<String, JsonValue>) -> anyhow::Result<Option<&str>> {
    Ok(match object.get("architectures") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Array(architectures)) => match architectures.first() {
            None => None,
            Some(JsonValue::String(architecture)) => Some(architecture.as_str()),
            Some(value) => {
                anyhow::bail!("External config `architectures[0]` must be a string, got {value}")
            }
        },
        Some(value) => {
            anyhow::bail!("External config `architectures` must be an array, got {value}")
        }
    })
}

fn config_model_type(object: &JsonMap<String, JsonValue>) -> anyhow::Result<Option<&str>> {
    Ok(match object.get("model_type") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::String(model_type)) => Some(model_type.as_str()),
        Some(value) => {
            anyhow::bail!("External config `model_type` must be a string, got {value}")
        }
    })
}

struct MetadataView<'a> {
    loader: &'a NormalLoaderType,
    architecture: CanonicalGgufArchitecture,
    metadata: &'a HashMap<String, GgufValue>,
    tensor_names: &'a [String],
}

impl<'a> MetadataView<'a> {
    fn new(
        loader: &'a NormalLoaderType,
        metadata: &'a HashMap<String, GgufValue>,
        tensor_names: &'a [String],
    ) -> SynthesisResult<Self> {
        let architecture_value = metadata.get("general.architecture").ok_or_else(|| {
            NormalConfigSynthesisError::new(
                "GGUF metadata is missing required key `general.architecture`",
            )
        })?;
        let architecture_name = value_string(architecture_value).ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "GGUF metadata `general.architecture` must be a string, got {architecture_value:?}"
            ))
        })?;
        let architecture = architecture_name.parse().map_err(
            |error: super::normal_registry::NormalGgufRegistryError| {
                NormalConfigSynthesisError::new(error.to_string())
            },
        )?;
        let schema = schema_for(architecture);
        if !schema.compatible_loaders.contains(loader) {
            return Err(NormalConfigSynthesisError::new(format!(
                "GGUF architecture `{architecture}` cannot synthesize native `{loader}` config; compatible loaders are {:?}",
                schema.compatible_loaders
            )));
        }

        let metadata_keys = metadata.keys().map(String::as_str).collect::<Vec<_>>();
        let tensor_refs = tensor_names.iter().map(String::as_str).collect::<Vec<_>>();
        let descriptor = GgufDescriptor::new(architecture.as_str(), &metadata_keys, &tensor_refs)
            .map_err(|error| NormalConfigSynthesisError::new(error.to_string()))?;
        schema
            .validate(&descriptor)
            .map_err(|error| NormalConfigSynthesisError::new(error.to_string()))?;

        Ok(Self {
            loader,
            architecture,
            metadata,
            tensor_names,
        })
    }

    fn key(&self, suffix: &str) -> String {
        format!("{}.{suffix}", self.architecture.as_str())
    }

    fn value(&self, suffix: &str) -> Option<&GgufValue> {
        self.metadata.get(&self.key(suffix))
    }

    fn required_value(&self, suffix: &str) -> SynthesisResult<&GgufValue> {
        self.value(suffix).ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "Standalone `{}` config requires GGUF metadata `{}`; provide the original Hugging Face config if this GGUF omitted it",
                self.loader,
                self.key(suffix)
            ))
        })
    }

    fn required_usize(&self, suffix: &str) -> SynthesisResult<usize> {
        let key = self.key(suffix);
        value_usize(self.required_value(suffix)?).ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{key}` must be a non-negative integer fitting this platform"
            ))
        })
    }

    fn optional_usize(&self, suffix: &str) -> SynthesisResult<Option<usize>> {
        let key = self.key(suffix);
        self.value(suffix)
            .map(|value| {
                value_usize(value).ok_or_else(|| {
                    NormalConfigSynthesisError::new(format!(
                        "GGUF metadata `{key}` must be a non-negative integer fitting this platform"
                    ))
                })
            })
            .transpose()
    }

    fn required_uniform_usize(&self, suffix: &str) -> SynthesisResult<usize> {
        let values = self.required_usize_values(suffix)?;
        uniform_value(self, suffix, &values)
    }

    fn required_uniform_nonzero_usize(&self, suffix: &str) -> SynthesisResult<usize> {
        let values = self.required_usize_values(suffix)?;
        let nonzero = values
            .into_iter()
            .filter(|value| *value != 0)
            .collect::<Vec<_>>();
        if nonzero.is_empty() {
            return Err(NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{}` has no non-zero value",
                self.key(suffix)
            )));
        }
        uniform_value(self, suffix, &nonzero)
    }

    fn optional_usize_values(&self, suffix: &str) -> SynthesisResult<Option<Vec<usize>>> {
        if self.value(suffix).is_none() {
            return Ok(None);
        }
        self.required_usize_values(suffix).map(Some)
    }

    fn required_usize_values(&self, suffix: &str) -> SynthesisResult<Vec<usize>> {
        let key = self.key(suffix);
        values_usize(self.required_value(suffix)?).ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{key}` must be an integer or integer array"
            ))
        })
    }

    fn per_layer_usize(
        &self,
        suffix: &str,
        layer_count: usize,
    ) -> SynthesisResult<Option<Vec<usize>>> {
        let Some(value) = self.value(suffix) else {
            return Ok(None);
        };
        let key = self.key(suffix);
        let values = values_usize(value).ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{key}` must be an integer or integer array"
            ))
        })?;
        if values.len() == 1 {
            return Ok(Some(vec![values[0]; layer_count]));
        }
        if values.len() != layer_count {
            return Err(NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{key}` has {} entries for {layer_count} layers",
                values.len()
            )));
        }
        Ok(Some(values))
    }

    fn required_f64(&self, suffix: &str) -> SynthesisResult<f64> {
        let key = self.key(suffix);
        value_f64(self.required_value(suffix)?).ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{key}` must be a floating-point number"
            ))
        })
    }

    fn optional_f64(&self, suffix: &str) -> SynthesisResult<Option<f64>> {
        let key = self.key(suffix);
        self.value(suffix)
            .map(|value| {
                value_f64(value).ok_or_else(|| {
                    NormalConfigSynthesisError::new(format!(
                        "GGUF metadata `{key}` must be a floating-point number"
                    ))
                })
            })
            .transpose()
    }

    fn optional_bool(&self, suffix: &str) -> SynthesisResult<Option<bool>> {
        let key = self.key(suffix);
        self.value(suffix)
            .map(|value| {
                value_bool(value).ok_or_else(|| {
                    NormalConfigSynthesisError::new(format!(
                        "GGUF metadata `{key}` must be a boolean"
                    ))
                })
            })
            .transpose()
    }

    fn optional_raw_bool(&self, key: &str) -> SynthesisResult<Option<bool>> {
        self.metadata
            .get(key)
            .map(|value| {
                value_bool(value).ok_or_else(|| {
                    NormalConfigSynthesisError::new(format!(
                        "GGUF metadata `{key}` must be a boolean"
                    ))
                })
            })
            .transpose()
    }

    fn optional_raw_f64_values(&self, key: &str) -> SynthesisResult<Option<Vec<f64>>> {
        self.metadata
            .get(key)
            .map(|value| {
                values_f64(value).ok_or_else(|| {
                    NormalConfigSynthesisError::new(format!(
                        "GGUF metadata `{key}` must be a floating-point number or array"
                    ))
                })
            })
            .transpose()
    }

    fn optional_string(&self, suffix: &str) -> SynthesisResult<Option<&str>> {
        let key = self.key(suffix);
        self.value(suffix)
            .map(|value| {
                value_string(value).ok_or_else(|| {
                    NormalConfigSynthesisError::new(format!(
                        "GGUF metadata `{key}` must be a string"
                    ))
                })
            })
            .transpose()
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.tensor_names.iter().any(|tensor| tensor == name)
    }

    fn has_tensor_marker(&self, marker: &str) -> bool {
        self.tensor_names
            .iter()
            .any(|tensor| tensor.contains(marker))
    }

    fn layer_has_tensor(&self, layer: usize, marker: &str) -> bool {
        let prefix = format!("blk.{layer}.");
        self.tensor_names
            .iter()
            .any(|tensor| tensor.starts_with(&prefix) && tensor.contains(marker))
    }

    fn vocab_size(&self) -> SynthesisResult<usize> {
        if let Some(size) = self.optional_usize("vocab_size")? {
            return Ok(size);
        }
        let tokens = self.metadata.get("tokenizer.ggml.tokens").ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "Standalone `{}` config requires either `{}` or `tokenizer.ggml.tokens`",
                self.loader,
                self.key("vocab_size")
            ))
        })?;
        match tokens {
            GgufValue::Array(tokens) => Ok(tokens.len()),
            _ => Err(NormalConfigSynthesisError::new(
                "GGUF metadata `tokenizer.ggml.tokens` must be an array",
            )),
        }
    }

    fn norm_epsilon(&self) -> SynthesisResult<f64> {
        match (
            self.optional_f64("attention.layer_norm_rms_epsilon")?,
            self.optional_f64("attention.layer_norm_epsilon")?,
        ) {
            (Some(value), _) | (None, Some(value)) => Ok(value),
            (None, None) => Err(NormalConfigSynthesisError::new(format!(
                "Standalone `{}` config requires `{}` or `{}`",
                self.loader,
                self.key("attention.layer_norm_rms_epsilon"),
                self.key("attention.layer_norm_epsilon")
            ))),
        }
    }

    fn rope_theta(&self, architecture_default: Option<f64>) -> SynthesisResult<f64> {
        match self.optional_f64("rope.freq_base")? {
            Some(value) => Ok(value),
            None => architecture_default.ok_or_else(|| {
                NormalConfigSynthesisError::new(format!(
                    "Standalone `{}` config requires GGUF metadata `{}`",
                    self.loader,
                    self.key("rope.freq_base")
                ))
            }),
        }
    }

    fn tie_word_embeddings(&self) -> bool {
        !self.has_tensor("output.weight")
    }

    fn head_dim(&self, hidden_size: usize, head_count: usize) -> SynthesisResult<usize> {
        if let Some(value) = self.optional_usize("attention.key_length")? {
            return Ok(value);
        }
        exact_div(
            self,
            "embedding length / attention head count",
            hidden_size,
            head_count,
        )
    }

    fn sliding_window(&self) -> SynthesisResult<Option<usize>> {
        Ok(self
            .optional_usize("attention.sliding_window")?
            .filter(|window| *window != 0))
    }

    fn expert_gating(&self) -> SynthesisResult<Option<ExpertGating>> {
        let Some(value) = self.optional_usize("expert_gating_func")? else {
            return Ok(None);
        };
        match value {
            1 => Ok(Some(ExpertGating::Softmax)),
            2 => Ok(Some(ExpertGating::Sigmoid)),
            _ => Err(NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{}` has unsupported expert gating value {value}",
                self.key("expert_gating_func")
            ))),
        }
    }

    fn optional_token_id(&self, key: &str) -> SynthesisResult<Option<u32>> {
        let Some(value) = self.metadata.get(key) else {
            return Ok(None);
        };
        let value = value_u64(value).ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{key}` must be a non-negative integer"
            ))
        })?;
        u32::try_from(value).map(Some).map_err(|_| {
            NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{key}` value {value} does not fit a token id"
            ))
        })
    }

    fn bool_array(&self, suffix: &str, layer_count: usize) -> SynthesisResult<Option<Vec<bool>>> {
        let Some(value) = self.value(suffix) else {
            return Ok(None);
        };
        let key = self.key(suffix);
        let GgufValue::Array(values) = value else {
            return Err(NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{key}` must be a boolean array"
            )));
        };
        if values.len() != layer_count {
            return Err(NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{key}` has {} entries for {layer_count} layers",
                values.len()
            )));
        }
        values
            .iter()
            .map(|value| {
                value_bool(value).ok_or_else(|| {
                    NormalConfigSynthesisError::new(format!(
                        "GGUF metadata `{key}` must contain only booleans"
                    ))
                })
            })
            .collect::<SynthesisResult<Vec<_>>>()
            .map(Some)
    }

    fn sliding_pattern(&self, layer_count: usize) -> SynthesisResult<Option<Vec<bool>>> {
        let Some(value) = self.value("attention.sliding_window_pattern") else {
            return Ok(None);
        };
        let key = self.key("attention.sliding_window_pattern");
        match value {
            GgufValue::Array(values) => {
                if values.len() != layer_count {
                    return Err(NormalConfigSynthesisError::new(format!(
                        "GGUF metadata `{key}` has {} entries for {layer_count} layers",
                        values.len()
                    )));
                }
                values
                    .iter()
                    .map(|value| {
                        // MiMo V2's are numbers
                        let sliding = value_usize(value).map(|sliding| sliding != 0);
                        value_bool(value).or(sliding).ok_or_else(|| {
                            NormalConfigSynthesisError::new(format!(
                                "GGUF metadata `{key}` must contain only booleans"
                            ))
                        })
                    })
                    .collect::<SynthesisResult<Vec<_>>>()
                    .map(Some)
            }
            _ => {
                let period = value_usize(value).ok_or_else(|| {
                    NormalConfigSynthesisError::new(format!(
                        "GGUF metadata `{key}` must be a positive period or boolean array"
                    ))
                })?;
                if period == 0 {
                    return Err(NormalConfigSynthesisError::new(format!(
                        "GGUF metadata `{key}` cannot use period zero"
                    )));
                }
                Ok(Some(
                    (0..layer_count)
                        .map(|layer| layer % period < period - 1)
                        .collect(),
                ))
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExpertGating {
    Softmax,
    Sigmoid,
}

struct StandardFields {
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    max_position_embeddings: usize,
    norm_epsilon: f64,
    rope_theta: f64,
    head_dim: usize,
    sliding_window: Option<usize>,
    tie_word_embeddings: bool,
}

impl StandardFields {
    fn read(metadata: &MetadataView<'_>, rope_default: Option<f64>) -> SynthesisResult<Self> {
        let intermediate_size = metadata.required_uniform_usize("feed_forward_length")?;
        Self::read_with_intermediate_size(metadata, rope_default, intermediate_size)
    }

    fn read_with_intermediate_size(
        metadata: &MetadataView<'_>,
        rope_default: Option<f64>,
        intermediate_size: usize,
    ) -> SynthesisResult<Self> {
        let hidden_size = metadata.required_uniform_usize("embedding_length")?;
        let num_attention_heads = metadata.required_uniform_usize("attention.head_count")?;
        Ok(Self {
            vocab_size: metadata.vocab_size()?,
            hidden_size,
            intermediate_size,
            num_hidden_layers: transformer_block_count(metadata)?,
            num_attention_heads,
            // llama.cpp reads a missing head_count_kv as one KV head per query head (older Qwen 1 GGUFs omit it)
            num_key_value_heads: match metadata.optional_usize_values("attention.head_count_kv")? {
                Some(_) => metadata.required_uniform_nonzero_usize("attention.head_count_kv")?,
                None => num_attention_heads,
            },
            max_position_embeddings: metadata.required_usize("context_length")?,
            norm_epsilon: metadata.norm_epsilon()?,
            rope_theta: metadata.rope_theta(rope_default)?,
            head_dim: metadata.head_dim(hidden_size, num_attention_heads)?,
            sliding_window: metadata.sliding_window()?,
            tie_word_embeddings: metadata.tie_word_embeddings(),
        })
    }

    fn rms_json(&self) -> JsonMap<String, JsonValue> {
        let mut config = JsonMap::new();
        config.insert("vocab_size".into(), json!(self.vocab_size));
        config.insert("hidden_size".into(), json!(self.hidden_size));
        config.insert("intermediate_size".into(), json!(self.intermediate_size));
        config.insert("num_hidden_layers".into(), json!(self.num_hidden_layers));
        config.insert(
            "num_attention_heads".into(),
            json!(self.num_attention_heads),
        );
        config.insert(
            "num_key_value_heads".into(),
            json!(self.num_key_value_heads),
        );
        config.insert(
            "max_position_embeddings".into(),
            json!(self.max_position_embeddings),
        );
        config.insert("rms_norm_eps".into(), json!(self.norm_epsilon));
        config.insert("rope_theta".into(), json!(self.rope_theta));
        config.insert("sliding_window".into(), json!(self.sliding_window));
        config.insert(
            "tie_word_embeddings".into(),
            json!(self.tie_word_embeddings),
        );
        config.insert("quantization_config".into(), JsonValue::Null);
        config
    }
}

fn transformer_block_count(metadata: &MetadataView<'_>) -> SynthesisResult<usize> {
    let block_count = metadata.required_usize("block_count")?;
    let nextn_layers = metadata
        .optional_usize("nextn_predict_layers")?
        .unwrap_or(0);
    block_count.checked_sub(nextn_layers).ok_or_else(|| {
        NormalConfigSynthesisError::new(format!(
            "`{}` ({nextn_layers}) exceeds `{}` ({block_count})",
            metadata.key("nextn_predict_layers"),
            metadata.key("block_count")
        ))
    })
}

#[cfg(test)]
fn builder_for(loader: &NormalLoaderType) -> Option<&'static NormalConfigBuilder> {
    NORMAL_CONFIG_BUILDERS
        .iter()
        .find(|builder| &builder.loader == loader)
}

#[cfg(test)]
fn registry_adapter(loader: &NormalLoaderType) -> Option<&'static NativeModelAdapter> {
    NORMAL_MODEL_ADAPTERS
        .iter()
        .find(|adapter| &adapter.loader == loader)
}

fn uniform_value(
    metadata: &MetadataView<'_>,
    suffix: &str,
    values: &[usize],
) -> SynthesisResult<usize> {
    let Some(first) = values.first().copied() else {
        return Err(NormalConfigSynthesisError::new(format!(
            "GGUF metadata `{}` cannot be an empty array",
            metadata.key(suffix)
        )));
    };
    if values.iter().any(|value| *value != first) {
        return Err(NormalConfigSynthesisError::new(format!(
            "Native `{}` config cannot represent per-layer `{}` values {values:?}; provide the original Hugging Face config or use a compatible architecture path",
            metadata.loader,
            metadata.key(suffix)
        )));
    }
    Ok(first)
}

/// transformers' `layer_types` for a sliding-window pattern.
fn layer_type_names(sliding: impl IntoIterator<Item = bool>) -> Vec<&'static str> {
    sliding
        .into_iter()
        .map(|sliding| {
            if sliding {
                "sliding_attention"
            } else {
                "full_attention"
            }
        })
        .collect()
}

fn exact_div(
    metadata: &MetadataView<'_>,
    field: &str,
    numerator: usize,
    denominator: usize,
) -> SynthesisResult<usize> {
    if denominator == 0 || !numerator.is_multiple_of(denominator) {
        return Err(NormalConfigSynthesisError::new(format!(
            "Cannot derive `{field}` for native `{}` config: {numerator} is not evenly divisible by {denominator}",
            metadata.loader
        )));
    }
    Ok(numerator / denominator)
}

fn value_string(value: &GgufValue) -> Option<&str> {
    match value {
        GgufValue::String(value) => Some(value),
        _ => None,
    }
}

fn value_bool(value: &GgufValue) -> Option<bool> {
    match value {
        GgufValue::Bool(value) => Some(*value),
        _ => None,
    }
}

fn value_u64(value: &GgufValue) -> Option<u64> {
    match value {
        GgufValue::U8(value) => Some(u64::from(*value)),
        GgufValue::U16(value) => Some(u64::from(*value)),
        GgufValue::U32(value) => Some(u64::from(*value)),
        GgufValue::U64(value) => Some(*value),
        GgufValue::I8(value) => u64::try_from(*value).ok(),
        GgufValue::I16(value) => u64::try_from(*value).ok(),
        GgufValue::I32(value) => u64::try_from(*value).ok(),
        GgufValue::I64(value) => u64::try_from(*value).ok(),
        _ => None,
    }
}

fn value_usize(value: &GgufValue) -> Option<usize> {
    value_u64(value).and_then(|value| usize::try_from(value).ok())
}

fn values_usize(value: &GgufValue) -> Option<Vec<usize>> {
    match value {
        GgufValue::Array(values) => values.iter().map(value_usize).collect(),
        _ => value_usize(value).map(|value| vec![value]),
    }
}

fn value_f64(value: &GgufValue) -> Option<f64> {
    match value {
        GgufValue::F32(value) => Some(f64::from(*value)),
        GgufValue::F64(value) => Some(*value),
        _ => None,
    }
}

fn values_f64(value: &GgufValue) -> Option<Vec<f64>> {
    match value {
        GgufValue::Array(values) => values.iter().map(value_f64).collect(),
        _ => value_f64(value).map(|value| vec![value]),
    }
}

fn usize_to_u32(value: usize) -> Result<u32, TryFromIntError> {
    u32::try_from(value)
}

fn build_mistral(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let mut config = fields.rms_json();
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    let rope_parameters = match metadata.optional_string("rope.scaling.type")? {
        None | Some("none") => JsonValue::Null,
        Some("yarn") => json!({
            "rope_theta": fields.rope_theta,
            "rope_type": "yarn",
            "factor": metadata.required_f64("rope.scaling.factor")?,
            "beta_fast": metadata.required_f64("rope.scaling.yarn_beta_fast")?,
            "beta_slow": metadata.required_f64("rope.scaling.yarn_beta_slow")?,
            "mscale": 1.0,
            "mscale_all_dim": metadata.required_f64("rope.scaling.yarn_log_multiplier")?,
            "original_max_position_embeddings": metadata.required_usize("rope.scaling.original_context_length")?,
            "llama_4_scaling_beta": metadata.optional_f64("attention.temperature_scale")?,
        }),
        Some(scaling_type) => {
            return Err(NormalConfigSynthesisError::new(format!(
                "Native Mistral standalone config does not implement GGUF RoPE scaling type `{scaling_type}`"
            )));
        }
    };
    config.insert("rope_parameters".into(), rope_parameters);
    // Nemotron 3.5 Decision, whose layers see the whole prompt
    if metadata.optional_bool("attention.causal")? == Some(false) {
        config.insert("is_causal".into(), json!(false));
    }
    Ok(JsonValue::Object(config))
}

fn build_gemma(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let mut config = fields.rms_json();
    config.insert(
        "rope_scaling".into(),
        decoder_rope_scaling(metadata, "Gemma")?,
    );
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("hidden_act".into(), JsonValue::Null);
    config.insert("hidden_activation".into(), json!("gelu_pytorch_tanh"));
    Ok(JsonValue::Object(config))
}

fn build_mixtral(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let mut config = fields.rms_json();
    config.insert(
        "rope_scaling".into(),
        decoder_rope_scaling(metadata, "Mixtral")?,
    );
    config.insert("hidden_act".into(), json!("silu"));
    config.insert(
        "num_local_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    Ok(JsonValue::Object(config))
}

// The model rotates the whole head; llama.cpp rotates `rope.dimension_count` dims, so the two must agree
fn require_full_rotary(metadata: &MetadataView<'_>, head_dim: usize) -> SynthesisResult<()> {
    match metadata.optional_usize("rope.dimension_count")? {
        Some(rotary_dim) if rotary_dim != head_dim => {
            Err(NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{}` ({rotary_dim}) must equal the head dimension {head_dim}",
                metadata.key("rope.dimension_count")
            )))
        }
        _ => Ok(()),
    }
}

fn build_llama(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    require_full_rotary(metadata, fields.head_dim)?;
    let mut config = fields.rms_json();
    config.remove("sliding_window");
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("rope_scaling".into(), llama_rope_scaling(metadata)?);
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    Ok(JsonValue::Object(config))
}

fn build_phi2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "Phi-2")?;
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let rope_dim = metadata.required_usize("rope.dimension_count")?;
    let partial_rotary_factor =
        ratio_f64(metadata, "partial_rotary_factor", rope_dim, fields.head_dim)?;
    let mut config = fields.rms_json();
    config.remove("rms_norm_eps");
    config.remove("sliding_window");
    config.insert("layer_norm_eps".into(), json!(fields.norm_epsilon));
    config.insert("hidden_act".into(), json!("gelu_new"));
    config.insert("partial_rotary_factor".into(), json!(partial_rotary_factor));
    config.insert(
        "qk_layernorm".into(),
        json!(metadata.has_tensor_marker(".attn_q_norm.")),
    );
    Ok(JsonValue::Object(config))
}

fn build_phi3(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let mut config = fields.rms_json();
    let original_context = phi_rope_original_context(metadata, fields.max_position_embeddings)?;
    let partial_rotary_factor = ratio_f64(
        metadata,
        "partial_rotary_factor",
        metadata.required_usize("rope.dimension_count")?,
        fields.head_dim,
    )?;
    config.insert("hidden_act".into(), json!("silu"));
    config.insert(
        "original_max_position_embeddings".into(),
        json!(original_context),
    );
    config.insert("rope_scaling".into(), phi_rope_scaling(metadata)?);
    config.insert(
        "rope_scaling_attn_factor".into(),
        metadata
            .optional_f64("rope.scaling.attn_factor")?
            .map_or(JsonValue::Null, JsonValue::from),
    );
    config.insert("partial_rotary_factor".into(), json!(partial_rotary_factor));
    config.insert(
        "bos_token_id".into(),
        json!(metadata.optional_token_id("tokenizer.ggml.bos_token_id")?),
    );
    config.insert(
        "eos_token_id".into(),
        json!(metadata.optional_token_id("tokenizer.ggml.eos_token_id")?),
    );
    Ok(JsonValue::Object(config))
}

fn build_qwen2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let mut config = fields.rms_json();
    config.insert(
        "rope_scaling".into(),
        decoder_rope_scaling(metadata, "Qwen2")?,
    );
    let pattern = qwen2_layer_types(metadata, &fields)?;
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("use_sliding_window".into(), json!(pattern.is_some()));
    config.insert("max_window_layers".into(), json!(fields.num_hidden_layers));
    config.insert("layer_types".into(), json!(pattern));
    config.insert(
        "qkv_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    Ok(JsonValue::Object(config))
}

fn insert_diffusion_fields(
    config: &mut JsonMap<String, JsonValue>,
    metadata: &MetadataView<'_>,
    default_mask_token_id: u32,
    default_shift_logits: bool,
) -> SynthesisResult<()> {
    let mask_token_id = metadata
        .optional_token_id("tokenizer.ggml.mask_token_id")?
        .unwrap_or(default_mask_token_id);
    let shift_logits = match metadata.optional_bool("diffusion.shift_logits")? {
        Some(v) => v,
        None => metadata
            .optional_raw_bool("diffusion.shift_logits")?
            .unwrap_or(default_shift_logits),
    };
    config.insert("mask_token_id".into(), json!(mask_token_id));
    config.insert("shift_logits".into(), json!(shift_logits));
    Ok(())
}

fn build_llada(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(500_000.0))?;
    let mut config = JsonMap::new();
    config.insert("d_model".into(), json!(fields.hidden_size));
    config.insert("n_heads".into(), json!(fields.num_attention_heads));
    config.insert("n_kv_heads".into(), json!(fields.num_key_value_heads));
    config.insert("n_layers".into(), json!(fields.num_hidden_layers));
    config.insert("mlp_hidden_size".into(), json!(fields.intermediate_size));
    config.insert("vocab_size".into(), json!(fields.vocab_size));
    config.insert(
        "max_sequence_length".into(),
        json!(fields.max_position_embeddings),
    );
    let rms = fields.rms_json();
    config.insert("rms_norm_eps".into(), rms["rms_norm_eps"].clone());
    config.insert("rope_theta".into(), json!(fields.rope_theta));
    config.insert("weight_tying".into(), json!(fields.tie_word_embeddings));
    config.insert(
        "include_qkv_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    config.insert("activation_type".into(), json!("silu"));
    insert_diffusion_fields(&mut config, metadata, 126_336, false)?;
    Ok(JsonValue::Object(config))
}

fn build_dream(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut value = build_qwen2(metadata)?;
    if let Some(config) = value.as_object_mut() {
        insert_diffusion_fields(config, metadata, 151_666, true)?;
    }
    Ok(value)
}

fn build_llada_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut value = build_qwen3_moe(metadata)?;
    if let Some(config) = value.as_object_mut() {
        insert_diffusion_fields(config, metadata, 156_895, false)?;
        if let Some(JsonValue::Array(dense)) = config.remove("mlp_only_layers") {
            let layers = metadata.required_usize("block_count")?;
            let frequencies: Vec<usize> = (0..layers)
                .map(|layer| usize::from(!dense.contains(&json!(layer))))
                .collect();
            config.insert("moe_layer_freq".into(), json!(frequencies));
        }
    }
    Ok(value)
}

fn build_rnd1(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut value = build_qwen3_moe(metadata)?;
    if let Some(config) = value.as_object_mut() {
        insert_diffusion_fields(config, metadata, 151_669, true)?;
        if let Some(eos) = metadata.optional_token_id("tokenizer.ggml.eos_token_id")? {
            config.insert("eos_token_id".into(), json!(eos));
        }
    }
    Ok(value)
}

// the config's whole vocabulary map serves only to name the tokens that start so
const CHAMELEON_IMAGE_TOKEN: &str = "IMGIMG";

fn build_chameleon(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let mut config = fields.rms_json();
    config.insert("hidden_act".into(), json!("silu"));
    let swin_norm = metadata.optional_bool("swin_norm")?.unwrap_or(false);
    config.insert("swin_norm".into(), json!(swin_norm));
    let tokens = match metadata.metadata.get("tokenizer.ggml.tokens") {
        Some(GgufValue::Array(tokens)) => tokens.as_slice(),
        _ => &[],
    };
    let image_tokens = (0u32..)
        .zip(tokens)
        .filter_map(|(id, token)| match token {
            GgufValue::String(name) if name.starts_with(CHAMELEON_IMAGE_TOKEN) => {
                Some((name.clone(), json!(id)))
            }
            _ => None,
        })
        .collect();
    config.insert("vocabulary_map".into(), JsonValue::Object(image_tokens));
    Ok(JsonValue::Object(config))
}

fn build_dense_rms(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    Ok(JsonValue::Object(fields.rms_json()))
}

// 1bitLLM's models gate with SiLU and Microsoft's with squared ReLU; only some files say which
fn build_bitnet(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = build_dense_rms(metadata)?;
    if let Some(activation) = metadata.optional_string("hidden_activation")? {
        config["hidden_act"] = json!(activation);
    }
    Ok(config)
}

// llama.cpp's scales for a file that states none, which MiniCPM3's never does
const MINICPM_EMBEDDING_SCALE: f64 = 12.0;
const MINICPM_SCALE_DEPTH: f64 = 1.4;
const MINICPM_BASE_WIDTH: f64 = 256.0;

fn insert_minicpm_scales(
    metadata: &MetadataView<'_>,
    fields: &StandardFields,
    config: &mut JsonMap<String, JsonValue>,
) -> SynthesisResult<()> {
    let depth = (fields.num_hidden_layers as f64).sqrt();
    let scale = |key, default| Ok(metadata.optional_f64(key)?.unwrap_or(default));
    let scale_emb: f64 = scale("embedding_scale", MINICPM_EMBEDDING_SCALE)?;
    let residual: f64 = scale("residual_scale", MINICPM_SCALE_DEPTH / depth)?;
    let width = fields.hidden_size as f64;
    let logits: f64 = scale("logit_scale", width / MINICPM_BASE_WIDTH)?;
    config.insert("scale_emb".into(), json!(scale_emb));
    config.insert("scale_depth".into(), json!(residual * depth));
    config.insert("dim_model_base".into(), json!(width / logits));
    Ok(())
}

// LongRoPE's factors are tensors in the file, which the model reads there
fn build_minicpm(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let mut config = fields.rms_json();
    insert_minicpm_scales(metadata, &fields, &mut config)?;
    if metadata.has_tensor_marker("rope_factors_short") {
        config.insert(
            "rope_scaling".into(),
            json!({
                "short_factor": [],
                "long_factor": [],
                "original_max_position_embeddings": metadata
                    .optional_usize("rope.scaling.original_context_length")?
                    .unwrap_or(fields.max_position_embeddings),
            }),
        );
    }
    Ok(JsonValue::Object(config))
}

fn build_minicpm3(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let mut config = fields.rms_json();
    insert_minicpm_scales(metadata, &fields, &mut config)?;
    let rotary = metadata.required_usize("rope.dimension_count")?;
    let query = metadata.required_usize("attention.key_length")?;
    let plain = query.checked_sub(rotary).ok_or_else(|| {
        NormalConfigSynthesisError::new(format!(
            "`{}` ({rotary}) exceeds `{}` ({query})",
            metadata.key("rope.dimension_count"),
            metadata.key("attention.key_length")
        ))
    })?;
    config.insert("qk_rope_head_dim".into(), json!(rotary));
    config.insert("qk_nope_head_dim".into(), json!(plain));
    for (key, field) in [
        ("attention.q_lora_rank", "q_lora_rank"),
        ("attention.kv_lora_rank", "kv_lora_rank"),
    ] {
        config.insert(field.into(), json!(metadata.required_usize(key)?));
    }
    Ok(JsonValue::Object(config))
}

fn build_arcee(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let mut config = fields.rms_json();
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert(
        "rope_scaling".into(),
        linear_or_yarn_scaling(metadata, "Arcee")?,
    );
    Ok(JsonValue::Object(config))
}

// the converter multiplies the muP scales into the embeddings and the head
fn build_jais(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    // ALiBi in place of RoPE
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let mut config = fields.rms_json();
    config.remove("rms_norm_eps");
    config.insert("layer_norm_eps".into(), json!(fields.norm_epsilon));
    config.insert("mup_scale_qk_dot_by_d".into(), json!(true));
    if let Some(bias) = metadata.optional_f64("attention.max_alibi_bias")? {
        config.insert("max_alibi_bias".into(), json!(bias));
    }
    Ok(JsonValue::Object(config))
}

// one with no RoPE of its own to read
fn layer_norm_fields(
    metadata: &MetadataView<'_>,
) -> SynthesisResult<(usize, JsonMap<String, JsonValue>)> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let mut config = fields.rms_json();
    config.remove("rms_norm_eps");
    config.insert("layer_norm_eps".into(), json!(fields.norm_epsilon));
    Ok((fields.head_dim, config))
}

fn build_gpt2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let (_, mut config) = layer_norm_fields(metadata)?;
    config.insert("hidden_act".into(), json!("gelu_new"));
    Ok(JsonValue::Object(config))
}

fn build_bloom(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let (_, mut config) = layer_norm_fields(metadata)?;
    // llama.cpp's converter writes the width where the config names no length, which none published does
    if config["max_position_embeddings"] == config["hidden_size"] {
        config.remove("max_position_embeddings");
    }
    Ok(JsonValue::Object(config))
}

fn build_mpt(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let max_bias = metadata.optional_f64("attention.max_alibi_bias")?;
    let max_bias = max_bias.filter(|bias| *bias > 0.0);
    let ratio = exact_div(
        metadata,
        "expansion_ratio",
        fields.intermediate_size,
        fields.hidden_size,
    )?;
    let mut attention = json!({
        "alibi": max_bias.is_some(),
        "clip_qkv": metadata.optional_f64("attention.clamp_kqv")?,
        "qk_ln": metadata.has_tensor_marker("blk.0.attn_q_norm"),
        "kv_n_heads": fields.num_key_value_heads,
    });
    if let Some(bias) = max_bias {
        attention["alibi_bias_max"] = json!(bias);
    }
    Ok(json!({
        "vocab_size": fields.vocab_size,
        "d_model": fields.hidden_size,
        "n_heads": fields.num_attention_heads,
        "n_layers": fields.num_hidden_layers,
        "max_seq_len": fields.max_position_embeddings,
        "expansion_ratio": ratio,
        "attn_config": attention,
        "learned_pos_emb": metadata.has_tensor_marker("position_embd"),
        "no_bias": !metadata.has_tensor_marker("blk.0.attn_qkv.bias"),
        "tie_word_embeddings": fields.tie_word_embeddings,
        "quantization_config": null,
    }))
}

fn build_refact(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let (_, config) = layer_norm_fields(metadata)?;
    Ok(JsonValue::Object(config))
}

// one written by llama.cpp holds none of the switches, only what they make of the tensors
fn build_falcon(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let norms = 1 + usize::from(metadata.has_tensor_marker("blk.0.attn_norm_2"));
    Ok(json!({
        "vocab_size": fields.vocab_size,
        "hidden_size": fields.hidden_size,
        "num_hidden_layers": fields.num_hidden_layers,
        "num_attention_heads": fields.num_attention_heads,
        "num_kv_heads": fields.num_key_value_heads,
        "ffn_hidden_size": fields.intermediate_size,
        "layer_norm_epsilon": fields.norm_epsilon,
        "max_position_embeddings": fields.max_position_embeddings,
        "new_decoder_architecture": true,
        "num_ln_in_parallel_attn": norms,
        "bias": metadata.has_tensor_marker("blk.0.attn_qkv.bias"),
        "rope_theta": fields.rope_theta,
        "rope_scaling": linear_or_yarn_scaling(metadata, "Falcon")?,
        "tie_word_embeddings": fields.tie_word_embeddings,
        "quantization_config": null,
    }))
}

fn build_bigcode(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let (_, mut config) = layer_norm_fields(metadata)?;
    if !metadata.has_tensor_marker("position_embd") {
        let groups = config["num_key_value_heads"].clone();
        config.insert("num_query_groups".into(), groups);
        let scaling = linear_or_yarn_scaling(metadata, "CodeShell")?;
        config.insert("rope_scaling".into(), scaling);
    }
    Ok(JsonValue::Object(config))
}

fn build_stablelm(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let (head_dim, mut config) = layer_norm_fields(metadata)?;
    let rotated = metadata.required_usize("rope.dimension_count")?;
    let factor = ratio_f64(metadata, "partial_rotary_factor", rotated, head_dim)?;
    let has = |marker| json!(metadata.has_tensor_marker(marker));
    config.insert("partial_rotary_factor".into(), json!(factor));
    config.insert("use_qkv_bias".into(), has("blk.0.attn_q.bias"));
    config.insert("qk_layernorm".into(), has("blk.0.attn_q_norm"));
    // `use_parallel_residual` is true in some sequential models' files
    let parallel = !metadata.has_tensor_marker("blk.0.ffn_norm");
    config.insert("use_parallel_residual".into(), json!(parallel));
    let scaling = linear_or_yarn_scaling(metadata, "StableLM")?;
    config.insert("rope_scaling".into(), scaling);
    Ok(JsonValue::Object(config))
}

fn build_xverse(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    require_full_rotary(metadata, fields.head_dim)?;
    Ok(JsonValue::Object(fields.rms_json()))
}

fn build_orion(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let (_, mut config) = layer_norm_fields(metadata)?;
    let eps = config.remove("layer_norm_eps");
    config.insert("rms_norm_eps".into(), json!(eps));
    Ok(JsonValue::Object(config))
}

const GROK_SCALES: [(&str, &str, f64); 3] = [
    (
        "attention.output_scale",
        "attn_output_multiplier",
        0.088_388_347_648_318_45,
    ),
    (
        "embedding_scale",
        "embedding_multiplier_scale",
        78.383_671_769_061_69,
    ),
    (
        "logit_scale",
        "output_multiplier_scale",
        0.577_350_269_189_625_7,
    ),
];

fn build_grok(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    require_full_rotary(metadata, fields.head_dim)?;
    if metadata.has_tensor_marker("blk.0.ffn_up.") {
        return Err(NormalConfigSynthesisError::new(
            "Grok 2's dense MLP beside its experts is not implemented",
        ));
    }
    let mut config = fields.rms_json();
    config.insert("hidden_act".into(), json!("gelu_new"));
    let experts = metadata.required_usize("expert_count")?;
    config.insert("num_local_experts".into(), json!(experts));
    let used = metadata.required_usize("expert_used_count")?;
    config.insert("num_experts_per_tok".into(), json!(used));
    // older files leave Grok 1's scales out
    for (key, field, published) in GROK_SCALES {
        let scale = metadata.optional_f64(key)?.unwrap_or(published);
        config.insert(field.into(), json!(scale));
    }
    Ok(JsonValue::Object(config))
}

fn build_nemotron(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let rotated = metadata
        .optional_usize("rope.dimension_count")?
        .unwrap_or(fields.head_dim);
    let partial_rotary_factor = rotated as f64 / fields.head_dim as f64;
    let attention_bias = metadata.has_tensor_marker("blk.0.attn_output.bias");
    let mlp_bias = metadata.has_tensor_marker("blk.0.ffn_up.bias");
    Ok(json!({
        "vocab_size": fields.vocab_size,
        "hidden_size": fields.hidden_size,
        "intermediate_size": fields.intermediate_size,
        "num_hidden_layers": fields.num_hidden_layers,
        "num_attention_heads": fields.num_attention_heads,
        "num_key_value_heads": fields.num_key_value_heads,
        "head_dim": fields.head_dim,
        "hidden_act": "relu2",
        "norm_eps": fields.norm_epsilon,
        "max_position_embeddings": fields.max_position_embeddings,
        "rope_theta": fields.rope_theta,
        "partial_rotary_factor": partial_rotary_factor,
        "rope_scaling": llama_rope_scaling(metadata)?,
        "attention_bias": attention_bias,
        "mlp_bias": mlp_bias,
        "tie_word_embeddings": fields.tie_word_embeddings,
        "norm_1p": false,
    }))
}

fn build_dbrx(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(500_000.0))?;
    require_full_rotary(metadata, fields.head_dim)?;
    let experts = metadata.required_usize("expert_count")?;
    let top_k = metadata.required_usize("expert_used_count")?;
    let clip_qkv = metadata.optional_f64("attention.clamp_kqv")?;
    Ok(json!({
        "vocab_size": fields.vocab_size,
        "d_model": fields.hidden_size,
        "n_heads": fields.num_attention_heads,
        "n_layers": fields.num_hidden_layers,
        "max_seq_len": fields.max_position_embeddings,
        "tie_word_embeddings": fields.tie_word_embeddings,
        "attn_config": {
            "kv_n_heads": fields.num_key_value_heads,
            "clip_qkv": clip_qkv,
            "rope_theta": fields.rope_theta,
        },
        "ffn_config": {
            "ffn_hidden_size": fields.intermediate_size,
            "moe_num_experts": experts,
            "moe_top_k": top_k,
        },
    }))
}

fn build_arctic(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    require_full_rotary(metadata, fields.head_dim)?;
    let experts = metadata.required_usize("expert_count")?;
    let top_k = metadata.required_usize("expert_used_count")?;
    let mut config = fields.rms_json();
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("num_local_experts".into(), json!(experts));
    config.insert("num_experts_per_tok".into(), json!(top_k));
    config.insert("moe_layer_frequency".into(), json!(1));
    config.insert("parallel_attn_mlp_res".into(), json!(true));
    Ok(JsonValue::Object(config))
}

fn build_talkie(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(1_000_000.0))?;
    require_full_rotary(metadata, fields.head_dim)?;
    Ok(json!({
        "vocab_size": fields.vocab_size,
        "hidden_size": fields.hidden_size,
        "intermediate_size": fields.intermediate_size,
        "num_hidden_layers": fields.num_hidden_layers,
        "num_attention_heads": fields.num_attention_heads,
        "num_key_value_heads": fields.num_key_value_heads,
        "head_dim": fields.head_dim,
        "max_position_embeddings": fields.max_position_embeddings,
        "rope_theta": fields.rope_theta,
        "tie_word_embeddings": fields.tie_word_embeddings,
        "logit_scale": metadata.optional_f64("logit_scale")?,
        "inverse_rope": false,
    }))
}

fn build_openelm(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let num_layers = transformer_block_count(metadata)?;
    let req_per_layer = |suffix: &str| -> SynthesisResult<Vec<usize>> {
        metadata
            .per_layer_usize(suffix, num_layers)?
            .ok_or_else(|| {
                NormalConfigSynthesisError::new(format!(
                    "GGUF metadata is missing required key `{}`",
                    metadata.key(suffix)
                ))
            })
    };
    let num_query_heads = req_per_layer("attention.head_count")?;
    let num_kv_heads = req_per_layer("attention.head_count_kv")?;
    let ffn_sizes = req_per_layer("feed_forward_length")?;
    let model_dim = metadata.required_usize("embedding_length")?;
    let max_heads = num_query_heads.iter().copied().max().unwrap_or(1).max(1);
    let head_dim = metadata
        .optional_usize("attention.key_length")?
        .unwrap_or(model_dim / max_heads);
    Ok(json!({
        "vocab_size": metadata.vocab_size()?,
        "model_dim": model_dim,
        "head_dim": head_dim,
        "num_transformer_layers": num_layers,
        "num_query_heads": num_query_heads,
        "num_kv_heads": num_kv_heads,
        "ffn_intermediate_sizes": ffn_sizes,
        "normalize_qk_projections": metadata.has_tensor("blk.0.attn_q_norm.weight"),
        "share_input_output_layers": !metadata.has_tensor("output.weight"),
        "max_context_length": metadata.required_usize("context_length")?,
        "rope_freq_constant": metadata.optional_f64("rope.freq_base")?.unwrap_or(10_000.0),
        "rms_norm_eps": metadata.optional_f64("attention.layer_norm_rms_epsilon")?.unwrap_or(1e-6),
    }))
}

fn build_deci(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let num_layers = transformer_block_count(metadata)?;
    let req_per_layer = |suffix: &str| -> SynthesisResult<Vec<usize>> {
        metadata
            .per_layer_usize(suffix, num_layers)?
            .ok_or_else(|| {
                NormalConfigSynthesisError::new(format!(
                    "GGUF metadata is missing required key `{}`",
                    metadata.key(suffix)
                ))
            })
    };
    let layer_heads = req_per_layer("attention.head_count")?;
    let layer_kv_heads = req_per_layer("attention.head_count_kv")?;
    let layer_ffn = req_per_layer("feed_forward_length")?;
    let hidden_size = metadata.required_usize("embedding_length")?;
    let num_attention_heads = layer_heads.iter().copied().max().unwrap_or(1).max(1);
    let head_dim = metadata
        .optional_usize("attention.key_length")?
        .unwrap_or(hidden_size / num_attention_heads);
    Ok(json!({
        "vocab_size": metadata.vocab_size()?,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "head_dim": head_dim,
        "layer_heads": layer_heads,
        "layer_kv_heads": layer_kv_heads,
        "layer_intermediate_sizes": layer_ffn,
        "max_position_embeddings": metadata.required_usize("context_length")?,
        "rms_norm_eps": metadata.optional_f64("attention.layer_norm_rms_epsilon")?.unwrap_or(1e-5),
        "rope_theta": metadata.optional_f64("rope.freq_base")?.unwrap_or(10_000.0),
        "rope_scaling": llama_rope_scaling(metadata)?,
        "tie_word_embeddings": !metadata.has_tensor("output.weight"),
        "attention_bias": metadata.has_tensor("blk.0.attn_q.bias") || metadata.has_tensor("blk.0.attn_output.bias"),
        "mlp_bias": metadata.has_tensor("blk.0.ffn_gate.bias"),
    }))
}

fn build_plm(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(100_000.0))?;
    let qk_rope = metadata.required_usize("rope.dimension_count")?;
    let key_len = metadata.required_usize("attention.key_length")?;
    let qk_nope = key_len.checked_sub(qk_rope).ok_or_else(|| {
        NormalConfigSynthesisError::new(format!(
            "`{}` ({qk_rope}) exceeds `{}` ({key_len})",
            metadata.key("rope.dimension_count"),
            metadata.key("attention.key_length")
        ))
    })?;
    let v_head_dim = metadata.required_usize("attention.value_length")?;
    let kv_lora_rank = metadata.required_usize("attention.kv_lora_rank")?;
    let q_lora_rank = metadata.optional_usize("attention.q_lora_rank")?;
    Ok(json!({
        "vocab_size": fields.vocab_size,
        "hidden_size": fields.hidden_size,
        "intermediate_size": fields.intermediate_size,
        "num_hidden_layers": fields.num_hidden_layers,
        "num_attention_heads": fields.num_attention_heads,
        "kv_lora_rank": kv_lora_rank,
        "q_lora_rank": q_lora_rank,
        "qk_nope_head_dim": qk_nope,
        "qk_rope_head_dim": qk_rope,
        "v_head_dim": v_head_dim,
        "hidden_act": "relu2",
        "max_position_embeddings": fields.max_position_embeddings,
        "rms_norm_eps": metadata.optional_f64("attention.layer_norm_rms_epsilon")?.unwrap_or(1e-6),
        "rope_theta": fields.rope_theta,
        "tie_word_embeddings": fields.tie_word_embeddings,
    }))
}

fn build_hrm_text(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    require_full_rotary(metadata, fields.head_dim)?;
    let layers_per_stack = metadata.required_usize("hrm.layers_per_stack")?;
    let h_cycles = metadata.required_usize("hrm.h_cycles")?;
    let l_cycles = metadata.required_usize("hrm.l_cycles")?;
    let embedding_scale = metadata.optional_f64("embedding_scale")?;
    Ok(json!({
        "vocab_size": fields.vocab_size,
        "hidden_size": fields.hidden_size,
        "intermediate_size": fields.intermediate_size,
        "num_hidden_layers": fields.num_hidden_layers,
        "num_layers_per_stack": layers_per_stack,
        "num_attention_heads": fields.num_attention_heads,
        "num_key_value_heads": fields.num_key_value_heads,
        "head_dim": fields.head_dim,
        "H_cycles": h_cycles,
        "L_cycles": l_cycles,
        "embedding_scale": embedding_scale,
        "rms_norm_eps": metadata.optional_f64("attention.layer_norm_rms_epsilon")?.unwrap_or(1e-6),
        "hidden_act": "silu",
        "max_position_embeddings": fields.max_position_embeddings,
        "rope_theta": fields.rope_theta,
        "tie_word_embeddings": fields.tie_word_embeddings,
    }))
}

fn build_maincoder(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    require_full_rotary(metadata, fields.head_dim)?;
    let mut config = fields.rms_json();
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("rope_scaling".into(), llama_rope_scaling(metadata)?);
    Ok(JsonValue::Object(config))
}

fn build_chatglm(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "ChatGLM")?;
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let rotated = metadata.required_usize("rope.dimension_count")?;
    if 2 * rotated != fields.head_dim {
        return Err(NormalConfigSynthesisError::new(format!(
            "ChatGLM rotates half of a head's {} dimensions, not {rotated}",
            fields.head_dim
        )));
    }
    let bias = ["blk.0.attn_qkv.bias", "blk.0.attn_q.bias"];
    Ok(json!({
        "padded_vocab_size": fields.vocab_size,
        "hidden_size": fields.hidden_size,
        "ffn_hidden_size": fields.intermediate_size,
        "num_layers": fields.num_hidden_layers,
        "num_attention_heads": fields.num_attention_heads,
        "kv_channels": fields.head_dim,
        "multi_query_group_num": fields.num_key_value_heads,
        "layernorm_epsilon": fields.norm_epsilon,
        "seq_length": fields.max_position_embeddings,
        "rope_ratio": fields.rope_theta / DEFAULT_ROPE_THETA,
        "add_qkv_bias": bias.iter().any(|name| metadata.has_tensor_marker(name)),
        "tie_word_embeddings": fields.tie_word_embeddings,
        "quantization_config": null,
    }))
}

// the layers by which llama.cpp tells the 13Bs, whose files say nothing of ALiBi
const BAICHUAN_ALIBI_LAYERS: usize = 40;

fn build_baichuan(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let mut config = fields.rms_json();
    if fields.num_hidden_layers == BAICHUAN_ALIBI_LAYERS {
        config.remove("max_position_embeddings");
        config.insert(
            "model_max_length".into(),
            json!(fields.max_position_embeddings),
        );
    }
    Ok(JsonValue::Object(config))
}

fn build_gpt_neox(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let (head_dim, mut config) = layer_norm_fields(metadata)?;
    // as the published configs have it; llama.cpp runs the tanh form
    config.insert("hidden_act".into(), json!("gelu"));
    let rotated = metadata.optional_usize("rope.dimension_count")?;
    config.insert("rotary_ndims".into(), json!(rotated.unwrap_or(head_dim)));
    let parallel = metadata.optional_bool("use_parallel_residual")?;
    config.insert(
        "use_parallel_residual".into(),
        json!(parallel.unwrap_or(true)),
    );
    config.insert(
        "rope_scaling".into(),
        linear_or_yarn_scaling(metadata, "GPT-NeoX")?,
    );
    Ok(JsonValue::Object(config))
}

fn build_jais2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "Jais 2")?;
    let fields = StandardFields::read(metadata, None)?;
    let mut config = fields.rms_json();
    config.remove("rms_norm_eps");
    config.insert("layer_norm_eps".into(), json!(fields.norm_epsilon));
    config.insert("head_dim".into(), json!(fields.head_dim));
    Ok(JsonValue::Object(config))
}

fn build_apertus(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let mut config = fields.rms_json();
    config.insert("head_dim".into(), json!(fields.head_dim));
    if let Some(vocab_size_out) = metadata.optional_usize("vocab_size_out")? {
        if vocab_size_out == 0 || vocab_size_out > fields.vocab_size {
            return Err(NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{}` ({vocab_size_out}) must be in 1..={}",
                metadata.key("vocab_size_out"),
                fields.vocab_size
            )));
        }
        config.insert("output_vocab_size".into(), json!(vocab_size_out));
    }
    insert_xielu(&mut config, metadata.metadata)?;
    Ok(JsonValue::Object(config))
}

const XIELU_FIELDS: [(&str, &str); 4] = [
    ("xielu.alpha_n", "xielu_alpha_n"),
    ("xielu.alpha_p", "xielu_alpha_p"),
    ("xielu.beta", "xielu_beta"),
    ("xielu.eps", "xielu_eps"),
];

fn insert_xielu(
    config: &mut JsonMap<String, JsonValue>,
    metadata: &HashMap<String, GgufValue>,
) -> SynthesisResult<()> {
    for (gguf_key, config_key) in XIELU_FIELDS {
        let values = metadata.get(gguf_key).and_then(values_f64).ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{gguf_key}` must hold a number for each layer"
            ))
        })?;
        config.insert(config_key.into(), json!(values));
    }
    Ok(())
}

const V41_TOKEN_MAP: &str = "deepseek41.engram.token_map";
const V41_TOKEN_MAP_FIELD: &str = "_engram_token_map";

/// An external config with what only the GGUF's metadata holds: Apertus's activations, tensors in its checkpoint, and
/// DeepSeek V4.1's token map, made from its tokenizer.
pub fn add_metadata_fields(
    loader: &NormalLoaderType,
    config: String,
    metadata: &HashMap<String, GgufValue>,
) -> anyhow::Result<String> {
    let token_map = metadata.get(V41_TOKEN_MAP).and_then(values_usize);
    let apertus = matches!(loader, NormalLoaderType::Apertus);
    let talkie = matches!(loader, NormalLoaderType::Talkie);
    let hy4_flash = matches!(loader, NormalLoaderType::Hy4Flash);
    if !apertus && !talkie && !hy4_flash && token_map.is_none() {
        return Ok(config);
    }
    let mut fields: JsonMap<String, JsonValue> = serde_json::from_str(&config)?;
    if apertus {
        insert_xielu(&mut fields, metadata)?;
    }
    if talkie && let Some(scale) = metadata.get("talkie.logit_scale").and_then(value_f64) {
        fields.insert("logit_scale".into(), json!(scale));
    }
    if hy4_flash {
        if let Some(m) = metadata
            .get("hy_v4_flash.ple.layer_multipliers")
            .and_then(values_usize)
        {
            fields.insert("_engram_gguf_multipliers".into(), json!(m));
        }
        if let Some(o) = metadata
            .get("hy_v4_flash.ple.head_offsets")
            .and_then(values_usize)
        {
            fields.insert("_engram_gguf_offsets".into(), json!(o));
        }
        if let Some(tm) = metadata
            .get("hy_v4_flash.engram.token_map")
            .and_then(values_usize)
        {
            fields.insert("_engram_gguf_token_map".into(), json!(tm));
        }
    }
    if let Some(token_map) = token_map {
        fields.insert(V41_TOKEN_MAP_FIELD.into(), json!(token_map));
    }
    Ok(serde_json::to_string(&fields)?)
}

fn build_nanbeige(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let mut config = fields.rms_json();
    config.insert("head_dim".into(), json!(fields.head_dim));
    if let Some(loops) = metadata.optional_usize("num_loops")? {
        config.insert("num_loops".into(), json!(loops));
    }
    if let Some(skip) = metadata.optional_bool("skip_loop_final_norm")? {
        config.insert("skip_loop_final_norm".into(), json!(skip));
    }
    Ok(JsonValue::Object(config))
}

// llama.cpp's converter writes no base
fn build_plamo(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "PLaMo")?;
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    Ok(JsonValue::Object(fields.rms_json()))
}

// llama.cpp writes neither the attention window nor the windowed layers' RoPE base. Published models have one base for
// all layers, and those with another than the default one a window of 32K
const PLAMO2_LONG_WINDOW: usize = 32_768;

fn build_plamo2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let block_count = metadata.required_usize("block_count")?;
    let kv = metadata
        .per_layer_usize("attention.head_count_kv", block_count)?
        .ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "Standalone `plamo2` config requires `{}`",
                metadata.key("attention.head_count_kv")
            ))
        })?;
    let attention = (0..block_count).filter(|&l| kv[l] > 0).collect::<Vec<_>>();
    // the attention layer of each `mamba_step` is its middle one
    let step = match attention.as_slice() {
        [first, second, ..] => second - first,
        [only] if only + 1 == block_count => 2 * block_count,
        [only] => 2 * only,
        [] => {
            return Err(NormalConfigSynthesisError::new(
                "Standalone `plamo2` config has no attention layer",
            ));
        }
    };
    // Mamba's heads: `time_step_rank` in the metadata, though not the rank of its dt projection
    let mamba_heads = metadata.required_usize("ssm.time_step_rank")?;
    let head_dim = exact_div(
        metadata,
        "ssm inner size / Mamba heads",
        metadata.required_usize("ssm.inner_size")?,
        mamba_heads,
    )?;
    let mut config = JsonMap::new();
    let mut insert = |key: &str, value: JsonValue| config.insert(key.into(), value);
    insert("vocab_size", json!(metadata.vocab_size()?));
    insert(
        "hidden_size",
        json!(metadata.required_usize("embedding_length")?),
    );
    insert(
        "intermediate_size",
        json!(metadata.required_uniform_usize("feed_forward_length")?),
    );
    insert("num_hidden_layers", json!(block_count));
    insert(
        "num_attention_heads",
        json!(metadata.required_uniform_nonzero_usize("attention.head_count")?),
    );
    insert(
        "num_key_value_heads",
        json!(metadata.required_uniform_nonzero_usize("attention.head_count_kv")?),
    );
    insert("hidden_size_per_head", json!(head_dim));
    insert("rms_norm_eps", json!(metadata.norm_epsilon()?));
    insert(
        "max_position_embeddings",
        json!(metadata.required_usize("context_length")?),
    );
    let rope_theta = metadata
        .optional_f64("rope.freq_base")?
        .unwrap_or(DEFAULT_ROPE_THETA);
    insert("rope_theta", json!(rope_theta));
    insert("rope_local_theta", json!(rope_theta));
    if rope_theta != DEFAULT_ROPE_THETA {
        insert("attention_window_size", json!(PLAMO2_LONG_WINDOW));
    }
    insert(
        "mamba_d_state",
        json!(metadata.required_usize("ssm.state_size")?),
    );
    insert(
        "mamba_d_conv",
        json!(metadata.required_usize("ssm.conv_kernel")?),
    );
    insert("mamba_num_heads", json!(mamba_heads));
    insert("mamba_step", json!(step));
    insert("tie_word_embeddings", json!(metadata.tie_word_embeddings()));
    Ok(JsonValue::Object(config))
}

fn build_plamo3(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let mut config = fields.rms_json();
    config.insert("head_dim".into(), json!(fields.head_dim));
    let window = metadata
        .optional_usize("attention.sliding_window")?
        .filter(|&window| window > 0);
    let full_layer_period = match window {
        Some(window) => {
            config.insert("window_size".into(), json!(window));
            metadata.optional_usize("attention.sliding_window_pattern")?
        }
        None => Some(1),
    };
    if let Some(period) = full_layer_period {
        config.insert("sliding_window_pattern".into(), json!(period));
    }
    if let Some(theta) = metadata.optional_f64("rope.freq_base_swa")? {
        config.insert("rope_local_theta".into(), json!(theta));
    }
    match metadata.optional_string("rope.scaling.type")? {
        None | Some("none") => {}
        Some("yarn") => {
            config.insert(
                "rope_scaling_factor".into(),
                json!(metadata.required_f64("rope.scaling.factor")?),
            );
            config.insert(
                "initial_context_length".into(),
                json!(metadata.required_usize("rope.scaling.original_context_length")?),
            );
        }
        Some(other) => {
            return Err(NormalConfigSynthesisError::new(format!(
                "PLaMo 3 does not implement GGUF RoPE scaling type `{other}`"
            )));
        }
    }
    Ok(JsonValue::Object(config))
}

fn build_maple(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let missing = |key: &str| {
        NormalConfigSynthesisError::new(format!("Maple requires `{}`", metadata.key(key)))
    };
    let pattern_key = "attention.sliding_window_pattern";
    let pattern = metadata
        .sliding_pattern(fields.num_hidden_layers)?
        .ok_or_else(|| missing(pattern_key))?;
    let rotary_dim = metadata.required_usize("rope.dimension_count")?;
    let mut config = fields.rms_json();
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("layer_types".into(), json!(layer_type_names(pattern)));
    #[allow(clippy::cast_precision_loss)]
    let partial_rotary_factor = rotary_dim as f64 / fields.head_dim as f64;
    config.insert("partial_rotary_factor".into(), json!(partial_rotary_factor));
    for (gguf_key, config_key) in [
        ("expert_count", "num_experts"),
        ("expert_used_count", "num_experts_per_tok"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
    ] {
        config.insert(
            config_key.into(),
            json!(metadata.required_uniform_usize(gguf_key)?),
        );
    }
    let clamp_key = "swiglu_clamp_exp";
    let clamps = metadata
        .optional_raw_f64_values(&metadata.key(clamp_key))?
        .ok_or_else(|| missing(clamp_key))?;
    let clamp = clamps.first().ok_or_else(|| missing(clamp_key))?;
    if clamps.iter().any(|other| other != clamp) {
        return Err(NormalConfigSynthesisError::new(format!(
            "Maple's layers share one SwiGLU clamp, not {clamps:?}"
        )));
    }
    config.insert("swiglu_limit".into(), json!(clamp));
    Ok(JsonValue::Object(config))
}

fn build_beam(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    require_full_rotary(metadata, fields.head_dim)?;
    let layers = fields.num_hidden_layers;
    let Some(pattern) = metadata.sliding_pattern(layers)? else {
        return Err(NormalConfigSynthesisError::new(
            "Beam needs the sliding window pattern of its layers",
        ));
    };
    let dense = metadata.required_usize("leading_dense_block_count")?;
    let mlp_layer_types: Vec<&str> = (0..layers)
        .map(|layer| if layer < dense { "dense" } else { "sparse" })
        .collect();
    let mut config = fields.rms_json();
    for (key, value) in [
        ("hidden_act", json!("silu")),
        ("head_dim", json!(fields.head_dim)),
        ("layer_types", json!(layer_type_names(pattern.into_iter()))),
        ("mlp_layer_types", json!(mlp_layer_types)),
        (
            "moe_intermediate_size",
            json!(metadata.required_usize("expert_feed_forward_length")?),
        ),
        (
            "num_experts",
            json!(metadata.required_usize("expert_count")?),
        ),
        (
            "num_experts_per_tok",
            json!(metadata.required_usize("expert_used_count")?),
        ),
        (
            "norm_topk_prob",
            json!(
                metadata
                    .optional_bool("expert_weights_norm")?
                    .unwrap_or(true)
            ),
        ),
        (
            "routed_scaling_factor",
            json!(
                metadata
                    .optional_f64("expert_weights_scale")?
                    .unwrap_or(1.0)
            ),
        ),
        (
            "n_group",
            json!(metadata.optional_usize("expert_group_count")?),
        ),
        (
            "topk_group",
            json!(metadata.optional_usize("expert_group_used_count")?),
        ),
        (
            "final_logit_softcapping",
            json!(metadata.optional_f64("final_logit_softcapping")?),
        ),
    ] {
        config.insert(key.into(), value);
    }
    Ok(JsonValue::Object(config))
}

// llama.cpp's converter writes no bias flags; the tensors say which projections carry one
const T5_DEFAULT_DECODER_START: usize = 0;

// the file does not name the activation: only the gated feed-forwards have a gate, and theirs is always GELU
fn build_t5(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let hidden_size = metadata.required_usize("embedding_length")?;
    let heads = metadata.required_usize("attention.head_count")?;
    let encoder_layers = metadata.required_usize("block_count")?;
    let gated = metadata.has_tensor(T5_GGUF_GATE);
    let tied = metadata.tie_word_embeddings();
    Ok(json!({
        "vocab_size": metadata.vocab_size()?,
        "d_model": hidden_size,
        "d_kv": metadata.head_dim(hidden_size, heads)?,
        "d_ff": metadata.required_usize("feed_forward_length")?,
        "num_layers": encoder_layers,
        "num_decoder_layers": metadata
            .optional_usize("decoder_block_count")?
            .unwrap_or(encoder_layers),
        "num_heads": heads,
        "relative_attention_num_buckets": metadata.required_usize("attention.relative_buckets_count")?,
        "layer_norm_epsilon": metadata.norm_epsilon()?,
        "feed_forward_proj": if gated { "gated-gelu" } else { "relu" },
        "tie_word_embeddings": tied,
        "scale_decoder_outputs": tied,
        "decoder_start_token_id": metadata
            .optional_usize("decoder_start_token_id")?
            .unwrap_or(T5_DEFAULT_DECODER_START),
    }))
}

fn build_seed_oss(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    require_full_rotary(metadata, fields.head_dim)?;
    let mut config = fields.rms_json();
    config.insert(
        "rope_scaling".into(),
        decoder_rope_scaling(metadata, "SeedOss")?,
    );
    config.remove("sliding_window");
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    config.insert(
        "attention_out_bias".into(),
        json!(metadata.has_tensor_marker(".attn_output.bias")),
    );
    Ok(JsonValue::Object(config))
}

// EXAONE 3's checkpoint config spells the layer count, eps and activation its own way
fn build_exaone(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    require_full_rotary(metadata, fields.head_dim)?;
    let mut config = fields.rms_json();
    for (from, to) in [
        ("num_hidden_layers", "num_layers"),
        ("rms_norm_eps", "layer_norm_epsilon"),
    ] {
        let value = config.remove(from).expect("rms_json writes it");
        config.insert(to.into(), value);
    }
    config.remove("sliding_window");
    config.insert("activation_function".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("rope_scaling".into(), llama_rope_scaling(metadata)?);
    Ok(JsonValue::Object(config))
}

// The converter writes llama3 scaling as a `rope_freqs` tensor, which leaves the scaling null
fn build_exaone4(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    require_full_rotary(metadata, fields.head_dim)?;
    // EXAONE 4.5's pattern also covers its MTP block, past the decoder's layers; K-EXAONE's stops at the decoder's
    let blocks = match metadata.value("attention.sliding_window_pattern") {
        Some(GgufValue::Array(values)) if values.len() == fields.num_hidden_layers => {
            fields.num_hidden_layers
        }
        _ => metadata.required_usize("block_count")?,
    };
    let layer_types = fields
        .sliding_window
        .map(|_| -> SynthesisResult<Vec<&str>> {
            let pattern = metadata
                .sliding_pattern(blocks)?
                .unwrap_or_else(|| vec![true; blocks]);
            Ok(layer_type_names(
                pattern.into_iter().take(fields.num_hidden_layers),
            ))
        });
    let mut config = fields.rms_json();
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("rope_scaling".into(), llama_rope_scaling(metadata)?);
    config.insert("layer_types".into(), json!(layer_types.transpose()?));
    Ok(JsonValue::Object(config))
}

fn cohere_fields(
    metadata: &MetadataView<'_>,
    family: &str,
) -> SynthesisResult<(StandardFields, JsonMap<String, JsonValue>)> {
    let fields = StandardFields::read(metadata, None)?;
    require_full_rotary(metadata, fields.head_dim)?;
    let mut config = fields.rms_json();
    config.remove("rms_norm_eps");
    for (key, value) in [
        ("layer_norm_eps", json!(fields.norm_epsilon)),
        ("head_dim", json!(fields.head_dim)),
        ("logit_scale", json!(metadata.required_f64("logit_scale")?)),
        ("rope_scaling", linear_or_yarn_scaling(metadata, family)?),
    ] {
        config.insert(key.into(), value);
    }
    Ok((fields, config))
}

fn build_cohere(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let (_, mut config) = cohere_fields(metadata, "Cohere")?;
    let qk_norm = metadata.has_tensor_marker("attn_q_norm");
    config.insert("use_qk_norm".into(), json!(qk_norm));
    Ok(JsonValue::Object(config))
}

fn cohere2_fields(
    metadata: &MetadataView<'_>,
    family: &str,
) -> SynthesisResult<JsonMap<String, JsonValue>> {
    let (fields, mut config) = cohere_fields(metadata, family)?;
    // the pattern may cover MTP blocks past the decoder's layers
    let blocks = metadata.required_usize("block_count")?;
    if let Some(pattern) = metadata.sliding_pattern(blocks)? {
        let pattern = pattern.into_iter().take(fields.num_hidden_layers);
        config.insert("layer_types".into(), json!(layer_type_names(pattern)));
    }
    Ok(config)
}

fn build_cohere2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    Ok(JsonValue::Object(cohere2_fields(metadata, "Cohere 2")?))
}

fn build_cohere2_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = cohere2_fields(metadata, "Cohere 2 MoE")?;
    let count = |key| Ok(metadata.optional_usize(key)?.unwrap_or(0));
    let expert_size = metadata.required_uniform_usize("expert_feed_forward_length")?;
    let dense_size = config.insert("intermediate_size".into(), json!(expert_size));
    let selection = match metadata.expert_gating()? {
        Some(ExpertGating::Softmax) => "softmax",
        Some(ExpertGating::Sigmoid) | None => "sigmoid",
    };
    let normalized = metadata.optional_bool("expert_weights_norm")?;
    for (key, value) in [
        ("prefix_dense_intermediate_size", json!(dense_size)),
        (
            "rms_norm_eps",
            json!(metadata.optional_f64("attention.layer_norm_rms_epsilon")?),
        ),
        ("num_experts", json!(count("expert_count")?)),
        ("num_experts_per_tok", json!(count("expert_used_count")?)),
        ("num_shared_experts", json!(count("expert_shared_count")?)),
        (
            "first_k_dense_replace",
            json!(count("leading_dense_block_count")?),
        ),
        ("expert_selection_fn", json!(selection)),
        ("norm_topk_prob", json!(normalized.unwrap_or(false))),
    ] {
        config.insert(key.into(), value);
    }
    Ok(JsonValue::Object(config))
}

fn build_hy3(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    require_full_rotary(metadata, fields.head_dim)?;
    let count = |key| metadata.required_uniform_usize(key);
    let expert_size = count("expert_feed_forward_length")?;
    let shared_size = metadata.optional_usize("expert_shared_feed_forward_length")?;
    let normalized = metadata.optional_bool("expert_weights_norm")?;
    let scale: Option<f64> = metadata.optional_f64("expert_weights_scale")?;
    let mut config = fields.rms_json();
    for (key, value) in [
        ("hidden_act", json!("silu")),
        ("head_dim", json!(fields.head_dim)),
        ("num_experts", json!(count("expert_count")?)),
        ("num_experts_per_tok", json!(count("expert_used_count")?)),
        ("moe_intermediate_size", json!(expert_size)),
        (
            "num_shared_experts",
            json!(shared_size.map_or(1, |size| size / expert_size)),
        ),
        ("route_norm", json!(normalized.unwrap_or(true))),
        ("router_scaling_factor", json!(scale.unwrap_or(1.0))),
        (
            "first_k_dense_replace",
            json!(dense_layer_indices(metadata, fields.num_hidden_layers).len()),
        ),
        (
            "num_nextn_predict_layers",
            json!(
                metadata
                    .optional_usize("nextn_predict_layers")?
                    .unwrap_or(0)
            ),
        ),
    ] {
        config.insert(key.into(), value);
    }
    Ok(JsonValue::Object(config))
}

// llama.cpp rotates half of a full-attention head, and keeps the Llama 3 scaling as `rope_freqs`
fn build_step35(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    const FULL_ROTARY_FACTOR: f32 = 0.5;
    let blocks = metadata.required_usize("block_count")?;
    let missing = |key: &str| {
        NormalConfigSynthesisError::new(format!("Step-3.5 requires `{}`", metadata.key(key)))
    };
    let pattern_key = "attention.sliding_window_pattern";
    let pattern = metadata
        .sliding_pattern(blocks)?
        .ok_or_else(|| missing(pattern_key))?;
    let heads_key = "attention.head_count";
    let heads = metadata
        .optional_usize_values(heads_key)?
        .ok_or_else(|| missing(heads_key))?;
    let heads_of = |sliding: bool| {
        let mut heads = (pattern.iter().enumerate())
            .filter(|(_, kind)| **kind == sliding)
            .map(|(block, _)| heads[block % heads.len()]);
        let first = heads.next();
        match first {
            Some(first) if heads.any(|other| other != first) => Err(
                NormalConfigSynthesisError::new("Step-3.5's layers of a type have as many heads"),
            ),
            first => Ok(first),
        }
    };
    let (full_heads, sliding_heads) = (heads_of(false)?, heads_of(true)?);
    let key_values = metadata.required_uniform_nonzero_usize("attention.head_count_kv")?;
    let head_dim = metadata.required_usize("attention.key_length")?;
    let theta = metadata.rope_theta(None)?;
    let sliding_theta: Option<f64> = metadata.optional_f64("rope.freq_base_swa")?;
    let of_type = |full: f64, sliding: f64| -> Vec<f64> {
        let values = pattern.iter();
        values
            .map(|&kind| if kind { sliding } else { full })
            .collect()
    };
    let limits = |key: &str| metadata.optional_raw_f64_values(&metadata.key(key));
    let dense = metadata.required_usize("leading_dense_block_count")?;
    let every = metadata.optional_usize("moe_every_n_layers")?.unwrap_or(1);
    if every != 1 {
        return Err(NormalConfigSynthesisError::new(
            "Step-3.5's layers past the leading dense ones are all MoE",
        ));
    }
    let layers = transformer_block_count(metadata)?;
    let scale: Option<f64> = metadata.optional_f64("expert_weights_scale")?;
    let normalized = metadata.optional_bool("expert_weights_norm")?;
    Ok(json!({
        "vocab_size": metadata.vocab_size()?,
        "hidden_size": metadata.required_usize("embedding_length")?,
        "intermediate_size": metadata.required_uniform_usize("feed_forward_length")?,
        "num_hidden_layers": layers,
        "num_attention_heads": full_heads.or(sliding_heads),
        "num_attention_groups": key_values,
        "head_dim": head_dim,
        "attention_other_setting": sliding_heads.map(|heads| json!({
            "attention_type": "sliding_attention",
            "num_attention_heads": heads,
            "num_attention_groups": key_values,
            "head_dim": head_dim,
        })),
        "max_position_embeddings": metadata.required_usize("context_length")?,
        "rms_norm_eps": metadata.norm_epsilon()?,
        "zero_centered": true,
        "sliding_window": metadata.sliding_window()?,
        "rope_theta": of_type(theta, sliding_theta.unwrap_or(theta)),
        "partial_rotary_factors": of_type(f64::from(FULL_ROTARY_FACTOR), 1.0),
        "layer_types": layer_type_names(pattern.iter().copied()),
        "use_head_wise_attn_gate": metadata.has_tensor_marker("attn_gate"),
        "moe_layers_enum": (dense..layers).collect::<Vec<_>>(),
        "moe_num_experts": metadata.required_usize("expert_count")?,
        "moe_top_k": metadata.required_usize("expert_used_count")?,
        "moe_intermediate_size": metadata.required_uniform_usize("expert_feed_forward_length")?,
        "share_expert_dim": metadata.required_usize("expert_shared_feed_forward_length")?,
        "moe_router_scaling_factor": scale.unwrap_or(1.0),
        "norm_expert_weight": normalized.unwrap_or(true),
        "swiglu_limits": limits("swiglu_clamp_exp")?,
        "swiglu_limits_shared": limits("swiglu_clamp_shexp")?,
        "num_nextn_predict_layers": blocks - layers,
        "tie_word_embeddings": metadata.tie_word_embeddings(),
    }))
}

fn build_mimo2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let blocks = metadata.required_usize("block_count")?;
    let missing = |key: &str| {
        NormalConfigSynthesisError::new(format!("MiMo V2 requires `{}`", metadata.key(key)))
    };
    let pattern_key = "attention.sliding_window_pattern";
    let pattern = metadata
        .sliding_pattern(blocks)?
        .ok_or_else(|| missing(pattern_key))?;
    let kv_key = "attention.head_count_kv";
    let key_values = metadata
        .optional_usize_values(kv_key)?
        .filter(|heads| !heads.is_empty())
        .ok_or_else(|| missing(kv_key))?;
    let heads_of = |sliding: bool| {
        let mut heads = (pattern.iter().enumerate())
            .filter(|(_, kind)| **kind == sliding)
            .map(|(block, _)| key_values[block % key_values.len()]);
        let first = heads.next();
        match first.is_some_and(|first| heads.any(|other| other != first)) {
            true => Err(NormalConfigSynthesisError::new(
                "MiMo V2's layers of a type have as many K/V heads",
            )),
            false => Ok(first),
        }
    };
    let (full_heads, sliding_heads) = (heads_of(false)?, heads_of(true)?);
    let head_dim = metadata.required_usize("attention.key_length")?;
    let rotary = metadata
        .optional_usize("rope.dimension_count")?
        .unwrap_or(head_dim);
    let layers = transformer_block_count(metadata)?;
    let theta = metadata.rope_theta(None)?;
    let sliding_theta: Option<f64> = metadata.optional_f64("rope.freq_base_swa")?;
    let value_scale: Option<f64> = metadata.optional_f64("attention.value_scale")?;
    let scale: Option<f64> = metadata.optional_f64("expert_weights_scale")?;
    Ok(json!({
        "vocab_size": metadata.vocab_size()?,
        "hidden_size": metadata.required_usize("embedding_length")?,
        "intermediate_size": metadata.required_uniform_usize("feed_forward_length")?,
        "num_hidden_layers": layers,
        "num_attention_heads": metadata.required_uniform_nonzero_usize("attention.head_count")?,
        "num_key_value_heads": full_heads.or(sliding_heads),
        "swa_num_key_value_heads": sliding_heads,
        "head_dim": head_dim,
        "v_head_dim": metadata.optional_usize("attention.value_length")?,
        "hybrid_layer_pattern": (pattern[..layers].iter())
            .map(|&sliding| usize::from(sliding))
            .collect::<Vec<_>>(),
        "sliding_window": metadata.sliding_window()?,
        // halfway past the rotated size, which the config's fraction rounds down to
        "partial_rotary_factor": (rotary as f64 + 0.5).min(head_dim as f64) / head_dim as f64,
        "rope_theta": theta,
        "swa_rope_theta": sliding_theta,
        "attention_value_scale": value_scale,
        // either layout loads
        "attention_projection_layout": "fused_qkv",
        "layernorm_epsilon": metadata.norm_epsilon()?,
        "max_position_embeddings": metadata.required_usize("context_length")?,
        "n_routed_experts": metadata.required_usize("expert_count")?,
        "num_experts_per_tok": metadata.required_usize("expert_used_count")?,
        "moe_intermediate_size": metadata.required_uniform_usize("expert_feed_forward_length")?,
        "moe_layer_freq": (0..layers)
            .map(|layer| usize::from(metadata.layer_has_tensor(layer, ".ffn_gate_inp.")))
            .collect::<Vec<_>>(),
        "routed_scaling_factor": scale.filter(|scale| *scale != 0.0),
        "num_nextn_predict_layers": blocks - layers,
        "tie_word_embeddings": metadata.tie_word_embeddings(),
    }))
}

// K-EXAONE: EXAONE 4's attention fields under transformers' MoE names; llama.cpp keeps no MTP layer type, which
// the checkpoints give as full attention
fn build_exaone_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let JsonValue::Object(mut config) = build_exaone4(metadata)? else {
        unreachable!("build_exaone4 builds an object");
    };
    let nextn = metadata
        .optional_usize("nextn_predict_layers")?
        .unwrap_or(0);
    let shared = metadata.optional_usize("expert_shared_count")?.unwrap_or(0);
    for (key, value) in [
        (
            "num_experts",
            json!(metadata.required_usize("expert_count")?),
        ),
        (
            "num_experts_per_tok",
            json!(metadata.required_usize("expert_used_count")?),
        ),
        (
            "moe_intermediate_size",
            json!(metadata.required_usize("expert_feed_forward_length")?),
        ),
        ("num_shared_experts", json!(shared)),
        (
            "norm_topk_prob",
            json!(
                metadata
                    .optional_bool("expert_weights_norm")?
                    .unwrap_or(true)
            ),
        ),
        (
            "routed_scaling_factor",
            json!(
                metadata
                    .optional_f64("expert_weights_scale")?
                    .unwrap_or(1.0)
            ),
        ),
        (
            "first_k_dense_replace",
            json!(
                metadata
                    .optional_usize("leading_dense_block_count")?
                    .unwrap_or(0)
            ),
        ),
        ("num_nextn_predict_layers", json!(nextn)),
        ("mtp_layer_types", json!(vec!["full_attention"; nextn])),
    ] {
        config.insert(key.into(), value);
    }
    Ok(JsonValue::Object(config))
}

fn build_minimax_01(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "MiniMax-01")?;
    let intermediate_size = match metadata.optional_usize("expert_feed_forward_length")? {
        Some(size) => size,
        None => metadata.required_uniform_usize("feed_forward_length")?,
    };
    let fields = StandardFields::read_with_intermediate_size(metadata, None, intermediate_size)?;
    let rotary_dim = metadata
        .optional_usize("rope.dimension_count")?
        .unwrap_or(fields.head_dim);
    let residual_scale = metadata.optional_f64("residual_scale")?.unwrap_or(1.0);
    let layer_types: Vec<&str> =
        match metadata.bool_array("attention.recurrent_layers", fields.num_hidden_layers)? {
            Some(flags) => flags
                .into_iter()
                .map(|is_rec| {
                    if is_rec {
                        "linear_attention"
                    } else {
                        "full_attention"
                    }
                })
                .collect(),
            None => {
                let interval = metadata
                    .optional_usize("full_attention_interval")?
                    .unwrap_or(8);
                if interval == 0 {
                    return Err(NormalConfigSynthesisError::new(
                        "MiniMax-01 full_attention_interval must be positive",
                    ));
                }
                (0..fields.num_hidden_layers)
                    .map(|i| {
                        if (i + 1).is_multiple_of(interval) {
                            "full_attention"
                        } else {
                            "linear_attention"
                        }
                    })
                    .collect()
            }
        };
    let mut config = fields.rms_json();
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("rotary_dim".into(), json!(rotary_dim));
    config.insert(
        "num_local_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert("layer_types".into(), json!(layer_types));
    config.insert("postnorm".into(), json!(true));
    config.insert(
        "layernorm_full_attention_alpha".into(),
        json!(residual_scale),
    );
    config.insert("layernorm_full_attention_beta".into(), json!(1.0));
    config.insert(
        "layernorm_linear_attention_alpha".into(),
        json!(residual_scale),
    );
    config.insert("layernorm_linear_attention_beta".into(), json!(1.0));
    config.insert("layernorm_mlp_alpha".into(), json!(residual_scale));
    config.insert("layernorm_mlp_beta".into(), json!(1.0));
    Ok(JsonValue::Object(config))
}

fn build_minimax_m2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "MiniMax-M2")?;
    let intermediate_size = match metadata.optional_usize("expert_feed_forward_length")? {
        Some(size) => size,
        None => metadata.required_uniform_usize("feed_forward_length")?,
    };
    let fields = StandardFields::read_with_intermediate_size(metadata, None, intermediate_size)?;
    let rotary_dim = metadata
        .optional_usize("rope.dimension_count")?
        .unwrap_or(fields.head_dim);
    let scoring_func = match metadata.expert_gating()? {
        Some(ExpertGating::Softmax) => "softmax",
        Some(ExpertGating::Sigmoid) | None => "sigmoid",
    };
    let mut config = fields.rms_json();
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("rotary_dim".into(), json!(rotary_dim));
    config.insert(
        "num_local_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert("scoring_func".into(), json!(scoring_func));
    config.insert(
        "use_qk_norm".into(),
        json!(metadata.has_tensor_marker(".attn_q_norm.")),
    );
    config.insert("qk_norm_type".into(), json!("per_layer"));
    config.insert(
        "use_routing_bias".into(),
        json!(metadata.has_tensor_marker(".exp_probs_b.")),
    );
    Ok(JsonValue::Object(config))
}

fn build_minimax_m3(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "MiniMax-M3")?;
    let dense_intermediate_size = metadata.required_uniform_usize("feed_forward_length")?;
    let intermediate_size = metadata
        .optional_usize("expert_feed_forward_length")?
        .unwrap_or(dense_intermediate_size);
    let fields = StandardFields::read_with_intermediate_size(metadata, None, intermediate_size)?;
    let rotary_dim = metadata
        .optional_usize("rope.dimension_count")?
        .unwrap_or(fields.head_dim);
    let n_shared_experts = metadata.optional_usize("expert_shared_count")?.unwrap_or(1);
    let shared_intermediate_size = metadata
        .optional_usize("expert_shared_feed_forward_length")?
        .unwrap_or(intermediate_size * n_shared_experts);
    let leading_dense_block_count = metadata
        .optional_usize("leading_dense_block_count")?
        .unwrap_or(0);
    let routed_scaling_factor = metadata
        .optional_f64("expert_weights_scale")?
        .unwrap_or(2.0);
    let moe_layer_freq: Vec<u8> = (0..fields.num_hidden_layers)
        .map(|i| u8::from(i >= leading_dense_block_count))
        .collect();

    let mut config = fields.rms_json();
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert(
        "dense_intermediate_size".into(),
        json!(dense_intermediate_size),
    );
    config.insert(
        "shared_intermediate_size".into(),
        json!(shared_intermediate_size),
    );
    config.insert("rotary_dim".into(), json!(rotary_dim));
    config.insert("use_gemma_norm".into(), json!(true));
    config.insert("swiglu_alpha".into(), json!(GPT_OSS_ALPHA));
    config.insert("swiglu_limit".into(), json!(GPT_OSS_SWIGLU_LIMIT));
    config.insert(
        "num_local_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert("n_shared_experts".into(), json!(n_shared_experts));
    config.insert("routed_scaling_factor".into(), json!(routed_scaling_factor));
    config.insert(
        "leading_dense_block_count".into(),
        json!(leading_dense_block_count),
    );
    config.insert("moe_layer_freq".into(), json!(moe_layer_freq));
    if let Some(index_heads) = metadata.optional_usize("attention.indexer.head_count")? {
        let index_dim = metadata
            .optional_usize("attention.indexer.key_length")?
            .unwrap_or(128);
        let topk_blocks = metadata
            .optional_usize("attention.indexer.top_k")?
            .unwrap_or(16);
        let block_size = metadata
            .optional_usize("attention.indexer.block_size")?
            .unwrap_or(128);
        let local_blocks = metadata
            .optional_usize("attention.indexer.local_blocks")?
            .unwrap_or(1);
        let sparse_attention_freq: Vec<u8> = match metadata
            .bool_array("attention.indexer.types", fields.num_hidden_layers)?
        {
            Some(types) => types.into_iter().map(u8::from).collect(),
            None => {
                let has_indexer_tensors = metadata.has_tensor_marker(".indexer.q_proj.");
                (0..fields.num_hidden_layers)
                    .map(|i| {
                        if has_indexer_tensors {
                            u8::from(metadata.has_tensor(&format!("blk.{i}.indexer.q_proj.weight")))
                        } else {
                            u8::from(i >= leading_dense_block_count)
                        }
                    })
                    .collect()
            }
        };
        config.insert(
            "sparse_attention_config".into(),
            json!({
                "use_sparse_attention": true,
                "sparse_num_index_heads": index_heads,
                "sparse_index_dim": index_dim,
                "sparse_block_size": block_size,
                "sparse_topk_blocks": topk_blocks,
                "sparse_local_block": local_blocks,
                "sparse_init_block": 0,
                "sparse_attention_freq": sparse_attention_freq,
            }),
        );
    }
    Ok(JsonValue::Object(config))
}

fn build_gemma2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let sliding_window = fields.sliding_window.ok_or_else(|| {
        NormalConfigSynthesisError::new(format!(
            "Standalone Gemma2 config requires `{}`",
            metadata.key("attention.sliding_window")
        ))
    })?;
    let query_pre_attn_scalar = if fields.num_hidden_layers == GEMMA2_27B_LAYER_COUNT {
        exact_div(
            metadata,
            "Gemma2 27B query_pre_attn_scalar",
            fields.hidden_size,
            fields.num_attention_heads,
        )?
    } else {
        fields.head_dim
    };
    let mut config = fields.rms_json();
    config.insert(
        "rope_scaling".into(),
        decoder_rope_scaling(metadata, "Gemma2")?,
    );
    config.remove("sliding_window");
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("hidden_act".into(), JsonValue::Null);
    config.insert("hidden_activation".into(), json!("gelu_pytorch_tanh"));
    config.insert("sliding_window".into(), json!(sliding_window));
    config.insert(
        "attn_logit_softcapping".into(),
        json!(metadata.optional_f64("attn_logit_softcapping")?),
    );
    config.insert(
        "final_logit_softcapping".into(),
        json!(metadata.optional_f64("final_logit_softcapping")?),
    );
    config.insert("query_pre_attn_scalar".into(), json!(query_pre_attn_scalar));
    Ok(JsonValue::Object(config))
}

fn build_starcoder2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let mut config = fields.rms_json();
    config.insert(
        "rope_scaling".into(),
        decoder_rope_scaling(metadata, "StarCoder2")?,
    );
    config.remove("rms_norm_eps");
    config.insert("norm_epsilon".into(), json!(fields.norm_epsilon));
    config.insert("hidden_act".into(), json!("gelu_pytorch_tanh"));
    config.insert(
        "use_bias".into(),
        json!(
            metadata.has_tensor_marker(".attn_q.bias")
                || metadata.has_tensor_marker(".ffn_up.bias")
        ),
    );
    Ok(JsonValue::Object(config))
}

fn build_phi3_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let expert_used = metadata.required_usize("expert_used_count")?;
    if expert_used != 2 {
        return Err(NormalConfigSynthesisError::new(format!(
            "Native Phi-3.5 MoE routing supports exactly 2 experts per token, but `{}` is {expert_used}",
            metadata.key("expert_used_count")
        )));
    }
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let mut config = fields.rms_json();
    config.insert("hidden_act".into(), json!("silu"));
    config.insert(
        "original_max_position_embeddings".into(),
        json!(phi_rope_original_context(
            metadata,
            fields.max_position_embeddings
        )?),
    );
    config.insert("rope_scaling".into(), phi_rope_scaling(metadata)?);
    config.insert(
        "rope_scaling_attn_factor".into(),
        metadata
            .optional_f64("rope.scaling.attn_factor")?
            .map_or(JsonValue::Null, JsonValue::from),
    );
    config.insert(
        "num_local_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "lm_head_bias".into(),
        json!(metadata.has_tensor("output.bias")),
    );
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    config.insert("router_jitter_noise".into(), json!(0.0));
    Ok(JsonValue::Object(config))
}

fn build_deepseek_v2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    if metadata.expert_gating()?.unwrap_or(ExpertGating::Softmax) != ExpertGating::Softmax {
        return Err(NormalConfigSynthesisError::new(format!(
            "`{}` uses sigmoid routing and is incompatible with the native DeepSeekV2 loader; select DeepSeekV3 or GLM4MoeLite explicitly",
            metadata.key("expert_gating_func")
        )));
    }
    build_deepseek(metadata, false)
}

fn build_mistral4(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = build_deepseek_v2(metadata)?;
    let scale = metadata.optional_f64("attention.temperature_scale")?;
    let mut rope = config["rope_scaling"].take();
    if rope.is_object() {
        rope["llama_4_scaling_beta"] = json!(scale.unwrap_or(MISTRAL4_TEMPERATURE_SCALE));
    }
    config["rope_parameters"] = rope;
    Ok(config)
}

fn build_mistral_large4(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(1_000_000.0))?;
    let num_layers = fields.num_hidden_layers;
    let kv_lora_rank = metadata.required_usize("attention.kv_lora_rank")?;
    let qk_rope_head_dim = metadata.required_usize("rope.dimension_count")?;
    let key_len_mla = metadata.required_usize("attention.key_length_mla")?;
    let v_head_dim = metadata.required_usize("attention.value_length_mla")?;
    let qk_nope_head_dim = key_len_mla.saturating_sub(qk_rope_head_dim);
    let moe_inter = metadata.required_uniform_usize("expert_feed_forward_length")?;
    let n_experts = metadata.optional_usize("expert_count")?;
    let top_k = metadata.optional_usize("expert_used_count")?;
    let n_shared = metadata.optional_usize("expert_shared_count")?.unwrap_or(1);
    let leading_dense = metadata
        .optional_usize("leading_dense_block_count")?
        .unwrap_or(0);
    let routed_scaling = metadata
        .optional_f64("expert_weights_scale")?
        .unwrap_or(1.0);
    let norm_topk_prob = metadata
        .optional_bool("expert_weights_norm")?
        .unwrap_or(true);

    let dsa_heads = metadata.required_usize("attention.indexer.head_count")?;
    let dsa_head_dim = metadata.required_usize("attention.indexer.key_length")?;
    let dsa_topk = metadata.required_usize("attention.indexer.top_k")?;
    let dsa_norm_eps = metadata
        .optional_f64("attention.layer_norm_epsilon")?
        .unwrap_or(1e-6);
    let indexer_types = metadata
        .bool_array("attention.indexer.types", num_layers)?
        .unwrap_or_else(|| vec![true; num_layers]);
    let rope_pattern = metadata
        .bool_array("attention.rope_pattern", num_layers)?
        .unwrap_or_else(|| vec![true; num_layers]);
    let kv_source_map = match metadata.optional_usize_values("attention.kv_source_map")? {
        Some(vals) if vals.len() == num_layers => vals,
        _ => (0..num_layers).collect(),
    };

    let mut config = serde_json::Map::new();
    config.insert("vocab_size".into(), json!(fields.vocab_size));
    config.insert("hidden_size".into(), json!(fields.hidden_size));
    config.insert("intermediate_size".into(), json!(fields.intermediate_size));
    config.insert("moe_intermediate_size".into(), json!(moe_inter));
    config.insert("num_hidden_layers".into(), json!(num_layers));
    config.insert(
        "num_attention_heads".into(),
        json!(fields.num_attention_heads),
    );
    config.insert(
        "max_position_embeddings".into(),
        json!(fields.max_position_embeddings),
    );
    config.insert("rms_norm_eps".into(), json!(fields.norm_epsilon));
    config.insert(
        "tie_word_embeddings".into(),
        json!(fields.tie_word_embeddings),
    );
    config.insert("rope_theta".into(), json!(fields.rope_theta));
    config.insert("kv_lora_rank".into(), json!(kv_lora_rank));
    config.insert("qk_nope_head_dim".into(), json!(qk_nope_head_dim));
    config.insert("qk_rope_head_dim".into(), json!(qk_rope_head_dim));
    config.insert("v_head_dim".into(), json!(v_head_dim));
    config.insert(
        "dsa".into(),
        json!({
            "n_heads": dsa_heads,
            "head_dim": dsa_head_dim,
            "topk": dsa_topk,
            "norm_eps": dsa_norm_eps,
            "match_nope": true,
            "ssmax_scaling": true,
        }),
    );
    config.insert("indexer_types".into(), json!(indexer_types));
    config.insert("rope_pattern".into(), json!(rope_pattern));
    config.insert("kv_source_map".into(), json!(kv_source_map));
    config.insert("first_k_dense_replace".into(), json!(leading_dense));
    if let Some(n) = n_experts {
        config.insert("n_routed_experts".into(), json!(n));
    }
    if let Some(k) = top_k {
        config.insert("num_experts_per_tok".into(), json!(k));
    }
    config.insert("n_shared_experts".into(), json!(n_shared));
    config.insert("routed_scaling_factor".into(), json!(routed_scaling));
    config.insert("norm_topk_prob".into(), json!(norm_topk_prob));
    if let Some(cap) = metadata.optional_f64("final_logit_softcapping")? {
        config.insert("softmax_tanh_gating".into(), json!(cap));
    }
    Ok(JsonValue::Object(config))
}

fn build_deepseek_v3(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    build_deepseek(metadata, true)
}

fn build_deepseek_v32(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = deepseek_core_json(metadata, true)?;
    let gating = metadata.expert_gating()?.unwrap_or(ExpertGating::Sigmoid);
    let group_count = metadata.optional_usize("expert_group_count")?.unwrap_or(1);
    let has_router_bias = metadata.has_tensor_marker(".exp_probs_b");
    let topk_method = if gating == ExpertGating::Sigmoid && has_router_bias {
        "noaux_tc"
    } else if group_count > 1 {
        "group_limited_greedy"
    } else {
        "greedy"
    };
    config.insert(
        "n_shared_experts".into(),
        json!(metadata.required_usize("expert_shared_count")?),
    );
    config.insert(
        "n_routed_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert("topk_method".into(), json!(topk_method));
    config.insert(
        "scoring_func".into(),
        json!(if gating == ExpertGating::Sigmoid {
            "sigmoid"
        } else {
            "softmax"
        }),
    );
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(true)
        ),
    );
    config.insert(
        "index_n_heads".into(),
        json!(metadata.required_usize("attention.indexer.head_count")?),
    );
    config.insert(
        "index_head_dim".into(),
        json!(metadata.required_usize("attention.indexer.key_length")?),
    );
    config.insert(
        "index_topk".into(),
        json!(metadata.required_usize("attention.indexer.top_k")?),
    );
    Ok(JsonValue::Object(config))
}

fn build_deepseek_v4(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let vocab_size = metadata.vocab_size()?;
    let hidden_size = metadata.required_usize("embedding_length")?;
    let num_hidden_layers = transformer_block_count(metadata)?;
    let max_position_embeddings = metadata.required_usize("context_length")?;
    let num_attention_heads = metadata.required_usize("attention.head_count")?;
    let num_key_value_heads = metadata
        .optional_usize("attention.head_count_kv")?
        .unwrap_or(1);
    let head_dim = metadata
        .optional_usize("attention.key_length")?
        .unwrap_or(hidden_size / num_attention_heads);
    let rms_norm_eps = metadata
        .optional_f64("attention.layer_norm_rms_epsilon")?
        .unwrap_or(1e-6);
    let rope_theta = metadata.optional_f64("rope.freq_base")?.unwrap_or(10_000.0);
    let qk_rope_head_dim = metadata
        .optional_usize("rope.dimension_count")?
        .unwrap_or(head_dim / 8);

    let q_lora_rank = metadata.required_usize("attention.q_lora_rank")?;
    let sliding_window = metadata.required_usize("attention.sliding_window")?;
    let o_groups = metadata.required_usize("attention.output_group_count")?;
    let o_lora_rank = metadata.required_usize("attention.output_lora_rank")?;
    let compress_rope_theta = metadata
        .optional_f64("attention.compress_rope_freq_base")?
        .unwrap_or(160_000.0);
    let hc_mult = metadata.required_usize("hyper_connection.count")?;
    let hc_sinkhorn_iters = metadata
        .optional_usize("hyper_connection.sinkhorn_iterations")?
        .unwrap_or(20);
    let hc_eps = metadata
        .optional_f64("hyper_connection.epsilon")?
        .unwrap_or(1e-6);
    let num_hash_layers = metadata.optional_usize("hash_layer_count")?.unwrap_or(3);
    let num_nextn_predict_layers = metadata
        .optional_usize("nextn_predict_layers")?
        .unwrap_or(0);

    let n_routed_experts = metadata.required_usize("expert_count")?;
    let num_experts_per_tok = metadata.required_usize("expert_used_count")?;
    let n_shared_experts = metadata.optional_usize("expert_shared_count")?.unwrap_or(1);
    let moe_intermediate_size = metadata.required_usize("expert_feed_forward_length")?;
    let routed_scaling_factor = metadata
        .optional_f64("expert_weights_scale")?
        .unwrap_or(1.5);
    let norm_topk_prob = metadata
        .optional_bool("expert_weights_norm")?
        .unwrap_or(true);
    let swiglu_limit = match metadata.metadata.get(&metadata.key("swiglu_clamp_exp")) {
        Some(GgufValue::F32(v)) => f64::from(*v),
        Some(GgufValue::F64(v)) => *v,
        Some(GgufValue::Array(items)) => items
            .first()
            .and_then(|v| match v {
                GgufValue::F32(x) => Some(f64::from(*x)),
                GgufValue::F64(x) => Some(*x),
                _ => None,
            })
            .unwrap_or(10.0),
        _ => 10.0,
    };
    let scoring_func = match metadata.optional_usize("expert_gating_func")? {
        Some(1) => "softmax",
        Some(2) => "sigmoid",
        _ => "sqrtsoftplus",
    };

    let index_n_heads = metadata
        .optional_usize("attention.indexer.head_count")?
        .unwrap_or(64);
    let index_head_dim = metadata
        .optional_usize("attention.indexer.key_length")?
        .unwrap_or(128);
    let index_topk = metadata
        .optional_usize("attention.indexer.top_k")?
        .unwrap_or(512);

    let compress_ratios: Vec<usize> = match metadata
        .metadata
        .get(&metadata.key("attention.compress_ratios"))
    {
        Some(GgufValue::Array(items)) => items
            .iter()
            .take(num_hidden_layers)
            .map(|item| match item {
                GgufValue::U32(n) => Ok(*n as usize),
                GgufValue::I32(n) if *n >= 0 => Ok(*n as usize),
                GgufValue::U64(n) => Ok(*n as usize),
                GgufValue::I64(n) if *n >= 0 => Ok(*n as usize),
                other => Err(NormalConfigSynthesisError::new(format!(
                    "unsupported `{}` element: {other:?}",
                    metadata.key("attention.compress_ratios")
                ))),
            })
            .collect::<SynthesisResult<Vec<_>>>()?,
        other => {
            return Err(NormalConfigSynthesisError::new(format!(
                "expected array for `{}`, got {other:?}",
                metadata.key("attention.compress_ratios")
            )));
        }
    };

    let partial_rotary_factor = ratio_f64(
        metadata,
        "partial_rotary_factor",
        qk_rope_head_dim,
        head_dim,
    )?;
    let mut main_rope = JsonMap::new();
    main_rope.insert("rope_type".into(), json!("default"));
    main_rope.insert("rope_theta".into(), json!(rope_theta));
    main_rope.insert("partial_rotary_factor".into(), json!(partial_rotary_factor));

    let mut compress_rope = JsonMap::new();
    compress_rope.insert("rope_theta".into(), json!(compress_rope_theta));
    compress_rope.insert("partial_rotary_factor".into(), json!(partial_rotary_factor));
    let scaling_type = metadata.optional_string("rope.scaling.type")?;
    if scaling_type == Some("yarn") {
        let factor = metadata.optional_f64("rope.scaling.factor")?.unwrap_or(1.0);
        let orig_ctx = metadata
            .optional_usize("rope.scaling.original_context_length")?
            .unwrap_or(max_position_embeddings);
        let beta_fast = metadata
            .optional_f64("rope.scaling.yarn_beta_fast")?
            .unwrap_or(32.0);
        let beta_slow = metadata
            .optional_f64("rope.scaling.yarn_beta_slow")?
            .unwrap_or(1.0);
        compress_rope.insert("rope_type".into(), json!("yarn"));
        compress_rope.insert("factor".into(), json!(factor));
        compress_rope.insert("original_max_position_embeddings".into(), json!(orig_ctx));
        compress_rope.insert("beta_fast".into(), json!(beta_fast));
        compress_rope.insert("beta_slow".into(), json!(beta_slow));
        compress_rope.insert("attention_factor".into(), json!(1.0));
    } else {
        compress_rope.insert("rope_type".into(), json!("default"));
    }

    let mut rope_params = JsonMap::new();
    rope_params.insert("main".into(), JsonValue::Object(main_rope));
    rope_params.insert("compress".into(), JsonValue::Object(compress_rope));

    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(vocab_size));
    config.insert("hidden_size".into(), json!(hidden_size));
    config.insert("moe_intermediate_size".into(), json!(moe_intermediate_size));
    config.insert("num_hidden_layers".into(), json!(num_hidden_layers));
    config.insert("num_attention_heads".into(), json!(num_attention_heads));
    config.insert("num_key_value_heads".into(), json!(num_key_value_heads));
    config.insert("head_dim".into(), json!(head_dim));
    config.insert("q_lora_rank".into(), json!(q_lora_rank));
    config.insert("qk_rope_head_dim".into(), json!(qk_rope_head_dim));
    config.insert("partial_rotary_factor".into(), json!(partial_rotary_factor));
    config.insert("num_experts_per_tok".into(), json!(num_experts_per_tok));
    config.insert("n_routed_experts".into(), json!(n_routed_experts));
    config.insert("n_shared_experts".into(), json!(n_shared_experts));
    config.insert("scoring_func".into(), json!(scoring_func));
    config.insert("norm_topk_prob".into(), json!(norm_topk_prob));
    config.insert("routed_scaling_factor".into(), json!(routed_scaling_factor));
    config.insert(
        "max_position_embeddings".into(),
        json!(max_position_embeddings),
    );
    config.insert("rope_theta".into(), json!(rope_theta));
    config.insert("compress_rope_theta".into(), json!(compress_rope_theta));
    config.insert("rope_parameters".into(), JsonValue::Object(rope_params));
    config.insert("compress_ratios".into(), json!(compress_ratios));
    config.insert("hc_mult".into(), json!(hc_mult));
    config.insert("hc_sinkhorn_iters".into(), json!(hc_sinkhorn_iters));
    config.insert("hc_eps".into(), json!(hc_eps));
    config.insert("num_hash_layers".into(), json!(num_hash_layers));
    config.insert("swiglu_limit".into(), json!(swiglu_limit));
    config.insert("sliding_window".into(), json!(sliding_window));
    config.insert("o_groups".into(), json!(o_groups));
    config.insert("o_lora_rank".into(), json!(o_lora_rank));
    config.insert("index_n_heads".into(), json!(index_n_heads));
    config.insert("index_head_dim".into(), json!(index_head_dim));
    config.insert("index_topk".into(), json!(index_topk));
    config.insert("rms_norm_eps".into(), json!(rms_norm_eps));
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("tie_word_embeddings".into(), json!(false));
    config.insert(
        "num_nextn_predict_layers".into(),
        json!(num_nextn_predict_layers),
    );
    if let Some(sources) = metadata.optional_usize_values("attention.kv_source_layers")? {
        config.insert("_v41".into(), deepseek_v41_extras(metadata, sources)?);
    }
    Ok(JsonValue::Object(config))
}

/// What only V4.1 has, as its config names it: the compressed keys layers share, and its n-gram tables.
fn deepseek_v41_extras(
    metadata: &MetadataView<'_>,
    kv_sources: Vec<usize>,
) -> SynthesisResult<JsonValue> {
    const IMAGE_TOKEN: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";
    let mut extras = JsonMap::new();
    extras.insert("kv_source_layer_ids".into(), json!(kv_sources));
    extras.insert(
        "index_source_layer_ids".into(),
        json!(metadata.required_usize_values("attention.indexer.source_layers")?),
    );
    for (theirs, ours) in [
        ("candidate_source_layer", "candidate_source_layer_id"),
        ("candidate_top_k_blocks", "candidate_topk_blocks"),
        ("candidate_block_size", "candidate_block_size"),
    ] {
        if let Some(value) = metadata.optional_usize(&format!("attention.indexer.{theirs}"))? {
            extras.insert(ours.into(), json!(value));
        }
    }
    if let Some(GgufValue::Array(tokens)) = metadata.metadata.get("tokenizer.ggml.tokens") {
        let image = tokens
            .iter()
            .position(|token| matches!(token, GgufValue::String(token) if token == IMAGE_TOKEN));
        extras.insert("image_token_id".into(), json!(image));
    }
    if let Some(layers) = metadata.optional_usize_values("ple.layers")? {
        let ngram = metadata.required_usize("ple.ngram_size")?;
        let heads = metadata.required_usize("ple.heads_per_ngram")?;
        let sizes = metadata.required_usize_values("ple.head_vocab_sizes")?;
        let token_map = metadata.required_usize_values("engram.token_map")?;
        let per_layer = (ngram.saturating_sub(1) * heads).max(1);
        let rows = sizes
            .chunks(per_layer)
            .map(|heads| heads.iter().sum::<usize>())
            .collect::<Vec<_>>();
        for (key, value) in [
            ("engram_layer_ids", json!(layers)),
            ("engram_num_embeddings", json!(rows)),
            ("engram_max_ngram_size", json!(ngram)),
            // the primes are counted up from here, and the first of them is as good a start
            ("engram_vocab_size", json!(sizes.first())),
            ("engram_n_heads", json!(heads)),
            (
                "engram_head_dim",
                json!(metadata.required_usize("embedding_length_per_layer_input")?),
            ),
            (
                "engram_pad_token_id",
                json!(metadata.required_usize("engram.pad_token_id")?),
            ),
            (
                "engram_compressed_vocab_size",
                json!(token_map.iter().max().map_or(0, |last| last + 1)),
            ),
            (V41_TOKEN_MAP_FIELD, json!(token_map)),
        ] {
            extras.insert(key.into(), value);
        }
    }
    Ok(JsonValue::Object(extras))
}

/// llama.cpp's converter multiplies the latents' scales into their norms, so the config turns them off.
fn build_dots3_note(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "dots3-note")?;
    let missing = |suffix: &str| {
        let key = metadata.key(suffix);
        NormalConfigSynthesisError::new(format!("missing GGUF metadata `{key}`"))
    };
    let layers = transformer_block_count(metadata)?;
    let sliding = metadata
        .bool_array("attention.sliding_window_pattern", layers)?
        .ok_or_else(|| missing("attention.sliding_window_pattern"))?;
    // counts the draft layer too, which the pattern does not
    let heads = metadata
        .per_layer_usize(
            "attention.head_count",
            metadata.required_usize("block_count")?,
        )?
        .ok_or_else(|| missing("attention.head_count"))?;
    let heads_where = |windowed: bool| {
        let mut of_kind = (0..layers)
            .filter(|&i| sliding[i] == windowed)
            .map(|i| heads[i]);
        let first = of_kind.next().unwrap_or(heads[0]);
        if of_kind.any(|count| count != first) {
            return Err(NormalConfigSynthesisError::new(format!(
                "`{}` differs between layers of one kind",
                metadata.key("attention.head_count")
            )));
        }
        Ok(first)
    };
    let (full_heads, sliding_heads) = (heads_where(false)?, heads_where(true)?);
    let rope = metadata.required_usize("rope.dimension_count")?;
    let sliding_rope = metadata
        .optional_usize("rope.dimension_count_swa")?
        .unwrap_or(rope);
    let nope = |suffix: &str, rope: usize| {
        metadata
            .required_usize(suffix)?
            .checked_sub(rope)
            .ok_or_else(|| {
                let key = metadata.key(suffix);
                NormalConfigSynthesisError::new(format!(
                    "`{key}` is smaller than its rotated part ({rope})"
                ))
            })
    };
    let q_lora_rank = metadata.required_usize("attention.q_lora_rank")?;
    let kinds: Vec<_> = sliding
        .iter()
        .map(|sliding| {
            if *sliding {
                "sliding_attention"
            } else {
                "full_attention"
            }
        })
        .collect();
    let mut config = json!({
        "vocab_size": metadata.vocab_size()?,
        "hidden_size": metadata.required_uniform_usize("embedding_length")?,
        "intermediate_size": metadata.required_uniform_usize("feed_forward_length")?,
        "num_hidden_layers": layers,
        "max_position_embeddings": metadata.required_usize("context_length")?,
        "rms_norm_eps": metadata.norm_epsilon()?,
        "tie_word_embeddings": metadata.tie_word_embeddings(),
        "layer_types": kinds,
        "num_attention_heads": full_heads,
        "q_lora_rank": q_lora_rank,
        "kv_lora_rank": metadata.required_usize("attention.kv_lora_rank")?,
        "qk_nope_head_dim": nope("attention.key_length_mla", rope)?,
        "qk_rope_head_dim": rope,
        "v_head_dim": metadata.required_usize("attention.value_length_mla")?,
        "rope_theta": metadata.rope_theta(None)?,
        "index_n_heads": metadata.required_usize("attention.indexer.head_count")?,
        "index_head_dim": metadata.required_usize("attention.indexer.key_length")?,
        "index_topk": metadata.required_usize("attention.indexer.top_k")?,
        "sliding_window_size": metadata.required_usize("attention.sliding_window")?,
        "swa_num_attention_heads": sliding_heads,
        "swa_q_lora_rank": q_lora_rank,
        "swa_kv_lora_rank": metadata.required_usize("attention.kv_lora_rank_swa")?,
        "swa_qk_nope_head_dim": nope("attention.key_length_mla_swa", sliding_rope)?,
        "swa_qk_rope_head_dim": sliding_rope,
        "swa_v_head_dim": metadata.required_usize("attention.value_length_mla_swa")?,
        DOTS3_LATENT_RESCALE_KEY: false,
        "n_routed_experts": metadata.required_usize("expert_count")?,
        "num_experts_per_tok": metadata.required_usize("expert_used_count")?,
        "n_shared_experts": metadata.required_usize("expert_shared_count")?,
        "moe_intermediate_size": metadata.required_usize("expert_feed_forward_length")?,
        "first_k_dense_replace": metadata.optional_usize("leading_dense_block_count")?.unwrap_or(0),
        "routed_scaling_factor": metadata.optional_f64("expert_weights_scale")?.unwrap_or(1.0),
        "norm_topk_prob": metadata.optional_bool("expert_weights_norm")?.unwrap_or(true),
    });
    if let Some(theta) = metadata.optional_f64("rope.freq_base_swa")? {
        config["swa_rope_theta"] = json!(theta);
    }
    Ok(config)
}

// which layers select their own keys and which read the selection before them
fn indexer_types(
    metadata: &MetadataView<'_>,
    num_layers: usize,
) -> SynthesisResult<Option<Vec<&'static str>>> {
    let key = metadata.key("attention.indexer.types");
    let items = match metadata.metadata.get(&key) {
        Some(GgufValue::Array(items)) => items,
        Some(other) => {
            return Err(NormalConfigSynthesisError::new(format!(
                "`{key}` must be an array, got {other:?}"
            )));
        }
        None => return Ok(None),
    };
    items
        .iter()
        .take(num_layers)
        .map(|item| {
            let full = match item {
                GgufValue::Bool(full) => *full,
                GgufValue::U32(n) => *n != 0,
                GgufValue::I32(n) => *n != 0,
                GgufValue::U8(n) => *n != 0,
                other => {
                    return Err(NormalConfigSynthesisError::new(format!(
                        "unsupported `{key}` array element: {other:?}"
                    )));
                }
            };
            Ok(if full { "full" } else { "shared" })
        })
        .collect::<SynthesisResult<Vec<_>>>()
        .map(Some)
}

fn build_xing4_0(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = build_deepseek(metadata, true)?;
    config["hc_mult"] = json!(metadata.required_usize("hyper_connection.count")?);
    if let Some(iters) = metadata.optional_usize("hyper_connection.sinkhorn_iterations")? {
        config["hc_sinkhorn_iters"] = json!(iters);
    }
    if let Some(eps) = metadata.optional_f64("hyper_connection.epsilon")? {
        config["hc_eps"] = json!(eps);
    }
    if let Some(nextn) = metadata.optional_usize("nextn_predict_layers")? {
        config["num_nextn_predict_layers"] = json!(nextn);
    }
    Ok(config)
}

fn build_hy4(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = build_deepseek_v32(metadata)?;
    let layers = transformer_block_count(metadata)?;
    let dense = metadata
        .optional_usize("leading_dense_block_count")?
        .unwrap_or(0);
    let kinds: Vec<_> = (0..layers)
        .map(|layer| if layer < dense { "dense" } else { "sparse" })
        .collect();
    config["mlp_layer_types"] = json!(kinds);
    config["indexer_types"] = json!(indexer_types(metadata, layers)?);
    config["rope_parameters"] = json!({"rope_theta": metadata.rope_theta(None)?});
    config["gated_mla"] = json!(metadata.has_tensor_marker(".attn_gate."));
    config["learnable_sink"] = json!(metadata.has_tensor_marker(".attn_sinks."));
    config["hc_mult"] = json!(metadata.required_usize("hyper_connection.count")?);
    for (key, name) in [
        ("hyper_connection.epsilon", "hc_eps"),
        ("hyper_connection.magnitude", "hc_magnitude"),
    ] {
        if let Some(value) = metadata.optional_f64(key)? {
            config[name] = json!(value);
        }
    }
    let clamps = metadata.optional_raw_f64_values(&metadata.key("swiglu_clamp_exp"))?;
    config["swiglu_limit"] = json!(
        clamps
            .and_then(|clamps| clamps.first().copied())
            .unwrap_or(0.0)
    );
    Ok(config)
}

fn build_hy4_flash(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let layers = transformer_block_count(metadata)?;
    let swa_flags = metadata
        .bool_array("attention.sliding_window_pattern", layers)?
        .ok_or_else(|| {
            NormalConfigSynthesisError::new("hy_v4_flash missing attention.sliding_window_pattern")
        })?;
    let layer_types: Vec<&str> = swa_flags
        .iter()
        .map(|&swa| {
            if swa {
                "sliding_attention"
            } else {
                "deepseek_sparse_attention"
            }
        })
        .collect();

    let head_counts = metadata.required_usize_values("attention.head_count")?;
    let sparse_heads = swa_flags
        .iter()
        .enumerate()
        .find_map(|(i, &swa)| (!swa).then(|| head_counts.get(i).copied()).flatten())
        .or_else(|| head_counts.first().copied())
        .ok_or_else(|| {
            NormalConfigSynthesisError::new("hy_v4_flash attention.head_count is empty")
        })?;
    let swa_heads = swa_flags
        .iter()
        .enumerate()
        .find_map(|(i, &swa)| swa.then(|| head_counts.get(i).copied()).flatten())
        .unwrap_or(sparse_heads);

    let dense = metadata
        .optional_usize("leading_dense_block_count")?
        .unwrap_or(0);
    let mlp_kinds: Vec<&str> = (0..layers)
        .map(|layer| if layer < dense { "dense" } else { "sparse" })
        .collect();

    let qk_rope_head_dim = metadata.required_usize("rope.dimension_count")?;
    let key_length_mla = metadata.required_usize("attention.key_length_mla")?;
    let qk_nope_head_dim = key_length_mla
        .checked_sub(qk_rope_head_dim)
        .ok_or_else(|| {
            NormalConfigSynthesisError::new("hy_v4_flash key_length_mla < rope.dimension_count")
        })?;
    let v_head_dim = metadata.required_usize("attention.value_length_mla")?;
    let q_lora_rank = metadata.required_usize("attention.q_lora_rank")?;
    let kv_lora_rank = metadata.required_usize("attention.kv_lora_rank")?;

    let sparse_theta = metadata.rope_theta(None)?;
    let sliding_theta = metadata
        .optional_f64("rope.freq_base_swa")?
        .unwrap_or(sparse_theta);
    let mrope_sections = metadata
        .optional_usize_values("rope.dimension_sections")?
        .filter(|s| s.len() >= 3 && s[..3].iter().sum::<usize>() > 0)
        .map(|s| s[..3].to_vec());
    let make_rope = |theta: f64| match &mrope_sections {
        Some(sec) => json!({
            "rope_theta": theta,
            "rope_type": "default",
            "mrope_section": sec,
            "mrope_interleaved": true,
        }),
        None => json!({
            "rope_theta": theta,
            "rope_type": "default",
        }),
    };

    let clamps = metadata.optional_raw_f64_values(&metadata.key("swiglu_clamp_exp"))?;
    let swiglu_limit = clamps
        .and_then(|clamps| clamps.first().copied())
        .unwrap_or(0.0);

    let moe_intermediate = metadata
        .optional_usize_values("expert_feed_forward_length")?
        .and_then(|v| v.first().copied())
        .ok_or_else(|| {
            NormalConfigSynthesisError::new("hy_v4_flash missing expert_feed_forward_length")
        })?;

    let mut config = json!({
        "architectures": ["HYV4FlashForCausalLM"],
        "model_type": "hy_v4_flash",
        "vocab_size": metadata.vocab_size()?,
        "hidden_size": metadata.required_uniform_usize("embedding_length")?,
        "intermediate_size": metadata.required_usize("feed_forward_length")?,
        "num_hidden_layers": layers,
        "num_attention_heads": sparse_heads,
        "swa_num_attention_heads": swa_heads,
        "max_position_embeddings": metadata.required_usize("context_length")?,
        "rms_norm_eps": metadata.norm_epsilon()?,
        "hidden_act": "silu",
        "tie_word_embeddings": !metadata.has_tensor("output.weight"),
        "attention_bias": false,
        "layer_types": layer_types,
        "sliding_window": metadata.required_usize("attention.sliding_window")?,
        "sandwich_norm": true,
        "q_lora_rank": q_lora_rank,
        "kv_lora_rank": kv_lora_rank,
        "qk_nope_head_dim": qk_nope_head_dim,
        "qk_rope_head_dim": qk_rope_head_dim,
        "v_head_dim": v_head_dim,
    });
    config["gated_mla"] = json!(metadata.has_tensor_marker(".attn_gate."));
    config["gating_type"] = json!("elementwise");
    config["learnable_sink"] = json!(metadata.has_tensor_marker(".attn_sinks."));
    config["use_dsa"] = json!(true);
    config["use_compressed_indexer"] = json!(true);
    config["compressed_indexer_compress_ratio"] = json!(
        metadata
            .optional_usize("attention.indexer.kpool")?
            .unwrap_or(4)
    );
    config["index_n_heads"] = json!(metadata.required_usize("attention.indexer.head_count")?);
    config["index_head_dim"] = json!(metadata.required_usize("attention.indexer.key_length")?);
    config["index_topk"] = json!(metadata.required_usize("attention.indexer.top_k")?);
    config["enable_ihc"] = json!(true);
    config["hc_mult"] = json!(metadata.required_usize("hyper_connection.count")?);
    config["n_routed_experts"] = json!(metadata.required_usize("expert_count")?);
    config["n_shared_experts"] = json!(metadata.required_usize("expert_shared_count")?);
    config["num_experts_per_tok"] = json!(metadata.required_usize("expert_used_count")?);
    config["moe_intermediate_size"] = json!(moe_intermediate);
    config["routed_scaling_factor"] = json!(
        metadata
            .optional_f64("expert_weights_scale")?
            .unwrap_or(1.0)
    );
    config["norm_topk_prob"] = json!(
        metadata
            .optional_bool("expert_weights_norm")?
            .unwrap_or(true)
    );
    config["n_group"] = json!(metadata.optional_usize("expert_group_count")?.unwrap_or(1));
    config["topk_group"] = json!(
        metadata
            .optional_usize("expert_group_used_count")?
            .unwrap_or(1)
    );
    config["mlp_layer_types"] = json!(mlp_kinds);
    config["swiglu_limit"] = json!(swiglu_limit);
    config["rope_parameters"] = json!({
        "deepseek_sparse_attention": make_rope(sparse_theta),
        "sliding_attention": make_rope(sliding_theta),
    });
    config["num_nextn_predict_layers"] = json!(
        metadata
            .optional_usize("nextn_predict_layers")?
            .unwrap_or(0)
    );

    for (key, name) in [
        ("hyper_connection.epsilon", "hc_eps"),
        ("hyper_connection.magnitude", "hc_magnitude"),
    ] {
        if let Some(value) = metadata.optional_f64(key)? {
            config[name] = json!(value);
        }
    }
    if let Some(latent) = metadata.optional_usize("expert_latent_length")? {
        config["routed_expert_hidden_size"] = json!(latent);
    }

    if let Some(ple_layers) = metadata.optional_usize_values("ple.layers")? {
        let ngram_size = metadata.required_usize("ple.ngram_size")?;
        let heads_per_ngram = metadata.required_usize("ple.heads_per_ngram")?;
        let head_dim = metadata.required_usize("embedding_length_per_layer_input")?;
        let n_cols = (ngram_size - 1) * heads_per_ngram;
        let multipliers = metadata.required_usize_values("ple.layer_multipliers")?;
        let offsets = metadata.required_usize_values("ple.head_offsets")?;
        let primes = metadata.required_usize_values("ple.head_vocab_sizes")?;
        let pad_id = metadata.required_usize("engram.pad_token_id")?;
        let token_map = metadata.required_usize_values("engram.token_map")?;

        let mut layer_vocab_sizes = serde_json::Map::new();
        let mut ids_1based = Vec::with_capacity(ple_layers.len());
        for (e, &layer_0) in ple_layers.iter().enumerate() {
            let id_1 = layer_0 + 1;
            ids_1based.push(id_1);
            let slice = &primes[e * n_cols..(e + 1) * n_cols];
            let groups: Vec<Vec<usize>> =
                slice.chunks(heads_per_ngram).map(|c| c.to_vec()).collect();
            layer_vocab_sizes.insert(id_1.to_string(), json!(groups));
        }

        config["engram_enable"] = json!(true);
        config["engram_layer_ids"] = json!(ids_1based);
        config["engram_max_ngram_size"] = json!(ngram_size);
        config["engram_n_head_per_ngram"] = json!(heads_per_ngram);
        config["engram_n_embed_per_ngram"] = json!(heads_per_ngram * head_dim);
        config["engram_pad_id"] = json!(pad_id);
        config["engram_layer_head_vocab_sizes"] = JsonValue::Object(layer_vocab_sizes);
        config["_engram_gguf_multipliers"] = json!(multipliers);
        config["_engram_gguf_offsets"] = json!(offsets);
        config["_engram_gguf_token_map"] = json!(token_map);
    } else {
        config["engram_enable"] = json!(false);
    }

    Ok(config)
}

fn build_glm_moe_dsa(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = deepseek_core_json(metadata, true)?;
    let num_layers = transformer_block_count(metadata)?;
    let ctx_len = metadata.required_usize("context_length")?;
    config.insert(
        "n_shared_experts".into(),
        json!(metadata.required_usize("expert_shared_count")?),
    );
    config.insert(
        "n_routed_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(true)
        ),
    );
    config.insert(
        "index_n_heads".into(),
        json!(metadata.required_usize("attention.indexer.head_count")?),
    );
    config.insert(
        "index_head_dim".into(),
        json!(metadata.required_usize("attention.indexer.key_length")?),
    );
    config.insert(
        "index_topk".into(),
        json!(metadata.required_usize("attention.indexer.top_k")?),
    );

    let indexer_types = match indexer_types(metadata, num_layers)? {
        Some(types) => types,
        None => {
            // Match llama.cpp glm-dsa.cpp: pre-5.2 (< 1M ctx) uses full indexers on every layer;
            // GLM-5.2+ (>= 1M ctx) defaults to full on layers 0, 1, 2, 6, 10, ... and shared elsewhere.
            if ctx_len < 1_048_576 {
                vec!["full"; num_layers]
            } else {
                (0..num_layers)
                    .map(|i| {
                        if i < 3 || (i - 2).is_multiple_of(4) {
                            "full"
                        } else {
                            "shared"
                        }
                    })
                    .collect()
            }
        }
    };
    config.insert("indexer_types".into(), json!(indexer_types));
    if let Some(nextn) = metadata.optional_usize("nextn_predict_layers")? {
        config.insert("num_nextn_predict_layers".into(), json!(nextn));
    }
    Ok(JsonValue::Object(config))
}

fn build_glm_loop(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut obj = match build_glm_moe_dsa(metadata)? {
        JsonValue::Object(map) => map,
        _ => unreachable!(),
    };
    let num_layers = transformer_block_count(metadata)?;
    let loop_start = metadata.required_usize("loop.start")?;
    let loop_end = metadata.required_usize("loop.end")?;
    let loop_count = metadata.required_usize("loop.count")?;
    let swa_window = metadata.required_usize("attention.sliding_window")?;
    if loop_count != 2 || loop_start >= loop_end || loop_end > num_layers || swa_window == 0 {
        return Err(NormalConfigSynthesisError::new(format!(
            "invalid glm-loop metadata: start={loop_start}, end={loop_end}, count={loop_count}, swa={swa_window}, layers={num_layers}"
        )));
    }
    obj.insert("loop_prelude_layers".into(), json!(loop_start));
    obj.insert("loop_layers".into(), json!(loop_end - loop_start));
    obj.insert("loop_coda_layers".into(), json!(num_layers - loop_end));
    obj.insert("loop_cycles".into(), json!(loop_count));
    obj.insert("loop_swa_window".into(), json!(swa_window));
    Ok(JsonValue::Object(obj))
}

// Mistral's `params.json`; what llama.cpp leaves out of the file it hardcodes
fn build_nemochonk(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    const HOUSEHOLDER_UPDATES: usize = 3;
    const ACTIVATION_CAP: f64 = 16.0;
    // a GGUF holds what each stream keeps, not the logit this scales
    const MAX_FORGET: f64 = 0.0;
    const MTP_DEPTH: usize = 3;

    let blocks = metadata.required_usize("block_count")?;
    let mapped = transformer_block_count(metadata)?;
    let per_block = |suffix: &str| {
        // a head from a file of its own leaves the model's arrays without an entry for it
        let values = match metadata.per_layer_usize(suffix, blocks) {
            Err(_) if blocks > mapped => metadata.per_layer_usize(suffix, mapped)?,
            values => values?,
        };
        values.ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "NemoChonk config requires `{}`",
                metadata.key(suffix)
            ))
        })
    };
    let kv_heads = per_block("attention.head_count_kv")?;
    let dense = per_block("feed_forward_length")?;
    let experts = per_block("expert_feed_forward_length")?;
    let mut pattern = String::new();
    for block in 0..mapped {
        pattern.push(if kv_heads[block] == 0 { 'M' } else { '*' });
        if dense[block] > 0 {
            pattern.push('-');
        } else if experts[block] > 0 {
            pattern.push('E');
        }
    }
    let largest = |values: &[usize]| values.iter().copied().max().unwrap_or(0);
    if matches!(metadata.expert_gating()?, Some(ExpertGating::Softmax)) {
        return Err(NormalConfigSynthesisError::new(
            "NemoChonk routes its experts by sigmoid scores",
        ));
    }
    let renormalize = metadata.optional_bool("expert_weights_norm")?;
    let gdp_heads = metadata.required_usize("ssm.group_count")?;
    let v_heads = metadata.required_usize("ssm.time_step_rank")?;
    let inner = metadata.required_usize("ssm.inner_size")?;
    if v_heads == 0 || !inner.is_multiple_of(v_heads) {
        return Err(NormalConfigSynthesisError::new(format!(
            "`{}` ({inner}) is not a multiple of {v_heads} heads",
            metadata.key("ssm.inner_size")
        )));
    }
    let dsa = json!({
        "topk": metadata.required_usize("attention.indexer.top_k")?,
        "n_heads": metadata.required_usize("attention.indexer.head_count")?,
        "head_dim": metadata.required_usize("attention.indexer.key_length")?,
        "norm_eps": metadata.required_f64("attention.layer_norm_epsilon")?,
    });
    let mut config = json!({
        "architectures": ["MistralLarge5ForCausalLM"],
        "dim": metadata.required_uniform_usize("embedding_length")?,
        "head_dim": metadata.required_usize("attention.key_length")?,
        "hidden_dim": largest(&dense),
        "n_heads": metadata.required_uniform_nonzero_usize("attention.head_count")?,
        "n_kv_heads": largest(&kv_heads),
        "norm_eps": metadata.required_f64("attention.layer_norm_rms_epsilon")?,
        "vocab_size": metadata.vocab_size()?,
        "tied_embeddings": metadata.tie_word_embeddings(),
        "max_position_embeddings": metadata.required_usize("context_length")?,
        "hybrid_layer_pattern": pattern,
        "squared_relu_tanh_clamp_scale": ACTIVATION_CAP,
        "dsa": dsa,
        "moe": {
            "num_experts": metadata.required_usize("expert_count")?,
            "num_experts_per_tok": metadata.required_usize("expert_used_count")?,
            "expert_hidden_dim": largest(&experts),
            "num_shared_experts": metadata.required_usize("expert_shared_count")?,
            "expert_latent_dim": metadata.required_usize("moe_latent_size")?,
            "routed_scale": metadata.required_f64("expert_weights_scale")?,
            "renorm_strategy": if renormalize == Some(false) { "SIGMOID" } else { "NORMALIZED_SIGMOID" },
            "router_bias_space": metadata.optional_string("router_bias_space")?.unwrap_or("score"),
        },
        "gdp": {
            "n_qk_heads": gdp_heads,
            "n_v_heads": v_heads,
            "qk_head_dim": metadata.required_usize("ssm.state_size")?,
            "v_head_dim": inner / v_heads,
            "conv_kernel_size": metadata.required_usize("ssm.conv_kernel")?,
            "decay": { "lower_bound": metadata.optional_f64("ssm.decay_min")? },
            "num_householder": HOUSEHOLDER_UPDATES,
            "updates_outermost": true,
        },
        "residual": { "wide_residual": {
            "num_residuals": metadata.required_usize("hyper_connection.count")?,
            "retention": { "max_forget": MAX_FORGET },
        } },
    });
    if blocks > mapped {
        config["mtp"] = json!({
            "n_layers": blocks - mapped,
            "depth": MTP_DEPTH,
            "is_moe": true,
            "dsa": dsa,
        });
    }
    Ok(config)
}

fn build_glm5_next(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let num_layers = transformer_block_count(metadata)?;
    let total_blocks = metadata.required_usize("block_count")?;
    let heads = metadata.required_usize("attention.head_count")?;
    let kv_heads = metadata
        .per_layer_usize("attention.head_count_kv", total_blocks)
        .or_else(|err| {
            if total_blocks != num_layers {
                metadata.per_layer_usize("attention.head_count_kv", num_layers)
            } else {
                Err(err)
            }
        })?
        .ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "GLM-5.3-Flash config requires `{}`",
                metadata.key("attention.head_count_kv")
            ))
        })?;
    let layer_types: Vec<&str> = kv_heads
        .iter()
        .take(num_layers)
        .map(|&n| {
            if n == 0 {
                "linear_attention"
            } else {
                "deepseek_sparse_attention"
            }
        })
        .collect();
    let full_attn_layers: Vec<usize> = kv_heads
        .iter()
        .take(num_layers)
        .enumerate()
        .filter_map(|(i, &n)| (n > 0).then_some(i))
        .collect();
    let rope = metadata
        .optional_usize("rope.dimension_count")?
        .unwrap_or(0);
    let key_length_mla = metadata.required_usize("attention.key_length_mla")?;
    let qk_nope_head_dim = key_length_mla.checked_sub(rope).ok_or_else(|| {
        NormalConfigSynthesisError::new(format!(
            "`{}` ({rope}) exceeds `{}` ({key_length_mla})",
            metadata.key("rope.dimension_count"),
            metadata.key("attention.key_length_mla")
        ))
    })?;
    let swiglu_limit = match metadata.metadata.get(&metadata.key("swiglu_clamp_exp")) {
        Some(GgufValue::F32(v)) => Some(f64::from(*v)),
        Some(GgufValue::F64(v)) => Some(*v),
        Some(GgufValue::Array(items)) => items.first().and_then(|v| match v {
            GgufValue::F32(x) => Some(f64::from(*x)),
            GgufValue::F64(x) => Some(*x),
            _ => None,
        }),
        _ => None,
    };
    let scoring_func = match metadata.expert_gating()? {
        Some(ExpertGating::Softmax) => "softmax",
        Some(ExpertGating::Sigmoid) | None => "sigmoid",
    };
    let indexer_types =
        indexer_types(metadata, num_layers)?.unwrap_or_else(|| vec!["full"; num_layers]);

    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert(
        "hidden_size".into(),
        json!(metadata.required_uniform_usize("embedding_length")?),
    );
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_uniform_usize("feed_forward_length")?),
    );
    config.insert("num_hidden_layers".into(), json!(num_layers));
    config.insert(
        "num_nextn_predict_layers".into(),
        json!(
            metadata
                .optional_usize("nextn_predict_layers")?
                .unwrap_or(0)
        ),
    );
    config.insert("num_attention_heads".into(), json!(heads));
    config.insert(
        "rms_norm_eps".into(),
        json!(
            metadata
                .optional_f64("attention.layer_norm_rms_epsilon")?
                .unwrap_or(1e-5)
        ),
    );
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert(
        "max_position_embeddings".into(),
        json!(metadata.required_usize("context_length")?),
    );
    config.insert(
        "q_lora_rank".into(),
        json!(metadata.required_usize("attention.q_lora_rank")?),
    );
    config.insert(
        "kv_lora_rank".into(),
        json!(metadata.required_usize("attention.kv_lora_rank")?),
    );
    config.insert("qk_nope_head_dim".into(), json!(qk_nope_head_dim));
    config.insert("qk_rope_head_dim".into(), json!(rope));
    config.insert(
        "v_head_dim".into(),
        json!(metadata.required_usize("attention.value_length_mla")?),
    );
    config.insert("mla_use_nope".into(), json!(true));
    config.insert(
        "index_n_heads".into(),
        json!(metadata.required_usize("attention.indexer.head_count")?),
    );
    config.insert(
        "index_head_dim".into(),
        json!(metadata.required_usize("attention.indexer.key_length")?),
    );
    config.insert(
        "index_topk".into(),
        json!(metadata.required_usize("attention.indexer.top_k")?),
    );
    config.insert(
        "index_kpool".into(),
        json!(
            metadata
                .optional_usize("attention.indexer.kpool")?
                .unwrap_or(4)
        ),
    );
    config.insert(
        "index_kpool_always_select_tail".into(),
        json!(
            metadata
                .optional_bool("attention.indexer.kpool_select_tail")?
                .unwrap_or(true)
        ),
    );
    config.insert("indexer_types".into(), json!(indexer_types));
    config.insert("layer_types".into(), json!(layer_types));
    config.insert(
        "hc_mult".into(),
        json!(
            metadata
                .optional_usize("hyper_connection.count")?
                .unwrap_or(4)
        ),
    );
    config.insert(
        "hc_sinkhorn_iters".into(),
        json!(
            metadata
                .optional_usize("hyper_connection.sinkhorn_iterations")?
                .unwrap_or(20)
        ),
    );
    config.insert(
        "hc_eps".into(),
        json!(
            metadata
                .optional_f64("hyper_connection.epsilon")?
                .unwrap_or(1e-6)
        ),
    );
    config.insert(
        "n_routed_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "moe_intermediate_size".into(),
        json!(metadata.required_uniform_usize("expert_feed_forward_length")?),
    );
    config.insert(
        "n_shared_experts".into(),
        json!(metadata.optional_usize("expert_shared_count")?.unwrap_or(1)),
    );
    config.insert(
        "first_k_dense_replace".into(),
        json!(
            metadata
                .optional_usize("leading_dense_block_count")?
                .unwrap_or(0)
        ),
    );
    config.insert(
        "n_group".into(),
        json!(metadata.optional_usize("expert_group_count")?.unwrap_or(1)),
    );
    config.insert(
        "topk_group".into(),
        json!(
            metadata
                .optional_usize("expert_group_used_count")?
                .unwrap_or(1)
        ),
    );
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(true)
        ),
    );
    config.insert(
        "routed_scaling_factor".into(),
        json!(
            metadata
                .optional_f64("expert_weights_scale")?
                .unwrap_or(2.5)
        ),
    );
    config.insert("scoring_func".into(), json!(scoring_func));
    if let Some(limit) = swiglu_limit {
        config.insert("swiglu_limit".into(), json!(limit));
    }
    let mut lac = json!({
        "full_attn_layers": full_attn_layers,
        "head_dim": metadata.required_usize("kda.head_dim")?,
        "num_heads": heads,
        "short_conv_kernel_size": metadata.required_usize("ssm.conv_kernel")?,
    });
    if let Some(lb) = metadata.optional_f64("kda.gate_lower_bound")?
        && let Some(obj) = lac.as_object_mut()
    {
        obj.insert("gate_lower_bound".into(), json!(lb));
    }
    config.insert("linear_attn_config".into(), lac);
    config.insert("quantization_config".into(), JsonValue::Null);
    Ok(JsonValue::Object(config))
}

fn build_qwen3(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let (use_sliding_window, max_window_layers) = qwen3_sliding_policy(metadata, &fields)?;
    let mut config = fields.rms_json();
    config.insert(
        "rope_scaling".into(),
        decoder_rope_scaling(metadata, "Qwen3")?,
    );
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("use_sliding_window".into(), json!(use_sliding_window));
    config.insert("max_window_layers".into(), json!(max_window_layers));
    Ok(JsonValue::Object(config))
}

fn olmo_core(
    metadata: &MetadataView<'_>,
    intermediate_size: usize,
) -> SynthesisResult<JsonMap<String, JsonValue>> {
    let fields = StandardFields::read_with_intermediate_size(metadata, None, intermediate_size)?;
    let mut config = fields.rms_json();
    config.insert("hidden_act".into(), json!("silu"));
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    config.insert(
        "clip_qkv".into(),
        json!(metadata.optional_f64("attention.clamp_kqv")?),
    );
    Ok(config)
}

fn build_olmo(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "OLMo")?;
    let config = olmo_core(
        metadata,
        metadata.required_uniform_usize("feed_forward_length")?,
    )?;
    Ok(JsonValue::Object(config))
}

fn build_olmo2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let layers = transformer_block_count(metadata)?;
    let mut config = olmo_core(
        metadata,
        metadata.required_uniform_usize("feed_forward_length")?,
    )?;
    if let Some(pattern) = metadata.sliding_pattern(layers)? {
        let layer_types = pattern
            .iter()
            .map(|&sliding| {
                if sliding {
                    "sliding_attention"
                } else {
                    "full_attention"
                }
            })
            .collect::<Vec<_>>();
        config.insert("layer_types".into(), json!(layer_types));
        config.insert(
            "sliding_window".into(),
            json!(metadata.required_usize("attention.sliding_window")?),
        );
    }
    let rope_scaling = match metadata.optional_string("rope.scaling.type")? {
        None | Some("none") => JsonValue::Null,
        Some("yarn") => json!({
            "rope_type": "yarn",
            "factor": metadata.required_f64("rope.scaling.factor")?,
            "original_max_position_embeddings": metadata.required_usize("rope.scaling.original_context_length")?,
            "beta_fast": metadata.required_f64("rope.scaling.yarn_beta_fast")?,
            "beta_slow": metadata.required_f64("rope.scaling.yarn_beta_slow")?,
            "attention_factor": metadata.optional_f64("rope.scaling.yarn_attn_factor")?,
        }),
        Some(scaling_type) => {
            return Err(NormalConfigSynthesisError::new(format!(
                "Standalone OLMo 2 config cannot represent GGUF RoPE scaling type `{scaling_type}`"
            )));
        }
    };
    config.insert("rope_scaling".into(), rope_scaling);
    Ok(JsonValue::Object(config))
}

const ERNIE45_ROPE_THETA: f64 = 500_000.0;

fn ernie4_5_core(metadata: &MetadataView<'_>) -> SynthesisResult<JsonMap<String, JsonValue>> {
    let fields = StandardFields::read(metadata, Some(ERNIE45_ROPE_THETA))?;
    require_full_rotary(metadata, fields.head_dim)?;
    let mut config = fields.rms_json();
    config.insert(
        "rope_scaling".into(),
        decoder_rope_scaling(metadata, "ERNIE 4.5")?,
    );
    config.remove("sliding_window");
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("use_bias".into(), json!(false));
    config.insert(
        "num_nextn_predict_layers".into(),
        json!(usize::from(
            metadata.has_tensor_marker(super::normal_bindings::ERNIE_MTP_PREFIX)
        )),
    );
    Ok(config)
}

fn build_ernie4_5(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    Ok(JsonValue::Object(ernie4_5_core(metadata)?))
}

// llama.cpp writes the leading dense layers and the MoE interval; every layer after them is MoE
fn build_ernie4_5_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = ernie4_5_core(metadata)?;
    config.insert(
        "moe_num_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "moe_k".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "moe_intermediate_size".into(),
        json!(metadata.required_usize("expert_feed_forward_length")?),
    );
    config.insert(
        "moe_num_shared_experts".into(),
        json!(metadata.optional_usize("expert_shared_count")?.unwrap_or(0)),
    );
    config.insert(
        "moe_layer_start_index".into(),
        json!(
            metadata
                .optional_usize("leading_dense_block_count")?
                .unwrap_or(0)
        ),
    );
    config.insert("moe_layer_end_index".into(), json!(-1));
    config.insert(
        "moe_layer_interval".into(),
        json!(
            metadata
                .optional_usize("interleave_moe_layer_step")?
                .unwrap_or(1)
        ),
    );
    Ok(JsonValue::Object(config))
}

// llama.cpp keeps one mixer or one feed-forward per block, which its tensors name
fn nemotron_h_layer_type(metadata: &MetadataView<'_>, layer: usize) -> &'static str {
    if metadata.layer_has_tensor(layer, ".ssm_conv1d.") {
        "mamba"
    } else if metadata.layer_has_tensor(layer, ".attn_q.") {
        "attention"
    } else if metadata.layer_has_tensor(layer, ".ffn_gate_inp.") {
        "moe"
    } else {
        "mlp"
    }
}

fn build_nemotron_h(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let hidden = metadata.required_usize("embedding_length")?;
    let nextn_layers = metadata
        .optional_usize("nextn_predict_layers")?
        .unwrap_or(0);
    let total = metadata.required_usize("block_count")?;
    let blocks = total.saturating_sub(nextn_layers);
    let layer_types = (0..blocks)
        .map(|layer| nemotron_h_layer_type(metadata, layer))
        .collect::<Vec<_>>();
    let heads = metadata.required_usize("attention.head_count")?;
    // per-layer arrays, zero where a block holds no attention or no dense feed-forward
    let widest = |suffix| -> SynthesisResult<Option<usize>> {
        Ok(metadata
            .optional_usize_values(suffix)?
            .and_then(|values| values.into_iter().max()))
    };
    let kv_heads = widest("attention.head_count_kv")?.unwrap_or(heads);
    // a dense MLP block's own entry, else the widest
    let ffn_widths = metadata
        .optional_usize_values("feed_forward_length")?
        .unwrap_or_default();
    let mlp_width = match layer_types.iter().position(|kind| *kind == "mlp") {
        Some(layer) if ffn_widths.len() > 1 => ffn_widths.get(layer).copied().unwrap_or(0),
        _ => ffn_widths.iter().copied().max().unwrap_or(0),
    };
    let inner = metadata.required_usize("ssm.inner_size")?;
    let mamba_heads = metadata.required_usize("ssm.time_step_rank")?;
    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert("hidden_size".into(), json!(hidden));
    config.insert("layers_block_type".into(), json!(layer_types));
    // the head is one attention layer and one MoE, in one block (llama.cpp's `--mtp`) or one each
    config.insert(
        "num_nextn_predict_layers".into(),
        json!(nextn_layers.min(1)),
    );
    config.insert("num_attention_heads".into(), json!(heads));
    config.insert("num_key_value_heads".into(), json!(kv_heads));
    config.insert("head_dim".into(), json!(metadata.head_dim(hidden, heads)?));
    config.insert(
        "max_position_embeddings".into(),
        json!(metadata.required_usize("context_length")?),
    );
    config.insert("intermediate_size".into(), json!(mlp_width));
    config.insert("mlp_hidden_act".into(), json!("relu2"));
    config.insert(
        "ssm_state_size".into(),
        json!(metadata.required_usize("ssm.state_size")?),
    );
    config.insert("mamba_num_heads".into(), json!(mamba_heads));
    config.insert("mamba_head_dim".into(), json!(inner / mamba_heads));
    config.insert(
        "n_groups".into(),
        json!(metadata.required_usize("ssm.group_count")?),
    );
    config.insert(
        "conv_kernel".into(),
        json!(metadata.required_usize("ssm.conv_kernel")?),
    );
    if let Some(experts) = metadata.optional_usize("expert_count")? {
        // a Puzzle checkpoint's (Bolt's) per layer; its routers' rows give each layer's expert count
        // the stack's entries, and the head's when the arrays run past it (a head kept as blocks of its own)
        let per_layer = |suffix| -> SynthesisResult<(Vec<usize>, Vec<usize>)> {
            let count = match metadata.optional_usize_values(suffix)? {
                Some(values) if values.len() == total && nextn_layers > 0 => total,
                _ => blocks,
            };
            let mut values = metadata.per_layer_usize(suffix, count)?.ok_or_else(|| {
                NormalConfigSynthesisError::new(format!(
                    "GGUF metadata is missing `{}`",
                    metadata.key(suffix)
                ))
            })?;
            let head = values.split_off(blocks.min(values.len()));
            Ok((values, head))
        };
        let (used, head_used) = per_layer("expert_used_count")?;
        let (widths, head_widths) = per_layer("expert_feed_forward_length")?;
        // a Puzzle head's own experts, from the head block that routes
        if let Some((top_k, width)) = head_used
            .iter()
            .zip(&head_widths)
            .find(|(top_k, _)| **top_k > 0)
        {
            config.insert(
                "mtp_block_configs".into(),
                json!([
                    { "block_type": "attention" },
                    { "block_type": "moe", "num_experts_per_tok": top_k, "moe_intermediate_size": width },
                ]),
            );
        }
        let widest = |values: &[usize]| values.iter().copied().max().unwrap_or(0);
        config.insert("n_routed_experts".into(), json!(experts));
        config.insert("num_experts_per_tok".into(), json!(widest(&used)));
        config.insert("moe_intermediate_size".into(), json!(widest(&widths)));
        let uniform = |values: &[usize]| {
            let moe = layer_types
                .iter()
                .zip(values)
                .filter(|(kind, _)| **kind == "moe");
            moe.map(|(_, v)| *v)
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                <= 1
        };
        if !uniform(&used) || !uniform(&widths) {
            let block_configs = layer_types
                .iter()
                .enumerate()
                .map(|(layer, kind)| match *kind {
                    "moe" => json!({
                        "block_type": kind,
                        "num_experts_per_tok": used[layer],
                        "moe_intermediate_size": widths[layer],
                    }),
                    _ => json!({ "block_type": kind }),
                })
                .collect::<Vec<_>>();
            config.insert("block_configs".into(), json!(block_configs));
        }
        config.insert(
            "moe_shared_expert_intermediate_size".into(),
            json!(metadata.required_usize("expert_shared_feed_forward_length")?),
        );
        if let Some(latent) = metadata.optional_usize("moe_latent_size")? {
            config.insert("moe_latent_size".into(), json!(latent));
        }
        config.insert(
            "routed_scaling_factor".into(),
            json!(
                metadata
                    .optional_f64("expert_weights_scale")?
                    .unwrap_or(1.0)
            ),
        );
        config.insert(
            "norm_topk_prob".into(),
            json!(
                metadata
                    .optional_bool("expert_weights_norm")?
                    .unwrap_or(true)
            ),
        );
    }
    config.insert("layer_norm_epsilon".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    Ok(JsonValue::Object(config))
}

// llama.cpp folds the muP multipliers into the weights, so they keep their default of one here
fn build_falcon_h1(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "Falcon-H1")?;
    let hidden = metadata.required_usize("embedding_length")?;
    let heads = metadata.required_usize("attention.head_count")?;
    let inner = metadata.required_usize("ssm.inner_size")?;
    let mamba_heads = metadata.required_usize("ssm.time_step_rank")?;
    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert("hidden_size".into(), json!(hidden));
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_uniform_usize("feed_forward_length")?),
    );
    config.insert(
        "num_hidden_layers".into(),
        json!(transformer_block_count(metadata)?),
    );
    config.insert("num_attention_heads".into(), json!(heads));
    config.insert(
        "num_key_value_heads".into(),
        json!(metadata.required_uniform_usize("attention.head_count_kv")?),
    );
    config.insert("head_dim".into(), json!(metadata.head_dim(hidden, heads)?));
    config.insert("rms_norm_eps".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "rope_theta".into(),
        json!(metadata.rope_theta(Some(DEFAULT_ROPE_THETA))?),
    );
    config.insert(
        "max_position_embeddings".into(),
        json!(metadata.required_usize("context_length")?),
    );
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert("mamba_d_ssm".into(), json!(inner));
    config.insert("mamba_n_heads".into(), json!(mamba_heads));
    config.insert("mamba_d_head".into(), json!(inner / mamba_heads));
    config.insert(
        "mamba_n_groups".into(),
        json!(metadata.required_usize("ssm.group_count")?),
    );
    config.insert(
        "mamba_d_state".into(),
        json!(metadata.required_usize("ssm.state_size")?),
    );
    config.insert(
        "mamba_d_conv".into(),
        json!(metadata.required_usize("ssm.conv_kernel")?),
    );
    config.insert(
        "mamba_conv_bias".into(),
        json!(metadata.has_tensor_marker(".ssm_conv1d.bias")),
    );
    config.insert(
        "mamba_proj_bias".into(),
        json!(metadata.has_tensor_marker(".ssm_in.bias")),
    );
    config.insert(
        "mamba_rms_norm".into(),
        json!(metadata.has_tensor_marker(".ssm_norm")),
    );
    config.insert("mamba_norm_before_gate".into(), json!(false));
    config.insert("quantization_config".into(), JsonValue::Null);
    Ok(JsonValue::Object(config))
}

// llama.cpp writes no head width: the inner width over its `time_step_rank`, the head count
fn build_mamba2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let hidden = metadata.required_usize("embedding_length")?;
    let inner = metadata.required_usize("ssm.inner_size")?;
    let heads = metadata.required_usize("ssm.time_step_rank")?;
    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert("hidden_size".into(), json!(hidden));
    config.insert(
        "num_hidden_layers".into(),
        json!(metadata.required_usize("block_count")?),
    );
    config.insert("num_heads".into(), json!(heads));
    config.insert(
        "head_dim".into(),
        json!(exact_div(metadata, "ssm inner size / heads", inner, heads)?),
    );
    config.insert(
        "expand".into(),
        json!(exact_div(
            metadata,
            "ssm inner size / embedding length",
            inner,
            hidden
        )?),
    );
    config.insert(
        "n_groups".into(),
        json!(metadata.required_usize("ssm.group_count")?),
    );
    config.insert(
        "state_size".into(),
        json!(metadata.required_usize("ssm.state_size")?),
    );
    config.insert(
        "conv_kernel".into(),
        json!(metadata.required_usize("ssm.conv_kernel")?),
    );
    config.insert("layer_norm_epsilon".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "use_conv_bias".into(),
        json!(metadata.has_tensor_marker(".ssm_conv1d.bias")),
    );
    config.insert(
        "use_bias".into(),
        json!(metadata.has_tensor_marker(".ssm_in.bias")),
    );
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert("quantization_config".into(), JsonValue::Null);
    Ok(JsonValue::Object(config))
}

// Falcon-Mamba is mamba with `ssm.dt_b_c_rms`, which the config carries as its flag for the dt, B and C norms
fn build_mamba(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = JsonMap::new();
    config.insert(
        "dt_b_c_norm".into(),
        json!(metadata.optional_bool("ssm.dt_b_c_rms")?.unwrap_or(false)),
    );
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert(
        "hidden_size".into(),
        json!(metadata.required_usize("embedding_length")?),
    );
    config.insert(
        "num_hidden_layers".into(),
        json!(metadata.required_usize("block_count")?),
    );
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_usize("ssm.inner_size")?),
    );
    config.insert(
        "state_size".into(),
        json!(metadata.required_usize("ssm.state_size")?),
    );
    config.insert(
        "conv_kernel".into(),
        json!(metadata.required_usize("ssm.conv_kernel")?),
    );
    config.insert(
        "time_step_rank".into(),
        json!(metadata.required_usize("ssm.time_step_rank")?),
    );
    config.insert("layer_norm_epsilon".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "use_conv_bias".into(),
        json!(metadata.has_tensor_marker(".ssm_conv1d.bias")),
    );
    config.insert(
        "use_bias".into(),
        json!(metadata.has_tensor_marker(".ssm_in.bias")),
    );
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert("quantization_config".into(), JsonValue::Null);
    Ok(JsonValue::Object(config))
}

// the period and offset of the layers `is_layer` picks, as Jamba's config writes them; one such layer repeats once per
// stack
fn layer_period(layers: &[usize], block_count: usize) -> (usize, usize) {
    match layers {
        [] => (block_count, 0),
        [only] => (block_count, *only),
        [first, second, ..] => (second - first, *first),
    }
}

// llama.cpp writes no attention or expert periods: attention layers are those with KV heads, MoE layers those with
// stacked experts
fn build_jamba(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let hidden = metadata.required_usize("embedding_length")?;
    let block_count = metadata.required_usize("block_count")?;
    let kv = metadata
        .per_layer_usize("attention.head_count_kv", block_count)?
        .ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "Standalone `jamba` config requires `{}`",
                metadata.key("attention.head_count_kv")
            ))
        })?;
    let attention = (0..block_count).filter(|&l| kv[l] > 0).collect::<Vec<_>>();
    let experts = (0..block_count)
        .filter(|&l| metadata.layer_has_tensor(l, ".ffn_gate_exps."))
        .collect::<Vec<_>>();
    let (attn_period, attn_offset) = layer_period(&attention, block_count);
    let (expert_period, expert_offset) = layer_period(&experts, block_count);
    let inner = metadata.required_usize("ssm.inner_size")?;
    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert("hidden_size".into(), json!(hidden));
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_uniform_usize("feed_forward_length")?),
    );
    config.insert("num_hidden_layers".into(), json!(block_count));
    config.insert(
        "num_attention_heads".into(),
        json!(metadata.required_uniform_usize("attention.head_count")?),
    );
    config.insert(
        "num_key_value_heads".into(),
        json!(metadata.required_uniform_nonzero_usize("attention.head_count_kv")?),
    );
    config.insert("rms_norm_eps".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "max_position_embeddings".into(),
        json!(metadata.required_usize("context_length")?),
    );
    config.insert("attn_layer_period".into(), json!(attn_period));
    config.insert("attn_layer_offset".into(), json!(attn_offset));
    config.insert("expert_layer_period".into(), json!(expert_period));
    config.insert("expert_layer_offset".into(), json!(expert_offset));
    let num_experts = if experts.is_empty() {
        1
    } else {
        metadata.required_usize("expert_count")?
    };
    config.insert("num_experts".into(), json!(num_experts));
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.optional_usize("expert_used_count")?.unwrap_or(1)),
    );
    config.insert(
        "mamba_d_state".into(),
        json!(metadata.required_usize("ssm.state_size")?),
    );
    config.insert(
        "mamba_d_conv".into(),
        json!(metadata.required_usize("ssm.conv_kernel")?),
    );
    config.insert(
        "mamba_expand".into(),
        json!(exact_div(
            metadata,
            "ssm inner size / embedding length",
            inner,
            hidden
        )?),
    );
    config.insert(
        "mamba_dt_rank".into(),
        json!(metadata.required_usize("ssm.time_step_rank")?),
    );
    config.insert(
        "mamba_conv_bias".into(),
        json!(metadata.has_tensor_marker(".ssm_conv1d.bias")),
    );
    config.insert(
        "mamba_proj_bias".into(),
        json!(metadata.has_tensor_marker(".ssm_in.bias")),
    );
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert("quantization_config".into(), JsonValue::Null);
    Ok(JsonValue::Object(config))
}

fn build_rwkv7(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert(
        "hidden_size".into(),
        json!(metadata.required_usize("embedding_length")?),
    );
    config.insert(
        "num_hidden_layers".into(),
        json!(metadata.required_usize("block_count")?),
    );
    config.insert(
        "head_dim".into(),
        json!(metadata.required_usize("wkv.head_size")?),
    );
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_uniform_usize("feed_forward_length")?),
    );
    config.insert("norm_eps".into(), json!(metadata.norm_epsilon()?));
    for (key, suffix) in [
        ("decay_low_rank_dim", "attention.decay_lora_rank"),
        ("a_low_rank_dim", "attention.iclr_lora_rank"),
        ("v_low_rank_dim", "attention.value_residual_mix_lora_rank"),
        ("gate_low_rank_dim", "attention.gate_lora_rank"),
    ] {
        config.insert(key.into(), json!(metadata.required_usize(suffix)?));
    }
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert("quantization_config".into(), JsonValue::Null);
    Ok(JsonValue::Object(config))
}

// the converter divides the output weights by 2^(layer / n), which `rescaled_every` tells the model to undo
fn build_rwkv6(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert(
        "hidden_size".into(),
        json!(metadata.required_usize("embedding_length")?),
    );
    config.insert(
        "num_hidden_layers".into(),
        json!(metadata.required_usize("block_count")?),
    );
    config.insert(
        "head_size".into(),
        json!(metadata.required_usize("wkv.head_size")?),
    );
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_uniform_usize("feed_forward_length")?),
    );
    config.insert("layer_norm_epsilon".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "rescaled_every".into(),
        json!(metadata.optional_usize("rescale_every_n_layers")?),
    );
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert("quantization_config".into(), JsonValue::Null);
    Ok(JsonValue::Object(config))
}

// the RWKV hybrids' Qwen2 ends and widths
fn rwkv_hybrid_core(metadata: &MetadataView<'_>) -> SynthesisResult<JsonMap<String, JsonValue>> {
    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert(
        "hidden_size".into(),
        json!(metadata.required_usize("embedding_length")?),
    );
    config.insert(
        "num_hidden_layers".into(),
        json!(metadata.required_usize("block_count")?),
    );
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_uniform_usize("feed_forward_length")?),
    );
    config.insert("rms_norm_eps".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert("quantization_config".into(), JsonValue::Null);
    Ok(config)
}

// llama.cpp keeps ARWKV's gate only with a gate rank, and its group norm only as `time_mix_ln` tensors
fn build_arwkv7(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = rwkv_hybrid_core(metadata)?;
    config.insert(
        "head_size".into(),
        json!(metadata.required_usize("wkv.head_size")?),
    );
    config.insert(
        "wkv_has_gate".into(),
        json!(
            metadata
                .optional_usize("attention.gate_lora_rank")?
                .unwrap_or(0)
                > 0
        ),
    );
    config.insert(
        "wkv_has_group_norm".into(),
        json!(metadata.has_tensor_marker(".time_mix_ln.")),
    );
    Ok(JsonValue::Object(config))
}

// the converter writes a head count of 0 beside the head size; the key/value heads are Qwen2's
fn build_rwkv6qwen2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = rwkv_hybrid_core(metadata)?;
    let hidden = metadata.required_usize("embedding_length")?;
    let head_size = metadata.required_usize("wkv.head_size")?;
    let heads = hidden / head_size;
    config.insert("num_attention_heads".into(), json!(heads));
    config.insert("head_dim".into(), json!(head_size));
    // llama.cpp reads 0 or a missing count as one key/value head per head
    let kv_heads = metadata
        .optional_usize("attention.head_count_kv")?
        .filter(|n| *n > 0)
        .unwrap_or(heads);
    config.insert("num_key_value_heads".into(), json!(kv_heads));
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".time_mix_key.bias")),
    );
    config.insert("attention_output_bias".into(), json!(false));
    Ok(JsonValue::Object(config))
}

// the converter marks a KDA layer with no key/value heads and an MLA layer with one (its latent cache's); the
// checkpoint numbers its full layers from one
fn build_kimi_linear(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let layers = metadata.required_usize("block_count")?;
    let kv_heads = metadata.required_usize_values("attention.head_count_kv")?;
    let full_attn_layers = (0..layers)
        .filter(|&layer| {
            kv_heads
                .get(layer)
                .or(kv_heads.first())
                .is_some_and(|n| *n > 0)
        })
        .map(|layer| layer + 1)
        .collect::<Vec<_>>();
    let heads = metadata.required_usize("attention.head_count")?;
    let rope = metadata.required_usize("rope.dimension_count")?;
    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert(
        "hidden_size".into(),
        json!(metadata.required_usize("embedding_length")?),
    );
    config.insert("num_hidden_layers".into(), json!(layers));
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_uniform_usize("feed_forward_length")?),
    );
    config.insert("num_attention_heads".into(), json!(heads));
    config.insert("rms_norm_eps".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert(
        "q_lora_rank".into(),
        json!(metadata.optional_usize("attention.q_lora_rank")?),
    );
    config.insert(
        "kv_lora_rank".into(),
        json!(metadata.required_usize("attention.kv_lora_rank")?),
    );
    config.insert("qk_rope_head_dim".into(), json!(rope));
    config.insert(
        "qk_nope_head_dim".into(),
        json!(metadata.required_usize("attention.key_length_mla")? - rope),
    );
    config.insert(
        "v_head_dim".into(),
        json!(metadata.required_usize("attention.value_length_mla")?),
    );
    config.insert("mla_use_nope".into(), json!(true));
    config.insert(
        "num_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_token".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "moe_intermediate_size".into(),
        json!(metadata.required_uniform_usize("expert_feed_forward_length")?),
    );
    config.insert(
        "num_shared_experts".into(),
        json!(metadata.optional_usize("expert_shared_count")?.unwrap_or(0)),
    );
    config.insert(
        "first_k_dense_replace".into(),
        json!(
            metadata
                .optional_usize("leading_dense_block_count")?
                .unwrap_or(0)
        ),
    );
    config.insert(
        "routed_scaling_factor".into(),
        json!(
            metadata
                .optional_f64("expert_weights_scale")?
                .unwrap_or(1.0)
        ),
    );
    config.insert(
        "model_max_length".into(),
        json!(metadata.required_usize("context_length")?),
    );
    config.insert(
        "linear_attn_config".into(),
        json!({
            "full_attn_layers": full_attn_layers,
            "head_dim": metadata.required_usize("kda.head_dim")?,
            "num_heads": heads,
            "short_conv_kernel_size": metadata.required_usize("ssm.conv_kernel")?,
        }),
    );
    config.insert("quantization_config".into(), JsonValue::Null);
    Ok(JsonValue::Object(config))
}

fn build_raon1_mini(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let layers = metadata.required_usize("block_count")?;
    let kv_heads = metadata.required_usize_values("attention.head_count_kv")?;
    let mut mla_layers = Vec::new();
    let mut rda_layers = Vec::new();
    for layer in 0..layers {
        let kv = kv_heads
            .get(layer)
            .or(kv_heads.first())
            .copied()
            .unwrap_or(0);
        if kv == 0 {
            rda_layers.push(layer + 1);
        } else {
            mla_layers.push(layer + 1);
        }
    }
    let heads = metadata.required_usize("attention.head_count")?;
    let rope = metadata.required_usize("rope.dimension_count")?;
    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert(
        "hidden_size".into(),
        json!(metadata.required_usize("embedding_length")?),
    );
    config.insert("num_hidden_layers".into(), json!(layers));
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_uniform_usize("feed_forward_length")?),
    );
    config.insert("num_attention_heads".into(), json!(heads));
    config.insert("rms_norm_eps".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "mla_latent_norm_eps".into(),
        json!(
            metadata
                .optional_f64("attention.latent_norm_rms_epsilon")?
                .unwrap_or(1e-6)
        ),
    );
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert(
        "max_position_embeddings".into(),
        json!(metadata.required_usize("context_length")?),
    );
    config.insert(
        "q_lora_rank".into(),
        json!(metadata.required_usize("attention.q_lora_rank")?),
    );
    config.insert(
        "kv_lora_rank".into(),
        json!(metadata.required_usize("attention.kv_lora_rank")?),
    );
    config.insert("qk_rope_head_dim".into(), json!(rope));
    config.insert(
        "qk_nope_head_dim".into(),
        json!(metadata.required_usize("attention.key_length_mla")? - rope),
    );
    config.insert(
        "v_head_dim".into(),
        json!(metadata.required_usize("attention.value_length_mla")?),
    );
    config.insert("mla_use_nope".into(), json!(true));
    config.insert("mla_use_output_gate".into(), json!(true));
    config.insert(
        "num_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_token".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "moe_intermediate_size".into(),
        json!(metadata.required_uniform_usize("expert_feed_forward_length")?),
    );
    config.insert(
        "num_shared_experts".into(),
        json!(metadata.optional_usize("expert_shared_count")?.unwrap_or(0)),
    );
    config.insert(
        "first_k_dense_replace".into(),
        json!(
            metadata
                .optional_usize("leading_dense_block_count")?
                .unwrap_or(0)
        ),
    );
    config.insert(
        "moe_renormalize".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(true)
        ),
    );
    config.insert(
        "routed_scaling_factor".into(),
        json!(
            metadata
                .optional_f64("expert_weights_scale")?
                .unwrap_or(1.0)
        ),
    );
    config.insert(
        "activation_situ_beta".into(),
        json!(
            metadata
                .optional_f64("activation.situ_beta")?
                .unwrap_or(4.0)
        ),
    );
    config.insert(
        "activation_situ_linear_beta".into(),
        json!(
            metadata
                .optional_f64("activation.situ_linear_beta")?
                .unwrap_or(25.0)
        ),
    );
    config.insert(
        "rda_decay_rank".into(),
        json!(
            metadata
                .optional_usize("ssm.time_step_rank")?
                .unwrap_or(128)
        ),
    );
    config.insert(
        "raon_mhc_streams".into(),
        json!(
            metadata
                .optional_usize("hyper_connection.count")?
                .unwrap_or(4)
        ),
    );
    config.insert(
        "raon_mhc_selector_eps".into(),
        json!(
            metadata
                .optional_f64("hyper_connection.epsilon")?
                .unwrap_or(1e-5)
        ),
    );
    config.insert(
        "raon_mhc_post_factor".into(),
        json!(
            metadata
                .optional_f64("hyper_connection.magnitude")?
                .unwrap_or(2.0)
        ),
    );
    let mut rda_cfg = JsonMap::new();
    rda_cfg.insert("num_heads".into(), json!(heads));
    rda_cfg.insert(
        "head_dim".into(),
        json!(metadata.required_usize("kda.head_dim")?),
    );
    rda_cfg.insert(
        "conv_kernel_size".into(),
        json!(metadata.required_usize("ssm.conv_kernel")?),
    );
    rda_cfg.insert("full_rank_gate".into(), json!(true));
    rda_cfg.insert(
        "gate_lower_bound".into(),
        match metadata.optional_f64("kda.gate_lower_bound")? {
            Some(bound) => json!(bound),
            None => JsonValue::Null,
        },
    );
    rda_cfg.insert("mla_layers".into(), json!(mla_layers));
    rda_cfg.insert("rda_layers".into(), json!(rda_layers));
    config.insert("rda_config".into(), JsonValue::Object(rda_cfg));
    config.insert("quantization_config".into(), JsonValue::Null);
    Ok(JsonValue::Object(config))
}

fn build_kimi_k3(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut obj = match build_kimi_linear(metadata)? {
        JsonValue::Object(map) => map,
        _ => unreachable!("build_kimi_linear always returns an object"),
    };
    obj.insert(
        "moe_renormalize".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(true)
        ),
    );
    let router_act = match metadata.expert_gating()? {
        Some(ExpertGating::Softmax) => "softmax",
        Some(ExpertGating::Sigmoid) | None => "sigmoid",
    };
    obj.insert("moe_router_activation_func".into(), json!(router_act));
    if let Some(latent) = metadata.optional_usize("expert_latent_length")?
        && latent > 0
    {
        obj.insert("routed_expert_hidden_size".into(), json!(latent));
    }
    obj.insert(
        "attn_res_block_size".into(),
        json!(metadata.optional_usize("attn_res.block_size")?.unwrap_or(0)),
    );
    obj.insert("hidden_act".into(), json!("situ"));
    obj.insert(
        "activation_situ_beta".into(),
        json!(
            metadata
                .optional_f64("activation.situ_beta")?
                .unwrap_or(4.0)
        ),
    );
    obj.insert(
        "activation_situ_linear_beta".into(),
        json!(
            metadata
                .optional_f64("activation.situ_linear_beta")?
                .unwrap_or(25.0)
        ),
    );
    if let Some(lb) = metadata.optional_f64("kda.gate_lower_bound")?
        && let Some(JsonValue::Object(lac)) = obj.get_mut("linear_attn_config")
    {
        lac.insert("gate_lower_bound".into(), json!(lb));
    }
    if let Some(index_topk) = metadata.optional_usize("attention.indexer.top_k")?
        && index_topk > 0
    {
        let num_hidden_layers = metadata.required_usize("block_count")?;
        let index_num_heads = metadata.required_usize("attention.indexer.head_count")?;
        let index_head_dim = metadata.required_usize("attention.indexer.key_length")?;
        let dsa_layers: Vec<usize> =
            match metadata.bool_array("attention.indexer.types", num_hidden_layers)? {
                Some(types) => types
                    .into_iter()
                    .enumerate()
                    .filter_map(|(il, is_dsa)| is_dsa.then_some(il + 1))
                    .collect(),
                None => obj
                    .get("linear_attn_config")
                    .and_then(|v| v.get("full_attn_layers"))
                    .and_then(JsonValue::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
                            .collect()
                    })
                    .unwrap_or_default(),
            };
        let mut dsa = serde_json::Map::new();
        dsa.insert("dsa_layers".into(), json!(dsa_layers));
        dsa.insert("index_num_heads".into(), json!(index_num_heads));
        dsa.insert("index_head_dim".into(), json!(index_head_dim));
        dsa.insert("index_topk".into(), json!(index_topk));
        if let Some(eps) = metadata.optional_f64("attention.layer_norm_epsilon")? {
            dsa.insert("index_norm_eps".into(), json!(eps));
        }
        obj.insert("dsa_config".into(), JsonValue::Object(dsa));
    }
    Ok(JsonValue::Object(obj))
}

fn build_metis16(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    // the file counts a layer again for each pass
    let slots = transformer_block_count(metadata)?;
    let passes = metadata.required_usize("metis.pass_count")?;
    let kv_heads = metadata
        .per_layer_usize("attention.head_count_kv", slots)?
        .unwrap_or_default();
    let hidden = metadata.required_usize("embedding_length")?;
    let inner = metadata.required_usize("ssm.inner_size")?;
    let mamba_heads = metadata.required_usize("ssm.time_step_rank")?;
    let consistent = passes > 0 && slots.is_multiple_of(passes) && kv_heads.len() == slots;
    if !consistent || hidden == 0 || mamba_heads == 0 {
        return Err(NormalConfigSynthesisError::new(format!(
            "Metis has {passes} passes over {slots} layers, {mamba_heads} Mamba heads and a width of {hidden}",
        )));
    }
    let layers = slots / passes;
    let attention: Vec<usize> = (0..layers).filter(|&layer| kv_heads[layer] > 0).collect();
    Ok(json!({
        "vocab_size": metadata.vocab_size()?,
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "attention_layer_indices": attention,
        "num_attention_heads": metadata.required_uniform_usize("attention.head_count")?,
        "num_key_value_heads": kv_heads.iter().max(),
        "head_dim": metadata.required_usize("attention.key_length")?,
        "attention_pass_lora_rank": metadata.required_usize("attention.pass_lora_rank")?,
        "mamba_d_state": metadata.required_usize("ssm.state_size")?,
        "mamba_d_conv": metadata.required_usize("ssm.conv_kernel")?,
        "mamba_expand": inner / hidden,
        "mamba_head_dim": inner / mamba_heads,
        "mamba_n_groups": metadata.required_usize("ssm.group_count")?,
        "mamba_norm_eps": metadata.optional_f64("ssm.norm_epsilon")?.unwrap_or(1e-5),
        "n_streams": metadata.required_usize("hyper_connection.count")?,
        "latent_dim": metadata.required_usize("moe_latent_size")?,
        "n_routed_experts": metadata.required_usize("expert_count")?,
        "num_experts_per_tok": metadata.required_usize("expert_used_count")?,
        "expert_intermediate_size": metadata.required_usize("expert_feed_forward_length")?,
        "shared_expert_intermediate_size":
            metadata.required_usize("expert_shared_feed_forward_length")?,
        "route_feature_dim": metadata.required_usize("metis.route_length")?,
        "memory_dim": metadata.required_usize("metis.memory_length")?,
        "num_passes": passes,
        "continuation_logit_limit": metadata.required_f64("metis.continuation_logit_limit")?,
        "rms_norm_eps": metadata.required_f64("attention.layer_norm_rms_epsilon")?,
        "max_position_embeddings": metadata.required_usize("context_length")?,
        "tie_word_embeddings": metadata.tie_word_embeddings(),
    }))
}

fn build_limite(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let layers = transformer_block_count(metadata)?;
    let slides = metadata
        .sliding_pattern(layers)?
        .ok_or_else(|| NormalConfigSynthesisError::new("Limite needs its layers' windows"))?;
    let global: Vec<usize> = (0..layers).filter(|&layer| !slides[layer]).collect();
    // the window counts the token itself, which the published one does not
    let window = metadata.required_usize("attention.sliding_window")?;
    let pairs = metadata.required_usize("rope.dimension_count")? / 2;
    if window == 0 || pairs < 2 {
        return Err(NormalConfigSynthesisError::new(
            "Limite needs a window and two rotated pairs or more",
        ));
    }
    let steps = (pairs - 1) as f64 / pairs as f64;
    let mut taps = serde_json::Map::new();
    let each = metadata.optional_usize("mudd.tap_count")?.unwrap_or(0);
    if let Some(GgufValue::Array(indices)) = metadata.value("mudd.tap_indices")
        && each > 0
    {
        for (layer, read) in indices.chunks(each).enumerate() {
            // -1 in a layer that reads no other
            let read: Option<Vec<usize>> = read
                .iter()
                .map(|tap| match tap {
                    GgufValue::I32(tap) => usize::try_from(*tap).ok(),
                    _ => None,
                })
                .collect();
            if let Some(read) = read {
                taps.insert(layer.to_string(), json!(read));
            }
        }
    }
    let key = metadata.key("final_logit_sigmoid_capping");
    let cap = metadata
        .optional_raw_f64_values(&key)?
        .filter(|cap| cap.len() == 3 && cap[0] != 0.0 && cap[2] != 0.0)
        .map(|cap| json!({ "a": cap[0], "b": cap[1], "c": cap[2] }));
    let head_dim = metadata.required_usize("attention.key_length")?;
    let heads = metadata.required_uniform_usize("attention.head_count")?;
    Ok(json!({
        "vocab_size": metadata.vocab_size()?,
        "hidden_size": metadata.required_usize("embedding_length")?,
        "intermediate_size": metadata.required_uniform_usize("feed_forward_length")?,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": metadata.required_uniform_usize("attention.head_count_kv")?,
        "head_dim": head_dim,
        "max_position_embeddings": metadata.required_usize("context_length")?,
        "attention_softmax_scale": metadata.required_f64("attention.scale")?,
        "global_layers": global,
        "sliding_window": window - 1,
        "rope_n_pairs": pairs,
        "rope_base_local": metadata.required_f64("rope.freq_base")?.powf(steps),
        "inverse_rope": false,
        "ve_dim": head_dim,
        "xsa": metadata.has_tensor_marker(".attn_xsa_alpha."),
        "xsa_normalize_eps": metadata.optional_f64("attention.xsa_epsilon")?.unwrap_or(0.0),
        "mudd_tap_idx": taps,
        "softcap_logits": cap,
        "tie_word_embeddings": metadata.tie_word_embeddings(),
    }))
}

fn build_quark(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let layers = transformer_block_count(metadata)?;
    let slides = metadata
        .sliding_pattern(layers)?
        .ok_or_else(|| NormalConfigSynthesisError::new("Quark needs its layers' windows"))?;
    // every so many layers one attends its whole context
    let every = slides.iter().position(|&slides| !slides).unwrap_or(layers) + 1;
    let kv_heads = metadata.required_usize_values("attention.head_count_kv")?;
    let of_layer = |layer: usize| {
        let heads = kv_heads.get(layer).or(kv_heads.first());
        heads.copied().unwrap_or_default()
    };
    let global = every - 1;
    let (local_heads, global_heads) = (of_layer(0), of_layer(global.min(layers - 1)));
    if every == 1 || every > layers {
        return Err(NormalConfigSynthesisError::new(
            "Quark needs both sliding and full-attention layers",
        ));
    }
    for (layer, &slides) in slides.iter().enumerate() {
        let is_global = (layer + 1).is_multiple_of(every);
        let heads = if is_global { global_heads } else { local_heads };
        if slides == is_global || of_layer(layer) != heads {
            return Err(NormalConfigSynthesisError::new(format!(
                "Quark's layer {layer} does not follow the pattern of the first {every}"
            )));
        }
    }
    Ok(json!({
        "vocab_size": metadata.vocab_size()?,
        "hidden_size": metadata.required_usize("embedding_length")?,
        "intermediate_size": metadata.required_uniform_usize("feed_forward_length")?,
        "num_hidden_layers": layers,
        "num_attention_heads": metadata.required_uniform_usize("attention.head_count")?,
        "num_key_value_heads": global_heads,
        "num_local_key_value_heads": local_heads,
        "head_dim": metadata.required_usize("attention.key_length")?,
        "global_every": every,
        "sliding_window": metadata.required_usize("attention.sliding_window")?,
        "conv_kernel_size": metadata.required_usize("shortconv.l_cache")?,
        "max_position_embeddings": metadata.required_usize("context_length")?,
        "rms_norm_eps": metadata.required_f64("attention.layer_norm_rms_epsilon")?,
        "rope_theta_global": metadata.required_f64("rope.freq_base")?,
        "rope_theta_local": metadata.required_f64("rope.freq_base_swa")?,
        "rope_attn_factor": metadata.optional_f64("rope.scaling.attn_factor")?,
        "tie_word_embeddings": metadata.tie_word_embeddings(),
    }))
}

fn build_zaya1(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let head_dim = fields.head_dim;
    let rot_dim = metadata
        .optional_usize("rope.dimension_count")?
        .unwrap_or(head_dim);
    let partial_rotary_factor = rot_dim as f64 / head_dim as f64;
    let rope_theta = metadata.optional_f64("rope.freq_base")?.unwrap_or(10_000.0);
    let cca_time0 = metadata.optional_usize("ssm.conv_kernel")?.unwrap_or(2);
    let router_hidden_size = metadata.required_usize("router_hidden_size")?;
    let num_experts = metadata.required_usize("expert_count")?;
    let num_experts_per_tok = metadata.optional_usize("expert_used_count")?.unwrap_or(1);
    let moe_intermediate_size = metadata
        .optional_usize("expert_feed_forward_length")?
        .unwrap_or(fields.intermediate_size);

    let mut config = fields.rms_json();
    for (k, v) in [
        ("head_dim", json!(head_dim)),
        ("rope_theta", json!(rope_theta)),
        ("partial_rotary_factor", json!(partial_rotary_factor)),
        ("cca_time0", json!(cca_time0)),
        ("router_hidden_size", json!(router_hidden_size)),
        ("num_local_experts", json!(num_experts)),
        ("num_experts_per_tok", json!(num_experts_per_tok)),
        ("moe_intermediate_size", json!(moe_intermediate_size)),
    ] {
        config.insert(k.to_string(), v);
    }
    Ok(JsonValue::Object(config))
}

fn build_ergo(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    let num_layers = fields.num_hidden_layers;
    let sliding_window = metadata.optional_usize("attention.sliding_window")?;
    let layer_types: Vec<&str> =
        match metadata.bool_array("attention.sliding_window_pattern", num_layers)? {
            Some(pattern) => pattern
                .into_iter()
                .map(|is_swa| {
                    if is_swa {
                        "sliding_attention"
                    } else {
                        "full_attention"
                    }
                })
                .collect(),
            None => (0..num_layers)
                .map(|i| {
                    if !(i + 1usize).is_multiple_of(4) {
                        "sliding_attention"
                    } else {
                        "full_attention"
                    }
                })
                .collect(),
        };
    let dense_inter = metadata.required_uniform_usize("feed_forward_length")?;
    let moe_inter = metadata.required_uniform_usize("expert_feed_forward_length")?;
    let shared_inter = metadata.required_usize("expert_shared_feed_forward_length")?;
    let num_dense = metadata
        .optional_usize("leading_dense_block_count")?
        .unwrap_or(0);
    let num_experts = metadata.required_usize("expert_count")?;
    let num_experts_per_tok = metadata.required_usize("expert_used_count")?;
    let routed_scaling = metadata
        .optional_f64("expert_weights_scale")?
        .unwrap_or(1.0);
    let norm_topk_prob = metadata
        .optional_bool("expert_weights_norm")?
        .unwrap_or(true);
    let head_dim = metadata
        .optional_usize("attention.key_length")?
        .unwrap_or(fields.hidden_size / fields.num_attention_heads);

    let mut config = serde_json::Map::new();
    config.insert("vocab_size".into(), json!(fields.vocab_size));
    config.insert("hidden_size".into(), json!(fields.hidden_size));
    config.insert("num_hidden_layers".into(), json!(num_layers));
    config.insert(
        "num_attention_heads".into(),
        json!(fields.num_attention_heads),
    );
    config.insert(
        "num_key_value_heads".into(),
        json!(fields.num_key_value_heads),
    );
    config.insert("head_dim".into(), json!(head_dim));
    config.insert("rms_norm_eps".into(), json!(fields.norm_epsilon));
    config.insert(
        "max_position_embeddings".into(),
        json!(fields.max_position_embeddings),
    );
    config.insert("rope_theta".into(), json!(fields.rope_theta));
    if let Some(w) = sliding_window {
        config.insert("sliding_window".into(), json!(w));
    }
    config.insert("layer_types".into(), json!(layer_types));
    config.insert("num_dense_blocks".into(), json!(num_dense));
    config.insert("first_dense_intermediate_size".into(), json!(dense_inter));
    config.insert("num_local_experts".into(), json!(num_experts));
    config.insert("num_experts_per_tok".into(), json!(num_experts_per_tok));
    config.insert("moe_intermediate_size".into(), json!(moe_inter));
    config.insert("shared_intermediate_size".into(), json!(shared_inter));
    config.insert("moe_routed_scaling_factor".into(), json!(routed_scaling));
    config.insert("norm_topk_prob".into(), json!(norm_topk_prob));
    config.insert(
        "tie_word_embeddings".into(),
        json!(fields.tie_word_embeddings),
    );
    Ok(JsonValue::Object(config))
}

fn build_olmoe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "OLMoE")?;
    let intermediate_size = match metadata.optional_usize("expert_feed_forward_length")? {
        Some(size) => size,
        None => metadata.required_uniform_usize("feed_forward_length")?,
    };
    let mut config = olmo_core(metadata, intermediate_size)?;
    config.insert(
        "num_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(false)
        ),
    );
    Ok(JsonValue::Object(config))
}

fn optional_glm_mrope_parameters(
    metadata: &MetadataView<'_>,
    family: &str,
    partial_rotary_factor: f64,
    rope_theta: f64,
) -> SynthesisResult<Option<JsonValue>> {
    let Some(mut mrope_section) = metadata.optional_usize_values("rope.dimension_sections")? else {
        return Ok(None);
    };
    while mrope_section.last() == Some(&0) {
        mrope_section.pop();
    }
    if mrope_section.is_empty() {
        return Ok(None);
    }
    if mrope_section.len() != 3 || mrope_section.contains(&0) {
        return Err(NormalConfigSynthesisError::new(format!(
            "GGUF metadata `{}` for {family} must contain three non-zero MRoPE sections",
            metadata.key("rope.dimension_sections")
        )));
    }
    Ok(Some(json!({
        "mrope_section": mrope_section,
        "partial_rotary_factor": partial_rotary_factor,
        "rope_theta": rope_theta,
        "rope_type": "default",
    })))
}

fn build_glm4(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "GLM4")?;
    let fields = StandardFields::read(metadata, None)?;
    let partial_rotary_factor = ratio_f64(
        metadata,
        "partial_rotary_factor",
        metadata.required_usize("rope.dimension_count")?,
        fields.head_dim,
    )?;
    let mut config = fields.rms_json();
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("partial_rotary_factor".into(), json!(partial_rotary_factor));
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    if let Some(params) =
        optional_glm_mrope_parameters(metadata, "GLM4", partial_rotary_factor, fields.rope_theta)?
    {
        config.insert("rope_parameters".into(), params);
    }
    if let Some(nextn) = metadata.optional_usize("nextn_predict_layers")? {
        config.insert("num_nextn_predict_layers".into(), json!(nextn));
    }
    Ok(JsonValue::Object(config))
}

fn build_glm4_moe_lite(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let q_lora_rank = metadata.required_usize("attention.q_lora_rank")?;
    let mut config = deepseek_core_json(metadata, true)?;
    config.remove("q_lora_rank");
    config.insert("q_lora_rank".into(), json!(q_lora_rank));
    config.insert(
        "num_key_value_heads".into(),
        json!(
            metadata
                .optional_usize("attention.head_count_kv")?
                .unwrap_or(1)
        ),
    );
    config.insert(
        "n_routed_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "n_shared_experts".into(),
        json!(metadata.required_usize("expert_shared_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    Ok(JsonValue::Object(config))
}

fn build_glm4_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let partial_rotary_factor = ratio_f64(
        metadata,
        "partial_rotary_factor",
        metadata.required_usize("rope.dimension_count")?,
        fields.head_dim,
    )?;
    let mut config = fields.rms_json();
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("partial_rotary_factor".into(), json!(partial_rotary_factor));
    config.insert(
        "use_qk_norm".into(),
        json!(metadata.has_tensor_marker(".attn_q_norm.")),
    );
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    insert_common_moe(metadata, &mut config)?;
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(true)
        ),
    );
    if let Some(params) = optional_glm_mrope_parameters(
        metadata,
        "GLM4 MoE",
        partial_rotary_factor,
        fields.rope_theta,
    )? {
        config.insert("rope_parameters".into(), params);
    } else {
        config.insert(
            "rope_scaling".into(),
            decoder_rope_scaling(metadata, "GLM4 MoE")?,
        );
    }
    if let Some(nextn) = metadata.optional_usize("nextn_predict_layers")? {
        config.insert("num_nextn_predict_layers".into(), json!(nextn));
    }
    Ok(JsonValue::Object(config))
}

fn build_dots1(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    require_full_rotary(metadata, fields.head_dim)?;
    let mut config = fields.rms_json();
    config.insert(
        "rope_scaling".into(),
        decoder_rope_scaling(metadata, "dots.llm1")?,
    );
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    insert_common_moe(metadata, &mut config)?;
    Ok(JsonValue::Object(config))
}

// llama.cpp's converter writes Qwen 1's full `intermediate_size` (the MLP is half of it) and no trained length
fn build_qwen1(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "Qwen")?;
    let fields = StandardFields::read(metadata, None)?;
    require_full_rotary(metadata, fields.head_dim)?;
    Ok(json!({
        "vocab_size": fields.vocab_size,
        "hidden_size": fields.hidden_size,
        "intermediate_size": fields.intermediate_size,
        "num_hidden_layers": fields.num_hidden_layers,
        "num_attention_heads": fields.num_attention_heads,
        "kv_channels": fields.head_dim,
        "layer_norm_epsilon": fields.norm_epsilon,
        "rotary_emb_base": fields.rope_theta,
        "seq_length": fields.max_position_embeddings,
        "tie_word_embeddings": fields.tie_word_embeddings,
        "quantization_config": null,
    }))
}

// llama.cpp's defaults where the expert sizes are missing; its graph never renormalizes the top-k weights
fn build_qwen2_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let num_experts_per_tok = metadata.required_usize("expert_used_count")?;
    let mut config = fields.rms_json();
    config.insert(
        "rope_scaling".into(),
        decoder_rope_scaling(metadata, "Qwen2-MoE")?,
    );
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("use_sliding_window".into(), json!(false));
    config.insert(
        "qkv_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    config.insert(
        "moe_intermediate_size".into(),
        json!(
            metadata
                .optional_usize("expert_feed_forward_length")?
                .unwrap_or(fields.intermediate_size / num_experts_per_tok)
        ),
    );
    config.insert(
        "shared_expert_intermediate_size".into(),
        json!(
            metadata
                .optional_usize("expert_shared_feed_forward_length")?
                .unwrap_or(fields.intermediate_size)
        ),
    );
    config.insert(
        "num_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert("num_experts_per_tok".into(), json!(num_experts_per_tok));
    config.insert("norm_topk_prob".into(), json!(false));
    config.insert(
        "mlp_only_layers".into(),
        json!(dense_layer_indices(metadata, fields.num_hidden_layers)),
    );
    Ok(JsonValue::Object(config))
}

fn build_qwen3_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let (use_sliding_window, max_window_layers) = qwen3_sliding_policy(metadata, &fields)?;
    let mut config = fields.rms_json();
    config.insert(
        "rope_scaling".into(),
        decoder_rope_scaling(metadata, "Qwen3 MoE")?,
    );
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("use_sliding_window".into(), json!(use_sliding_window));
    config.insert("max_window_layers".into(), json!(max_window_layers));
    config.insert(
        "moe_intermediate_size".into(),
        json!(metadata.required_usize("expert_feed_forward_length")?),
    );
    config.insert(
        "num_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(true)
        ),
    );
    config.insert("decoder_sparse_step".into(), json!(1));
    config.insert(
        "mlp_only_layers".into(),
        json!(dense_layer_indices(metadata, fields.num_hidden_layers)),
    );
    Ok(JsonValue::Object(config))
}

fn build_smollm3(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, Some(DEFAULT_ROPE_THETA))?;
    require_full_rotary(metadata, fields.head_dim)?;
    let mut config = fields.rms_json();
    config.remove("sliding_window");
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("rope_scaling".into(), smollm3_rope_scaling(metadata)?);
    config.insert("no_rope_layers".into(), JsonValue::Null);
    config.insert(
        "no_rope_layer_interval".into(),
        json!(SMOLLM3_NO_ROPE_INTERVAL),
    );
    Ok(JsonValue::Object(config))
}

fn build_granite(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "Granite")?;
    let hidden_size = metadata.required_uniform_usize("embedding_length")?;
    let num_hidden_layers = transformer_block_count(metadata)?;
    let num_attention_heads = metadata.required_uniform_usize("attention.head_count")?;
    let kv_heads = metadata
        .per_layer_usize("attention.head_count_kv", num_hidden_layers)?
        .ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "Standalone Granite config requires `{}`",
                metadata.key("attention.head_count_kv")
            ))
        })?;
    let num_key_value_heads =
        uniform_nonzero_values(metadata, "attention.head_count_kv", &kv_heads)?;
    let sliding = metadata.sliding_pattern(num_hidden_layers)?;
    let layer_types =
        granite_layer_types(metadata, &kv_heads, sliding.as_deref(), num_hidden_layers);
    let is_hybrid = layer_types.contains(&"mamba");
    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert("hidden_size".into(), json!(hidden_size));
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_uniform_usize("feed_forward_length")?),
    );
    config.insert(
        "shared_intermediate_size".into(),
        json!(metadata.optional_usize("expert_shared_feed_forward_length")?),
    );
    config.insert("num_hidden_layers".into(), json!(num_hidden_layers));
    config.insert("num_attention_heads".into(), json!(num_attention_heads));
    config.insert("num_key_value_heads".into(), json!(num_key_value_heads));
    config.insert("rms_norm_eps".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "rope_theta".into(),
        json!(metadata.rope_theta(Some(DEFAULT_ROPE_THETA))?),
    );
    config.insert(
        "max_position_embeddings".into(),
        json!(metadata.required_usize("context_length")?),
    );
    config.insert("rope_scaling".into(), JsonValue::Null);
    config.insert("quantization_config".into(), JsonValue::Null);
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert("layer_types".into(), json!(layer_types));
    if sliding.is_some() {
        config.insert(
            "sliding_window".into(),
            json!(metadata.required_usize("attention.sliding_window")?),
        );
    }
    if let Some(rope_pattern) = metadata.bool_array("attention.rope_pattern", num_hidden_layers)? {
        config.insert(
            "no_rope_layers".into(),
            json!(
                rope_pattern
                    .iter()
                    .map(|&rope| u8::from(rope))
                    .collect::<Vec<_>>()
            ),
        );
    }
    config.insert(
        "attention_multiplier".into(),
        json!(metadata.optional_f64("attention.scale")?.unwrap_or(1.0)),
    );
    config.insert(
        "embedding_multiplier".into(),
        json!(metadata.optional_f64("embedding_scale")?.unwrap_or(1.0)),
    );
    config.insert(
        "residual_multiplier".into(),
        json!(metadata.optional_f64("residual_scale")?.unwrap_or(1.0)),
    );
    config.insert(
        "logits_scaling".into(),
        json!(metadata.optional_f64("logit_scale")?.unwrap_or(1.0)),
    );
    config.insert(
        "num_local_experts".into(),
        json!(metadata.optional_usize("expert_count")?.unwrap_or(0)),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.optional_usize("expert_used_count")?.unwrap_or(1)),
    );
    let use_rope = metadata
        .optional_bool("rope.scaling.finetuned")?
        .unwrap_or(!is_hybrid);
    config.insert(
        "position_embedding_type".into(),
        json!(if use_rope { "rope" } else { "nope" }),
    );

    if is_hybrid {
        let inner_size = metadata.required_usize("ssm.inner_size")?;
        let mamba_n_heads = metadata.required_usize("ssm.time_step_rank")?;
        config.insert(
            "mamba_n_groups".into(),
            json!(metadata.required_usize("ssm.group_count")?),
        );
        config.insert(
            "mamba_d_state".into(),
            json!(metadata.required_usize("ssm.state_size")?),
        );
        config.insert(
            "mamba_d_conv".into(),
            json!(metadata.required_usize("ssm.conv_kernel")?),
        );
        config.insert("mamba_n_heads".into(), json!(mamba_n_heads));
        config.insert(
            "mamba_d_head".into(),
            json!(exact_div(
                metadata,
                "mamba_d_head",
                inner_size,
                mamba_n_heads
            )?),
        );
        config.insert(
            "mamba_expand".into(),
            json!(exact_div(
                metadata,
                "mamba_expand",
                inner_size,
                hidden_size
            )?),
        );
        config.insert(
            "mamba_conv_bias".into(),
            json!(metadata.has_tensor_marker(".ssm_conv1d.bias")),
        );
        config.insert(
            "mamba_proj_bias".into(),
            json!(
                metadata.has_tensor_marker(".ssm_in.bias")
                    || metadata.has_tensor_marker(".ssm_out.bias")
            ),
        );
    } else {
        config.insert("mamba_n_heads".into(), JsonValue::Null);
        config.insert("mamba_d_head".into(), JsonValue::Null);
    }

    Ok(JsonValue::Object(config))
}

fn build_gpt_oss(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let sliding_window = fields.sliding_window.ok_or_else(|| {
        NormalConfigSynthesisError::new(format!(
            "Standalone GPT-OSS config requires `{}`",
            metadata.key("attention.sliding_window")
        ))
    })?;
    let mut config = fields.rms_json();
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_usize("expert_feed_forward_length")?),
    );
    config.insert("sliding_window".into(), json!(sliding_window));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert(
        "num_local_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "layer_types".into(),
        json!(gpt_oss_layer_types(metadata, fields.num_hidden_layers)?),
    );
    config.insert("alpha".into(), json!(GPT_OSS_ALPHA));
    config.insert("swiglu_limit".into(), json!(GPT_OSS_SWIGLU_LIMIT));
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    config.insert("rope_scaling".into(), gpt_oss_rope_scaling(metadata)?);
    Ok(JsonValue::Object(config))
}

fn build_hunyuan_dense(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let fields = StandardFields::read(metadata, None)?;
    let mut config = fields.rms_json();
    config.remove("sliding_window");
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("rope_scaling".into(), JsonValue::Null);
    config.insert("use_cla".into(), json!(false));
    config.insert("cla_share_factor".into(), JsonValue::Null);
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    config.insert(
        "mlp_bias".into(),
        json!(metadata.has_tensor_marker(".ffn_gate.bias")),
    );
    config.insert("pretraining_tp".into(), json!(1));
    config.insert("add_classification_head".into(), json!(false));
    Ok(JsonValue::Object(config))
}

fn build_hunyuan_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let leading_dense = metadata
        .optional_usize("leading_dense_block_count")?
        .unwrap_or(0);
    let fields = StandardFields::read(metadata, None)?;
    let gating = metadata.expert_gating()?.unwrap_or(ExpertGating::Softmax);
    let has_shared_expert = metadata.has_tensor_marker(".ffn_gate_shexp.");
    let mut config = fields.rms_json();
    config.remove("sliding_window");
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert("rope_scaling".into(), JsonValue::Null);
    config.insert(
        "num_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_shared_expert".into(),
        json!(metadata.required_usize("expert_shared_count")?),
    );
    config.insert(
        "moe_topk".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "moe_intermediate_size".into(),
        json!(metadata.required_usize("expert_feed_forward_length")?),
    );
    config.insert("use_mixed_mlp_moe".into(), json!(has_shared_expert));
    config.insert("moe_layer_num_skipped".into(), json!(leading_dense));
    config.insert("moe_drop_tokens".into(), json!(false));
    config.insert("moe_random_routing_dropped_token".into(), json!(false));
    config.insert(
        "routed_scaling_factor".into(),
        json!(
            metadata
                .optional_f64("expert_weights_scale")?
                .unwrap_or(1.0)
        ),
    );
    config.insert(
        "moe_router_enable_expert_bias".into(),
        json!(metadata.has_tensor_marker(".exp_probs_b")),
    );
    config.insert(
        "moe_router_use_sigmoid".into(),
        json!(gating == ExpertGating::Sigmoid),
    );
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(true)
        ),
    );
    config.insert("use_cla".into(), json!(false));
    config.insert("cla_share_factor".into(), JsonValue::Null);
    config.insert(
        "use_qk_norm".into(),
        json!(metadata.has_tensor_marker(".attn_q_norm.")),
    );
    config.insert(
        "attention_bias".into(),
        json!(metadata.has_tensor_marker(".attn_q.bias")),
    );
    config.insert(
        "mlp_bias".into(),
        json!(metadata.has_tensor_marker(".ffn_gate.bias")),
    );
    config.insert("pretraining_tp".into(), json!(1));
    config.insert("add_classification_head".into(), json!(false));
    Ok(JsonValue::Object(config))
}

fn build_qwen3_next(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "Qwen3Next")?;
    let intermediate_size = match metadata.optional_usize("feed_forward_length")? {
        Some(intermediate_size) => intermediate_size,
        None => metadata.required_usize("expert_shared_feed_forward_length")?,
    };
    let fields = StandardFields::read_with_intermediate_size(metadata, None, intermediate_size)?;
    let key_head_dim = metadata.required_usize("ssm.state_size")?;
    let key_head_count = metadata.required_usize("ssm.group_count")?;
    let value_head_count = metadata.required_usize("ssm.time_step_rank")?;
    let value_head_dim = exact_div(
        metadata,
        "linear_value_head_dim",
        metadata.required_usize("ssm.inner_size")?,
        value_head_count,
    )?;
    let mut config = fields.rms_json();
    config.remove("sliding_window");
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    config.insert(
        "partial_rotary_factor".into(),
        json!(ratio_f64(
            metadata,
            "partial_rotary_factor",
            metadata.required_usize("rope.dimension_count")?,
            fields.head_dim
        )?),
    );
    config.insert(
        "linear_conv_kernel_dim".into(),
        json!(metadata.required_usize("ssm.conv_kernel")?),
    );
    config.insert("linear_key_head_dim".into(), json!(key_head_dim));
    config.insert("linear_value_head_dim".into(), json!(value_head_dim));
    config.insert("linear_num_key_heads".into(), json!(key_head_count));
    config.insert("linear_num_value_heads".into(), json!(value_head_count));
    config.insert("decoder_sparse_step".into(), json!(1));
    config.insert(
        "moe_intermediate_size".into(),
        json!(metadata.required_usize("expert_feed_forward_length")?),
    );
    config.insert(
        "shared_expert_intermediate_size".into(),
        json!(metadata.required_usize("expert_shared_feed_forward_length")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "num_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(true)
        ),
    );
    config.insert(
        "mlp_only_layers".into(),
        json!(dense_layer_indices(metadata, fields.num_hidden_layers)),
    );
    config.insert(
        "full_attention_interval".into(),
        json!(metadata.required_usize("full_attention_interval")?),
    );
    Ok(JsonValue::Object(config))
}

fn build_qwen35(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "Qwen3.5")?;
    let fields = StandardFields::read(metadata, None)?;
    Ok(JsonValue::Object(qwen35_text_config(metadata, fields)?))
}

fn build_qwen35_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "Qwen3.5 MoE")?;
    // MoE checkpoints have no dense feed-forward length; the shared expert's stands in, as for Qwen3Next
    let intermediate_size = match metadata.optional_usize("feed_forward_length")? {
        Some(intermediate_size) => intermediate_size,
        None => metadata.required_usize("expert_shared_feed_forward_length")?,
    };
    let fields = StandardFields::read_with_intermediate_size(metadata, None, intermediate_size)?;
    let num_hidden_layers = fields.num_hidden_layers;
    let mut config = qwen35_text_config(metadata, fields)?;
    config.insert(
        "moe_intermediate_size".into(),
        json!(metadata.required_usize("expert_feed_forward_length")?),
    );
    config.insert(
        "shared_expert_intermediate_size".into(),
        json!(metadata.required_usize("expert_shared_feed_forward_length")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "num_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(true)
        ),
    );
    config.insert(
        "mlp_only_layers".into(),
        json!(dense_layer_indices(metadata, num_hidden_layers)),
    );
    Ok(JsonValue::Object(config))
}

fn build_clover_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "Clover MoE")?;
    let moe_intermediate_size = metadata.required_usize("expert_feed_forward_length")?;
    let num_shared_experts = metadata.required_usize("expert_shared_count")?;
    let shared_expert_intermediate_size = if num_shared_experts > 0 {
        metadata.required_usize("expert_shared_feed_forward_length")?
    } else {
        0
    };
    let intermediate_size = match metadata.optional_usize("feed_forward_length")? {
        Some(intermediate_size) => intermediate_size,
        None if shared_expert_intermediate_size > 0 => shared_expert_intermediate_size,
        None => moe_intermediate_size,
    };
    let fields = StandardFields::read_with_intermediate_size(metadata, None, intermediate_size)?;
    let mut config = qwen35_text_config_inner(metadata, fields, false)?;
    config.insert("moe_intermediate_size".into(), json!(moe_intermediate_size));
    config.insert(
        "shared_expert_intermediate_size".into(),
        json!(shared_expert_intermediate_size),
    );
    config.insert("num_shared_experts".into(), json!(num_shared_experts));
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "num_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(true)
        ),
    );
    config.insert("mlp_only_layers".into(), json!([]));
    Ok(JsonValue::Object(config))
}

fn qwen35_text_config(
    metadata: &MetadataView<'_>,
    fields: StandardFields,
) -> SynthesisResult<serde_json::Map<String, JsonValue>> {
    qwen35_text_config_inner(metadata, fields, true)
}

fn qwen35_text_config_inner(
    metadata: &MetadataView<'_>,
    fields: StandardFields,
    require_mrope_sections: bool,
) -> SynthesisResult<serde_json::Map<String, JsonValue>> {
    let rotary_dim = metadata.required_usize("rope.dimension_count")?;
    let partial_rotary_factor = ratio_f64(
        metadata,
        "partial_rotary_factor",
        rotary_dim,
        fields.head_dim,
    )?;
    if rotary_dim == 0 || rotary_dim > fields.head_dim || !rotary_dim.is_multiple_of(2) {
        return Err(NormalConfigSynthesisError::new(format!(
            "GGUF metadata `{}` must be positive, even, and no larger than head dimension {}",
            metadata.key("rope.dimension_count"),
            fields.head_dim
        )));
    }
    if !fields.rope_theta.is_finite() || fields.rope_theta <= 0.0 {
        return Err(NormalConfigSynthesisError::new(format!(
            "GGUF metadata `{}` must be finite and positive",
            metadata.key("rope.freq_base")
        )));
    }
    if let Some(value_head_dim) = metadata.optional_usize("attention.value_length")?
        && value_head_dim != fields.head_dim
    {
        return Err(NormalConfigSynthesisError::new(format!(
            "Qwen3.5 attention key length {} differs from value length {value_head_dim}",
            fields.head_dim
        )));
    }
    let mrope_section = if require_mrope_sections {
        Some(metadata.required_usize_values("rope.dimension_sections")?)
    } else {
        metadata.optional_usize_values("rope.dimension_sections")?
    };
    let mrope_section = if let Some(mut mrope_section) = mrope_section {
        while mrope_section.last() == Some(&0) {
            mrope_section.pop();
        }
        if mrope_section.len() != 3 || mrope_section.contains(&0) {
            return Err(NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{}` must contain three non-zero MRoPE sections",
                metadata.key("rope.dimension_sections")
            )));
        }
        let section_width = mrope_section.iter().try_fold(0usize, |sum, width| {
            sum.checked_add(*width).ok_or_else(|| {
                NormalConfigSynthesisError::new("Qwen3.5 MRoPE section width overflow")
            })
        })?;
        let represented_rotary_dim = section_width.checked_mul(2).ok_or_else(|| {
            NormalConfigSynthesisError::new("Qwen3.5 MRoPE rotary dimension overflow")
        })?;
        if represented_rotary_dim != rotary_dim {
            return Err(NormalConfigSynthesisError::new(format!(
                "GGUF metadata `{}` spans {} rotary dimensions, expected {rotary_dim}",
                metadata.key("rope.dimension_sections"),
                represented_rotary_dim
            )));
        }
        Some(mrope_section)
    } else {
        None
    };
    let value_head_count = metadata.required_usize("ssm.time_step_rank")?;
    let key_head_count = metadata.required_usize("ssm.group_count")?;
    if key_head_count == 0
        || value_head_count == 0
        || !value_head_count.is_multiple_of(key_head_count)
    {
        return Err(NormalConfigSynthesisError::new(format!(
            "Qwen3.5 has incompatible GDN head counts: {key_head_count} key and {value_head_count} value"
        )));
    }
    let value_head_dim = exact_div(
        metadata,
        "linear_value_head_dim",
        metadata.required_usize("ssm.inner_size")?,
        value_head_count,
    )?;
    let mut config = fields.rms_json();
    config.remove("rope_theta");
    config.remove("sliding_window");
    config.insert("hidden_act".into(), json!("silu"));
    config.insert("head_dim".into(), json!(fields.head_dim));
    let mut rope_params = serde_json::Map::new();
    rope_params.insert("rope_theta".into(), json!(fields.rope_theta));
    if let Some(mrope_section) = mrope_section {
        rope_params.insert("mrope_section".into(), json!(mrope_section));
    }
    rope_params.insert("partial_rotary_factor".into(), json!(partial_rotary_factor));
    config.insert("rope_parameters".into(), JsonValue::Object(rope_params));
    // an entry a block, the MTP layers' last
    let blocks = metadata.required_usize("block_count")?;
    let recurrent_layers = metadata.bool_array("attention.recurrent_layers", blocks)?;
    if let Some(recurrent) = recurrent_layers {
        let layer_types: Vec<&str> = recurrent
            .into_iter()
            .take(fields.num_hidden_layers)
            .map(|is_recr| {
                if is_recr {
                    "linear_attention"
                } else {
                    "full_attention"
                }
            })
            .collect();
        config.insert("layer_types".into(), json!(layer_types));
        let full_attention_interval = metadata
            .optional_usize("full_attention_interval")?
            .filter(|&v| v > 0 && v <= fields.num_hidden_layers)
            .unwrap_or(1);
        config.insert(
            "full_attention_interval".into(),
            json!(full_attention_interval),
        );
    } else {
        let full_attention_interval = metadata.required_usize("full_attention_interval")?;
        if full_attention_interval == 0 || full_attention_interval > fields.num_hidden_layers {
            return Err(NormalConfigSynthesisError::new(format!(
                "Qwen3.5 full attention interval {full_attention_interval} is invalid for {} layers",
                fields.num_hidden_layers
            )));
        }
        config.insert(
            "full_attention_interval".into(),
            json!(full_attention_interval),
        );
    }
    config.insert(
        "linear_conv_kernel_dim".into(),
        json!(metadata.required_usize("ssm.conv_kernel")?),
    );
    config.insert(
        "linear_key_head_dim".into(),
        json!(metadata.required_usize("ssm.state_size")?),
    );
    config.insert("linear_value_head_dim".into(), json!(value_head_dim));
    config.insert("linear_num_key_heads".into(), json!(key_head_count));
    config.insert("linear_num_value_heads".into(), json!(value_head_count));
    // the built-in MTP head is the `nextn` blocks after the main stack
    config.insert(
        "mtp_num_hidden_layers".into(),
        json!(
            metadata
                .optional_usize("nextn_predict_layers")?
                .unwrap_or(0)
        ),
    );
    config.insert(GDN_V_HEAD_LAYOUT_CONFIG_KEY.into(), json!("tiled"));
    // decision checkpoints whose full-attention layers see the whole prompt
    if metadata.optional_bool("attention.causal")? == Some(false) {
        config.insert("is_causal".into(), json!(false));
    }
    // a decision head (kev's `cls.output`) projects the normed hidden states in place of the LM head
    if let Some(size) = metadata.optional_usize("embedding_length_out")? {
        config.insert("decision_head_size".into(), json!(size));
    }
    Ok(config)
}

// Qwen3.8-Flash-Next: the Qwen3.5 MoE fields, plus hyper-connections, PLE with its hash constants, the QSA indexer and
// a sigmoid GDN output gate (which llama.cpp implies by the architecture)
fn build_qwen4exp(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let JsonValue::Object(mut config) = build_qwen35_moe(metadata)? else {
        unreachable!("the Qwen3.5 MoE builder returns an object");
    };
    config.insert(
        "hc_count".into(),
        json!(metadata.required_usize("hyper_connection.count")?),
    );
    config.insert(
        "hc_lowrank".into(),
        json!(metadata.required_usize("hyper_connection.low_rank")?),
    );
    config.insert("output_gate_type".into(), json!("sigmoid"));
    if let Some(layers) = metadata.optional_usize_values("ple.layers")? {
        let ngram_size = metadata.required_usize("ple.ngram_size")?;
        let heads_per_ngram = metadata.required_usize("ple.heads_per_ngram")?;
        let head_dim = metadata.required_usize("embedding_length_per_layer_input")?;
        config.insert(
            "ple_layer_ids".into(),
            json!(layers.iter().map(|layer| layer + 1).collect::<Vec<_>>()),
        );
        config.insert(
            "ple_embed_dim".into(),
            json!((ngram_size - 1) * heads_per_ngram * head_dim),
        );
        config.insert("ngram_size".into(), json!(ngram_size));
        config.insert("heads_per_ngram".into(), json!(heads_per_ngram));
        config.insert(
            "ple_conv_kernel_size".into(),
            json!(metadata.required_usize("ple.conv_kernel")?),
        );
        config.insert(
            "eos_token_id".into(),
            json!(metadata.required_usize("ple.eos_token_id")?),
        );
        config.insert(
            "_inference_ple_hash".into(),
            json!({
                "layer_multipliers": metadata.required_usize_values("ple.layer_multipliers")?,
                "head_offsets": metadata.required_usize_values("ple.head_offsets")?,
                "head_vocab_sizes": metadata.required_usize_values("ple.head_vocab_sizes")?,
            }),
        );
    }
    if let Some(heads) = metadata.optional_usize("attention.indexer.head_count")? {
        let layers = config["num_hidden_layers"]
            .as_u64()
            .expect("the Qwen3.5 MoE builder sets num_hidden_layers") as usize;
        let mut ratios = metadata.required_usize_values("attention.compress_ratios")?;
        // Qwen4's converter also lists the MTP blocks after the main stack
        ratios.truncate(layers);
        let ratio = ratios
            .iter()
            .copied()
            .find(|ratio| *ratio > 0)
            .ok_or_else(|| {
                NormalConfigSynthesisError::new(
                    "Qwen3.8-Flash-Next names no compressed attention layer",
                )
            })?;
        if ratios.iter().any(|r| *r != 0 && *r != ratio) {
            return Err(NormalConfigSynthesisError::new(
                "Qwen3.8-Flash-Next's QSA layers must share one compress ratio",
            ));
        }
        // the QSA layers are the full-attention ones, whatever the interval says
        config.insert(
            "layer_types".into(),
            json!(
                ratios
                    .iter()
                    .map(|r| if *r > 0 {
                        "full_attention"
                    } else {
                        "linear_attention"
                    })
                    .collect::<Vec<_>>()
            ),
        );
        config.insert("indexer_n_heads".into(), json!(heads));
        config.insert("indexer_kv_heads".into(), json!(1));
        config.insert(
            "indexer_head_dim".into(),
            json!(metadata.required_usize("attention.indexer.key_length")?),
        );
        config.insert(
            "indexer_budget".into(),
            json!(metadata.required_usize("attention.indexer.top_k")?),
        );
        config.insert("indexer_compress_ratio".into(), json!(ratio));
    }
    Ok(JsonValue::Object(config))
}

fn build_lfm2(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    build_lfm(metadata, false)
}

fn build_lfm3(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let mut config = lfm_config(metadata, false)?;
    let window = metadata.required_usize("attention.sliding_window")?;
    let layer_count = transformer_block_count(metadata)?;
    let sliding = metadata
        .bool_array("attention.sliding_window_pattern", layer_count)?
        .ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "Standalone LFM3 config requires `{}`",
                metadata.key("attention.sliding_window_pattern")
            ))
        })?;
    if let Some(layer_types) = config
        .get_mut("layer_types")
        .and_then(JsonValue::as_array_mut)
    {
        for (layer_type, sliding) in layer_types.iter_mut().zip(sliding) {
            if sliding && *layer_type == "full_attention" {
                *layer_type = json!("sliding_attention");
            }
        }
    }
    // `rope_freqs` keeps the unrotated part of the full-attention heads
    let rope = |theta: f64| json!({ "rope_theta": theta, "rope_type": "default" });
    let lfm3 = json!({
        "model_type": "lfm3",
        "architectures": ["Lfm3ForCausalLM"],
        "head_dim": metadata.required_usize("rope.dimension_count")?,
        "sliding_window": window,
        "use_sandwich_norm": metadata.has_tensor_marker(".post_attention_norm."),
        "rope_parameters": {
            "full_attention": rope(metadata.rope_theta(None)?),
            "sliding_attention": rope(metadata.required_f64("rope.freq_base_swa")?),
        },
    });
    if let JsonValue::Object(lfm3) = lfm3 {
        config.extend(lfm3);
    }
    // decision checkpoints whose full-attention layers see the whole prompt
    if metadata.optional_bool("attention.causal")? == Some(false) {
        config.insert("is_causal".into(), json!(false));
    }
    Ok(JsonValue::Object(config))
}

fn build_lfm2_moe(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    build_lfm(metadata, true)
}

fn build_lfm(metadata: &MetadataView<'_>, is_moe: bool) -> SynthesisResult<JsonValue> {
    reject_unsupported_rope_scaling(metadata, "LFM2")?;
    lfm_config(metadata, is_moe).map(JsonValue::Object)
}

fn lfm_config(
    metadata: &MetadataView<'_>,
    is_moe: bool,
) -> SynthesisResult<JsonMap<String, JsonValue>> {
    let hidden_size = metadata.required_uniform_usize("embedding_length")?;
    let num_hidden_layers = transformer_block_count(metadata)?;
    let num_attention_heads = metadata.required_uniform_usize("attention.head_count")?;
    let kv_heads = metadata
        .per_layer_usize("attention.head_count_kv", num_hidden_layers)?
        .ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "Standalone LFM2 config requires `{}`",
                metadata.key("attention.head_count_kv")
            ))
        })?;
    let num_key_value_heads =
        uniform_nonzero_values(metadata, "attention.head_count_kv", &kv_heads)?;
    let layer_types = lfm_layer_types(metadata, &kv_heads, num_hidden_layers);
    let feed_forward = metadata.required_uniform_usize("feed_forward_length")?;
    let mut config = JsonMap::new();
    config.insert(
        "model_type".into(),
        json!(if is_moe { "lfm2_moe" } else { "lfm2" }),
    );
    config.insert(
        "architectures".into(),
        json!(if is_moe {
            vec!["Lfm2MoeForCausalLM"]
        } else {
            vec!["Lfm2ForCausalLM"]
        }),
    );
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert("hidden_size".into(), json!(hidden_size));
    config.insert("intermediate_size".into(), json!(feed_forward));
    config.insert("block_ff_dim".into(), json!(feed_forward));
    config.insert("num_hidden_layers".into(), json!(num_hidden_layers));
    config.insert("num_attention_heads".into(), json!(num_attention_heads));
    config.insert("num_key_value_heads".into(), json!(num_key_value_heads));
    config.insert(
        "max_position_embeddings".into(),
        json!(metadata.required_usize("context_length")?),
    );
    config.insert("norm_eps".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "rope_parameters".into(),
        json!({
            "rope_theta": metadata.rope_theta(None)?,
            "rope_type": "default",
        }),
    );
    config.insert(
        "conv_bias".into(),
        json!(metadata.has_tensor_marker(".shortconv.conv.bias")),
    );
    config.insert(
        "conv_L_cache".into(),
        json!(metadata.required_usize("shortconv.l_cache")?),
    );
    config.insert("block_auto_adjust_ff_dim".into(), json!(false));
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert("tie_embedding".into(), JsonValue::Null);
    config.insert("layer_types".into(), json!(layer_types));
    config.insert("quantization_config".into(), JsonValue::Null);

    if is_moe {
        let gating = metadata.expert_gating()?.unwrap_or(ExpertGating::Sigmoid);
        if gating != ExpertGating::Sigmoid {
            return Err(NormalConfigSynthesisError::new(format!(
                "Native LFM2 MoE expects sigmoid routing, but `{}` is not sigmoid",
                metadata.key("expert_gating_func")
            )));
        }
        config.insert(
            "moe_intermediate_size".into(),
            json!(metadata.required_usize("expert_feed_forward_length")?),
        );
        config.insert(
            "num_dense_layers".into(),
            json!(
                metadata
                    .optional_usize("leading_dense_block_count")?
                    .unwrap_or(0)
            ),
        );
        config.insert(
            "num_experts".into(),
            json!(metadata.required_usize("expert_count")?),
        );
        config.insert(
            "num_experts_per_tok".into(),
            json!(metadata.required_usize("expert_used_count")?),
        );
        config.insert(
            "use_expert_bias".into(),
            json!(metadata.has_tensor_marker(".exp_probs_b")),
        );
        config.insert(
            "norm_topk_prob".into(),
            json!(
                metadata
                    .optional_bool("expert_weights_norm")?
                    .unwrap_or(true)
            ),
        );
        config.insert(
            "routed_scaling_factor".into(),
            json!(
                metadata
                    .optional_f64("expert_weights_scale")?
                    .unwrap_or(1.0)
            ),
        );
    } else {
        config.insert("moe_intermediate_size".into(), json!(0));
        config.insert("num_dense_layers".into(), json!(num_hidden_layers));
        config.insert("num_experts".into(), json!(0));
        config.insert("num_experts_per_tok".into(), json!(0));
        config.insert("use_expert_bias".into(), json!(false));
        config.insert("norm_topk_prob".into(), json!(false));
        config.insert("routed_scaling_factor".into(), json!(1.0));
    }

    Ok(config)
}

// llama.cpp's `inkling2_loop`: a loop over the core (fixed, or varloop's any count), attention heads alike on every layer
fn build_inkling2_loop(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    let num_hidden_layers = transformer_block_count(metadata)?;
    let local_layer_ids = metadata
        .sliding_pattern(num_hidden_layers)?
        .ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "Inkling 2 requires `{}`",
                metadata.key("attention.sliding_window_pattern")
            ))
        })?
        .into_iter()
        .enumerate()
        .filter_map(|(layer, sliding)| sliding.then_some(layer))
        .collect::<Vec<_>>();
    let usize_key = |key: &str| metadata.required_usize(key);
    let f64_key = |key: &str| metadata.required_f64(key);
    Ok(json!({
        "model_type": "inkling2_loop_text",
        "architectures": ["Inkling2LoopForCausalLM"],
        "vocab_size": metadata.vocab_size()?,
        "unpadded_vocab_size": usize_key("vocab_size_unpadded")?,
        "hidden_size": metadata.required_uniform_usize("embedding_length")?,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": metadata.required_uniform_usize("attention.head_count")?,
        "num_key_value_heads": metadata.required_uniform_usize("attention.head_count_kv")?,
        "head_dim": usize_key("attention.key_length")?,
        "d_rel": usize_key("attention.relative_length")?,
        "rel_extent": usize_key("attention.relative_extent")?,
        "log_scaling_n_floor": usize_key("attention.log_scale_floor")?,
        "log_scaling_alpha": f64_key("attention.log_scale_alpha")?,
        "rms_norm_eps": metadata.norm_epsilon()?,
        "qk_l2_clip_threshold": f64_key("attention.qk_clip")?,
        "rel_l2_clip_threshold": f64_key("attention.relative_clip")?,
        "local_layer_ids": local_layer_ids,
        "sconv_kernel_size": usize_key("shortconv.l_cache")?,
        "final_logit_softcapping": f64_key("final_logit_softcapping")?,
        "sliding_window_size": usize_key("attention.sliding_window")?,
        "n_layers_per_attn_res_block": usize_key("attn_res.block_size")?,
        "n_routed_experts": usize_key("expert_count")?,
        "num_experts_per_tok": usize_key("expert_used_count")?,
        "intermediate_size": usize_key("expert_feed_forward_length")?,
        "mlp_gate_softcap": f64_key("activation.situ_beta")?,
        "mlp_up_softcap": f64_key("activation.situ_linear_beta")?,
        "route_scale": metadata.optional_f64("expert_weights_scale")?.unwrap_or(1.0),
        "loop_config": {
            "core_start": usize_key("loop.start")?,
            "core_end": usize_key("loop.end")?,
            "num_passes": usize_key("loop.count")?,
            "gate_rank": usize_key("loop.gate_rank")?,
            "is_varloop": metadata.optional_bool("loop.varying")?.unwrap_or(false),
        },
        "max_position_embeddings": usize_key("context_length")?,
        "quantization_config": null,
    }))
}

fn build_deepseek(metadata: &MetadataView<'_>, is_v3: bool) -> SynthesisResult<JsonValue> {
    let mut config = deepseek_core_json(metadata, false)?;
    // a dense model with latent attention
    if metadata.optional_usize("expert_count")?.unwrap_or(0) == 0 {
        return Ok(JsonValue::Object(config));
    }
    let gating = metadata.expert_gating()?.unwrap_or(ExpertGating::Softmax);
    let group_count = metadata.optional_usize("expert_group_count")?.unwrap_or(1);
    let has_router_bias = metadata.has_tensor_marker(".exp_probs_b");
    let topk_method = if is_v3 && gating == ExpertGating::Sigmoid && has_router_bias {
        "noaux_tc"
    } else if group_count > 1 {
        "group_limited_greedy"
    } else {
        "greedy"
    };
    config.insert(
        "n_shared_experts".into(),
        json!(metadata.required_usize("expert_shared_count")?),
    );
    config.insert(
        "n_routed_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert("topk_method".into(), json!(topk_method));
    config.insert(
        "scoring_func".into(),
        json!(if gating == ExpertGating::Sigmoid {
            "sigmoid"
        } else {
            "softmax"
        }),
    );
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(false)
        ),
    );
    Ok(JsonValue::Object(config))
}

fn deepseek_core_json(
    metadata: &MetadataView<'_>,
    q_lora_required: bool,
) -> SynthesisResult<JsonMap<String, JsonValue>> {
    let hidden_size = metadata.required_uniform_usize("embedding_length")?;
    let num_attention_heads = metadata.required_uniform_usize("attention.head_count")?;
    let qk_rope_head_dim = metadata.required_usize("rope.dimension_count")?;
    let q_head_dim = metadata.required_usize("attention.key_length_mla")?;
    let qk_nope_head_dim = q_head_dim.checked_sub(qk_rope_head_dim).ok_or_else(|| {
        NormalConfigSynthesisError::new(format!(
            "`{}` ({q_head_dim}) is smaller than `{}` ({qk_rope_head_dim})",
            metadata.key("attention.key_length_mla"),
            metadata.key("rope.dimension_count")
        ))
    })?;
    let q_lora_rank = if q_lora_required {
        Some(metadata.required_usize("attention.q_lora_rank")?)
    } else {
        metadata.optional_usize("attention.q_lora_rank")?
    };
    let mut config = JsonMap::new();
    config.insert("vocab_size".into(), json!(metadata.vocab_size()?));
    config.insert("hidden_size".into(), json!(hidden_size));
    config.insert(
        "intermediate_size".into(),
        json!(metadata.required_uniform_usize("feed_forward_length")?),
    );
    config.insert(
        "moe_intermediate_size".into(),
        json!(metadata.required_usize("expert_feed_forward_length")?),
    );
    config.insert(
        "num_hidden_layers".into(),
        json!(transformer_block_count(metadata)?),
    );
    config.insert("num_attention_heads".into(), json!(num_attention_heads));
    config.insert(
        "routed_scaling_factor".into(),
        json!(
            metadata
                .optional_f64("expert_weights_scale")?
                .unwrap_or(1.0)
        ),
    );
    config.insert(
        "moe_layer_freq".into(),
        json!(metadata.optional_usize("moe_every_n_layers")?.unwrap_or(1)),
    );
    config.insert(
        "first_k_dense_replace".into(),
        json!(
            metadata
                .optional_usize("leading_dense_block_count")?
                .unwrap_or(0)
        ),
    );
    config.insert("hidden_act".into(), json!("silu"));
    config.insert(
        "max_position_embeddings".into(),
        json!(metadata.required_usize("context_length")?),
    );
    config.insert("rms_norm_eps".into(), json!(metadata.norm_epsilon()?));
    config.insert(
        "tie_word_embeddings".into(),
        json!(metadata.tie_word_embeddings()),
    );
    config.insert("rope_theta".into(), json!(metadata.rope_theta(None)?));
    config.insert("rope_scaling".into(), deepseek_rope_scaling(metadata)?);
    config.insert(
        "attention_bias".into(),
        json!(
            metadata.has_tensor_marker(".attn_q_a.bias")
                || metadata.has_tensor_marker(".attn_kv_a_mqa.bias")
        ),
    );
    config.insert("q_lora_rank".into(), json!(q_lora_rank));
    config.insert("qk_rope_head_dim".into(), json!(qk_rope_head_dim));
    config.insert(
        "kv_lora_rank".into(),
        json!(metadata.required_usize("attention.kv_lora_rank")?),
    );
    config.insert(
        "v_head_dim".into(),
        json!(metadata.required_usize("attention.value_length_mla")?),
    );
    config.insert("qk_nope_head_dim".into(), json!(qk_nope_head_dim));
    config.insert("quantization_config".into(), JsonValue::Null);
    config.insert(
        "n_group".into(),
        json!(metadata.optional_usize("expert_group_count")?.unwrap_or(1)),
    );
    config.insert(
        "topk_group".into(),
        json!(
            metadata
                .optional_usize("expert_group_used_count")?
                .unwrap_or(1)
        ),
    );
    Ok(config)
}

fn insert_common_moe(
    metadata: &MetadataView<'_>,
    config: &mut JsonMap<String, JsonValue>,
) -> SynthesisResult<()> {
    config.insert(
        "moe_intermediate_size".into(),
        json!(metadata.required_usize("expert_feed_forward_length")?),
    );
    config.insert(
        "n_routed_experts".into(),
        json!(metadata.required_usize("expert_count")?),
    );
    config.insert(
        "n_shared_experts".into(),
        json!(metadata.required_usize("expert_shared_count")?),
    );
    config.insert(
        "num_experts_per_tok".into(),
        json!(metadata.required_usize("expert_used_count")?),
    );
    config.insert(
        "first_k_dense_replace".into(),
        json!(
            metadata
                .optional_usize("leading_dense_block_count")?
                .unwrap_or(0)
        ),
    );
    config.insert(
        "routed_scaling_factor".into(),
        json!(
            metadata
                .optional_f64("expert_weights_scale")?
                .unwrap_or(1.0)
        ),
    );
    config.insert(
        "n_group".into(),
        json!(metadata.optional_usize("expert_group_count")?.unwrap_or(1)),
    );
    config.insert(
        "topk_group".into(),
        json!(
            metadata
                .optional_usize("expert_group_used_count")?
                .unwrap_or(1)
        ),
    );
    config.insert(
        "norm_topk_prob".into(),
        json!(
            metadata
                .optional_bool("expert_weights_norm")?
                .unwrap_or(false)
        ),
    );
    Ok(())
}

fn has_baked_rope_factors(metadata: &MetadataView<'_>) -> bool {
    ["rope_freqs", "rope_factors_long", "rope_factors_short"]
        .iter()
        .any(|marker| metadata.has_tensor_marker(marker))
}

fn reject_unsupported_rope_scaling(
    metadata: &MetadataView<'_>,
    family: &str,
) -> SynthesisResult<()> {
    let scaling_type = metadata.optional_string("rope.scaling.type")?;
    if has_baked_rope_factors(metadata)
        || scaling_type.is_some_and(|scaling_type| scaling_type != "none")
    {
        return Err(NormalConfigSynthesisError::new(format!(
            "Standalone {family} config cannot reconstruct this GGUF's RoPE scaling from metadata alone; provide the original Hugging Face config"
        )));
    }
    Ok(())
}

/// The scaling of a family whose model reads `RopeParameters`, which has no place for factors stored as tensors.
fn decoder_rope_scaling(metadata: &MetadataView<'_>, family: &str) -> SynthesisResult<JsonValue> {
    if has_baked_rope_factors(metadata) {
        reject_unsupported_rope_scaling(metadata, family)?;
    }
    linear_or_yarn_scaling(metadata, family)
}

fn llama_rope_scaling(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    rope_scaling_for_llama_family(metadata, "Llama")
}

fn smollm3_rope_scaling(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    rope_scaling_for_llama_family(metadata, "SmolLM3")
}

fn rope_scaling_for_llama_family(
    metadata: &MetadataView<'_>,
    family: &str,
) -> SynthesisResult<JsonValue> {
    if metadata.has_tensor_marker("rope_freqs") {
        return Ok(JsonValue::Null);
    }
    match metadata.optional_string("rope.scaling.type")? {
        None | Some("none") => Ok(JsonValue::Null),
        Some("linear") => Ok(json!({
            "factor": metadata.required_f64("rope.scaling.factor")?,
            "low_freq_factor": null,
            "high_freq_factor": null,
            "original_max_position_embeddings": null,
            "rope_type": "linear",
        })),
        Some(scaling_type) => Err(NormalConfigSynthesisError::new(format!(
            "Native {family} standalone config cannot represent GGUF RoPE scaling type `{scaling_type}` without its original config"
        ))),
    }
}

/// The scaling as `RopeParameters` reads it.
fn linear_or_yarn_scaling(metadata: &MetadataView<'_>, family: &str) -> SynthesisResult<JsonValue> {
    match metadata.optional_string("rope.scaling.type")? {
        None | Some("none") => Ok(JsonValue::Null),
        Some("linear") => Ok(json!({
            "rope_type": "linear",
            "factor": metadata.required_f64("rope.scaling.factor")?,
        })),
        Some("yarn") => Ok(json!({
            "rope_type": "yarn",
            "factor": metadata.required_f64("rope.scaling.factor")?,
            "original_max_position_embeddings": metadata.required_usize("rope.scaling.original_context_length")?,
            "beta_fast": metadata.optional_f64("rope.scaling.yarn_beta_fast")?,
            "beta_slow": metadata.optional_f64("rope.scaling.yarn_beta_slow")?,
            "attention_factor": metadata.optional_f64("rope.scaling.yarn_attn_factor")?,
            "truncate": metadata.optional_bool("rope.scaling.yarn_truncate")?,
        })),
        Some(scaling_type) => Err(NormalConfigSynthesisError::new(format!(
            "{family} does not implement GGUF RoPE scaling type `{scaling_type}`"
        ))),
    }
}

fn phi_rope_original_context(
    metadata: &MetadataView<'_>,
    context_length: usize,
) -> SynthesisResult<usize> {
    Ok(metadata
        .optional_usize("rope.scaling.original_context_length")?
        .unwrap_or(context_length))
}

fn phi_rope_scaling(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    if metadata.has_tensor_marker("rope_factors_long")
        || metadata.has_tensor_marker("rope_factors_short")
    {
        if !metadata.has_tensor_marker("rope_factors_long")
            || !metadata.has_tensor_marker("rope_factors_short")
        {
            return Err(NormalConfigSynthesisError::new(
                "Standalone Phi config requires both LongRoPE factor tensors",
            ));
        }
        metadata.required_f64("rope.scaling.attn_factor")?;
        return Ok(JsonValue::Null);
    }
    match metadata.optional_string("rope.scaling.type")? {
        None | Some("none") => Ok(JsonValue::Null),
        Some(scaling_type) => Err(NormalConfigSynthesisError::new(format!(
            "Standalone Phi config cannot reconstruct RoPE scaling type `{scaling_type}` without its factor tensors; provide the original Hugging Face config"
        ))),
    }
}

fn deepseek_rope_scaling(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    match metadata.optional_string("rope.scaling.type")? {
        None | Some("none") => Ok(JsonValue::Null),
        Some("yarn") => {
            let log_multiplier = metadata.required_f64("rope.scaling.yarn_log_multiplier")?;
            Ok(json!({
                "type": "yarn",
                "factor": metadata.required_f64("rope.scaling.factor")?,
                "original_max_position_embeddings": metadata.required_usize("rope.scaling.original_context_length")?,
                "beta_fast": metadata.required_f64("rope.scaling.yarn_beta_fast")?,
                "beta_slow": metadata.required_f64("rope.scaling.yarn_beta_slow")?,
                "mscale": 1.0,
                "mscale_all_dim": log_multiplier * 10.0,
            }))
        }
        Some(scaling_type) => Err(NormalConfigSynthesisError::new(format!(
            "Native DeepSeek standalone config does not implement GGUF RoPE scaling type `{scaling_type}`"
        ))),
    }
}

fn gpt_oss_rope_scaling(metadata: &MetadataView<'_>) -> SynthesisResult<JsonValue> {
    match metadata.optional_string("rope.scaling.type")? {
        None | Some("none") => Ok(JsonValue::Null),
        Some("yarn") => Ok(json!({
            "rope_type": "yarn",
            "factor": metadata.required_f64("rope.scaling.factor")?,
            "original_max_position_embeddings": metadata.required_usize("rope.scaling.original_context_length")?,
            "beta_fast": metadata.required_f64("rope.scaling.yarn_beta_fast")?,
            "beta_slow": metadata.required_f64("rope.scaling.yarn_beta_slow")?,
            "truncate": false,
        })),
        Some(scaling_type) => Err(NormalConfigSynthesisError::new(format!(
            "Native GPT-OSS standalone config cannot represent GGUF RoPE scaling type `{scaling_type}`"
        ))),
    }
}

fn qwen2_layer_types(
    metadata: &MetadataView<'_>,
    fields: &StandardFields,
) -> SynthesisResult<Option<Vec<&'static str>>> {
    if fields.sliding_window.is_none() {
        return Ok(None);
    }
    let pattern = metadata
        .sliding_pattern(fields.num_hidden_layers)?
        .unwrap_or_else(|| vec![true; fields.num_hidden_layers]);
    Ok(Some(
        pattern
            .into_iter()
            .map(|is_sliding| {
                if is_sliding {
                    "sliding_attention"
                } else {
                    "full_attention"
                }
            })
            .collect(),
    ))
}

fn qwen3_sliding_policy(
    metadata: &MetadataView<'_>,
    fields: &StandardFields,
) -> SynthesisResult<(bool, usize)> {
    if fields.sliding_window.is_none() {
        return Ok((false, fields.num_hidden_layers));
    }
    let pattern = metadata
        .sliding_pattern(fields.num_hidden_layers)?
        .ok_or_else(|| {
            NormalConfigSynthesisError::new(format!(
                "`{}` is present but `{}` is absent; native Qwen3 needs the layer policy, so provide the original Hugging Face config",
                metadata.key("attention.sliding_window"),
                metadata.key("attention.sliding_window_pattern")
            ))
        })?;
    let first_sliding = pattern.iter().position(|is_sliding| *is_sliding);
    let Some(first_sliding) = first_sliding else {
        return Ok((false, fields.num_hidden_layers));
    };
    if pattern[..first_sliding]
        .iter()
        .any(|is_sliding| *is_sliding)
        || pattern[first_sliding..]
            .iter()
            .any(|is_sliding| !*is_sliding)
    {
        return Err(NormalConfigSynthesisError::new(
            "Native Qwen3 config can represent only a contiguous sliding-attention suffix",
        ));
    }
    Ok((true, first_sliding))
}

fn gpt_oss_layer_types(
    metadata: &MetadataView<'_>,
    layer_count: usize,
) -> SynthesisResult<Vec<&'static str>> {
    let pattern = metadata.sliding_pattern(layer_count)?.unwrap_or_else(|| {
        (0..layer_count)
            .map(|layer| layer % GPT_OSS_SWA_PERIOD == 0)
            .collect()
    });
    Ok(pattern
        .into_iter()
        .map(|is_sliding| {
            if is_sliding {
                "sliding_attention"
            } else {
                "full_attention"
            }
        })
        .collect())
}

fn dense_layer_indices(metadata: &MetadataView<'_>, layer_count: usize) -> Vec<usize> {
    (0..layer_count)
        .filter(|layer| {
            metadata.layer_has_tensor(*layer, ".ffn_gate.")
                && !metadata.layer_has_tensor(*layer, ".ffn_gate_inp.")
        })
        .collect()
}

fn granite_layer_types(
    metadata: &MetadataView<'_>,
    kv_heads: &[usize],
    sliding: Option<&[bool]>,
    layer_count: usize,
) -> Vec<&'static str> {
    (0..layer_count)
        .map(|layer| {
            if kv_heads[layer] == 0 || metadata.layer_has_tensor(layer, ".ssm_") {
                "mamba"
            } else if sliding.is_some_and(|sliding| sliding[layer]) {
                "sliding_attention"
            } else {
                "attention"
            }
        })
        .collect()
}

fn lfm_layer_types(
    metadata: &MetadataView<'_>,
    kv_heads: &[usize],
    layer_count: usize,
) -> Vec<&'static str> {
    (0..layer_count)
        .map(|layer| {
            if kv_heads[layer] == 0 || metadata.layer_has_tensor(layer, ".shortconv.") {
                "conv"
            } else {
                "full_attention"
            }
        })
        .collect()
}

fn uniform_nonzero_values(
    metadata: &MetadataView<'_>,
    suffix: &str,
    values: &[usize],
) -> SynthesisResult<usize> {
    let nonzero = values
        .iter()
        .copied()
        .filter(|value| *value != 0)
        .collect::<Vec<_>>();
    if nonzero.is_empty() {
        return Err(NormalConfigSynthesisError::new(format!(
            "GGUF metadata `{}` has no attention layer with non-zero KV heads",
            metadata.key(suffix)
        )));
    }
    uniform_value(metadata, suffix, &nonzero)
}

fn ratio_f64(
    metadata: &MetadataView<'_>,
    field: &str,
    numerator: usize,
    denominator: usize,
) -> SynthesisResult<f64> {
    if denominator == 0 || numerator > denominator {
        return Err(NormalConfigSynthesisError::new(format!(
            "Cannot derive `{field}` for native `{}` config from {numerator}/{denominator}",
            metadata.loader
        )));
    }
    let numerator = usize_to_u32(numerator).map_err(|_| {
        NormalConfigSynthesisError::new(format!("`{field}` numerator {numerator} is too large"))
    })?;
    let denominator = usize_to_u32(denominator).map_err(|_| {
        NormalConfigSynthesisError::new(format!("`{field}` denominator {denominator} is too large"))
    })?;
    Ok(f64::from(numerator) / f64::from(denominator))
}

#[cfg(test)]
mod tests {
    use super::super::normal_registry::LOADERS_WITHOUT_GGUF;
    use super::*;
    use inference_nn::decoder::RopeKind;
    mod models {
        pub use inference_models_deepseek::{
            bailing_moe_v3, deepseek, deepseek_v4, dots3_note, glm_loop, glm_moe_dsa, glm4,
            glm4_moe, glm4_moe_lite, hy4, hy4_flash, kimi_k3, kimi_linear, minicpm3,
            mistral_large4, mistral4, plm, raon1_mini, sarvam_mla, xing4_0,
        };
        pub use inference_models_gemma::{gemma, gemma2};
        pub use inference_models_llama::{
            apertus, arcee, chameleon, llada, llama, minicpm, mistral, mixtral, nanbeige, smollm3,
        };
        pub use inference_models_other::{
            afmoe, aion, arctic, baichuan, bailing_moe, beam, bigcode, bitnet, bloom, chatglm,
            cohere, dbrx, deci, domyn_edge, ergo, ernie4_5, exaone, exaone_moe, exaone4, falcon,
            flint, gpt_neox, gpt_oss, gpt2, grok, hrm_text, hunyuan_v1_dense, hunyuan_v1_moe, hy3,
            jais, jais2, k2_horizon, limite, maincoder, maion_coder, maple, mellum, mimo_v2,
            minicpm5_moe, minimax_01, minimax_m2, minimax_m3, mpt, nemotron, olmo, openelm, plamo,
            plamo3, refact, ricursive, seed_oss, smallthinker, spark2_5, stablelm, starcoder2,
            step3p5, t5, talkie, xverse,
        };
        pub use inference_models_phi::{phi2, phi3, phi3_5_moe};
        pub use inference_models_qwen::{
            dots, dream, grove_moe, llada_moe, qwen1, qwen2, qwen2_moe, qwen3, qwen3_moe,
            qwen3_next, rnd1,
        };
        pub use inference_models_ssm::{
            falcon_h1, granite, inkling2, jamba, lfm2, mamba, mamba2, metis, nemotron_h, plamo2,
            quark, rwkv_hybrid, rwkv6, rwkv7, zaya1,
        };
    }
    use std::collections::HashSet;
    use strum::IntoEnumIterator;

    const LAYER_COUNT: usize = 4;

    fn insert_u32(
        metadata: &mut HashMap<String, GgufValue>,
        architecture: CanonicalGgufArchitecture,
        suffix: &str,
        value: u32,
    ) {
        metadata.insert(
            format!("{}.{suffix}", architecture.as_str()),
            GgufValue::U32(value),
        );
    }

    fn insert_f32(
        metadata: &mut HashMap<String, GgufValue>,
        architecture: CanonicalGgufArchitecture,
        suffix: &str,
        value: f32,
    ) {
        metadata.insert(
            format!("{}.{suffix}", architecture.as_str()),
            GgufValue::F32(value),
        );
    }

    fn insert_bool(
        metadata: &mut HashMap<String, GgufValue>,
        architecture: CanonicalGgufArchitecture,
        suffix: &str,
        value: bool,
    ) {
        metadata.insert(
            format!("{}.{suffix}", architecture.as_str()),
            GgufValue::Bool(value),
        );
    }

    fn insert_string(
        metadata: &mut HashMap<String, GgufValue>,
        architecture: CanonicalGgufArchitecture,
        suffix: &str,
        value: &str,
    ) {
        metadata.insert(
            format!("{}.{suffix}", architecture.as_str()),
            GgufValue::String(value.to_string()),
        );
    }

    fn insert_u32_array(
        metadata: &mut HashMap<String, GgufValue>,
        architecture: CanonicalGgufArchitecture,
        suffix: &str,
        values: &[u32],
    ) {
        metadata.insert(
            format!("{}.{suffix}", architecture.as_str()),
            GgufValue::Array(values.iter().copied().map(GgufValue::U32).collect()),
        );
    }

    fn is_moe(loader: &NormalLoaderType) -> bool {
        matches!(
            loader,
            NormalLoaderType::Mixtral
                | NormalLoaderType::Grok
                | NormalLoaderType::Dbrx
                | NormalLoaderType::Arctic
                | NormalLoaderType::Phi3_5MoE
                | NormalLoaderType::DeepSeekV2
                | NormalLoaderType::Mistral4
                | NormalLoaderType::MistralLarge4
                | NormalLoaderType::Zaya1
                | NormalLoaderType::Hy4
                | NormalLoaderType::Xing4_0
                | NormalLoaderType::BailingMoe
                | NormalLoaderType::BailingMoeV2
                | NormalLoaderType::MiniCpm5Moe
                | NormalLoaderType::BailingMoeV3
                | NormalLoaderType::SarvamMoe
                | NormalLoaderType::Dots1
                | NormalLoaderType::Dots3Note
                | NormalLoaderType::DeepSeekV3
                | NormalLoaderType::DeepSeekV32
                | NormalLoaderType::DeepSeekV4
                | NormalLoaderType::KimiLinear
                | NormalLoaderType::Raon1Mini
                | NormalLoaderType::KimiK3
                | NormalLoaderType::GLM4MoeLite
                | NormalLoaderType::GLM4Moe
                | NormalLoaderType::GlmMoeDsa
                | NormalLoaderType::GlmLoop
                | NormalLoaderType::Glm5Next
                | NormalLoaderType::NemoChonk
                | NormalLoaderType::Qwen2Moe
                | NormalLoaderType::Qwen3Moe
                | NormalLoaderType::GroveMoe
                | NormalLoaderType::Flint
                | NormalLoaderType::Mellum
                | NormalLoaderType::MaionCoder
                | NormalLoaderType::LladaMoe
                | NormalLoaderType::Rnd1
                | NormalLoaderType::GptOss
                | NormalLoaderType::HunYuanMoEV1
                | NormalLoaderType::Hy3
                | NormalLoaderType::Step3p5
                | NormalLoaderType::MimoV2
                | NormalLoaderType::Qwen3Next
                | NormalLoaderType::Qwen3_5Moe
                | NormalLoaderType::Qwen4Exp
                | NormalLoaderType::CloverMoe
                | NormalLoaderType::Lfm2Moe
                | NormalLoaderType::GraniteMoe
                | NormalLoaderType::GraniteMoeShared
                | NormalLoaderType::GraniteMoeHybrid
                | NormalLoaderType::GraniteMoeSwa
                | NormalLoaderType::Olmoe
                | NormalLoaderType::Ernie4_5Moe
                | NormalLoaderType::ExaoneMoe
                | NormalLoaderType::Cohere2Moe
                | NormalLoaderType::Minimax01
                | NormalLoaderType::MinimaxM2
                | NormalLoaderType::MinimaxM3
                | NormalLoaderType::NemotronH
                | NormalLoaderType::NemotronHPuzzle
                | NormalLoaderType::Afmoe
                | NormalLoaderType::Ergo
                | NormalLoaderType::SmallThinker
                | NormalLoaderType::K2Horizon
                | NormalLoaderType::Beam
                | NormalLoaderType::Maple
        )
    }

    fn fixture(
        loader: &NormalLoaderType,
        architecture: CanonicalGgufArchitecture,
    ) -> (HashMap<String, GgufValue>, Vec<String>) {
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String(architecture.as_str().to_string()),
        );
        insert_u32(&mut metadata, architecture, "vocab_size", 32_000);
        insert_u32(&mut metadata, architecture, "context_length", 4_096);
        insert_u32(&mut metadata, architecture, "embedding_length", 512);
        insert_u32(
            &mut metadata,
            architecture,
            "block_count",
            u32::try_from(LAYER_COUNT).expect("test layer count fits u32"),
        );
        insert_u32(&mut metadata, architecture, "feed_forward_length", 1_024);
        insert_u32(&mut metadata, architecture, "attention.head_count", 8);
        insert_u32(&mut metadata, architecture, "attention.head_count_kv", 4);
        insert_u32(&mut metadata, architecture, "attention.key_length", 64);
        insert_f32(
            &mut metadata,
            architecture,
            "attention.layer_norm_rms_epsilon",
            1e-5,
        );
        insert_u32(&mut metadata, architecture, "rope.dimension_count", 64);
        insert_f32(&mut metadata, architecture, "rope.freq_base", 10_000.0);

        let mut tensors = vec![
            "token_embd.weight".to_string(),
            "output_norm.weight".to_string(),
            "blk.0.attn_q.weight".to_string(),
            "blk.0.ffn_gate.weight".to_string(),
        ];

        if matches!(loader, NormalLoaderType::T5) {
            insert_u32(
                &mut metadata,
                architecture,
                "attention.relative_buckets_count",
                32,
            );
            tensors
                .extend(["enc.blk.0.attn_q.weight", "dec.blk.0.attn_q.weight"].map(str::to_string));
        }
        if matches!(loader, NormalLoaderType::Apertus) {
            for (key, _) in XIELU_FIELDS {
                let values = vec![GgufValue::F32(0.5); LAYER_COUNT];
                metadata.insert(key.to_string(), GgufValue::Array(values));
            }
        }
        if let NormalLoaderType::Cohere | NormalLoaderType::Cohere2 | NormalLoaderType::Cohere2Moe =
            loader
        {
            insert_f32(&mut metadata, architecture, "logit_scale", 0.25);
        }
        if matches!(loader, NormalLoaderType::ChatGlm) {
            insert_u32(&mut metadata, architecture, "rope.dimension_count", 32);
        }
        if matches!(loader, NormalLoaderType::MiniCpm3) {
            insert_u32(&mut metadata, architecture, "rope.dimension_count", 32);
            insert_u32(&mut metadata, architecture, "attention.q_lora_rank", 64);
            insert_u32(&mut metadata, architecture, "attention.kv_lora_rank", 32);
        }
        if matches!(loader, NormalLoaderType::Plm) {
            insert_u32(&mut metadata, architecture, "rope.dimension_count", 32);
            insert_u32(&mut metadata, architecture, "attention.kv_lora_rank", 32);
            insert_u32(&mut metadata, architecture, "attention.value_length", 64);
        }
        if matches!(loader, NormalLoaderType::HrmText) {
            insert_u32(&mut metadata, architecture, "hrm.layers_per_stack", 2);
            insert_u32(&mut metadata, architecture, "hrm.h_cycles", 2);
            insert_u32(&mut metadata, architecture, "hrm.l_cycles", 2);
        }
        if is_moe(loader) {
            insert_u32(&mut metadata, architecture, "expert_count", 8);
            insert_u32(&mut metadata, architecture, "expert_used_count", 2);
            insert_u32(
                &mut metadata,
                architecture,
                "expert_feed_forward_length",
                1_024,
            );
            insert_u32(&mut metadata, architecture, "expert_shared_count", 1);
            insert_u32(
                &mut metadata,
                architecture,
                "expert_shared_feed_forward_length",
                512,
            );
            insert_u32(&mut metadata, architecture, "expert_group_count", 1);
            insert_u32(&mut metadata, architecture, "expert_group_used_count", 1);
            insert_u32(&mut metadata, architecture, "leading_dense_block_count", 0);
            insert_f32(&mut metadata, architecture, "expert_weights_scale", 1.0);
            insert_bool(&mut metadata, architecture, "expert_weights_norm", true);
            insert_u32(
                &mut metadata,
                architecture,
                "expert_gating_func",
                if matches!(
                    loader,
                    NormalLoaderType::Lfm2Moe
                        | NormalLoaderType::MinimaxM2
                        | NormalLoaderType::MinimaxM3
                        | NormalLoaderType::Afmoe
                        | NormalLoaderType::BailingMoeV2
                        | NormalLoaderType::MiniCpm5Moe
                        | NormalLoaderType::BailingMoeV3
                        | NormalLoaderType::SarvamMoe
                ) {
                    2
                } else {
                    1
                },
            );
            tensors.extend(
                [
                    "blk.1.ffn_gate_inp.weight",
                    "blk.1.ffn_gate_exps.weight",
                    "blk.1.ffn_up_exps.weight",
                    "blk.1.ffn_down_exps.weight",
                ]
                .into_iter()
                .map(str::to_string),
            );
        }

        if matches!(loader, NormalLoaderType::Zaya1) {
            insert_u32(&mut metadata, architecture, "attention.head_count_kv", 2);
            insert_u32(&mut metadata, architecture, "ssm.conv_kernel", 2);
            insert_u32(&mut metadata, architecture, "router_hidden_size", 32);
            insert_u32(&mut metadata, architecture, "expert_count", 4);
            insert_u32(&mut metadata, architecture, "expert_used_count", 1);
            insert_u32(
                &mut metadata,
                architecture,
                "expert_feed_forward_length",
                64,
            );
        }
        if matches!(
            loader,
            NormalLoaderType::Afmoe | NormalLoaderType::Aion | NormalLoaderType::Ricursive
        ) {
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 512);
            insert_u32(
                &mut metadata,
                architecture,
                "attention.sliding_window_pattern",
                4,
            );
        }
        if matches!(loader, NormalLoaderType::Metis16) {
            for (key, value) in [
                ("metis.pass_count", 2),
                ("metis.memory_length", 8),
                ("metis.route_length", 8),
                ("attention.pass_lora_rank", 2),
                ("hyper_connection.count", 4),
                ("moe_latent_size", 16),
                ("expert_count", 4),
                ("expert_used_count", 2),
                ("expert_feed_forward_length", 16),
                ("expert_shared_feed_forward_length", 16),
                ("ssm.conv_kernel", 4),
                ("ssm.inner_size", 128),
                ("ssm.state_size", 16),
                ("ssm.time_step_rank", 2),
                ("ssm.group_count", 2),
            ] {
                insert_u32(&mut metadata, architecture, key, value);
            }
            insert_f32(
                &mut metadata,
                architecture,
                "metis.continuation_logit_limit",
                4.0,
            );
        }
        if matches!(loader, NormalLoaderType::Limite) {
            insert_f32(&mut metadata, architecture, "attention.scale", 0.1);
            insert_u32(
                &mut metadata,
                architecture,
                "attention.sliding_window",
                1025,
            );
            insert_u32(&mut metadata, architecture, "rope.dimension_count", 8);
            metadata.insert(
                format!("{}.attention.sliding_window_pattern", architecture.as_str()),
                GgufValue::Array([true, true, true, false].map(GgufValue::Bool).to_vec()),
            );
        }
        if matches!(loader, NormalLoaderType::Quark) {
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 256);
            insert_u32(&mut metadata, architecture, "shortconv.l_cache", 4);
            insert_f32(&mut metadata, architecture, "rope.freq_base_swa", 10_000.0);
            metadata.insert(
                format!("{}.attention.sliding_window_pattern", architecture.as_str()),
                GgufValue::Array([true, true, true, false].map(GgufValue::Bool).to_vec()),
            );
        }
        if matches!(loader, NormalLoaderType::DomynEdge) {
            insert_u32(
                &mut metadata,
                architecture,
                "attention.sliding_window",
                1025,
            );
            for key in [
                "attention.key_length_swa",
                "attention.value_length_swa",
                "rope.dimension_count_swa",
            ] {
                insert_u32(&mut metadata, architecture, key, 32);
            }
            for key in ["attention.sliding_window_pattern", "attention.rope_pattern"] {
                metadata.insert(
                    format!("{}.{key}", architecture.as_str()),
                    GgufValue::Array([false, true, true, false].map(GgufValue::Bool).to_vec()),
                );
            }
        }
        if matches!(loader, NormalLoaderType::MaionCoder) {
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 512);
            insert_u32(&mut metadata, architecture, "moe_latent_size", 128);
            insert_u32(&mut metadata, architecture, "interleave_moe_layer_step", 2);
            metadata.insert(
                format!("{}.attention.sliding_window_pattern", architecture.as_str()),
                GgufValue::Array([true, true, true, false].map(GgufValue::Bool).to_vec()),
            );
            tensors.extend(
                ["blk.1.ffn_latent_down.weight", "blk.1.ffn_latent_up.weight"].map(str::to_string),
            );
        }
        if matches!(loader, NormalLoaderType::Flint) {
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 513);
            insert_u32(
                &mut metadata,
                architecture,
                "attention.sliding_window_pattern",
                4,
            );
            metadata.insert(
                format!("{}.attention.rope_pattern", architecture.as_str()),
                GgufValue::Array(vec![GgufValue::Bool(true); LAYER_COUNT]),
            );
            insert_u32(
                &mut metadata,
                architecture,
                "expert_shared_feed_forward_length",
                128,
            );
        }
        if matches!(loader, NormalLoaderType::Ergo) {
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 512);
            metadata.insert(
                format!("{}.attention.sliding_window_pattern", architecture.as_str()),
                GgufValue::Array(
                    [true, true, true, false]
                        .into_iter()
                        .map(GgufValue::Bool)
                        .collect(),
                ),
            );
            insert_u32(
                &mut metadata,
                architecture,
                "expert_shared_feed_forward_length",
                512,
            );
        }
        if matches!(loader, NormalLoaderType::GroveMoe) {
            insert_u32(
                &mut metadata,
                architecture,
                "expert_chunk_feed_forward_length",
                128,
            );
            insert_u32(&mut metadata, architecture, "experts_per_group", 2);
            insert_f32(&mut metadata, architecture, "expert_group_scale", 0.05);
        }

        if matches!(loader, NormalLoaderType::Minimax01) {
            insert_f32(&mut metadata, architecture, "residual_scale", 3.5565588);
        }

        if matches!(loader, NormalLoaderType::MinimaxM3) {
            insert_u32(
                &mut metadata,
                architecture,
                "attention.indexer.head_count",
                4,
            );
            insert_u32(
                &mut metadata,
                architecture,
                "attention.indexer.key_length",
                128,
            );
            insert_u32(&mut metadata, architecture, "attention.indexer.top_k", 16);
            insert_u32(
                &mut metadata,
                architecture,
                "attention.indexer.block_size",
                128,
            );
            insert_u32(
                &mut metadata,
                architecture,
                "attention.indexer.local_blocks",
                1,
            );
            tensors.push("blk.1.indexer.q_proj.weight".to_string());
        }
        if matches!(
            loader,
            NormalLoaderType::KimiLinear
                | NormalLoaderType::Raon1Mini
                | NormalLoaderType::KimiK3
                | NormalLoaderType::Glm5Next
                | NormalLoaderType::BailingMoeV3
        ) {
            insert_u32(&mut metadata, architecture, "kda.head_dim", 64);
            insert_u32(&mut metadata, architecture, "ssm.conv_kernel", 4);
            tensors.push("blk.0.ssm_f_a.weight".to_string());
        }
        if matches!(loader, NormalLoaderType::Raon1Mini) {
            insert_u32_array(
                &mut metadata,
                architecture,
                "attention.head_count_kv",
                &[0, 1, 0, 1],
            );
            insert_f32(&mut metadata, architecture, "kda.gate_lower_bound", -5.0);
            insert_u32(&mut metadata, architecture, "ssm.time_step_rank", 32);
            insert_u32(&mut metadata, architecture, "hyper_connection.count", 4);
            insert_f32(
                &mut metadata,
                architecture,
                "hyper_connection.epsilon",
                1e-5,
            );
            insert_f32(
                &mut metadata,
                architecture,
                "hyper_connection.magnitude",
                2.0,
            );
            insert_f32(&mut metadata, architecture, "activation.situ_beta", 4.0);
            insert_f32(
                &mut metadata,
                architecture,
                "activation.situ_linear_beta",
                25.0,
            );
        }
        if matches!(loader, NormalLoaderType::Glm5Next) {
            insert_f32(&mut metadata, architecture, "kda.gate_lower_bound", -5.0);
            insert_u32(&mut metadata, architecture, "hyper_connection.count", 4);
            insert_u32(
                &mut metadata,
                architecture,
                "hyper_connection.sinkhorn_iterations",
                20,
            );
            insert_f32(
                &mut metadata,
                architecture,
                "hyper_connection.epsilon",
                1e-6,
            );
            insert_f32(&mut metadata, architecture, "swiglu_clamp_exp", 10.0);
            insert_u32(&mut metadata, architecture, "expert_gating_func", 2);
            insert_u32(&mut metadata, architecture, "attention.indexer.kpool", 4);
            insert_bool(
                &mut metadata,
                architecture,
                "attention.indexer.kpool_select_tail",
                true,
            );
            metadata.insert(
                format!("{}.attention.head_count_kv", architecture.as_str()),
                GgufValue::Array(vec![GgufValue::I32(0); LAYER_COUNT]),
            );
        }
        if matches!(loader, NormalLoaderType::NemoChonk) {
            for (suffix, value) in [
                ("ssm.group_count", 2),
                ("ssm.time_step_rank", 2),
                ("ssm.state_size", 128),
                ("ssm.inner_size", 128),
                ("ssm.conv_kernel", 4),
                ("hyper_connection.count", 3),
                ("attention.key_length", 32),
                ("attention.indexer.head_count", 4),
                ("attention.indexer.key_length", 32),
                ("attention.indexer.top_k", 16),
                ("expert_shared_count", 1),
                ("moe_latent_size", 32),
                ("expert_gating_func", 2),
            ] {
                insert_u32(&mut metadata, architecture, suffix, value);
            }
            let epsilon = "attention.layer_norm_epsilon";
            insert_f32(&mut metadata, architecture, epsilon, 1e-6);
            insert_f32(&mut metadata, architecture, "expert_weights_scale", 3.16);
            for (suffix, values) in [
                ("attention.head_count_kv", [0, 1, 0, 1]),
                ("feed_forward_length", [64, 0, 0, 0]),
                ("expert_feed_forward_length", [0, 0, 64, 64]),
            ] {
                metadata.insert(
                    format!("{}.{suffix}", architecture.as_str()),
                    GgufValue::Array(values.map(GgufValue::I32).to_vec()),
                );
            }
            tensors
                .extend(["blk.0.ssm_beta.weight", "blk.0.hc_attn_read.weight"].map(str::to_string));
        }
        if matches!(loader, NormalLoaderType::BailingMoeV3) {
            insert_f32(&mut metadata, architecture, "kda.gate_lower_bound", -5.0);
        }
        if matches!(loader, NormalLoaderType::KimiK3) {
            insert_f32(&mut metadata, architecture, "kda.gate_lower_bound", -5.0);
            insert_u32(&mut metadata, architecture, "attn_res.block_size", 2);
            insert_f32(&mut metadata, architecture, "activation.situ_beta", 4.0);
            insert_f32(
                &mut metadata,
                architecture,
                "activation.situ_linear_beta",
                25.0,
            );
            insert_u32(&mut metadata, architecture, "expert_latent_length", 256);
            insert_u32(&mut metadata, architecture, "expert_gating_func", 2);
        }
        if matches!(
            loader,
            NormalLoaderType::DeepSeekV2
                | NormalLoaderType::Mistral4
                | NormalLoaderType::MistralLarge4
                | NormalLoaderType::Zaya1
                | NormalLoaderType::Hy4
                | NormalLoaderType::Hy4Flash
                | NormalLoaderType::Xing4_0
                | NormalLoaderType::BailingMoeV3
                | NormalLoaderType::Dots3Note
                | NormalLoaderType::DeepSeekV3
                | NormalLoaderType::DeepSeekV32
                | NormalLoaderType::DeepSeekV4
                | NormalLoaderType::GLM4MoeLite
                | NormalLoaderType::GlmMoeDsa
                | NormalLoaderType::GlmLoop
                | NormalLoaderType::Glm5Next
                | NormalLoaderType::KimiLinear
                | NormalLoaderType::Raon1Mini
                | NormalLoaderType::KimiK3
        ) {
            insert_u32(&mut metadata, architecture, "rope.dimension_count", 32);
            insert_u32(&mut metadata, architecture, "attention.q_lora_rank", 128);
            insert_u32(&mut metadata, architecture, "attention.kv_lora_rank", 64);
            insert_u32(&mut metadata, architecture, "attention.key_length_mla", 64);
            insert_u32(
                &mut metadata,
                architecture,
                "attention.value_length_mla",
                32,
            );
            tensors.extend(
                ["blk.0.attn_k_b.weight", "blk.0.attn_v_b.weight"]
                    .into_iter()
                    .map(str::to_string),
            );
            if matches!(
                loader,
                NormalLoaderType::DeepSeekV32
                    | NormalLoaderType::MistralLarge4
                    | NormalLoaderType::GlmMoeDsa
                    | NormalLoaderType::GlmLoop
                    | NormalLoaderType::Glm5Next
                    | NormalLoaderType::Dots3Note
                    | NormalLoaderType::Hy4
                    | NormalLoaderType::Hy4Flash
            ) {
                insert_u32(
                    &mut metadata,
                    architecture,
                    "attention.indexer.head_count",
                    4,
                );
                insert_u32(
                    &mut metadata,
                    architecture,
                    "attention.indexer.key_length",
                    32,
                );
                insert_u32(&mut metadata, architecture, "attention.indexer.top_k", 16);
                tensors.extend(
                    [
                        "blk.0.indexer.k_norm.weight",
                        "blk.0.indexer.k_norm.bias",
                        "blk.0.indexer.proj.weight",
                        "blk.0.indexer.attn_k.weight",
                        "blk.0.indexer.attn_q_b.weight",
                    ]
                    .into_iter()
                    .map(str::to_string),
                );
            }
            if matches!(
                loader,
                NormalLoaderType::Hy4 | NormalLoaderType::Hy4Flash | NormalLoaderType::Xing4_0
            ) {
                insert_u32(&mut metadata, architecture, "hyper_connection.count", 4);
            }
            if matches!(loader, NormalLoaderType::Hy4Flash) {
                insert_u32(&mut metadata, architecture, "expert_count", 8);
                insert_u32(&mut metadata, architecture, "expert_used_count", 2);
                insert_u32(&mut metadata, architecture, "expert_shared_count", 1);
                insert_u32(
                    &mut metadata,
                    architecture,
                    "expert_feed_forward_length",
                    128,
                );
                insert_u32(&mut metadata, architecture, "attention.sliding_window", 16);
                insert_u32(&mut metadata, architecture, "attention.indexer.kpool", 4);
                insert_f32(&mut metadata, architecture, "rope.freq_base_swa", 10000.0);
                metadata.insert(
                    format!("{}.attention.sliding_window_pattern", architecture.as_str()),
                    GgufValue::Array(
                        (0..LAYER_COUNT)
                            .map(|layer| GgufValue::Bool(layer > 0))
                            .collect(),
                    ),
                );
                metadata.insert(
                    format!("{}.attention.head_count", architecture.as_str()),
                    GgufValue::Array(
                        (0..LAYER_COUNT)
                            .map(|layer| GgufValue::U32(if layer > 0 { 8 } else { 4 }))
                            .collect(),
                    ),
                );
            }
            if matches!(loader, NormalLoaderType::Dots3Note) {
                for (key, value) in [
                    ("attention.sliding_window", 16),
                    ("attention.kv_lora_rank_swa", 128),
                    ("attention.key_length_mla_swa", 96),
                    ("attention.value_length_mla_swa", 32),
                ] {
                    insert_u32(&mut metadata, architecture, key, value);
                }
                metadata.insert(
                    format!("{}.attention.sliding_window_pattern", architecture.as_str()),
                    GgufValue::Array(
                        (0..LAYER_COUNT)
                            .map(|layer| GgufValue::Bool(layer > 0))
                            .collect(),
                    ),
                );
            }
        }

        if matches!(loader, NormalLoaderType::GlmLoop) {
            insert_u32(&mut metadata, architecture, "loop.start", 1);
            insert_u32(&mut metadata, architecture, "loop.end", 3);
            insert_u32(&mut metadata, architecture, "loop.count", 2);
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 64);
        }

        if matches!(
            loader,
            NormalLoaderType::Qwen3Next
                | NormalLoaderType::Qwen3_5
                | NormalLoaderType::Qwen3_5Moe
                | NormalLoaderType::Qwen4Exp
                | NormalLoaderType::CloverMoe
                | NormalLoaderType::GraniteMoeHybrid
                | NormalLoaderType::NemotronH
                | NormalLoaderType::NemotronHPuzzle
                | NormalLoaderType::FalconH1
                | NormalLoaderType::Mamba2
                | NormalLoaderType::Mamba
                | NormalLoaderType::FalconMamba
                | NormalLoaderType::Jamba
                | NormalLoaderType::Plamo2
        ) {
            insert_u32(&mut metadata, architecture, "ssm.conv_kernel", 4);
            insert_u32(&mut metadata, architecture, "ssm.inner_size", 1_024);
            insert_u32(&mut metadata, architecture, "ssm.state_size", 64);
            insert_u32(&mut metadata, architecture, "ssm.time_step_rank", 8);
            insert_u32(&mut metadata, architecture, "ssm.group_count", 4);
        }

        if matches!(
            loader,
            NormalLoaderType::GraniteMoeHybrid
                | NormalLoaderType::NemotronH
                | NormalLoaderType::NemotronHPuzzle
                | NormalLoaderType::FalconH1
                | NormalLoaderType::Mamba2
                | NormalLoaderType::Mamba
                | NormalLoaderType::FalconMamba
                | NormalLoaderType::Jamba
        ) {
            tensors.extend(
                ["blk.1.ssm_a.weight", "blk.1.ssm_conv1d.weight"]
                    .into_iter()
                    .map(str::to_string),
            );
        }
        if matches!(loader, NormalLoaderType::Rwkv6) {
            insert_u32(&mut metadata, architecture, "wkv.head_size", 64);
            tensors.push("blk.0.time_mix_lerp_fused.weight".to_string());
        }
        if matches!(loader, NormalLoaderType::Qrwkv6) {
            insert_u32(&mut metadata, architecture, "wkv.head_size", 64);
            tensors.push("blk.0.time_mix_lerp_fused.weight".to_string());
        }
        if matches!(loader, NormalLoaderType::Rwkv7 | NormalLoaderType::Arwkv) {
            insert_u32(&mut metadata, architecture, "wkv.head_size", 64);
            for suffix in [
                "attention.decay_lora_rank",
                "attention.iclr_lora_rank",
                "attention.value_residual_mix_lora_rank",
                "attention.gate_lora_rank",
            ] {
                insert_u32(&mut metadata, architecture, suffix, 32);
            }
            tensors.push("blk.0.time_mix_lerp_fused.weight".to_string());
        }
        if matches!(loader, NormalLoaderType::GlmLoop) {
            insert_u32(&mut metadata, architecture, "loop.start", 1);
            insert_u32(&mut metadata, architecture, "loop.end", 3);
            insert_u32(&mut metadata, architecture, "loop.count", 2);
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 64);
        }

        if matches!(
            loader,
            NormalLoaderType::Qwen3Next
                | NormalLoaderType::Qwen3_5
                | NormalLoaderType::Qwen3_5Moe
                | NormalLoaderType::Qwen4Exp
                | NormalLoaderType::CloverMoe
        ) {
            insert_u32(&mut metadata, architecture, "full_attention_interval", 4);
            tensors.extend(
                ["blk.1.ssm_a.weight", "blk.1.ssm_conv1d.weight"]
                    .into_iter()
                    .map(str::to_string),
            );
            if architecture == CanonicalGgufArchitecture::Qwen4Exp {
                insert_u32(&mut metadata, architecture, "hyper_connection.count", 4);
                insert_u32(&mut metadata, architecture, "hyper_connection.low_rank", 32);
            }
            if matches!(
                architecture,
                CanonicalGgufArchitecture::Qwen35Moe
                    | CanonicalGgufArchitecture::Qwen4Exp
                    | CanonicalGgufArchitecture::CloverMoe
            ) {
                tensors.extend(
                    ["blk.1.ssm_alpha.weight", "blk.1.ssm_beta.weight"]
                        .into_iter()
                        .map(str::to_string),
                );
            }
            if architecture == CanonicalGgufArchitecture::CloverMoe {
                insert_u32(&mut metadata, architecture, "expert_shared_count", 1);
            }
            if matches!(
                architecture,
                CanonicalGgufArchitecture::Qwen35
                    | CanonicalGgufArchitecture::Qwen35Moe
                    | CanonicalGgufArchitecture::Qwen4Exp
            ) {
                insert_u32_array(
                    &mut metadata,
                    architecture,
                    "rope.dimension_sections",
                    &[11, 11, 10, 0],
                );
                tensors.extend(
                    ["blk.1.ssm_alpha.weight", "blk.1.ssm_beta.weight"]
                        .into_iter()
                        .map(str::to_string),
                );
            }
        }

        if matches!(loader, NormalLoaderType::Lfm3) {
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 32);
            insert_u32(&mut metadata, architecture, "rope.dimension_count", 64);
            insert_f32(&mut metadata, architecture, "rope.freq_base_swa", 10_000.0);
            metadata.insert(
                format!("{architecture}.attention.sliding_window_pattern"),
                GgufValue::Array(
                    [false, false, true, false]
                        .into_iter()
                        .map(GgufValue::Bool)
                        .collect(),
                ),
            );
            tensors.extend(
                ["rope_freqs.weight", "blk.0.post_attention_norm.weight"]
                    .into_iter()
                    .map(str::to_string),
            );
        }

        if matches!(
            loader,
            NormalLoaderType::Lfm2 | NormalLoaderType::Lfm3 | NormalLoaderType::Lfm2Moe
        ) {
            if !matches!(loader, NormalLoaderType::Lfm3) {
                tensors.retain(|tensor| tensor != "output_norm.weight");
            }
            insert_u32_array(
                &mut metadata,
                architecture,
                "attention.head_count_kv",
                &[4, 0, 4, 0],
            );
            insert_u32(&mut metadata, architecture, "shortconv.l_cache", 3);
            tensors.extend(
                [
                    "blk.1.shortconv.conv.weight",
                    "blk.1.shortconv.in_proj.weight",
                ]
                .into_iter()
                .map(str::to_string),
            );
        }

        if matches!(loader, NormalLoaderType::Gemma2 | NormalLoaderType::GptOss) {
            insert_u32(
                &mut metadata,
                architecture,
                "attention.sliding_window",
                1_024,
            );
        }

        if matches!(loader, NormalLoaderType::MimoV2) {
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 128);
            insert_u32(&mut metadata, architecture, "attention.value_length", 32);
            for (key, values) in [
                ("attention.sliding_window_pattern", [0, 1, 1, 0]),
                ("attention.head_count_kv", [1, 2, 2, 1]),
            ] {
                insert_u32_array(&mut metadata, architecture, key, &values);
            }
        }
        if matches!(loader, NormalLoaderType::Step3p5) {
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 512);
            let heads = [8, 12, 12, 12];
            insert_u32_array(&mut metadata, architecture, "attention.head_count", &heads);
            let pattern = [false, true, true, true].map(GgufValue::Bool);
            metadata.insert(
                format!("{}.attention.sliding_window_pattern", architecture.as_str()),
                GgufValue::Array(pattern.to_vec()),
            );
        }

        if matches!(
            loader,
            NormalLoaderType::HunYuanMoEV1 | NormalLoaderType::Hy3
        ) {
            tensors.push("blk.1.ffn_gate_shexp.weight".to_string());
        }

        if matches!(loader, NormalLoaderType::DeepSeekV4) {
            insert_u32(&mut metadata, architecture, "attention.head_count_kv", 1);
            insert_u32(&mut metadata, architecture, "attention.key_length", 64);
            insert_u32(&mut metadata, architecture, "rope.dimension_count", 16);
            insert_u32(&mut metadata, architecture, "attention.q_lora_rank", 32);
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 16);
            insert_u32(
                &mut metadata,
                architecture,
                "attention.output_group_count",
                2,
            );
            insert_u32(
                &mut metadata,
                architecture,
                "attention.output_lora_rank",
                32,
            );
            insert_f32(
                &mut metadata,
                architecture,
                "attention.compress_rope_freq_base",
                160_000.0,
            );
            insert_u32(&mut metadata, architecture, "hyper_connection.count", 4);
            insert_u32(
                &mut metadata,
                architecture,
                "hyper_connection.sinkhorn_iterations",
                20,
            );
            insert_f32(
                &mut metadata,
                architecture,
                "hyper_connection.epsilon",
                1e-6,
            );
            insert_u32(&mut metadata, architecture, "hash_layer_count", 1);
            insert_u32(&mut metadata, architecture, "expert_shared_count", 1);
            insert_f32(&mut metadata, architecture, "expert_weights_scale", 1.5);
            insert_bool(&mut metadata, architecture, "expert_weights_norm", true);
            insert_u32(&mut metadata, architecture, "expert_gating_func", 4);
            insert_f32(&mut metadata, architecture, "swiglu_clamp_exp", 10.0);
            insert_u32(
                &mut metadata,
                architecture,
                "attention.indexer.head_count",
                4,
            );
            insert_u32(
                &mut metadata,
                architecture,
                "attention.indexer.key_length",
                32,
            );
            insert_u32(&mut metadata, architecture, "attention.indexer.top_k", 16);
            metadata.insert(
                format!("{}.attention.compress_ratios", architecture.as_str()),
                GgufValue::Array([0u32, 4, 128, 4].into_iter().map(GgufValue::U32).collect()),
            );
            tensors.extend(
                [
                    "blk.0.hc_attn_fn.weight",
                    "blk.0.attn_output_a.weight",
                    "blk.0.attn_output_b.weight",
                    "blk.0.attn_sinks.weight",
                ]
                .into_iter()
                .map(str::to_string),
            );
        }

        if matches!(loader, NormalLoaderType::Inkling2Loop) {
            for (suffix, value) in [
                ("vocab_size_unpadded", 31_000),
                ("shortconv.l_cache", 4),
                ("attn_res.block_size", 2),
                ("loop.start", 2),
                ("loop.end", 4),
                ("loop.count", 3),
                ("loop.gate_rank", 64),
                ("attention.relative_length", 16),
                ("attention.relative_extent", 1_024),
                ("attention.log_scale_floor", 8_192),
                ("attention.sliding_window", 1_024),
                ("expert_count", 8),
                ("expert_used_count", 2),
                ("expert_feed_forward_length", 512),
            ] {
                insert_u32(&mut metadata, architecture, suffix, value);
            }
            for (suffix, value) in [
                ("attention.log_scale_alpha", 0.1),
                ("attention.qk_clip", 22.6),
                ("attention.relative_clip", 8.0),
                ("final_logit_softcapping", 30.0),
                ("activation.situ_beta", 4.0),
                ("activation.situ_linear_beta", 25.0),
                ("expert_weights_scale", 8.0),
            ] {
                insert_f32(&mut metadata, architecture, suffix, value);
            }
            insert_bool(&mut metadata, architecture, "loop.varying", false);
            metadata.insert(
                format!("{}.attention.sliding_window_pattern", architecture.as_str()),
                GgufValue::Array(
                    [true, false, true, false]
                        .into_iter()
                        .map(GgufValue::Bool)
                        .collect(),
                ),
            );
            tensors.extend(
                ["blk.0.attn_rel_bias.weight", "blk.2.loop_msg_query.weight"]
                    .into_iter()
                    .map(str::to_string),
            );
        }

        if matches!(loader, NormalLoaderType::Maple) {
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 128);
            for (suffix, value) in [
                (
                    "attention.sliding_window_pattern",
                    vec![GgufValue::Bool(true); 4],
                ),
                ("swiglu_clamp_exp", vec![GgufValue::F32(7.0); 4]),
            ] {
                metadata.insert(
                    format!("{}.{suffix}", architecture.as_str()),
                    GgufValue::Array(value),
                );
            }
        }

        if matches!(
            loader,
            NormalLoaderType::GraniteSwa | NormalLoaderType::GraniteMoeSwa | NormalLoaderType::Beam
        ) {
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 128);
            metadata.insert(
                format!("{}.attention.sliding_window_pattern", architecture.as_str()),
                GgufValue::Array(
                    [false, true, true, true]
                        .into_iter()
                        .map(GgufValue::Bool)
                        .collect(),
                ),
            );
        }

        (metadata, tensors)
    }

    fn gguf_loaders() -> impl Iterator<Item = NormalLoaderType> {
        NormalLoaderType::iter().filter(|loader| !LOADERS_WITHOUT_GGUF.contains(loader))
    }

    fn default_fixture(
        loader: &NormalLoaderType,
    ) -> (
        CanonicalGgufArchitecture,
        HashMap<String, GgufValue>,
        Vec<String>,
    ) {
        let architecture = registry_adapter(loader).unwrap().architectures[0];
        let (metadata, tensors) = fixture(loader, architecture);
        (architecture, metadata, tensors)
    }

    fn assert_deserializes<T>(
        loader: &NormalLoaderType,
        config: JsonValue,
        from_json: fn(&str) -> serde_json::Result<T>,
    ) {
        if let Err(error) = from_json(&config.to_string()) {
            panic!("synthesized `{loader}` config did not deserialize: {error}\n{config:#}");
        }
    }

    fn assert_native_config_deserializes(loader: &NormalLoaderType, config: JsonValue) {
        match loader {
            NormalLoaderType::Mistral => {
                assert_deserializes(loader, config, models::mistral::Config::from_json)
            }
            NormalLoaderType::Gemma => {
                assert_deserializes(loader, config, models::gemma::Config::from_json)
            }
            NormalLoaderType::Mixtral => {
                assert_deserializes(loader, config, models::mixtral::Config::from_json)
            }
            NormalLoaderType::Llama => {
                assert_deserializes(loader, config, models::llama::Config::from_json)
            }
            NormalLoaderType::Phi2 => {
                assert_deserializes(loader, config, models::phi2::Config::from_json)
            }
            NormalLoaderType::Phi3 => {
                assert_deserializes(loader, config, models::phi3::Config::from_json)
            }
            NormalLoaderType::Qwen2 => {
                assert_deserializes(loader, config, models::qwen2::Config::from_json)
            }
            NormalLoaderType::Gemma2 => {
                assert_deserializes(loader, config, models::gemma2::Config::from_json)
            }
            NormalLoaderType::Starcoder2 => {
                assert_deserializes(loader, config, models::starcoder2::Config::from_json)
            }
            NormalLoaderType::Phi3_5MoE => {
                assert_deserializes(loader, config, models::phi3_5_moe::Config::from_json)
            }
            NormalLoaderType::DeepSeekV2
            | NormalLoaderType::DeepSeekV3
            | NormalLoaderType::DeepSeekV32 => {
                assert_deserializes(loader, config, models::deepseek::DeepSeekConfig::from_json)
            }
            NormalLoaderType::Mistral4 => {
                assert_deserializes(loader, config, models::mistral4::Mistral4Config::from_json)
            }
            NormalLoaderType::MistralLarge4 => assert_deserializes(
                loader,
                config,
                models::mistral_large4::MistralLarge4Config::from_json,
            ),
            NormalLoaderType::Hy4 => {
                assert_deserializes(loader, config, models::hy4::Config::from_json)
            }
            NormalLoaderType::Hy4Flash => {
                assert_deserializes(loader, config, models::hy4_flash::Config::from_json)
            }
            NormalLoaderType::Xing4_0 => {
                assert_deserializes(loader, config, models::xing4_0::Xing4_0Config::from_json)
            }
            NormalLoaderType::BailingMoeV3 => assert_deserializes(
                loader,
                config,
                models::bailing_moe_v3::BailingMoeV3Config::from_json,
            ),
            NormalLoaderType::Dots1 => {
                assert_deserializes(loader, config, models::dots::Dots1Config::from_json)
            }
            NormalLoaderType::Dots3Note => assert_deserializes(
                loader,
                config,
                models::dots3_note::Dots3NoteConfig::from_json,
            ),
            NormalLoaderType::DeepSeekV4 => assert_deserializes(
                loader,
                config,
                models::deepseek_v4::DeepseekV4Config::from_json,
            ),
            NormalLoaderType::Qwen3 => {
                assert_deserializes(loader, config, models::qwen3::Config::from_json)
            }
            NormalLoaderType::GLM4 => {
                assert_deserializes(loader, config, models::glm4::Config::from_json)
            }
            NormalLoaderType::GLM4MoeLite => assert_deserializes(
                loader,
                config,
                models::glm4_moe_lite::Glm4MoeLiteConfig::from_json,
            ),
            NormalLoaderType::GLM4Moe => {
                assert_deserializes(loader, config, models::glm4_moe::Glm4MoeConfig::from_json)
            }
            NormalLoaderType::GlmMoeDsa => assert_deserializes(
                loader,
                config,
                models::glm_moe_dsa::GlmMoeDsaConfig::from_json,
            ),
            NormalLoaderType::GlmLoop => {
                assert_deserializes(loader, config, models::glm_loop::GlmLoopConfig::from_json)
            }
            NormalLoaderType::Qwen => {
                assert_deserializes(loader, config, models::qwen1::Config::from_json)
            }
            NormalLoaderType::Qwen2Moe => {
                assert_deserializes(loader, config, models::qwen2_moe::Config::from_json)
            }
            NormalLoaderType::Qwen3Moe => {
                assert_deserializes(loader, config, models::qwen3_moe::Config::from_json)
            }
            NormalLoaderType::SmolLm3 => {
                assert_deserializes(loader, config, models::smollm3::Config::from_json)
            }
            NormalLoaderType::GraniteMoeHybrid
            | NormalLoaderType::Granite
            | NormalLoaderType::GraniteMoe
            | NormalLoaderType::GraniteMoeShared
            | NormalLoaderType::GraniteSwa
            | NormalLoaderType::GraniteMoeSwa => {
                assert_deserializes(loader, config, models::granite::Config::from_json)
            }
            NormalLoaderType::NemotronH | NormalLoaderType::NemotronHPuzzle => {
                assert_deserializes(loader, config, models::nemotron_h::Config::from_json)
            }
            NormalLoaderType::FalconH1 => {
                assert_deserializes(loader, config, models::falcon_h1::Config::from_json)
            }
            NormalLoaderType::Mamba2 => {
                assert_deserializes(loader, config, models::mamba2::Config::from_json)
            }
            NormalLoaderType::Mamba | NormalLoaderType::FalconMamba => {
                assert_deserializes(loader, config, models::mamba::Config::from_json)
            }
            NormalLoaderType::Jamba => {
                assert_deserializes(loader, config, models::jamba::Config::from_json)
            }
            NormalLoaderType::Rwkv7 => {
                assert_deserializes(loader, config, models::rwkv7::Config::from_json)
            }
            NormalLoaderType::Rwkv6 => {
                assert_deserializes(loader, config, models::rwkv6::Config::from_json)
            }
            NormalLoaderType::Arwkv => {
                assert_deserializes(loader, config, models::rwkv_hybrid::ArwkvConfig::from_json)
            }
            NormalLoaderType::Qrwkv6 => {
                assert_deserializes(loader, config, models::rwkv_hybrid::Qrwkv6Config::from_json)
            }
            NormalLoaderType::KimiLinear => {
                assert_deserializes(loader, config, models::kimi_linear::Config::from_json)
            }
            NormalLoaderType::Raon1Mini => {
                assert_deserializes(loader, config, models::raon1_mini::Config::from_json)
            }
            NormalLoaderType::KimiK3 => {
                assert_deserializes(loader, config, models::kimi_k3::Config::from_json)
            }
            NormalLoaderType::NemoChonk => {
                use inference_models_deepseek::nemochonk::config::Config;
                let read = Config::from_json(&config.to_string()).unwrap();
                assert_eq!(read.hybrid_layer_pattern, "M-*ME*E");
            }
            NormalLoaderType::Glm5Next => assert_deserializes(
                loader,
                config,
                inference_models_deepseek::glm5_next::Config::from_json,
            ),
            NormalLoaderType::GptOss => {
                assert_deserializes(loader, config, models::gpt_oss::Config::from_json)
            }
            NormalLoaderType::HunYuanDenseV1 => {
                assert_deserializes(loader, config, models::hunyuan_v1_dense::Config::from_json)
            }
            NormalLoaderType::Hy3 => {
                assert_deserializes(loader, config, models::hy3::Config::from_json)
            }
            NormalLoaderType::HunYuanMoEV1 => {
                assert_deserializes(loader, config, models::hunyuan_v1_moe::Config::from_json)
            }
            NormalLoaderType::Qwen3Next => {
                assert_deserializes(loader, config, models::qwen3_next::Config::from_json)
            }
            NormalLoaderType::Qwen3_5
            | NormalLoaderType::Qwen3_5Moe
            | NormalLoaderType::Qwen4Exp
            | NormalLoaderType::CloverMoe => assert_deserializes(
                loader,
                config,
                inference_models_qwen::qwen3_5::TextConfig::from_json,
            ),
            NormalLoaderType::Lfm2 | NormalLoaderType::Lfm3 | NormalLoaderType::Lfm2Moe => {
                assert_deserializes(loader, config, models::lfm2::Config::from_json)
            }
            NormalLoaderType::Inkling2Loop => {
                assert_deserializes(loader, config, models::inkling2::Config::from_json)
            }
            NormalLoaderType::Olmo => {
                assert_deserializes(loader, config, models::olmo::OlmoConfig::from_json)
            }
            NormalLoaderType::Olmo2 | NormalLoaderType::Olmo3 => {
                assert_deserializes(loader, config, models::olmo::Olmo2Config::from_json)
            }
            NormalLoaderType::Ernie4_5 => {
                assert_deserializes(loader, config, models::ernie4_5::Config::from_json)
            }
            NormalLoaderType::Ernie4_5Moe => {
                assert_deserializes(loader, config, models::ernie4_5::MoeConfig::from_json)
            }
            NormalLoaderType::Olmoe => {
                assert_deserializes(loader, config, models::olmo::OlmoeConfig::from_json)
            }
            NormalLoaderType::SeedOss => {
                assert_deserializes(loader, config, models::seed_oss::Config::from_json)
            }
            NormalLoaderType::Cohere | NormalLoaderType::Cohere2 | NormalLoaderType::Cohere2Moe => {
                assert_deserializes(loader, config, models::cohere::CohereConfig::from_json)
            }
            NormalLoaderType::Step3p5 => {
                assert_deserializes(loader, config, models::step3p5::Step3p5Config::from_json)
            }
            NormalLoaderType::MimoV2 => {
                assert_deserializes(loader, config, models::mimo_v2::MimoV2Config::from_json)
            }
            NormalLoaderType::InternLm2 | NormalLoaderType::InternLm3 => assert_deserializes(
                loader,
                config,
                inference_nn::decoder::internlm::Config::from_json,
            ),
            NormalLoaderType::Llada => {
                assert_deserializes(loader, config, models::llada::LladaConfig::from_json)
            }
            NormalLoaderType::Dream => {
                assert_deserializes(loader, config, models::dream::DreamConfig::from_json)
            }
            NormalLoaderType::LladaMoe => {
                assert_deserializes(loader, config, models::llada_moe::LladaMoeConfig::from_json)
            }
            NormalLoaderType::Rnd1 => {
                assert_deserializes(loader, config, models::rnd1::Rnd1Config::from_json)
            }
            NormalLoaderType::Chameleon => assert_deserializes(
                loader,
                config,
                models::chameleon::ChameleonConfig::from_json,
            ),
            NormalLoaderType::Afmoe => {
                assert_deserializes(loader, config, models::afmoe::AfmoeConfig::from_json)
            }
            NormalLoaderType::Spark2_5 => {
                assert_deserializes(loader, config, models::spark2_5::Spark2_5Config::from_json)
            }
            NormalLoaderType::SmallThinker => assert_deserializes(
                loader,
                config,
                models::smallthinker::SmallThinkerConfig::from_json,
            ),
            NormalLoaderType::GroveMoe => {
                assert_deserializes(loader, config, models::grove_moe::GroveMoeConfig::from_json)
            }
            NormalLoaderType::Gpt2 => {
                assert_deserializes(loader, config, models::gpt2::Gpt2Config::from_json)
            }
            NormalLoaderType::Bloom => {
                assert_deserializes(loader, config, models::bloom::BloomConfig::from_json)
            }
            NormalLoaderType::Mpt => {
                assert_deserializes(loader, config, models::mpt::MptConfig::from_json)
            }
            NormalLoaderType::Falcon => {
                assert_deserializes(loader, config, models::falcon::FalconConfig::from_json)
            }
            NormalLoaderType::BigCode => {
                assert_deserializes(loader, config, models::bigcode::BigCodeConfig::from_json)
            }
            NormalLoaderType::StableLm => {
                assert_deserializes(loader, config, models::stablelm::StableLmConfig::from_json)
            }
            NormalLoaderType::Xverse => {
                assert_deserializes(loader, config, models::xverse::XverseConfig::from_json)
            }
            NormalLoaderType::Orion => {
                assert_deserializes(loader, config, models::stablelm::OrionConfig::from_json)
            }
            NormalLoaderType::Grok => {
                assert_deserializes(loader, config, models::grok::GrokConfig::from_json)
            }
            NormalLoaderType::Nemotron => {
                assert_deserializes(loader, config, models::nemotron::NemotronConfig::from_json)
            }
            NormalLoaderType::Dbrx => {
                assert_deserializes(loader, config, models::dbrx::DbrxConfig::from_json)
            }
            NormalLoaderType::Arctic => {
                assert_deserializes(loader, config, models::arctic::ArcticConfig::from_json)
            }
            NormalLoaderType::Talkie => {
                assert_deserializes(loader, config, models::talkie::TalkieConfig::from_json)
            }
            NormalLoaderType::OpenElm => {
                assert_deserializes(loader, config, models::openelm::OpenElmConfig::from_json)
            }
            NormalLoaderType::Deci => {
                assert_deserializes(loader, config, models::deci::DeciConfig::from_json)
            }
            NormalLoaderType::Plm => {
                assert_deserializes(loader, config, models::plm::PlmConfig::from_json)
            }
            NormalLoaderType::HrmText => {
                assert_deserializes(loader, config, models::hrm_text::HrmTextConfig::from_json)
            }
            NormalLoaderType::Maincoder => assert_deserializes(
                loader,
                config,
                models::maincoder::MaincoderConfig::from_json,
            ),
            NormalLoaderType::MaionCoder => assert_deserializes(
                loader,
                config,
                models::maion_coder::MaionCoderConfig::from_json,
            ),
            NormalLoaderType::MiniCpm5Moe => assert_deserializes(
                loader,
                config,
                models::minicpm5_moe::MiniCpm5MoeConfig::from_json,
            ),
            NormalLoaderType::DomynEdge => assert_deserializes(
                loader,
                config,
                models::domyn_edge::DomynEdgeConfig::from_json,
            ),
            NormalLoaderType::ChatGlm => {
                assert_deserializes(loader, config, models::chatglm::ChatGlmConfig::from_json)
            }
            NormalLoaderType::Refact => {
                assert_deserializes(loader, config, models::refact::RefactConfig::from_json)
            }
            NormalLoaderType::Baichuan => {
                assert_deserializes(loader, config, models::baichuan::BaichuanConfig::from_json)
            }
            NormalLoaderType::GptNeoX => {
                assert_deserializes(loader, config, models::gpt_neox::GptNeoXConfig::from_json)
            }
            NormalLoaderType::Flint => {
                assert_deserializes(loader, config, models::flint::FlintConfig::from_json)
            }
            NormalLoaderType::Mellum => {
                assert_deserializes(loader, config, models::mellum::MellumConfig::from_json)
            }
            NormalLoaderType::Aion => {
                assert_deserializes(loader, config, models::aion::AionConfig::from_json)
            }
            NormalLoaderType::Ricursive => assert_deserializes(
                loader,
                config,
                models::ricursive::RicursiveConfig::from_json,
            ),
            NormalLoaderType::Metis16 => {
                assert_deserializes(loader, config, models::metis::MetisConfig::from_json)
            }
            NormalLoaderType::Limite => {
                assert_deserializes(loader, config, models::limite::LimiteConfig::from_json)
            }
            NormalLoaderType::Quark => {
                assert_deserializes(loader, config, models::quark::QuarkConfig::from_json)
            }
            NormalLoaderType::Zaya1 => {
                assert_deserializes(loader, config, models::zaya1::Zaya1Config::from_json)
            }
            NormalLoaderType::Ergo => {
                assert_deserializes(loader, config, models::ergo::ErgoConfig::from_json)
            }
            NormalLoaderType::K2Horizon => assert_deserializes(
                loader,
                config,
                models::k2_horizon::K2HorizonConfig::from_json,
            ),
            NormalLoaderType::Arcee => {
                assert_deserializes(loader, config, models::arcee::ArceeConfig::from_json)
            }
            NormalLoaderType::Apertus => {
                assert_deserializes(loader, config, models::apertus::ApertusConfig::from_json)
            }
            NormalLoaderType::Nanbeige => {
                assert_deserializes(loader, config, models::nanbeige::NanbeigeConfig::from_json)
            }
            NormalLoaderType::Jais2 => {
                assert_deserializes(loader, config, models::jais2::Jais2Config::from_json)
            }
            NormalLoaderType::Plamo => {
                assert_deserializes(loader, config, models::plamo::PlamoConfig::from_json)
            }
            NormalLoaderType::Plamo2 => {
                assert_deserializes(loader, config, models::plamo2::Config::from_json)
            }
            NormalLoaderType::Plamo3 => {
                assert_deserializes(loader, config, models::plamo3::Plamo3Config::from_json)
            }
            NormalLoaderType::Jais => {
                assert_deserializes(loader, config, models::jais::JaisConfig::from_json)
            }
            NormalLoaderType::Beam => {
                assert_deserializes(loader, config, models::beam::BeamConfig::from_json)
            }
            NormalLoaderType::Maple => {
                assert_deserializes(loader, config, models::maple::MapleConfig::from_json)
            }
            NormalLoaderType::BitNet => {
                assert_deserializes(loader, config, models::bitnet::BitNetConfig::from_json)
            }
            NormalLoaderType::MiniCpm => {
                assert_deserializes(loader, config, models::minicpm::MiniCpmConfig::from_json)
            }
            NormalLoaderType::MiniCpm3 => {
                assert_deserializes(loader, config, models::minicpm3::MiniCpm3Config::from_json)
            }
            NormalLoaderType::T5 => {
                assert_deserializes(loader, config, models::t5::T5Config::from_json)
            }
            NormalLoaderType::SarvamMla => assert_deserializes(
                loader,
                config,
                models::sarvam_mla::SarvamMlaConfig::from_json,
            ),
            NormalLoaderType::BailingMoe
            | NormalLoaderType::BailingMoeV2
            | NormalLoaderType::SarvamMoe => assert_deserializes(
                loader,
                config,
                models::bailing_moe::BailingMoeConfig::from_json,
            ),
            NormalLoaderType::Exaone4 => {
                assert_deserializes(loader, config, models::exaone4::Config::from_json)
            }
            NormalLoaderType::Exaone => {
                assert_deserializes(loader, config, models::exaone::Config::from_json)
            }
            NormalLoaderType::ExaoneMoe => {
                assert_deserializes(loader, config, models::exaone_moe::Config::from_json)
            }
            NormalLoaderType::Minimax01 => {
                assert_deserializes(loader, config, models::minimax_01::Config::from_json)
            }
            NormalLoaderType::MinimaxM2 => {
                assert_deserializes(loader, config, models::minimax_m2::Config::from_json)
            }
            NormalLoaderType::MinimaxM3 => {
                assert_deserializes(loader, config, models::minimax_m3::Config::from_json)
            }
        }
    }

    #[test]
    fn a_nemochonk_head_from_its_own_file_drafts() {
        let loader = NormalLoaderType::NemoChonk;
        let (architecture, mut metadata, tensors) = default_fixture(&loader);
        insert_u32(&mut metadata, architecture, "block_count", 5);
        insert_u32(&mut metadata, architecture, "nextn_predict_layers", 1);
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert_eq!(config["mtp"]["n_layers"], 1);
        assert_native_config_deserializes(&loader, config);
    }

    #[test]
    fn a_t5_gguf_tells_its_family_by_its_tensors() {
        let read = |extra: &[&str]| {
            let (metadata, mut tensors) =
                fixture(&NormalLoaderType::T5, CanonicalGgufArchitecture::T5);
            tensors.extend(extra.iter().map(ToString::to_string));
            let config =
                synthesize_normal_config(&NormalLoaderType::T5, &metadata, &tensors).unwrap();
            inference_models_other::t5::T5Config::from_json(&config).unwrap()
        };
        let (gate, head) = ("enc.blk.0.ffn_gate.weight", "output.weight");
        for (extra, gated, scaled) in [(vec![], false, true), (vec![gate, head], true, false)] {
            let config = read(&extra);
            assert_eq!(config.is_gated(), gated, "{extra:?}");
            assert_eq!(config.output_scale().is_some(), scaled, "{extra:?}");
        }
    }

    #[test]
    fn config_builder_registry_is_exhaustive() {
        assert_eq!(NORMAL_MODEL_ADAPTERS.len(), NORMAL_CONFIG_BUILDERS.len());

        let mut builders = HashSet::new();
        for builder in NORMAL_CONFIG_BUILDERS {
            assert!(builders.insert(builder.loader.to_string()));
            assert!(registry_adapter(&builder.loader).is_some());
        }
        for loader in gguf_loaders() {
            assert!(builder_for(&loader).is_some(), "{loader}");
            assert!(builders.contains(&loader.to_string()), "{loader}");
        }
    }

    #[test]
    fn every_loader_synthesizes_a_native_config() {
        let failed = |loader: &NormalLoaderType| {
            let checked = std::panic::catch_unwind(|| check_native_config(loader));
            checked.is_err()
        };
        let failed = gguf_loaders()
            .filter(failed)
            .map(|loader| loader.to_string())
            .collect::<Vec<_>>();
        assert!(failed.is_empty(), "no native config for {failed:?}");
    }

    fn check_native_config(loader: &NormalLoaderType) {
        let (_, metadata, tensors) = default_fixture(loader);
        let config = synthesize_normal_config_value(loader, &metadata, &tensors)
            .unwrap_or_else(|error| panic!("failed to synthesize `{loader}` fixture: {error}"));
        assert_eq!(
            config["architectures"],
            json!([loader.causal_lm_name()]),
            "synthesized `{loader}` config is not auto-loadable"
        );
        assert_eq!(config["model_type"], loader.model_type_name());
        assert_eq!(
            normal_loader_hint_from_external_config(&config.to_string()).unwrap(),
            Some(loader.clone())
        );
        assert_native_config_deserializes(loader, config);
    }

    #[test]
    fn qwen35moe_standalone_metadata_synthesizes_a_qwen35_moe_text_config() {
        let loader = NormalLoaderType::Qwen3_5Moe;
        let architecture = CanonicalGgufArchitecture::Qwen35Moe;
        let (mut metadata, tensors) = fixture(&loader, architecture);
        metadata.remove(&format!("{}.feed_forward_length", architecture.as_str()));
        insert_u32(&mut metadata, architecture, "attention.key_length", 256);
        insert_u32(&mut metadata, architecture, "rope.dimension_count", 64);
        insert_u32(&mut metadata, architecture, "ssm.state_size", 128);
        insert_u32(&mut metadata, architecture, "ssm.group_count", 16);
        insert_u32(&mut metadata, architecture, "ssm.time_step_rank", 32);
        insert_u32(&mut metadata, architecture, "ssm.inner_size", 4_096);

        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert_eq!(config["intermediate_size"], 512);
        assert_eq!(config["head_dim"], 256);
        assert_eq!(config["rope_parameters"]["partial_rotary_factor"], 0.25);
        assert_eq!(config["num_experts"], 8);
        assert_eq!(config[GDN_V_HEAD_LAYOUT_CONFIG_KEY], "tiled");
        assert_eq!(config["architectures"][0], "Qwen3_5MoeForCausalLM");
        let native =
            inference_models_qwen::qwen3_5::TextConfig::from_json(&config.to_string()).unwrap();
        native.check_experts(true).unwrap();
        assert_native_config_deserializes(&loader, config);
    }

    #[test]
    fn qwen35_standalone_metadata_synthesizes_dense_text_config() {
        let loader = NormalLoaderType::Qwen3_5;
        let architecture = CanonicalGgufArchitecture::Qwen35;
        let (mut metadata, tensors) = fixture(&loader, architecture);
        insert_u32(&mut metadata, architecture, "vocab_size", 248_320);
        insert_u32(&mut metadata, architecture, "context_length", 262_144);
        insert_u32(&mut metadata, architecture, "embedding_length", 2_560);
        insert_u32(&mut metadata, architecture, "feed_forward_length", 9_216);
        insert_u32(&mut metadata, architecture, "block_count", 32);
        insert_u32(&mut metadata, architecture, "attention.head_count", 16);
        insert_u32(&mut metadata, architecture, "attention.head_count_kv", 4);
        insert_u32(&mut metadata, architecture, "attention.key_length", 256);
        insert_u32(&mut metadata, architecture, "attention.value_length", 256);
        insert_f32(
            &mut metadata,
            architecture,
            "attention.layer_norm_rms_epsilon",
            1e-6,
        );
        insert_u32(&mut metadata, architecture, "rope.dimension_count", 64);
        insert_f32(&mut metadata, architecture, "rope.freq_base", 10_000_000.0);
        insert_u32(&mut metadata, architecture, "ssm.state_size", 128);
        insert_u32(&mut metadata, architecture, "ssm.group_count", 16);
        insert_u32(&mut metadata, architecture, "ssm.time_step_rank", 32);
        insert_u32(&mut metadata, architecture, "ssm.inner_size", 4_096);

        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert_eq!(config["vocab_size"], 248_320);
        assert_eq!(config["hidden_size"], 2_560);
        assert_eq!(config["intermediate_size"], 9_216);
        assert_eq!(config["num_hidden_layers"], 32);
        assert_eq!(config["head_dim"], 256);
        assert_eq!(config["rope_parameters"]["partial_rotary_factor"], 0.25);
        assert_eq!(
            config["rope_parameters"]["mrope_section"],
            json!([11, 11, 10])
        );
        assert_eq!(config[GDN_V_HEAD_LAYOUT_CONFIG_KEY], "tiled");
        let native =
            inference_models_qwen::qwen3_5::TextConfig::from_json(&config.to_string()).unwrap();
        assert_eq!(
            inference_nn::gdn::GdnConfig::v_head_layout(&native),
            inference_nn::gdn::GdnVHeadLayout::Tiled
        );
        assert!(native.is_causal);
        assert_native_config_deserializes(&loader, config);

        // a decision checkpoint's full-attention layers read the prompt bidirectionally
        insert_bool(&mut metadata, architecture, "attention.causal", false);
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        let native =
            inference_models_qwen::qwen3_5::TextConfig::from_json(&config.to_string()).unwrap();
        assert!(!native.is_causal);
        assert_eq!(native.decision_head_size, None);

        insert_u32(&mut metadata, architecture, "embedding_length_out", 512);
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        let native =
            inference_models_qwen::qwen3_5::TextConfig::from_json(&config.to_string()).unwrap();
        assert_eq!(native.decision_head_size, Some(512));
    }

    #[test]
    fn qwen35_rejects_invalid_hybrid_and_mrope_metadata() {
        let loader = NormalLoaderType::Qwen3_5;
        let architecture = CanonicalGgufArchitecture::Qwen35;
        let (mut metadata, tensors) = fixture(&loader, architecture);
        insert_u32(&mut metadata, architecture, "full_attention_interval", 0);
        let error = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap_err();
        assert!(error.to_string().contains("full attention interval"));

        insert_u32(&mut metadata, architecture, "full_attention_interval", 4);
        insert_u32_array(
            &mut metadata,
            architecture,
            "rope.dimension_sections",
            &[11, 0, 21, 0],
        );
        let error = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap_err();
        assert!(error.to_string().contains("three non-zero MRoPE sections"));

        insert_u32_array(
            &mut metadata,
            architecture,
            "rope.dimension_sections",
            &[11, 11, 10, 0],
        );
        insert_u32(&mut metadata, architecture, "ssm.group_count", 3);
        insert_u32(&mut metadata, architecture, "ssm.time_step_rank", 8);
        let error = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap_err();
        assert!(error.to_string().contains("incompatible GDN head counts"));
    }

    #[test]
    fn qwen4exp_layer_types_skip_the_mtp_blocks_ratio() {
        let loader = NormalLoaderType::Qwen4Exp;
        let architecture = CanonicalGgufArchitecture::Qwen4Exp;
        let (mut metadata, tensors) = fixture(&loader, architecture);
        insert_u32(&mut metadata, architecture, "block_count", 5);
        insert_u32(&mut metadata, architecture, "nextn_predict_layers", 1);
        insert_u32(
            &mut metadata,
            architecture,
            "attention.indexer.head_count",
            4,
        );
        insert_u32(
            &mut metadata,
            architecture,
            "attention.indexer.key_length",
            128,
        );
        insert_u32(&mut metadata, architecture, "attention.indexer.top_k", 2048);
        insert_u32_array(
            &mut metadata,
            architecture,
            "attention.compress_ratios",
            &[0, 0, 0, 4, 4],
        );
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert_eq!(
            config["layer_types"],
            json!([
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention"
            ])
        );
        assert_eq!(config["mtp_num_hidden_layers"], json!(1));
    }

    #[test]
    fn standalone_moe_normalization_defaults_match_native_models() {
        for (loader, architecture) in [
            (
                NormalLoaderType::Qwen3Moe,
                CanonicalGgufArchitecture::Qwen3Moe,
            ),
            (
                NormalLoaderType::Qwen3Next,
                CanonicalGgufArchitecture::Qwen3Next,
            ),
            (
                NormalLoaderType::Qwen3_5Moe,
                CanonicalGgufArchitecture::Qwen35Moe,
            ),
            (
                NormalLoaderType::GLM4Moe,
                CanonicalGgufArchitecture::Glm4Moe,
            ),
        ] {
            let (mut metadata, tensors) = fixture(&loader, architecture);
            metadata.remove(&format!("{}.expert_weights_norm", architecture.as_str()));

            let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
            assert_eq!(
                config["norm_topk_prob"], true,
                "{loader} with {architecture}"
            );
            assert_native_config_deserializes(&loader, config);
        }
    }

    #[test]
    fn llama_linear_rope_and_baked_factor_gate_are_explicit() {
        let loader = NormalLoaderType::Llama;
        let (architecture, mut metadata, mut tensors) = default_fixture(&loader);
        insert_string(&mut metadata, architecture, "rope.scaling.type", "linear");
        insert_f32(&mut metadata, architecture, "rope.scaling.factor", 2.0);
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert_eq!(config["rope_scaling"]["rope_type"], "linear");
        assert_eq!(config["rope_scaling"]["factor"], 2.0);
        assert_native_config_deserializes(&loader, config);

        tensors.push("rope_freqs.weight".to_string());
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert!(config["rope_scaling"].is_null());
        assert_native_config_deserializes(&loader, config);
    }

    #[test]
    fn llama_and_smollm3_keep_a_head_dim_apart_from_hidden_over_heads() {
        for loader in [NormalLoaderType::Llama, NormalLoaderType::SmolLm3] {
            let (architecture, mut metadata, tensors) = default_fixture(&loader);
            // 512 hidden over 8 heads would be 64
            insert_u32(&mut metadata, architecture, "attention.key_length", 128);
            insert_u32(&mut metadata, architecture, "rope.dimension_count", 128);
            let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
            assert_eq!(config["head_dim"], 128, "{loader:?}");
            assert_native_config_deserializes(&loader, config);

            insert_u32(&mut metadata, architecture, "rope.dimension_count", 64);
            let error = synthesize_normal_config_value(&loader, &metadata, &tensors)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("rope.dimension_count"),
                "{loader:?}: {error}"
            );
        }
    }

    #[test]
    fn granite_swa_configs_carry_sliding_and_nope_layers() {
        let loader = NormalLoaderType::GraniteSwa;
        let (architecture, mut metadata, tensors) = default_fixture(&loader);
        metadata.insert(
            format!("{}.attention.rope_pattern", architecture.as_str()),
            GgufValue::Array(
                [true, true, false, true]
                    .into_iter()
                    .map(GgufValue::Bool)
                    .collect(),
            ),
        );
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert_eq!(
            config["layer_types"],
            json!([
                "attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ])
        );
        assert_eq!(config["sliding_window"], json!(128));
        assert_eq!(config["no_rope_layers"], json!([1, 1, 0, 1]));
        assert_deserializes(&loader, config, models::granite::Config::from_json);
    }

    #[test]
    fn qwen_sliding_policies_preserve_layer_semantics() {
        let loader = NormalLoaderType::Qwen2;
        let (architecture, mut metadata, tensors) = default_fixture(&loader);
        insert_u32(
            &mut metadata,
            architecture,
            "attention.sliding_window",
            1_024,
        );
        metadata.insert(
            format!("{}.attention.sliding_window_pattern", architecture.as_str()),
            GgufValue::Array(
                [true, false, true, false]
                    .into_iter()
                    .map(GgufValue::Bool)
                    .collect(),
            ),
        );
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert_eq!(
            config["layer_types"],
            json!([
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention"
            ])
        );
        assert_native_config_deserializes(&loader, config);

        let qwen3 = NormalLoaderType::Qwen3;
        let (architecture, mut metadata, tensors) = default_fixture(&qwen3);
        insert_u32(
            &mut metadata,
            architecture,
            "attention.sliding_window",
            1_024,
        );
        let error = synthesize_normal_config_value(&qwen3, &metadata, &tensors).unwrap_err();
        assert!(error.to_string().contains("layer policy"));
    }

    #[test]
    fn exaone_sliding_patterns_cover_the_decoder_with_or_without_the_mtp_block() {
        let loader = NormalLoaderType::ExaoneMoe;
        let pattern = |sliding: &[bool]| {
            GgufValue::Array(sliding.iter().copied().map(GgufValue::Bool).collect())
        };
        for sliding in [
            &[true, true, true, false][..],
            &[true, true, true, false, true][..],
        ] {
            let (architecture, mut metadata, tensors) = default_fixture(&loader);
            insert_u32(&mut metadata, architecture, "block_count", 5);
            insert_u32(&mut metadata, architecture, "nextn_predict_layers", 1);
            insert_u32(&mut metadata, architecture, "attention.sliding_window", 128);
            metadata.insert(
                format!("{}.attention.sliding_window_pattern", architecture.as_str()),
                pattern(sliding),
            );
            let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
            assert_eq!(
                config["layer_types"],
                json!([
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention"
                ]),
                "a {}-entry pattern",
                sliding.len()
            );
        }
    }

    #[test]
    fn qwen_moe_inventory_marks_dense_layers() {
        let loader = NormalLoaderType::Qwen3Moe;
        let (_, metadata, tensors) = default_fixture(&loader);
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert_eq!(config["mlp_only_layers"], json!([0]));
        assert_eq!(config["num_experts"], 8);
        assert_eq!(config["num_experts_per_tok"], 2);
        assert_native_config_deserializes(&loader, config);
    }

    #[test]
    fn hybrid_ssm_and_shortconv_configs_preserve_layer_inventory() {
        let loader = NormalLoaderType::GraniteMoeHybrid;
        let architecture = CanonicalGgufArchitecture::GraniteHybrid;
        let (mut metadata, mut tensors) = fixture(&loader, architecture);
        insert_u32_array(
            &mut metadata,
            architecture,
            "attention.head_count_kv",
            &[4, 0, 4, 0],
        );
        insert_u32(&mut metadata, architecture, "expert_count", 8);
        insert_u32(&mut metadata, architecture, "expert_used_count", 2);
        tensors.extend(
            ["blk.1.ssm_a.weight", "blk.1.ssm_conv1d.weight"]
                .into_iter()
                .map(str::to_string),
        );
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert_eq!(
            config["layer_types"],
            json!(["attention", "mamba", "attention", "mamba"])
        );
        assert_eq!(config["mamba_d_head"], 128);
        assert_eq!(config["mamba_expand"], 2);
        assert_native_config_deserializes(&loader, config);

        let loader = NormalLoaderType::Lfm2;
        let (_, metadata, tensors) = default_fixture(&loader);
        assert!(!tensors.iter().any(|tensor| tensor == "output_norm.weight"));
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert_eq!(
            config["layer_types"],
            json!(["full_attention", "conv", "full_attention", "conv"])
        );
        assert_eq!(config["conv_L_cache"], 3);
        assert_native_config_deserializes(&loader, config);
    }

    // a Puzzle GGUF whose MTP head is two blocks after the stack (attention, then MoE), its per-layer arrays running
    // through them: the stack keeps its own experts and the head's come from its MoE block's entries
    #[test]
    fn a_two_block_puzzle_head_takes_its_experts_from_the_arrays_past_the_stack() {
        let loader = NormalLoaderType::NemotronHPuzzle;
        let (architecture, mut metadata, mut tensors) = default_fixture(&loader);
        insert_u32(&mut metadata, architecture, "block_count", 6);
        insert_u32(&mut metadata, architecture, "nextn_predict_layers", 2);
        insert_u32(&mut metadata, architecture, "expert_count", 8);
        insert_u32_array(
            &mut metadata,
            architecture,
            "expert_used_count",
            &[0, 2, 0, 3, 0, 6],
        );
        insert_u32_array(
            &mut metadata,
            architecture,
            "expert_feed_forward_length",
            &[0, 16, 0, 24, 0, 40],
        );
        tensors.extend(
            ["blk.4.attn_q.weight", "blk.5.ffn_gate_inp.weight"]
                .into_iter()
                .map(str::to_string),
        );
        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert_eq!(config["num_nextn_predict_layers"], 1);
        assert_eq!(
            config["mtp_block_configs"],
            json!([
                { "block_type": "attention" },
                { "block_type": "moe", "num_experts_per_tok": 6, "moe_intermediate_size": 40 },
            ])
        );
        assert_eq!(
            config["layers_block_type"].as_array().map(Vec::len),
            Some(4)
        );
        let parsed = models::nemotron_h::Config::from_json(&config.to_string()).unwrap();
        let head = parsed.moe_spec(models::nemotron_h::MTP_LAYER);
        assert_eq!((head.top_k, head.intermediate_size), (6, 40));
        assert_native_config_deserializes(&loader, config);
    }

    #[test]
    fn missing_ssm_and_shortconv_semantics_are_actionable() {
        let loader = NormalLoaderType::Qwen3Next;
        let (architecture, mut metadata, tensors) = default_fixture(&loader);
        metadata.remove(&format!("{}.ssm.time_step_rank", architecture.as_str()));
        let error = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap_err();
        assert!(error.to_string().contains("ssm.time_step_rank"));
        assert!(error.to_string().contains("original Hugging Face config"));

        let loader = NormalLoaderType::Lfm2;
        let (architecture, mut metadata, tensors) = default_fixture(&loader);
        metadata.remove(&format!("{}.shortconv.l_cache", architecture.as_str()));
        let error = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap_err();
        assert!(error.to_string().contains("shortconv.l_cache"));
    }

    #[test]
    fn external_flat_configs_are_preserved_for_every_loader() {
        let mut architectures = HashSet::new();
        for (index, loader) in gguf_loaders().enumerate() {
            let model_architecture = loader.causal_lm_name();
            assert!(architectures.insert(model_architecture));
            let raw_value = json!({
                "architectures": [model_architecture],
                "sentinel": index,
            });
            let raw = raw_value.to_string();
            assert_eq!(
                normal_loader_hint_from_external_config(&raw).unwrap(),
                Some(loader.clone())
            );
            let gguf_architecture = registry_adapter(&loader).unwrap().architectures[0];
            let normalized: JsonValue = serde_json::from_str(
                &normalize_external_normal_config(&loader, gguf_architecture, &raw).unwrap(),
            )
            .unwrap();
            let mut expected = raw_value;
            if loader == NormalLoaderType::Dots3Note {
                expected[DOTS3_LATENT_RESCALE_KEY] = json!(false);
            }
            expected["quantization_config"] = JsonValue::Null;
            expected["model_type"] = json!(loader.model_type_name());
            if matches!(
                gguf_architecture,
                CanonicalGgufArchitecture::Qwen35 | CanonicalGgufArchitecture::Qwen35Moe
            ) {
                expected[GDN_V_HEAD_LAYOUT_CONFIG_KEY] = json!("tiled");
            }
            assert_eq!(
                normalized, expected,
                "external config fields changed for native `{loader}`"
            );
        }
    }

    #[test]
    fn mistral3_external_config_unwraps_native_text_config() {
        let raw = json!({
            "architectures": ["Mistral3ForConditionalGeneration"],
            "model_type": "mistral3",
            "text_config": {
                "vocab_size": 32000,
                "hidden_size": 512,
                "intermediate_size": 1024,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "hidden_act": "silu",
                "max_position_embeddings": 4096,
                "rms_norm_eps": 0.00001,
                "rope_theta": 10000.0,
                "sliding_window": null,
                "head_dim": 64,
                "quantization_config": null
            },
            "vision_config": {
                "sentinel": true
            }
        })
        .to_string();
        assert_eq!(
            normal_loader_hint_from_external_config(&raw).unwrap(),
            Some(NormalLoaderType::Mistral)
        );
        let normalized = normalize_external_normal_config(
            &NormalLoaderType::Mistral,
            CanonicalGgufArchitecture::Mistral3,
            &raw,
        )
        .unwrap();
        let value: JsonValue = serde_json::from_str(&normalized).unwrap();
        assert!(value.get("vision_config").is_none());
        assert_eq!(value["hidden_size"], 512);
        assert_deserializes(
            &NormalLoaderType::Mistral,
            value,
            models::mistral::Config::from_json,
        );
    }

    #[test]
    fn mistral3_external_config_uses_gguf_quantization() {
        let raw = json!({
            "architectures": ["Mistral3ForConditionalGeneration"],
            "text_config": {
                "hidden_size": 512,
                "quantization_config": null
            },
            "quantization_config": {
                "quant_method": "sentinel"
            }
        })
        .to_string();
        let normalized = normalize_external_normal_config(
            &NormalLoaderType::Mistral,
            CanonicalGgufArchitecture::Mistral3,
            &raw,
        )
        .unwrap();
        let value: JsonValue = serde_json::from_str(&normalized).unwrap();
        assert!(value["quantization_config"].is_null());
    }

    #[test]
    fn a_falcon_h1_checkpoint_config_beside_its_gguf_drops_the_folded_multipliers() {
        let raw = json!({
            "architectures": ["FalconH1ForCausalLM"],
            "embedding_multiplier": 5.6,
            "ssm_multipliers": [0.3, 0.25, 0.3, 0.5, 0.3],
            "rope_theta": 1e11
        })
        .to_string();
        let normalized = normalize_external_normal_config(
            &NormalLoaderType::FalconH1,
            CanonicalGgufArchitecture::FalconH1,
            &raw,
        )
        .unwrap();
        let value: JsonValue = serde_json::from_str(&normalized).unwrap();
        assert!(value.get("embedding_multiplier").is_none());
        assert!(value.get("ssm_multipliers").is_none());
        assert_eq!(value["rope_theta"], json!(1e11));
    }

    #[test]
    fn ordinary_external_config_uses_gguf_quantization() {
        let raw = json!({
            "architectures": ["Qwen3ForCausalLM"],
            "quantization_config": {
                "quant_method": "awq"
            }
        })
        .to_string();
        let normalized = normalize_external_normal_config(
            &NormalLoaderType::Qwen3,
            CanonicalGgufArchitecture::Qwen3,
            &raw,
        )
        .unwrap();
        let value: JsonValue = serde_json::from_str(&normalized).unwrap();
        assert!(value["quantization_config"].is_null());
    }

    #[test]
    fn lfm2_vl_external_config_unwraps_native_text_config() {
        let raw = json!({
            "architectures": ["Lfm2VlForConditionalGeneration"],
            "model_type": "lfm2_vl",
            "text_config": {
                "architectures": ["Lfm2ForCausalLM"],
                "model_type": "lfm2",
                "vocab_size": 32000,
                "hidden_size": 512,
                "intermediate_size": 1024,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "max_position_embeddings": 4096,
                "norm_eps": 0.00001,
                "rope_parameters": {
                    "rope_theta": 1000000.0,
                    "rope_type": "default"
                },
                "conv_L_cache": 3,
                "layer_types": ["conv", "full_attention", "conv", "full_attention"],
                "quantization_config": null
            },
            "vision_config": {
                "sentinel": true
            }
        })
        .to_string();
        assert_eq!(
            normal_loader_hint_from_external_config(&raw).unwrap(),
            Some(NormalLoaderType::Lfm2)
        );
        let normalized = normalize_external_normal_config(
            &NormalLoaderType::Lfm2,
            CanonicalGgufArchitecture::Lfm2,
            &raw,
        )
        .unwrap();
        let value: JsonValue = serde_json::from_str(&normalized).unwrap();
        assert!(value.get("vision_config").is_none());
        assert_native_config_deserializes(&NormalLoaderType::Lfm2, value);
    }

    #[test]
    fn qwen35_moe_external_config_maps_to_the_qwen35_moe_text_loader() {
        let raw = json!({
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "vocab_size": 32000,
                "hidden_size": 512,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "hidden_act": "silu",
                "max_position_embeddings": 4096,
                "rms_norm_eps": 0.00001,
                "head_dim": 64,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [3, 3, 2]
                },
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 8,
                "moe_intermediate_size": 256,
                "shared_expert_intermediate_size": 512,
                "num_experts_per_tok": 2,
                "num_experts": 8,
                "full_attention_interval": 4,
                "quantization_config": null
            },
            "vision_config": {
                "sentinel": true
            }
        })
        .to_string();
        assert_eq!(
            normal_loader_hint_from_external_config(&raw).unwrap(),
            Some(NormalLoaderType::Qwen3_5Moe)
        );
        let normalized = normalize_external_normal_config(
            &NormalLoaderType::Qwen3_5Moe,
            CanonicalGgufArchitecture::Qwen35Moe,
            &raw,
        )
        .unwrap();
        let value: JsonValue = serde_json::from_str(&normalized).unwrap();
        assert_eq!(value["rope_parameters"]["partial_rotary_factor"], 0.25);
        assert_eq!(value[GDN_V_HEAD_LAYOUT_CONFIG_KEY], "tiled");
        assert_eq!(value["architectures"][0], "Qwen3_5MoeForCausalLM");
        let native =
            inference_models_qwen::qwen3_5::TextConfig::from_json(&value.to_string()).unwrap();
        native.check_experts(true).unwrap();
        assert_native_config_deserializes(&NormalLoaderType::Qwen3_5Moe, value);
    }

    #[test]
    fn qwen35_external_config_unwraps_dense_text_config() {
        let raw = json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "tie_word_embeddings": false,
            "text_config": {
                "model_type": "qwen3_5_text",
                "vocab_size": 32000,
                "hidden_size": 512,
                "intermediate_size": 1024,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "hidden_act": "silu",
                "max_position_embeddings": 4096,
                "rms_norm_eps": 0.00001,
                "head_dim": 64,
                "rope_parameters": {
                    "rope_theta": 10000000.0,
                    "mrope_section": [3, 3, 2],
                    "partial_rotary_factor": 0.25
                },
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 64,
                "linear_value_head_dim": 64,
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 8,
                "full_attention_interval": 4,
                "tie_word_embeddings": true
            },
            "vision_config": {
                "sentinel": true
            }
        })
        .to_string();
        assert_eq!(
            normal_loader_hint_from_external_config(&raw).unwrap(),
            Some(NormalLoaderType::Qwen3_5)
        );
        let normalized = normalize_external_normal_config(
            &NormalLoaderType::Qwen3_5,
            CanonicalGgufArchitecture::Qwen35,
            &raw,
        )
        .unwrap();
        let value: JsonValue = serde_json::from_str(&normalized).unwrap();
        assert!(value.get("vision_config").is_none());
        assert_eq!(value["tie_word_embeddings"], false);
        assert_eq!(value[GDN_V_HEAD_LAYOUT_CONFIG_KEY], "tiled");
        assert_native_config_deserializes(&NormalLoaderType::Qwen3_5, value);
    }

    #[test]
    fn a_stored_head_unties_an_external_config() {
        let tied = r#"{"tie_word_embeddings":true}"#.to_string();
        let untied = r#"{"tie_word_embeddings":false}"#.to_string();
        let no_output = vec!["token_embd.weight".to_string()];
        let with_output = vec!["token_embd.weight".to_string(), "output.weight".to_string()];
        let resolved = |config: &String, names| tie_head_as_stored(config.clone(), names);

        assert_eq!(resolved(&tied, &no_output).unwrap(), tied);
        assert_eq!(resolved(&tied, &with_output).unwrap(), untied);
        assert_eq!(resolved(&untied, &with_output).unwrap(), untied);
        let error = resolved(&untied, &no_output).unwrap_err().to_string();
        assert!(error.contains("no `output.weight`"), "{error}");
        assert_eq!(resolved(&"{}".to_string(), &with_output).unwrap(), "{}");
    }

    #[test]
    fn external_config_architecture_errors_are_actionable() {
        let mismatched = r#"{"architectures":["Qwen3ForCausalLM"]}"#;
        let error = normalize_external_normal_config(
            &NormalLoaderType::Llama,
            CanonicalGgufArchitecture::Llama,
            mismatched,
        )
        .unwrap_err();
        assert!(error.to_string().contains("qwen3"));
        assert!(error.to_string().contains("llama"));

        let unknown = r#"{"architectures":["FutureForCausalLM"]}"#;
        let error = normal_loader_hint_from_external_config(unknown).unwrap_err();
        assert!(error.to_string().contains("FutureForCausalLM"));
        assert!(error.to_string().contains("supported native text model"));

        let missing_text = r#"{
            "architectures": ["Mistral3ForConditionalGeneration"],
            "model_type": "mistral3"
        }"#;
        let error = normalize_external_normal_config(
            &NormalLoaderType::Mistral,
            CanonicalGgufArchitecture::Mistral3,
            missing_text,
        )
        .unwrap_err();
        assert!(error.to_string().contains("text_config"));
    }

    #[test]
    fn apertus_gguf_reads_top_level_xielu_arrays() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".into(),
            GgufValue::String("apertus".into()),
        );
        metadata.insert("apertus.block_count".into(), GgufValue::U32(2));
        metadata.insert("apertus.context_length".into(), GgufValue::U32(64));
        metadata.insert("apertus.embedding_length".into(), GgufValue::U32(16));
        metadata.insert("apertus.feed_forward_length".into(), GgufValue::U32(32));
        metadata.insert("apertus.attention.head_count".into(), GgufValue::U32(2));
        metadata.insert("apertus.attention.head_count_kv".into(), GgufValue::U32(1));
        metadata.insert("apertus.vocab_size".into(), GgufValue::U32(64));
        metadata.insert("apertus.vocab_size_out".into(), GgufValue::U32(48));
        metadata.insert(
            "apertus.attention.layer_norm_rms_epsilon".into(),
            GgufValue::F32(1e-5),
        );
        metadata.insert(
            "apertus.rope.freq_base".into(),
            GgufValue::F32(12_000_000.0),
        );
        metadata.insert(
            "xielu.alpha_n".into(),
            GgufValue::Array(vec![GgufValue::F32(-0.5), GgufValue::F32(1.25)]),
        );
        metadata.insert(
            "xielu.alpha_p".into(),
            GgufValue::Array(vec![GgufValue::F32(0.75), GgufValue::F32(2.0)]),
        );
        metadata.insert(
            "xielu.beta".into(),
            GgufValue::Array(vec![GgufValue::F32(0.5), GgufValue::F32(0.5)]),
        );
        metadata.insert(
            "xielu.eps".into(),
            GgufValue::Array(vec![GgufValue::F32(-1e-6), GgufValue::F32(-1e-6)]),
        );

        let tensors = vec!["token_embd.weight".to_string(), "output.weight".to_string()];
        let synthesized =
            synthesize_normal_config(&NormalLoaderType::Apertus, &metadata, &tensors).unwrap();
        let cfg = models::apertus::ApertusConfig::from_json(&synthesized).unwrap();
        assert_eq!(cfg.xielu_alpha_n.as_deref(), Some(&[-0.5, 1.25][..]));
        assert_eq!(cfg.xielu_alpha_p.as_deref(), Some(&[0.75, 2.0][..]));
        assert_eq!(cfg.xielu_beta.as_deref(), Some(&[0.5, 0.5][..]));
        assert_eq!(cfg.xielu_eps.as_deref().map(<[_]>::len), Some(2));
        assert_eq!(cfg.output_vocab_size, Some(48));
    }

    #[test]
    fn clover_moe_synthesizes_without_mrope_sections_and_supports_recurrent_layers_and_zero_shared_experts()
     {
        let loader = NormalLoaderType::CloverMoe;
        let architecture = CanonicalGgufArchitecture::CloverMoe;
        let (mut metadata, tensors) = fixture(&loader, architecture);
        metadata.remove("clover_moe.full_attention_interval");
        metadata.insert(
            "clover_moe.attention.recurrent_layers".into(),
            GgufValue::Array(vec![
                GgufValue::Bool(true),
                GgufValue::Bool(false),
                GgufValue::Bool(true),
                GgufValue::Bool(false),
            ]),
        );
        insert_u32(&mut metadata, architecture, "expert_shared_count", 0);
        metadata.remove("clover_moe.expert_shared_feed_forward_length");

        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        assert!(config["rope_parameters"].get("mrope_section").is_none());
        assert_eq!(config["num_shared_experts"], json!(0));
        assert_eq!(config["shared_expert_intermediate_size"], json!(0));
        assert_eq!(
            config["layer_types"],
            json!([
                "linear_attention",
                "full_attention",
                "linear_attention",
                "full_attention"
            ])
        );
        let parsed =
            inference_models_qwen::qwen3_5::TextConfig::from_json(&config.to_string()).unwrap();
        parsed.validate().unwrap();
        assert!(!parsed.has_shared_expert());
    }

    #[test]
    fn qwen35_reads_its_layer_types_beside_an_mtp_layer() {
        let loader = NormalLoaderType::Qwen3_5;
        let architecture = CanonicalGgufArchitecture::Qwen35;
        let (mut metadata, tensors) = fixture(&loader, architecture);
        let blocks = value_usize(&metadata["qwen35.block_count"]).unwrap();
        insert_u32(&mut metadata, architecture, "nextn_predict_layers", 1);
        let recurrent = (0..blocks).map(|i| GgufValue::Bool(i % 2 == 0)).collect();
        metadata.insert(
            "qwen35.attention.recurrent_layers".into(),
            GgufValue::Array(recurrent),
        );

        let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
        let layer_types = config["layer_types"].as_array().unwrap();
        assert_eq!(config["num_hidden_layers"], json!(blocks - 1));
        assert_eq!(layer_types.len(), blocks - 1);
        assert_eq!(layer_types[0], json!("linear_attention"));
    }

    #[test]
    fn laguna_leaves_yarns_factor_to_yarn_where_its_file_says_one() {
        let loader = NormalLoaderType::Afmoe;
        let architecture = CanonicalGgufArchitecture::Laguna;
        for (stored, expected) in [(1.0, JsonValue::Null), (1.5, json!(1.5))] {
            let (mut metadata, tensors) = fixture(&loader, architecture);
            insert_string(&mut metadata, architecture, "rope.scaling.type", "yarn");
            for (key, value) in [("factor", 32.0), ("yarn_attn_factor", stored)] {
                let key = format!("rope.scaling.{key}");
                insert_f32(&mut metadata, architecture, &key, value);
            }
            let original = "rope.scaling.original_context_length";
            insert_u32(&mut metadata, architecture, original, 8_192);
            let config = synthesize_normal_config_value(&loader, &metadata, &tensors).unwrap();
            assert_eq!(
                config["rope_parameters"]["full_attention"]["attention_factor"],
                expected
            );
        }
    }

    #[test]
    fn bitnet_gates_with_the_activation_its_file_names() {
        let loader = NormalLoaderType::BitNet;
        for (stated, expected) in [
            (None, "Relu2"),
            (Some("silu"), "Silu"),
            (Some("relu2"), "Relu2"),
        ] {
            let (architecture, mut metadata, tensors) = default_fixture(&loader);
            if let Some(stated) = stated {
                insert_string(&mut metadata, architecture, "hidden_activation", stated);
            }
            let config = synthesize_normal_config(&loader, &metadata, &tensors).unwrap();
            let config = models::bitnet::BitNetConfig::from_json(&config).unwrap();
            assert_eq!(format!("{:?}", config.hidden_act), expected, "{stated:?}");
        }
    }

    #[test]
    fn plain_decoders_run_the_rope_scaling_their_file_names() {
        macro_rules! ropes {
            ($($loader:ident => $config:path,)*) => {
                [$((
                    NormalLoaderType::$loader,
                    (|config| <$config>::from_json(config).unwrap().decoder_spec().unwrap().rope)
                        as fn(&str) -> RopeKind,
                )),*]
            };
        }
        for (loader, rope) in ropes! {
            Gemma => models::gemma::Config,
            Gemma2 => models::gemma2::Config,
            Mixtral => models::mixtral::Config,
            Starcoder2 => models::starcoder2::Config,
            SeedOss => models::seed_oss::Config,
            Ernie4_5 => models::ernie4_5::Config,
            Dots1 => models::dots::Dots1Config,
            Qwen2 => models::qwen2::Config,
            Qwen2Moe => models::qwen2_moe::Config,
            Qwen3 => models::qwen3::Config,
            Qwen3Moe => models::qwen3_moe::Config,
        } {
            let (architecture, mut metadata, tensors) = default_fixture(&loader);
            let config = synthesize_normal_config(&loader, &metadata, &tensors).unwrap();
            assert!(
                matches!(rope(&config), RopeKind::Default { .. }),
                "{loader}"
            );

            insert_string(&mut metadata, architecture, "rope.scaling.type", "yarn");
            insert_f32(&mut metadata, architecture, "rope.scaling.factor", 4.0);
            let original = "rope.scaling.original_context_length";
            insert_u32(&mut metadata, architecture, original, 8_192);
            let config = synthesize_normal_config(&loader, &metadata, &tensors).unwrap();
            let RopeKind::Yarn(yarn) = rope(&config) else {
                panic!("{loader} drops its RoPE scaling");
            };
            assert_eq!(
                (yarn.factor, yarn.original_max_position_embeddings),
                (4.0, 8_192),
                "{loader}"
            );
        }
    }

    #[test]
    fn plamo2_tells_its_window_by_the_rope_base() {
        let loader = NormalLoaderType::Plamo2;
        let architecture = CanonicalGgufArchitecture::Plamo2;
        for (base, window) in [(10_000.0, 2_048), (1_000_000.0, 32_768)] {
            let (mut metadata, tensors) = fixture(&loader, architecture);
            insert_f32(&mut metadata, architecture, "rope.freq_base", base);
            let config = synthesize_normal_config(&loader, &metadata, &tensors).unwrap();
            let config = models::plamo2::Config::from_json(&config).unwrap();
            assert_eq!(config.attention_window_size, window);
            assert_eq!(config.rope_local_theta, base);
        }
    }
}
