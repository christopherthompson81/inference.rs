use super::{Loader, ModelKind, ModelPaths, QuantizationKind, TokenSource};
use crate::decision::{KEV_OPTION_END, LabelDecision, LabelFamily};
use crate::gguf::embedding_gguf::{
    DecoderEmbeddingGguf, EmbeddingGgufArchitecture, EmbeddingGgufPooling, add_encoder_specials,
    build_embedding_bindings, classifier_labels, embedding_pooling, synthesize_embedding_config,
    task_adapter_prefix,
};
use crate::gguf::{
    GgufTokenizerConversion,
    base_model::infer_hf_base_model_id,
    convert_gguf_metadata_to_hf_tokenizer, get_gguf_chat_template_from_metadata,
    kimi_vl_bindings::normalize_moonvit3d_config,
    lfm2_audio_bindings,
    multimodal_bindings::build_gemma4_bindings,
    multimodal_vision_registry::{self, resolve_native_multimodal_gguf},
    muse_glimmer_bindings::{TEMPORAL_PATCH_EMBED_SECOND, normalize_muse_glimmer_config},
    normal_bindings::build_normal_bindings,
    normal_config::{
        add_metadata_fields, normal_loader_hint_from_external_config,
        normalize_external_normal_config, synthesize_normal_config, tie_head_as_stored,
    },
    normal_registry::{GgufDescriptor, RopePairing, resolve_native_adapter},
    qwen_multimodal_bindings::{
        self, build_qwen_multimodal_bindings, normalize_qwen_multimodal_config,
        qwen_multimodal_loader_type, synthesize_qwen_multimodal_config,
    },
    validate_external_gguf_tokenizer,
};
#[cfg(feature = "models-gemma")]
use crate::gguf::{
    gemma3_bindings::build_gemma3_text_bindings,
    gemma3_config::{
        ensure_gemma3_image_token, ensure_gemma3_vision_config,
        gemma3_text_uses_language_model_prefix, prepare_gemma3_text_config,
    },
};
use crate::pipeline::LoadOptions;
use crate::pipeline::chat_template::GenerationConfig;
use crate::pipeline::hf::{build_api, get_file, hf_api_error, list_repo_files, try_get_file};
use crate::pipeline::isq::{HessiansConfig, MeasureConfig};
use crate::pipeline::isq_flow::{GgufSource, MeasureOverlays, StreamCandidate};
use crate::pipeline::loaders::{
    MultimodalLoaderTypeExt, NormalLoaderTypeExt, stamp_qk_rope_layout,
};
use crate::pipeline::loading::PreparedSource;
use crate::pipeline::multimodal::{MultimodalLoaderBuilder, MultimodalSpecificConfig};
use crate::pipeline::normal::{NormalLoaderBuilder, NormalSpecificConfig};
use crate::pipeline::tokenizer::get_tokenizer;
use crate::pipeline::{EmbeddingLoaderBuilder, EmbeddingLoaderType, EmbeddingSpecificConfig};
use crate::utils::progress::ProgressScopeGuard;
use crate::{
    LocalModelPaths, LoraAdapterSpec, LoraRuntimeConfig, MultimodalLoaderType, Pipeline, Topology,
    UqffWriteConfig,
};
use anyhow::{Context, Result, bail};
use hf_hub::{Repo, RepoType};
use inference_models_speech::cohere_asr_v2::is_cohere_asr_v2_gguf;
use inference_nn::embedding::RERANKER_LABELS;
use inference_nn::loaders::DeviceMappedModelLoader;
use inference_nn::utils::normal::{ModelAutoDType, TryIntoDType};
use inference_tensor::{DType, Device, quantized::gguf_file};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;
use tracing::{debug, info, warn};

const PROJECTOR_TYPE_KEYS: [&str; 3] = [
    "clip.projector_type",
    "clip.vision.projector_type",
    "clip.audio.projector_type",
];
const ARCHITECTURE_KEY: &str = "general.architecture";
// the width of each edition's T3
const CHATTERBOX_T3_WIDTH: u32 = 1024;
const CHATTERBOX_T3_TENSOR: &str = "tfmr.layers.0.self_attn.q_proj.weight";
const VOCODER_FILE_PREFIX: &str = "vocoder-";
const DETOKENIZER_FILE_PREFIX: &str = "tokenizer-";
const GGUF_LAYER_PREFIX: &str = "blk.";
const GGUF_EMBEDDING: &str = "token_embd.weight";
const GGUF_HEAD: &str = "output.weight";
// the architectures whose full-attention layers can read a prompt bidirectionally
const BIDIRECTIONAL_ARCHITECTURES: [&str; 3] = ["qwen35", "lfm3", "mistral3"];
// a Clef's GGUF is its trunk (Qwen3.5, Qwen4 MoE, Qwen3-Omni) under its own name, with a joint decision head after it
const CLEF_TRUNKS: [(&str, &str); 3] = [
    ("clef", "qwen35"),
    ("clef2", "qwen4exp"),
    ("clef-omni", "qwen3vlmoe"),
];
const JOINT_WIDTH_TENSOR: &str = "decision.proj_memory.weight";
const JOINT_FEEDFORWARD_TENSOR: &str = "dec.blk.0.ffn_up.weight";
// vllm-decision2's GGUF is Qwen3 under its own name, with an option head after the trunk
const DECISION2_ARCHITECTURE: &str = "vllm-decision2";
const DECISION2_TRUNK: &str = "qwen3";
const OPTION_HEAD_TENSOR: &str = "decision.key.weight";
// d1-omni's GGUF is `lfm2` read bidirectionally with laya's head; it runs as an embedder over d1-omni's prompts
// laya and Julia-1: llama.cpp's ModernBERT with laya's head as its last blocks
const LAYA_ARCHITECTURE: &str = "modern-bert";
const LAYA_TYPE: &str = "laya";
const LAYA_ENCODER: &str = "encoder";
const LAYA_TEMPLATE_KEY: &str = "tokenizer.chat_template.systemone";
// laya's template writes a score's options as `level <key>`; Julia-1's writes the descriptions alone
const LAYA_SCORE_LEVELS: &str = "level {{ o.key }}";
const LAYA_QUESTION_TYPES: [&str; 3] = ["choice", "score", "noul"];
// the GGUF's option-count buckets against the safetensors config's
const LAYA_OPTION_BUCKETS: [(&str, &str); 4] =
    [("2", "2"), ("3_5", "3-5"), ("6_10", "6-10"), ("11", "11+")];
// a head block's torch module against its GGUF role, each with a weight and a bias
const LAYA_HEAD_BLOCK: [(&str, &str); 5] = [
    ("norm1", "attn_norm"),
    ("self_attn.out_proj", "attn_output"),
    ("norm2", "ffn_norm"),
    ("linear1", "ffn_up"),
    ("linear2", "ffn_down"),
];
// the type embedding and the scorer, torch's Sequential(LayerNorm, Linear, GELU, Linear)
const LAYA_HEAD_TENSORS: [(&str, &str); 6] = [
    ("type_emb.weight", "token_types.weight"),
    ("scorer.0.weight", "cls.norm.weight"),
    ("scorer.0.bias", "cls.norm.bias"),
    ("scorer.1.weight", "cls.weight"),
    ("scorer.1.bias", "cls.bias"),
    ("scorer.3.bias", "cls.output.bias"),
];
const LAYA_SCORER_OUT: &str = "scorer.3.weight";
const LAYA_SCORER_OUT_TENSOR: &str = "cls.output.weight";
// granite-switch: a dense Granite whose projections carry per-token switched LoRA factors
const SWITCH_ARCHITECTURE: &str = "graniteswitch";
const SWITCH_TRUNK: &str = "granite";
const SWITCH_FACTOR_SUFFIXES: [&str; 2] = [".lora_a", ".lora_b"];
const D1_OMNI_ARCHITECTURE: &str = "lfm2";
const D1_OMNI_TYPE: &str = "lfm2-d1-omni";
// the prompt length d1-omni was trained for, which llama.cpp's server cuts its prompts to
const D1_OMNI_MAX_TOKENS: usize = 16384;
const MASK_TOKEN_KEY: &str = "tokenizer.ggml.mask_token_id";
// the projector GGUF's vision tensors that say it is there and size it
const D1_OMNI_PATCH_TENSOR: &str = "v.patch_embd.weight";
const D1_OMNI_POSITIONS_TENSOR: &str = "v.position_embd.weight";
const D1_OMNI_PROJECTOR_TENSOR: &str = "mm.1.weight";
const D1_OMNI_AUDIO_CONV_TENSOR: &str = "a.conv1d.0.weight";
const D1_OMNI_AUDIO_DEPTHWISE_TENSOR: &str = "a.blk.0.conv_dw.weight";
// NeMo's dw_striding to 8x: three stride-2 convs
const D1_OMNI_AUDIO_STRIDE: usize = 2;
const D1_OMNI_AUDIO_SUBSAMPLING: usize = 8;
// the marker its template puts for each file; the API reads a placeholder as "loaded with a projector"
const D1_OMNI_MEDIA_MARKER: &str = "<__media__>";
const DECISION_TEMPLATE_KEY: &str = "tokenizer.chat_template.systemone";
// llama.cpp's bounds on a score's level count
const SCORE_BIAS_LEVELS: std::ops::RangeInclusive<usize> = 2..=255;
const PROJECTOR_REQUIRED_ARCHITECTURES: &[&str] = &[
    "gemma3n",
    "gemma4",
    "llama4",
    "muse-glimmer",
    "muse-spark",
    "qwen2vl",
    "qwen3vl",
    "qwen3vlmoe",
];

fn preferred_hf_config(files: &[String]) -> Option<&'static str> {
    if files.iter().any(|file| file == "config.json") {
        Some("config.json")
    } else if files.iter().any(|file| file == "params.json") {
        Some("params.json")
    } else {
        None
    }
}

// multimodal architectures whose text GGUF also loads alone without a projector
const TEXT_ONLY_MULTIMODAL_ARCHITECTURES: &[&str] = &["gemma4", "llama4", "muse-glimmer"];
// the towers a text-only load leaves out of the base model's config
const TOWER_CONFIGS: &[&str] = &["vision_config", "audio_config"];

fn is_text_only_multimodal_architecture(architecture: &str) -> bool {
    TEXT_ONLY_MULTIMODAL_ARCHITECTURES
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(architecture))
}

fn requires_multimodal_projector(architecture: &str) -> bool {
    PROJECTOR_REQUIRED_ARCHITECTURES
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(architecture))
}

// a text GGUF of a multimodal architecture that also loads alone, given without a projector
fn is_text_only_multimodal(weights: &[PathBuf]) -> Result<bool> {
    let archive = inference_quant::GgufArchive::open(weights)?;
    Ok(matches!(
        archive.metadata_value("general.architecture"),
        Some(inference_tensor::quantized::gguf_file::Value::String(architecture))
            if is_text_only_multimodal_architecture(architecture)
    ))
}

fn encoder_architecture(
    archive: &inference_quant::GgufArchive,
) -> Option<EmbeddingGgufArchitecture> {
    match archive.metadata_value("general.architecture") {
        Some(inference_tensor::quantized::gguf_file::Value::String(architecture)) => {
            EmbeddingGgufArchitecture::from_architecture(architecture)
        }
        _ => None,
    }
}

// a text-only load of a multimodal model: its config without the towers it has no weights for
fn without_tower_configs(config: &str) -> Result<String> {
    let mut value: serde_json::Value = serde_json::from_str(config)?;
    if let Some(object) = value.as_object_mut() {
        for key in TOWER_CONFIGS {
            object.remove(*key);
        }
    }
    Ok(serde_json::to_string(&value)?)
}

/// Loader for a GGUF model.
pub struct GGUFLoader {
    model_id: Option<String>,
    quantized_model_id: String,
    quantized_filenames: Vec<String>,
    mmproj_filenames: Option<Vec<String>>,
    no_kv_cache: bool,
    chat_template: Option<String>,
    tokenizer_json: Option<String>,
    dynamic_lora: Option<DynamicLoraConfig>,
    kind: ModelKind,
    config: GGUFSpecificConfig,
    jinja_explicit: Option<String>,
    encoder_cache_memory_bytes: Option<usize>,
}

#[derive(Clone, Default)]
/// Config for a GGUF loader.
pub struct GGUFSpecificConfig {
    pub topology: Option<Topology>,
    pub organization: crate::pipeline::IsqOrganization,
    pub write_uqff: Option<UqffWriteConfig>,
    pub imatrix: Option<PathBuf>,
    pub calibration_file: Option<PathBuf>,
    /// What the load measures, in place of serving.
    pub measure: Option<MeasureConfig>,
    pub max_edge: Option<u32>,
    pub max_model_len: Option<usize>,
    pub hf_cache_path: Option<PathBuf>,
    pub matformer_config_path: Option<PathBuf>,
    pub matformer_slice_name: Option<String>,
    /// Load the checkpoint's built-in MTP head (`nextn` layers) for speculative decoding.
    pub mtp: bool,
    /// A checkpoint directory the built-in MTP head's weights load from in place of the GGUF's own.
    pub mtp_checkpoint: Option<PathBuf>,
    /// Recursively merged into the config the GGUF's metadata synthesizes (or the external one), as a checkpoint's
    /// `config.json` takes them.
    pub hf_config_overrides: Option<super::HfConfigOverrides>,
    /// Residual activation blocks on or off, over the model's own choice.
    pub residual_activations: Option<bool>,
}

impl GGUFSpecificConfig {
    fn multimodal_config(&self) -> MultimodalSpecificConfig {
        MultimodalSpecificConfig {
            topology: self.topology.clone(),
            organization: self.organization,
            write_uqff: self.write_uqff.clone(),
            imatrix: self.imatrix.clone(),
            calibration_file: self.calibration_file.clone(),
            measure: self.measure.clone(),
            max_edge: self.max_edge,
            max_model_len: self.max_model_len,
            hf_cache_path: self.hf_cache_path.clone(),
            matformer_config_path: self.matformer_config_path.clone(),
            matformer_slice_name: self.matformer_slice_name.clone(),
            hf_config_overrides: self.hf_config_overrides.clone(),
            residual_activations: self.residual_activations,
            ..Default::default()
        }
    }
}

struct NativeMultimodalLoadArgs<'a> {
    paths: &'a dyn ModelPaths,
    mmproj_paths: &'a [PathBuf],
    /// LFM2.5-Audio's vocoder and detokenizer
    speech_paths: Option<[PathBuf; 2]>,
    token_source: Option<&'a TokenSource>,
    revision: Option<&'a str>,
    options: LoadOptions<'a>,
}

fn missing_multimodal_config_error(
    architecture: &str,
    tok_model_id: Option<&str>,
) -> anyhow::Error {
    match tok_model_id {
        Some(tok_model_id) => anyhow::anyhow!(
            "multimodal GGUF architecture `{architecture}` requires its original `config.json`, \
             but none was found in `{tok_model_id}`"
        ),
        None => anyhow::anyhow!(
            "multimodal GGUF architecture `{architecture}` requires its original `config.json`; \
             pass `--tok-model-id <original-model-id>`"
        ),
    }
}

// a `.jinja` file is a template; a `tokenizer_config.json` holds one only under `chat_template`
fn template_file_has_chat_template(file: &std::path::Path) -> bool {
    if file.extension().is_some_and(|ext| ext == "jinja") {
        return true;
    }
    fs::read_to_string(file)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .is_some_and(|config| config.get("chat_template").is_some_and(|t| !t.is_null()))
}

fn prepare_native_multimodal_config(
    loader_type: &MultimodalLoaderType,
    config: &str,
    collapsed_temporal: bool,
) -> Result<String> {
    let config = super::isq::sanitize_quantized_weight_source_config(config)?;
    let config = normalize_qwen_multimodal_config(loader_type, &config)?;
    let config = normalize_muse_glimmer_config(loader_type, &config, collapsed_temporal)?;
    normalize_moonvit3d_config(loader_type, &config)
}

struct NativeNormalLoadArgs<'a> {
    paths: &'a dyn ModelPaths,
    options: LoadOptions<'a>,
}

#[derive(Clone)]
struct DynamicLoraConfig {
    adapters: Vec<LoraAdapterSpec>,
    runtime: LoraRuntimeConfig,
}

struct ResolvedGgufTokenizer {
    conversion: GgufTokenizerConversion,
    generation_config_compatible: bool,
}

#[derive(Clone, Copy)]
enum TokenizerFallback {
    Strict,
    Automatic,
    ModelAssets,
}

fn resolve_tokenizer_candidate(
    path: &Path,
    fallback: TokenizerFallback,
    external: Result<GgufTokenizerConversion>,
    embedded: impl FnOnce() -> Result<GgufTokenizerConversion>,
) -> Result<ResolvedGgufTokenizer> {
    match external {
        Ok(conversion) => Ok(ResolvedGgufTokenizer {
            conversion,
            generation_config_compatible: true,
        }),
        Err(error) if !matches!(fallback, TokenizerFallback::Strict) => {
            match fallback {
                TokenizerFallback::Automatic => warn!(
                    "Ignoring automatically discovered tokenizer `{}` because it does not match \
                     the GGUF vocabulary: {error}",
                    path.display()
                ),
                TokenizerFallback::ModelAssets => warn!(
                    "Tokenizer from model assets `{}` does not match the GGUF vocabulary; using \
                     the tokenizer embedded in the GGUF instead: {error}",
                    path.display()
                ),
                TokenizerFallback::Strict => unreachable!(),
            }
            Ok(ResolvedGgufTokenizer {
                conversion: embedded().with_context(|| {
                    format!(
                        "Tokenizer `{}` was rejected ({error}); GGUF tokenizer conversion also \
                         failed",
                        path.display()
                    )
                })?,
                generation_config_compatible: false,
            })
        }
        Err(error) => Err(error).with_context(|| {
            format!(
                "Tokenizer `{}` is incompatible with the GGUF model vocabulary",
                path.display()
            )
        }),
    }
}

#[derive(Default)]
/// A builder for a GGUF loader.
pub struct GGUFLoaderBuilder {
    model_id: Option<String>,
    quantized_model_id: String,
    quantized_filenames: Vec<String>,
    mmproj_filenames: Option<Vec<String>>,
    kind: ModelKind,
    no_kv_cache: bool,
    chat_template: Option<String>,
    tokenizer_json: Option<String>,
    dynamic_lora: Option<DynamicLoraConfig>,
    config: GGUFSpecificConfig,
    jinja_explicit: Option<String>,
    encoder_cache_memory_bytes: Option<usize>,
}

impl GGUFLoaderBuilder {
    /// Create a loader builder for a GGUF model. `tok_model_id` optionally overrides embedded
    /// configuration and tokenizer assets. If `chat_template` is specified, it is treated as a path
    /// and used over remote files, removing all remote accesses.
    pub fn new(
        chat_template: Option<String>,
        tok_model_id: Option<String>,
        quantized_model_id: String,
        quantized_filenames: Vec<String>,
        config: GGUFSpecificConfig,
        no_kv_cache: bool,
        jinja_explicit: Option<String>,
    ) -> Self {
        let kind = ModelKind::GgufQuantized {
            quant: QuantizationKind::Gguf,
        };

        Self {
            chat_template,
            model_id: tok_model_id,
            kind,
            quantized_filenames,
            quantized_model_id,
            config,
            jinja_explicit,
            no_kv_cache,
            ..Default::default()
        }
    }

    pub fn with_mmproj_files(mut self, mmproj_filenames: Vec<String>) -> Self {
        self.mmproj_filenames = Some(mmproj_filenames);
        self
    }

    pub fn with_tokenizer_json(mut self, tokenizer_json: String) -> Self {
        self.tokenizer_json = Some(tokenizer_json);
        self
    }

    pub fn with_encoder_cache_memory_bytes(mut self, max_bytes: Option<usize>) -> Self {
        if let Some(max_bytes) = max_bytes {
            assert!(max_bytes > 0, "encoder cache memory must be nonzero");
        }
        self.encoder_cache_memory_bytes = max_bytes;
        self
    }

    pub fn with_dynamic_lora(
        mut self,
        adapters: Vec<LoraAdapterSpec>,
        runtime: LoraRuntimeConfig,
    ) -> Self {
        self.kind = ModelKind::GgufLora {
            quant: QuantizationKind::Gguf,
        };
        self.dynamic_lora = Some(DynamicLoraConfig { adapters, runtime });
        self
    }

    pub fn build(self) -> Box<dyn Loader> {
        Box::new(GGUFLoader {
            model_id: self.model_id,
            kind: self.kind,
            no_kv_cache: self.no_kv_cache,
            chat_template: self.chat_template,
            tokenizer_json: self.tokenizer_json,
            dynamic_lora: self.dynamic_lora,
            quantized_filenames: self.quantized_filenames,
            mmproj_filenames: self.mmproj_filenames,
            quantized_model_id: self.quantized_model_id,
            config: self.config,
            jinja_explicit: self.jinja_explicit,
            encoder_cache_memory_bytes: self.encoder_cache_memory_bytes,
        })
    }
}

const JINA_BERT_V3: &str = "jina-bert-v3";
const TASK_ADAPTER_FILE_PREFIX: &str = "lora-";
const GGUF_EXTENSION: &str = ".gguf";
const LORA_TASK_NAME: &str = "adapter.lora.task_name";

fn is_architecture(archive: &inference_quant::GgufArchive, architecture: &str) -> bool {
    matches!(
        archive.metadata_value(ARCHITECTURE_KEY),
        Some(inference_tensor::quantized::gguf_file::Value::String(value)) if value == architecture
    )
}

/// A Chatterbox in any of its published conversions, some of which call their T3 a Llama or a GPT-2.
fn is_chatterbox(archive: &inference_quant::GgufArchive) -> bool {
    let text = |key: &str| match archive.metadata_value(key) {
        Some(inference_tensor::quantized::gguf_file::Value::String(value)) => {
            Some(value.to_ascii_lowercase())
        }
        _ => None,
    };
    let is_named = |key| text(key).is_some_and(|name| name.starts_with(super::speech::CHATTERBOX));
    let width = text(ARCHITECTURE_KEY)
        .and_then(|architecture| {
            archive.metadata_value(&format!("{architecture}.embedding_length"))
        })
        .and_then(|width| width.to_u32().ok());
    is_named(ARCHITECTURE_KEY)
        || is_named("general.name") && width == Some(CHATTERBOX_T3_WIDTH)
        || archive.tensors().contains_key(CHATTERBOX_T3_TENSOR)
}

fn is_task_adapter_file(name: &str) -> bool {
    name.starts_with(TASK_ADAPTER_FILE_PREFIX) && name.ends_with(GGUF_EXTENSION)
}

/// Merges the `lora-<task>-*.gguf` adapters beside `weights`, one per task, so the encoder runs each task.
fn merge_task_adapters(
    archive: &mut inference_quant::GgufArchive,
    weights: &[PathBuf],
) -> Result<()> {
    let Some(dir) = weights.first().and_then(|weight| weight.parent()) else {
        return Ok(());
    };
    let mut files = fs::read_dir(dir)?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(is_task_adapter_file)
        })
        .collect::<Vec<_>>();
    files.sort();
    let mut tasks = std::collections::HashSet::new();
    for file in files {
        let adapter = inference_quant::GgufArchive::open_file(&file)?;
        let Some(inference_tensor::quantized::gguf_file::Value::String(task)) =
            adapter.metadata_value(LORA_TASK_NAME).cloned()
        else {
            continue;
        };
        // a repository may carry one task in several precisions
        if tasks.insert(task.clone()) {
            info!(
                "Loading the `{task}` task adapter from `{}`",
                file.display()
            );
            archive.merge_adapter(adapter, &task_adapter_prefix(tasks.len() - 1))?;
        }
    }
    Ok(())
}

/// `config` as `class` reads it: the decoder translation's fields under an embedding model's class.
fn with_architecture(config: &str, class: &str) -> Result<String> {
    let mut config: serde_json::Value = serde_json::from_str(config)?;
    config["architectures"] = serde_json::json!([class]);
    Ok(serde_json::to_string(&config)?)
}

/// The config with its text model's full-attention layers reading prompts bidirectionally.
pub(super) fn bidirectional_config(config: &str) -> Result<String> {
    let mut config: serde_json::Value = serde_json::from_str(config)?;
    let text = match config.get_mut("text_config") {
        Some(text) => text,
        None => &mut config,
    };
    text["is_causal"] = serde_json::Value::Bool(false);
    Ok(serde_json::to_string(&config)?)
}

/// granite-switch's control tokens and router gain, from the `<arch>.adapters.*` keys its aliased GGUF keeps.
fn switch_routing(
    archive: &inference_quant::GgufArchive,
) -> Result<Option<crate::adapter::SwitchRouting>> {
    let key = |name: &str| archive.metadata_value(&format!("{SWITCH_TRUNK}.adapters.{name}"));
    let Some(activate) = key("token_ids_activate") else {
        return Ok(None);
    };
    let ids = |value: &inference_tensor::quantized::gguf_file::Value| -> Result<Vec<u32>> {
        value
            .to_vec()?
            .iter()
            .map(|id| Ok(u32::try_from(id.to_i32()?)?))
            .collect()
    };
    let substitute =
        key("token_ids_substitute").context("granite-switch GGUF has no substitute tokens")?;
    let gain = match key("router_gain") {
        Some(gain) => f64::from(gain.to_f32()?),
        None => crate::adapter::DEFAULT_ROUTER_GAIN,
    };
    Ok(Some(crate::adapter::SwitchRouting::new(
        &ids(activate)?,
        &ids(substitute)?,
        gain,
    )?))
}

/// A decision model's GGUF filed under its trunk's architecture (clef is Qwen3.5, vllm-decision2 is Qwen3), so the
/// trunk loads as that model does.
fn alias_decision_architecture(archive: &mut inference_quant::GgufArchive) -> Result<()> {
    for (architecture, trunk) in CLEF_TRUNKS.into_iter().chain([
        (DECISION2_ARCHITECTURE, DECISION2_TRUNK),
        (SWITCH_ARCHITECTURE, SWITCH_TRUNK),
    ]) {
        if is_architecture(archive, architecture) {
            archive.rename_architecture(trunk)?;
        }
    }
    Ok(())
}

/// The config with clef's joint head: its block and head counts and norm epsilon from the metadata, its widths from
/// the tensors (the converter writes no keys for them).
fn joint_head_config(config: &str, archive: &inference_quant::GgufArchive) -> Result<String> {
    let trunk = archive
        .metadata_value(ARCHITECTURE_KEY)
        .context("decision model names no architecture")?
        .to_string()?;
    let key = |name: &str| {
        let key = format!("{trunk}.{name}");
        archive
            .metadata_value(&key)
            .with_context(|| format!("decision model has no `{key}`"))
    };
    let rows = |name: &str| -> Result<usize> {
        Ok(*archive
            .tensor_info(name)?
            .shape()
            .first()
            .with_context(|| format!("`{name}` has no shape"))?)
    };
    let mut config: serde_json::Value = serde_json::from_str(config)?;
    super::joint_decision::text_config(&mut config)["joint_head"] = serde_json::json!({
        "width": rows(JOINT_WIDTH_TENSOR)?,
        "feedforward": rows(JOINT_FEEDFORWARD_TENSOR)?,
        "heads": key("decision.head_count")?.to_u32()?,
        "routing_layers": key("decision.routing_block_count")?.to_u32()?,
        "layers": key("decision.block_count")?.to_u32()?,
        "norm_eps": key("attention.layer_norm_epsilon")?.to_f32()?,
    });
    Ok(serde_json::to_string(&config)?)
}

/// The config with vllm-decision2's option head: its width from the key projection, its norm epsilon from the metadata.
fn option_head_config(config: &str, archive: &inference_quant::GgufArchive) -> Result<String> {
    let eps_key = format!("{DECISION2_TRUNK}.attention.layer_norm_epsilon");
    let norm_eps = archive
        .metadata_value(&eps_key)
        .with_context(|| format!("decision model has no `{eps_key}`"))?
        .to_f32()?;
    let head_dim = *archive
        .tensor_info(OPTION_HEAD_TENSOR)?
        .shape()
        .first()
        .with_context(|| format!("`{OPTION_HEAD_TENSOR}` has no shape"))?;
    let mut config: serde_json::Value = serde_json::from_str(config)?;
    config["option_head"] = serde_json::json!({"head_dim": head_dim, "norm_eps": norm_eps});
    Ok(serde_json::to_string(&config)?)
}

fn is_d1_omni(archive: &inference_quant::GgufArchive) -> bool {
    is_architecture(archive, D1_OMNI_ARCHITECTURE)
        && archive
            .metadata_value(&format!("{D1_OMNI_ARCHITECTURE}.decision.type"))
            .is_some_and(|value| value.to_string().is_ok_and(|kind| kind == D1_OMNI_TYPE))
}

/// `<architecture>.decision.type` is `name`.
fn is_decision_type(
    archive: &inference_quant::GgufArchive,
    architecture: &str,
    name: &str,
) -> bool {
    matches!(
        archive.metadata_value(&format!("{architecture}.decision.type")),
        Some(inference_tensor::quantized::gguf_file::Value::String(value)) if value == name
    )
}

/// laya's encoder config (the ModernBERT one, its trunk's layers only), the trunk and head block counts and the width.
fn laya_config(archive: &inference_quant::GgufArchive) -> Result<(String, usize, usize, usize)> {
    let key = |name: &str| {
        let key = format!("{LAYA_ARCHITECTURE}.{name}");
        archive
            .metadata_value(&key)
            .with_context(|| format!("laya GGUF has no `{key}`"))
    };
    let blocks = key("block_count")?.to_u32()? as usize;
    let head = key("decision.block_count")?.to_u32()? as usize;
    let trunk = blocks
        .checked_sub(head)
        .context("laya GGUF has more head blocks than blocks")?;
    let mut config: serde_json::Value = serde_json::from_str(&synthesize_embedding_config(
        archive,
        EmbeddingGgufArchitecture::ModernBert,
    )?)?;
    let width = usize::try_from(
        config["hidden_size"]
            .as_u64()
            .context("laya GGUF has no width")?,
    )?;
    config["num_hidden_layers"] = trunk.into();
    config["architectures"] =
        serde_json::json!([crate::pipeline::loaders::MODERN_BERT_DECISION_CLASS]);
    Ok((serde_json::to_string(&config)?, trunk, head, width))
}

/// The config with laya's decision section, as a safetensors checkpoint's `decision.json` gives it: the family from the
/// template (laya writes `level` codes for scores, Julia-1 the descriptions alone), the specials, budgets and
/// temperatures from the metadata.
fn laya_decision(
    archive: &inference_quant::GgufArchive,
    tokenizer: &tokenizers::Tokenizer,
    config: &str,
) -> Result<String> {
    use inference_tensor::quantized::gguf_file::Value;
    let key = |name: &str| archive.metadata_value(&format!("{LAYA_ARCHITECTURE}.{name}"));
    let token = |key: &str| -> Result<String> {
        let id = archive
            .metadata_value(key)
            .with_context(|| format!("laya GGUF has no `{key}`"))?
            .to_u32()?;
        tokenizer
            .id_to_token(id)
            .with_context(|| format!("laya GGUF's `{key}` {id} is not in its vocabulary"))
    };
    let template = match archive.metadata_value(LAYA_TEMPLATE_KEY) {
        Some(Value::String(template)) => template.as_str(),
        _ => bail!("laya GGUF has no `{LAYA_TEMPLATE_KEY}`"),
    };
    let family = match template.contains(LAYA_SCORE_LEVELS) {
        true => "laya",
        false => "julia",
    };
    let float = |name: &str| key(name).map(|value| value.to_f32()).transpose();
    let mut temperature = Vec::new();
    for kind in LAYA_QUESTION_TYPES {
        match float(&format!("decision.temperature.{kind}"))? {
            Some(value) => temperature.push(value),
            None => break,
        }
    }
    // an uncalibrated checkpoint (Julia-1) has none, and a partial set would misplace the rest
    if temperature.len() != LAYA_QUESTION_TYPES.len() {
        temperature.clear();
    }
    let mut by_options = serde_json::Map::new();
    for kind in LAYA_QUESTION_TYPES {
        for (bucket, ours) in LAYA_OPTION_BUCKETS {
            if let Some(value) = float(&format!("decision.temperature.{kind}.{bucket}"))? {
                by_options.insert(format!("{kind}:{ours}"), value.into());
            }
        }
    }
    let mut config: serde_json::Value = serde_json::from_str(config)?;
    config["decision"] = serde_json::json!({
        "family": family,
        "head_layers": key("decision.block_count").context("laya GGUF has no head blocks")?.to_u32()?,
        "cls_token": token("tokenizer.ggml.bos_token_id")?,
        "sep_token": token("tokenizer.ggml.seperator_token_id")?,
        "mask_token": token("tokenizer.ggml.mask_token_id")?,
        // llama.cpp cuts the state only to the context, the head to its budget
        "max_len": key("context_length").context("laya GGUF has no context length")?.to_u32()?,
        "head_max_len": key("decision.max_head_tokens").context("laya GGUF has no head budget")?.to_u32()?,
        "temperature": temperature,
        "temperature_by_options": by_options,
    });
    Ok(serde_json::to_string(&config)?)
}

/// d1-omni's config from its `lfm2.*` keys: per-block KV heads (0 for a short convolution) and feed-forward widths,
/// the trunk followed by the head.
fn d1_omni_config(archive: &inference_quant::GgufArchive) -> Result<String> {
    let key = |name: &str| {
        let key = format!("{D1_OMNI_ARCHITECTURE}.{name}");
        archive
            .metadata_value(&key)
            .with_context(|| format!("d1-omni GGUF has no `{key}`"))
    };
    // the converter writes per-block counts as signed or unsigned integers
    let count = |value: &inference_tensor::quantized::gguf_file::Value| -> Result<u64> {
        match value.to_i32() {
            Ok(v) => u64::try_from(v).context("a negative per-block count"),
            Err(_) => Ok(value.to_u64()?),
        }
    };
    let per_block =
        |name: &str| -> Result<Vec<u64>> { key(name)?.to_vec()?.iter().map(count).collect() };
    Ok(serde_json::to_string(&serde_json::json!({
        "architectures": [crate::pipeline::loaders::LFM2_DECISION_CLASS],
        "vocab_size": key("vocab_size")?.to_u32()?,
        "hidden_size": key("embedding_length")?.to_u32()?,
        "num_attention_heads": key("attention.head_count")?.to_u32()?,
        "num_key_value_heads": per_block("attention.head_count_kv")?,
        "intermediate_sizes": per_block("feed_forward_length")?,
        "head_layers": key("decision.block_count")?.to_u32()?,
        "rope_theta": key("rope.freq_base")?.to_f32()?,
        "max_position_embeddings": D1_OMNI_MAX_TOKENS,
        "rms_norm_eps": key("attention.layer_norm_rms_epsilon")?.to_f32()?,
        "layer_norm_eps": key("attention.layer_norm_epsilon")?.to_f32()?,
        "vision": d1_omni_vision(archive)?,
        "audio": d1_omni_audio(archive)?,
    }))?)
}

/// The FastConformer as the projector GGUF's `clip.audio.*` keys and conv shapes size it, as our Parakeet encoder's
/// config; null without an audio tower.
fn d1_omni_audio(archive: &inference_quant::GgufArchive) -> Result<serde_json::Value> {
    if !archive.tensors().contains_key(D1_OMNI_AUDIO_CONV_TENSOR) {
        return Ok(serde_json::Value::Null);
    }
    let key = |name: &str| {
        let key = format!("clip.audio.{name}");
        archive
            .metadata_value(&key)
            .with_context(|| format!("d1-omni projector has no `{key}`"))
    };
    let shape =
        |name: &str| -> Result<Vec<usize>> { Ok(archive.tensor_info(name)?.shape().to_vec()) };
    let first_conv = shape(D1_OMNI_AUDIO_CONV_TENSOR)?;
    let depthwise = shape(D1_OMNI_AUDIO_DEPTHWISE_TENSOR)?;
    Ok(serde_json::json!({
        "hidden_size": key("embedding_length")?.to_u32()?,
        "intermediate_size": key("feed_forward_length")?.to_u32()?,
        "num_hidden_layers": key("block_count")?.to_u32()?,
        "num_attention_heads": key("attention.head_count")?.to_u32()?,
        "num_mel_bins": key("num_mel_bins")?.to_u32()?,
        "conv_kernel_size": depthwise.last().copied().unwrap_or_default(),
        "subsampling_conv_channels": first_conv.first().copied().unwrap_or_default(),
        "subsampling_conv_kernel_size": first_conv.last().copied().unwrap_or_default(),
        "subsampling_conv_stride": D1_OMNI_AUDIO_STRIDE,
        "subsampling_factor": D1_OMNI_AUDIO_SUBSAMPLING,
        "attention_bias": true,
        "convolution_bias": true,
    }))
}

/// LFM2-VL's tower as the projector GGUF's `clip.vision.*` keys size it; null without a projector.
fn d1_omni_vision(archive: &inference_quant::GgufArchive) -> Result<serde_json::Value> {
    if !archive.tensors().contains_key(D1_OMNI_PATCH_TENSOR) {
        return Ok(serde_json::Value::Null);
    }
    let key = |name: &str| {
        let key = format!("clip.vision.{name}");
        archive
            .metadata_value(&key)
            .with_context(|| format!("d1-omni projector has no `{key}`"))
    };
    let rows = |name: &str| -> Result<usize> {
        Ok(*archive
            .tensor_info(name)?
            .shape()
            .first()
            .with_context(|| format!("`{name}` has no shape"))?)
    };
    let positions = archive
        .tensor_info(D1_OMNI_POSITIONS_TENSOR)?
        .shape()
        .to_vec();
    Ok(serde_json::json!({
        "tower": {
            "hidden_size": key("embedding_length")?.to_u32()?,
            "intermediate_size": key("feed_forward_length")?.to_u32()?,
            "num_hidden_layers": key("block_count")?.to_u32()?,
            "num_attention_heads": key("attention.head_count")?.to_u32()?,
            "patch_size": key("patch_size")?.to_u32()?,
            "num_patches": positions.first().copied().unwrap_or_default(),
            "layer_norm_eps": key("attention.layer_norm_epsilon")?.to_f32()?,
        },
        "projector_hidden_size": rows(D1_OMNI_PROJECTOR_TENSOR)?,
        "downsample_factor": key("projector.scale_factor")?.to_u32()?,
    }))
}

/// The `<arch>.decision.type` a GGUF names, with its architecture.
fn decision_type(metadata: &HashMap<String, gguf_file::Value>) -> Option<(&str, &str)> {
    let architecture = metadata.get("general.architecture")?.to_string().ok()?;
    let kind = metadata.get(&format!("{architecture}.decision.type"))?;
    Some((architecture, kind.to_string().ok()?))
}

/// The family of a decision type, or why the model loads without decisions.
fn decision_family(
    metadata: &HashMap<String, gguf_file::Value>,
    architecture: &str,
    kind: &str,
) -> std::result::Result<LabelFamily, String> {
    let family = LabelFamily::from_name(kind).ok_or_else(|| {
        format!("GGUF decision type `{kind}` is not supported; the model loads without decisions")
    })?;
    let causal = metadata
        .get(&format!("{architecture}.attention.causal"))
        .and_then(|value| value.to_bool().ok());
    // d1-omni's encoder reads its prompt both ways by construction
    if (causal == Some(false) || family.non_causal())
        && !BIDIRECTIONAL_ARCHITECTURES.contains(&architecture)
        && !family.scores_markers()
    {
        return Err(format!(
            "GGUF decision type `{kind}` needs non-causal attention, which `{architecture}` does not run; it loads without decisions"
        ));
    }
    Ok(family)
}

/// Whether a GGUF with this metadata answers decisions once loaded.
pub fn gguf_answers_decisions(metadata: &HashMap<String, gguf_file::Value>) -> bool {
    decision_type(metadata).is_some_and(|(architecture, kind)| {
        (architecture == LAYA_ARCHITECTURE && kind == LAYA_TYPE)
            || decision_family(metadata, architecture, kind).is_ok()
    })
}

/// Fills in what `decision` takes from the tokenizer alone: the tokens of its labels, and the spellings its texts may not
/// carry.
pub(super) fn read_label_tokens(decision: &mut LabelDecision, tokenizer: &tokenizers::Tokenizer) {
    if decision.family.labels_per_question() {
        for form in crate::decision::d1_label_forms() {
            let encoded = tokenizer.encode_fast(form.as_str(), false);
            if let Ok([token]) = encoded.as_ref().map(|encoded| encoded.get_ids()) {
                decision.single_tokens.insert(form, *token);
            }
        }
    }
    if decision.family.prepares_texts() {
        let mut spellings = tokenizer
            .get_added_tokens_decoder()
            .into_values()
            .map(|token| token.content)
            .filter(|content| !content.is_empty())
            .collect::<Vec<_>>();
        // longest first, so a spelling that starts another is tried after it
        spellings.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        decision.quoted_spellings = spellings;
    }
    if !decision.family.escapes_texts() {
        decision.control_spellings = inference_nn::prompt_text::control_spellings(tokenizer);
    }
}

/// Whether a GGUF whose files have these headers ranks documents (`/v1/rerank`) once loaded.
pub fn gguf_reranks(headers: &[gguf_file::Header]) -> bool {
    let Some(first) = headers.first() else {
        return false;
    };
    !gguf_answers_decisions(&first.metadata)
        && classifier_labels(&first.metadata, |name| {
            let tensor = headers.iter().find_map(|h| h.tensor_infos.get(name))?;
            Some(tensor.shape.dims().to_vec())
        })
        .is_ok_and(|labels| labels.is_some_and(|labels| labels.len() == RERANKER_LABELS))
}

/// The label-coded decision profile a GGUF carries (`<arch>.decision.*` and its `systemone` template), if any.
fn label_decision(
    metadata: &HashMap<String, inference_tensor::quantized::gguf_file::Value>,
    tokenizer: &tokenizers::Tokenizer,
) -> Result<Option<LabelDecision>> {
    let Some((architecture, kind)) = decision_type(metadata) else {
        return Ok(None);
    };
    let prefix = format!("{architecture}.decision.");
    let family = match decision_family(metadata, architecture, kind) {
        Ok(family) => family,
        Err(reason) => {
            warn!("{reason}");
            return Ok(None);
        }
    };
    let template = metadata
        .get(DECISION_TEMPLATE_KEY)
        .and_then(|value| value.to_string().ok())
        .with_context(|| format!("decision model has no `{DECISION_TEMPLATE_KEY}`"))?
        .clone();
    let mut temperatures = HashMap::new();
    let mut score_bias: HashMap<usize, Vec<f32>> = HashMap::new();
    let temperature_prefix = format!("{prefix}temperature.");
    let bias_prefix = format!("{prefix}score_bias.");
    let mut calibration = HashMap::new();
    let calibration_prefix = format!("{prefix}calibration.");
    for (key, value) in metadata {
        if let Some(name) = key.strip_prefix(&temperature_prefix) {
            let temperature = value.to_f32()?;
            anyhow::ensure!(temperature > 0.0, "invalid decision temperature `{key}`");
            temperatures.insert(name.to_string(), temperature);
        } else if let Some(name) = key.strip_prefix(&bias_prefix) {
            let parsed = name
                .split_once('.')
                .and_then(|(n, level)| {
                    Some((n.parse::<usize>().ok()?, level.parse::<usize>().ok()?))
                })
                .filter(|&(n, level)| SCORE_BIAS_LEVELS.contains(&n) && level < n);
            let Some((n, level)) = parsed else {
                bail!("invalid decision score bias `{key}`");
            };
            score_bias.entry(n).or_insert_with(|| vec![0.0; n])[level] = value.to_f32()?;
        } else if let Some(name) = key.strip_prefix(&calibration_prefix) {
            let flat = value
                .to_vec()?
                .iter()
                .map(|value| value.to_f32().map(f64::from))
                .collect::<inference_tensor::Result<Vec<_>>>()?;
            let knots = flat
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[raw, calibrated]| (raw, calibrated))
                .collect::<Vec<_>>();
            anyhow::ensure!(
                flat.len().is_multiple_of(2) && knots.is_sorted_by(|a, b| a.0 <= b.0),
                "invalid decision calibration `{key}`"
            );
            calibration.insert(name.to_string(), knots);
        }
    }
    let encode = |text: &str| {
        tokenizer
            .encode_fast(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
    };
    let mut decision = LabelDecision::new(family, template, temperatures, score_bias, encode)
        .map_err(anyhow::Error::msg)?;
    decision.calibration = calibration;
    if family.labels_from_metadata() {
        let key = format!("{prefix}labels");
        let texts = metadata
            .get(&key)
            .with_context(|| format!("decision model has no `{key}`"))?
            .to_vec()?
            .iter()
            .map(|value| value.to_string().cloned())
            .collect::<inference_tensor::Result<Vec<_>>>()?;
        decision
            .set_labels(texts, encode)
            .map_err(anyhow::Error::msg)?;
    }
    read_label_tokens(&mut decision, tokenizer);
    if family.fills_mask() {
        let state_end = metadata.get(&format!("{prefix}state_end_token_id"));
        decision.state_end = state_end.map(|token| token.to_u32()).transpose()?;
    }
    if family.scores_markers() || family.fills_mask() {
        decision.marker = Some(
            metadata
                .get(MASK_TOKEN_KEY)
                .with_context(|| format!("decision model has no `{MASK_TOKEN_KEY}`"))?
                .to_u32()?,
        );
    }
    if family.reads_pointer() {
        decision.option_end = Some(
            tokenizer
                .token_to_id(KEV_OPTION_END)
                .with_context(|| format!("decision model has no `{KEV_OPTION_END}` token"))?,
        );
    }
    info!(
        "Decision model type `{kind}`, {} labels",
        decision.labels.len()
    );
    Ok(Some(decision))
}

impl GGUFLoader {
    fn dynamic_lora_adapters(&self) -> Option<&[LoraAdapterSpec]> {
        self.dynamic_lora
            .as_ref()
            .map(|config| config.adapters.as_slice())
    }

    /// The source's dtype as the loader will resolve it.
    fn source_dtype<'a>(
        &self,
        dtype: &'a dyn TryIntoDType,
        loader: &dyn DeviceMappedModelLoader,
        config: &str,
    ) -> ModelAutoDType<'a> {
        ModelAutoDType {
            dtype,
            residual: (self.config.residual_activations)
                .unwrap_or_else(|| loader.residual_activations(config)),
            f32_by_default: loader.f32_by_default(config),
            f16_overflows: loader.f16_overflows(config),
        }
    }

    /// The GGUF weights, tokenizer, generation config and chat template, with no processor configs.
    fn prepare_source(
        &self,
        archive: &Arc<inference_quant::GgufArchive>,
        bindings: &dyn inference_quant::GgufBindingResolver,
        paths: &dyn ModelPaths,
        options: &LoadOptions<'_>,
        config: String,
        rope_pairing: RopePairing,
    ) -> Result<PreparedSource> {
        let dtype = options.dtype.try_into_dtype(&[options.device])?;
        let source = Arc::new(
            inference_quant::GgufWeightSource::new(archive.clone(), bindings, dtype)?
                .with_multi_row_decode(options.multi_row_decode)
                .with_device(options.device.clone()),
        );
        let overlays = self.measure_overlays(archive, bindings, dtype)?;
        let tokenizer = self.resolve_tokenizer(paths, archive.metadata())?;
        let generation_config = self
            .resolve_generation_config(paths, &tokenizer)
            .or_else(|| GenerationConfig::from_gguf_metadata(archive.metadata()));
        let label_decision =
            label_decision(archive.metadata(), &tokenizer.conversion.tokenizer)?.map(Arc::new);
        // a converter may leave out the causal flag of a family trained with bidirectional prompts
        let config = match &label_decision {
            Some(decision) if decision.family.non_causal() => bidirectional_config(&config)?,
            Some(decision) if decision.family.joint_per_question() => {
                option_head_config(&config, archive)?
            }
            Some(decision) if decision.family.joint() => joint_head_config(&config, archive)?,
            Some(decision) if decision.family.scores_classes() => {
                super::class_head::with_head_size(&config)?
            }
            _ => config,
        };
        // the GGUF's template stands in for one the original repo's files leave out
        let files_give_template = paths
            .get_template_filename()
            .as_ref()
            .is_some_and(|file| template_file_has_chat_template(file))
            || paths.get_chat_template_explicit().is_some();
        let chat_template = if !files_give_template && self.chat_template.is_none() {
            get_gguf_chat_template_from_metadata(archive.metadata())?
        } else {
            None
        };
        let weights = if inference_quant::fv510::is_neutrino_packed_gguf(archive) {
            let wrapped: Arc<dyn inference_quant::QuantizedWeightSource> =
                Arc::new(inference_quant::fv510::NeutrinoGgufWeightSource::new(
                    source.clone(),
                    archive.clone(),
                )?);
            source
                .sharded_var_builder(Device::Cpu)
                .with_weight_source(wrapped)
        } else {
            source.sharded_var_builder(Device::Cpu)
        };
        Ok(PreparedSource {
            general_name: match archive.metadata().get("general.name") {
                Some(inference_tensor::quantized::gguf_file::Value::String(name)) => {
                    Some(name.clone())
                }
                _ => None,
            },
            config,
            weights,
            tokenizer: tokenizer.conversion.tokenizer,
            generation_config,
            chat_template,
            bos_token: tokenizer.conversion.bos,
            eos_token: tokenizer.conversion.eos,
            unk_token: tokenizer.conversion.unk,
            processor_config: None,
            preprocessor_config: None,
            source_weight_files: paths.get_weight_filenames().to_vec(),
            rope_pairing,
            label_decision,
            switch: None,
            overlays,
        })
    }

    /// The checkpoints a streamed measurement runs beside the model, bound as the model is.
    fn measure_overlays(
        &self,
        archive: &Arc<inference_quant::GgufArchive>,
        bindings: &dyn inference_quant::GgufBindingResolver,
        dtype: DType,
    ) -> Result<MeasureOverlays> {
        let mut overlays = MeasureOverlays::default();
        let source = GgufSource {
            archive: archive.clone(),
            bindings: bindings
                .native_names()
                .into_iter()
                .filter_map(|name| Some((name.clone(), bindings.resolve(&name)?)))
                .collect(),
            dtype,
        };
        let weights = |archive| source.weights(Arc::new(archive));
        let candidates = match &self.config.measure {
            Some(MeasureConfig::Hessians(HessiansConfig {
                twin: Some(twin), ..
            })) => {
                overlays.twin = Some(weights(archive.with_overlay(twin)?)?);
                return Ok(overlays);
            }
            Some(MeasureConfig::Score(score)) => &score.candidates,
            Some(MeasureConfig::Quantize(_)) => {
                overlays.source = Some(source);
                return Ok(overlays);
            }
            _ => return Ok(overlays),
        };
        for path in candidates {
            let mut candidate = StreamCandidate {
                name: path.display().to_string(),
                weights: weights(archive.with_overlay(path)?)?,
                layers: std::collections::BTreeSet::new(),
                embed: false,
                head: false,
            };
            for name in inference_quant::GgufArchive::open_file(path)?
                .tensors()
                .keys()
            {
                let layer = name
                    .strip_prefix(GGUF_LAYER_PREFIX)
                    .and_then(|rest| rest.split('.').next())
                    .and_then(|n| n.parse().ok());
                match (layer, name.as_str()) {
                    (Some(layer), _) => {
                        candidate.layers.insert(layer);
                    }
                    (None, GGUF_EMBEDDING) => candidate.embed = true,
                    (None, GGUF_HEAD) => candidate.head = true,
                    _ => bail!(
                        "candidate `{}` replaces `{name}`; a streamed one replaces layers, the embedding or the head \
                         (`--resident` takes any)",
                        path.display()
                    ),
                }
            }
            // tied, the embedding is the head too
            candidate.head |= candidate.embed && !archive.tensors().contains_key(GGUF_HEAD);
            overlays.candidates.push(candidate);
        }
        Ok(overlays)
    }

    fn resolve_tokenizer(
        &self,
        paths: &dyn ModelPaths,
        metadata: &HashMap<String, inference_tensor::quantized::gguf_file::Value>,
    ) -> Result<ResolvedGgufTokenizer> {
        let (path, fallback) = if let Some(tokenizer_json) = self.tokenizer_json.as_ref() {
            (PathBuf::from(tokenizer_json), TokenizerFallback::Strict)
        } else if paths.get_tokenizer_filename().as_os_str().is_empty() {
            return Ok(ResolvedGgufTokenizer {
                conversion: convert_gguf_metadata_to_hf_tokenizer(metadata)?,
                generation_config_compatible: true,
            });
        } else {
            (
                paths.get_tokenizer_filename().clone(),
                if self.model_id.is_none() {
                    TokenizerFallback::Automatic
                } else {
                    TokenizerFallback::ModelAssets
                },
            )
        };

        let external = match get_tokenizer(&path, None) {
            Ok(tokenizer) => validate_external_gguf_tokenizer(tokenizer, metadata),
            Err(error) if matches!(fallback, TokenizerFallback::ModelAssets) => {
                return Err(error).with_context(|| {
                    format!(
                        "Failed to load tokenizer from model assets `{}`",
                        path.display()
                    )
                });
            }
            Err(error) => Err(error),
        };
        resolve_tokenizer_candidate(&path, fallback, external, || {
            convert_gguf_metadata_to_hf_tokenizer(metadata)
        })
    }

    fn resolve_generation_config(
        &self,
        paths: &dyn ModelPaths,
        tokenizer: &ResolvedGgufTokenizer,
    ) -> Option<GenerationConfig> {
        let filename = paths.get_gen_conf_filename()?;
        if !tokenizer.generation_config_compatible {
            warn!(
                "Ignoring generation config `{}` because the external tokenizer was incompatible \
                 with the GGUF model",
                filename.display()
            );
            return None;
        }
        let config = match fs::read_to_string(filename)
            .with_context(|| format!("Failed to read `{}`", filename.display()))
            .and_then(|raw| {
                serde_json::from_str::<GenerationConfig>(&raw)
                    .context("Failed to parse generation_config.json")
            }) {
            Ok(config) => config,
            Err(error) => {
                warn!("Ignoring generation config: {error:#}");
                return None;
            }
        };
        if let Err(error) =
            config.validate_token_ids(tokenizer.conversion.tokenizer.get_vocab_size(true))
        {
            warn!("Ignoring generation config: {error}");
            return None;
        }
        Some(config)
    }

    fn load_native_normal(
        &self,
        args: NativeNormalLoadArgs<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let NativeNormalLoadArgs { paths, options } = args;
        let mut archive = inference_quant::GgufArchive::open(paths.get_weight_filenames())?;
        // read through its decoder's translation, then loaded as an embedder
        let decoder_embedding = DecoderEmbeddingGguf::from_metadata(archive.metadata());
        if let Some(decoder) = decoder_embedding {
            archive.rename_architecture(decoder.decoder_architecture())?;
        }
        alias_decision_architecture(&mut archive)?;
        if is_architecture(&archive, JINA_BERT_V3) {
            merge_task_adapters(&mut archive, paths.get_weight_filenames())?;
        }
        if is_d1_omni(&archive) {
            return self.load_d1_omni(Arc::new(archive), paths, options);
        }
        let archive = Arc::new(archive);
        let architecture = match archive.metadata_value("general.architecture") {
            Some(inference_tensor::quantized::gguf_file::Value::String(value)) => value.as_str(),
            Some(value) => {
                bail!("GGUF `general.architecture` must be a string, got {value:?}")
            }
            None => bail!("GGUF metadata is missing `general.architecture`"),
        };
        if architecture == LAYA_ARCHITECTURE
            && is_decision_type(&archive, LAYA_ARCHITECTURE, LAYA_TYPE)
        {
            return self.load_laya(archive, paths, options);
        }
        if let Some(encoder) = EmbeddingGgufArchitecture::from_architecture(architecture) {
            return self.load_native_embedding(archive, encoder, paths, options);
        }
        #[cfg(not(feature = "models-gemma"))]
        if architecture.eq_ignore_ascii_case("gemma3") {
            bail!("GGUF Gemma 3 models are not built in; enable the `models-gemma` feature");
        }
        #[cfg(feature = "models-gemma")]
        if architecture.eq_ignore_ascii_case("gemma3") {
            return self.load_native_gemma3_text(archive, NativeNormalLoadArgs { paths, options });
        }
        let metadata_keys = archive
            .metadata()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let tensor_names = archive
            .tensors()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let metadata_string = |key| match archive.metadata_value(key) {
            Some(inference_tensor::quantized::gguf_file::Value::String(value)) => {
                Some(value.as_str())
            }
            _ => None,
        };
        // the text half of these runs on their multimodal models without the towers
        if is_text_only_multimodal_architecture(architecture) {
            return self.load_native_multimodal(NativeMultimodalLoadArgs {
                paths,
                mmproj_paths: &[],
                speech_paths: None,
                token_source: None,
                revision: None,
                options,
            });
        }
        if requires_multimodal_projector(architecture) {
            bail!(
                "GGUF architecture `{architecture}` is supported only as a multimodal model. Pass \
                 its companion projector with `--mmproj <file>`, or load from a GGUF repository \
                 that publishes one; text-only `{architecture}` checkpoints are not supported"
            );
        }
        let descriptor = GgufDescriptor::new(architecture, &metadata_keys, &tensor_names)?
            .with_model_identity(
                metadata_string("general.name"),
                metadata_string("general.basename"),
            );

        // a repository's safetensors config describes the encoder, not the decoder translation the GGUF takes
        let external_config =
            if paths.get_config_filename().as_os_str().is_empty() || decoder_embedding.is_some() {
                None
            } else {
                Some(inference_nn::loaders::encode_non_finite_floats(
                    &fs::read_to_string(paths.get_config_filename())?,
                ))
            };
        let explicit_loader = external_config
            .as_deref()
            .map(normal_loader_hint_from_external_config)
            .transpose()?;
        let explicit_loader = explicit_loader.flatten();
        let resolved = resolve_native_adapter(&descriptor, explicit_loader)?;
        let mut rope_pairing = decoder_embedding
            .and_then(DecoderEmbeddingGguf::rope_pairing)
            .unwrap_or(
                crate::gguf::normal_registry::schema_for(descriptor.architecture).rope_pairing,
            );
        // llama.cpp permutes glm4 Q/K weights to half-split whenever M-RoPE dimension sections are present.
        if descriptor.architecture == crate::gguf::normal_registry::CanonicalGgufArchitecture::Glm4
            && archive
                .metadata()
                .get("glm4.rope.dimension_sections")
                .is_some_and(|v| {
                    matches!(
                        v,
                        inference_tensor::quantized::gguf_file::Value::Array(items)
                            if items.iter().any(|item| match item {
                                inference_tensor::quantized::gguf_file::Value::I32(n) => *n > 0,
                                inference_tensor::quantized::gguf_file::Value::U32(n) => *n > 0,
                                _ => false,
                            })
                    )
                })
        {
            rope_pairing = RopePairing::HalfSplit;
        }
        debug!(
            "Loading GGUF architecture `{}` through native {:?} ({:?}, layouts {:?})",
            descriptor.architecture,
            resolved.adapter.loader,
            resolved.reason,
            resolved.adapter.layouts
        );
        let loader_type = resolved.adapter.loader.clone();
        let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
        let config = match external_config {
            Some(config) => {
                let config = normalize_external_normal_config(
                    &loader_type,
                    descriptor.architecture,
                    &config,
                )?;
                let config = add_metadata_fields(&loader_type, config, archive.metadata())?;
                tie_head_as_stored(config, &tensor_names)?
            }
            None => synthesize_normal_config(&loader_type, archive.metadata(), &tensor_names)?,
        };
        let config = match &self.config.hf_config_overrides {
            Some(overrides) => overrides.apply(&config)?,
            None => config,
        };
        let config = stamp_qk_rope_layout(&config, rope_pairing)?;
        let bindings = build_normal_bindings(&archive, &loader_type, descriptor.architecture)?;
        if let Some(decoder) = decoder_embedding {
            let config = with_architecture(&config, decoder.class())?;
            let mut source =
                self.prepare_source(&archive, &bindings, paths, &options, config, rope_pairing)?;
            add_encoder_specials(&mut source.tokenizer, archive.metadata())?;
            let loader_type = match decoder {
                DecoderEmbeddingGguf::EuroBert | DecoderEmbeddingGguf::LlamaEmbed => {
                    EmbeddingLoaderType::LlamaEmbedding
                }
                DecoderEmbeddingGguf::Qwen3 => EmbeddingLoaderType::Qwen3Embedding,
            };
            return self.load_prepared_embedding(
                loader_type,
                source,
                decoder.pooling(&archive)?,
                paths,
                options,
            );
        }
        let switch = switch_routing(&archive)?;
        let mut bindings = bindings;
        if switch.is_some() {
            // the stacked adapter factors, read under their own names once the model's LoRA sites exist
            for name in archive.tensors().keys().filter(|name| {
                SWITCH_FACTOR_SUFFIXES
                    .iter()
                    .any(|suffix| name.ends_with(suffix))
            }) {
                bindings.insert(
                    name.clone(),
                    inference_quant::GgufTensorBinding::tensor(name.clone()),
                );
            }
        }
        let auto_dtype = self.source_dtype(options.dtype, &*loader_type.loader()?, &config);
        let options = LoadOptions {
            dtype: &auto_dtype,
            ..options
        };
        let mut source =
            self.prepare_source(&archive, &bindings, paths, &options, config, rope_pairing)?;
        source.switch = switch.map(Arc::new);
        let mut loader = NormalLoaderBuilder::new(
            NormalSpecificConfig {
                topology: self.config.topology.clone(),
                organization: self.config.organization,
                write_uqff: self.config.write_uqff.clone(),
                imatrix: self.config.imatrix.clone(),
                calibration_file: self.config.calibration_file.clone(),
                measure: self.config.measure.clone(),
                exl3_out: None,
                hf_cache_path: self.config.hf_cache_path.clone(),
                matformer_config_path: self.config.matformer_config_path.clone(),
                matformer_slice_name: self.config.matformer_slice_name.clone(),
                max_model_len: self.config.max_model_len,
                residual_activations: self.config.residual_activations,
                ..Default::default()
            },
            None,
            None,
            Some(self.quantized_model_id.clone()),
            self.no_kv_cache,
            self.jinja_explicit.clone(),
        )
        .with_mtp(self.config.mtp)
        .with_mtp_checkpoint(self.config.mtp_checkpoint.clone());
        if let Some(dynamic_lora) = self.dynamic_lora.as_ref() {
            loader = loader.with_lora(dynamic_lora.adapters.clone(), dynamic_lora.runtime);
        }
        let loader = loader.build_with_source(loader_type, source, self.kind.clone())?;
        loader.load_model_from_path(paths, options)
    }

    /// An encoder GGUF (BERT, Nomic BERT) as an embedding model: its synthesized config, its tensors by their
    /// native names, and the pooling its metadata names.
    fn load_native_embedding(
        &self,
        archive: Arc<inference_quant::GgufArchive>,
        encoder: EmbeddingGgufArchitecture,
        paths: &dyn ModelPaths,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let config = synthesize_embedding_config(&archive, encoder)?;
        let bindings = build_embedding_bindings(&archive, encoder)?;
        let pooling = embedding_pooling(&archive, encoder)?;
        // encoders take no rope layout stamp; the pairing is unused past the source
        let mut source = self.prepare_source(
            &archive,
            &bindings,
            paths,
            &options,
            config,
            RopePairing::HalfSplit,
        )?;
        add_encoder_specials(&mut source.tokenizer, archive.metadata())?;
        let loader_type = match encoder {
            EmbeddingGgufArchitecture::Bert
            | EmbeddingGgufArchitecture::JinaBertV2
            | EmbeddingGgufArchitecture::JinaBertV3 => EmbeddingLoaderType::Bert,
            EmbeddingGgufArchitecture::NomicBert | EmbeddingGgufArchitecture::NomicBertMoe => {
                EmbeddingLoaderType::NomicBert
            }
            EmbeddingGgufArchitecture::ModernBert => EmbeddingLoaderType::ModernBert,
            EmbeddingGgufArchitecture::NeoBert => EmbeddingLoaderType::NeoBert,
            EmbeddingGgufArchitecture::GemmaEmbedding2 => EmbeddingLoaderType::EmbeddingGemma2,
        };
        self.load_prepared_embedding(loader_type, source, pooling, paths, options)
    }

    /// laya and Julia-1 as llama.cpp writes them: a ModernBERT whose last `decision.block_count` blocks are the decision
    /// head, under the safetensors checkpoint's names, with its decision section built from the metadata.
    fn load_laya(
        &self,
        archive: Arc<inference_quant::GgufArchive>,
        paths: &dyn ModelPaths,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let (config, trunk, head_layers, width) = laya_config(&archive)?;
        let mut bindings = inference_quant::GgufBindingMap::new();
        let encoder = build_embedding_bindings(&archive, EmbeddingGgufArchitecture::ModernBert)?;
        for (native, binding) in encoder.iter() {
            // the encoder's own layers only; the head blocks bind below under the head's names
            let head_block = native
                .strip_prefix("layers.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|layer| layer.parse::<usize>().ok())
                .is_some_and(|layer| layer >= trunk);
            if !head_block {
                bindings.insert(format!("{LAYA_ENCODER}.{native}"), binding.clone());
            }
        }
        let mut bind = |native: String, gguf: String| {
            if archive.tensors().contains_key(&gguf) {
                bindings.insert(native, inference_quant::GgufTensorBinding::tensor(gguf));
            }
        };
        for i in 0..head_layers {
            let (ours, theirs) = (format!("head.layers.{i}"), format!("blk.{}", trunk + i));
            for (module, role) in LAYA_HEAD_BLOCK {
                for part in ["weight", "bias"] {
                    bind(
                        format!("{ours}.{module}.{part}"),
                        format!("{theirs}.{role}.{part}"),
                    );
                }
            }
            // torch keeps the head's q, k and v as one `in_proj`, which the converter writes as `attn_qkv`
            bind(
                format!("{ours}.self_attn.in_proj_weight"),
                format!("{theirs}.attn_qkv.weight"),
            );
            bind(
                format!("{ours}.self_attn.in_proj_bias"),
                format!("{theirs}.attn_qkv.bias"),
            );
        }
        for (ours, theirs) in LAYA_HEAD_TENSORS {
            bind(ours.to_string(), theirs.to_string());
        }
        // the scorer's last projection is a 1-D GGUF tensor
        bindings.insert(
            LAYA_SCORER_OUT.to_string(),
            inference_quant::GgufTensorBinding::tensor(LAYA_SCORER_OUT_TENSOR)
                .reshape(vec![1, width]),
        );
        let source = self.prepare_source(
            &archive,
            &bindings,
            paths,
            &options,
            config,
            RopePairing::HalfSplit,
        )?;
        let config = laya_decision(&archive, &source.tokenizer, &source.config)?;
        self.load_prepared_embedding(
            EmbeddingLoaderType::ModernBertDecision,
            PreparedSource { config, ..source },
            EmbeddingGgufPooling::Rank,
            paths,
            options,
        )
    }

    /// d1-omni: its trunk and head under their GGUF names, with the decision profile that renders its prompts.
    fn load_d1_omni(
        &self,
        archive: Arc<inference_quant::GgufArchive>,
        paths: &dyn ModelPaths,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let config = d1_omni_config(&archive)?;
        let mut bindings = inference_quant::GgufBindingMap::new();
        for name in archive.tensors().keys() {
            bindings.insert(
                name.clone(),
                inference_quant::GgufTensorBinding::tensor(name.clone()),
            );
        }
        let has_vision = archive.tensors().contains_key(D1_OMNI_PATCH_TENSOR);
        if has_vision {
            crate::gguf::lfm2_vl_bindings::bind_lfm2_vl_vision(&archive, &mut bindings)?;
        }
        let has_audio = archive.tensors().contains_key(D1_OMNI_AUDIO_CONV_TENSOR);
        if has_audio {
            crate::gguf::lfm2_audio_bindings::bind_lfm2_audio_encoder(&archive, &mut bindings)?;
        }
        let mut source = self.prepare_source(
            &archive,
            &bindings,
            paths,
            &options,
            config,
            RopePairing::HalfSplit,
        )?;
        if has_vision || has_audio {
            source.label_decision = source.label_decision.map(|decision| {
                let mut decision = (*decision).clone();
                let marker = |loaded: bool| loaded.then(|| D1_OMNI_MEDIA_MARKER.to_string());
                decision.image_placeholder = marker(has_vision);
                decision.audio_placeholder = marker(has_audio);
                Arc::new(decision)
            });
        }
        self.load_prepared_embedding(
            EmbeddingLoaderType::Lfm2Decision,
            source,
            EmbeddingGgufPooling::Rank,
            paths,
            options,
        )
    }

    /// A GGUF translated to `loader_type`'s config and tensor names, run as an embedder pooled as it names.
    fn load_prepared_embedding(
        &self,
        loader_type: EmbeddingLoaderType,
        source: PreparedSource,
        pooling: EmbeddingGgufPooling,
        paths: &dyn ModelPaths,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let loader = EmbeddingLoaderBuilder::new(
            EmbeddingSpecificConfig {
                topology: self.config.topology.clone(),
                write_uqff: self.config.write_uqff.clone(),
                imatrix: self.config.imatrix.clone(),
                calibration_file: self.config.calibration_file.clone(),
                hf_cache_path: self.config.hf_cache_path.clone(),
                ..Default::default()
            },
            None,
            Some(self.quantized_model_id.clone()),
        )
        .build_with_source(loader_type, source, pooling)?;
        loader.load_model_from_path(paths, options)
    }

    #[cfg(feature = "models-gemma")]
    fn load_native_gemma3_text(
        &self,
        archive: Arc<inference_quant::GgufArchive>,
        args: NativeNormalLoadArgs<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let NativeNormalLoadArgs { paths, options } = args;
        let external_config = if paths.get_config_filename().as_os_str().is_empty() {
            None
        } else {
            Some(inference_nn::loaders::encode_non_finite_floats(
                &fs::read_to_string(paths.get_config_filename())?,
            ))
        };
        let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
        let config = prepare_gemma3_text_config(
            external_config.as_deref(),
            archive.metadata(),
            &tensor_names,
        )?;
        let config = stamp_qk_rope_layout(&config, RopePairing::HalfSplit)?;
        let loader_type = MultimodalLoaderType::Gemma3;
        let auto_dtype = self.source_dtype(options.dtype, &*loader_type.loader()?, &config);
        let options = LoadOptions {
            dtype: &auto_dtype,
            ..options
        };
        let use_language_model_prefix = gemma3_text_uses_language_model_prefix(&config)?;
        let bindings = build_gemma3_text_bindings(&archive, use_language_model_prefix)?;
        let source = self.prepare_source(
            &archive,
            &bindings,
            paths,
            &options,
            config,
            RopePairing::HalfSplit,
        )?;
        let mut loader = MultimodalLoaderBuilder::new(
            self.config.multimodal_config(),
            None,
            None,
            Some(self.quantized_model_id.clone()),
            self.jinja_explicit.clone(),
        )
        .with_encoder_cache_memory_bytes(self.encoder_cache_memory_bytes);
        if let Some(dynamic_lora) = self.dynamic_lora.as_ref() {
            loader = loader.with_lora(dynamic_lora.adapters.clone(), dynamic_lora.runtime);
        }
        let loader = loader.build_with_source(loader_type, source, self.kind.clone())?;
        loader.load_model_from_path(paths, options)
    }

    fn load_native_multimodal(
        &self,
        args: NativeMultimodalLoadArgs<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let NativeMultimodalLoadArgs {
            paths,
            mmproj_paths,
            speech_paths,
            token_source,
            revision,
            options,
        } = args;
        if !matches!(self.kind, ModelKind::GgufQuantized { .. }) && self.dynamic_lora.is_none() {
            bail!("multimodal GGUF does not support legacy GGUF adapters");
        }
        let mut archive = inference_quant::GgufArchive::open(paths.get_weight_filenames())?;
        alias_decision_architecture(&mut archive)?;
        // d1-omni runs as an embedder with its projector's towers in the same load
        if is_d1_omni(&archive) {
            archive
                .merge_components(inference_quant::GgufArchive::open_components(mmproj_paths)?)?;
            return self.load_d1_omni(Arc::new(archive), paths, options);
        }
        let architecture = match archive.metadata_value("general.architecture") {
            Some(inference_tensor::quantized::gguf_file::Value::String(value)) => value.clone(),
            Some(value) => {
                bail!("GGUF `general.architecture` must be a string, got {value:?}")
            }
            None => bail!("GGUF metadata is missing `general.architecture`"),
        };
        if !mmproj_paths.is_empty() {
            archive
                .merge_components(inference_quant::GgufArchive::open_components(mmproj_paths)?)?;
        }
        for (path, prefix) in speech_paths.iter().flatten().zip([
            lfm2_audio_bindings::VOCODER_PREFIX,
            lfm2_audio_bindings::DETOKENIZER_PREFIX,
        ]) {
            archive.merge_prefixed(inference_quant::GgufArchive::open_file(path)?, prefix);
        }
        let archive = Arc::new(archive);
        // MiniCPM-V and Fish Realtime put towers of their own in front of Qwen3.5
        let has_own_tower = multimodal_vision_registry::is_native_multimodal_gguf(&archive)?;

        let (loader_type, bindings, rope_pairing, synthesized_config) = match architecture.as_str()
        {
            "gemma4" => (
                MultimodalLoaderType::Gemma4,
                build_gemma4_bindings(&archive)?,
                RopePairing::HalfSplit,
                None,
            ),
            // `exaone4` reaches here only with a projector (EXAONE 4.5's); alone it is EXAONE 4.0's text model
            "qwen2vl" | "qwen3vl" | "qwen3vlmoe" | "qwen35" | "qwen35moe" | "qwen4exp"
            | "exaone4"
                if !has_own_tower =>
            {
                (
                    qwen_multimodal_loader_type(&archive)?,
                    build_qwen_multimodal_bindings(&archive)?,
                    RopePairing::HalfSplit,
                    synthesize_qwen_multimodal_config(&archive)?,
                )
            }
            architecture => {
                let Some(resolved) = resolve_native_multimodal_gguf(&archive)? else {
                    bail!(
                        "multimodal GGUF architecture `{architecture}` is not supported by the native multimodal loader"
                    );
                };
                (
                    resolved.loader_type,
                    resolved.bindings,
                    resolved.rope_pairing,
                    resolved.config,
                )
            }
        };
        let config_missing = paths.get_config_filename().as_os_str().is_empty();
        let mut synthesized_preprocessor = None;
        let synthesized_config = match synthesized_config {
            None if config_missing && self.model_id.is_none() && !has_own_tower => {
                qwen_multimodal_bindings::synthesize_qwen35_vl_configs(&archive)?.map(
                    |[config, preprocessor]| {
                        synthesized_preprocessor = Some(preprocessor);
                        config
                    },
                )
            }
            config => config,
        };
        let config = if !config_missing {
            inference_nn::loaders::encode_non_finite_floats(&fs::read_to_string(
                paths.get_config_filename(),
            )?)
        } else if let Some(config) = synthesized_config {
            config
        } else if let Some(tok_model_id) = self.model_id.as_deref() {
            if let Some(token_source) = token_source {
                // If listing fell back to a partial local cache without `config.json`, try fetching directly so
                // any network/HF error surfaces instead of falsely reporting the file absent.
                let revision = revision.unwrap_or("main");
                let api = build_api(token_source, !options.silent)?.repo(Repo::with_revision(
                    tok_model_id.to_string(),
                    RepoType::Model,
                    revision.to_string(),
                ));
                let tok_path = Path::new(tok_model_id);
                match try_get_file(&api, tok_path, "config.json", revision) {
                    Ok(Some(path)) => {
                        inference_nn::loaders::encode_non_finite_floats(&fs::read_to_string(path)?)
                    }
                    Ok(None) => {
                        return Err(missing_multimodal_config_error(
                            &architecture,
                            Some(tok_model_id),
                        ));
                    }
                    Err(err) => {
                        return Err(hf_api_error(tok_path, Some("config.json"), revision, &err));
                    }
                }
            } else {
                return Err(missing_multimodal_config_error(
                    &architecture,
                    Some(tok_model_id),
                ));
            }
        } else {
            return Err(missing_multimodal_config_error(&architecture, None));
        };
        let config =
            if is_text_only_multimodal_architecture(&architecture) && mmproj_paths.is_empty() {
                without_tower_configs(&config)?
            } else {
                config
            };
        let collapsed_temporal =
            !mmproj_paths.is_empty() && !archive.contains_tensor(TEMPORAL_PATCH_EMBED_SECOND);
        let config = prepare_native_multimodal_config(&loader_type, &config, collapsed_temporal)?;
        let config = match loader_type {
            MultimodalLoaderType::Lfm2Audio => {
                lfm2_audio_bindings::with_speech_config(&archive, &config)?
            }
            _ => config,
        };
        let config = stamp_qk_rope_layout(&config, rope_pairing)?;
        #[cfg(feature = "models-gemma")]
        if architecture == "gemma3" {
            ensure_gemma3_vision_config(&config)?;
        }
        let template_overrides_gguf = loader_type.loader()?.template_overrides_gguf(&config);
        let auto_dtype = self.source_dtype(options.dtype, &*loader_type.loader()?, &config);
        let options = LoadOptions {
            dtype: &auto_dtype,
            ..options
        };
        let mut source =
            self.prepare_source(&archive, &bindings, paths, &options, config, rope_pairing)?;
        if template_overrides_gguf {
            source.chat_template = None;
        }
        if loader_type == MultimodalLoaderType::NemotronTranscribe {
            use crate::gguf::nemotron_transcribe_bindings as transcribe;
            transcribe::ensure_nemotron_transcribe_audio_token(
                &mut source.tokenizer,
                &source.config,
            )?;
            // only in place of the text GGUF's own; a template from files or the command line stays
            if source.chat_template.is_some()
                && let Some(template) = transcribe::nemotron_transcribe_chat_template(&archive)?
            {
                source.chat_template = Some(template);
            }
        }
        // a projector written from the checkpoint carries its template, media parts and all
        if source.chat_template.is_some()
            && let Some(inference_tensor::quantized::gguf_file::Value::String(template)) =
                archive.metadata_value(crate::gguf::mmproj_writer::CHAT_TEMPLATE_KEY)
        {
            source.chat_template = Some(template.clone());
        }
        #[cfg(feature = "models-gemma")]
        let source = {
            let mut source = source;
            if architecture == "gemma3" {
                ensure_gemma3_image_token(&mut source.tokenizer, &source.config)?;
            }
            source
        };
        let processor_config = paths
            .get_processor_config()
            .as_ref()
            .map(fs::read_to_string)
            .transpose()?;
        let preprocessor_config = paths
            .get_preprocessor_config()
            .as_ref()
            .map(fs::read_to_string)
            .transpose()?
            .or(synthesized_preprocessor);
        let mut source_weight_files = paths.get_weight_filenames().to_vec();
        source_weight_files.extend_from_slice(mmproj_paths);
        source_weight_files.extend(speech_paths.into_iter().flatten());
        let source = PreparedSource {
            processor_config,
            preprocessor_config,
            source_weight_files,
            ..source
        };
        let mut loader = MultimodalLoaderBuilder::new(
            self.config.multimodal_config(),
            None,
            None,
            Some(self.quantized_model_id.clone()),
            self.jinja_explicit.clone(),
        )
        .with_encoder_cache_memory_bytes(self.encoder_cache_memory_bytes)
        .with_mtp(self.config.mtp)
        .with_mtp_checkpoint(self.config.mtp_checkpoint.clone());
        if let Some(dynamic_lora) = self.dynamic_lora.as_ref() {
            loader = loader.with_lora(dynamic_lora.adapters.clone(), dynamic_lora.runtime);
        }
        let loader = loader.build_with_source(loader_type, source, self.kind.clone())?;
        loader.load_model_from_path(paths, options)
    }

    /// The `lora-*.gguf` files the GGUF repository lists beside its weights.
    fn repository_task_adapters(
        &self,
        token_source: &TokenSource,
        revision: &str,
        silent: bool,
    ) -> Result<Vec<String>> {
        let api = build_api(token_source, !silent)?.repo(Repo::with_revision(
            self.quantized_model_id.clone(),
            RepoType::Model,
            revision.to_string(),
        ));
        let files = list_repo_files(&api, Path::new(&self.quantized_model_id), true, revision)?;
        Ok(files
            .into_iter()
            .filter(|file| is_task_adapter_file(file))
            .collect())
    }

    /// The `vocoder-*.gguf` and `tokenizer-*.gguf` an LFM2-Audio repository has beside its projector, of the text
    /// GGUF's quantization, else the only ones there.
    fn speech_companions(
        &self,
        mmproj_paths: &[PathBuf],
        token_source: &TokenSource,
        revision: &str,
        silent: bool,
    ) -> Result<Option<[String; 2]>> {
        // Gemma 4 and Muse Glimmer load without a projector
        if mmproj_paths.is_empty() {
            return Ok(None);
        }
        let is_lfm2_audio = inference_quant::GgufArchive::open_components(mmproj_paths)?
            .iter()
            .any(|projector| {
                PROJECTOR_TYPE_KEYS.iter().any(|key| {
                    matches!(
                        projector.metadata_value(key),
                        Some(inference_tensor::quantized::gguf_file::Value::String(value))
                            if value == lfm2_audio_bindings::PROJECTOR
                    )
                })
            });
        let Some(weights) = self.quantized_filenames.first().filter(|_| is_lfm2_audio) else {
            return Ok(None);
        };
        let api = build_api(token_source, !silent)?.repo(Repo::with_revision(
            self.quantized_model_id.clone(),
            RepoType::Model,
            revision.to_string(),
        ));
        let files = list_repo_files(&api, Path::new(&self.quantized_model_id), true, revision)?;
        Ok(speech_companion_files(weights, &files))
    }

    fn infer_multimodal_asset_paths(
        &self,
        paths: &dyn ModelPaths,
        mmproj_paths: &[PathBuf],
        token_source: &TokenSource,
        silent: bool,
    ) -> Result<Option<LocalModelPaths<PathBuf>>> {
        if self.model_id.is_some() {
            return Ok(None);
        }

        if !paths.get_config_filename().as_os_str().is_empty()
            && paths.get_preprocessor_config().is_some()
            && paths.get_processor_config().is_some()
            && !paths.get_tokenizer_filename().as_os_str().is_empty()
        {
            return Ok(None);
        }

        let config_missing = paths.get_config_filename().as_os_str().is_empty();
        let mut model_archive = inference_quant::GgufArchive::open(paths.get_weight_filenames())?;
        alias_decision_architecture(&mut model_archive)?;
        let projector_archives = if mmproj_paths.is_empty() {
            Vec::new()
        } else {
            inference_quant::GgufArchive::open_components(mmproj_paths)?
        };
        // its base models (an encoder's and a text model's) are not the repository the pair came from
        if config_missing && describes_own_config(&model_archive, &projector_archives) {
            return Ok(None);
        }
        let projector_labels = projector_archives
            .iter()
            .enumerate()
            .map(|(index, archive)| {
                format!(
                    "projector {} (`{}`)",
                    index + 1,
                    archive.shards()[0].path().display()
                )
            })
            .collect::<Vec<_>>();
        let inferred_model_id = infer_hf_base_model_id(
            std::iter::once(("model", model_archive.metadata())).chain(
                projector_labels
                    .iter()
                    .zip(&projector_archives)
                    .map(|(label, archive)| (label.as_str(), archive.metadata())),
            ),
        );
        let inferred_model_id = match inferred_model_id {
            Ok(inferred_model_id) => inferred_model_id,
            Err(error) if config_missing => {
                return Err(error).context(
                    "Cannot infer original model assets from GGUF base-model metadata; pass \
                     `--tok-model-id <original-model-id>` to override it",
                );
            }
            Err(error) => {
                warn!(
                    "Could not infer optional GGUF processor assets from base-model metadata: \
                     {error}"
                );
                return Ok(None);
            }
        };
        let Some(inferred_model_id) = inferred_model_id else {
            let synthesized = projects(
                &model_archive,
                &projector_archives,
                qwen_multimodal_bindings::needs_no_base_model,
            );
            if config_missing && !synthesized {
                bail!(
                    "multimodal GGUF requires its original `config.json`, but the GGUF files do \
                     not identify one unambiguous Hugging Face base model; pass \
                     `--tok-model-id <original-model-id>`"
                );
            }
            return Ok(None);
        };

        let revision = "main";
        let api = match build_api(token_source, !silent) {
            Ok(api) => api,
            Err(error) if config_missing => return Err(error),
            Err(error) => {
                warn!("Could not prepare optional GGUF processor asset discovery: {error}");
                return Ok(None);
            }
        };
        let api = api.repo(Repo::with_revision(
            inferred_model_id.clone(),
            RepoType::Model,
            revision.to_string(),
        ));
        let model_id = Path::new(&inferred_model_id);
        let files = match list_repo_files(&api, model_id, true, revision) {
            Ok(files) => files,
            Err(error) if config_missing => return Err(error),
            Err(error) => {
                warn!(
                    "Could not discover optional GGUF processor assets from \
                     `{inferred_model_id}`: {error}"
                );
                return Ok(None);
            }
        };
        let get_optional = |filename: &str| -> Option<PathBuf> {
            if files.iter().any(|file| file == filename) {
                match get_file(&api, model_id, filename, revision) {
                    Ok(path) => Some(path),
                    Err(error) => {
                        warn!(
                            "Could not load optional GGUF processor asset `{filename}` from \
                             `{inferred_model_id}`: {error}"
                        );
                        None
                    }
                }
            } else {
                None
            }
        };

        let config_filename = if config_missing {
            let Some(config_name) = preferred_hf_config(&files) else {
                bail!(
                    "GGUF base model `{inferred_model_id}` has no `config.json` or `params.json`; \
                     pass `--tok-model-id <original-model-id>`"
                );
            };
            get_file(&api, model_id, config_name, revision)?
        } else {
            paths.get_config_filename().clone()
        };
        let preprocessor_config = match paths.get_preprocessor_config() {
            Some(filename) => Some(filename.clone()),
            None => get_optional("preprocessor_config.json"),
        };
        let video_preprocessor_config = paths
            .get_video_preprocessor_config()
            .cloned()
            .or_else(|| get_optional("video_preprocessor_config.json"));
        let processor_config = match paths.get_processor_config() {
            Some(filename) => Some(filename.clone()),
            None => get_optional("processor_config.json"),
        };
        let tokenizer_filename = if paths.get_tokenizer_filename().as_os_str().is_empty() {
            get_optional("tokenizer.json").unwrap_or_default()
        } else {
            paths.get_tokenizer_filename().clone()
        };
        let gen_conf = paths
            .get_gen_conf_filename()
            .cloned()
            .or_else(|| get_optional("generation_config.json"));

        info!("Using GGUF base-model assets from `{inferred_model_id}`.");
        Ok(Some(LocalModelPaths {
            tokenizer_filename,
            config_filename,
            template_filename: paths.get_template_filename().clone(),
            filenames: paths.get_weight_filenames().to_vec(),
            adapter_paths: paths.get_adapter_paths().clone(),
            gen_conf,
            preprocessor_config,
            video_preprocessor_config,
            processor_config,
            chat_template_json_filename: paths.get_chat_template_explicit().clone(),
            companion_config: None,
            alignment_tokenizer: None,
            audio_codec_config: None,
            prompt_encoder: None,
        }))
    }
}

impl Loader for GGUFLoader {
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let silent = options.silent;
        let _progress_guard = ProgressScopeGuard::new(silent);
        super::loading::install_hf_cache(self.config.hf_cache_path.clone());
        let revision = revision.unwrap_or_else(|| "main".to_string());
        if self.mmproj_filenames.as_ref().is_some_and(|filenames| {
            filenames.is_empty() || filenames.iter().any(|filename| filename.trim().is_empty())
        }) {
            bail!("multimodal GGUF requires at least one nonempty projector filename");
        }
        let request = |quantized_filenames| super::paths::GgufPathsRequest {
            model_id: self.model_id.as_deref(),
            quantized_model_id: &self.quantized_model_id,
            quantized_filenames,
            chat_template: self.chat_template.as_deref(),
            token_source: &token_source,
            revision: Some(revision.clone()),
            silent,
        };
        let paths = super::paths::get_paths_gguf(
            request(&self.quantized_filenames),
            self.dynamic_lora_adapters(),
        )?;
        if let [file] = self.quantized_filenames.as_slice()
            && let [path] = paths.get_weight_filenames()
            && let Some(loader) =
                super::audiocpp::speech_loader(&self.quantized_model_id, file, path)?
        {
            return loader.load_model_from_hf(Some(revision), token_source, options);
        }
        if let [path] = paths.get_weight_filenames()
            && is_cohere_asr_v2_gguf(path)
        {
            let projector = match self.mmproj_filenames.as_ref() {
                Some(files) => super::paths::get_paths_gguf(request(files), None)?
                    .get_weight_filenames()
                    .first()
                    .cloned(),
                None => None,
            };
            return super::transcription::load_cohere_asr_v2_gguf(
                &self.quantized_model_id,
                path.clone(),
                projector,
                options,
            );
        }
        if let [path] = paths.get_weight_filenames() {
            let (laid_out, translator) = match &self.mmproj_filenames {
                Some(files) => {
                    let beside = super::paths::get_paths_gguf(request(files), None)?;
                    let given =
                        [std::slice::from_ref(path), beside.get_weight_filenames()].concat();
                    (
                        super::speech::given_layout(&given),
                        super::transcription::given_hibiki(&given),
                    )
                }
                None => {
                    let path = path.to_string_lossy();
                    (
                        super::speech::local_layout(&path)?,
                        super::transcription::hibiki_ggufs(&path)?,
                    )
                }
            };
            if let Some(found) = translator {
                let id = &self.quantized_model_id;
                return super::transcription::load_hibiki(id, found, options);
            }
            if let Some((arch, found)) = laid_out {
                let loader = super::SpeechLoader {
                    model_id: self.quantized_model_id.clone(),
                    dac_model_id: None,
                    arch: Some(arch),
                    cfg: None,
                };
                return loader.load_layout(arch, found, options);
            }
        }
        let archive = inference_quant::GgufArchive::open(paths.get_weight_filenames())?;
        if is_chatterbox(&archive) {
            return Err(super::speech::chatterbox_gguf_refusal(
                &self.quantized_model_id,
            ));
        }
        // a jina-bert-v3 GGUF's task adapters, fetched beside it for the load to find
        if is_architecture(&archive, JINA_BERT_V3) {
            let adapters = self.repository_task_adapters(&token_source, &revision, silent)?;
            if !adapters.is_empty() {
                super::paths::get_paths_gguf(
                    super::paths::GgufPathsRequest {
                        quantized_filenames: &adapters,
                        ..request(&self.quantized_filenames)
                    },
                    None,
                )?;
            }
        }
        let mmproj_paths = match self.mmproj_filenames.as_ref() {
            Some(filenames) => {
                let projector_paths = || -> Result<Vec<PathBuf>> {
                    let paths = super::paths::get_paths_gguf(request(filenames), None)?;
                    Ok(paths.get_weight_filenames().to_vec())
                };
                let mut archive = inference_quant::GgufArchive::open(paths.get_weight_filenames())?;
                match encoder_architecture(&archive) {
                    Some(encoder) if encoder.takes_projector() => {
                        let projector = projector_paths()?;
                        archive.merge_components(inference_quant::GgufArchive::open_components(
                            &projector,
                        )?)?;
                        let archive = Arc::new(archive);
                        return self.load_native_embedding(archive, encoder, &paths, options);
                    }
                    Some(_) => {
                        warn!(
                            "This encoder embeds text only; `{}` is not loaded",
                            filenames.join("`, `")
                        );
                        None
                    }
                    None => Some(projector_paths()?),
                }
            }
            None if is_text_only_multimodal(paths.get_weight_filenames())? => Some(Vec::new()),
            None => None,
        };
        if let Some(mmproj_paths) = mmproj_paths {
            let speech_files = self
                .speech_companions(&mmproj_paths, &token_source, &revision, silent)?
                .map(Vec::from);
            let speech_paths = speech_files.as_ref().map(|files| -> Result<[PathBuf; 2]> {
                let paths = super::paths::get_paths_gguf(request(files), None)?;
                let paths = paths.get_weight_filenames().to_vec();
                Ok(paths.try_into().expect("a path for each file"))
            });
            let speech_paths = speech_paths.transpose()?;
            let inferred_paths =
                self.infer_multimodal_asset_paths(&paths, &mmproj_paths, &token_source, silent)?;
            let paths = inferred_paths
                .as_ref()
                .map(|paths| paths as &dyn ModelPaths)
                .unwrap_or(&paths);
            return self.load_native_multimodal(NativeMultimodalLoadArgs {
                paths,
                mmproj_paths: &mmproj_paths,
                speech_paths,
                token_source: Some(&token_source),
                revision: Some(&revision),
                options,
            });
        }

        self.load_model_from_path(&paths, options)
    }

    fn load_model_from_path(
        &self,
        paths: &dyn ModelPaths,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let _progress_guard = ProgressScopeGuard::new(options.silent);
        self.load_native_normal(NativeNormalLoadArgs { paths, options })
    }

    fn get_id(&self) -> String {
        self.model_id
            .as_ref()
            .unwrap_or(&self.quantized_model_id)
            .to_string()
    }

    fn get_kind(&self) -> ModelKind {
        self.kind.clone()
    }
}

/// Among a repository's `files`, the vocoder and tokenizer that go with the text GGUF `weights`.
fn speech_companion_files(weights: &str, files: &[String]) -> Option<[String; 2]> {
    let (folder, name) = match weights.rsplit_once('/') {
        Some((folder, name)) => (format!("{folder}/"), name),
        None => (String::new(), weights),
    };
    let companion = |prefix: &str| {
        let start = format!("{folder}{prefix}");
        let same = format!("{start}{name}");
        let mut all = files
            .iter()
            .filter(|file| file.starts_with(&start) && file.ends_with(GGUF_EXTENSION));
        match (all.next(), all.next()) {
            _ if files.contains(&same) => Some(same),
            (Some(only), None) => Some(only.clone()),
            _ => None,
        }
    };
    Some([
        companion(VOCODER_FILE_PREFIX)?,
        companion(DETOKENIZER_FILE_PREFIX)?,
    ])
}

// a text GGUF beside a projector whose metadata spells out the whole config needs no base repository
fn describes_own_config(
    model: &inference_quant::GgufArchive,
    projectors: &[inference_quant::GgufArchive],
) -> bool {
    projects(model, projectors, |architecture, projector| {
        multimodal_vision_registry::describes_own_config(architecture, projector)
            || qwen_multimodal_bindings::describes_own_config(architecture, projector)
    })
}

/// Whether `is` holds of the text model's architecture and a projector's type.
fn projects(
    model: &inference_quant::GgufArchive,
    projectors: &[inference_quant::GgufArchive],
    is: impl Fn(&str, &str) -> bool,
) -> bool {
    let text = |archive: &inference_quant::GgufArchive, key: &str| match archive.metadata_value(key)
    {
        Some(inference_tensor::quantized::gguf_file::Value::String(value)) => Some(value.clone()),
        _ => None,
    };
    let Some(architecture) = text(model, "general.architecture") else {
        return false;
    };
    // a projector with both encoders names each one's type
    projectors.iter().any(|projector| {
        PROJECTOR_TYPE_KEYS
            .iter()
            .filter_map(|key| text(projector, key))
            .any(|projector| is(&architecture, &projector))
    })
}

/// A text GGUF's tensors by the native names its layers load them under, for the tensors bound as they are and for
/// row slices of one (a fused `[qkv | gate]`), whose inputs are the whole tensor's.
pub fn gguf_tensor_names(
    archive: &inference_quant::GgufArchive,
) -> Result<HashMap<String, String>> {
    let Some(inference_tensor::quantized::gguf_file::Value::String(architecture)) =
        archive.metadata_value("general.architecture")
    else {
        bail!("GGUF metadata is missing `general.architecture`");
    };
    let metadata_keys = archive
        .metadata()
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let tensor_names = archive
        .tensors()
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    let descriptor = GgufDescriptor::new(architecture, &metadata_keys, &tensor_names)?;
    let resolved = resolve_native_adapter(&descriptor, None)?;
    let bindings =
        build_normal_bindings(archive, &resolved.adapter.loader, descriptor.architecture)?;
    Ok(bindings
        .iter()
        .filter_map(|(native, binding)| match binding {
            inference_quant::GgufTensorBinding::Tensor(name) => {
                Some((native.to_string(), name.clone()))
            }
            inference_quant::GgufTensorBinding::Slice { input, dim, .. } => match &**input {
                inference_quant::GgufTensorBinding::Tensor(name)
                    if archive
                        .tensors()
                        .get(name)
                        .is_some_and(|info| dim + 1 < info.shape().len()) =>
                {
                    Some((native.to_string(), name.clone()))
                }
                _ => None,
            },
            _ => None,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::{
        GGUFSpecificConfig, GgufTokenizerConversion, TokenizerFallback,
        missing_multimodal_config_error, preferred_hf_config, prepare_native_multimodal_config,
        requires_multimodal_projector, resolve_tokenizer_candidate,
        template_file_has_chat_template,
    };
    use crate::{MultimodalLoaderType, gdn::GDN_V_HEAD_LAYOUT_CONFIG_KEY};
    use std::path::{Path, PathBuf};
    use tokenizers::{Tokenizer, models::bpe::BPE};

    // an original repo's tokenizer_config.json without a template leaves the GGUF's to stand in
    #[test]
    fn only_a_template_bearing_file_overrides_the_gguf_template() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let without = dir.path().join("tokenizer_config.json");
        std::fs::write(&without, r#"{"eos_token": "<|im_end|>"}"#)?;
        let with = dir.path().join("with.json");
        std::fs::write(&with, r#"{"chat_template": "{{ messages }}"}"#)?;
        let jinja = dir.path().join("chat_template.jinja");
        std::fs::write(&jinja, "{{ messages }}")?;
        assert!(!template_file_has_chat_template(&without));
        assert!(template_file_has_chat_template(&with));
        assert!(template_file_has_chat_template(&jinja));
        Ok(())
    }

    fn tokenizer_conversion(marker: &str) -> GgufTokenizerConversion {
        GgufTokenizerConversion {
            tokenizer: Tokenizer::new(BPE::default()),
            bos: None,
            eos: Some(marker.to_string()),
            unk: None,
        }
    }

    #[test]
    fn a_spoken_reply_takes_the_files_of_the_text_quantization() {
        let files = [
            "LFM2.5-Audio-1.5B-Q4_0.gguf",
            "LFM2.5-Audio-1.5B-Q8_0.gguf",
            "mmproj-LFM2.5-Audio-1.5B-Q4_0.gguf",
            "tokenizer-LFM2.5-Audio-1.5B-Q4_0.gguf",
            "tokenizer-LFM2.5-Audio-1.5B-Q8_0.gguf",
            "vocoder-LFM2.5-Audio-1.5B-Q4_0.gguf",
            "vocoder-LFM2.5-Audio-1.5B-Q8_0.gguf",
        ]
        .map(String::from);
        let found = |weights: &str, files: &[String]| super::speech_companion_files(weights, files);
        assert_eq!(
            found(&files[1], &files),
            Some([files[6].clone(), files[4].clone()])
        );
        // no file of this quantization, and two to choose from
        assert_eq!(found("LFM2.5-Audio-1.5B-Q6_K.gguf", &files), None);
        let one = [&files[3], &files[5]].map(|file| format!("gguf/{file}"));
        assert_eq!(
            found("gguf/LFM2.5-Audio-1.5B-Q6_K.gguf", &one),
            Some([one[1].clone(), one[0].clone()])
        );
        assert_eq!(found("LFM2.5-Audio-1.5B-Q4_0.gguf", &one), None);
    }

    // the layouts of the most downloaded conversions, by their headers
    #[test]
    fn a_chatterbox_gguf_is_told_from_the_model_it_names() -> anyhow::Result<()> {
        use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file};
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.gguf");
        let found = |architecture: &str, name: &str, width: u32, tensor: &str| {
            let text = |value: &str| gguf_file::Value::String(value.to_string());
            let width_key = format!("{architecture}.embedding_length");
            let metadata = [
                ("general.architecture", text(architecture)),
                ("general.name", text(name)),
                (width_key.as_str(), gguf_file::Value::U32(width)),
            ];
            let metadata = metadata.iter().map(|(key, value)| (*key, value));
            let metadata = metadata.collect::<Vec<_>>();
            let weight = inference_tensor::Tensor::zeros(
                32,
                inference_tensor::DType::F32,
                &inference_tensor::Device::Cpu,
            )?;
            let weight = QTensor::quantize(&weight, GgmlDType::F32)?;
            let mut file = std::fs::File::create(&path)?;
            gguf_file::write(&mut file, &metadata, &[(tensor, &weight)])?;
            let archive = inference_quant::GgufArchive::open([&path])?;
            anyhow::Ok(super::is_chatterbox(&archive))
        };
        let norm = "output_norm.weight";
        assert!(found("llama", "Chatterbox Multilingual T3", 1024, norm)?);
        assert!(found("gpt2", "chatterbox-turbo", 1024, norm)?);
        assert!(found("chatterbox_s3g", "s3gen", 512, norm)?);
        assert!(found(
            "pig",
            "",
            0,
            "tfmr.layers.0.self_attn.q_proj.weight"
        )?);
        assert!(!found("llama", "Chatterbox 8B Instruct", 4096, norm)?);
        assert!(!found("llama", "Llama 3.2", 1024, norm)?);
        Ok(())
    }

    #[test]
    fn scopes_main_only_multimodal_architectures() {
        assert!(!requires_multimodal_projector("qwen35"));
        assert!(!requires_multimodal_projector("QWEN35"));
        assert!(!requires_multimodal_projector("gemma3"));
        assert!(requires_multimodal_projector("gemma3n"));
        assert!(requires_multimodal_projector("gemma4"));
        assert!(!requires_multimodal_projector("qwen35moe"));
        assert!(!requires_multimodal_projector("mistral3"));
        assert!(requires_multimodal_projector("muse-glimmer"));
        assert!(super::is_text_only_multimodal_architecture("gemma4"));
        assert!(super::is_text_only_multimodal_architecture("llama4"));
        assert!(super::is_text_only_multimodal_architecture("muse-glimmer"));
    }

    #[test]
    fn native_multimodal_configs_ignore_checkpoint_quantization_metadata() {
        let raw = r#"{
            "architectures":["ExampleForConditionalGeneration"],
            "quantization_config":{"quant_method":"awq"},
            "text_config":{
                "hidden_size":128,
                "quantization_config":{"quant_method":"fp8"},
                "rope_parameters":{"quantization_config":{"quant_method":"gptq"}}
            },
            "vision_config":{"hidden_size":64}
        }"#;
        for loader_type in [
            MultimodalLoaderType::DeepSeekV4Vl,
            MultimodalLoaderType::Gemma3,
            MultimodalLoaderType::Gemma3n,
            MultimodalLoaderType::Gemma4,
            MultimodalLoaderType::Glm4v,
            MultimodalLoaderType::Glm4vMoe,
            MultimodalLoaderType::Glm5NextVl,
            MultimodalLoaderType::Glm5v,
            MultimodalLoaderType::Idefics3,
            MultimodalLoaderType::KimiVl,
            MultimodalLoaderType::KimiK25,
            MultimodalLoaderType::KimiK3Vl,
            MultimodalLoaderType::Llama4,
            MultimodalLoaderType::Lfm2Vl,
            MultimodalLoaderType::Lfm3Vl,
            MultimodalLoaderType::MinimaxM3Vl,
            MultimodalLoaderType::Mistral3,
            MultimodalLoaderType::MuseGlimmer,
            MultimodalLoaderType::Qwen2VL,
            MultimodalLoaderType::Qwen2_5VL,
            MultimodalLoaderType::Qwen3VL,
            MultimodalLoaderType::Qwen3VLMoE,
            MultimodalLoaderType::Qwen3_5,
            MultimodalLoaderType::Qwen3_5Moe,
            MultimodalLoaderType::Qwen4Exp,
        ] {
            let config = prepare_native_multimodal_config(&loader_type, raw, true).unwrap();
            let config: serde_json::Value = serde_json::from_str(&config).unwrap();
            assert!(config["quantization_config"].is_null(), "{loader_type:?}");
            assert!(
                config["text_config"]["quantization_config"].is_null(),
                "{loader_type:?}"
            );
            assert!(
                config["text_config"]["rope_parameters"]
                    .get("quantization_config")
                    .is_none(),
                "{loader_type:?}"
            );
            assert_eq!(
                config["architectures"][0],
                "ExampleForConditionalGeneration"
            );
            assert_eq!(config["vision_config"]["hidden_size"], 64);
            if matches!(
                loader_type,
                MultimodalLoaderType::Qwen3_5
                    | MultimodalLoaderType::Qwen3_5Moe
                    | MultimodalLoaderType::Qwen4Exp
            ) {
                assert_eq!(config["text_config"][GDN_V_HEAD_LAYOUT_CONFIG_KEY], "tiled");
            }
            if matches!(loader_type, MultimodalLoaderType::MuseGlimmer) {
                assert_eq!(
                    config["_inference_muse_glimmer_gguf_collapsed_temporal"],
                    true
                );
            }
            if matches!(
                loader_type,
                MultimodalLoaderType::KimiK25
                    | MultimodalLoaderType::KimiK3Vl
                    | MultimodalLoaderType::Glm5v
            ) {
                assert_eq!(
                    config["vision_config"]["vision_rope_layout"],
                    "split_axis_adjacent"
                );
            }
        }
    }

    #[test]
    fn automatic_tokenizer_mismatch_falls_back_to_embedded_metadata() {
        let resolved = resolve_tokenizer_candidate(
            Path::new("automatic-tokenizer.json"),
            TokenizerFallback::Automatic,
            Err(anyhow::anyhow!("vocabulary mismatch")),
            || Ok(tokenizer_conversion("embedded")),
        )
        .unwrap();

        assert_eq!(resolved.conversion.eos.as_deref(), Some("embedded"));
        assert!(!resolved.generation_config_compatible);
    }

    #[test]
    fn model_asset_tokenizer_mismatch_falls_back_to_embedded_metadata() {
        let resolved = resolve_tokenizer_candidate(
            Path::new("model-assets/tokenizer.json"),
            TokenizerFallback::ModelAssets,
            Err(anyhow::anyhow!("vocabulary mismatch")),
            || Ok(tokenizer_conversion("embedded")),
        )
        .unwrap();

        assert_eq!(resolved.conversion.eos.as_deref(), Some("embedded"));
        assert!(!resolved.generation_config_compatible);
    }

    #[test]
    fn compatible_model_asset_tokenizer_is_preserved() {
        let resolved = resolve_tokenizer_candidate(
            Path::new("model-assets/tokenizer.json"),
            TokenizerFallback::ModelAssets,
            Ok(tokenizer_conversion("external")),
            || Ok(tokenizer_conversion("unused")),
        )
        .unwrap();

        assert_eq!(resolved.conversion.eos.as_deref(), Some("external"));
        assert!(resolved.generation_config_compatible);
    }

    #[test]
    fn explicit_tokenizer_file_mismatch_is_an_error() {
        let error = resolve_tokenizer_candidate(
            Path::new("explicit-tokenizer.json"),
            TokenizerFallback::Strict,
            Err(anyhow::anyhow!("vocabulary mismatch")),
            || Ok(tokenizer_conversion("unused")),
        )
        .err()
        .expect("explicit mismatch must fail");

        assert!(error.to_string().contains("incompatible"));
    }

    #[test]
    fn prefers_hugging_face_config_over_native_params() {
        let files = vec!["params.json".to_string(), "config.json".to_string()];
        assert_eq!(preferred_hf_config(&files), Some("config.json"));
        assert_eq!(
            preferred_hf_config(&["params.json".to_string()]),
            Some("params.json")
        );
        assert_eq!(preferred_hf_config(&[]), None);
    }

    #[test]
    fn prepared_multimodal_config_preserves_runtime_context_cap() {
        let config = GGUFSpecificConfig {
            organization: crate::pipeline::IsqOrganization::MoeExpertsOnly,
            imatrix: Some(PathBuf::from("model.imatrix")),
            max_edge: Some(1024),
            max_model_len: Some(8192),
            hf_cache_path: Some(PathBuf::from("hf-cache")),
            matformer_config_path: Some(PathBuf::from("matformer.csv")),
            matformer_slice_name: Some("small".to_string()),
            ..Default::default()
        }
        .multimodal_config();

        assert_eq!(config.max_edge, Some(1024));
        assert_eq!(config.max_model_len, Some(8192));
        assert!(matches!(
            config.organization,
            crate::pipeline::IsqOrganization::MoeExpertsOnly
        ));
        assert_eq!(config.imatrix, Some(PathBuf::from("model.imatrix")));
        assert_eq!(config.hf_cache_path, Some(PathBuf::from("hf-cache")));
        assert_eq!(
            config.matformer_config_path,
            Some(PathBuf::from("matformer.csv"))
        );
        assert_eq!(config.matformer_slice_name.as_deref(), Some("small"));
    }

    #[test]
    fn missing_multimodal_config_error_does_not_suggest_tok_model_id_when_already_passed() {
        let with_id = missing_multimodal_config_error(
            "muse-glimmer",
            Some("meta-models/Muse-Glimmer-1.5-30B"),
        )
        .to_string();
        assert!(with_id.contains("meta-models/Muse-Glimmer-1.5-30B"));
        assert!(!with_id.contains("--tok-model-id"));

        let without_id = missing_multimodal_config_error("muse-glimmer", None).to_string();
        assert!(without_id.contains("--tok-model-id"));
    }
}
