//! Configuration file loading for inference-cli
//!
//! Supports a full TOML configuration that mirrors the CLI options while
//! allowing multiple models without aliases.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

use crate::args::{
    AdapterOptions, CacheOptions, DeviceOptions, FormatOptions, GlobalOptions, ModelSourceOptions,
    ModelType, MultimodalAdapterOptions, MultimodalOptions, PagedAttentionOptions,
    QuantizationOptions, RuntimeOptions, SandboxOptions, ServerOptions,
};
use inference_api::{
    engine::{ModelDType, NormalLoaderType, TokenSource},
    engine_chat::ReasoningEffort,
};

#[derive(inference_json::FromJson)]
#[serde(tag = "command", rename_all = "kebab-case")]
pub enum CliConfig {
    Serve(Box<ServeConfig>),
    Run(Box<RunConfig>),
}

#[derive(inference_json::FromJson, Default)]
pub struct ServeConfig {
    #[serde(default)]
    pub global: GlobalOptionsToml,
    #[serde(default)]
    pub runtime: RuntimeOptions,
    #[serde(default)]
    pub server: ServerOptions,
    #[serde(default)]
    pub paged_attn: PagedAttentionOptions,
    #[serde(default)]
    pub sandbox: SandboxOptions,
    #[serde(default)]
    pub models: Vec<ModelEntry>,
    #[serde(default)]
    pub default_model_id: Option<String>,
}

#[derive(inference_json::FromJson, Default)]
pub struct RunConfig {
    #[serde(default)]
    pub global: GlobalOptionsToml,
    #[serde(default)]
    pub runtime: RuntimeOptions,
    #[serde(default)]
    pub paged_attn: PagedAttentionOptions,
    #[serde(default)]
    pub sandbox: SandboxOptions,
    #[serde(default)]
    pub models: Vec<ModelEntry>,
    #[serde(default, alias = "enable_thinking")]
    pub thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(default)]
    pub adapter: Option<String>,
}

#[derive(inference_json::FromJson, Default, Clone)]
pub struct GlobalOptionsToml {
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub log: Option<PathBuf>,
    #[serde(default)]
    pub token_source: Option<String>,
}

#[derive(inference_json::FromJson, Default, Clone, Copy)]
#[serde(rename_all = "kebab-case")]
pub enum ModelKind {
    #[default]
    Auto,
    Text,
    Multimodal,
    Diffusion,
    Speech,
    Embedding,
}

#[derive(inference_json::FromJson, Clone)]
pub struct ModelEntry {
    #[serde(default)]
    pub kind: ModelKind,
    pub model_id: String,
    #[serde(default)]
    pub tokenizer: Option<PathBuf>,
    #[serde(default)]
    pub arch: Option<NormalLoaderType>,
    /// A diffusion model's architecture; FLUX when unset.
    #[serde(default)]
    pub diffusion_arch: Option<inference_api::engine::DiffusionLoaderType>,
    #[serde(default)]
    pub dtype: ModelDType,
    #[serde(default)]
    pub hf_overrides: Option<inference_api::engine::HfConfigOverrides>,
    #[serde(default)]
    pub max_model_len: Option<usize>,
    /// Residual activation blocks for quantized matmuls forced on or off; unset leaves it to the model.
    #[serde(default)]
    pub residual_activations: Option<bool>,
    /// Sequences this model serves at once, in place of `[runtime] max_seqs`.
    #[serde(default)]
    pub max_seqs: Option<usize>,
    #[serde(default)]
    pub format: FormatOptions,
    #[serde(default)]
    pub adapter: AdapterOptions,
    #[serde(default)]
    pub quantization: QuantizationOptions,
    #[serde(default)]
    pub device: DeviceOptionsToml,
    #[serde(default)]
    pub multimodal: MultimodalOptions,
    #[serde(default)]
    pub chat_template: Option<PathBuf>,
    #[serde(default)]
    pub jinja_explicit: Option<PathBuf>,
    /// Path to a MatFormer slice config. Only meaningful for MatFormer-trained models like Gemma 3n.
    #[serde(default)]
    pub matformer_config_path: Option<PathBuf>,
    /// Named slice to load from the MatFormer config.
    #[serde(default)]
    pub matformer_slice_name: Option<String>,
    /// Registered without loading: the model loads on its first request, under its `model_id`.
    #[serde(default)]
    pub lazy: bool,
    /// Never evicted to make room for another model.
    #[serde(default)]
    pub pinned: bool,
}

#[derive(inference_json::FromJson, Default, Clone)]
pub struct DeviceOptionsToml {
    #[serde(default)]
    pub cpu: Option<bool>,
    #[serde(default)]
    pub vulkan: Option<bool>,
    #[serde(default)]
    pub device_layers: Option<Vec<String>>,
    #[serde(default)]
    pub topology: Option<PathBuf>,
    #[serde(default)]
    pub hf_cache: Option<PathBuf>,
    #[serde(default)]
    pub max_seq_len: Option<usize>,
    #[serde(default)]
    pub max_batch_size: Option<usize>,
}

pub fn load_cli_config(path: &Path) -> Result<CliConfig> {
    if path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("toml"))
        != Some(true)
    {
        anyhow::bail!("inference-cli config files must be .toml");
    }

    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read config file {}", path.to_string_lossy()))?;

    let config: CliConfig =
        toml::from_str(&contents).context("Failed to parse TOML config file")?;
    validate_config(&config)?;
    Ok(config)
}

fn validate_config(config: &CliConfig) -> Result<()> {
    let (models, default_model_id) = match config {
        CliConfig::Serve(cfg) => (&cfg.models, cfg.default_model_id.as_ref()),
        CliConfig::Run(cfg) => (&cfg.models, None),
    };

    // a server may start empty, like `inference serve` with no model, and load models through the manager
    if models.is_empty() && matches!(config, CliConfig::Run(_)) {
        anyhow::bail!("A run config must define a model in [[models]]");
    }

    if let CliConfig::Run(cfg) = config {
        let _ = crate::commands::normalize_requested_adapter(
            &models[0].to_model_type(false),
            cfg.adapter.as_deref(),
        )?;
    }

    if let Some(default_id) = default_model_id {
        let has_model = models.iter().any(|model| model.model_id == *default_id);
        if !has_model {
            anyhow::bail!(
                "default_model_id '{}' does not match any model_id in [[models]]",
                default_id
            );
        }
    }

    models_device(models)?;
    for model in models {
        if model.max_model_len == Some(0) {
            anyhow::bail!("max_model_len must be greater than zero");
        }
        model
            .adapter
            .validate()
            .map_err(|error| anyhow::anyhow!("invalid adapter configuration: {error}"))?;
    }

    Ok(())
}

/// The runtime device the models share (`None` for the automatic choice), so every `device.cpu` and every
/// `device.vulkan` that is set must agree.
pub(crate) fn models_device(models: &[ModelEntry]) -> anyhow::Result<Option<&'static str>> {
    let cpu = consistent_flag(models, "cpu", |device| device.cpu)?;
    let vulkan = consistent_flag(models, "vulkan", |device| device.vulkan)?;
    match (cpu, vulkan) {
        (true, true) => anyhow::bail!("cpu and vulkan cannot both be set"),
        (true, false) => Ok(Some("cpu")),
        (false, true) => Ok(Some(crate::commands::serve::VULKAN_DEVICE)),
        (false, false) => Ok(None),
    }
}

fn consistent_flag(
    models: &[ModelEntry],
    name: &str,
    flag: fn(&DeviceOptionsToml) -> Option<bool>,
) -> anyhow::Result<bool> {
    let mut settings = models.iter().filter_map(|model| flag(&model.device));
    let first = settings.next();
    if first.is_some_and(|set| settings.any(|other| other != set)) {
        anyhow::bail!("{name} must be consistent across all models (found both true and false)");
    }
    Ok(first.unwrap_or(false))
}

impl GlobalOptionsToml {
    pub fn to_global_options(&self) -> Result<GlobalOptions> {
        let token_source = match &self.token_source {
            Some(value) => value
                .parse()
                .map_err(|err| anyhow::anyhow!("Invalid token_source: {err}"))?,
            None => TokenSource::CacheToken,
        };

        Ok(GlobalOptions {
            seed: self.seed,
            log: self.log.clone(),
            token_source,
            verbose: 0,
        })
    }
}

impl DeviceOptionsToml {
    pub fn to_device_options(&self, cpu: bool) -> DeviceOptions {
        let defaults = DeviceOptions::default();
        DeviceOptions {
            cpu,
            vulkan: self.vulkan.unwrap_or(false),
            device_layers: self.device_layers.clone(),
            topology: self.topology.clone(),
            hf_cache: self.hf_cache.clone(),
            max_seq_len: self.max_seq_len.unwrap_or(defaults.max_seq_len),
            max_batch_size: self.max_batch_size.unwrap_or(defaults.max_batch_size),
        }
    }
}

impl ModelEntry {
    pub fn to_model_type(&self, cpu: bool) -> ModelType {
        let model = ModelSourceOptions {
            model_id: self.model_id.clone(),
            tokenizer: self.tokenizer.clone(),
            arch: self.arch.clone(),
            dtype: self.dtype,
            hf_overrides: self.hf_overrides.clone(),
            max_model_len: self.max_model_len,
            residual_activations: self.residual_activations,
        };

        let device = self.device.to_device_options(cpu);
        let cache = CacheOptions::default();

        match self.kind {
            ModelKind::Auto => ModelType::Auto {
                model,
                format: self.format.clone(),
                adapter: self.adapter.clone(),
                quantization: self.quantization.clone(),
                device,
                cache,
                multimodal: self.multimodal.clone(),
            },
            ModelKind::Text => ModelType::Text {
                model,
                format: self.format.clone(),
                adapter: self.adapter.clone(),
                quantization: self.quantization.clone(),
                device,
                cache,
            },
            ModelKind::Multimodal => ModelType::Multimodal {
                model,
                format: self.format.clone(),
                adapter: MultimodalAdapterOptions::from_adapter_options(&self.adapter),
                quantization: self.quantization.clone(),
                device,
                cache,
                multimodal: self.multimodal.clone(),
            },
            ModelKind::Diffusion => ModelType::Diffusion {
                model,
                diffusion_arch: self
                    .diffusion_arch
                    .clone()
                    .unwrap_or(inference_api::engine::DiffusionLoaderType::Flux),
                device,
            },
            ModelKind::Speech => ModelType::Speech { model, device },
            ModelKind::Embedding => ModelType::Embedding {
                model,
                format: self.format.clone(),
                quantization: self.quantization.clone(),
                device,
                cache,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omitted_model_kind_defaults_to_auto() {
        let config: CliConfig = toml::from_str(
            r#"
command = "serve"

[[models]]
model_id = "google/gemma-4-E4B-it"
"#,
        )
        .unwrap();

        let cfg = match config {
            CliConfig::Serve(cfg) => *cfg,
            CliConfig::Run(_) => panic!("expected serve config"),
        };

        assert!(matches!(cfg.models[0].kind, ModelKind::Auto));
        assert!(matches!(
            cfg.models[0].to_model_type(false),
            ModelType::Auto { .. }
        ));
    }

    #[test]
    fn a_server_may_start_without_models_but_a_run_needs_one() {
        let serve: CliConfig = toml::from_str(
            r#"
command = "serve"

[server]
model_folders = ["/srv/models"]
admins = ["alice"]
"#,
        )
        .unwrap();
        validate_config(&serve).unwrap();
        let run: CliConfig = toml::from_str(r#"command = "run""#).unwrap();
        assert!(validate_config(&run).is_err());
    }

    #[test]
    fn explicit_model_kind_is_preserved() {
        let config: CliConfig = toml::from_str(
            r#"
command = "serve"

[[models]]
kind = "multimodal"
model_id = "google/gemma-4-E4B-it"
"#,
        )
        .unwrap();

        let cfg = match config {
            CliConfig::Serve(cfg) => *cfg,
            CliConfig::Run(_) => panic!("expected serve config"),
        };

        assert!(matches!(cfg.models[0].kind, ModelKind::Multimodal));
        assert!(matches!(
            cfg.models[0].to_model_type(false),
            ModelType::Multimodal { .. }
        ));
    }

    #[test]
    fn run_config_uses_structured_lora_preloads_and_explicit_selection() {
        let config: CliConfig = toml::from_str(
            r#"
command = "run"
adapter = "code"

[[models]]
model_id = "org/base"

[models.adapter]
enable_lora = true
lora = [{ alias = "code", source = "org/code-lora", revision = "refs/pr/7" }]
lora_max_adapters = 4
lora_max_rank = 64
lora_max_bytes = 1048576
"#,
        )
        .unwrap();

        validate_config(&config).unwrap();
        let cfg = match config {
            CliConfig::Run(cfg) => *cfg,
            CliConfig::Serve(_) => panic!("expected run config"),
        };
        assert_eq!(cfg.adapter.as_deref(), Some("code"));
        assert_eq!(cfg.models[0].adapter.lora[0].alias, "code");
        assert_eq!(cfg.models[0].adapter.lora[0].source, "org/code-lora");
        assert_eq!(cfg.models[0].adapter.lora[0].revision(), "refs/pr/7");
        assert_eq!(cfg.models[0].adapter.lora_runtime_config().max_rank, 64);
    }

    #[test]
    fn duplicate_toml_lora_aliases_are_rejected() {
        let config: CliConfig = toml::from_str(
            r#"
command = "serve"

[[models]]
model_id = "org/base"

[models.adapter]
lora = [
    { alias = "code", source = "org/first" },
    { alias = "code", source = "org/second" },
]
"#,
        )
        .unwrap();

        assert!(
            validate_config(&config)
                .unwrap_err()
                .to_string()
                .contains("more than once")
        );
    }

    #[test]
    fn config_rejects_unknown_adapter_keys() {
        let error = toml::from_str::<CliConfig>(
            r#"
command = "serve"

[[models]]
model_id = "org/model"

[models.adapter]
xlora = "org/adapters"
"#,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(error.contains("unknown field `xlora`"), "{error}");
    }

    #[test]
    fn run_config_rejects_unconfigured_adapter_selection() {
        let config: CliConfig = toml::from_str(
            r#"
command = "run"
adapter = "math"

[[models]]
model_id = "org/base"

[models.adapter]
lora = [{ alias = "code", source = "org/code-lora" }]
"#,
        )
        .unwrap();

        assert!(
            validate_config(&config)
                .unwrap_err()
                .to_string()
                .contains("not configured")
        );
    }
}
