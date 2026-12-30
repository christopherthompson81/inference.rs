use futures::future::BoxFuture;

use crate::*;

/// Configuration for creating an engine instance
#[derive(Clone)]
pub struct EngineConfig {
    pub no_kv_cache: bool,
    pub no_prefix_cache: bool,
    pub prefix_cache_n: usize,
    pub disable_eos_stop: bool,
    pub throughput_logging_enabled: bool,
    pub search_embedding_model: Option<SearchEmbeddingModel>,
    pub search_callback: Option<Arc<SearchCallback>>,
    pub tool_callbacks: tools::ToolCallbacksWithTools,
    /// Runs agentic requests (tools, web search); without one they are rejected.
    pub agent_runner: Option<Arc<dyn AgentRunner>>,
    /// Keeps paged prefix cache entries on disk too, so long sessions survive eviction and restarts.
    pub prefix_store: Option<crate::PrefixStoreSettings>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            no_kv_cache: false,
            no_prefix_cache: false,
            prefix_cache_n: 16,
            disable_eos_stop: false,
            throughput_logging_enabled: true,
            search_embedding_model: None,
            search_callback: None,
            tool_callbacks: HashMap::new(),
            agent_runner: None,
            prefix_store: None,
        }
    }
}

/// Configuration for adding a model to InferenceRs
#[derive(Clone)]
pub struct AddModelConfig {
    pub engine_config: EngineConfig,
    pub mcp_client_config: Option<McpClientConfig>,
    /// Optional loader config for enabling model unload/reload support.
    /// Without this, models cannot be unloaded and reloaded.
    pub loader_config: Option<ModelLoaderConfig>,
    pub code_exec_config: Option<CodeExecutionConfig>,
    pub shell_config: Option<ShellConfig>,
    /// What the model's load took on its device, when measured
    pub footprint: Option<Footprint>,
    /// Never evicted to make room for another model
    pub pinned: bool,
}

impl AddModelConfig {
    pub fn new(engine_config: EngineConfig) -> Self {
        Self {
            engine_config,
            mcp_client_config: None,
            loader_config: None,
            code_exec_config: None,
            shell_config: None,
            footprint: None,
            pinned: false,
        }
    }

    pub fn with_pinned(mut self, pinned: bool) -> Self {
        self.pinned = pinned;
        self
    }

    pub fn with_footprint(mut self, footprint: Option<Footprint>) -> Self {
        self.footprint = footprint;
        self
    }

    pub fn with_mcp_config(mut self, mcp_config: McpClientConfig) -> Self {
        self.mcp_client_config = Some(mcp_config);
        self
    }

    pub fn with_code_execution(mut self, config: CodeExecutionConfig) -> Self {
        self.code_exec_config = Some(config);
        self
    }

    pub fn with_shell_execution(mut self, config: ShellConfig) -> Self {
        self.shell_config = Some(config);
        self
    }

    /// Set the loader config for enabling model unload/reload support.
    /// Without this, models cannot be unloaded and reloaded.
    pub fn with_loader_config(mut self, loader_config: ModelLoaderConfig) -> Self {
        self.loader_config = Some(loader_config);
        self
    }
}

#[derive(Clone)]
pub struct InferenceRsConfig {
    pub kind: ModelKind,
    pub device: Device,
    pub category: ModelCategory,
    pub modalities: Modalities,
    pub max_seq_len: Option<usize>,
    pub generation_defaults: Option<ModelGenerationDefaults>,
    /// The sampling options a block-diffusion model applies; `None` for every other model.
    pub denoiser_sampling: Option<crate::model::DenoiserSampling>,
    pub label_decision: Option<Arc<crate::decision::LabelDecision>>,
    /// An encoder whose head scores a decision question's options (laya, Julia-1).
    pub decision_head: bool,
    /// The length of the vector a late-interaction model gives each token.
    pub token_vector_width: Option<usize>,
    pub audio_transcriber: Option<inference_nn::loaders::AudioTranscriber>,
    /// The rate a speech model takes its audio at.
    pub speech_sample_rate: Option<u32>,
    /// What a speech synthesis model takes in a request.
    pub speech_capabilities: Option<Arc<crate::SpeechCapabilities>>,
    /// What an embedding model does with a text; unset on one that only answers decisions.
    pub embedding_capabilities: Option<Arc<crate::EmbeddingCapabilities>>,
    /// Whether a speech recognition model opens streamed transcriptions; unset on any other model.
    pub transcription_streams: Option<bool>,
    /// What a music model takes in a request.
    pub music_capabilities: Option<Arc<crate::MusicCapabilities>>,
}

/// What a model was loaded from, able to build its loader again; `inference_selection::ModelSelected` is the usual one.
pub trait LoaderSource: Send + Sync {
    fn build_loader(
        &self,
        config: &ModelLoaderConfig,
        no_kv_cache: bool,
    ) -> anyhow::Result<Box<dyn Loader>>;

    /// What tells this model's weights apart from any other's (the selection, local files' sizes and times), so a
    /// persisted prefix cache never serves another model's state; empty when unknown, which keeps it off.
    fn identity(&self) -> String {
        String::new()
    }

    /// Whether the load measures or writes the model a layer at a time through its device (see
    /// [`LoadOptions::stream_device`]).
    fn streams_layers(&self) -> bool {
        false
    }
}

/// Configuration for recreating a model loader when reloading an unloaded model.
/// This captures the essential parameters needed to reconstruct a loader.
#[derive(Clone)]
pub struct ModelLoaderConfig {
    /// Builds the loader, from these options and its own model selection.
    pub source: Arc<dyn LoaderSource>,
    /// Source of the HF token
    pub token_source: TokenSource,
    /// Optional HF revision
    pub hf_revision: Option<String>,
    /// Model data type
    pub dtype: ModelDType,
    /// Device to load the model on
    pub device: Device,
    /// Device mapping setting
    pub device_map_setting: DeviceMapSetting,
    /// In-situ quantization type
    pub isq: Option<IsqType>,
    /// Paged attention configuration
    pub paged_attn_config: Option<PagedAttentionConfig>,
    /// Whether to suppress logging during loading
    pub silent: bool,
    /// Chat template override
    pub chat_template: Option<String>,
    /// Explicit Jinja template path
    pub jinja_explicit: Option<String>,
    /// Optional runtime context cap applied by loaders that support it.
    pub max_model_len: Option<usize>,
    /// Residual activation blocks for quantized matmuls forced on or off; unset leaves it to the model.
    pub residual_activations: Option<bool>,
    /// Optional recursively merged Hugging Face config.json overrides.
    pub hf_config_overrides: Option<HfConfigOverrides>,
    /// Optional speculative decoding attachment to recreate after reload.
    pub mtp_config: Option<MtpConfig>,
    /// Optional logical tensor byte budget for multimodal encoder outputs.
    pub encoder_cache_memory_bytes: Option<usize>,
    /// An untied token embedding goes to pinned host memory, out of VRAM.
    pub embeddings_on_host: bool,
    pub moe_expert_cache: Option<usize>,
    /// Values given inline (not by path), which a selection's paths cannot carry.
    pub overrides: LoadOverrides,
}

/// Inline load options that take precedence over their path-based `ModelSelected` counterparts.
#[derive(Clone, Default)]
pub struct LoadOverrides {
    /// Used instead of loading the selection's topology path.
    pub topology: Option<Topology>,
    /// Generation config for speech models.
    pub speech_cfg: Option<SpeechGenerationConfig>,
    /// Wraps the loaded model in an AnyMoE pipeline.
    pub anymoe: Option<AnyMoeSpec>,
}

/// The AnyMoE layer to build on top of the loaded model.
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[derive(Clone, Debug, inference_json::FromJson)]
#[serde(deny_unknown_fields)]
pub struct AnyMoeSpec {
    pub config: AnyMoeConfig,
    /// Training data (or gating weights) path.
    pub path: String,
    /// Prefix of the model's layer modules, e.g. `model.layers`.
    pub prefix: String,
    /// Name of the MLP module within each layer, e.g. `mlp`.
    pub mlp: String,
    pub model_ids: Vec<String>,
    /// Layers to apply AnyMoE to; empty applies it to all of them.
    #[serde(default)]
    pub layers: Vec<usize>,
}

impl ModelLoaderConfig {
    /// The loader this config describes. `no_kv_cache` is an engine setting, so it is passed in.
    pub fn build_loader(&self, no_kv_cache: bool) -> anyhow::Result<Box<dyn Loader>> {
        let loader = self.source.build_loader(self, no_kv_cache)?;
        Ok(match self.overrides.anymoe.clone() {
            Some(spec) => Box::new(AnyMoeLoader {
                target: loader,
                config: spec.config,
                path: spec.path,
                prefix: spec.prefix,
                mlp: spec.mlp,
                model_ids: spec.model_ids,
                layers: spec.layers,
            }),
            None => loader,
        })
    }

    /// Load `loader` with this config, attaching MTP speculative decoding when configured; with the device memory the
    /// load took, on a CUDA device.
    pub fn load<'a>(
        &'a self,
        loader: &'a dyn Loader,
        mtp_runtime: MtpRuntimeConfig,
    ) -> BoxFuture<'a, anyhow::Result<PipelineLoad>> {
        Box::pin(async move {
            let before = device_used_bytes(&self.device);
            // a failed load's weights are freed into the pool's cache, which a later load's free-memory check can't see
            let pipeline = match self.load_inner(loader, mtp_runtime).await {
                Ok(pipeline) => pipeline,
                Err(error) => {
                    device_used_bytes(&self.device);
                    return Err(error);
                }
            };
            let footprint = match (before, device_used_bytes(&self.device)) {
                (Some(before), Some(after)) => {
                    self.device
                        .location()
                        .cuda_ordinal()
                        .map(|device| Footprint {
                            device,
                            bytes: after.saturating_sub(before),
                        })
                }
                _ => None,
            };
            Ok(PipelineLoad {
                pipeline,
                footprint,
            })
        })
    }

    async fn load_inner(
        &self,
        loader: &dyn Loader,
        mtp_runtime: MtpRuntimeConfig,
    ) -> anyhow::Result<Arc<tokio::sync::Mutex<dyn Pipeline + Send + Sync>>> {
        let streams = self.source.streams_layers();
        let options = LoadOptions {
            dtype: &self.dtype,
            device: if streams { &Device::Cpu } else { &self.device },
            stream_device: streams.then_some(&self.device),
            silent: self.silent,
            mapper: self.device_map_setting.clone(),
            in_situ_quant: self.isq,
            paged_attn_config: self
                .paged_attn_config
                .filter(|_| !streams)
                .map(|mut config| {
                    config.draft_head_isq =
                        self.mtp_config.as_ref().and_then(|mtp| mtp.drafter_isq);
                    config
                }),
            multi_row_decode: true,
            embeddings_on_host: self.embeddings_on_host,
            moe_expert_cache: self.moe_expert_cache,
        };
        let pipeline = loader.load_model_from_hf(
            self.hf_revision.clone(),
            self.token_source.clone(),
            options,
        )?;
        if let Some(mtp_config) = self.mtp_config.clone() {
            pipeline
                .lock()
                .await
                .attach_speculative_with_runtime(
                    SpeculativeConfig::Mtp(mtp_config.with_draft_lm_head_isq(self.isq)),
                    mtp_runtime,
                )
                .map_err(|e| anyhow::anyhow!("Failed to attach MTP speculative decoding: {e}"))?;
        }
        Ok(pipeline)
    }
}

/// The device memory one model holds: what its load added to the device's used memory, with the CUDA pool's cached
/// blocks returned before both readings (weights, KV pool, workspaces; a concurrent load or request on the same device
/// shows up in it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Footprint {
    pub device: usize,
    pub bytes: u64,
}

/// A loaded pipeline and what it took on its device.
pub struct PipelineLoad {
    pub pipeline: Arc<tokio::sync::Mutex<dyn Pipeline + Send + Sync>>,
    pub footprint: Option<Footprint>,
}

// a CUDA device's used memory once its work is done and its pool's cached blocks are returned
#[cfg(not(feature = "cuda"))]
fn device_used_bytes(_device: &Device) -> Option<u64> {
    None
}

#[cfg(feature = "cuda")]
fn device_used_bytes(device: &Device) -> Option<u64> {
    if !device.is_cuda() {
        return None;
    }
    let usage = crate::utils::memory_usage::MemoryUsage;
    usage.synchronize_cuda_context(device).ok()?;
    usage.trim_cuda_memory_pool(device, 0).ok()?;
    let memory = usage.query(device).ok()?;
    Some(memory.total().saturating_sub(memory.available()) as u64)
}
