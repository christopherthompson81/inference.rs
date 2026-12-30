use super::isq::{UqffFullSer, UqffWriteConfig};
use super::{
    AnyMoePipelineMixin, CacheManagerMixin, EitherCache, ForwardInputsResult, GeneralMetadata,
    IsqPipelineMixin, Loader, MetadataMixin, ModelCategory, ModelKind, ModelPaths,
    PreProcessingMixin, TokenSource,
};
use crate::Modalities;
use crate::SupportedModality;
use crate::attention::ATTENTION_CHUNK_SIZE;
use crate::device_map::DeviceMapper;
use crate::embedding_models::dimensions::{EmbeddingDimensions, ModelNames};
use crate::embedding_models::inputs_processor::{EmbeddingProcessor, ModelInputs};
use crate::embedding_models::{Dense, DenseActivation, Normalize, Pooling};
use crate::pipeline::EmbeddingLoaderType;
use crate::pipeline::EmbeddingModel;
use crate::pipeline::EmbeddingModelLoader;
use crate::pipeline::LoadOptions;
use crate::pipeline::loaders::{gives_token_vectors, reranks};
use crate::pipeline::sampling::sample_and_add_toks;
use crate::pipeline::tokenizer::get_tokenizer;
use crate::pipeline::{AutoEmbeddingLoader, EmbeddingModulePaths, EmbeddingModuleType};
use crate::pipeline::{ChatTemplate, IsqOrganization, Processor};
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::Sequence;
use crate::utils::progress::ProgressScopeGuard;
use crate::{DeviceMapSetting, PagedAttentionConfig, Pipeline, Topology, TryIntoDType};
use anyhow::Result;
use futures::future::BoxFuture;
use inference_gguf::embedding_gguf::EmbeddingGgufPooling;
use inference_nn::embedding::late_interaction::{
    LATE_INTERACTION_CONFIG, LateInteraction, TOKENIZER_CONFIG,
};
use inference_nn::embedding::media::EmbeddingMediaProcessor;
use inference_quant::IsqType;
use inference_quant::safetensors::MmapedSafetensors;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{Device, Tensor};
use rand_isaac::Isaac64Rng;
use std::any::Any;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tracing::{debug, trace, warn};

/// sentence-transformers' Transformer module settings, beside `config.json`.
pub(crate) const SENTENCE_BERT_CONFIG: &str = "sentence_bert_config.json";

#[derive(inference_json::FromJson)]
struct SentenceBertConfig {
    max_seq_length: Option<usize>,
}

/// The prompt length sentence-transformers truncates to, which may be shorter than the positions the model has.
fn sentence_max_seq_length(config_filename: &std::path::Path) -> Option<usize> {
    let path = config_filename.parent()?.join(SENTENCE_BERT_CONFIG);
    let config: SentenceBertConfig =
        serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    config.max_seq_length
}

/// The prompts sentence-transformers keeps for the model in `dir`, by name; none when the file lists none.
fn sentence_prompts(dir: &std::path::Path) -> BTreeMap<String, String> {
    let settings = std::fs::read_to_string(dir.join(LATE_INTERACTION_CONFIG))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
    let prompts = settings.as_ref().and_then(|s| s["prompts"].as_object());
    prompts
        .into_iter()
        .flatten()
        .filter_map(|(name, text)| Some((name.clone(), text.as_str()?.to_string())))
        .collect()
}

/// What a loaded embedding model does with a text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmbeddingCapabilities {
    /// It ranks documents against a query.
    pub reranks: bool,
    /// The texts its own settings put before an input, by their names there.
    pub prompts: BTreeMap<String, String>,
    /// The tasks a request may name.
    pub tasks: Vec<String>,
    /// The lengths its vectors may be asked in; unset on a model that gives scores or a vector a token.
    pub dimensions: Option<EmbeddingDimensions>,
}

pub struct EmbeddingPipeline {
    model: Box<dyn EmbeddingModel + Send + Sync>,
    tracked_modules: Vec<inference_quant::TrackedModule>,
    source_weight_files: Vec<std::path::PathBuf>,
    tokenizer: Arc<Tokenizer>,
    model_id: String,
    metadata: Arc<GeneralMetadata>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    modules: Vec<Box<dyn Module + Send + Sync>>,
    processor: Arc<dyn Processor + Send + Sync>,
    // Embedding runs keep no KV cache, but the engine reads the cache kind of every pipeline it starts.
    dummy_cache: EitherCache,
    capabilities: Option<Arc<EmbeddingCapabilities>>,
    embedding_tasks: Option<Arc<inference_nn::embedding::EmbeddingTasks>>,
    // the task adapters a model ships beside its weights, applied per row
    task_lora: Option<Arc<crate::DynamicLoraRuntime>>,
    decision_spec: Option<Arc<inference_nn::decision::DecisionSpec>>,
    late_interaction: Option<Arc<LateInteraction>>,
    media: Option<Arc<dyn EmbeddingMediaProcessor>>,
}

/// A loader for an embedding (non-quantized) model.
pub struct EmbeddingLoader {
    inner: Box<dyn EmbeddingModelLoader>,
    model_id: String,
    config: EmbeddingSpecificConfig,
    kind: ModelKind,
    tokenizer_json: Option<String>,
    from_uqff: RwLock<Option<Vec<PathBuf>>>,
    hf_cache_path: Option<PathBuf>,
    load_context: EmbeddingLoadContext,
    // a GGUF's config, weights and tokenizer, with the pooling its metadata names
    prepared: Option<(super::loading::PreparedSource, EmbeddingGgufPooling)>,
}

#[derive(Clone, Copy, Default)]
pub(crate) enum EmbeddingLoadContext {
    #[default]
    Primary,
    Search,
}

impl EmbeddingLoadContext {
    fn weight_target(self) -> &'static str {
        match self {
            Self::Primary => "model",
            Self::Search => "search embedding model",
        }
    }
}

#[derive(Default)]
/// A builder for a loader for an embedding (non-quantized) model.
pub struct EmbeddingLoaderBuilder {
    model_id: Option<String>,
    config: EmbeddingSpecificConfig,
    kind: ModelKind,
    tokenizer_json: Option<String>,
    hf_cache_path: Option<PathBuf>,
    load_context: EmbeddingLoadContext,
}

#[derive(Clone, Default)]
/// Config specific to loading an embedding model.
pub struct EmbeddingSpecificConfig {
    pub topology: Option<Topology>,
    pub write_uqff: Option<UqffWriteConfig>,
    pub from_uqff: Option<Vec<PathBuf>>,
    pub imatrix: Option<PathBuf>,
    pub calibration_file: Option<PathBuf>,
    pub hf_cache_path: Option<PathBuf>,
}

impl EmbeddingLoaderBuilder {
    pub fn new(
        config: EmbeddingSpecificConfig,
        tokenizer_json: Option<String>,
        model_id: Option<String>,
    ) -> Self {
        let hf_cache_path = config.hf_cache_path.clone();
        Self {
            config,
            tokenizer_json,
            model_id,
            kind: ModelKind::Normal,
            hf_cache_path,
            ..Default::default()
        }
    }

    pub fn hf_cache_path(mut self, hf_cache_path: PathBuf) -> Self {
        self.hf_cache_path = Some(hf_cache_path);
        self
    }

    pub(crate) fn with_load_context(mut self, load_context: EmbeddingLoadContext) -> Self {
        self.load_context = load_context;
        self
    }

    pub fn build(self, loader: Option<EmbeddingLoaderType>) -> anyhow::Result<Box<dyn Loader>> {
        let loader: Box<dyn EmbeddingModelLoader> = match loader {
            Some(tp) => tp.loader()?,
            None => Box::new(AutoEmbeddingLoader),
        };
        Ok(Box::new(EmbeddingLoader {
            inner: loader,
            model_id: self.model_id.unwrap(),
            config: self.config,
            kind: self.kind,
            tokenizer_json: self.tokenizer_json,
            from_uqff: RwLock::new(None),
            hf_cache_path: self.hf_cache_path,
            load_context: self.load_context,
            prepared: None,
        }))
    }

    /// Over a GGUF's prepared config, weights and tokenizer, pooled as its metadata says and normalized as
    /// llama.cpp normalizes embeddings by default.
    pub(crate) fn build_with_source(
        self,
        loader: EmbeddingLoaderType,
        source: super::loading::PreparedSource,
        pooling: EmbeddingGgufPooling,
    ) -> anyhow::Result<Box<dyn Loader>> {
        Ok(Box::new(EmbeddingLoader {
            inner: loader.loader()?,
            model_id: self.model_id.unwrap(),
            config: self.config,
            kind: self.kind,
            tokenizer_json: self.tokenizer_json,
            from_uqff: RwLock::new(None),
            hf_cache_path: self.hf_cache_path,
            load_context: self.load_context,
            prepared: Some((source, pooling)),
        }))
    }
}

impl EmbeddingLoader {
    #[allow(clippy::too_many_arguments)]
    fn load_from_paths(
        &self,
        paths: &dyn ModelPaths,
        dtype: &dyn TryIntoDType,
        device: &Device,
        silent: bool,
        mapper: DeviceMapSetting,
        in_situ_quant: Option<IsqType>,
        mut paged_attn_config: Option<PagedAttentionConfig>,
        uqff: super::loading::UqffLoad<'_>,
    ) -> Result<super::loading::LoadOutcome> {
        let _progress_guard = ProgressScopeGuard::new(silent);
        let serve_written = uqff.serves_written(device);
        let in_situ_quant = in_situ_quant.filter(|_| !uqff.is_reload());
        // a reload reads the written UQFF: the imatrix and calibration were spent writing it
        let (imatrix, calibration_file) = match uqff {
            super::loading::UqffLoad::Reload(_) => (None, None),
            _ => (
                self.config.imatrix.as_ref(),
                self.config.calibration_file.as_ref(),
            ),
        };
        let from_uqff_files = self.from_uqff.read().unwrap();
        let uqff_files = uqff.reload_files().or(from_uqff_files.as_deref());
        let prepared = self.prepared.as_ref().map(|(source, _)| source);
        let config = super::loading::prepare_model_config(
            prepared,
            paths.get_config_filename(),
            uqff.reads(),
            None,
            false,
            None,
        )?;

        let embedding_tasks = self.inner.embedding_tasks(&config)?.map(Arc::new);
        let task_adapters = embedding_tasks
            .as_ref()
            .is_some_and(|tasks| !tasks.adapters.is_empty());
        if task_adapters {
            let shipped = match paths.get_adapter_paths() {
                super::AdapterPaths::Lora(adapters) => adapters.as_slice(),
                super::AdapterPaths::None => &[],
            };
            for adapter in embedding_tasks.iter().flat_map(|tasks| &tasks.adapters) {
                anyhow::ensure!(
                    shipped.iter().any(|shipped| &shipped.alias == adapter),
                    "the model's `{adapter}` task adapter is missing: expected `adapters/{adapter}/` beside its weights"
                );
            }
        }

        if paged_attn_config.is_some() {
            warn!("PagedAttention is not supported for embedding models, disabling it.");
            paged_attn_config = None;
        }

        debug!("Prompt chunk size is {ATTENTION_CHUNK_SIZE}.");

        let (session, mapper) = super::loading::open_load_session(
            super::loading::LoadSessionInputs {
                mapped: &*self.inner,
                isq: &*self.inner,
                config: &config,
                settings: super::loading::LoadSettings {
                    topology: self.config.topology.as_ref(),
                    organization: IsqOrganization::Default,
                    write_uqff: uqff.write(),
                    from_uqff: uqff.reads(),
                    has_imatrix: imatrix.is_some(),
                    has_calibration: calibration_file.is_some(),
                    calibrated_write: false,
                },
                paths,
                device,
                dtype,
                mapper,
                in_situ_quant,
                uqff_files,
                prepared,
                has_lora: task_adapters,
                matformer: None,
                matformer_sizing: false,
                non_mapped_unpacked: false,
                auto_device_map_params: None,
                weight_target: self.load_context.weight_target(),
                embeddings_on_host: false,
                moe_expert_cache: None,
                beside_bytes: 0,
            },
            &mut paged_attn_config,
        )?;
        trace!("Model config: {:?}", self.inner.get_config_repr(&config)?);

        // a classifier scores each input itself; an embedder pools through its sentence-transformers modules
        let is_classifier = self.inner.is_classifier(&config)?;
        let modules_config: Vec<_> = match paths.get_modules() {
            _ if is_classifier || self.prepared.is_some() => Vec::new(),
            Some(modules) if !modules.is_empty() => modules.to_vec(),
            _ => {
                warn!(
                    "No `modules.json`: mean pooling the encoder's output, as sentence-transformers does."
                );
                Vec::new()
            }
        };
        if !modules_config.is_empty() {
            anyhow::ensure!(
                matches!(
                    modules_config.first(),
                    Some(EmbeddingModulePaths::Transformer { .. })
                ),
                "an embedding model's first module is its Transformer"
            );
        }
        let module_types = modules_config
            .iter()
            .map(EmbeddingModulePaths::module_type)
            .collect::<Vec<_>>();
        let gives_token_vectors = gives_token_vectors(&*self.inner, &config, &module_types)?;
        anyhow::ensure!(
            !gives_token_vectors || self.inner.hides_tokens(&config)?,
            "this is a late-interaction model (ColBERT), which this architecture does not support"
        );

        let pools_last_token = self.prepared.is_none()
            && !is_classifier
            && self.inner.pools_last_token(&config)?
            && !module_types.contains(&EmbeddingModuleType::Pooling);
        let mut modules: Vec<Box<dyn Module + Send + Sync>> = Vec::new();
        if let Some((_, pooling)) = self
            .prepared
            .as_ref()
            .filter(|(_, pooling)| *pooling != EmbeddingGgufPooling::Rank)
        {
            let width = self.inner.state_width(&config)?;
            modules.push(Box::new(Pooling::from_gguf(*pooling, width)));
            modules.push(Box::new(Normalize));
        } else if pools_last_token {
            let hidden = self.inner.model_config(&config)?.hidden_size();
            modules.push(Box::new(Pooling::from_gguf(
                EmbeddingGgufPooling::Last,
                hidden,
            )));
            modules.push(Box::new(Normalize));
        } else if modules_config.is_empty() && !is_classifier {
            modules.push(Box::new(Pooling::mean(
                self.inner.model_config(&config)?.hidden_size(),
            )));
        }
        let mut vector_width = self.inner.state_width(&config)?;
        for module in &modules_config {
            match module {
                EmbeddingModulePaths::Transformer { .. } => (),
                EmbeddingModulePaths::Pooling { config, .. } => {
                    let layer = Pooling::from_json(&std::fs::read_to_string(config)?)?;
                    modules.push(Box::new(layer));
                }
                EmbeddingModulePaths::Dense { config, model, .. } => {
                    let config: Dense = serde_json::from_str(&std::fs::read_to_string(config)?)?;
                    let safetensors = unsafe { MmapedSafetensors::new(model)? };
                    let weight =
                        safetensors.load("linear.weight", &session.device, Some(session.dtype))?;
                    let bias = if config.bias {
                        Some(safetensors.load(
                            "linear.bias",
                            &session.device,
                            Some(session.dtype),
                        )?)
                    } else {
                        None
                    };
                    let (out_f, in_f) = weight.dims2()?;
                    assert_eq!((out_f, in_f), (config.out_features, config.in_features));
                    if !matches!(config.activation_function, DenseActivation::Identity) {
                        anyhow::bail!("Expected Identity activation function.");
                    }

                    vector_width = out_f;
                    modules.push(Box::new(Linear::new(weight, bias)));
                }
                EmbeddingModulePaths::Normalize { .. } => {
                    modules.push(Box::new(Normalize));
                }
            }
        }
        if gives_token_vectors {
            modules.push(Box::new(Normalize));
        }
        let (model, tracker, task_lora, _) = super::loading::load_model(
            &*self.inner,
            &session,
            mapper,
            super::loading::ModelLoadInputs {
                config: &config,
                paths,
                silent,
                organization: IsqOrganization::Default,
                from_uqff: uqff.reads(),
                write_uqff: uqff.write().is_some(),
                prepared,
                lora: task_adapters.then(crate::LoraRuntimeConfig::default),
            },
        )?;
        let super::loading::LoadSession {
            pipeline_mapper,
            dtype,
            plan,
            ..
        } = session;
        let load_device = plan.load_device.clone();

        let tokenizer = match prepared {
            Some(source) => source.tokenizer.clone(),
            None => get_tokenizer(paths.get_tokenizer_filename(), None)?,
        };
        let settings_dir = paths.get_config_filename().parent();
        let late_interaction = match settings_dir.filter(|_| gives_token_vectors) {
            Some(dir) => Some(Arc::new(LateInteraction::read(
                dir,
                &tokenizer,
                vector_width,
            )?)),
            None => None,
        };
        let sidecars = settings_dir
            .into_iter()
            .flat_map(|dir| {
                [
                    SENTENCE_BERT_CONFIG,
                    LATE_INTERACTION_CONFIG,
                    TOKENIZER_CONFIG,
                ]
                .map(|file| (dir.join(file), PathBuf::from(file)))
            })
            .filter(|(path, _)| path.is_file())
            .collect::<Vec<_>>();

        let modules_json = EmbeddingModulePaths::serialize_modules(&modules_config);
        // cloned out so the tracker lock is not held through calibration and the UQFF write
        let tracked = tracker.get().clone();
        let written = super::isq_flow::finish_isq_load(super::isq_flow::FinishIsqLoad {
            plan: &plan,
            modules: tracked,
            drive: &super::isq_flow::EmbeddingCalibrationDrive(&*model),
            in_situ_quant,
            imatrix,
            calibration_file,
            measure: None,
            exl3_out: None,
            source: super::isq_flow::CheckpointFiles {
                weights: paths.get_weight_filenames(),
                config: paths.get_config_filename(),
                overlays: None,
            },
            calibration: super::isq_flow::CalibrationCtx {
                tokenizer: &tokenizer,
                bos_tok_id: None,
                load_device: &load_device,
                stream_device: None,
                mapper: Some(pipeline_mapper.as_ref()),
            },
            uqff: uqff.write().map(|write| super::isq_flow::UqffArtifact {
                config: write,
                residual: model.residual_tensors(),
                full_ser: UqffFullSer {
                    tokenizer: &tokenizer,
                    template_filename: paths.get_template_filename(),
                    effective_chat_template: None,
                    generation_config: paths.get_gen_conf_filename(),
                    config: config.clone(),
                    processor_filename: paths.get_processor_config(),
                    preprocessor_filename: paths.get_preprocessor_config(),
                    modules: Some(&modules_json),
                    module_paths: Some(&modules_config),
                    sidecars: &sidecars,
                },
            }),
        })?;
        if serve_written && let Some(files) = written.filter(|files| !files.is_empty()) {
            return Ok(super::loading::LoadOutcome::Written(files));
        }

        let has_causal_attention = self.inner.has_causal_attention(&config)?;
        let decision_spec = self.inner.decision_spec(&config)?.map(Arc::new);
        let label_decision = prepared.and_then(|source| source.label_decision.clone());
        let capabilities = match decision_spec.is_none() && label_decision.is_none() {
            true => Some(Arc::new(EmbeddingCapabilities {
                reranks: reranks(&*self.inner, &config, &module_types)?,
                prompts: match settings_dir.filter(|_| prepared.is_none()) {
                    Some(dir) => sentence_prompts(dir),
                    None => BTreeMap::new(),
                },
                tasks: embedding_tasks
                    .iter()
                    .flat_map(|tasks| tasks.names.iter().cloned())
                    .collect(),
                dimensions: (!is_classifier && !gives_token_vectors).then(|| {
                    let names = ModelNames {
                        model_id: &self.model_id,
                        general_name: prepared.and_then(|source| source.general_name.as_deref()),
                        file: prepared
                            .and_then(|source| Some(source.source_weight_files.first()?.as_path())),
                    };
                    EmbeddingDimensions::new(vector_width, &config, &names)
                }),
            })),
            false => None,
        };
        let media = self.inner.media_processor(&config, &|| {
            Ok(super::multimodal::model_processor_configs(None, paths)?.0)
        })?;
        let mut input = vec![SupportedModality::Text];
        if media.as_ref().is_some_and(|media| media.reads_images()) {
            input.push(SupportedModality::Vision);
        }
        if media.as_ref().is_some_and(|media| media.reads_audio()) {
            input.push(SupportedModality::Audio);
        }
        let model_max_seq_len = self.inner.model_config(&config)?.max_seq_len();
        let max_seq_len = match &late_interaction {
            Some(model) => Some(model.document_length),
            None => sentence_max_seq_length(paths.get_config_filename()),
        }
        .map_or(model_max_seq_len, |len| len.min(model_max_seq_len));
        let tracked_modules = tracker.get().clone();
        // rank-sliced layers re-slice at source read; inexpressible slices fall back per layer
        let source_weight_files =
            super::loading::source_weight_files(None, uqff.reads(), paths.get_weight_filenames());

        Ok(super::loading::LoadOutcome::Pipeline(Arc::new(Mutex::new(
            EmbeddingPipeline {
                dummy_cache: EitherCache::Full(crate::pipeline::Cache::new(0)),
                capabilities,
                embedding_tasks,
                task_lora,
                decision_spec,
                model,
                tracked_modules,
                source_weight_files,
                tokenizer: tokenizer.into(),
                model_id: self.model_id.clone(),
                metadata: Arc::new(GeneralMetadata {
                    speech_sample_rate: None,
                    prompt_chunk_tokens: None,
                    max_seq_len,
                    llg_factory: None,
                    no_prefix_cache: false,
                    num_hidden_layers: 1, // read only to size caches
                    eos_tok: vec![],
                    kind: ModelKind::Normal,
                    no_kv_cache: true, // NOTE(EricLBuehler): no cache for these.
                    activation_dtype: dtype,
                    sliding_window: None,
                    cache_config: None,
                    cache_engine: None,
                    model_metadata: None,
                    modalities: Modalities {
                        input,
                        output: vec![SupportedModality::Embedding],
                    },
                    loaded_only_to_write: uqff.write().is_some(),
                    label_decision,
                    token_vector_width: late_interaction.as_ref().map(|model| model.width),
                    audio_transcriber: None,
                    prompt_activation_bytes_per_token: None,
                    residual_activations: false,
                    bf16_matmuls: false,
                    output_special_tokens: false,
                    window_keeps_prompt: false,
                }),
                mapper: pipeline_mapper,
                modules,
                late_interaction,
                media,
                processor: Arc::new(EmbeddingProcessor {
                    has_causal_attention,
                }),
            },
        ))))
    }
}

impl Loader for EmbeddingLoader {
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let silent = options.silent;
        let _progress_guard = ProgressScopeGuard::new(silent);
        let paths = super::loading::hub_model_paths(
            super::loading::HubPathsRequest {
                hf_cache_path: self.hf_cache_path.clone(),
                model_id: &self.model_id,
                tokenizer_json: self.tokenizer_json.as_deref(),
                chat_template: None,
                token_source: &token_source,
                revision,
                silent,
                from_uqff: self.config.from_uqff.as_deref(),
            },
            &self.from_uqff,
            super::paths::get_embedding_paths,
        )?;
        self.load_model_from_path(&paths, options)
    }

    fn load_model_from_path(
        &self,
        paths: &dyn ModelPaths,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let LoadOptions {
            dtype,
            device,
            silent,
            mapper,
            in_situ_quant,
            paged_attn_config,
            ..
        } = options;
        let uqff = super::loading::UqffLoad::new(
            self.config.from_uqff.is_some(),
            self.config.write_uqff.as_ref(),
        )?;
        super::loading::load_serving_written(uqff, |uqff| {
            self.load_from_paths(
                paths,
                dtype,
                device,
                silent,
                mapper.clone(),
                in_situ_quant,
                paged_attn_config,
                uqff,
            )
        })
    }

    fn get_id(&self) -> String {
        self.model_id.to_string()
    }

    fn get_kind(&self) -> ModelKind {
        self.kind.clone()
    }
}

impl PreProcessingMixin for EmbeddingPipeline {
    fn get_processor(&self) -> Arc<dyn Processor> {
        self.processor.clone()
    }
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
        None
    }
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        None
    }
}

impl IsqPipelineMixin for EmbeddingPipeline {
    fn re_isq_model(&mut self, dtype: IsqType) -> Result<()> {
        super::isq_flow::requantize_tracked_modules(&self.tracked_modules, dtype)
    }

    fn begin_calibration(&mut self) -> Result<()> {
        super::isq_flow::begin_calibration(&self.tracked_modules).map(|_| ())
    }

    fn calibration_status(&self) -> Result<super::isq_flow::CalibrationStatus> {
        Ok(super::isq_flow::calibration_status(&self.tracked_modules))
    }

    fn apply_calibration(
        &mut self,
        save_cimatrix: Option<std::path::PathBuf>,
    ) -> Result<super::isq_flow::CalibrationStatus> {
        super::isq_flow::apply_calibration(
            &self.tracked_modules,
            &self.source_weight_files,
            None,
            save_cimatrix.as_deref(),
        )
    }
}

impl CacheManagerMixin for EmbeddingPipeline {
    fn clone_in_cache(&self, _seqs: &mut [&mut Sequence]) -> inference_tensor::Result<()> {
        Ok(())
    }
    fn clone_out_cache(&self, _seqs: &mut [&mut Sequence]) {}
    fn set_none_cache(
        &self,
        _seqs: &mut [&mut Sequence],
        _modify_draft_cache: bool,
        _load_preallocated_cache: bool,
    ) -> inference_tensor::Result<()> {
        Ok(())
    }
    fn cache(&self) -> &EitherCache {
        &self.dummy_cache
    }
}

impl EmbeddingPipeline {
    /// Each row's task adapter for a forward over `seq_len` tokens; `None` when no row names a task.
    fn task_execution(
        &self,
        tasks: &[Option<usize>],
        seq_len: usize,
    ) -> inference_tensor::Result<Option<Arc<inference_quant::LoraExecution>>> {
        let (Some(runtime), Some(names)) = (&self.task_lora, &self.embedding_tasks) else {
            return Ok(None);
        };
        if tasks.iter().all(Option::is_none) {
            return Ok(None);
        }
        let leases = tasks
            .iter()
            .map(|task| {
                task.map(|task| runtime.resolve_alias(&names.adapters[task]))
                    .transpose()
                    .map_err(inference_tensor::Error::msg)
            })
            .collect::<inference_tensor::Result<Vec<_>>>()?;
        runtime.execution(&leases, seq_len).map(Some)
    }
}

impl MetadataMixin for EmbeddingPipeline {
    fn device(&self) -> Device {
        self.model.device().clone()
    }
    fn get_metadata(&self) -> Arc<GeneralMetadata> {
        self.metadata.clone()
    }
    fn name(&self) -> String {
        self.model_id.clone()
    }
    fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
        Some(self.tokenizer.clone())
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        Some(&*self.mapper)
    }
}

impl Pipeline for EmbeddingPipeline {
    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        _return_raw_logits: bool,
    ) -> inference_tensor::Result<ForwardInputsResult> {
        let ModelInputs {
            input_ids,
            extras,
            flash_meta,
            tasks,
        } = *inputs.downcast::<ModelInputs>().expect("Downcast failed.");

        let execution = self.task_execution(&tasks, input_ids.dim(1)?)?;
        let mut xs = inference_quant::with_lora_execution(execution, || {
            self.model.forward(&input_ids, &extras, &flash_meta)
        })?;
        for module in &self.modules {
            xs = module.forward(&xs)?;
        }

        Ok(ForwardInputsResult::Embeddings { embeddings: xs })
    }
    fn sample_causal_gen<'a>(
        &'a self,
        seqs: &'a mut [&mut Sequence],
        logits: Vec<Tensor>,
        prefix_cacher: &'a mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> BoxFuture<'a, Result<(), inference_tensor::Error>> {
        sample_and_add_toks(self, seqs, logits, prefix_cacher, disable_eos_stop, rng)
    }
    fn category(&self) -> ModelCategory {
        ModelCategory::Embedding
    }
    fn embedding_tasks(&self) -> Option<Arc<inference_nn::embedding::EmbeddingTasks>> {
        self.embedding_tasks.clone()
    }
    fn embedding_capabilities(&self) -> Option<Arc<EmbeddingCapabilities>> {
        self.capabilities.clone()
    }
    fn embedding_media(&self) -> Option<Arc<dyn EmbeddingMediaProcessor>> {
        self.media.clone()
    }
    fn late_interaction(&self) -> Option<Arc<LateInteraction>> {
        self.late_interaction.clone()
    }
    fn decision_spec(&self) -> Option<Arc<inference_nn::decision::DecisionSpec>> {
        self.decision_spec.clone()
    }
}

impl AnyMoePipelineMixin for EmbeddingPipeline {}
