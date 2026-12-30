use super::decoder::{DecoderModel, DecoderPipeline, MediaState};
use super::decoder_core::{DecoderCore, DecoderCoreArgs, LoadedModelView};
use super::isq::{UqffFullSer, UqffWriteConfig};
use super::loaders::MultimodalLoaderTypeExt;
use super::{
    AutoMultimodalLoader, Loader, ModelKind, ModelPaths, MultimodalLoaderType,
    MultimodalModelLoader, SupportedModality, TokenSource,
};
use crate::attention::ATTENTION_CHUNK_SIZE;
use crate::pipeline::LoadOptions;

use crate::pipeline::IsqOrganization;
use crate::pipeline::tokenizer::get_tokenizer;
use crate::utils::progress::ProgressScopeGuard;
use crate::vision_models::preprocessor_config::PreProcessorConfig;
use crate::vision_models::processor_config::ProcessorConfig;
use crate::{
    DeviceMapSetting, LoraAdapterSpec, LoraRuntimeConfig, PagedAttentionConfig, Pipeline, Topology,
    TryIntoDType,
};
use anyhow::{Context, Result};
use inference_quant::IsqType;
use inference_tensor::Device;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use tokenizers::AddedToken;
use tokio::sync::Mutex;
use tracing::{debug, trace};

fn read_config(path: &Path) -> Result<String> {
    fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))
}

/// The preprocessor and processor configs from their files' paths and contents. Some models only ship the preprocessor
/// settings nested in `processor_config.json`.
fn processor_configs(
    preprocessor: Option<(&Path, &str)>,
    processor: Option<(&Path, &str)>,
) -> Result<(PreProcessorConfig, Option<ProcessorConfig>)> {
    let mut preprocessor_config = match (preprocessor, processor) {
        (Some((path, json)), None) => {
            serde_json::from_str(json).with_context(|| format!("parsing {}", path.display()))?
        }
        (Some((path, json)), Some((processor_path, processor_json))) => {
            PreProcessorConfig::from_both_json(json, processor_json).with_context(|| {
                format!(
                    "parsing {} and {}",
                    path.display(),
                    processor_path.display()
                )
            })?
        }
        (None, Some((path, json))) => PreProcessorConfig::from_processor_config_json(json)
            .with_context(|| format!("parsing {}", path.display()))?,
        (None, None) => PreProcessorConfig::default(),
    };
    if let Some((path, json)) = processor {
        preprocessor_config.video = PreProcessorConfig::video_section(json)
            .with_context(|| format!("parsing {}", path.display()))?;
    }
    let processor_config: Option<ProcessorConfig> = processor
        .map(|(path, json)| {
            serde_json::from_str(json).with_context(|| format!("parsing {}", path.display()))
        })
        .transpose()?;
    // a clip's cap has no other place, and the cache is sized by the preprocessor config
    if let Some(processor_config) = processor_config.as_ref() {
        preprocessor_config.audio_seq_length = processor_config.audio_seq_length;
    }
    Ok((preprocessor_config, processor_config))
}

/// The configs `source` carries, or the ones among the model's files.
pub(super) fn model_processor_configs(
    source: Option<&super::loading::PreparedSource>,
    paths: &dyn ModelPaths,
) -> Result<(PreProcessorConfig, Option<ProcessorConfig>)> {
    if let Some(source) = source {
        let preprocessor = source.preprocessor_config.as_deref();
        let processor = source.processor_config.as_deref();
        return processor_configs(
            preprocessor.map(|json| (Path::new("preprocessor_config.json"), json)),
            processor.map(|json| (Path::new("processor_config.json"), json)),
        );
    }
    let preprocessor = paths.get_preprocessor_config().as_deref();
    let processor = paths.get_processor_config().as_deref();
    let preprocessor_json = preprocessor.map(read_config).transpose()?;
    let processor_json = processor.map(read_config).transpose()?;
    processor_configs(
        preprocessor.zip(preprocessor_json.as_deref()),
        processor.zip(processor_json.as_deref()),
    )
}

/// A loader for a multimodal (non-quantized) model.
pub struct MultimodalLoader {
    inner: Box<dyn MultimodalModelLoader>,
    model_id: String,
    config: MultimodalSpecificConfig,
    kind: ModelKind,
    chat_template: Option<String>,
    tokenizer_json: Option<String>,
    from_uqff: RwLock<Option<Vec<PathBuf>>>,
    jinja_explicit: Option<String>,
    hf_cache_path: Option<PathBuf>,
    lora_adapters: Option<Vec<LoraAdapterSpec>>,
    lora_runtime_config: Option<LoraRuntimeConfig>,
    loader_type: Option<MultimodalLoaderType>,
    prepared_source: Option<super::loading::PreparedSource>,
    mtp: bool,
    mtp_checkpoint: Option<PathBuf>,
    encoder_cache_memory_bytes: Option<usize>,
}

#[derive(Default)]
/// A builder for a loader for a multimodal (non-quantized) model.
pub struct MultimodalLoaderBuilder {
    model_id: Option<String>,
    config: MultimodalSpecificConfig,
    kind: ModelKind,
    chat_template: Option<String>,
    tokenizer_json: Option<String>,
    jinja_explicit: Option<String>,
    hf_cache_path: Option<PathBuf>,
    lora_adapters: Option<Vec<LoraAdapterSpec>>,
    lora_runtime_config: Option<LoraRuntimeConfig>,
    mtp: bool,
    mtp_checkpoint: Option<PathBuf>,
    encoder_cache_memory_bytes: Option<usize>,
}

#[derive(Clone, Default)]
/// Config specific to loading a multimodal model.
pub struct MultimodalSpecificConfig {
    pub topology: Option<Topology>,
    pub write_uqff: Option<UqffWriteConfig>,
    pub from_uqff: Option<Vec<PathBuf>>,
    pub max_edge: Option<u32>,
    pub max_model_len: Option<usize>,
    pub hf_config_overrides: Option<super::HfConfigOverrides>,
    pub imatrix: Option<PathBuf>,
    pub calibration_file: Option<PathBuf>,
    /// What the load measures of its text model, in place of serving.
    pub measure: Option<super::isq::MeasureConfig>,
    pub hf_cache_path: Option<PathBuf>,
    pub matformer_config_path: Option<PathBuf>,
    pub matformer_slice_name: Option<String>,
    pub organization: IsqOrganization,
    /// Residual activation blocks on or off, over the model's own choice.
    pub residual_activations: Option<bool>,
}

impl MultimodalLoaderBuilder {
    pub fn new(
        config: MultimodalSpecificConfig,
        chat_template: Option<String>,
        tokenizer_json: Option<String>,
        model_id: Option<String>,
        jinja_explicit: Option<String>,
    ) -> Self {
        let hf_cache_path = config.hf_cache_path.clone();
        Self {
            config,
            chat_template,
            tokenizer_json,
            model_id,
            jinja_explicit,
            kind: ModelKind::Normal,
            hf_cache_path,
            lora_adapters: None,
            lora_runtime_config: None,
            mtp: false,
            mtp_checkpoint: None,
            encoder_cache_memory_bytes: None,
        }
    }

    /// Load the MTP head built into the checkpoint so it can drive speculative decoding.
    pub fn with_mtp(mut self, mtp: bool) -> Self {
        self.mtp = mtp;
        self
    }

    /// A checkpoint directory the built-in MTP head's weights load from in place of the model's own.
    pub fn with_mtp_checkpoint(mut self, checkpoint: Option<PathBuf>) -> Self {
        self.mtp_checkpoint = checkpoint;
        self
    }

    pub fn with_encoder_cache_memory_bytes(mut self, max_bytes: Option<usize>) -> Self {
        if let Some(max_bytes) = max_bytes {
            assert!(max_bytes > 0, "encoder cache memory must be nonzero");
        }
        self.encoder_cache_memory_bytes = max_bytes;
        self
    }

    pub fn with_lora(
        mut self,
        adapters: Vec<LoraAdapterSpec>,
        runtime_config: LoraRuntimeConfig,
    ) -> Self {
        self.kind = ModelKind::Lora;
        self.lora_adapters = Some(adapters);
        self.lora_runtime_config = Some(runtime_config);
        self
    }

    pub fn hf_cache_path(mut self, hf_cache_path: PathBuf) -> Self {
        self.hf_cache_path = Some(hf_cache_path);
        self
    }

    fn build_inner(
        self,
        loader: Option<MultimodalLoaderType>,
        prepared_source: Option<super::loading::PreparedSource>,
    ) -> anyhow::Result<Box<dyn Loader>> {
        let loader_type = loader.clone();
        let loader: Box<dyn MultimodalModelLoader> = match loader {
            Some(tp) => tp.loader()?,
            None => Box::new(AutoMultimodalLoader),
        };
        Ok(Box::new(MultimodalLoader {
            inner: loader,
            model_id: self.model_id.unwrap(),
            config: self.config,
            kind: self.kind,
            chat_template: self.chat_template,
            tokenizer_json: self.tokenizer_json,
            jinja_explicit: self.jinja_explicit,
            from_uqff: RwLock::new(None),
            hf_cache_path: self.hf_cache_path,
            lora_adapters: self.lora_adapters,
            lora_runtime_config: self.lora_runtime_config,
            loader_type,
            prepared_source,
            mtp: self.mtp,
            mtp_checkpoint: self.mtp_checkpoint,
            encoder_cache_memory_bytes: self.encoder_cache_memory_bytes,
        }))
    }

    pub fn build(self, loader: Option<MultimodalLoaderType>) -> anyhow::Result<Box<dyn Loader>> {
        self.build_inner(loader, None)
    }

    pub(crate) fn build_with_source(
        mut self,
        loader: MultimodalLoaderType,
        source: super::loading::PreparedSource,
        kind: ModelKind,
    ) -> anyhow::Result<Box<dyn Loader>> {
        self.kind = kind;
        self.build_inner(Some(loader), Some(source))
    }
}

impl MultimodalLoader {
    fn validate_dynamic_lora(&self) -> Result<()> {
        super::validate_lora_loader_config(
            self.lora_adapters.as_deref(),
            self.lora_runtime_config,
        )?;
        if self.lora_adapters.is_some()
            && !self
                .loader_type
                .as_ref()
                .is_some_and(supports_dynamic_lora_loader)
        {
            anyhow::bail!("dynamic LoRA is not supported for this multimodal architecture");
        }
        Ok(())
    }
}

pub(super) fn supports_dynamic_lora_loader(loader: &MultimodalLoaderType) -> bool {
    matches!(
        loader,
        MultimodalLoaderType::Qwen2VL
            | MultimodalLoaderType::Qwen2_5VL
            | MultimodalLoaderType::Qwen3VL
            | MultimodalLoaderType::Qwen3VLMoE
            | MultimodalLoaderType::Qwen3_5
            | MultimodalLoaderType::Qwen3_5Moe
            | MultimodalLoaderType::Qwen4Exp
            | MultimodalLoaderType::Gemma3
            | MultimodalLoaderType::Gemma3n
            | MultimodalLoaderType::Idefics3
            | MultimodalLoaderType::Mistral3
            | MultimodalLoaderType::Llama4
            | MultimodalLoaderType::Lfm2Vl
            | MultimodalLoaderType::Lfm3Vl
            | MultimodalLoaderType::Lfm3Omni
            | MultimodalLoaderType::Gemma4
            | MultimodalLoaderType::MuseGlimmer
    )
}

impl MultimodalLoader {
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
        embeddings_on_host: bool,
        moe_expert_cache: Option<usize>,
        stream_device: Option<&Device>,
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
        self.validate_dynamic_lora()?;
        let config = super::loading::prepare_model_config(
            self.prepared_source.as_ref(),
            paths.get_config_filename(),
            uqff.reads(),
            self.config.hf_config_overrides.as_ref(),
            self.mtp,
            self.mtp_checkpoint.as_deref(),
        )?;
        let config = match self.prepared_source {
            Some(_) => config,
            None => super::class_head::with_class_head(config, paths.get_weight_filenames())?,
        };
        // as `tokenizer.json` text, whichever file the tokenizer was built from
        let tokenizer_json = |path: &Path| -> Result<String> {
            get_tokenizer(path, None)?
                .to_string(false)
                .map_err(anyhow::Error::msg)
        };
        let config = match paths.get_companion_config() {
            Some(companion) => self.inner.with_companion_config(
                &config,
                &fs::read_to_string(companion)?,
                &tokenizer_json(paths.get_tokenizer_filename())?,
            )?,
            None => config,
        };
        let alignment_tokenizer = paths.get_alignment_tokenizer().or_else(|| {
            self.inner
                .aligns_with_own_tokenizer(&config)
                .then(|| paths.get_tokenizer_filename())
        });
        let config = match alignment_tokenizer {
            Some(tokenizer) => inference_nn::loaders::with_alignment_tokenizer(
                &config,
                &tokenizer_json(tokenizer)?,
            )?,
            None => config,
        };
        let config = match paths.get_audio_codec_config() {
            Some(codec) => {
                inference_nn::loaders::with_audio_codec(&config, &fs::read_to_string(codec)?)?
            }
            None => config,
        };
        super::loaders::validate_lora_qk_rope_layout(&config, self.lora_adapters.is_some())?;
        let mut modalities = self.inner.modalities(&config)?;
        let residual_activations = self
            .config
            .residual_activations
            .unwrap_or_else(|| self.inner.residual_activations(&config));
        let auto_dtype = inference_nn::utils::normal::ModelAutoDType {
            dtype,
            residual: residual_activations,
            f32_by_default: self.inner.f32_by_default(&config),
            f16_overflows: self.inner.f16_overflows(&config),
        };
        let dtype: &dyn TryIntoDType = &auto_dtype;
        // the caches sized and made below take the model's precision
        let _residual = inference_tensor::residual::enter(residual_activations);
        let runtime_config = self
            .inner
            .runtime_config(&config, self.config.max_model_len)?;
        let runtime_config = inference_nn::loaders::with_audio_detokenizer_beside(
            runtime_config,
            paths.get_config_filename(),
        )?;

        if !self.inner.supports_paged_attention_on(&config, device) {
            paged_attn_config = None;
        }
        if device.is_vulkan() && paged_attn_config.is_some() {
            super::loading::drop_paged_attention_vulkan_lacks(
                device,
                &*self.inner.model_config(&config)?,
                &mut paged_attn_config,
            )?;
        }
        let supports_encoder_cache = self.inner.supports_encoder_cache(&config);
        if self.encoder_cache_memory_bytes.is_some() && !supports_encoder_cache {
            inference_quant::log::once_log_warn(
                "Configured encoder cache capacity ignored because this model has no encoder cache",
            );
        }
        if let (Some(bytes), Some(cache_config)) = (
            self.encoder_cache_memory_bytes
                .filter(|_| supports_encoder_cache),
            paged_attn_config.as_mut(),
        ) {
            *cache_config = (*cache_config).with_base_device_memory_reservation(bytes)?;
        }

        debug!("Prompt chunk size is {ATTENTION_CHUNK_SIZE}.");

        // Tokenizer deserialization can briefly use far more memory than its final representation.
        let (processor, preprocessor_config, tokenizer) = {
            let (mut preprocessor_config, processor_config) =
                model_processor_configs(self.prepared_source.as_ref(), paths)?;
            // a video section inside `processor_config.json` goes before a file of its own
            if preprocessor_config.video.is_none()
                && let Some(path) = paths.get_video_preprocessor_config()
            {
                let json = read_config(path)?;
                let config = serde_json::from_str(&json)
                    .with_context(|| format!("parsing {}", path.display()))?;
                preprocessor_config.video = Some(Box::new(config));
            }
            let loader_type = match &self.loader_type {
                Some(loader_type) => loader_type.clone(),
                None => AutoMultimodalLoader::loader_type(&config)?,
            };
            let processor = loader_type.get_processor(
                &config,
                processor_config,
                preprocessor_config.clone(),
                self.config.max_edge,
            )?;
            let tokenizer = match self.prepared_source.as_ref() {
                Some(source) => {
                    let mut tokenizer = source.tokenizer.clone();
                    tokenizer
                        .add_special_tokens(
                            processor
                                .get_special_tokens()
                                .iter()
                                .map(|token| AddedToken::from((*token).to_string(), true)),
                        )
                        .map_err(anyhow::Error::msg)?;
                    tokenizer
                }
                None => get_tokenizer(
                    paths.get_tokenizer_filename(),
                    Some(processor.get_special_tokens()),
                )?,
            };
            (processor, preprocessor_config, tokenizer)
        };

        if let Some(cfg) = paged_attn_config.as_mut() {
            cfg.longest_media_tokens = self.inner.longest_media_tokens(
                &config,
                &preprocessor_config,
                self.config.max_edge,
            )?;
        }

        let runtime_config =
            (self.inner).with_processor_budgets(&runtime_config, &preprocessor_config)?;
        let matformer = super::loading::load_matformer_slice(
            self.config.matformer_config_path.as_deref(),
            self.config.matformer_slice_name.as_deref(),
        )?;
        let auto_device_map_params = |params: &crate::device_map::AutoDeviceMapParams| {
            self.inner.auto_device_map_params(&runtime_config, params)
        };
        let (session, mapper) = super::loading::open_load_session(
            super::loading::LoadSessionInputs {
                mapped: &*self.inner,
                isq: &*self.inner,
                config: &runtime_config,
                settings: super::loading::LoadSettings {
                    topology: self.config.topology.as_ref(),
                    organization: self.config.organization,
                    write_uqff: uqff.write(),
                    from_uqff: uqff.reads(),
                    has_imatrix: imatrix.is_some(),
                    has_calibration: calibration_file.is_some() || self.config.measure.is_some(),
                    calibrated_write: self.config.measure.is_some(),
                },
                paths,
                device,
                dtype,
                mapper,
                in_situ_quant,
                uqff_files,
                prepared: self.prepared_source.as_ref(),
                has_lora: self.lora_adapters.is_some(),
                matformer,
                matformer_sizing: true,
                non_mapped_unpacked: true,
                auto_device_map_params: Some(&auto_device_map_params),
                weight_target: "model",
                embeddings_on_host,
                moe_expert_cache,
                beside_bytes: 0,
            },
            &mut paged_attn_config,
        )?;
        trace!("Model config: {:?}", self.inner.get_config_repr(&config)?);
        let _stream = stream_device.map(|_| inference_nn::decoder::stream_layers());
        let (model, tracker, dynamic_lora, _) = super::loading::load_model(
            &*self.inner,
            &session,
            mapper,
            super::loading::ModelLoadInputs {
                config: &runtime_config,
                paths,
                silent,
                organization: self.config.organization,
                from_uqff: uqff.reads(),
                write_uqff: uqff.write().is_some(),
                prepared: self.prepared_source.as_ref(),
                lora: super::loading::lora_runtime(&self.kind, self.lora_runtime_config),
            },
        )?;
        let super::loading::LoadSession {
            device,
            available_devices,
            weight_source,
            max_kv_tokens,
            prompt_chunk_tokens,
            pipeline_mapper,
            layer_devices,
            dtype,
            plan,
            ..
        } = session;
        let load_device = plan.load_device.clone();
        if model.speaks_replies() {
            modalities.output.push(SupportedModality::Audio);
        }

        if let Some(max_bytes) = self
            .encoder_cache_memory_bytes
            .filter(|_| supports_encoder_cache)
        {
            assert!(
                model.configure_encoder_cache_memory_bytes(max_bytes),
                "multimodal loader advertised an encoder cache but the model did not expose one"
            );
        }

        // Release Metal loader scratch buffers before constructing the remaining pipeline state.
        for device in &available_devices {
            if matches!(device, Device::Metal(_)) {
                device.synchronize()?;
            }
        }

        let gen_conf = super::loading::generation_config(
            self.prepared_source
                .as_ref()
                .map(|source| source.generation_config.clone()),
            paths,
            &config,
        );
        if model.is_block_diffusion()
            && let Some(raw) = paths
                .get_gen_conf_filename()
                .and_then(|f| fs::read_to_string(f).ok())
        {
            model.configure_block_diffusion(&raw);
        }
        let mut chat_template = super::loading::load_chat_template(
            paths,
            self.jinja_explicit.as_ref(),
            self.chat_template.as_ref(),
            self.prepared_source.as_ref(),
            super::loading::LoaderTemplates {
                default: self.inner.default_chat_template(&config),
                for_encoder: &|source| self.inner.encoder_chat_template(&config, source),
                overrides_checkpoint: self.inner.template_overrides_checkpoint(&config),
            },
        );

        super::loading::fill_bos_eos(&mut chat_template, self.inner.default_bos_eos(&config));

        let mut sidecars = match paths.get_config_filename().parent() {
            Some(dir) if model.speaks_replies() => {
                inference_nn::loaders::audio_detokenizer_files_beside(dir)
            }
            _ => Vec::new(),
        };
        let config_path = paths.get_config_filename();
        let d1 = match self.prepared_source {
            Some(_) => None,
            None => super::d1_decision::profile(&config, config_path, &tokenizer)?,
        };
        if d1.is_some() {
            sidecars.push(super::d1_decision::sidecar(config_path));
        }
        // cloned out so the tracker lock is not held through calibration and the UQFF write
        let tracked = tracker.get().clone();
        let written = super::isq_flow::finish_isq_load(super::isq_flow::FinishIsqLoad {
            plan: &plan,
            modules: tracked,
            drive: &super::isq_flow::MultimodalCalibrationDrive(&*model),
            in_situ_quant,
            imatrix,
            calibration_file,
            measure: self.config.measure.as_ref(),
            exl3_out: None,
            source: super::isq_flow::CheckpointFiles {
                weights: self
                    .prepared_source
                    .as_ref()
                    .map_or(paths.get_weight_filenames(), |s| &s.source_weight_files),
                config: paths.get_config_filename(),
                overlays: self.prepared_source.as_ref().map(|s| &s.overlays),
            },
            calibration: super::isq_flow::CalibrationCtx {
                tokenizer: &tokenizer,
                bos_tok_id: super::isq_flow::added_bos(&tokenizer),
                load_device: &load_device,
                stream_device,
                mapper: Some(pipeline_mapper.as_ref()),
            },
            uqff: uqff.write().map(|write| super::isq_flow::UqffArtifact {
                config: write,
                residual: super::loading::uqff_residual_tensors(self.config.organization, &*model),
                full_ser: UqffFullSer {
                    tokenizer: &tokenizer,
                    template_filename: paths.get_template_filename(),
                    effective_chat_template: Some(&chat_template),
                    generation_config: super::loading::uqff_generation_config_file(
                        paths,
                        self.prepared_source.as_ref(),
                    ),
                    config: config.clone(),
                    processor_filename: paths.get_processor_config(),
                    preprocessor_filename: paths.get_preprocessor_config(),
                    modules: None,
                    module_paths: None,
                    sidecars: &sidecars,
                },
            }),
        })?;
        if serve_written && let Some(files) = written.filter(|files| !files.is_empty()) {
            if self.prepared_source.is_some() {
                anyhow::bail!(
                    "Wrote the UQFF to `{}`; a model read from GGUF serves from it on a GPU only through a load with `from_uqff`.",
                    files[0].display()
                );
            }
            return Ok(super::loading::LoadOutcome::Written(files));
        }

        let decision = match d1 {
            Some(decision) => Some(decision),
            None if self.prepared_source.is_some() => None,
            None => match super::joint_decision::profile(&config, &tokenizer)? {
                Some(decision) => Some(decision),
                None => super::class_head::class_decision(&config, &tokenizer)?,
            },
        };
        let tracked_modules = tracker.get().clone();
        // rank-sliced layers re-slice at source read; inexpressible slices fall back per layer
        let source_weight_files = super::loading::source_weight_files(
            self.prepared_source.as_ref(),
            uqff.reads(),
            paths.get_weight_filenames(),
        );
        let core = DecoderCore::new(DecoderCoreArgs {
            config_overrides: self.config.hf_config_overrides.clone(),
            model: LoadedModelView {
                target: &*model,
                cache: model.cache(),
                config: match paged_attn_config {
                    Some(config) => config.cache_model_config(model.model_config()),
                    None => model.model_config(),
                },
                max_seq_len: model.max_seq_len(),
                sliding_window: model.config().sliding_window,
                window_keeps_prompt: model.window_keeps_prompt(),
                block_diffusion: model.is_block_diffusion(),
            },
            tokenizer,
            chat_template,
            generation_config: gen_conf,
            paged_attn_config,
            dtype,
            layer_devices,
            device,
            mapper: pipeline_mapper,
            silent,
            max_kv_tokens,
            // a bidirectional prompt must arrive whole, and a cached prefix's rows never saw what follows it
            prompt_chunk_tokens: if model.bidirectional_prompt() {
                Some(model.max_seq_len())
            } else {
                prompt_chunk_tokens
            },
            no_kv_cache: false,
            no_prefix_cache: !self.inner.supports_prefix_cacher(&config)
                || model.bidirectional_prompt(),
            kind: self.kind.clone(),
            model_id: self.model_id.clone(),
            modalities,
            loaded_only_to_write: uqff.write().is_some() || stream_device.is_some(),
            tracked_modules,
            source_weight_files,
            source_weight_source: weight_source,
            dynamic_lora,
            switch_adapters: None,
            label_decision: self
                .prepared_source
                .as_ref()
                .map_or(decision.map(Arc::new), |source| {
                    source.label_decision.clone()
                })
                .map(|decision| {
                    let mut decision = (*decision).clone();
                    decision.image_placeholder = processor.image_placeholder();
                    decision.audio_placeholder = processor.audio_placeholder();
                    Arc::new(decision)
                }),
            audio_transcriber: self.inner.audio_transcriber(&config),
            output_special_tokens: self.inner.output_special_tokens(&config),
            residual_activations,
            prompt_activation_bytes_per_token: self
                .inner
                .prompt_activation_bytes_per_token(&config)?,
        })?;
        Ok(super::loading::LoadOutcome::Pipeline(Arc::new(Mutex::new(
            DecoderPipeline::new(
                DecoderModel::Multimodal(model),
                core,
                Some(MediaState {
                    processor,
                    prefixer: self.inner.prefixer(&config),
                    video_sampling: self
                        .inner
                        .video_frame_sampling(&config, &preprocessor_config),
                    preprocessor_config: Arc::new(preprocessor_config),
                }),
            ),
        ))))
    }
}

impl Loader for MultimodalLoader {
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let silent = options.silent;
        let _progress_guard = ProgressScopeGuard::new(silent);
        self.validate_dynamic_lora()?;
        let paths = super::loading::hub_model_paths(
            super::loading::HubPathsRequest {
                hf_cache_path: self.hf_cache_path.clone(),
                model_id: &self.model_id,
                tokenizer_json: self.tokenizer_json.as_deref(),
                chat_template: self.chat_template.as_deref(),
                token_source: &token_source,
                revision,
                silent,
                from_uqff: self.config.from_uqff.as_deref(),
            },
            &self.from_uqff,
            |request| super::paths::get_paths(request, self.lora_adapters.as_deref()),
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
            embeddings_on_host,
            moe_expert_cache,
            stream_device,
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
                embeddings_on_host,
                moe_expert_cache,
                stream_device,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clips_cap_is_read_beside_a_preprocessor_config_of_its_own() -> Result<()> {
        let processor = Some((
            Path::new("processor_config.json"),
            r#"{"audio_seq_length": 300}"#,
        ));
        for preprocessor in [None, Some((Path::new("preprocessor_config.json"), "{}"))] {
            let (config, _) = processor_configs(preprocessor, processor)?;
            assert_eq!(config.audio_seq_length, Some(300));
        }
        Ok(())
    }

    #[test]
    fn a_processor_configs_sections_go_before_a_preprocessor_config() -> Result<()> {
        let preprocessor = Some((
            Path::new("preprocessor_config.json"),
            r#"{"norm_mean": [0.5, 0.5, 0.5], "patch_size": 14, "max_pixels": 100, "sampling_rate": 8000}"#,
        ));
        fn processor(json: &str) -> Option<(&Path, &str)> {
            Some((Path::new("processor_config.json"), json))
        }
        let image = r#"{"patch_size": 7,
            "image_processor": {"image_mean": [0.1, 0.1, 0.1], "patch_size": 16, "max_pixels": null}}"#;
        let (config, _) = processor_configs(preprocessor, processor(image))?;
        assert_eq!(config.image_mean, Some([0.1; 3]));
        assert_eq!(config.patch_size, Some(16));
        assert_eq!(config.max_pixels, None);
        assert_eq!(config.sampling_rate, Some(8000));

        for section in ["feature_extractor", "audio_processor"] {
            let audio = format!(r#"{{"patch_size": 7, "{section}": {{"sampling_rate": 16000}}}}"#);
            let (config, _) = processor_configs(preprocessor, processor(&audio))?;
            assert_eq!(config.sampling_rate, Some(16000), "{section}");
            assert_eq!(config.patch_size, Some(14));
            assert_eq!(config.image_mean, Some([0.5; 3]));
        }
        Ok(())
    }
}
