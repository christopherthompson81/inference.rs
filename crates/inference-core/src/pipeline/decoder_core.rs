//! The state the text and multimodal pipelines share, and the construction both loaders end with.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;

use anyhow::Result;
use inference_nn::speculative::SpeculativeTargetMixin;
use inference_tensor::{DType, Device};
use tokenizers::Tokenizer;

use super::chat_template::{GenerationConfig, calculate_eos_tokens};
#[cfg(feature = "cuda")]
use super::cuda_graph::CudaDecodeGraphState;
use super::llg::build_llg_factory;
use super::{ChatTemplate, EitherCache, GeneralMetadata, Modalities, ModelKind};
use crate::device_map::DeviceMapper;
use crate::paged_attention::{CacheEngine, ModelConfigLike, calculate_cache_config};
use crate::{DynamicLoraRuntime, PagedAttentionConfig};

pub(crate) struct DecoderCore {
    pub tokenizer: Arc<Tokenizer>,
    pub chat_template: Arc<ChatTemplate>,
    pub model_id: String,
    pub config_overrides: Option<super::HfConfigOverrides>,
    pub metadata: Arc<GeneralMetadata>,
    pub mapper: Box<dyn DeviceMapper + Send + Sync>,
    #[cfg(feature = "cuda")]
    pub cuda_decode_graph: StdMutex<CudaDecodeGraphState>,
    #[cfg(feature = "vulkan")]
    pub vulkan_replay: StdMutex<super::vulkan_replay::VulkanDecodeReplay>,
    #[cfg(feature = "cuda")]
    pub cuda_sparse_rejection: StdMutex<Option<crate::speculative::CudaSparseRejectionWorkspace>>,
    pub speculative_autotuner: StdMutex<crate::speculative::autotuner::SpeculativeAutotuner>,
    /// The attached MTP config's greedy tolerance, in nats.
    pub speculative_greedy_tolerance: f32,
    pub generation_defaults: Option<crate::ModelGenerationDefaults>,
    pub tracked_modules: Vec<inference_quant::TrackedModule>,
    pub source_weight_files: Vec<PathBuf>,
    pub source_weight_source: Option<Arc<dyn inference_quant::QuantizedWeightSource>>,
    pub dynamic_lora: Option<Arc<DynamicLoraRuntime>>,
    pub switch_adapters: Option<Arc<crate::adapter::SwitchAdapters>>,
}

impl DecoderCore {
    /// Makes the locks usable again after a step that panicked holding one.
    pub fn clear_poison(&self) {
        #[cfg(feature = "cuda")]
        {
            self.cuda_decode_graph.clear_poison();
            self.cuda_sparse_rejection.clear_poison();
        }
        #[cfg(feature = "vulkan")]
        self.vulkan_replay.clear_poison();
        self.speculative_autotuner.clear_poison();
    }
}

/// What the constructor reads from a loaded model.
pub(crate) struct LoadedModelView<'a> {
    pub target: &'a dyn SpeculativeTargetMixin,
    pub cache: &'a EitherCache,
    pub config: Arc<dyn ModelConfigLike + Send + Sync>,
    pub max_seq_len: usize,
    pub sliding_window: Option<usize>,
    pub window_keeps_prompt: bool,
    pub block_diffusion: bool,
}

pub(crate) struct DecoderCoreArgs<'a> {
    // the load's config overrides (a looped model's pass count, say), which change what a derived vector reads
    pub config_overrides: Option<super::HfConfigOverrides>,
    pub model: LoadedModelView<'a>,
    pub tokenizer: Tokenizer,
    pub chat_template: ChatTemplate,
    pub generation_config: Option<GenerationConfig>,
    pub paged_attn_config: Option<PagedAttentionConfig>,
    pub dtype: DType,
    pub device: Device,
    pub mapper: Box<dyn DeviceMapper + Send + Sync>,
    /// The mapped layers' devices from the load session; None for the non-mapped device.
    pub layer_devices: Vec<Option<Device>>,
    pub silent: bool,
    pub max_kv_tokens: Option<usize>,
    pub prompt_chunk_tokens: Option<usize>,
    pub no_kv_cache: bool,
    pub no_prefix_cache: bool,
    pub kind: ModelKind,
    pub model_id: String,
    pub modalities: Modalities,
    pub loaded_only_to_write: bool,
    pub tracked_modules: Vec<inference_quant::TrackedModule>,
    pub source_weight_files: Vec<PathBuf>,
    pub source_weight_source: Option<Arc<dyn inference_quant::QuantizedWeightSource>>,
    pub dynamic_lora: Option<Arc<DynamicLoraRuntime>>,
    pub switch_adapters: Option<Arc<crate::adapter::SwitchAdapters>>,
    pub label_decision: Option<Arc<crate::decision::LabelDecision>>,
    pub audio_transcriber: Option<inference_nn::loaders::AudioTranscriber>,
    pub output_special_tokens: bool,
    pub prompt_activation_bytes_per_token: Option<usize>,
    pub residual_activations: bool,
}

impl DecoderCore {
    /// Reserves recurrent state, sizes and allocates the paged KV cache, and gathers the pipeline metadata.
    pub(crate) fn new(args: DecoderCoreArgs<'_>) -> Result<Self> {
        // parallel loading leaves stream-ordered frees pending; drain so KV sizing sees the real free VRAM
        #[cfg(feature = "cuda")]
        super::synchronize_cuda_contexts(&args.device, args.mapper.as_ref())?;

        // layers past the mapped stack (e.g. an MTP head) live on the non-mapped device
        let mut layer_devices = args.layer_devices;
        layer_devices.resize(
            layer_devices.len().max(args.model.config.num_layers()),
            Some(args.device.clone()),
        );

        super::RecurrentReservation {
            target: args.model.target,
            cache: args.model.cache,
            paged_attn_config: args.paged_attn_config,
            dtype: args.dtype,
            model_config: args.model.config.as_ref(),
            device: &args.device,
            prompt_activation_bytes_per_token: args.prompt_activation_bytes_per_token,
            prompt_chunk_tokens: args.prompt_chunk_tokens,
        }
        .reserve(args.mapper.as_ref())?;

        // with no paged KV a chunked prompt buys nothing, and each chunk costs a pass over every layer's state
        let prompt_chunk_tokens = args.prompt_chunk_tokens.or_else(|| {
            (args.model.config.total_kv_cache_elements_per_token() == 0)
                .then_some(crate::scheduler::DEFAULT_MAX_NUM_BATCHED_TOKENS)
        });
        let (cache_config, cache_engine) = if let Some(paged_attn_config) = args.paged_attn_config {
            let mut reservations = paged_attn_config
                .memory_reservations()
                .map_err(inference_tensor::Error::msg)?;
            reservations.primary_device_bytes = reservations.primary_device_bytes.saturating_add(
                super::fitted_drafter_window_extra_bytes(args.model.cache, paged_attn_config),
            );
            // the draft head speculative decoding makes after the load must still find room on the device
            reservations.late_weight_bytes = paged_attn_config
                .draft_head_isq
                .and_then(|isq| args.model.target.mtp_draft_head_bytes(isq))
                .unwrap_or(0);
            let cache_config = calculate_cache_config(
                paged_attn_config.mem_gpu,
                reservations,
                paged_attn_config.block_size,
                args.dtype,
                paged_attn_config.cache_type,
                &paged_attn_config.cache_layers,
                args.model.config.as_ref(),
                &args.device,
                &layer_devices,
                args.silent,
                None,
                args.max_kv_tokens,
                paged_attn_config.kv_on_host,
            )?;
            let cache_engine = CacheEngine::new(
                args.model.config.as_ref(),
                &cache_config,
                args.dtype,
                &args.device,
                layer_devices,
                paged_attn_config.kv_on_host,
            )?;
            (Some(cache_config), Some(cache_engine))
        } else {
            (None, None)
        };

        let mut generation_defaults = args
            .generation_config
            .as_ref()
            .and_then(GenerationConfig::generation_defaults);
        // a block-diffusion checkpoint's max_new_tokens is one canvas, not a session cap
        if args.model.block_diffusion
            && let Some(defaults) = generation_defaults.as_mut()
        {
            defaults.max_new_tokens = None;
            defaults.max_length = None;
        }
        let eos_tok = calculate_eos_tokens(
            &args.chat_template,
            args.generation_config.as_ref(),
            &args.tokenizer,
        )?;

        Ok(Self {
            metadata: Arc::new(GeneralMetadata {
                speech_sample_rate: None,
                max_seq_len: args.model.max_seq_len,
                llg_factory: Some(build_llg_factory(args.tokenizer.clone(), &eos_tok)?),
                no_kv_cache: args.no_kv_cache,
                no_prefix_cache: args.no_prefix_cache,
                num_hidden_layers: super::cache_layer_count(args.model.cache),
                eos_tok,
                kind: args.kind,
                activation_dtype: args.dtype,
                sliding_window: args.model.sliding_window,
                window_keeps_prompt: args.model.window_keeps_prompt,
                cache_config,
                cache_engine,
                model_metadata: Some(args.model.config),
                modalities: args.modalities,
                loaded_only_to_write: args.loaded_only_to_write,
                label_decision: args.label_decision,
                token_vector_width: None,
                audio_transcriber: args.audio_transcriber,
                prompt_activation_bytes_per_token: args.prompt_activation_bytes_per_token,
                bf16_matmuls: false,
                residual_activations: args.residual_activations,
                output_special_tokens: args.output_special_tokens,
                prompt_chunk_tokens,
            }),
            tokenizer: args.tokenizer.into(),
            chat_template: Arc::new(args.chat_template),
            model_id: args.model_id,
            config_overrides: args.config_overrides,
            mapper: args.mapper,
            #[cfg(feature = "cuda")]
            cuda_decode_graph: StdMutex::new(CudaDecodeGraphState::default()),
            #[cfg(feature = "vulkan")]
            vulkan_replay: StdMutex::default(),
            #[cfg(feature = "cuda")]
            cuda_sparse_rejection: StdMutex::new(None),
            speculative_autotuner: StdMutex::default(),
            speculative_greedy_tolerance: 0.0,
            generation_defaults,
            tracked_modules: args.tracked_modules,
            source_weight_files: args.source_weight_files,
            source_weight_source: args.source_weight_source,
            dynamic_lora: args.dynamic_lora,
            switch_adapters: args.switch_adapters,
        })
    }
}
