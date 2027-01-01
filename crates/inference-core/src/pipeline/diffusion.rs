use super::diffusion_processor::{DiffusionProcessor, ModelInputs};
use super::loaders::{DiffusionLoad, DiffusionModelPaths, DiffusionModelPathsInner};
use super::{
    AnyMoePipelineMixin, Cache, CacheManagerMixin, DiffusionLoaderType, DiffusionModel,
    DiffusionModelLoader, EitherCache, FluxLoader, ForwardInputsResult, GeneralMetadata,
    HiDreamO1Loader, Ideogram46Loader, IsqPipelineMixin, Loader, MetadataMixin, ModelCategory,
    ModelKind, ModelPaths, PreProcessingMixin, Processor, TokenSource,
};
use crate::device_map::{self, DeviceMapper};
use crate::distributed::{self, WorkerTransferData, use_ring};
use crate::pipeline::LoadOptions;
use crate::pipeline::{ChatTemplate, Modalities, SupportedModality};
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::Sequence;
use crate::utils::varbuilder_utils::DeviceForLoadTensor;
use crate::utils::{
    progress::{ProgressScopeGuard, new_multi_progress},
    varbuilder_utils::from_mmaped_safetensors,
};
use crate::{DeviceMapSetting, Pipeline};
use anyhow::Result;
use futures::future::BoxFuture;
use hf_hub::{Repo, RepoType};
use image::{DynamicImage, RgbImage};
use inference_models_diffusion::{gguf, hidream};
use inference_quant::IsqType;
use inference_quant::log::once_log_info;
use inference_tensor::{DType, Device, Tensor};
use rand_isaac::Isaac64Rng;
use std::any::Any;
use std::sync::Arc;
use std::{env, io};
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tracing::warn;

pub struct DiffusionPipeline {
    model: Box<dyn DiffusionModel + Send + Sync>,
    model_id: String,
    metadata: Arc<GeneralMetadata>,
    dummy_cache: EitherCache,
}

/// A loader for a diffusion (non-quantized) model.
pub struct DiffusionLoader {
    inner: Box<dyn DiffusionModelLoader>,
    model_id: String,
    kind: ModelKind,
}

#[derive(Default)]
/// A builder for a loader for a diffusion (non-quantized) model.
pub struct DiffusionLoaderBuilder {
    model_id: Option<String>,
    kind: ModelKind,
}

impl DiffusionLoaderBuilder {
    pub fn new(model_id: Option<String>) -> Self {
        Self {
            model_id,
            kind: ModelKind::Normal,
        }
    }

    pub fn build(self, loader: DiffusionLoaderType) -> Box<dyn Loader> {
        let loader: Box<dyn DiffusionModelLoader> = match loader {
            DiffusionLoaderType::Flux => Box::new(FluxLoader { offload: false }),
            DiffusionLoaderType::FluxOffloaded => Box::new(FluxLoader { offload: true }),
            DiffusionLoaderType::HiDreamO1 => Box::new(HiDreamO1Loader {
                variant: hidream::Variant::Full,
            }),
            DiffusionLoaderType::HiDreamO1Dev => Box::new(HiDreamO1Loader {
                variant: hidream::Variant::Dev,
            }),
            DiffusionLoaderType::Ideogram46 => Box::new(Ideogram46Loader { int8: false }),
            DiffusionLoaderType::Ideogram46Int8 => Box::new(Ideogram46Loader { int8: true }),
        };
        Box::new(DiffusionLoader {
            inner: loader,
            model_id: self.model_id.unwrap(),
            kind: self.kind,
        })
    }
}

impl Loader for DiffusionLoader {
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        options: LoadOptions<'_>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let silent = options.silent;
        let _progress_guard = ProgressScopeGuard::new(silent);
        let paths: anyhow::Result<Box<dyn ModelPaths>> = {
            let api = crate::pipeline::hf::build_api(&token_source, !silent)?;
            let revision = revision.unwrap_or("main".to_string());
            let api = api.repo(Repo::with_revision(
                self.model_id.clone(),
                RepoType::Model,
                revision.clone(),
            ));
            let model_id = std::path::Path::new(&self.model_id);
            let inner = match self.inner.local_paths(model_id)? {
                Some(inner) => inner,
                None => DiffusionModelPathsInner {
                    filenames: self.inner.get_model_paths(&api, model_id, &revision)?,
                    config_filenames: self.inner.get_config_filenames(&api, model_id, &revision)?,
                    text_encoders: Default::default(),
                },
            };
            Ok(Box::new(DiffusionModelPaths(inner)))
        };
        self.load_model_from_path(paths?.as_ref(), options)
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
        let _progress_guard = ProgressScopeGuard::new(silent);
        let paths = &paths
            .as_any()
            .downcast_ref::<DiffusionModelPaths>()
            .expect("Path downcast failed.")
            .0;

        if matches!(mapper, DeviceMapSetting::Map(_)) {
            anyhow::bail!("Device mapping is not supported for diffusion models.")
        }

        if in_situ_quant.is_some() && !self.inner.supports_isq() {
            anyhow::bail!("ISQ is not supported for this Diffusion model.");
        }

        if paged_attn_config.is_some() {
            warn!("PagedAttention is not supported for Diffusion models, disabling it.");
        }

        if crate::using_flash_attn() {
            once_log_info("FlashAttention is enabled.");
        }

        let configs = paths
            .config_filenames
            .iter()
            .map(std::fs::read_to_string)
            .collect::<io::Result<Vec<_>>>()?;

        #[cfg(feature = "cuda")]
        if let Device::Cuda(dev) = &device {
            unsafe { dev.disable_event_tracking() };
        }
        let use_nccl = inference_quant::distributed::use_nccl();
        let available_devices = if let Ok(payload) = env::var(distributed::IS_DAEMON_FLAG) {
            let payload: WorkerTransferData = serde_json::from_str(&payload)?;
            let WorkerTransferData::Init { worker_rank, .. } = payload;
            vec![inference_tensor::Device::new_cuda(worker_rank + 1)?]
        } else if use_nccl || use_ring() {
            vec![inference_tensor::Device::new_cuda(0)?]
        } else {
            device_map::get_all_similar_devices(device)?
        };
        crate::pipeline::loading::ensure_cuda_kernels(&available_devices)?;
        for dev in &available_devices {
            inference_quant::cublaslt::maybe_init_cublas_lt_wrapper(dev.clone());
        }

        let mapper =
            DeviceMapSetting::dummy().into_mapper(usize::MAX, device, None, &available_devices)?;
        let dtype = mapper.get_min_dtype(dtype)?;

        let model = match self.kind {
            ModelKind::Normal => {
                let (vbs, shapes): (Vec<_>, Vec<_>) = paths
                    .filenames
                    .iter()
                    .zip(
                        self.inner
                            .vb_devices(device, &available_devices, in_situ_quant),
                    )
                    .map(|(group, dev)| {
                        if let [path] = group.as_slice()
                            && path
                                .extension()
                                .is_some_and(|ext| ext == gguf::GGUF_EXTENSION)
                        {
                            return gguf::var_builder(
                                path,
                                self.inner.gguf_native_name(),
                                dtype,
                                &dev,
                            )
                            .map(|(vb, shapes)| (vb, Some(shapes)));
                        }
                        from_mmaped_safetensors(
                            group.clone(),
                            Some(dtype),
                            &dev,
                            vec![None],
                            silent,
                            None,
                            |_| true,
                            Arc::new(|_| DeviceForLoadTensor::Base),
                        )
                        .map(|vb| (vb, None))
                    })
                    .collect::<inference_tensor::Result<Vec<_>>>()?
                    .into_iter()
                    .unzip();

                self.inner.load(DiffusionLoad {
                    configs,
                    vbs,
                    shapes,
                    text_encoders: paths.text_encoders.clone(),
                    metadata: crate::pipeline::NormalLoadingMetadata {
                        paged_kv: None,
                        mapper,
                        loading_isq: in_situ_quant.is_some(),
                        real_device: device.clone(),
                        multi_progress: Arc::new(new_multi_progress()),
                        matformer_slicing_config: None,
                        rope_pairing: None,
                    },
                    in_situ_quant,
                    silent,
                })?
            }
            _ => unreachable!(),
        };

        let max_seq_len = model.max_seq_len();
        Ok(Arc::new(Mutex::new(DiffusionPipeline {
            model,
            model_id: self.model_id.clone(),
            metadata: Arc::new(GeneralMetadata {
                speech_sample_rate: None,
                prompt_chunk_tokens: None,
                max_seq_len,
                llg_factory: None,
                no_prefix_cache: false,
                num_hidden_layers: 1, // read only to size caches
                eos_tok: vec![],
                kind: self.kind.clone(),
                no_kv_cache: true, // NOTE(EricLBuehler): no cache for these.
                activation_dtype: dtype,
                sliding_window: None,
                cache_config: None,
                cache_engine: None,
                model_metadata: None,
                modalities: Modalities {
                    input: vec![SupportedModality::Text],
                    output: vec![SupportedModality::Vision],
                },
                loaded_only_to_write: false,
                label_decision: None,
                token_vector_width: None,
                audio_transcriber: None,
                prompt_activation_bytes_per_token: None,
                residual_activations: false,
                bf16_matmuls: false,
                output_special_tokens: false,
                window_keeps_prompt: false,
            }),
            dummy_cache: EitherCache::Full(Cache::new(0)),
        })))
    }

    fn get_id(&self) -> String {
        self.model_id.to_string()
    }

    fn get_kind(&self) -> ModelKind {
        self.kind.clone()
    }
}

impl PreProcessingMixin for DiffusionPipeline {
    fn get_processor(&self) -> Arc<dyn Processor> {
        Arc::new(DiffusionProcessor)
    }
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
        None
    }
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        None
    }
}

impl IsqPipelineMixin for DiffusionPipeline {
    fn re_isq_model(&mut self, _dtype: IsqType) -> Result<()> {
        anyhow::bail!("Diffusion models do not support ISQ for now.")
    }
}

impl CacheManagerMixin for DiffusionPipeline {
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

impl MetadataMixin for DiffusionPipeline {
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
        None
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        None
    }
}

impl Pipeline for DiffusionPipeline {
    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> inference_tensor::Result<ForwardInputsResult> {
        assert!(!return_raw_logits);

        let ModelInputs { prompts, params } = *inputs.downcast().expect("Downcast failed.");
        let mut images = Vec::new();
        let mut start = 0;
        while start < prompts.len() {
            // unseeded prompts with the same settings share a forward; a seeded one runs alone, so batching
            // never changes its image
            let end = if params[start].seed.is_some() {
                start + 1
            } else {
                start
                    + params[start..]
                        .iter()
                        .take_while(|p| **p == params[start])
                        .count()
            };
            let img = self
                .model
                .forward(prompts[start..end].to_vec(), params[start].clone())?
                .to_dtype(DType::U8)?;
            let (_b, c, h, w) = img.dims4()?;
            for b_img in img.chunk(img.dim(0)?, 0)? {
                let flattened = b_img.squeeze(0)?.permute((1, 2, 0))?.flatten_all()?;
                let flattened = inference_tensor::cpu_fallback::ForwardScope::outside(|| {
                    flattened.to_vec1::<u8>()
                })?;
                if c != 3 {
                    inference_tensor::bail!("Expected 3 channels in image output");
                }
                #[allow(clippy::cast_possible_truncation)]
                images.push(DynamicImage::ImageRgb8(
                    RgbImage::from_raw(w as u32, h as u32, flattened).ok_or(
                        inference_tensor::Error::Msg("RgbImage has invalid capacity.".to_string()),
                    )?,
                ));
            }
            start = end;
        }
        Ok(ForwardInputsResult::Image { images })
    }
    fn sample_causal_gen<'a>(
        &'a self,
        _seqs: &'a mut [&mut Sequence],
        _logits: Vec<Tensor>,
        _prefix_cacher: &'a mut PrefixCacheManagerV2,
        _disable_eos_stop: bool,
        _srng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> BoxFuture<'a, Result<(), inference_tensor::Error>> {
        Box::pin(std::future::ready(Err(inference_tensor::Error::Msg(
            "`sample_causal_gen` is incompatible with `DiffusionPipeline`".to_string(),
        )
        .bt())))
    }
    fn category(&self) -> ModelCategory {
        ModelCategory::Diffusion
    }

    fn validate_image_params(
        &self,
        params: &inference_models_diffusion::DiffusionGenerationParams,
    ) -> std::result::Result<(), String> {
        self.model.validate(params)
    }
}

impl AnyMoePipelineMixin for DiffusionPipeline {}
