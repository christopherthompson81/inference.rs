//! OpenGVLab InternVL 2.5 / 3 / 3.5 (`InternVLChatModel`, `InternVLForConditionalGeneration`):
//! pairs `InternVitModel` (300M LayerNorm / 6B RMSNorm+QK-norm, CLS + learned pos embed, pixel
//! shuffle, `mlp1` projector) with the `InternLm2Model` text backbone.

pub mod config;
pub mod vision;

use std::any::Any;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    internlm::InternLm2Model,
    kv_cache::EitherCache,
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::{InternVitConfig, InternVlConfig};
pub use vision::InternVitModel;

const MODEL: &str = "InternVL";
const ENCODER_CACHE_ENTRIES: usize = 32;

#[derive(Default)]
pub struct InternVlSpecificArgs;

pub struct InternVlModel {
    vision: InternVitModel,
    language_model: InternLm2Model,
    image_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl InternVlModel {
    pub fn new(
        cfg: &InternVlConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let dev = normal_loading_metadata.real_device.clone();
        let vis_vb = vb.clone().without_lora_registry().set_device(dev);
        let vision = InternVitModel::new(
            &cfg.vision_config,
            cfg.llm_config.hidden_size,
            vis_vb.pp("vision_model"),
            vis_vb.pp("mlp1"),
        )?;
        let language_model = InternLm2Model::new(
            &cfg.llm_config,
            vb.pp("language_model"),
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            vision,
            language_model,
            image_token_id: u32::try_from(cfg.image_token_id)
                .map_err(inference_tensor::Error::wrap)?,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
        })
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut embeds = self.language_model.get_input_embeddings(input_ids)?;
        if let Some(pixel_values) = pixel_values {
            let feats = self
                .vision
                .forward(&pixel_values)?
                .to_device(embeds.device())?
                .to_dtype(embeds.dtype())?;
            embeds = place_token_features(&embeds, input_ids, self.image_token_id, &feats, MODEL)?;
        }
        self.language_model.forward_embeds(embeds, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for InternVlModel {}
impl crate::model::BlockDiffusionMixin for InternVlModel {}

impl MultimodalModel for InternVlModel {
    fn supports_packed_prefill(&self) -> bool {
        false
    }

    fn supports_mixed_media_batches(&self) -> bool {
        false
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        _model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        self.forward(input_ids, pixel_values, ctx)
    }

    fn cache(&self) -> &EitherCache {
        NormalModel::cache(&self.language_model)
    }

    fn device(&self) -> &Device {
        NormalModel::device(&self.language_model)
    }

    fn max_seq_len(&self) -> usize {
        NormalModel::max_seq_len(&self.language_model)
    }

    fn config(&self) -> &ModelConfigMetadata {
        NormalModel::config(&self.language_model)
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(InternVlSpecificArgs)
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }

    fn encoder_cache_counters(&self) -> Option<(Arc<AtomicUsize>, Arc<AtomicUsize>)> {
        Some(
            self.encoder_cache
                .lock()
                .expect("encoder cache poisoned")
                .counters(),
        )
    }
}

impl IsqModel for InternVlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tensors = self.language_model.residual_tensors();
        uvb.pp("vision_model")
            .extend(self.vision.residual_tensors());
        tensors.extend(uvb.to_safetensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for InternVlModel {}
