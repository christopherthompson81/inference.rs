//! HunyuanVL / HunyuanOCR (`HunYuanVLForConditionalGeneration`):
//! native-resolution ViT + conv patch merger (`image_newline`, `image_begin`, `image_end`)
//! in front of the HunYuan dense decoder with q/k norm and XD-RoPE NTK alpha scaling.

pub mod config;
pub mod vision;

use std::any::Any;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    hunyuan_v1_dense,
    kv_cache::EitherCache,
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::{HunYuanVLConfig, HunYuanVLVisionConfig};
use vision::HunYuanVLVisionModel;

const MODEL: &str = "HunyuanVL";
const ENCODER_CACHE_ENTRIES: usize = 32;

#[derive(Default)]
pub struct HunYuanVLSpecificArgs;

pub struct HunYuanVLModel {
    vision: HunYuanVLVisionModel,
    text: hunyuan_v1_dense::Model,
    image_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl HunYuanVLModel {
    pub fn new(
        cfg: &HunYuanVLConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let dev = normal_loading_metadata.real_device.clone();
        let vision_vb = vb.clone().without_lora_registry().set_device(dev);
        let vision = HunYuanVLVisionModel::new(
            &cfg.vision_config,
            cfg.out_hidden_size(),
            vision_vb.pp("vision_tower"),
        )?;
        let text = hunyuan_v1_dense::Model::new(
            &cfg.text_config.decoder_spec()?,
            vb.pp("language_model"),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            vision,
            text,
            image_token_id: cfg.image_token_id,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
        })
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut embeds = self.text.get_input_embeddings(input_ids)?;
        let device = embeds.device().clone();
        if let Some(pixel_values) = pixel_values {
            let feats = self
                .vision
                .forward(&pixel_values)?
                .to_device(&device)?
                .to_dtype(embeds.dtype())?;
            embeds = place_token_features(&embeds, input_ids, self.image_token_id, &feats, MODEL)?;
        }
        self.text.forward_embeds(input_ids, embeds, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for HunYuanVLModel {}

impl crate::model::BlockDiffusionMixin for HunYuanVLModel {}

impl MultimodalModel for HunYuanVLModel {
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
        NormalModel::cache(&self.text)
    }

    fn device(&self) -> &Device {
        NormalModel::device(&self.text)
    }

    fn max_seq_len(&self) -> usize {
        NormalModel::max_seq_len(&self.text)
    }

    fn config(&self) -> &ModelConfigMetadata {
        NormalModel::config(&self.text)
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(HunYuanVLSpecificArgs)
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

impl IsqModel for HunYuanVLModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tensors = self
            .text
            .residual_tensors_m(uvb.pp("language_model").pp("model"));
        let vis_uvb = UnVarBuilder::new();
        vis_uvb
            .pp("vision_tower")
            .extend(self.vision.residual_tensors());
        tensors.extend(vis_uvb.to_safetensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for HunYuanVLModel {}
