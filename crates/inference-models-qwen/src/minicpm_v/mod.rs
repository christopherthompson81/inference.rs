//! MiniCPM-V 4.6 and 4.7 and MiniCPM-OCR 1.0: a SigLIP tower over an image and its slices in front of Qwen3.5.

pub mod config;
pub mod inputs_processor;
pub mod vision;

use std::{
    any::Any,
    sync::{Arc, Mutex},
};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    kv_cache::EitherCache,
    media_inputs::{image_prompt::ImagePromptArgs, media::place_token_features},
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
        encoder_cache::EncoderCacheManager,
    },
    qwen3_5::Qwen3_5TextModel,
    vision::{
        image_text::{ImageTower, encode_images},
        mrope::text_decode_position_ids_from_context,
    },
};

pub use config::MiniCpmVConfig;
pub use vision::MiniCpmVTower;

pub const MODEL: &str = "MiniCPM-V";
const ENCODER_CACHE_IMAGES: usize = 32;

pub struct MiniCpmVModel {
    tower: MiniCpmVTower,
    text: Qwen3_5TextModel,
    encoder_cache: Mutex<EncoderCacheManager>,
}

impl MiniCpmVModel {
    pub fn new(
        cfg: &MiniCpmVConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let tower_vb = vb
            .pp("model")
            .without_lora_registry()
            .set_device(normal_loading_metadata.real_device.clone());
        let tower = MiniCpmVTower::new(cfg, &tower_vb)?;
        let mut text = cfg.text_config.clone();
        if cfg.quantization_config.is_some() {
            text.quantization_config = cfg.quantization_config.clone();
        }
        let text = Qwen3_5TextModel::new(
            &text,
            vb,
            cfg.tie_word_embeddings,
            cfg.mtp,
            cfg.mtp_checkpoint.as_deref().map(std::path::Path::new),
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            tower,
            text,
            encoder_cache: Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_IMAGES)),
        })
    }
}

inference_nn::delegate_speculative_target!(MiniCpmVModel, text: Qwen3_5TextModel);

impl AnyMoeBaseModelMixin for MiniCpmVModel {}
impl crate::model::BlockDiffusionMixin for MiniCpmVModel {}

impl IsqModel for MiniCpmVModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self.text.residual_tensors();
        tensors.extend(self.tower.residual_tensors());
        tensors
    }
}

impl MultimodalModel for MiniCpmVModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        crate::model::NormalModel::layer_stream(&self.text)
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let ImagePromptArgs {
            mut images,
            positions,
            ..
        } = *model_specific_args
            .downcast()
            .expect("an image model's arguments are `ImagePromptArgs`");
        let mut embeds = self.text.embed_tokens(input_ids)?;
        images.sort_by_key(|image| image.token);
        for images in images.chunk_by(|a, b| a.token == b.token) {
            let features = encode_images(&self.tower, images, &self.encoder_cache)?;
            embeds = place_token_features(&embeds, input_ids, images[0].token, &features, MODEL)?;
        }
        let positions = match positions {
            Some(prompt) => Some(prompt.for_input(input_ids)?),
            None => text_decode_position_ids_from_context(input_ids, ctx)?,
        };
        self.text.forward_prompt(input_ids, embeds, positions, ctx)
    }

    fn supports_packed_prefill(&self) -> bool {
        self.text.supports_packed_prefill()
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn supports_decode_graphs(&self) -> bool {
        self.text.supports_decode_graphs()
    }

    fn device(&self) -> &Device {
        self.text.device()
    }

    fn cache(&self) -> &EitherCache {
        self.text.cache()
    }

    fn max_seq_len(&self) -> usize {
        self.text.max_seq_len()
    }

    fn config(&self) -> &ModelConfigMetadata {
        NormalModel::config(&self.text)
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.text.model_config()
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(ImagePromptArgs::default())
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
}
