//! NemoChonk with its images: Pixtral's tower and a patch merger in front of the text model.

use std::any::Any;
use std::sync::{Arc, Mutex};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use super::config::{Config, VisionParams};
use crate::amoe::AnyMoeBaseModelMixin;
use crate::kv_cache::EitherCache;
use crate::layers::Activation;
use crate::media_inputs::{image_prompt::ImagePromptArgs, media::place_token_features};
use crate::model::{
    IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel,
};
use crate::paged_attention::{
    AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
    encoder_cache::EncoderCacheManager,
};
use crate::vision::{
    image_text::{ImageTower, encode_images},
    mistral3::{Mistral3ProjectorConfig, Mistral3VisionConfig},
    pixtral::{PixtralImagePrompt, PixtralNames, PixtralResize, PixtralTower, RowTokens},
};

const NAMES: PixtralNames = PixtralNames {
    tower: "vision_encoder",
    projector: None,
};
const ROWS: RowTokens = RowTokens {
    row: "[IMG_BREAK]",
    image: "[IMG_END]",
};
const ENCODER_CACHE_IMAGES: usize = 32;

impl VisionParams {
    pub fn tower(&self) -> Mistral3VisionConfig {
        Mistral3VisionConfig {
            hidden_size: self.hidden_size,
            num_channels: self.num_channels,
            image_size: self.max_image_size,
            patch_size: self.patch_size,
            rope_theta: self.rope_theta,
            rope_parameters: None,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            head_dim: None,
            num_attention_heads: self.num_attention_heads,
            hidden_act: inference_tensor::nn::Activation::Silu,
        }
    }

    pub fn projector(&self, cfg: &Config) -> Mistral3ProjectorConfig {
        Mistral3ProjectorConfig {
            vision_hidden_size: self.hidden_size,
            text_hidden_size: cfg.dim,
            rms_norm_eps: cfg.norm_eps,
            projector_bias: self.adapter_bias,
            projector_hidden_act: Activation::GeluPytorchTanh,
            spatial_merge_size: self.spatial_merge_size,
            patch_size: self.patch_size,
        }
    }

    pub fn image_prompt(&self) -> PixtralImagePrompt {
        PixtralImagePrompt {
            model: super::LABEL,
            image_token: self.image_token_id,
            patch_size: self.patch_size,
            merge_size: self.spatial_merge_size,
            image_size: self.max_image_size,
            whole_merges: true,
            rows: Some(ROWS),
            resize: PixtralResize::OpenCv,
        }
    }
}

impl Config {
    pub fn vision(&self) -> Result<&VisionParams> {
        self.vision_encoder.as_ref().ok_or_else(|| {
            inference_tensor::Error::msg("this NemoChonk config has no `vision_encoder`")
        })
    }
}

pub struct VlModel {
    tower: PixtralTower,
    text: super::Model,
    encoder_cache: Mutex<EncoderCacheManager>,
}

impl VlModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let vision = cfg.vision()?;
        Ok(Self {
            tower: PixtralTower::load(
                NAMES,
                &vision.tower(),
                &vision.projector(cfg),
                &vb,
                &normal_loading_metadata,
            )?,
            text: super::Model::new(cfg, vb, normal_loading_metadata, attention_mechanism)?,
            encoder_cache: Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_IMAGES)),
        })
    }
}

impl IsqModel for VlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self.text.residual_tensors();
        tensors.extend(self.tower.residual_tensors());
        tensors
    }
}

inference_nn::delegate_speculative_target!(VlModel, text: super::Model);
impl crate::model::BlockDiffusionMixin for VlModel {}
impl AnyMoeBaseModelMixin for VlModel {}

impl MultimodalModel for VlModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        NormalModel::layer_stream(&self.text)
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let ImagePromptArgs { images, .. } = *model_specific_args
            .downcast()
            .expect("an image model's arguments are `ImagePromptArgs`");
        let mut embeds = self.text.get_input_embeddings(input_ids)?;
        if let Some(image) = images.first() {
            let features = encode_images(&self.tower, &images, &self.encoder_cache)?;
            embeds =
                place_token_features(&embeds, input_ids, image.token, &features, super::LABEL)?;
        }
        self.text.forward_embeds(input_ids, embeds, ctx)
    }

    fn supports_packed_prefill(&self) -> bool {
        NormalModel::supports_packed_prefill(&self.text)
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn device(&self) -> &Device {
        NormalModel::device(&self.text)
    }

    fn cache(&self) -> &EitherCache {
        NormalModel::cache(&self.text)
    }

    fn max_seq_len(&self) -> usize {
        NormalModel::max_seq_len(&self.text)
    }

    fn config(&self) -> &ModelConfigMetadata {
        NormalModel::config(&self.text)
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        NormalModel::model_config(&self.text)
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(ImagePromptArgs::default())
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
}
