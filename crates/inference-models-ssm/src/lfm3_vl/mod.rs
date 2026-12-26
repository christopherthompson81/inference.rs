//! LFM3-VL (`Lfm3VlForConditionalGeneration`): a hybrid vision tower in front of LFM3, for images and video.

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
    layers::Activation,
    lfm2,
    media_inputs::{image_prompt::ImagePromptArgs, media::place_token_features},
    model::{
        BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
        NormalModel,
    },
    paged_attention::{
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
        encoder_cache::EncoderCacheManager,
    },
    speculative::SpeculativeTargetMixin,
    utils::unvarbuilder::UnVarBuilder,
    vision::image_text::{ImageTower, encode_images},
};

use vision::VisionTower;

pub(crate) const MODEL: &str = "LFM3-VL";
/// Where a checkpoint keeps the text model.
pub(crate) const TEXT: &str = "model.language_model";
const ENCODER_CACHE_IMAGES: usize = 32;

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct VisionRope {
    pub rope_theta: f64,
    pub rope_type: String,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub layer_types: Vec<String>,
    pub conv_kernel_size: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub norm_eps: f64,
    pub rope_parameters: VisionRope,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size.pow(2)
    }

    fn weight_elems(&self) -> usize {
        let (h, ff, head_dim) = (self.hidden_size, self.intermediate_size, self.head_dim());
        let attention = 2 * h * (h + self.num_key_value_heads * head_dim) + 2 * head_dim;
        let conv = 4 * h * h + h * self.conv_kernel_size.pow(2);
        let layers = self.layer_types.iter().map(|kind| match kind.as_str() {
            vision::CONV => conv,
            _ => attention,
        });
        let shared = 3 * h * ff + 2 * h;
        self.patch_dim() * h + h + layers.map(|operator| operator + shared).sum::<usize>()
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Config {
    pub text_config: lfm2::Config,
    pub vision_config: VisionConfig,
    pub image_token_id: u32,
    pub video_token_id: u32,
    /// The pixels an image keeps where the processor config, which a GGUF pair has not, says nothing.
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    pub downsample_factor: usize,
    pub projector_bias: bool,
    pub projector_hidden_act: Activation,
    pub projector_hidden_size: usize,
    pub projector_layer_norm_eps: f64,
}

impl Config {
    /// The weights of the tower and the projector.
    pub fn tower_elems(&self) -> usize {
        let vision = &self.vision_config;
        let (merged, hidden) = (
            vision.hidden_size * self.downsample_factor.pow(2),
            self.projector_hidden_size,
        );
        let bias = usize::from(self.projector_bias);
        let out = self.text_config.hidden_size;
        let projector = 2 * vision.hidden_size + (merged + bias) * hidden + (hidden + bias) * out;
        vision.weight_elems() + projector
    }
}

pub struct Lfm3VlModel {
    tower: VisionTower,
    text: lfm2::Model,
    encoder_cache: Mutex<EncoderCacheManager>,
}

impl Lfm3VlModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let vb_tower = vb.clone().without_lora_registry();
        let vb_tower = vb_tower.set_device(normal_loading_metadata.real_device.clone());
        Ok(Self {
            tower: VisionTower::new(cfg, &vb_tower)?,
            text: lfm2::Model::new_inner(
                &cfg.text_config,
                vb.pp(TEXT),
                vb.pp("lm_head"),
                is_gptx,
                normal_loading_metadata,
                attention_mechanism,
            )?,
            encoder_cache: Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_IMAGES)),
        })
    }
}

impl IsqModel for Lfm3VlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self.tower.residual_tensors();
        tensors.extend(self.text.residual_tensors_m(UnVarBuilder::new().pp(TEXT)));
        tensors
    }
}

impl AnyMoeBaseModelMixin for Lfm3VlModel {}
impl SpeculativeTargetMixin for Lfm3VlModel {}
impl BlockDiffusionMixin for Lfm3VlModel {}

impl MultimodalModel for Lfm3VlModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        self.text.layer_stream()
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let ImagePromptArgs { mut images, .. } = *model_specific_args
            .downcast()
            .expect("an image model's arguments are `ImagePromptArgs`");
        let mut embeds = self.text.embed(input_ids)?;
        images.sort_by_key(|image| image.token);
        for images in images.chunk_by(|a, b| a.token == b.token) {
            let features = encode_images(&self.tower, images, &self.encoder_cache)?;
            embeds = place_token_features(&embeds, input_ids, images[0].token, &features, MODEL)?;
        }
        self.text.forward_embeds(input_ids, embeds, ctx)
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
        self.text.config()
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.text.model_config()
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(ImagePromptArgs::default())
    }

    fn supports_packed_prefill(&self) -> bool {
        self.text.supports_packed_prefill()
    }

    fn bidirectional_prompt(&self) -> bool {
        NormalModel::bidirectional_prompt(&self.text)
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
}
