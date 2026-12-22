//! LightOnOCR (`LightOnOCRForConditionalGeneration`): Pixtral vision encoder and
//! Mistral3-style patch-merger projector over a Qwen3 text decoder.

use std::any::Any;
use std::sync::Arc;

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    decoder::{CausalLm, DecoderSpec},
    kv_cache::EitherCache,
    layers::Activation,
    model::{
        BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
        NormalModel,
    },
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    qwen3, serde_default_fn,
    speculative::SpeculativeTargetMixin,
    vision::mistral3::{
        Mistral3Projector, Mistral3ProjectorConfig, Mistral3VisionConfig, Mistral3VisionModel,
    },
};

serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(Activation, default_projector_act, Activation::Gelu);
serde_default_fn!(bool, default_false, false);
serde_default_fn!(u32, default_image_token_id, 151_655);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct LightOnOcrConfig {
    pub text_config: qwen3::Config,
    pub vision_config: Mistral3VisionConfig,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_projector_act")]
    pub projector_hidden_act: Activation,
    #[serde(default = "default_false")]
    pub multimodal_projector_bias: bool,
    #[serde(default = "default_image_token_id")]
    pub image_token_index: u32,
}

impl LightOnOcrConfig {
    pub fn decoder_spec(&self) -> DecoderSpec {
        self.text_config.decoder_spec()
    }
}

pub struct LightOnOcrModel {
    vision_encoder: Mistral3VisionModel,
    vision_projection: Mistral3Projector,
    text: CausalLm,
    image_token_index: u32,
    device: Device,
    patch_size: usize,
}

impl LightOnOcrModel {
    pub fn new(
        cfg: &LightOnOcrConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let device = normal_loading_metadata.real_device.clone();
        let vision_encoder = Mistral3VisionModel::new(
            &cfg.vision_config,
            vb.pp("model").pp("vision_encoder"),
            &normal_loading_metadata,
        )?;
        let proj_cfg = Mistral3ProjectorConfig {
            vision_hidden_size: cfg.vision_config.hidden_size,
            text_hidden_size: cfg.text_config.hidden_size,
            rms_norm_eps: cfg.text_config.rms_norm_eps,
            projector_bias: cfg.multimodal_projector_bias,
            projector_hidden_act: cfg.projector_hidden_act,
            spatial_merge_size: cfg.spatial_merge_size,
            patch_size: cfg.vision_config.patch_size,
        };
        let vision_projection =
            Mistral3Projector::new(&proj_cfg, vb.pp("model").pp("vision_projection"))?;
        let spec = cfg.decoder_spec();
        let text = CausalLm::new(
            &spec,
            vb.pp("language_model"),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            vision_encoder,
            vision_projection,
            text,
            image_token_index: cfg.image_token_index,
            device,
            patch_size: cfg.vision_config.patch_size,
        })
    }

    pub fn config(&self) -> &ModelConfigMetadata {
        self.text.config()
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn cache(&self) -> &EitherCache {
        self.text.cache()
    }

    pub fn max_seq_len(&self) -> usize {
        self.text.max_seq_len()
    }

    fn splice_image_features(
        &self,
        input_ids: &Tensor,
        mut text_embeds: Tensor,
        image_features: &Tensor,
    ) -> Result<Tensor> {
        let (bs, seq_len, hidden) = text_embeds.dims3()?;
        let ids = input_ids.to_dtype(DType::U32)?.to_vec2::<u32>()?;
        let flat_feats = image_features
            .to_dtype(text_embeds.dtype())?
            .reshape(((), hidden))?;
        let n_feats = flat_feats.dim(0)?;
        let mut feat_idx = 0usize;
        let mut flat_embeds = text_embeds.reshape((bs * seq_len, hidden))?;
        let mut rows = Vec::with_capacity(bs * seq_len);
        for (b, row) in ids.iter().enumerate() {
            for (t, &tok) in row.iter().enumerate() {
                let pos = b * seq_len + t;
                if tok == self.image_token_index && feat_idx < n_feats {
                    rows.push(flat_feats.narrow(0, feat_idx, 1)?);
                    feat_idx += 1;
                } else {
                    rows.push(flat_embeds.narrow(0, pos, 1)?);
                }
            }
        }
        flat_embeds = Tensor::cat(&rows, 0)?;
        text_embeds = flat_embeds.reshape((bs, seq_len, hidden))?;
        Ok(text_embeds)
    }

    pub fn encode_images(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let (_n, _c, h, w) = pixel_values.dims4()?;
        let n = pixel_values.dim(0)?;
        #[allow(clippy::cast_possible_truncation)]
        let sizes = vec![(h as u32, w as u32); n];
        let _ = self.patch_size;
        let feats = self.vision_encoder.forward(pixel_values, sizes.clone())?;
        self.vision_projection.forward(&feats, sizes)
    }
}

impl IsqModel for LightOnOcrModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.text.residual_tensors()
    }
}

impl AnyMoeBaseModelMixin for LightOnOcrModel {}

impl SpeculativeTargetMixin for LightOnOcrModel {}

impl BlockDiffusionMixin for LightOnOcrModel {}

impl MultimodalModel for LightOnOcrModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        _model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut embeds = self.text.embed(input_ids)?;
        if let Some(pv) = pixel_values {
            let image_features = self.encode_images(&pv)?;
            embeds = self.splice_image_features(input_ids, embeds, &image_features)?;
        }
        self.text.forward_embeds(input_ids, embeds, ctx)
    }

    fn device(&self) -> &Device {
        &self.device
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

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(())
    }

    fn model_config(&self) -> Arc<dyn crate::paged_attention::ModelConfigLike + Send + Sync> {
        self.text.model_config()
    }
}
