//! Janus Pro (`JanusForConditionalGeneration`): understanding-only VLM combining a
//! SigLIP vision encoder and 2-layer GELU aligner MLP over a Llama text decoder.
//! Generation-side VQ-VAE, embeddings, and head are skipped.

use std::any::Any;
use std::sync::Arc;

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Module, Result, Tensor, nn::Linear};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    decoder::{CausalLm, DecoderSpec},
    kv_cache::EitherCache,
    layers::{Activation, linear},
    llama,
    model::{
        BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
        NormalModel,
    },
    paged_attention::{AttentionImplementation, ModelConfigLike, ModelConfigMetadata},
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
    vision::siglip::{SiglipVisionConfig, SiglipVisionTransformer},
};

serde_default_fn!(u32, default_image_token_id, 100_015);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct JanusProConfig {
    pub language_config: llama::Config,
    pub vision_config: SiglipVisionConfig,
    #[serde(default)]
    pub aligner_hidden_size: Option<usize>,
    #[serde(default = "default_image_token_id")]
    pub image_token_index: u32,
}

impl JanusProConfig {
    pub fn decoder_spec(&self) -> DecoderSpec {
        self.language_config.decoder_spec()
    }
}

struct MlpAligner {
    fc1: Linear,
    fc2: Linear,
}

impl MlpAligner {
    fn new(in_dim: usize, mid_dim: usize, out_dim: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let layers = vb.pp("layers");
        Ok(Self {
            fc1: linear(in_dim, mid_dim, layers.pp(0))?,
            fc2: linear(mid_dim, out_dim, layers.pp(2))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = Activation::Gelu.forward(&self.fc1.forward(xs)?)?;
        self.fc2.forward(&h)
    }
}

pub struct JanusProModel {
    vision_tower: SiglipVisionTransformer,
    aligner: MlpAligner,
    text: CausalLm,
    image_token_index: u32,
    device: Device,
}

impl JanusProModel {
    pub fn new(
        cfg: &JanusProConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let device = normal_loading_metadata.real_device.clone();
        let vision_tower = SiglipVisionTransformer::new(
            &cfg.vision_config,
            vb.pp("vision_model").pp("vision_tower"),
        )?;
        let mid_dim = cfg
            .aligner_hidden_size
            .unwrap_or(cfg.language_config.hidden_size);
        let aligner = MlpAligner::new(
            cfg.vision_config.hidden_size,
            mid_dim,
            cfg.language_config.hidden_size,
            vb.pp("aligner"),
        )?;
        let spec = cfg.decoder_spec();
        let text = CausalLm::new(
            &spec,
            vb.pp("language_model"),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            vision_tower,
            aligner,
            text,
            image_token_index: cfg.image_token_index,
            device,
        })
    }

    fn splice_image_features(
        &self,
        input_ids: &Tensor,
        text_embeds: Tensor,
        image_features: &Tensor,
    ) -> Result<Tensor> {
        let (bs, seq_len, hidden) = text_embeds.dims3()?;
        let ids = input_ids.to_dtype(DType::U32)?.to_vec2::<u32>()?;
        let flat_feats = image_features
            .to_dtype(text_embeds.dtype())?
            .reshape(((), hidden))?;
        let n_feats = flat_feats.dim(0)?;
        let flat_embeds = text_embeds.reshape((bs * seq_len, hidden))?;
        let mut feat_idx = 0usize;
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
        Tensor::cat(&rows, 0)?.reshape((bs, seq_len, hidden))
    }

    pub fn encode_images(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let feats = self.vision_tower.forward(
            pixel_values,
            &crate::attention::AttentionMask::None,
            None,
        )?;
        self.aligner.forward(&feats)
    }
}

impl IsqModel for JanusProModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.text.residual_tensors()
    }
}

impl AnyMoeBaseModelMixin for JanusProModel {}

impl SpeculativeTargetMixin for JanusProModel {}

impl BlockDiffusionMixin for JanusProModel {}

impl MultimodalModel for JanusProModel {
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

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.text.model_config()
    }
}
