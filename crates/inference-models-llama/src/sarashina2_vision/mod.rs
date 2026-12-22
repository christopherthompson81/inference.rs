//! Sarashina2-Vision (`Sarashina2VisionForCausalLM`): Qwen2-VL vision tower and merger
//! paired with a Llama text decoder under the `llm.` prefix.

use std::any::Any;
use std::sync::Arc;

use inference_quant::ShardedVarBuilder;
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    decoder::{CausalLm, DecoderSpec},
    kv_cache::EitherCache,
    layers::Activation,
    llama,
    model::{
        BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
        NormalModel,
    },
    paged_attention::{AttentionImplementation, ModelConfigLike, ModelConfigMetadata},
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
    vision::qwen_vl::{
        MlpKind, NormKind, PatchEmbed, PatchMerger, TowerShape, VisionBlock, VisionRotaryEmbedding,
        block_diagonal_mask, item_cu_seqlens,
    },
};

serde_default_fn!(usize, default_in_channels, 3);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_temporal_patch_size, 2);
serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(f64, default_mlp_ratio, 4.0);
serde_default_fn!(Activation, default_hidden_act, Activation::QuickGelu);
serde_default_fn!(u32, default_image_token_id, 151_655);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct SarashinaVisionConfig {
    pub depth: usize,
    pub embed_dim: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Sarashina2VisionConfig {
    pub text_config: llama::Config,
    pub vision_config: SarashinaVisionConfig,
    #[serde(default = "default_image_token_id")]
    pub image_token_index: u32,
}

impl Sarashina2VisionConfig {
    pub fn decoder_spec(&self) -> DecoderSpec {
        self.text_config.decoder_spec()
    }
}

struct SarashinaVisionTower {
    blocks: Vec<VisionBlock>,
    patch_merger: PatchMerger,
    patch_embed: PatchEmbed,
    rotary_pos_emb: VisionRotaryEmbedding,
}

impl SarashinaVisionTower {
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn new(
        cfg: &SarashinaVisionConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let shape = TowerShape {
            in_channels: cfg.in_channels,
            hidden_size: cfg.embed_dim,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_heads,
            patch_size: cfg.patch_size,
            temporal_patch_size: cfg.temporal_patch_size,
            spatial_merge_size: cfg.spatial_merge_size,
        };
        let mlp = MlpKind::Plain {
            hidden_dim: (cfg.embed_dim as f64 * cfg.mlp_ratio) as usize,
            act: cfg.hidden_act,
        };
        let blocks = (0..cfg.depth)
            .map(|i| {
                VisionBlock::new(
                    NormKind::Layer,
                    shape,
                    mlp,
                    vb.pp(format!("blocks.{i}")),
                    comm,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            blocks,
            patch_merger: PatchMerger::new(
                NormKind::Layer,
                cfg.hidden_size,
                cfg.embed_dim,
                cfg.spatial_merge_size,
                vb.pp("merger"),
            )?,
            patch_embed: PatchEmbed::new(shape, vb.pp("patch_embed"))?,
            rotary_pos_emb: VisionRotaryEmbedding::new(shape, vb.device())?,
        })
    }

    fn forward(&self, xs: &Tensor, grid_thw: &Tensor) -> Result<Tensor> {
        let mut xs = self
            .patch_embed
            .forward(&xs.to_dtype(self.patch_merger.dtype())?)?;
        let angles = self.rotary_pos_emb.angles(grid_thw, xs.device())?;
        let rotary_pos_emb = Tensor::cat(&[&angles; 2], D::Minus1)?.to_dtype(xs.dtype())?;
        let attention_mask = block_diagonal_mask(
            &item_cu_seqlens(grid_thw)?,
            xs.dim(0)?,
            xs.dtype(),
            xs.device(),
        )?;
        for blk in &self.blocks {
            xs = blk.forward(&xs, attention_mask.as_ref(), &rotary_pos_emb)?;
        }
        self.patch_merger.forward(&xs)
    }
}

pub struct Sarashina2VisionModel {
    vision: SarashinaVisionTower,
    text: CausalLm,
    image_token_index: u32,
    device: Device,
}

impl Sarashina2VisionModel {
    pub fn new(
        cfg: &Sarashina2VisionConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let device = normal_loading_metadata.real_device.clone();
        let comm = normal_loading_metadata.mapper.get_comm_for(0)?;
        let vision = SarashinaVisionTower::new(&cfg.vision_config, vb.pp("visual"), &comm)?;
        let spec = cfg.decoder_spec();
        let text = CausalLm::new(
            &spec,
            vb.pp("llm"),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            vision,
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
}

impl IsqModel for Sarashina2VisionModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.text.residual_tensors()
    }
}

impl AnyMoeBaseModelMixin for Sarashina2VisionModel {}

impl SpeculativeTargetMixin for Sarashina2VisionModel {}

impl BlockDiffusionMixin for Sarashina2VisionModel {}

impl MultimodalModel for Sarashina2VisionModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut embeds = self.text.embed(input_ids)?;
        if let Some(pv) = pixel_values
            && let Some(grid_thw) = model_specific_args.downcast_ref::<Tensor>()
        {
            let image_features = self.vision.forward(&pv, grid_thw)?;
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
