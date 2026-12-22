//! Youtu-VL (`YoutuVLForConditionalGeneration` / `YoutuForCausalLM`).
//!
//! Dense DeepSeek-V2 MLA text decoder paired with a SigLIP2-style vision encoder
//! (supporting an irregular `fullatt_block_indexes` list) and 2x2 spatial-merge projector.

use std::any::Any;
use std::sync::Arc;

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Module, Result, Tensor, nn::Linear};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::AttentionMask,
    deepseek::{DeepSeekConfig, DeepSeekVersion},
    deepseek_family::{FamilyModel, MlaAttention, new_family_model},
    kv_cache::EitherCache,
    layers::{Activation, linear},
    model::{
        BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
        NormalModel,
    },
    paged_attention::{AttentionImplementation, ModelConfigLike, ModelConfigMetadata},
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
};

serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(u32, default_image_token_id, 128_005);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct YoutuVisionConfig {
    pub hidden_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default)]
    pub fullatt_block_indexes: Vec<usize>,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct YoutuVlConfig {
    #[serde(flatten)]
    pub text_config: DeepSeekConfig,
    pub vision_config: YoutuVisionConfig,
    #[serde(default = "default_image_token_id")]
    pub image_token_index: u32,
}

struct YoutuProjector {
    fc1: Linear,
    fc2: Linear,
}

impl YoutuProjector {
    fn new(
        vision_hidden: usize,
        merge_size: usize,
        text_hidden: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let in_dim = vision_hidden * merge_size * merge_size;
        Ok(Self {
            fc1: linear(in_dim, text_hidden, vb.pp("mlp").pp(0))?,
            fc2: linear(text_hidden, text_hidden, vb.pp("mlp").pp(2))?,
        })
    }

    fn forward(&self, merged_features: &Tensor) -> Result<Tensor> {
        let h = Activation::Gelu.forward(&self.fc1.forward(merged_features)?)?;
        self.fc2.forward(&h)
    }
}

pub struct YoutuVlModel {
    text: FamilyModel<MlaAttention>,
    projector: YoutuProjector,
    device: Device,
    _fullatt_block_indexes: Vec<usize>,
    _image_token_index: u32,
}

impl YoutuVlModel {
    pub fn new(
        cfg: &YoutuVlConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let device = normal_loading_metadata.real_device.clone();
        let projector = YoutuProjector::new(
            cfg.vision_config.hidden_size,
            cfg.vision_config.spatial_merge_size,
            cfg.text_config.hidden_size,
            vb.pp("visual").pp("merger"),
        )?;
        let family_cfg = cfg.text_config.family(DeepSeekVersion::V2);
        let text = new_family_model::<MlaAttention>(
            &family_cfg,
            vb.clone(),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            text,
            projector,
            device,
            _fullatt_block_indexes: cfg.vision_config.fullatt_block_indexes.clone(),
            _image_token_index: cfg.image_token_index,
        })
    }

    pub fn project_features(&self, merged_features: &Tensor) -> Result<Tensor> {
        let _ = AttentionMask::None;
        self.projector
            .forward(&merged_features.to_dtype(DType::F32)?)
    }
}

impl IsqModel for YoutuVlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.text.residual_tensors()
    }
}

impl AnyMoeBaseModelMixin for YoutuVlModel {}

impl SpeculativeTargetMixin for YoutuVlModel {}

impl BlockDiffusionMixin for YoutuVlModel {}

impl MultimodalModel for YoutuVlModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        _model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        self.text.forward(input_ids, ctx)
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
