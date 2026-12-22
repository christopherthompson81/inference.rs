//! Command A Vision (`Cohere2VisionForConditionalGeneration`):
//! SigLIP vision tower (`inference-nn::vision::siglip`) + pixel shuffle (`downsample_factor`)
//! + SwiGLU MLP projector into dense `Cohere2` (or `Cohere2Moe`).

use std::any::Any;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use inference_nn::vision::siglip::{SiglipVisionConfig, SiglipVisionTransformer};
use inference_quant::{QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::AttentionMask,
    kv_cache::EitherCache,
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

use super::{CohereConfig, CohereModel};

const MODEL: &str = "Cohere2Vision";
const ENCODER_CACHE_ENTRIES: usize = 32;

serde_default_fn!(usize, default_downsample_factor, 2);
serde_default_fn!(usize, default_alignment_intermediate_size, 0);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Cohere2VisionConfig {
    pub image_token_id: u32,
    #[serde(default = "default_downsample_factor")]
    pub downsample_factor: usize,
    #[serde(default = "default_alignment_intermediate_size")]
    pub alignment_intermediate_size: usize,
    pub vision_config: SiglipVisionConfig,
    pub text_config: CohereConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Cohere2VisionConfig {
    pub fn propagate_quantization_config(&mut self) {
        if self.text_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.text_config.quantization_config = self.quantization_config.clone();
        }
    }

    pub fn projector_intermediate_size(&self) -> usize {
        if self.alignment_intermediate_size > 0 {
            self.alignment_intermediate_size
        } else {
            self.text_config.hidden_size
        }
    }
}

/// Pixel-shuffle downsampling followed by a SwiGLU MLP adapter into the text hidden size.
struct Cohere2MultiModalProjector {
    downsample_factor: usize,
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl Cohere2MultiModalProjector {
    fn new(cfg: &Cohere2VisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let factor = cfg.downsample_factor.max(1);
        let in_dim = cfg.vision_config.hidden_size * factor * factor;
        let inter = cfg.projector_intermediate_size();
        let out_dim = cfg.text_config.hidden_size;
        Ok(Self {
            downsample_factor: factor,
            gate_proj: ReplicatedLayer::new(
                in_dim,
                inter,
                &cfg.quantization_config,
                false,
                vb.pp("gate_proj"),
            )?,
            up_proj: ReplicatedLayer::new(
                in_dim,
                inter,
                &cfg.quantization_config,
                false,
                vb.pp("up_proj"),
            )?,
            down_proj: ReplicatedLayer::new(
                inter,
                out_dim,
                &cfg.quantization_config,
                false,
                vb.pp("down_proj"),
            )?,
        })
    }

    /// Expects `xs` shaped `[tiles, h * w, d]`, returns `[tiles * (h/f) * (w/f), text_hidden]`.
    fn forward(&self, xs: &Tensor, grid_h: usize, grid_w: usize) -> Result<Tensor> {
        let (tiles, _, d) = xs.dims3()?;
        let f = self.downsample_factor;
        let oh = grid_h / f;
        let ow = grid_w / f;
        let shuffled = xs
            .reshape((tiles, oh, f, ow, f, d))?
            .permute((0, 1, 3, 2, 4, 5))?
            .contiguous()?
            .reshape((tiles * oh * ow, d * f * f))?;
        let gated =
            (self.gate_proj.forward(&shuffled)?.silu()? * self.up_proj.forward(&shuffled)?)?;
        self.down_proj.forward(&gated)
    }
}

#[derive(Default)]
pub struct Cohere2VisionSpecificArgs;

pub struct Cohere2VisionModel {
    vision: SiglipVisionTransformer,
    projector: Cohere2MultiModalProjector,
    text: CohereModel,
    image_token_id: u32,
    grid_side: usize,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl Cohere2VisionModel {
    pub fn new(
        cfg: &Cohere2VisionConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let dev = normal_loading_metadata.real_device.clone();
        let tower_vb = vb.clone().without_lora_registry().set_device(dev);
        let vision = SiglipVisionTransformer::new(&cfg.vision_config, tower_vb.pp("vision_tower"))?;
        let projector =
            Cohere2MultiModalProjector::new(&cfg, tower_vb.pp("multi_modal_projector"))?;
        let text = CohereModel::new(
            &cfg.text_config,
            vb.pp("language_model"),
            true,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            vision,
            projector,
            text,
            image_token_id: cfg.image_token_id,
            grid_side: cfg.vision_config.image_size / cfg.vision_config.patch_size,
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
            let vis = self
                .vision
                .forward(&pixel_values, &AttentionMask::None, None)?;
            let projected = self
                .projector
                .forward(&vis, self.grid_side, self.grid_side)?
                .to_device(&device)?
                .to_dtype(embeds.dtype())?;
            embeds =
                place_token_features(&embeds, input_ids, self.image_token_id, &projected, MODEL)?;
        }
        self.text.forward_embeds(embeds, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for Cohere2VisionModel {}

impl crate::model::BlockDiffusionMixin for Cohere2VisionModel {}

impl MultimodalModel for Cohere2VisionModel {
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
        Box::new(Cohere2VisionSpecificArgs)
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

impl IsqModel for Cohere2VisionModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tensors = self.text.residual_tensors();
        uvb.pp("vision_tower")
            .extend(self.vision.residual_tensors());
        tensors.extend(uvb.to_safetensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for Cohere2VisionModel {}
