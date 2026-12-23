//! dots.ocr (`DotsOCRForCausalLM`): dynamic-resolution ViT with RMSNorm, SwiGLU MLP,
//! 2D RoPE, LayerNorm + 2x2 patch merger + GELU MLP projector, paired with Qwen2 text decoder.

use std::any::Any;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use inference_quant::{Convolution, QuantizedConfig, ShardedVarBuilder};
use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use inference_tensor::{D, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    kv_cache::EitherCache,
    layers::{self, RmsNorm},
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    qwen2, serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

const MODEL: &str = "dots.ocr";
const ENCODER_CACHE_ENTRIES: usize = 32;

serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(f64, default_rms_eps, 1e-6);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct DotsOcrVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_channels")]
    pub num_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
}

impl DotsOcrVisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct DotsOcrConfig {
    pub image_token_id: u32,
    pub vision_config: DotsOcrVisionConfig,
    #[serde(flatten)]
    pub text_config: qwen2::Config,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

struct DotsOcrVisionAttn {
    qkv: Linear,
    proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl DotsOcrVisionAttn {
    fn new(cfg: &DotsOcrVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            qkv: layers::linear(h, h * 3, vb.pp("qkv"))?,
            proj: layers::linear(h, h, vb.pp("proj"))?,
            num_heads: cfg.num_attention_heads,
            head_dim,
            scale,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, d) = xs.dims3()?;
        let qkv = self.qkv.forward(xs)?;
        let q = qkv
            .narrow(D::Minus1, 0, d)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = qkv
            .narrow(D::Minus1, d, d)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = qkv
            .narrow(D::Minus1, d * 2, d)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(
                &q,
                &k,
                &v,
                &AttentionMask::None,
                Some(&FlashParams::empty(false)),
                &sdpa_params,
            )?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, d))?;
        self.proj.forward(&attn)
    }
}

struct DotsOcrVisionBlock {
    norm1: RmsNorm,
    attn: DotsOcrVisionAttn,
    norm2: RmsNorm,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl DotsOcrVisionBlock {
    fn new(cfg: &DotsOcrVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let mlp = vb.pp("mlp");
        Ok(Self {
            norm1: RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("norm1"))?,
            attn: DotsOcrVisionAttn::new(cfg, vb.pp("attn"))?,
            norm2: RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("norm2"))?,
            gate_proj: layers::linear_no_bias(h, inter, mlp.pp("gate_proj"))?,
            up_proj: layers::linear_no_bias(h, inter, mlp.pp("up_proj"))?,
            down_proj: layers::linear_no_bias(inter, h, mlp.pp("down_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = (xs + self.attn.forward(&self.norm1.forward(xs)?)?)?;
        let n = self.norm2.forward(&h)?;
        let mlp_out = self
            .down_proj
            .forward(&(self.gate_proj.forward(&n)?.silu()? * self.up_proj.forward(&n)?)?)?;
        h + mlp_out
    }
}

struct DotsOcrPatchMerger {
    ln_q: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    merge: usize,
}

impl DotsOcrPatchMerger {
    fn new(cfg: &DotsOcrVisionConfig, out_hidden: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let merge = cfg.spatial_merge_size.max(1);
        let merged_dim = cfg.hidden_size * merge * merge;
        Ok(Self {
            ln_q: layers::layer_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("ln_q"))?,
            fc1: layers::linear(merged_dim, merged_dim, vb.pp("mlp").pp("fc1"))?,
            fc2: layers::linear(merged_dim, out_hidden, vb.pp("mlp").pp("fc2"))?,
            merge,
        })
    }

    fn forward(&self, xs: &Tensor, grid_h: usize, grid_w: usize) -> Result<Tensor> {
        let (b, _, d) = xs.dims3()?;
        let normed = self.ln_q.forward(xs)?;
        let f = self.merge;
        let oh = grid_h / f;
        let ow = grid_w / f;
        let merged = normed
            .reshape((b, oh, f, ow, f, d))?
            .permute((0, 1, 3, 2, 4, 5))?
            .contiguous()?
            .reshape((b * oh * ow, d * f * f))?;
        self.fc2.forward(&self.fc1.forward(&merged)?.gelu()?)
    }
}

pub struct DotsOcrVisionModel {
    patch_embed: Conv2d,
    blocks: Vec<DotsOcrVisionBlock>,
    merger: DotsOcrPatchMerger,
    patch_size: usize,
}

impl DotsOcrVisionModel {
    pub fn new(
        cfg: &DotsOcrVisionConfig,
        out_hidden: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let patch_cfg = Conv2dConfig {
            stride: cfg.patch_size,
            ..Default::default()
        };
        let patch_embed = layers::conv2d(
            cfg.num_channels,
            cfg.hidden_size,
            cfg.patch_size,
            patch_cfg,
            vb.pp("patch_embed"),
        )?;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            blocks.push(DotsOcrVisionBlock::new(cfg, vb.pp("blocks").pp(i))?);
        }
        let merger = DotsOcrPatchMerger::new(cfg, out_hidden, vb.pp("merger"))?;
        Ok(Self {
            patch_embed,
            blocks,
            merger,
            patch_size: cfg.patch_size,
        })
    }

    pub fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let (b, _, height, width) = pixel_values.dims4()?;
        let gh = height / self.patch_size;
        let gw = width / self.patch_size;
        let patches = Convolution.forward_2d(&self.patch_embed, pixel_values)?;
        let (_, c, _, _) = patches.dims4()?;
        let mut h = patches.permute((0, 2, 3, 1))?.reshape((b, gh * gw, c))?;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        self.merger.forward(&h, gh, gw)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("patch_embed").add(&self.patch_embed);
        uvb.to_safetensors()
    }
}

#[derive(Default)]
pub struct DotsOcrSpecificArgs;

pub struct DotsOcrModel {
    vision: DotsOcrVisionModel,
    text: qwen2::Model,
    image_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl DotsOcrModel {
    pub fn new(
        cfg: &DotsOcrConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let dev = normal_loading_metadata.real_device.clone();
        let tower_vb = vb.clone().without_lora_registry().set_device(dev);
        let vision = DotsOcrVisionModel::new(
            &cfg.vision_config,
            cfg.text_config.hidden_size,
            tower_vb.pp("vision_tower"),
        )?;
        let text = qwen2::Model::new(
            &cfg.text_config.decoder_spec()?,
            vb,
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

impl crate::speculative::SpeculativeTargetMixin for DotsOcrModel {}

impl crate::model::BlockDiffusionMixin for DotsOcrModel {}

impl MultimodalModel for DotsOcrModel {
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
        Box::new(DotsOcrSpecificArgs)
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

impl IsqModel for DotsOcrModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tensors = self.text.residual_tensors_m(uvb.pp("model"));
        let vis_uvb = UnVarBuilder::new();
        vis_uvb
            .pp("vision_tower")
            .extend(self.vision.residual_tensors());
        tensors.extend(vis_uvb.to_safetensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for DotsOcrModel {}
