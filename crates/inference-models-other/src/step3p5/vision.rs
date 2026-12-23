//! StepFun perception-encoder ViT (`StepVisionModel`) with `quick_gelu`, layer scale,
//! bilinearly interpolated learned 2D position embeddings, and two stride-2 3x3 conv
//! downsamplers + linear projector, wired into `Step3p5Model` as `Step3p7ForConditionalGeneration`.

use std::any::Any;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use inference_quant::{
    Convolution, QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder,
};
use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    kv_cache::EitherCache,
    layers,
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

use super::{Step3p5Config, Step3p5Model};

const MODEL: &str = "Step3.7";
const ENCODER_CACHE_ENTRIES: usize = 32;

serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(f64, default_ln_eps, 1e-5);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct StepVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_channels")]
    pub num_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    pub image_size: usize,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f64,
}

impl StepVisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn grid_size(&self) -> usize {
        self.image_size / self.patch_size
    }
}

fn quick_gelu(x: &Tensor) -> Result<Tensor> {
    let scaled = (x * 1.702)?;
    x * inference_tensor::nn::ops::sigmoid(&scaled)?
}

struct StepVisionAttn {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl StepVisionAttn {
    fn new(cfg: &StepVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            q_proj: layers::linear(h, h, vb.pp("q_proj"))?,
            k_proj: layers::linear(h, h, vb.pp("k_proj"))?,
            v_proj: layers::linear(h, h, vb.pp("v_proj"))?,
            out_proj: layers::linear(h, h, vb.pp("out_proj"))?,
            num_heads: cfg.num_attention_heads,
            head_dim,
            scale,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(xs)?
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
            .reshape((b, s, self.num_heads * self.head_dim))?;
        self.out_proj.forward(&attn)
    }
}

struct StepVisionBlock {
    ln1: LayerNorm,
    attn: StepVisionAttn,
    ls1: Tensor,
    ln2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    ls2: Tensor,
}

impl StepVisionBlock {
    fn new(cfg: &StepVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        Ok(Self {
            ln1: layers::layer_norm(h, cfg.layer_norm_eps, vb.pp("ln1"))?,
            attn: StepVisionAttn::new(cfg, vb.pp("attn"))?,
            ls1: vb.get(h, "ls1")?,
            ln2: layers::layer_norm(h, cfg.layer_norm_eps, vb.pp("ln2"))?,
            fc1: layers::linear(h, cfg.intermediate_size, vb.pp("mlp").pp("fc1"))?,
            fc2: layers::linear(cfg.intermediate_size, h, vb.pp("mlp").pp("fc2"))?,
            ls2: vb.get(h, "ls2")?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let a = self
            .attn
            .forward(&self.ln1.forward(xs)?)?
            .broadcast_mul(&self.ls1.to_dtype(xs.dtype())?)?;
        let h = (xs + a)?;
        let m = self
            .fc2
            .forward(&quick_gelu(&self.fc1.forward(&self.ln2.forward(&h)?)?)?)?
            .broadcast_mul(&self.ls2.to_dtype(h.dtype())?)?;
        h + m
    }
}

/// Two stride-2 3x3 conv downsamplers (`d -> 2d -> 4d`) followed by a linear projector.
struct StepConvProjector {
    down1: Conv2d,
    down2: Conv2d,
    proj: Arc<dyn QuantMethod>,
}

impl StepConvProjector {
    fn new(
        vision_hidden: usize,
        text_hidden: usize,
        qcfg: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let conv_cfg = Conv2dConfig {
            padding: 1,
            stride: 2,
            ..Default::default()
        };
        let d2 = vision_hidden * 2;
        let d4 = vision_hidden * 4;
        let down1 = layers::conv2d(vision_hidden, d2, 3, conv_cfg, vb.pp("downsampler_0"))?;
        let down2 = layers::conv2d(d2, d4, 3, conv_cfg, vb.pp("downsampler_1"))?;
        let proj = ReplicatedLayer::new(d4, text_hidden, qcfg, false, vb.pp("projector"))?;
        Ok(Self { down1, down2, proj })
    }

    /// Expects `xs` shaped `[b, grid_h * grid_w, vision_hidden]`, returns `[b * mh * mw, text_hidden]`.
    fn forward(&self, xs: &Tensor, grid_h: usize, grid_w: usize) -> Result<Tensor> {
        let (b, _, d) = xs.dims3()?;
        let feat = xs
            .reshape((b, grid_h, grid_w, d))?
            .permute((0, 3, 1, 2))?
            .contiguous()?;
        let x = Convolution.forward_2d(&self.down1, &feat)?.gelu()?;
        let x = Convolution.forward_2d(&self.down2, &x)?.gelu()?;
        let (_, c, mh, mw) = x.dims4()?;
        let flat = x.permute((0, 2, 3, 1))?.reshape((b * mh * mw, c))?;
        self.proj.forward(&flat)
    }
}

pub struct StepVisionModel {
    patch_embedding: Conv2d,
    position_embedding: Tensor,
    base_grid: usize,
    blocks: Vec<StepVisionBlock>,
    ln_post: LayerNorm,
    patch_size: usize,
}

impl StepVisionModel {
    pub fn new(cfg: &StepVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let base_grid = cfg.grid_size();
        let patch_cfg = Conv2dConfig {
            stride: cfg.patch_size,
            ..Default::default()
        };
        let patch_embedding = layers::conv2d(
            cfg.num_channels,
            h,
            cfg.patch_size,
            patch_cfg,
            vb.pp("patch_embedding"),
        )?;
        let position_embedding = vb.get((base_grid * base_grid, h), "position_embedding")?;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            blocks.push(StepVisionBlock::new(cfg, vb.pp("blocks").pp(i))?);
        }
        let ln_post = layers::layer_norm(h, cfg.layer_norm_eps, vb.pp("ln_post"))?;
        Ok(Self {
            patch_embedding,
            position_embedding,
            base_grid,
            blocks,
            ln_post,
            patch_size: cfg.patch_size,
        })
    }

    fn interpolated_pos_embed(&self, grid_h: usize, grid_w: usize, dtype: DType) -> Result<Tensor> {
        let pos = self.position_embedding.to_dtype(dtype)?;
        if grid_h == self.base_grid && grid_w == self.base_grid {
            return pos.unsqueeze(0);
        }
        let d = pos.dim(D::Minus1)?;
        let grid = pos
            .reshape((1, self.base_grid, self.base_grid, d))?
            .permute((0, 3, 1, 2))?
            .contiguous()?;
        let interp = grid.upsample_bilinear2d(grid_h, grid_w, false)?;
        interp
            .permute((0, 2, 3, 1))?
            .reshape((1, grid_h * grid_w, d))
    }

    pub fn forward(&self, pixel_values: &Tensor) -> Result<(Tensor, usize, usize)> {
        let (b, _, height, width) = pixel_values.dims4()?;
        let grid_h = height / self.patch_size;
        let grid_w = width / self.patch_size;
        let patches = Convolution.forward_2d(&self.patch_embedding, pixel_values)?;
        let dtype = patches.dtype();
        let (_, c, _, _) = patches.dims4()?;
        let tokens = patches
            .permute((0, 2, 3, 1))?
            .reshape((b, grid_h * grid_w, c))?;
        let pos = self.interpolated_pos_embed(grid_h, grid_w, dtype)?;
        let mut h = tokens.broadcast_add(&pos)?;
        for block in &self.blocks {
            h = block.forward(&h)?;
        }
        Ok((self.ln_post.forward(&h)?, grid_h, grid_w))
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("patch_embedding").add(&self.patch_embedding);
        uvb.add_tensor("position_embedding", self.position_embedding.clone());
        uvb.pp("ln_post").add(&self.ln_post);
        uvb.to_safetensors()
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Step3p7Config {
    pub image_token_id: u32,
    pub vision_config: StepVisionConfig,
    pub text_config: Step3p5Config,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Step3p7Config {
    pub fn propagate_quantization_config(&mut self) {
        if self.text_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.text_config.quantization_config = self.quantization_config.clone();
        }
    }
}

#[derive(Default)]
pub struct Step3p7SpecificArgs;

pub struct Step3p7Model {
    vision: StepVisionModel,
    projector: StepConvProjector,
    text: Step3p5Model,
    image_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl Step3p7Model {
    pub fn new(
        cfg: &Step3p7Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let dev = normal_loading_metadata.real_device.clone();
        let tower_vb = vb.clone().without_lora_registry().set_device(dev);
        let vision = StepVisionModel::new(&cfg.vision_config, tower_vb.pp("vision_tower"))?;
        let projector = StepConvProjector::new(
            cfg.vision_config.hidden_size,
            cfg.text_config.hidden_size,
            &cfg.quantization_config,
            tower_vb.pp("multi_modal_projector"),
        )?;
        let text = Step3p5Model::new(
            &cfg.text_config,
            vb.pp("language_model"),
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            vision,
            projector,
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
            let (feats, gh, gw) = self.vision.forward(&pixel_values)?;
            let projected = self
                .projector
                .forward(&feats, gh, gw)?
                .to_device(&device)?
                .to_dtype(embeds.dtype())?;
            embeds =
                place_token_features(&embeds, input_ids, self.image_token_id, &projected, MODEL)?;
        }
        self.text.forward_embeds(embeds, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for Step3p7Model {}

impl crate::model::BlockDiffusionMixin for Step3p7Model {}

impl MultimodalModel for Step3p7Model {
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
        Box::new(Step3p7SpecificArgs)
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

impl IsqModel for Step3p7Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tensors = self.text.residual_tensors();
        uvb.pp("vision_tower")
            .extend(self.vision.residual_tensors());
        tensors.extend(uvb.to_safetensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for Step3p7Model {}
