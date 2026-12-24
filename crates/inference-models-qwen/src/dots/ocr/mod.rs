//! dots.ocr (`DotsOCRForCausalLM`): a tower of RMS norms, gated feed-forwards and 2D rotary, Qwen2-VL's merger, and Qwen2.

use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::{
    D, DType, Device, Result, Tensor,
    nn::{Conv2d, Conv2dConfig, Linear, Module},
};

use crate::{
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    decoder::CausalLm,
    layers::{self, RmsNorm},
    media_inputs::image_prompt::PromptImage,
    model::NormalLoadingMetadata,
    ops,
    paged_attention::AttentionImplementation,
    qwen2, serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        image_text::{ImageTextModel, ImageTextNames, ImageTower},
        qwen_vl::{
            NormKind, PatchMerger, TowerShape, VisionRotaryEmbedding, apply_rotary_pos_emb_vision,
        },
    },
};

pub mod inputs_processor;

pub const MODEL: &str = "dots.ocr";
pub(crate) const TEXT: &str = "model";
pub(crate) const LM_HEAD: &str = "lm_head";
const TOWER: &str = "vision_tower";
const PATCHIFIER: &str = "patch_embed.patchifier";
const POST_NORM: &str = "post_trunk_norm";

serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_spatial_merge_size, 2);
serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(bool, default_post_norm, true);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct DotsOcrVisionConfig {
    /// The tower's width; `hidden_size` is the merger's output.
    pub embed_dim: usize,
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
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_post_norm")]
    pub post_norm: bool,
}

impl DotsOcrVisionConfig {
    pub fn weight_elems(&self) -> usize {
        let width = self.embed_dim;
        let merged = width * self.spatial_merge_size.pow(2);
        let layer = 4 * width * width + 3 * width * self.intermediate_size + 2 * width;
        let patches = self.num_channels * self.patch_size.pow(2) * width;
        self.num_hidden_layers * layer + patches + merged * (merged + self.hidden_size)
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct DotsOcrConfig {
    pub image_token_id: u32,
    pub vision_config: DotsOcrVisionConfig,
    /// From a GGUF pair, which has no processor config.
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    #[serde(flatten)]
    pub text_config: qwen2::Config,
}

struct Attention {
    qkv: Linear,
    proj: Linear,
    num_heads: usize,
    params: SdpaParams,
}

impl Attention {
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn new(cfg: &DotsOcrVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let width = cfg.embed_dim;
        let head_dim = width / cfg.num_attention_heads;
        Ok(Self {
            qkv: layers::linear_no_bias(width, 3 * width, vb.pp("qkv"))?,
            proj: layers::linear_no_bias(width, width, vb.pp("proj"))?,
            num_heads: cfg.num_attention_heads,
            params: SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        })
    }

    fn forward(&self, xs: &Tensor, angles: &Tensor) -> Result<Tensor> {
        let (patches, width) = xs.dims2()?;
        let qkv = self
            .qkv
            .forward(xs)?
            .reshape((patches, 3, self.num_heads, ()))?;
        let part = |i| qkv.narrow(1, i, 1)?.squeeze(1)?.contiguous();
        let heads = |xs: Tensor| xs.unsqueeze(0)?.transpose(1, 2)?.contiguous();
        let turned = |i| {
            apply_rotary_pos_emb_vision(&part(i)?.to_dtype(DType::F32)?, angles)?
                .to_dtype(xs.dtype())
        };
        let (q, k, v) = (heads(turned(0)?)?, heads(turned(1)?)?, heads(part(2)?)?);
        let out = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::None,
            Some(&FlashParams::empty(false)),
            &self.params,
        )?;
        let out = out.transpose(1, 2)?.reshape((patches, width))?;
        self.proj.forward(&out)
    }
}

struct Block {
    norm1: RmsNorm,
    attn: Attention,
    norm2: RmsNorm,
    gate: Linear,
    down: Linear,
    up: Linear,
}

impl Block {
    fn new(cfg: &DotsOcrVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let (width, inner) = (cfg.embed_dim, cfg.intermediate_size);
        let mlp = vb.pp("mlp");
        Ok(Self {
            norm1: RmsNorm::new(width, cfg.rms_norm_eps, vb.pp("norm1"))?,
            attn: Attention::new(cfg, vb.pp("attn"))?,
            norm2: RmsNorm::new(width, cfg.rms_norm_eps, vb.pp("norm2"))?,
            gate: layers::linear_no_bias(width, inner, mlp.pp("fc1"))?,
            down: layers::linear_no_bias(inner, width, mlp.pp("fc2"))?,
            up: layers::linear_no_bias(width, inner, mlp.pp("fc3"))?,
        })
    }

    fn forward(&self, xs: &Tensor, angles: &Tensor) -> Result<Tensor> {
        let xs = (xs + self.attn.forward(&self.norm1.forward(xs)?, angles)?)?;
        let normed = self.norm2.forward(&xs)?;
        let (gate, up) = (self.gate.forward(&normed)?, self.up.forward(&normed)?);
        let inner = ops::mul_and_act(&gate, &up, layers::Activation::Silu)?;
        xs + self.down.forward(&inner)?
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("norm1").add(&self.norm1);
        uvb.pp("attn").pp("qkv").add(&self.attn.qkv);
        uvb.pp("attn").pp("proj").add(&self.attn.proj);
        uvb.pp("norm2").add(&self.norm2);
        let mlp = uvb.pp("mlp");
        mlp.pp("fc1").add(&self.gate);
        mlp.pp("fc2").add(&self.down);
        mlp.pp("fc3").add(&self.up);
        uvb.to_safetensors()
    }
}

pub struct DotsOcrTower {
    patch_embed: Conv2d,
    patch_norm: RmsNorm,
    blocks: Vec<Block>,
    post_norm: Option<RmsNorm>,
    merger: PatchMerger,
    rotary: VisionRotaryEmbedding,
    /// channels, height and width of a patch
    patch: (usize, usize, usize),
    device: Device,
    dtype: DType,
}

impl DotsOcrTower {
    pub fn new(cfg: &DotsOcrVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let (width, patch) = (cfg.embed_dim, cfg.patch_size);
        let shape = TowerShape {
            in_channels: cfg.num_channels,
            hidden_size: width,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_attention_heads,
            head_dim: width / cfg.num_attention_heads,
            patch_size: patch,
            temporal_patch_size: 1,
            spatial_merge_size: cfg.spatial_merge_size,
        };
        let stride = Conv2dConfig {
            stride: patch,
            ..Default::default()
        };
        let patchifier = vb.pp(PATCHIFIER);
        Ok(Self {
            patch_embed: layers::conv2d(
                cfg.num_channels,
                width,
                patch,
                stride,
                patchifier.pp("proj"),
            )?,
            patch_norm: RmsNorm::new(width, cfg.rms_norm_eps, patchifier.pp("norm"))?,
            blocks: (0..cfg.num_hidden_layers)
                .map(|i| Block::new(cfg, vb.pp("blocks").pp(i)))
                .collect::<Result<_>>()?,
            post_norm: cfg
                .post_norm
                .then(|| RmsNorm::new(width, cfg.rms_norm_eps, vb.pp(POST_NORM)))
                .transpose()?,
            merger: PatchMerger::new(
                NormKind::Layer,
                cfg.hidden_size,
                width,
                cfg.spatial_merge_size,
                vb.pp("merger"),
            )?,
            rotary: VisionRotaryEmbedding::new(shape, vb.device())?,
            patch: (cfg.num_channels, patch, patch),
            device: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    /// An image's `(patches, values)`, the patches of each merged token kept together, as `(tokens, text width)`.
    pub fn forward(&self, patches: &Tensor, (rows, columns): (usize, usize)) -> Result<Tensor> {
        let (channels, height, width) = self.patch;
        let patches = patches
            .to_device(&self.device)?
            .to_dtype(self.dtype)?
            .reshape(((), channels, height, width))?;
        let xs = Convolution
            .forward_2d(&self.patch_embed, &patches)?
            .flatten_from(1)?;
        let mut xs = self.patch_norm.forward(&xs)?;
        let side = |side| u32::try_from(side).map_err(inference_tensor::Error::wrap);
        let grid = Tensor::new(&[[1, side(rows)?, side(columns)?]], &Device::Cpu)?;
        let angles = self.rotary.angles(&grid, &self.device)?;
        let angles = Tensor::cat(&[&angles; 2], D::Minus1)?;
        for block in &self.blocks {
            xs = block.forward(&xs, &angles)?;
        }
        if let Some(norm) = &self.post_norm {
            xs = norm.forward(&xs)?;
        }
        self.merger.forward(&xs)
    }
}

impl ImageTower for DotsOcrTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        self.forward(&image.pixels, image.grid.whole)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let tower = uvb.pp(TOWER);
        tower.pp(PATCHIFIER).pp("proj").add(&self.patch_embed);
        tower.pp(PATCHIFIER).pp("norm").add(&self.patch_norm);
        for (i, block) in self.blocks.iter().enumerate() {
            tower.pp("blocks").pp(i).extend(block.residual_tensors());
        }
        if let Some(norm) = &self.post_norm {
            tower.pp(POST_NORM).add(norm);
        }
        tower.pp("merger").extend(self.merger.residual_tensors());
        uvb.to_safetensors()
    }
}

pub fn load(
    cfg: &DotsOcrConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = DotsOcrTower::new(&cfg.vision_config, tower_vb.pp(TOWER))?;
    let text = CausalLm::new(
        &cfg.text_config.decoder_spec()?,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    let names = ImageTextNames {
        model: MODEL,
        text: TEXT,
    };
    Ok(ImageTextModel::new(names, Box::new(tower), text))
}
