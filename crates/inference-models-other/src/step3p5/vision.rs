//! StepFun's image tower, a CLIP-style ViT with 2-D RoPE and two convolutions that halve its grid, in front of
//! Step-3.5's decoder (Step-3.7-Flash) or Qwen 3's (Step3-VL-10B). A large image is also read in crops.

use inference_nn::vision::{
    image_text::{ImageTextModel, ImageTextNames, ImageTower},
    moonvit::{PosInterpMode, interpolate_2d_pos_emb},
    plain_vit::{VitLayer, VitLayerNames, VitQkvNames, VitShape, column_row_rope},
};
use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::nn::{Conv2d, Conv2dConfig, LayerNorm, Linear, Module};
use inference_tensor::{Result, Tensor};

use crate::{
    decoder::{CausalLm, DecoderSpec, QkNorm, RopeParameters, RopeShape},
    layers::{Activation, conv2d, conv2d_no_bias, layer_norm, linear_b},
    media_inputs::image_prompt::{ImageGrid, PromptImage, SliceGrid},
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

use super::Step3p5Config;

pub(crate) const TEXT: &str = "model";
pub(crate) const LM_HEAD: &str = "lm_head";
const TOWER: &str = "vision_model";
const PROJECTOR: &str = "vit_large_projector";
const DOWNSAMPLERS: [&str; 2] = ["vit_downsampler1", "vit_downsampler2"];
const DOWNSAMPLE: Conv2dConfig = Conv2dConfig {
    padding: 1,
    stride: 2,
    dilation: 1,
    groups: 1,
};
const DOWNSAMPLE_KERNEL: usize = 3;
const RGB: usize = 3;
const LAYER: VitLayerNames = VitLayerNames {
    qkv: VitQkvNames::Fused {
        weight: "attn.in_proj_weight",
        bias: "attn.in_proj_bias",
    },
    output: "attn.out_proj",
    norms: ["ln_1", "ln_2"],
    mlp: ["mlp.c_fc", "mlp.c_proj"],
    layer_scales: Some(["ls_1.gamma", "ls_2.gamma"]),
};
/// The side of the crops as the tower sees them.
pub(crate) const CROP_SIDE: usize = 504;

// the published code's defaults
serde_default_fn!(f64, default_mlp_ratio, 8960.0 / 1536.0);
serde_default_fn!(f64, default_layer_norm_eps, 1e-5);
serde_default_fn!(f64, default_rope_theta, 10_000.0);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_image_size, 728);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct StepVisionConfig {
    pub width: usize,
    pub layers: usize,
    pub heads: usize,
    #[serde(default = "default_image_size")]
    pub image_size: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,
    pub hidden_act: Activation,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
}

impl StepVisionConfig {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    #[allow(clippy::cast_sign_loss)]
    fn shape(&self) -> VitShape {
        VitShape {
            hidden_size: self.width,
            // rounded: llama.cpp's files hold the size itself
            intermediate_size: (self.width as f64 * self.mlp_ratio).round() as usize,
            num_heads: self.heads,
            layer_norm_eps: self.layer_norm_eps,
            act: self.hidden_act,
        }
    }

    fn side(&self) -> usize {
        self.image_size / self.patch_size
    }

    /// The features an image of `pixels` a side ends up as, along one side.
    pub(crate) fn features_across(&self, pixels: usize) -> usize {
        DOWNSAMPLERS
            .iter()
            .fold(pixels / self.patch_size, |side, _| {
                side.div_ceil(DOWNSAMPLE.stride)
            })
    }

    pub(crate) fn grid(&self, crops: Option<(usize, usize)>) -> ImageGrid {
        let crop = CROP_SIDE / self.patch_size;
        ImageGrid {
            whole: (self.side(), self.side()),
            slices: crops.map(|layout| SliceGrid {
                layout,
                patches: (crop, crop),
            }),
        }
    }

    pub(crate) fn tower_elems(&self, text_hidden_size: usize) -> usize {
        let width = self.width;
        let downsample = |inner: usize| 2 * inner * (inner * DOWNSAMPLE_KERNEL.pow(2) + 1);
        width * RGB * self.patch_size.pow(2)
            + (self.side().pow(2) + 2) * width
            + self.layers * self.shape().layer_elems()
            + downsample(width)
            + downsample(2 * width)
            + 4 * width * text_hidden_size
    }

    /// The MLP's values over the whole image, or its attention scores.
    pub(crate) fn tower_act_elems(&self) -> usize {
        let patches = self.side().pow(2);
        patches * (patches * self.heads).max(self.shape().intermediate_size)
    }
}

/// The text config of Step3-VL-10B, Qwen 3's.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct QwenTextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_act: Activation,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeParameters>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl QwenTextConfig {
    fn decoder_spec(&self) -> Result<DecoderSpec> {
        Ok(DecoderSpec {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_heads: self.num_attention_heads,
            num_kv_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            hidden_act: self.hidden_act,
            rms_norm_eps: self.rms_norm_eps,
            rope: RopeParameters::kind(
                self.rope_scaling.as_ref(),
                RopeShape {
                    theta: self.rope_theta,
                    head_dim: self.head_dim,
                    max_position_embeddings: self.max_position_embeddings,
                },
            )?,
            max_position_embeddings: self.max_position_embeddings,
            qk_norm: Some(QkNorm::BEFORE_ROPE),
            layer_windows: vec![None; self.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        })
    }
}

/// `Step3p7ForConditionalGeneration`.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Step3p7Config {
    pub text_config: Step3p5Config,
    pub vision_config: StepVisionConfig,
    pub image_token_id: u32,
    #[serde(default)]
    pub projector_bias: bool,
    /// Injected by the loader when `--mtp` asks for the checkpoint's MTP layers.
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
}

/// `StepVLForConditionalGeneration`.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Step3VlConfig {
    pub text_config: QwenTextConfig,
    pub vision_config: StepVisionConfig,
    pub image_token_id: u32,
    #[serde(default)]
    pub projector_bias: bool,
}

/// What the loader and the input processor read of either model's config.
#[derive(Debug, Clone)]
pub struct StepVl {
    pub model: &'static str,
    pub text: DecoderSpec,
    pub vision: StepVisionConfig,
    pub image_token: u32,
    projector_bias: bool,
}

impl Step3p7Config {
    pub fn step_vl(mut self) -> Result<StepVl> {
        self.text_config.mtp |= self.mtp;
        Ok(StepVl {
            model: "Step-3.7",
            text: self.text_config.decoder_spec()?,
            vision: self.vision_config,
            image_token: self.image_token_id,
            projector_bias: self.projector_bias,
        })
    }
}

impl Step3VlConfig {
    pub fn step_vl(self) -> Result<StepVl> {
        Ok(StepVl {
            model: "Step3-VL",
            text: self.text_config.decoder_spec()?,
            vision: self.vision_config,
            image_token: self.image_token_id,
            projector_bias: self.projector_bias,
        })
    }
}

struct StepTower {
    cfg: StepVisionConfig,
    conv1: Conv2d,
    positions: Tensor,
    ln_pre: LayerNorm,
    layers: Vec<VitLayer>,
    downsamplers: [Conv2d; 2],
    projector: Linear,
    vb: ShardedVarBuilder,
}

impl StepTower {
    fn new(cfg: &StepVl, vb: &ShardedVarBuilder) -> Result<Self> {
        let (vision, root) = (&cfg.vision, vb);
        let vb = vb.pp(TOWER);
        let (width, side) = (vision.width, vision.side());
        let conv = Conv2dConfig {
            stride: vision.patch_size,
            ..Default::default()
        };
        let blocks = vb.pp("transformer.resblocks");
        let downsample = |index: usize| {
            let inner = width << index;
            let name = vb.pp(DOWNSAMPLERS[index]);
            conv2d(inner, 2 * inner, DOWNSAMPLE_KERNEL, DOWNSAMPLE, name)
        };
        Ok(Self {
            conv1: conv2d_no_bias(RGB, width, vision.patch_size, conv, vb.pp("conv1"))?,
            positions: vb
                .get((side * side, width), "positional_embedding")?
                .reshape((side, side, width))?,
            ln_pre: layer_norm(width, vision.layer_norm_eps, vb.pp("ln_pre"))?,
            layers: (0..vision.layers)
                .map(|layer| VitLayer::new(vision.shape(), LAYER, &blocks.pp(layer)))
                .collect::<Result<_>>()?,
            downsamplers: [downsample(0)?, downsample(1)?],
            projector: linear_b(
                width << DOWNSAMPLERS.len(),
                cfg.text.hidden_size,
                cfg.projector_bias,
                root.pp(PROJECTOR),
            )?,
            cfg: vision.clone(),
            vb,
        })
    }

    /// `(images * tokens, text hidden size)` of square images of one size.
    fn forward(&self, pixels: &Tensor) -> Result<Tensor> {
        let xs = self.conv1.forward(pixels)?;
        let (images, width, rows, columns) = xs.dims4()?;
        let positions =
            interpolate_2d_pos_emb(&self.positions, rows, columns, PosInterpMode::Bilinear)?;
        let xs = xs.flatten_from(2)?.transpose(1, 2)?;
        let mut xs = self.ln_pre.forward(&xs.broadcast_add(&positions)?)?;
        let (head_dim, theta) = (self.cfg.shape().head_dim(), self.cfg.rope_theta);
        let rope = column_row_rope((rows, columns), head_dim, theta, &self.vb)?;
        for layer in &self.layers {
            xs = layer.forward(&xs, Some(&rope))?;
        }
        let mut xs = xs
            .transpose(1, 2)?
            .contiguous()?
            .reshape((images, width, rows, columns))?;
        for conv in &self.downsamplers {
            xs = conv.forward(&xs)?;
        }
        let xs = xs.flatten_from(2)?.transpose(1, 2)?.contiguous()?;
        self.projector.forward(&xs)?.flatten_to(1)
    }
}

impl ImageTower for StepTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let pixels = image
            .pixels
            .to_device(self.vb.device())?
            .to_dtype(self.vb.dtype())?;
        let mut start = 0;
        let mut of_side = |images: usize, side: usize| -> Result<Tensor> {
            let len = images * RGB * side * side;
            let part = pixels.narrow(0, start, len)?;
            start += len;
            self.forward(&part.reshape((images, RGB, side, side))?)
        };
        let mut features = Vec::new();
        if let Some(SliceGrid { layout, .. }) = image.grid.slices {
            for _ in 0..layout.0 {
                features.push(of_side(layout.1, CROP_SIDE)?);
            }
        }
        features.push(of_side(1, self.cfg.image_size)?);
        Tensor::cat(&features, 0)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let tower = uvb.pp(TOWER);
        tower.pp("conv1").add(&self.conv1);
        let positions = self.positions.flatten_to(1).expect("a square grid's table");
        tower.add_tensor("positional_embedding", positions);
        tower.pp("ln_pre").add(&self.ln_pre);
        let blocks = tower.pp("transformer.resblocks");
        for (index, layer) in self.layers.iter().enumerate() {
            layer.add_residual(&blocks.pp(index));
        }
        for (name, conv) in DOWNSAMPLERS.into_iter().zip(&self.downsamplers) {
            tower.pp(name).add(conv);
        }
        uvb.pp(PROJECTOR).add(&self.projector);
        uvb.to_safetensors()
    }
}

pub fn load(
    cfg: &StepVl,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = StepTower::new(cfg, &tower_vb)?;
    let text = CausalLm::new(
        &cfg.text,
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    let names = ImageTextNames {
        model: cfg.model,
        text: TEXT,
    };
    Ok(ImageTextModel::new(names, Box::new(tower), text))
}
