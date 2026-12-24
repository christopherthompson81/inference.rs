//! SenseNova U1's understanding side (`NEOChatModel`): two convolutions in front of Qwen3, whose heads carry a count in
//! one half and an image's rows and columns in the other. The generation weights are left in the checkpoint.

use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::{
    D, DType, Result, Tensor,
    nn::{Conv2d, Conv2dConfig, Module},
};

use crate::{
    decoder::{CausalLm, DecoderSpec, QkNorm, RopeKind},
    layers::{Activation, RopeSection, conv2d},
    media_inputs::image_prompt::PromptImage,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
    vision::image_text::{ImageTextModel, ImageTextNames, ImageTower},
};

pub mod inputs_processor;

pub const MODEL: &str = "SenseNova U1";
pub(crate) const TEXT: &str = "language_model.model";
pub(crate) const LM_HEAD: &str = "language_model.lm_head";
const TOWER: &str = "vision_model.embeddings";
const PATCHES: &str = "patch_embedding";
const CELLS: &str = "dense_embedding";
/// Patches a side of a cell, which one token stands for.
pub(crate) const MERGE: usize = 2;
/// A count, and an image's rows and columns.
const POSITION_PLANES: usize = 3;
// `<IMG_CONTEXT>`; the published config leaves it to the tokenizer
serde_default_fn!(u32, default_image_token_id, 151_669);
serde_default_fn!(usize, default_num_channels, 3);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct SenseNovaVisionConfig {
    pub hidden_size: usize,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    pub patch_size: usize,
    pub rope_theta_vision: f32,
}

/// Qwen3's fields and the base of the image positions.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct SenseNovaTextConfig {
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
    pub rope_theta_hw: f32,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct SenseNovaU1Config {
    pub llm_config: SenseNovaTextConfig,
    pub vision_config: SenseNovaVisionConfig,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    pub quantization_config: Option<QuantizedConfig>,
}

impl SenseNovaU1Config {
    pub fn decoder_spec(&self) -> DecoderSpec {
        let cfg = &self.llm_config;
        let image = |dim| RopeSection {
            dim,
            theta: cfg.rope_theta_hw,
        };
        let count = RopeSection {
            dim: cfg.head_dim / 2,
            theta: cfg.rope_theta,
        };
        DecoderSpec {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            hidden_act: cfg.hidden_act,
            rms_norm_eps: cfg.rms_norm_eps,
            rope: RopeKind::Sectioned(vec![
                count,
                image(cfg.head_dim / 4),
                image(cfg.head_dim / 4),
            ]),
            max_position_embeddings: cfg.max_position_embeddings,
            qk_norm: Some(QkNorm::HalvesBeforeRope {
                q: ["q_norm", "q_norm_hw"],
                k: ["k_norm", "k_norm_hw"],
            }),
            layer_windows: vec![None; cfg.num_hidden_layers],
            tie_word_embeddings: self.tie_word_embeddings,
            quantization_config: self.quantization_config.clone(),
            ..Default::default()
        }
    }
}

struct NeoTower {
    patches: Conv2d,
    cells: Conv2d,
    inv_freq: Tensor,
}

impl NeoTower {
    #[allow(clippy::cast_precision_loss)]
    fn new(cfg: &SenseNovaVisionConfig, hidden_size: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let (patch, half) = (cfg.patch_size, cfg.hidden_size / 2);
        let every = |stride| Conv2dConfig {
            stride,
            ..Default::default()
        };
        let inv_freq = (0..half)
            .step_by(2)
            .map(|i| 1. / cfg.rope_theta_vision.powf(i as f32 / half as f32))
            .collect::<Vec<_>>();
        Ok(Self {
            patches: conv2d(
                cfg.num_channels,
                cfg.hidden_size,
                patch,
                every(patch),
                vb.pp(PATCHES),
            )?,
            cells: conv2d(
                cfg.hidden_size,
                hidden_size,
                MERGE,
                every(MERGE),
                vb.pp(CELLS),
            )?,
            inv_freq: Tensor::from_vec(inv_freq, (1, half / 2), vb.device())?,
        })
    }

    // adjacent pairs, the first half of the features by column and the second by row
    fn rotate(&self, xs: &Tensor, (rows, cols): (usize, usize)) -> Result<Tensor> {
        let device = xs.device();
        let index =
            |len: usize| Tensor::arange(0u32, u32::try_from(len)?, device)?.to_dtype(DType::F32);
        let half = self.inv_freq.dim(1)?;
        let angles = |len| index(len)?.unsqueeze(1)?.broadcast_mul(&self.inv_freq);
        let by_col = angles(cols)?
            .unsqueeze(0)?
            .broadcast_as((rows, cols, half))?;
        let by_row = angles(rows)?
            .unsqueeze(1)?
            .broadcast_as((rows, cols, half))?;
        let angles = Tensor::cat(&[by_col, by_row], D::Minus1)?.reshape((rows * cols, 2 * half))?;
        let pairs = xs.reshape((rows * cols, 2 * half, 2))?;
        let (a, b) = (
            pairs.narrow(2, 0, 1)?.squeeze(2)?,
            pairs.narrow(2, 1, 1)?.squeeze(2)?,
        );
        let (cos, sin) = (angles.cos()?, angles.sin()?);
        let turned = [
            ((&a * &cos)? - (&b * &sin)?)?,
            ((&a * &sin)? + (&b * &cos)?)?,
        ];
        Tensor::stack(&turned, 2)?.reshape((rows * cols, 4 * half))
    }
}

impl ImageTower for NeoTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let weight = self.patches.weight();
        let pixels = image
            .pixels
            .unsqueeze(0)?
            .to_device(weight.device())?
            .to_dtype(weight.dtype())?;
        let (rows, cols) = image.grid;
        let patches = Activation::Gelu.forward(&self.patches.forward(&pixels)?)?;
        // (1, features, rows, cols) -> (patches, features)
        let patches = patches.flatten_from(2)?.squeeze(0)?.t()?;
        let patches = self
            .rotate(&patches.to_dtype(DType::F32)?, image.grid)?
            .to_dtype(weight.dtype())?;
        let patches = patches.t()?.reshape((1, (), rows, cols))?;
        let cells = self.cells.forward(&patches)?;
        cells.flatten_from(2)?.squeeze(0)?.t()?.contiguous()
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(TOWER).pp(PATCHES).add(&self.patches);
        uvb.pp(TOWER).pp(CELLS).add(&self.cells);
        uvb.to_safetensors()
    }
}

pub fn load(
    cfg: &SenseNovaU1Config,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = NeoTower::new(
        &cfg.vision_config,
        cfg.llm_config.hidden_size,
        tower_vb.pp(TOWER),
    )?;
    let text = CausalLm::new_inner(
        &cfg.decoder_spec(),
        vb.pp(TEXT),
        vb.pp(LM_HEAD),
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    let names = ImageTextNames {
        model: MODEL,
        text: TEXT,
        image_token: cfg.image_token_id,
    };
    Ok(ImageTextModel::new(names, Box::new(tower), text)
        .with_position_planes(POSITION_PLANES)
        .with_bidirectional_images())
}
