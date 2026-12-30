//! Sarashina2-Vision (`Sarashina2VisionForCausalLM`): Qwen2-VL's tower and merger, a layer norm, and Llama.

use std::sync::Arc;

use inference_quant::{Comm, ShardedVarBuilder};
use inference_tensor::{
    Device, Result, Tensor,
    nn::{LayerNorm, Module},
};

use crate::{
    decoder::{CausalLm, DecoderSpec},
    layers::{Activation, Llama3RopeConfig, layer_norm},
    llama,
    media_inputs::image_prompt::PromptImage,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        image_text::{ImageTextModel, ImageTextNames, ImageTower},
        qwen2_vl::{Qwen2VLVisionModel, VisionConfig},
    },
};

pub mod inputs_processor;

pub const MODEL: &str = "Sarashina2-Vision";
pub(crate) const TEXT: &str = "llm.model";
pub(crate) const LM_HEAD: &str = "llm.lm_head";
const TOWER: &str = "visual";
const NORM: &str = "norm";
const NORM_EPS: f64 = 1e-5;

// the published text config leaves out what `LlamaConfig` defaults to
serde_default_fn!(usize, default_hidden_size, 4096);
serde_default_fn!(usize, default_intermediate_size, 11008);
serde_default_fn!(usize, default_num_layers, 32);
serde_default_fn!(usize, default_num_heads, 32);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(Activation, default_hidden_act, Activation::Silu);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    pub rope_scaling: Option<Llama3RopeConfig>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl TextConfig {
    pub fn llama(&self) -> llama::Config {
        llama::Config {
            hidden_act: self.hidden_act,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            vocab_size: self.vocab_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads.unwrap_or(self.num_attention_heads),
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            max_position_embeddings: self.max_position_embeddings,
            rope_scaling: self.rope_scaling.clone(),
            quantization_config: None,
            tie_word_embeddings: self.tie_word_embeddings,
            head_dim: self.head_dim,
            attention_bias: false,
        }
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Sarashina2VisionConfig {
    pub text_config: TextConfig,
    pub vision_config: VisionConfig,
    pub image_token_index: u32,
    /// From a GGUF pair, which has no processor config.
    pub image_mean: Option<[f64; 3]>,
    pub image_std: Option<[f64; 3]>,
}

impl Sarashina2VisionConfig {
    pub fn decoder_spec(&self) -> DecoderSpec {
        self.text_config.llama().decoder_spec()
    }
}

struct SarashinaTower {
    encoder: Qwen2VLVisionModel,
    /// None from a GGUF pair, whose converter leaves it out.
    norm: Option<LayerNorm>,
    device: Device,
}

impl SarashinaTower {
    fn new(cfg: &VisionConfig, vb: &ShardedVarBuilder, comm: &Arc<Comm>) -> Result<Self> {
        let norm = vb.pp(NORM);
        Ok(Self {
            encoder: Qwen2VLVisionModel::new(cfg, vb.pp(TOWER), comm)?,
            norm: norm
                .contains_tensor("weight")
                .then(|| layer_norm(cfg.hidden_size, NORM_EPS, norm))
                .transpose()?,
            device: vb.device().clone(),
        })
    }
}

impl ImageTower for SarashinaTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let side = |side| u32::try_from(side).map_err(inference_tensor::Error::wrap);
        let (rows, columns) = image.grid.whole;
        let grid = [1, side(rows)?, side(columns)?];
        let grid = Tensor::new(&[grid], &Device::Cpu)?;
        let features = self
            .encoder
            .forward(&image.pixels.to_device(&self.device)?, &grid)?;
        match &self.norm {
            Some(norm) => norm.forward(&features),
            None => Ok(features),
        }
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(TOWER).extend(self.encoder.residual_tensors());
        if let Some(norm) = &self.norm {
            uvb.pp(NORM).add(norm);
        }
        uvb.to_safetensors()
    }
}

pub fn load(
    cfg: &Sarashina2VisionConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let comm = normal_loading_metadata.mapper.get_comm_for(0)?;
    let tower = SarashinaTower::new(&cfg.vision_config, &tower_vb, &comm)?;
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
    };
    Ok(ImageTextModel::new(names, Box::new(tower), text))
}
