//! Janus Pro's understanding side (`JanusForConditionalGeneration`): a SigLIP tower and an MLP aligner in front of
//! Llama. The VQ model and the generation heads are left in the checkpoint.

use inference_nn::loaders::refuse_original_janus;
use inference_quant::ShardedVarBuilder;
use inference_tensor::{
    Device, Result, Tensor,
    nn::{Linear, Module},
};

use crate::{
    attention::AttentionMask,
    decoder::{CausalLm, DecoderSpec},
    layers::{Activation, linear},
    llama,
    media_inputs::image_prompt::PromptImage,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        image_text::{ImageTextModel, ImageTextNames, ImageTower},
        siglip::{SiglipVisionConfig, SiglipVisionTransformer},
    },
};

pub mod inputs_processor;

pub const MODEL: &str = "Janus Pro";
pub(crate) const TEXT: &str = "model.language_model";
pub(crate) const LM_HEAD: &str = "lm_head";
const TOWER: &str = "model.vision_model";
const ALIGNER: &str = "model.aligner";
const OUTPUT_PROJECTION: &str = "projection_layer";

serde_default_fn!(f64, default_mlp_ratio, 4.0);
serde_default_fn!(usize, default_num_channels, 3);
serde_default_fn!(f64, default_layer_norm_eps, 1e-6);
serde_default_fn!(Activation, default_hidden_act, Activation::Gelu);
serde_default_fn!(usize, default_depth, 2);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct JanusVisionConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_mlp_ratio")]
    pub mlp_ratio: f64,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    pub image_size: usize,
    pub patch_size: usize,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    pub projection_dim: usize,
    /// Linear layers of the aligner.
    #[serde(default = "default_depth")]
    pub depth: usize,
}

impl JanusVisionConfig {
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    #[allow(clippy::cast_sign_loss)]
    fn siglip(&self) -> SiglipVisionConfig {
        SiglipVisionConfig {
            hidden_size: self.hidden_size,
            intermediate_size: (self.hidden_size as f64 * self.mlp_ratio) as usize,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_channels: self.num_channels,
            image_size: self.image_size,
            patch_size: self.patch_size,
            hidden_act: self.hidden_act,
            layer_norm_eps: self.layer_norm_eps,
            output_projection: OUTPUT_PROJECTION.to_string(),
        }
    }

    pub(crate) fn num_patches(&self) -> usize {
        (self.image_size / self.patch_size).pow(2)
    }

    pub(crate) fn intermediate_size(&self) -> usize {
        self.siglip().intermediate_size
    }

    pub(crate) fn weight_elems(&self) -> usize {
        let projection = self.projection_dim;
        let aligner =
            (self.hidden_size + 1) * projection + (self.depth - 1) * (projection + 1) * projection;
        self.siglip().weight_elems() + aligner
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct JanusProConfig {
    pub text_config: llama::Config,
    pub vision_config: JanusVisionConfig,
    pub image_token_id: u32,
}

impl JanusProConfig {
    pub fn from_json(json: &str) -> serde_json::Result<Self> {
        refuse_original_janus(json).map_err(serde::de::Error::custom)?;
        serde_json::from_str(json)
    }

    pub fn decoder_spec(&self) -> DecoderSpec {
        self.text_config.decoder_spec()
    }
}

struct JanusTower {
    encoder: SiglipVisionTransformer,
    aligner: Vec<Linear>,
    activation: Activation,
    device: Device,
}

impl JanusTower {
    fn new(cfg: &JanusVisionConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let layers = vb.pp(ALIGNER);
        let width = cfg.projection_dim;
        let mut aligner = vec![linear(cfg.hidden_size, width, layers.pp("fc1"))?];
        for layer in 1..cfg.depth {
            let vb = layers.pp("hidden_layers").pp(layer - 1);
            aligner.push(linear(width, width, vb)?);
        }
        Ok(Self {
            encoder: SiglipVisionTransformer::new(&cfg.siglip(), vb.pp(TOWER))?,
            aligner,
            activation: cfg.hidden_act,
            device: vb.device().clone(),
        })
    }
}

impl ImageTower for JanusTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let pixels = image
            .pixels
            .unsqueeze(0)?
            .to_device(&self.device)?
            .to_dtype(self.encoder.dtype())?;
        let features = self.encoder.forward(&pixels, &AttentionMask::None, None)?;
        let mut features = self.aligner[0].forward(&features.squeeze(0)?)?;
        for layer in &self.aligner[1..] {
            features = layer.forward(&self.activation.forward(&features)?)?;
        }
        Ok(features)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(TOWER).extend(self.encoder.residual_tensors());
        let aligner = uvb.pp(ALIGNER);
        aligner.pp("fc1").add(&self.aligner[0]);
        for (i, layer) in self.aligner[1..].iter().enumerate() {
            aligner.pp("hidden_layers").pp(i).add(layer);
        }
        uvb.to_safetensors()
    }
}

pub fn load(
    cfg: &JanusProConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel> {
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = JanusTower::new(&cfg.vision_config, &tower_vb)?;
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
