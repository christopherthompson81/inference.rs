use inference_nn::decoder::internlm::{self, Layout};
use inference_tensor::Result;
use serde_json::Value;

use crate::{qwen2, qwen3, qwen3_moe, serde_default_fn};

serde_default_fn!(bool, default_true, true);
serde_default_fn!(f64, default_eps, 1e-6);
serde_default_fn!(f64, default_downsample_ratio, 0.5);
serde_default_fn!(usize, default_min_tiles, 1);
serde_default_fn!(usize, default_max_tiles, 12);

/// One side of a square, which the Transformers layout writes twice.
#[derive(Debug, Clone, inference_json::FromJson)]
#[serde(untagged)]
pub enum Side {
    One(usize),
    Both([usize; 2]),
}

impl Side {
    pub fn get(&self) -> usize {
        match self {
            Self::One(side) | Self::Both([side, _]) => *side,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, inference_json::FromJson)]
#[serde(rename_all = "snake_case")]
pub enum VitNormType {
    #[default]
    LayerNorm,
    /// the 6B tower's
    RmsNorm,
}

/// InternViT, under the keys of the published repositories or of Transformers.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct InternVitConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub patch_size: Side,
    pub image_size: Side,
    #[serde(default = "default_eps")]
    pub layer_norm_eps: f64,
    #[serde(default)]
    pub norm_type: VitNormType,
    #[serde(default, alias = "use_qk_norm")]
    pub qk_normalization: bool,
    #[serde(default = "default_true", alias = "attention_bias")]
    pub qkv_bias: bool,
}

impl InternVitConfig {
    pub fn patches_per_side(&self) -> usize {
        self.image_size.get() / self.patch_size.get()
    }

    pub fn weight_elems(&self) -> usize {
        let hidden = self.hidden_size;
        let layer = 4 * hidden * hidden + 2 * hidden * self.intermediate_size;
        let patch = 3 * self.patch_size.get().pow(2);
        self.num_hidden_layers * layer + (patch + self.patches_per_side().pow(2)) * hidden
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct InternVlConfig {
    pub vision_config: InternVitConfig,
    #[serde(alias = "text_config")]
    llm_config: Value,
    #[serde(default)]
    quantization_config: Option<Value>,
    /// The Transformers layout's; the published repositories leave it to the tokenizer.
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default = "default_downsample_ratio")]
    pub downsample_ratio: f64,
    #[serde(default = "default_min_tiles")]
    pub min_dynamic_patch: usize,
    #[serde(default = "default_max_tiles")]
    pub max_dynamic_patch: usize,
    #[serde(default = "default_true")]
    pub use_thumbnail: bool,
}

/// The text model `llm_config` describes.
#[derive(Debug, Clone)]
pub enum InternVlText {
    Qwen2(qwen2::Config),
    Qwen3(qwen3::Config),
    Qwen3Moe(qwen3_moe::Config),
    InternLm(internlm::Config, Layout),
}

impl InternVlConfig {
    pub fn text(&self) -> Result<InternVlText> {
        let mut config = self.llm_config.clone();
        if let (Some(quantization), Some(config)) =
            (&self.quantization_config, config.as_object_mut())
        {
            config
                .entry("quantization_config")
                .or_insert_with(|| quantization.clone());
        }
        let json = config.to_string();
        let internlm = |layout| {
            internlm::Config::from_json(&json).map(|config| InternVlText::InternLm(config, layout))
        };
        let text = match config["model_type"].as_str().unwrap_or_default() {
            "qwen2" => qwen2::Config::from_json(&json).map(InternVlText::Qwen2),
            "qwen3" => qwen3::Config::from_json(&json).map(InternVlText::Qwen3),
            "qwen3_moe" => qwen3_moe::Config::from_json(&json).map(InternVlText::Qwen3Moe),
            "internlm2" => internlm(Layout::InternLm2),
            "internlm3" => internlm(Layout::Llama),
            other => {
                inference_tensor::bail!("InternVL with a `{other}` text model is not supported")
            }
        };
        text.map_err(inference_tensor::Error::wrap)
    }

    /// Patches a token spans on each side.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn merge(&self) -> usize {
        (1. / self.downsample_ratio).round() as usize
    }

    pub fn tokens_per_tile(&self) -> usize {
        (self.vision_config.patches_per_side() / self.merge()).pow(2)
    }
}
