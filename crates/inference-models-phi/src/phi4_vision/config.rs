use crate::{phi3, serde_default_fn, vision::siglip::SiglipVisionConfig};

// `google/siglip2-so400m-patch16-naflex`, whose name is all a config says of either
serde_default_fn!(usize, default_patch_size, 16);
serde_default_fn!(usize, default_positions_per_side, 16);
serde_default_fn!(f64, default_layer_norm_eps, 1e-6);
serde_default_fn!(usize, default_min_num_patches, 256);
serde_default_fn!(usize, default_max_num_patches, 3600);

const RGB: usize = 3;
/// Features are the next to last hidden states.
pub const SKIPPED_LAYERS: usize = 1;

#[derive(Debug, Clone, inference_json::FromJson)]
struct VisionConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default = "default_patch_size")]
    patch_size: usize,
    #[serde(default = "default_positions_per_side")]
    positions_per_side: usize,
    #[serde(default = "default_layer_norm_eps")]
    layer_norm_eps: f64,
}

/// Phi-3's own config with the tower's beside it.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Phi4VisionConfig {
    #[serde(flatten)]
    pub text: phi3::Config,
    vision_config: VisionConfig,
    #[serde(default = "default_min_num_patches")]
    pub min_num_patches: usize,
    #[serde(default = "default_max_num_patches")]
    pub max_num_patches: usize,
}

impl Phi4VisionConfig {
    pub fn tower(&self) -> SiglipVisionConfig {
        let vision = &self.vision_config;
        SiglipVisionConfig {
            hidden_size: vision.hidden_size,
            intermediate_size: vision.intermediate_size,
            num_hidden_layers: vision.num_hidden_layers,
            num_attention_heads: vision.num_attention_heads,
            num_channels: RGB,
            image_size: vision.positions_per_side * vision.patch_size,
            patch_size: vision.patch_size,
            layer_norm_eps: vision.layer_norm_eps,
            ..Default::default()
        }
    }
}
