use inference_nn::vision::siglip::SiglipVisionConfig;
use inference_quant::QuantizedConfig;

use crate::{qwen3_5::TextConfig, serde_default_fn};

serde_default_fn!(usize, default_insert_layer_id, 6);
serde_default_fn!(u32, default_image_token_id, 248_056);
serde_default_fn!(usize, default_scale_resolution, 448);
serde_default_fn!(usize, default_max_slice_nums, 9);

/// The patches one image token stands for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, inference_json::FromJson)]
pub enum DownsampleMode {
    #[default]
    #[serde(rename = "16x")]
    Sixteen,
    /// Without the merger inside the tower.
    #[serde(rename = "4x")]
    Four,
}

impl DownsampleMode {
    /// The patches along one side of a token.
    pub fn side(self) -> usize {
        match self {
            Self::Sixteen => 4,
            Self::Four => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, inference_json::FromJson)]
#[serde(rename_all = "snake_case")]
pub enum MropeMode {
    /// An image's tokens take their row and column on it, and a slice's theirs on the whole image.
    Canvas,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MiniCpmVConfig {
    pub text_config: TextConfig,
    pub vision_config: SiglipVisionConfig,
    /// The tower's layer the merger inside it follows.
    #[serde(default = "default_insert_layer_id")]
    pub insert_layer_id: usize,
    #[serde(default)]
    pub downsample_mode: DownsampleMode,
    #[serde(default)]
    pub mrope_mode: Option<MropeMode>,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default)]
    pub video_token_id: Option<u32>,
    /// The line break, which a canvas's positions tell apart.
    #[serde(default)]
    pub newline_id: Option<u32>,
    /// The side of a slice, and its most slices, where the preprocessor config gives none.
    #[serde(default = "default_scale_resolution")]
    pub scale_resolution: usize,
    #[serde(default = "default_max_slice_nums")]
    pub max_slice_nums: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
    #[serde(default, rename = "_inference_mtp")]
    pub mtp: bool,
    #[serde(default, rename = "_inference_mtp_checkpoint")]
    pub mtp_checkpoint: Option<String>,
}

const MERGED_PATCHES: usize = 4;

impl MiniCpmVConfig {
    /// The token that stands for a video, in the generation whose frames are laid out as images are.
    pub fn video_token(&self) -> Option<u32> {
        self.mrope_mode.and(self.video_token_id)
    }

    /// The width of the merger's first linear inside the tower.
    pub fn window_intermediate_size(&self) -> usize {
        MERGED_PATCHES * self.vision_config.intermediate_size
    }

    pub fn tower_elems(&self) -> usize {
        let hidden = self.vision_config.hidden_size;
        let merged = MERGED_PATCHES * hidden;
        let window = 4 * hidden * hidden + self.window_intermediate_size() * (merged + hidden);
        let projector = merged * (merged + self.text_config.hidden_size);
        self.vision_config.weight_elems() + window + projector
    }

    /// The most values the tower holds at once: an image's slices are encoded together.
    pub fn tower_act_elems(&self) -> usize {
        let patches = (self.scale_resolution / self.vision_config.patch_size).pow(2);
        2 * self.max_slice_nums * patches * self.vision_config.intermediate_size
    }
}
