//! What the Qwen2.5-Omni and Qwen3-Omni thinkers share: their checkpoints' names, and the budgets of their prompts.

use inference_nn::vision::omni::inputs::VideoPixels;

pub(crate) const TEXT: &str = "thinker.model";
pub(crate) const VISION_TOWER: &str = "thinker.visual";
pub(crate) const AUDIO_TOWER: &str = "thinker.audio_tower";
pub(crate) const LM_HEAD: &str = "thinker.lm_head";
pub(crate) const SAMPLE_RATE: u32 = 16_000;
pub(crate) const IMAGE_PIXELS: (usize, usize) = (3136, 12_845_056);
// a video frame's budget, in merged patches
const VIDEO_FRAME_TOKENS: (usize, usize) = (128, 768);
// the authors' budget for a whole video, which a long one's frames share
const VIDEO_TOKENS: f64 = 128_000. * 0.9;
const VIDEO_FRAME_SLACK: f64 = 1.05;

/// The video budget of a model whose tokens are `side` pixels wide and high.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn video_pixels(side: usize) -> VideoPixels {
    let token = side.pow(2);
    let (min, max) = VIDEO_FRAME_TOKENS;
    VideoPixels {
        min: min * token,
        max: max * token,
        total: VIDEO_TOKENS * token as f64,
        slack: VIDEO_FRAME_SLACK,
    }
}
