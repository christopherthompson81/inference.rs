//! Pictures and pairs of film frames cut into the patches of Qwen3-VL's processors: merge cell by merge cell, a temporal
//! patch deep.

use image::{DynamicImage, RgbImage};
use inference_tensor::Tensor;

use super::{
    image_prompt::{PixelDefaults, PreparedFrame, PreparedImage, PromptToken, rgb_tensor},
    preprocessor_config::PreProcessorConfig,
};

const RGB: usize = 3;
const VISION_START: &str = "<|vision_start|>";
const VISION_END: &str = "<|vision_end|>";

#[derive(Clone, Copy, Debug)]
pub struct PatchCells {
    /// What stands for each merged cell in the prompt.
    pub token: PromptToken,
    pub patch_size: usize,
    pub merge: usize,
    /// The frames of a temporal patch.
    pub frames: usize,
}

impl PatchCells {
    /// The pixels across a merged cell, which a picture's sides are whole multiples of.
    pub fn cell(&self) -> usize {
        self.patch_size * self.merge
    }

    fn grid(&self, rgb: &RgbImage) -> (usize, usize) {
        let patches = |side: u32| side as usize / self.patch_size;
        (patches(rgb.height()), patches(rgb.width()))
    }

    fn patches(
        &self,
        rgb: &RgbImage,
        config: &PreProcessorConfig,
        defaults: &PixelDefaults,
    ) -> anyhow::Result<Tensor> {
        let (patch, merge) = (self.patch_size, self.merge);
        let (rows, columns) = self.grid(rgb);
        // (cell row, cell column, row in cell, column in cell, channel, y, x)
        Ok(rgb_tensor(rgb, config, defaults)?
            .reshape(&[
                RGB,
                rows / merge,
                merge,
                patch,
                columns / merge,
                merge,
                patch,
            ])?
            .permute(vec![1, 4, 2, 5, 0, 3, 6])?
            .reshape((rows * columns, RGB, patch * patch))?)
    }

    fn seen(&self, patches: &[Tensor], grid: (usize, usize)) -> anyhow::Result<PreparedImage> {
        let count = grid.0 * grid.1 / (self.merge * self.merge);
        Ok(PreparedImage {
            pixels: Tensor::stack(patches, 2)?.flatten_from(1)?,
            grid: grid.into(),
            tokens: vec![self.token; count],
        })
    }

    /// A still, which is every frame of its temporal patch.
    pub fn still(
        &self,
        rgb: &RgbImage,
        config: &PreProcessorConfig,
        defaults: &PixelDefaults,
    ) -> anyhow::Result<PreparedImage> {
        let patches = vec![self.patches(rgb, config, defaults)?; self.frames];
        self.seen(&patches, self.grid(rgb))
    }

    /// A film's temporal patches, each between vision markers behind the middle of its `seconds`; the last frame fills
    /// up the last of them.
    pub fn film(
        &self,
        frames: &[DynamicImage],
        seconds: &dyn Fn(usize) -> f64,
        resized: &dyn Fn(&DynamicImage) -> anyhow::Result<RgbImage>,
        config: &PreProcessorConfig,
        defaults: &PixelDefaults,
    ) -> anyhow::Result<Vec<PreparedFrame>> {
        let mut runs = Vec::new();
        for (run, frames) in frames.chunks(self.frames).enumerate() {
            let mut patches = Vec::with_capacity(self.frames);
            let mut grid = (0, 0);
            for frame in frames {
                let rgb = resized(frame)?;
                grid = self.grid(&rgb);
                patches.push(self.patches(&rgb, config, defaults)?);
            }
            let last = patches[frames.len() - 1].clone();
            patches.resize(self.frames, last);
            let mut image = self.seen(&patches, grid)?;
            image.tokens.insert(0, PromptToken::Text(VISION_START));
            image.tokens.push(PromptToken::Text(VISION_END));
            let first = run * self.frames;
            let middle = (seconds(first) + seconds(first + frames.len() - 1)) / 2.0;
            runs.push(PreparedFrame {
                caption: format!("<{middle:.1} seconds>"),
                image,
            });
        }
        Ok(runs)
    }
}
