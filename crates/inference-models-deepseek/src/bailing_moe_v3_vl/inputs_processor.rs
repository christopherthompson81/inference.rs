use image::{DynamicImage, RgbImage};
use inference_tensor::Tensor;
use inference_vision::{PilFilter, cv_resize_cubic};

use crate::media_inputs::{
    image_prompt::{
        ImageGrid, ImagePrompt, PixelDefaults, PreparedFrame, PreparedImage, PromptPositions,
        PromptToken, fitted_cells, resized_rgb, rgb_tensor, unusable_image,
    },
    preprocessor_config::PreProcessorConfig,
    video::{VideoFrameSampling, VideoInput},
};
use crate::vision::image_text::token_runs;

use super::{BailingMoeV3VlConfig, MODEL};

/// What the prompt's planes add to every position, as an image near the prompt's start has rows and columns below 0.
pub const POSITION_ORIGIN: u32 = 1 << 16;
pub(crate) const MAX_PIXELS: usize = 2048 * 2048;
const MIN_PIXELS: usize = 64 * 64;
const MAX_ASPECT_RATIO: usize = 200;
const RGB: usize = 3;
const MAX_VIDEO_FRAMES: usize = 32;
// of a frame
const VIDEO_MIN_PIXELS: usize = 43008;
const VIDEO_LEAST_MAX_PIXELS: usize = 45158;
// of a whole video, whose frames count by pairs
const VIDEO_TOTAL_PIXELS: usize = 4_718_592;
const VISION_START: &str = "<|vision_start|>";
const VISION_END: &str = "<|vision_end|>";
pub(crate) const VIDEO_SAMPLING: VideoFrameSampling = VideoFrameSampling::Stepped {
    fps: 2.0,
    step: 1,
    max_frames: MAX_VIDEO_FRAMES,
};
// "\n" as byte-level BPE writes it
const NEWLINE: &str = "\u{10a}";
const PIXELS: PixelDefaults = PixelDefaults {
    mean: [0.48145466, 0.4578275, 0.40821073],
    std: [0.26862954, 0.26130258, 0.27577711],
    filter: PilFilter::Bicubic,
};

pub struct LingImagePrompt {
    image_token: u32,
    video_token: Option<u32>,
    patch_size: usize,
    merge: usize,
    frames: usize,
}

impl LingImagePrompt {
    pub fn new(cfg: &BailingMoeV3VlConfig) -> Self {
        Self {
            image_token: cfg.image_token_id,
            video_token: cfg.video_token_id,
            patch_size: cfg.vision_config.patch_size,
            merge: cfg.vision_config.spatial_merge_size,
            frames: cfg.vision_config.temporal_patch_size,
        }
    }

    /// The patches of a picture whose sides are whole cells, cell by cell.
    fn patches(&self, rgb: &RgbImage, config: &PreProcessorConfig) -> anyhow::Result<Tensor> {
        let (patch, merge) = (self.patch_size, self.merge);
        let (rows, columns) = self.grid(rgb);
        // (cell row, cell column, row in cell, column in cell, channel, y, x)
        Ok(rgb_tensor(rgb, config, &PIXELS)?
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

    fn grid(&self, rgb: &RgbImage) -> (usize, usize) {
        let patches = |side: u32| side as usize / self.patch_size;
        (patches(rgb.height()), patches(rgb.width()))
    }

    /// The tower's input for one temporal patch, whose frames are `patches`.
    fn seen(&self, patches: &[Tensor], grid: (usize, usize)) -> anyhow::Result<PreparedImage> {
        let count = grid.0 * grid.1 / (self.merge * self.merge);
        Ok(PreparedImage {
            pixels: Tensor::stack(patches, 2)?.flatten_from(1)?,
            grid: grid.into(),
            tokens: vec![self.placeholder(); count],
        })
    }

    fn check_sides(image: &DynamicImage) -> anyhow::Result<(usize, usize)> {
        let (height, width) = (image.height() as usize, image.width() as usize);
        if height.min(width) == 0 || height.max(width) > MAX_ASPECT_RATIO * height.min(width) {
            return Err(unusable_image(MODEL, image));
        }
        Ok((height, width))
    }
}

/// When each of a video's sampled frames is, taken as evenly spread from its start.
#[allow(clippy::cast_precision_loss)]
fn frame_seconds(video: &VideoInput) -> impl Fn(usize) -> f64 {
    let spacing = video.total_num_frames as f64 / video.fps / video.frames.len() as f64;
    move |frame| frame as f64 * spacing
}

/// `(height, width)` to the nearest multiples of `factor`, scaled to have between `min` and `max` pixels.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[allow(clippy::cast_precision_loss)]
fn smart_resize(
    (height, width): (usize, usize),
    factor: usize,
    min: usize,
    max: usize,
) -> (usize, usize) {
    let nearest = |side: usize| (side as f64 / factor as f64).round_ties_even() as usize * factor;
    let (h, w) = (nearest(height), nearest(width));
    let area = (height * width) as f64;
    if h * w > max {
        let shrink = (area / max as f64).sqrt();
        let side = |side: usize| (side as f64 / shrink / factor as f64).floor() as usize * factor;
        (side(height).max(factor), side(width).max(factor))
    } else if h * w < min {
        let grow = (min as f64 / area).sqrt();
        let side = |side: usize| (side as f64 * grow / factor as f64).ceil() as usize * factor;
        (side(height), side(width))
    } else {
        (h, w)
    }
}

impl ImagePrompt for LingImagePrompt {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn placeholder(&self) -> PromptToken {
        PromptToken::Id(self.image_token)
    }

    // the text counts up through all three planes; an image keeps the position of its first token as its frame and centers
    // its rows and columns on it
    #[allow(clippy::cast_possible_truncation)]
    fn positions(&self, ids: &[u32], grids: &[ImageGrid]) -> Option<PromptPositions> {
        let mut planes = vec![Vec::new(); 3];
        let mut next = POSITION_ORIGIN;
        let mut read = 0;
        let mut runs = token_runs(ids, self.image_token);
        if let Some(video_token) = self.video_token {
            runs.extend(token_runs(ids, video_token));
            runs.sort_by_key(|run| run.start);
        }
        // images the prefix cache served may be gone, and their positions with them
        let gone = runs.len().saturating_sub(grids.len());
        for (i, run) in runs.into_iter().enumerate() {
            let text = (run.start - read) as u32;
            planes
                .iter_mut()
                .for_each(|plane| plane.extend(next..next + text));
            next += text;
            let grid = i.checked_sub(gone).and_then(|i| grids.get(i));
            let Some(grid) = grid else {
                planes
                    .iter_mut()
                    .for_each(|plane| plane.resize(run.end, next));
                next += 1;
                read = run.end;
                continue;
            };
            let (rows, columns) = grid.whole;
            let (rows, columns) = ((rows / self.merge) as u32, (columns / self.merge) as u32);
            for row in 0..rows {
                for column in 0..columns {
                    planes[0].push(next);
                    planes[1].push(next + row - (rows - 1) / 2);
                    planes[2].push(next + column - (columns - 1) / 2);
                }
            }
            next += 1;
            read = run.end;
        }
        let text = (ids.len() - read) as u32;
        planes
            .iter_mut()
            .for_each(|plane| plane.extend(next..next + text));
        Some(PromptPositions {
            planes,
            next: (next + text - POSITION_ORIGIN) as usize,
        })
    }

    fn video_placeholder(&self) -> Option<PromptToken> {
        self.video_token.map(PromptToken::Id)
    }

    fn after_marker(&self) -> Vec<PromptToken> {
        vec![PromptToken::Text(NEWLINE)]
    }

    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage> {
        let size = smart_resize(
            Self::check_sides(image)?,
            self.patch_size * self.merge,
            config.min_pixels.unwrap_or(MIN_PIXELS),
            config.max_pixels.unwrap_or(MAX_PIXELS),
        );
        let rgb = resized_rgb(image, size, config, &PIXELS)?;
        // a still image is every frame of its temporal patch
        let patches = vec![self.patches(&rgb, config)?; self.frames];
        self.seen(&patches, self.grid(&rgb))
    }

    fn prepare_video(
        &self,
        video: &VideoInput,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<Vec<PreparedFrame>> {
        let Some(first) = video.frames.first() else {
            return Ok(Vec::new());
        };
        let sides = Self::check_sides(first)?;
        let max_pixels = VIDEO_TOTAL_PIXELS * self.frames / video.frames.len();
        let limits = (VIDEO_MIN_PIXELS, max_pixels.max(VIDEO_LEAST_MAX_PIXELS));
        let (height, width) = fitted_cells(sides, self.patch_size * self.merge, limits);
        let (new_width, new_height) = (u32::try_from(width)?, u32::try_from(height)?);
        let resized = |frame: &DynamicImage| -> anyhow::Result<RgbImage> {
            let (own_height, own_width) = Self::check_sides(frame)?;
            let rgb = frame.to_rgb8();
            let size = (own_width, own_height);
            let pixels = cv_resize_cubic(rgb.as_raw(), RGB, size, (width, height));
            Ok(RgbImage::from_raw(new_width, new_height, pixels)
                .expect("the buffer holds width * height pixels"))
        };
        let seconds = frame_seconds(video);
        let mut runs = Vec::new();
        for (run, frames) in video.frames.chunks(self.frames).enumerate() {
            let patches = frames
                .iter()
                .map(|frame| self.patches(&resized(frame)?, config));
            let mut patches = patches.collect::<anyhow::Result<Vec<_>>>()?;
            let last = patches[frames.len() - 1].clone();
            patches.resize(self.frames, last);
            let grid = (height / self.patch_size, width / self.patch_size);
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

#[cfg(test)]
mod tests {
    use super::*;

    const IMAGE: u32 = 9;

    #[test]
    fn resizes_as_the_published_processor() {
        let resized = |size| smart_resize(size, 32, MIN_PIXELS, MAX_PIXELS);
        assert_eq!(resized((480, 640)), (480, 640));
        assert_eq!(resized((3000, 4000)), (1760, 2336));
        assert_eq!(resized((20, 30)), (64, 96));
        assert_eq!(resized((80, 112)), (64, 128));
    }

    #[test]
    fn an_images_rows_and_columns_center_on_its_frame() {
        let prompt = LingImagePrompt {
            image_token: IMAGE,
            video_token: None,
            patch_size: 16,
            merge: 2,
            frames: 2,
        };
        let ids = [1, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, 2, 3];
        let PromptPositions { planes, next } = prompt.positions(&ids, &[(4, 6).into()]).unwrap();
        let planes: Vec<Vec<i64>> = planes
            .iter()
            .map(|plane| {
                plane
                    .iter()
                    .map(|&p| i64::from(p) - i64::from(POSITION_ORIGIN))
                    .collect()
            })
            .collect();
        assert_eq!(planes[0], [0, 1, 1, 1, 1, 1, 1, 2, 3]);
        assert_eq!(planes[1], [0, 1, 1, 1, 2, 2, 2, 2, 3]);
        assert_eq!(planes[2], [0, 0, 1, 2, 0, 1, 2, 2, 3]);
        assert_eq!(next, 4);
    }
}
