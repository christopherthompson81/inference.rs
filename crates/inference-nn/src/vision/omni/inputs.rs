//! An omni model's prompts: each media placeholder's run of tokens, a video's interleaved with its own sound, and the
//! positions of all of them.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::{any::Any, sync::Arc};

use image::{DynamicImage, GenericImageView};
use inference_audio::AudioInput;
use inference_tensor::{Device, Tensor};
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::gdn::RecurrentBatchKind;
use crate::media_inputs::{
    audio_prompt::mono_clip,
    image_prompt::{PixelDefaults, resized_rgb, unusable_image},
    media::MultimodalPromptLayout,
    preprocessor_config::PreProcessorConfig,
    processor::{
        InputProcessorOutput, InputsHost, InputsProcessorValidationError, MediaSequence,
        MultimodalInputsProcessor,
    },
    video::VideoInput,
    vision_common::{
        active_mm_item_range, finalize_vision_inputs, image_tokens_within, normalize_rgb_chw,
        patchify_spatial_merge_group, validate_media_dimensions,
    },
};
use crate::paged_attention::{
    PagedAttentionMeta,
    block_hash::{MultimodalAttentionPolicy, MultimodalKind},
};
use crate::vision::mrope::PromptPlanes;
use crate::vision::qwen2_vl::smart_resize;

use super::{OmniArgs, OmniClip, OmniVisual};

const PLANES: usize = 3;
const RGB: usize = 3;
const MAX_BYTE: f64 = 255.0;
const SECONDS_A_MINUTE: u64 = 60;

/// How a video's tokens and those of its sound alternate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interleave {
    /// By stretches of this many temporal positions, the start tokens sharing a position and the end tokens another.
    Stretches(u32),
    /// By token, the earlier position first.
    Tokens,
}

/// How a prompt writes a video out.
#[derive(Clone, Copy, Debug)]
pub enum VideoPrompt {
    /// The model takes none.
    Unsupported,
    /// As one run, the tokens of its sound among it.
    Run(Interleave),
    /// Each grid between its own vision tokens, the time it shows before it and its stretch of the sound behind.
    Stamped(StampedVideo),
    /// Each grid behind the time it shows, a separator between them.
    Separated(SeparatedVideo),
}

/// The tokens around a video's grids. The template's own vision tokens around the placeholder make way for them.
#[derive(Clone, Copy, Debug)]
pub struct StampedVideo {
    pub video_start: u32,
    pub video_end: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    /// The tokens a second of sound encodes to.
    pub audio_tokens_per_second: f64,
}

/// The special tokens around a video's grids, which the processor writes and the template does not.
#[derive(Clone, Copy, Debug)]
pub struct SeparatedVideo {
    pub start: &'static str,
    pub separator: &'static str,
    pub end: &'static str,
}

/// The special tokens around an image's and a clip's run, where the template leaves them to the processor.
#[derive(Clone, Copy, Debug)]
pub struct MediaBrackets {
    pub image: [&'static str; 2],
    pub audio: [&'static str; 2],
}

/// An image or a frame grid's patches, `(patches, features)`, and their `(t, h, w)` grid.
pub type FramePatches = (Tensor, [u32; 3]);

/// A model's own way from frames to patches.
pub trait FrameReader: Send + Sync {
    fn image(&self, image: &DynamicImage) -> anyhow::Result<FramePatches>;
    /// The tokens of the longest image it makes; `None` for no limit.
    fn longest_image_tokens(&self) -> Option<usize>;
    /// The patches of a video, and the second each of its grids shows.
    fn video(&self, video: &VideoInput) -> anyhow::Result<(FramePatches, Vec<f64>)>;
}

/// Where a prompt's media stand among the decoder's positions.
#[derive(Clone, Copy, Debug)]
pub enum MediaPositions {
    /// On planes of time, row and column, a video's grids this many temporal positions apart.
    Planes { grid_step: f64 },
    /// Every token is counted.
    Counted,
}

/// The fewest and most pixels of an image.
#[derive(Clone, Copy)]
pub enum PixelLimits {
    /// Where the checkpoint's config of its image processor names none.
    Default((usize, usize)),
    /// Whatever that config names.
    Fixed((usize, usize)),
}

/// How an image's or a frame's pixels are made.
pub enum OmniPixels {
    /// As Qwen2-VL's image processor makes them, by the checkpoint's own config of it.
    Preprocessor {
        defaults: PixelDefaults,
        limits: PixelLimits,
        video: VideoPixels,
    },
    /// PyTorch's plain bilinear interpolation, whatever the checkpoint's config of an image processor says.
    Interpolated {
        mean: [f64; 3],
        std: [f64; 3],
        limits: (usize, usize),
        video: VideoPixels,
    },
    Own(Box<dyn FrameReader>),
}

/// The pixels each frame of a video may have.
#[derive(Clone, Copy, Debug)]
pub struct VideoPixels {
    pub min: usize,
    pub max: usize,
    /// What a whole video may have, which a long one's frames share.
    pub total: f64,
    /// How far above `min` the limit of a long video's frames stays.
    pub slack: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct OmniTokens {
    pub image: u32,
    pub video: u32,
    pub audio: u32,
    /// Around the sound of a video, for a model that hears it.
    pub sound_ends: Option<[u32; 2]>,
}

#[derive(Clone, Copy, Debug)]
pub struct PatchShape {
    pub patch: usize,
    pub merge: usize,
    pub temporal: usize,
}

pub type ClipFeatures = Box<dyn Fn(&[f32]) -> anyhow::Result<OmniClip> + Send + Sync>;
// each item's `(start, length)` in the prompt
type Runs = Vec<(usize, usize)>;

/// What sets one omni model's prompts apart.
pub struct OmniSpec {
    pub model: &'static str,
    pub tokens: OmniTokens,
    pub shape: PatchShape,
    pub pixels: OmniPixels,
    pub positions: MediaPositions,
    pub video: VideoPrompt,
    pub brackets: Option<MediaBrackets>,
    pub sample_rate: u32,
    /// The log-mel and token count of a clip at `sample_rate`.
    pub clip: ClipFeatures,
}

/// A prompt's tokens and positions as they are laid out.
#[derive(Default)]
struct Layout {
    ids: Vec<u32>,
    planes: [Vec<u32>; PLANES],
    // one past the last piece's largest position, where the next piece starts
    next: u32,
}

impl Layout {
    fn push(&mut self, id: u32, position: [u32; PLANES]) {
        self.ids.push(id);
        for (plane, position) in self.planes.iter_mut().zip(position) {
            plane.push(position);
        }
    }

    fn text(&mut self, id: u32) {
        self.push(id, [self.next; PLANES]);
        self.next += 1;
    }

    fn run(&mut self, id: u32, positions: &[[u32; PLANES]]) {
        for &position in positions {
            self.push(id, position);
        }
        if let Some(last) = positions.iter().flatten().max() {
            self.next = last + 1;
        }
    }

    // takes the last token back if it is `id`
    fn untext(&mut self, id: u32) {
        if self.ids.pop_if(|last| *last == id).is_some() {
            self.planes.iter_mut().for_each(|plane| {
                plane.pop();
            });
            self.next -= 1;
        }
    }

    // one past every position, where decoding goes on
    fn end(&self) -> u32 {
        self.planes
            .iter()
            .flatten()
            .max()
            .map_or(0, |last| last + 1)
    }
}

// the token ranges of ascending temporal `positions` that fall in each stretch after `start`
fn stretches(positions: &[[u32; PLANES]], start: u32, length: u32) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut from = 0;
    for (i, position) in positions.iter().enumerate() {
        if position[0] - start >= (ranges.len() as u32 + 1) * length {
            ranges.push(from..i);
            from = i;
        }
    }
    ranges.push(from..positions.len());
    ranges
}

impl OmniSpec {
    // the tokens of one grid of a visual
    fn grid_tokens(&self, visual: &OmniVisual) -> usize {
        visual.grid[1] as usize * visual.grid[2] as usize / self.shape.merge.pow(2)
    }

    fn visual_positions(&self, visual: &OmniVisual, start: u32) -> Vec<[u32; PLANES]> {
        let [t, h, w] = visual.grid.map(|side| side as usize);
        let (rows, columns) = (h / self.shape.merge, w / self.shape.merge);
        let MediaPositions::Planes { grid_step } = self.positions else {
            let count = (t * rows * columns) as u32;
            return (start..start + count).map(|at| [at; PLANES]).collect();
        };
        let mut positions = Vec::with_capacity(t * rows * columns);
        for grid in 0..t {
            let time = (grid as f64 * grid_step) as u32;
            for row in 0..rows as u32 {
                positions
                    .extend((0..columns as u32).map(|c| [start + time, start + row, start + c]));
            }
        }
        positions
    }

    fn stamped_video(&self, layout: &mut Layout, tokens: &StampedVideo, video: &OmniVideo) {
        layout.text(tokens.video_start);
        for (stamp, heard) in video.stamps.iter().zip(&video.heard) {
            stamp.iter().for_each(|&id| layout.text(id));
            layout.text(tokens.vision_start);
            (0..self.grid_tokens(&video.seen)).for_each(|_| layout.text(self.tokens.video));
            layout.text(tokens.vision_end);
            if let Some([sound_start, sound_end]) = self.tokens.sound_ends.filter(|_| *heard > 0) {
                layout.text(sound_start);
                (0..*heard).for_each(|_| layout.text(self.tokens.audio));
                layout.text(sound_end);
            }
        }
        layout.text(tokens.video_end);
    }

    fn separated_video(&self, layout: &mut Layout, video: &OmniVideo) {
        for stamp in &video.stamps {
            stamp.iter().for_each(|&id| layout.text(id));
            (0..self.grid_tokens(&video.seen)).for_each(|_| layout.text(self.tokens.video));
        }
        video.end.iter().for_each(|&id| layout.text(id));
    }

    fn video_with_sound(
        &self,
        layout: &mut Layout,
        interleave: Interleave,
        [audio_start, audio_end]: [u32; 2],
        video: &OmniVisual,
        sound: &OmniClip,
    ) {
        let OmniTokens {
            video: video_id,
            audio: audio_id,
            ..
        } = self.tokens;
        if let Interleave::Stretches(_) = interleave {
            // the vision start token is already there
            layout.push(audio_start, [layout.next.saturating_sub(1); PLANES]);
        } else {
            layout.text(audio_start);
        }
        let start = layout.next;
        let frames = self.visual_positions(video, start);
        let clip = (start..start + sound.tokens as u32)
            .map(|position| [position; PLANES])
            .collect::<Vec<_>>();
        match interleave {
            Interleave::Stretches(length) => {
                let seen = stretches(&frames, start, length);
                let heard = stretches(&clip, start, length);
                for i in 0..seen.len().max(heard.len()) {
                    let seen = seen.get(i).cloned().unwrap_or_default();
                    layout.run(video_id, &frames[seen]);
                    let heard = heard.get(i).cloned().unwrap_or_default();
                    layout.run(audio_id, &clip[heard]);
                }
                layout.push(audio_end, [layout.next; PLANES]);
            }
            Interleave::Tokens => {
                let (mut seen, mut heard) = (0, 0);
                while seen < frames.len() && heard < clip.len() {
                    if frames[seen][0] <= clip[heard][0] {
                        layout.run(video_id, &frames[seen..=seen]);
                        seen += 1;
                    } else {
                        layout.run(audio_id, &clip[heard..=heard]);
                        heard += 1;
                    }
                }
                layout.run(video_id, &frames[seen..]);
                layout.run(audio_id, &clip[heard..]);
                layout.text(audio_end);
            }
        }
    }

    fn miscounted(
        &self,
        kind: MultimodalKind,
        ids: &[u32],
        token: u32,
        items: usize,
    ) -> anyhow::Error {
        let placeholders = ids.iter().filter(|&&id| id == token).count();
        InputsProcessorValidationError(format!(
            "a {} prompt has {placeholders} {kind:?} placeholders for {items} inputs",
            self.model
        ))
        .into()
    }

    /// The prompt with each placeholder's run in its place, and where each medium's items lie.
    fn lay_out(&self, ids: &[u32], media: &Media) -> anyhow::Result<(Layout, [Runs; 3])> {
        let mut layout = Layout::default();
        let (mut images, mut videos, mut clips) = (Vec::new(), Vec::new(), Vec::new());
        let mut ids_left = ids.iter().copied().peekable();
        while let Some(id) = ids_left.next() {
            let start = layout.ids.len();
            if id == self.tokens.image {
                let Some(image) = media.images.get(images.len()) else {
                    return Err(self.miscounted(
                        MultimodalKind::Image,
                        ids,
                        id,
                        media.images.len(),
                    ));
                };
                let ends = media.image_ends.as_ref();
                ends.iter()
                    .flat_map(|ends| &ends[0])
                    .for_each(|&id| layout.text(id));
                let start = layout.ids.len();
                let positions = self.visual_positions(image, layout.next);
                layout.run(id, &positions);
                images.push((start, layout.ids.len() - start));
                ends.iter()
                    .flat_map(|ends| &ends[1])
                    .for_each(|&id| layout.text(id));
            } else if id == self.tokens.video {
                let Some(video) = media.videos.get(videos.len()) else {
                    return Err(self.miscounted(
                        MultimodalKind::Video,
                        ids,
                        id,
                        media.videos.len(),
                    ));
                };
                let mut start = start;
                match (
                    &self.video,
                    video.sound.as_ref().zip(self.tokens.sound_ends),
                ) {
                    (VideoPrompt::Stamped(tokens), _) => {
                        layout.untext(tokens.vision_start);
                        ids_left.next_if_eq(&tokens.vision_end);
                        start = layout.ids.len();
                        self.stamped_video(&mut layout, tokens, video);
                    }
                    (VideoPrompt::Separated(_), _) => self.separated_video(&mut layout, video),
                    (VideoPrompt::Run(interleave), Some((sound, ends))) => {
                        self.video_with_sound(&mut layout, *interleave, ends, &video.seen, sound);
                    }
                    (VideoPrompt::Run(_) | VideoPrompt::Unsupported, _) => {
                        let positions = self.visual_positions(&video.seen, layout.next);
                        layout.run(id, &positions);
                    }
                }
                videos.push((start, layout.ids.len() - start));
            } else if id == self.tokens.audio {
                let Some(clip) = media.clips.get(clips.len()) else {
                    return Err(self.miscounted(MultimodalKind::Audio, ids, id, media.clips.len()));
                };
                let ends = media.clip_ends.as_ref();
                ends.iter()
                    .flat_map(|ends| &ends[0])
                    .for_each(|&id| layout.text(id));
                clips.push((layout.ids.len(), clip.tokens));
                (0..clip.tokens).for_each(|_| layout.text(id));
                ends.iter()
                    .flat_map(|ends| &ends[1])
                    .for_each(|&id| layout.text(id));
            } else {
                layout.text(id);
            }
        }
        for (kind, token, placed, items) in [
            (
                MultimodalKind::Image,
                self.tokens.image,
                images.len(),
                media.images.len(),
            ),
            (
                MultimodalKind::Video,
                self.tokens.video,
                videos.len(),
                media.videos.len(),
            ),
            (
                MultimodalKind::Audio,
                self.tokens.audio,
                clips.len(),
                media.clips.len(),
            ),
        ] {
            if placed != items {
                return Err(self.miscounted(kind, ids, token, items));
            }
        }
        Ok((layout, [images, videos, clips]))
    }

    // frames cut into `(patches, 3 * temporal * patch * patch)`, the last one repeated to fill its grid
    fn patches(
        &self,
        frames: &[DynamicImage],
        config: &PreProcessorConfig,
        (min_pixels, max_pixels): (usize, usize),
        hash: u64,
    ) -> anyhow::Result<OmniVisual> {
        let PatchShape {
            patch,
            merge,
            temporal,
        } = self.shape;
        let Some(first) = frames.first() else {
            return Err(InputsProcessorValidationError(format!(
                "{} cannot read a video without frames",
                self.model
            ))
            .into());
        };
        let factor = patch * merge;
        let (width, height) = first.dimensions();
        let mut sides = (height as usize, width as usize);
        match self.pixels {
            OmniPixels::Preprocessor { .. } => validate_media_dimensions(frames, true)?,
            OmniPixels::Interpolated { .. } => {
                validate_media_dimensions(frames, false)?;
                // the short side of an image smaller than a token grows to one
                let (short, long) = (sides.0.min(sides.1), sides.0.max(sides.1));
                if short < factor {
                    let grown = |side| {
                        if side == short {
                            factor
                        } else {
                            long * factor / short
                        }
                    };
                    sides = (grown(sides.0), grown(sides.1));
                }
            }
            OmniPixels::Own(_) => unreachable!("such a model cuts its own patches"),
        }
        let (height, width) = smart_resize(sides, factor, min_pixels..=max_pixels)
            .map_err(|_| unusable_image(self.model, first))?;
        let planes = frames
            .iter()
            .map(|frame| match &self.pixels {
                OmniPixels::Preprocessor { defaults, .. } => {
                    let frame = resized_rgb(frame, (height, width), config, defaults)?;
                    let mean = config.image_mean.unwrap_or(defaults.mean);
                    let std = config.image_std.unwrap_or(defaults.std);
                    Ok(normalize_rgb_chw(&frame, mean, std))
                }
                OmniPixels::Interpolated { mean, std, .. } => {
                    Ok(interpolated(frame, (height, width), mean, std))
                }
                OmniPixels::Own(_) => unreachable!("such a model cuts its own patches"),
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let mut patches =
            Vec::with_capacity(planes.len().next_multiple_of(temporal) * planes[0].len());
        for grid in planes.chunks(temporal) {
            let last = &grid[grid.len() - 1];
            let grid = (0..temporal)
                .map(|i| grid.get(i).unwrap_or(last).as_slice())
                .collect::<Vec<_>>();
            patches.extend(patchify_spatial_merge_group(
                &grid, height, width, patch, merge,
            ));
        }
        let grid = [
            planes.len().div_ceil(temporal),
            height / patch,
            width / patch,
        ]
        .map(|side| side as u32);
        let width = RGB * temporal * patch * patch;
        Ok(OmniVisual {
            patches: Tensor::from_vec(patches, ((), width), &Device::Cpu)?,
            grid,
            hash,
        })
    }

    // a frame's pixel budget, which a long video's frames divide
    fn video_pixels(&self, pixels: &VideoPixels, frames: usize) -> (usize, usize) {
        let VideoPixels {
            min,
            max,
            total,
            slack,
        } = *pixels;
        let share = total / frames.max(1) as f64 * self.shape.temporal as f64;
        (
            min,
            max.min(share as usize).max((min as f64 * slack) as usize),
        )
    }

    /// A video's frames and sound, with what its prompt says between them.
    fn video(
        &self,
        video: &VideoInput,
        config: &PreProcessorConfig,
        tokenizer: Option<&Tokenizer>,
    ) -> anyhow::Result<OmniVideo> {
        if matches!(self.video, VideoPrompt::Unsupported) {
            return Err(
                InputsProcessorValidationError(format!("{} takes no videos", self.model)).into(),
            );
        }
        let hash = video_hash(video);
        let (seen, times) = match &self.pixels {
            OmniPixels::Own(reader) => {
                let ((patches, grid), times) = reader.video(video)?;
                let seen = OmniVisual {
                    patches,
                    grid,
                    hash,
                };
                (seen, times)
            }
            OmniPixels::Preprocessor { video: pixels, .. }
            | OmniPixels::Interpolated { video: pixels, .. } => {
                let pixels = self.video_pixels(pixels, video.frames.len());
                let seen = self.patches(&video.frames, config, pixels, hash)?;
                let times = video.timestamps_secs().into_iter();
                (seen, times.step_by(self.shape.temporal).collect())
            }
        };
        if let VideoPrompt::Separated(tokens) = &self.video {
            let ids = |text: &str| self.ids_of(text, tokenizer);
            let stamps = times.iter().enumerate().map(|(grid, secs)| {
                let before = if grid == 0 {
                    tokens.start
                } else {
                    tokens.separator
                };
                ids(&format!("{before}Time: {secs:.2}s"))
            });
            return Ok(OmniVideo {
                seen,
                sound: None,
                stamps: stamps.collect::<anyhow::Result<_>>()?,
                heard: Vec::new(),
                end: ids(tokens.end)?,
            });
        }
        let sound = video
            .audio
            .as_ref()
            .filter(|_| self.tokens.sound_ends.is_some());
        let mut sound = sound.map(|sound| self.heard(sound, hash)).transpose()?;
        let (mut stamps, mut heard) = (Vec::new(), Vec::new());
        if let VideoPrompt::Stamped(tokens) = &self.video {
            for &start in &times {
                stamps.push(self.stamp(start, tokenizer)?);
            }
            let starts = times.into_iter();
            let times = video.timestamps_secs();
            // a frame lasts until the next one, the last as long as the first
            let frame_secs = times.get(1).map_or(1.0, |second| second - times[0]);
            let end = times.last().map(|last| last + frame_secs);
            let total = sound.as_ref().map_or(0, |sound| sound.tokens);
            let mut from = 0;
            for end in starts.skip(1).chain(end) {
                let to = ((end * tokens.audio_tokens_per_second) as usize).clamp(from, total);
                heard.push(to - from);
                from = to;
            }
            // what sounds after the last frame is left out
            sound = sound.map(|sound| OmniClip {
                tokens: from,
                ..sound
            });
        }
        Ok(OmniVideo {
            seen,
            sound: sound.filter(|sound| sound.tokens > 0),
            stamps,
            heard,
            end: Vec::new(),
        })
    }

    // `minutes:seconds`
    fn stamp(&self, secs: f64, tokenizer: Option<&Tokenizer>) -> anyhow::Result<Vec<u32>> {
        let secs = secs as u64;
        let (minutes, secs) = (secs / SECONDS_A_MINUTE, secs % SECONDS_A_MINUTE);
        self.ids_of(&format!("{minutes:02}:{secs:02}"), tokenizer)
    }

    fn ids_of(&self, text: &str, tokenizer: Option<&Tokenizer>) -> anyhow::Result<Vec<u32>> {
        let tokenizer = tokenizer
            .ok_or_else(|| anyhow::anyhow!("{} needs its tokenizer for media", self.model))?;
        let encoding = tokenizer.encode(text, false).map_err(anyhow::Error::msg)?;
        Ok(encoding.get_ids().to_vec())
    }

    fn heard(&self, audio: &AudioInput, hash: u64) -> anyhow::Result<OmniClip> {
        let mut clip = (self.clip)(&mono_clip(audio, self.sample_rate)?)?;
        clip.hash = hash;
        if clip.tokens == 0 {
            return Err(InputsProcessorValidationError(format!(
                "{} cannot hear a clip this short",
                self.model
            ))
            .into());
        }
        Ok(clip)
    }

    fn image_pixels(&self, config: &PreProcessorConfig) -> (usize, usize) {
        let side = |given: Option<usize>, edge: &str, default| {
            let size = config.size.as_ref().and_then(|size| size.get(edge));
            given.or(size.map(|&edge| edge as usize)).unwrap_or(default)
        };
        match &self.pixels {
            OmniPixels::Preprocessor {
                limits: PixelLimits::Fixed(limits),
                ..
            } => *limits,
            OmniPixels::Preprocessor {
                limits: PixelLimits::Default(limits),
                ..
            } => (
                side(config.min_pixels, "shortest_edge", limits.0),
                side(config.max_pixels, "longest_edge", limits.1),
            ),
            OmniPixels::Interpolated { limits, .. } => *limits,
            OmniPixels::Own(_) => (0, usize::MAX),
        }
    }

    fn preprocess(
        &self,
        seq: &dyn MediaSequence,
        config: &PreProcessorConfig,
        max_edge: Option<u32>,
        tokenizer: Option<&Tokenizer>,
    ) -> anyhow::Result<Media> {
        let pixels = self.image_pixels(config);
        let mm = seq.multimodal();
        let mut images = mm.clone_images().unwrap_or_default();
        if let Some(max_edge) = max_edge {
            images = inference_vision::pad_to_max_edge(&images, max_edge);
        }
        let images = images
            .iter()
            .zip(mm.image_hashes().unwrap_or_default())
            .map(|(image, &hash)| match &self.pixels {
                OmniPixels::Own(reader) => {
                    let (patches, grid) = reader.image(image)?;
                    Ok(OmniVisual {
                        patches,
                        grid,
                        hash,
                    })
                }
                _ => self.patches(std::slice::from_ref(image), config, pixels, hash),
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let videos = mm.videos().unwrap_or_default().iter();
        let videos = videos.map(|video| self.video(video, config, tokenizer));
        let videos = videos.collect::<anyhow::Result<Vec<_>>>()?;
        let clips = mm.audios().unwrap_or_default().iter();
        let clips = clips
            .zip(mm.audio_hashes().unwrap_or_default())
            .map(|(audio, &hash)| self.heard(audio, hash))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let ends = |ends: [&str; 2]| -> anyhow::Result<_> {
            Ok([
                self.ids_of(ends[0], tokenizer)?,
                self.ids_of(ends[1], tokenizer)?,
            ])
        };
        let ends = |names: Option<[&str; 2]>| names.map(ends).transpose();
        Ok(Media {
            images,
            videos,
            clips,
            image_ends: ends(self.brackets.map(|brackets| brackets.image))?,
            clip_ends: ends(self.brackets.map(|brackets| brackets.audio))?,
            layout: Layout::default(),
        })
    }
}

fn interpolated(
    image: &DynamicImage,
    size: (usize, usize),
    mean: &[f64; 3],
    std: &[f64; 3],
) -> Vec<f32> {
    let (rgb, sides) = (image.to_rgb8(), (image.height(), image.width()));
    let sides = (sides.0 as usize, sides.1 as usize);
    let planes = (0..RGB)
        .flat_map(|channel| rgb.as_raw().iter().skip(channel).step_by(RGB))
        .map(|&value| f32::from(value))
        .collect::<Vec<_>>();
    let mut resized = inference_vision::bilinear_resize_planar(&planes, RGB, sides, size);
    for (plane, (mean, std)) in resized
        .chunks_exact_mut(size.0 * size.1)
        .zip(mean.iter().zip(std))
    {
        for value in plane {
            *value = ((f64::from(*value) / MAX_BYTE - mean) / std) as f32;
        }
    }
    resized
}

fn video_hash(video: &VideoInput) -> u64 {
    let mut hasher = DefaultHasher::new();
    video.frame_hashes().hash(&mut hasher);
    if let Some(audio) = &video.audio {
        audio.sample_rate.hash(&mut hasher);
        audio.channels.hash(&mut hasher);
        audio
            .samples
            .iter()
            .for_each(|s| s.to_bits().hash(&mut hasher));
    }
    hasher.finish()
}

struct OmniVideo {
    seen: OmniVisual,
    sound: Option<OmniClip>,
    /// What the prompt says before each grid.
    stamps: Vec<Vec<u32>>,
    /// The tokens of the sound behind each grid.
    heard: Vec<usize>,
    /// What the prompt says after the last grid.
    end: Vec<u32>,
}

/// A sequence's media, preprocessed, and its prompt laid out around them.
struct Media {
    images: Vec<OmniVisual>,
    videos: Vec<OmniVideo>,
    clips: Vec<OmniClip>,
    // the tokens before and after an image's run, and a clip's
    image_ends: Option<[Vec<u32>; 2]>,
    clip_ends: Option<[Vec<u32>; 2]>,
    layout: Layout,
}

pub struct OmniInputsProcessor {
    pub spec: OmniSpec,
    pub max_edge: Option<u32>,
}

impl OmniInputsProcessor {
    /// The tokens of the longest image these settings let through; `None` for no limit.
    pub fn longest_image_tokens(&self, config: &PreProcessorConfig) -> Option<usize> {
        if let OmniPixels::Own(reader) = &self.spec.pixels {
            return reader.longest_image_tokens();
        }
        let factor = self.spec.shape.patch * self.spec.shape.merge;
        let (_, max_pixels) = self.spec.image_pixels(config);
        Some(image_tokens_within(
            max_pixels / factor.pow(2),
            factor,
            self.max_edge,
        ))
    }

    // once per sequence, before any of its media is cached or dropped
    fn expand_prompt(
        &self,
        tokenizer: Option<&Tokenizer>,
        seq: &mut dyn MediaSequence,
        config: Option<&Arc<dyn Any>>,
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        let has_media = seq.has_images() || seq.has_videos() || seq.has_audios();
        if !has_media || seq.multimodal().has_changed_prompt {
            return Ok(());
        }
        let config = config
            .and_then(|config| config.downcast_ref::<PreProcessorConfig>())
            .ok_or_else(|| anyhow::anyhow!("{} needs its PreProcessorConfig", self.spec.model))?;
        let mut media = self
            .spec
            .preprocess(&*seq, config, self.max_edge, tokenizer)?;
        let (layout, [images, videos, clips]) = self.spec.lay_out(seq.get_toks(), &media)?;
        let ids = layout.ids.clone();
        media.layout = layout;

        let mut features = MultimodalPromptLayout::default();
        let hashes = |visuals: &mut dyn Iterator<Item = u64>| visuals.collect::<Vec<_>>();
        for (kind, ranges, hashes) in [
            (
                MultimodalKind::Image,
                images,
                hashes(&mut media.images.iter().map(|image| image.hash)),
            ),
            (
                MultimodalKind::Video,
                videos,
                hashes(&mut media.videos.iter().map(|video| video.seen.hash)),
            ),
            (
                MultimodalKind::Audio,
                clips,
                hashes(&mut media.clips.iter().map(|clip| clip.hash)),
            ),
        ] {
            features.extend_ranges(&ranges, &hashes, kind, MultimodalAttentionPolicy::Causal);
        }
        seq.set_mm_features(features.into_features());
        let has_prefill_toks = seq.has_prefill_toks();
        seq.set_toks_and_reallocate(ids.clone(), paged_attn_metadata);
        if has_prefill_toks {
            seq.set_prefill_toks(ids);
        }
        let mm = seq.multimodal_mut();
        mm.mrope_position_delta =
            Some(i64::from(media.layout.end()) - media.layout.ids.len() as i64);
        mm.cached_media = Some(Arc::new(media));
        mm.has_changed_prompt = true;
        Ok(())
    }

    fn media(&self, seq: &dyn MediaSequence) -> anyhow::Result<Option<Arc<Media>>> {
        let mm = seq.multimodal();
        if !mm.has_changed_prompt {
            return Ok(None);
        }
        let media = mm.cached_media.clone();
        let media = media.and_then(|media| media.downcast::<Media>().ok());
        let missing = || anyhow::anyhow!("a {} prompt lost its media", self.spec.model);
        media.map(Some).ok_or_else(missing)
    }

    // the media whose tokens this step holds, in prompt order
    fn active(seq: &dyn MediaSequence, media: &Media, args: &mut OmniArgs) {
        let range = |kind, count| active_mm_item_range(seq, kind, count);
        let images = range(MultimodalKind::Image, media.images.len());
        let videos = range(MultimodalKind::Video, media.videos.len());
        let clips = range(MultimodalKind::Audio, media.clips.len());
        for feature in seq.mm_features() {
            let item = feature.item_range.start;
            match feature.kind {
                MultimodalKind::Image if images.contains(&item) => {
                    args.images.push(media.images[item].clone());
                }
                MultimodalKind::Video if videos.contains(&item) => {
                    let video = &media.videos[item];
                    args.videos.push(video.seen.clone());
                    args.audio.extend(video.sound.clone());
                }
                MultimodalKind::Audio if clips.contains(&item) => {
                    args.audio.push(media.clips[item].clone());
                }
                _ => {}
            }
        }
    }

    /// The positions of the step's tokens.
    fn step_positions(
        &self,
        seqs: &[&mut dyn MediaSequence],
        device: &Device,
    ) -> anyhow::Result<PromptPlanes> {
        let mut parts = Vec::with_capacity(seqs.len());
        for seq in seqs {
            let len = seq.whole_prompt_toks().len();
            let query = seq
                .active_prompt_query_range()
                .unwrap_or(seq.prefix_cache_len().min(len)..len);
            let media = self.media(&**seq)?;
            let delta = seq.multimodal().mrope_position_delta.unwrap_or(0);
            let tokens = query.len();
            let part = (0..PLANES)
                .flat_map(|plane| {
                    let media = media.as_deref();
                    query.clone().map(move |i| {
                        // answered tokens a preempted sequence reads again follow the laid out prompt
                        let laid_out = media.and_then(|media| media.layout.planes[plane].get(i));
                        laid_out.copied().unwrap_or((i as i64 + delta) as u32)
                    })
                })
                .collect::<Vec<_>>();
            parts.push(Tensor::from_vec(part, (PLANES, tokens), &Device::Cpu)?);
        }
        Ok(PromptPlanes::new(&parts, device)?)
    }
}

impl MultimodalInputsProcessor for OmniInputsProcessor {
    fn retain_prefix_cached_images(&self) -> bool {
        true
    }

    fn prepare_for_paged_prompt_planning(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        _device: &Device,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        for seq in input_seqs {
            self.expand_prompt(
                tokenizer.as_deref(),
                &mut **seq,
                other_config.as_ref(),
                paged_attn_metadata.as_deref_mut(),
            )?;
        }
        Ok(())
    }

    fn process_inputs(
        &self,
        host: &dyn InputsHost,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        is_prompt: bool,
        device: &Device,
        no_kv_cache: bool,
        last_n_context_len: Option<(usize, usize)>,
        return_raw_logits: bool,
        sliding_window: Option<usize>,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<PagedAttentionMeta>,
        mapper: Option<&dyn DeviceMapper>,
    ) -> anyhow::Result<InputProcessorOutput> {
        if no_kv_cache {
            anyhow::bail!("{} must have a kv cache.", self.spec.model);
        }
        let mut args = OmniArgs::default();
        if is_prompt {
            for seq in input_seqs.iter_mut() {
                self.expand_prompt(
                    tokenizer.as_deref(),
                    &mut **seq,
                    other_config.as_ref(),
                    paged_attn_metadata.as_mut(),
                )?;
                if let Some(media) = self.media(&**seq)? {
                    Self::active(&**seq, &media, &mut args);
                }
            }
            if let MediaPositions::Planes { .. } = self.spec.positions {
                args.positions = Some(self.step_positions(input_seqs, device)?);
            }
        }
        let deltas = input_seqs
            .iter()
            .map(|seq| seq.multimodal().mrope_position_delta.unwrap_or(0))
            .collect::<Vec<_>>();
        let kind = if is_prompt {
            RecurrentBatchKind::Prefill
        } else {
            RecurrentBatchKind::Decode
        };
        finalize_vision_inputs(
            host,
            input_seqs,
            is_prompt,
            device,
            no_kv_cache,
            last_n_context_len,
            return_raw_logits,
            sliding_window,
            paged_attn_metadata.as_mut(),
            mapper,
            &[],
            args,
            kind,
            Some(&deltas),
        )
    }
}
