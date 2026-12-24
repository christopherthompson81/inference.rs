//! The Qwen omni thinkers' prompts: each media placeholder's run of tokens, a video's interleaved with its own sound,
//! and the time-aligned M-RoPE positions of all of them.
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
    image_prompt::{PixelDefaults, resized_rgb},
    media::MultimodalPromptLayout,
    preprocessor_config::PreProcessorConfig,
    processor::{
        InputProcessorOutput, InputsHost, InputsProcessorValidationError, MediaSequence,
        MultimodalInputsProcessor,
    },
    video::VideoInput,
    vision_common::{
        active_mm_item_range, finalize_vision_inputs, normalize_rgb_chw,
        patchify_spatial_merge_group,
    },
};
use crate::paged_attention::{
    PagedAttentionMeta,
    block_hash::{MultimodalAttentionPolicy, MultimodalKind},
};
use crate::qwen2vl::inputs_processor::validate_qwen_media_dimensions;
use crate::vision::qwen2_vl::smart_resize;

use super::{OmniArgs, OmniClip, OmniVisual};

pub(crate) const SAMPLE_RATE: u32 = 16_000;
pub(crate) const HOP_LENGTH: usize = 160;
pub(crate) const N_FFT: usize = 400;
const PLANES: usize = 3;
const RGB: usize = 3;
const DEFAULT_IMAGE_PIXELS: (usize, usize) = (3136, 12_845_056);
// a video frame's budget, in merged patches
const VIDEO_FRAME_TOKENS: (usize, usize) = (128, 768);
// the authors' budget for a whole video, which a long one's frames share
const VIDEO_TOKENS: f64 = 128_000. * 0.9;
const VIDEO_FRAME_SLACK: f64 = 1.05;

/// How a video's tokens and those of its sound alternate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interleave {
    /// By stretches of this many temporal positions, the start tokens sharing a position and the end tokens another.
    Stretches(u32),
    /// By token, the earlier position first.
    Tokens,
}

#[derive(Clone, Copy, Debug)]
pub struct OmniTokens {
    pub image: u32,
    pub video: u32,
    pub audio: u32,
    pub audio_start: u32,
    pub audio_end: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct PatchShape {
    pub patch: usize,
    pub merge: usize,
    pub temporal: usize,
}

type ClipFeatures = Box<dyn Fn(&[f32]) -> anyhow::Result<OmniClip> + Send + Sync>;
// each item's `(start, length)` in the prompt
type Runs = Vec<(usize, usize)>;

/// What sets one omni model's prompts apart.
pub struct OmniSpec {
    pub model: &'static str,
    pub tokens: OmniTokens,
    pub shape: PatchShape,
    pub pixels: PixelDefaults,
    /// The temporal positions between a video's grids.
    pub grid_step: f64,
    pub interleave: Interleave,
    /// A 16 kHz clip's log-mel and token count.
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
    fn visual_positions(&self, visual: &OmniVisual, start: u32) -> Vec<[u32; PLANES]> {
        let [t, h, w] = visual.grid.map(|side| side as usize);
        let (rows, columns) = (h / self.shape.merge, w / self.shape.merge);
        let mut positions = Vec::with_capacity(t * rows * columns);
        for grid in 0..t {
            let time = (grid as f64 * self.grid_step) as u32;
            for row in 0..rows as u32 {
                positions
                    .extend((0..columns as u32).map(|c| [start + time, start + row, start + c]));
            }
        }
        positions
    }

    fn video_with_sound(&self, layout: &mut Layout, video: &OmniVisual, sound: &OmniClip) {
        let OmniTokens {
            video: video_id,
            audio: audio_id,
            audio_start,
            audio_end,
            ..
        } = self.tokens;
        if let Interleave::Stretches(_) = self.interleave {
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
        match self.interleave {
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
        for &id in ids {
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
                let positions = self.visual_positions(image, layout.next);
                layout.run(id, &positions);
                images.push((start, layout.ids.len() - start));
            } else if id == self.tokens.video {
                let Some((video, sound)) = media.videos.get(videos.len()) else {
                    return Err(self.miscounted(
                        MultimodalKind::Video,
                        ids,
                        id,
                        media.videos.len(),
                    ));
                };
                match sound {
                    Some(sound) => self.video_with_sound(&mut layout, video, sound),
                    None => {
                        let positions = self.visual_positions(video, layout.next);
                        layout.run(id, &positions);
                    }
                }
                videos.push((start, layout.ids.len() - start));
            } else if id == self.tokens.audio {
                let Some(clip) = media.clips.get(clips.len()) else {
                    return Err(self.miscounted(MultimodalKind::Audio, ids, id, media.clips.len()));
                };
                (0..clip.tokens).for_each(|_| layout.text(id));
                clips.push((start, clip.tokens));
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
        let factor = patch * merge;
        validate_qwen_media_dimensions(frames, Some(factor))?;
        let Some(first) = frames.first() else {
            return Err(InputsProcessorValidationError(format!(
                "{} cannot read a video without frames",
                self.model
            ))
            .into());
        };
        let (width, height) = first.dimensions();
        let (height, width) = smart_resize(
            (height as usize, width as usize),
            factor,
            min_pixels..=max_pixels,
            f64::round_ties_even,
        )?;
        let mean = config.image_mean.unwrap_or(self.pixels.mean);
        let std = config.image_std.unwrap_or(self.pixels.std);
        let planes = frames
            .iter()
            .map(|frame| {
                let frame = resized_rgb(frame, (height, width), config, &self.pixels)?;
                Ok(normalize_rgb_chw(&frame, mean, std))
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
    fn video_pixels(&self, frames: usize) -> (usize, usize) {
        let token = (self.shape.patch * self.shape.merge).pow(2);
        let (min, max) = VIDEO_FRAME_TOKENS;
        let (min, max) = (min * token, max * token);
        let share = VIDEO_TOKENS * token as f64 / frames.max(1) as f64 * self.shape.temporal as f64;
        (
            min,
            max.min(share as usize)
                .max((min as f64 * VIDEO_FRAME_SLACK) as usize),
        )
    }

    fn heard(&self, audio: &AudioInput, hash: u64) -> anyhow::Result<OmniClip> {
        let mut clip = (self.clip)(&mono_clip(audio, SAMPLE_RATE)?)?;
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

    fn preprocess(
        &self,
        seq: &dyn MediaSequence,
        config: &PreProcessorConfig,
        max_edge: Option<u32>,
    ) -> anyhow::Result<Media> {
        let side = |given: Option<usize>, edge: &str, default| {
            let size = config.size.as_ref().and_then(|size| size.get(edge));
            given.or(size.map(|&edge| edge as usize)).unwrap_or(default)
        };
        let pixels = (
            side(config.min_pixels, "shortest_edge", DEFAULT_IMAGE_PIXELS.0),
            side(config.max_pixels, "longest_edge", DEFAULT_IMAGE_PIXELS.1),
        );
        let mm = seq.multimodal();
        let mut images = mm.clone_images().unwrap_or_default();
        if let Some(max_edge) = max_edge {
            images = inference_vision::pad_to_max_edge(&images, max_edge);
        }
        let images = images
            .iter()
            .zip(mm.image_hashes().unwrap_or_default())
            .map(|(image, &hash)| self.patches(std::slice::from_ref(image), config, pixels, hash))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let videos = mm.videos().unwrap_or_default().iter().map(|video| {
            let hash = video_hash(video);
            let pixels = self.video_pixels(video.frames.len());
            let seen = self.patches(&video.frames, config, pixels, hash)?;
            let sound = video.audio.as_ref();
            Ok((
                seen,
                sound.map(|sound| self.heard(sound, hash)).transpose()?,
            ))
        });
        let videos = videos.collect::<anyhow::Result<Vec<_>>>()?;
        let clips = mm.audios().unwrap_or_default().iter();
        let clips = clips
            .zip(mm.audio_hashes().unwrap_or_default())
            .map(|(audio, &hash)| self.heard(audio, hash))
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Media {
            images,
            videos,
            clips,
            layout: Layout::default(),
        })
    }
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

/// A sequence's media, preprocessed, and its prompt laid out around them.
struct Media {
    images: Vec<OmniVisual>,
    videos: Vec<(OmniVisual, Option<OmniClip>)>,
    clips: Vec<OmniClip>,
    layout: Layout,
}

pub struct OmniInputsProcessor {
    pub spec: OmniSpec,
    pub max_edge: Option<u32>,
}

impl OmniInputsProcessor {
    // once per sequence, before any of its media is cached or dropped
    fn expand_prompt(
        &self,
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
        let mut media = self.spec.preprocess(&*seq, config, self.max_edge)?;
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
                hashes(&mut media.videos.iter().map(|(video, _)| video.hash)),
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
                    let (video, sound) = &media.videos[item];
                    args.videos.push(video.clone());
                    args.audio.extend(sound.clone());
                }
                MultimodalKind::Audio if clips.contains(&item) => {
                    args.audio.push(media.clips[item].clone());
                }
                _ => {}
            }
        }
    }

    /// `(planes, tokens)` positions of the step's tokens, one sequence after another.
    fn step_positions(
        &self,
        seqs: &[&mut dyn MediaSequence],
        device: &Device,
    ) -> anyhow::Result<Tensor> {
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
        Ok(Tensor::cat(&parts, 1)?.to_device(device)?)
    }
}

impl MultimodalInputsProcessor for OmniInputsProcessor {
    fn retain_prefix_cached_images(&self) -> bool {
        true
    }

    fn prepare_for_paged_prompt_planning(
        &self,
        _tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        _device: &Device,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        for seq in input_seqs {
            self.expand_prompt(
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
        _tokenizer: Option<Arc<Tokenizer>>,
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
                    &mut **seq,
                    other_config.as_ref(),
                    paged_attn_metadata.as_mut(),
                )?;
                if let Some(media) = self.media(&**seq)? {
                    Self::active(&**seq, &media, &mut args);
                }
            }
            args.positions = Some(self.step_positions(input_seqs, device)?);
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
