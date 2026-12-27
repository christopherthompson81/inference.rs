//! Replacing an image model's placeholder tokens with the run of tokens each image's features fill.

use std::{any::Any, sync::Arc};

use image::{DynamicImage, RgbImage};
use inference_tensor::{Device, Tensor};
use inference_vision::{PilFilter, pil_resize};
use tokenizers::Tokenizer;

use super::audio_prompt::{active_clip_range, mono_clips};
use super::media::MultimodalPromptLayout;
use super::preprocessor_config::PreProcessorConfig;
use super::processor::{
    InputProcessorOutput, InputsHost, InputsProcessorValidationError, MediaSequence,
    MultimodalInputsProcessor,
};
use super::video::VideoInput;
use super::vision_common::{
    active_mm_item_range_checked, cached_or_preprocess, finalize_vision_inputs, normalize_rgb_chw,
    video_clip_hash,
};
use crate::device_map::DeviceMapper;
use crate::model::recurrent_batch_kind_for_input;
use crate::paged_attention::{
    PagedAttentionMeta,
    block_hash::{MultiModalFeature, MultimodalAttentionPolicy, MultimodalKind},
};
use crate::prompt_text::{encode_prompt, sequence_prompt};
use crate::vision::mrope::PromptPlanes;

const RGB: usize = 3;
// keeps a frame's features apart from those of an image with the same pixels
const FRAME_HASH_TAG: u64 = 0x7669_6465_6f66_7261;

/// A prompt token by its id, or by its text where only the checkpoint's tokenizer has the id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptToken {
    Id(u32),
    Text(&'static str),
}

impl PromptToken {
    /// `count` of this token between two others.
    pub fn run_between(self, count: usize, [before, after]: [&'static str; 2]) -> Vec<Self> {
        let mut run = vec![self; count + 2];
        run[0] = Self::Text(before);
        run[count + 1] = Self::Text(after);
        run
    }
}

/// How an image falls into patches, all of them `(rows, columns)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGrid {
    /// The patches of the whole image.
    pub whole: (usize, usize),
    pub slices: Option<SliceGrid>,
}

/// The slices a large image is also read as, at a higher resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceGrid {
    pub layout: (usize, usize),
    /// The patches of each.
    pub patches: (usize, usize),
}

impl From<(usize, usize)> for ImageGrid {
    fn from(whole: (usize, usize)) -> Self {
        Self {
            whole,
            slices: None,
        }
    }
}

/// An image as its model's tower takes it.
#[derive(Clone)]
pub struct PromptImage {
    pub pixels: Tensor,
    pub grid: ImageGrid,
    pub hash: u64,
    /// which of its video's frames it is, for a model that [`ImagePrompt::places_frames`]; else 0
    pub frame: usize,
    /// the prompt token its features take the place of
    pub token: u32,
}

/// An image's tower input and the tokens that stand for it in the prompt: its placeholders, and any text around them.
pub struct PreparedImage {
    pub pixels: Tensor,
    pub grid: ImageGrid,
    pub tokens: Vec<PromptToken>,
}

/// One run of a video's tokens: a frame, or the frames its model reads together, and what the prompt says in front.
pub struct PreparedFrame {
    pub caption: String,
    pub image: PreparedImage,
}

/// A clip as its model's encoder takes it, and how many placeholders stand for it.
pub struct PreparedClip {
    pub features: Tensor,
    pub tokens: usize,
}

/// A clip a prompt step encodes.
pub struct PromptClip {
    pub features: Tensor,
    /// the prompt token its embeddings take the place of
    pub token: u32,
}

/// How an image model hears the clips of a prompt.
pub trait ClipPrompt {
    /// The token the chat template writes once per clip.
    fn placeholder(&self) -> PromptToken;
    /// The rate clips are resampled to.
    fn sample_rate(&self) -> u32;
    /// Mono samples as features on the CPU.
    fn prepare(&self, samples: &[f32]) -> anyhow::Result<PreparedClip>;
}

/// A prompt's positions, one plane after another, and the position that follows it.
#[derive(Clone, Debug)]
pub struct PromptPositions {
    pub planes: Vec<Vec<u32>>,
    pub next: usize,
}

/// What an image model adds to the input-processor steps every such model shares.
pub trait ImagePrompt: Send + Sync {
    /// The model name errors carry.
    fn model(&self) -> &'static str;
    /// The token the chat template writes once per image.
    fn placeholder(&self) -> PromptToken;
    /// How an image's tokens attend to one another.
    fn attention(&self) -> MultimodalAttentionPolicy {
        MultimodalAttentionPolicy::Causal
    }
    /// The token the chat template writes once per video, for a model that reads each frame as an image.
    fn video_placeholder(&self) -> Option<PromptToken> {
        None
    }
    /// How the prompt's clips are heard, for a model that hears any.
    fn clips(&self) -> Option<&dyn ClipPrompt> {
        None
    }
    /// What the step needs of the spoken replies among `seqs`, for a model that gives them.
    fn replies(
        &self,
        _seqs: &[&mut dyn MediaSequence],
        _tokenizer: Option<&Tokenizer>,
        _is_prompt: bool,
    ) -> anyhow::Result<Option<Box<dyn Any>>> {
        Ok(None)
    }
    /// The tokens the chat template writes around a video's placeholder, where the frames' own replace them too.
    fn video_markers(&self) -> Option<[&'static str; 2]> {
        None
    }
    /// Whether the tower reads where in its video a frame is, so that equal frames have features of their own.
    fn places_frames(&self) -> bool {
        false
    }
    /// The positions of a whole prompt whose last images and frames have these `grids`, where they are not a running
    /// count.
    fn positions(&self, _ids: &[u32], _grids: &[ImageGrid]) -> Option<PromptPositions> {
        None
    }
    /// Whether `positions` needs the grids of every image, those the prefix cache served too.
    fn positions_need_every_image(&self) -> bool {
        false
    }
    /// What the prompt says after the marker that closes an image, where the chat template leaves it out.
    fn after_marker(&self) -> Vec<PromptToken> {
        Vec::new()
    }
    /// What the prompt says in front of its `index`th image's own tokens.
    fn label(&self, _index: usize, _config: &PreProcessorConfig) -> Vec<PromptToken> {
        Vec::new()
    }
    /// `image` preprocessed on the CPU.
    fn prepare(
        &self,
        image: &DynamicImage,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<PreparedImage>;
    /// The runs of a video, each of as many frames but for the last.
    fn prepare_video(
        &self,
        video: &VideoInput,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<Vec<PreparedFrame>> {
        let frame = |frame| {
            Ok(PreparedFrame {
                caption: String::new(),
                image: self.prepare(frame, config)?,
            })
        };
        video.frames.iter().map(frame).collect()
    }
}

/// The images a prompt step encodes, in prompt order, those of videos behind the others.
#[derive(Default)]
pub struct ImagePromptArgs {
    pub images: Vec<PromptImage>,
    pub clips: Vec<PromptClip>,
    pub positions: Option<PromptPlanes>,
    /// what `ImagePrompt::replies` gave
    pub replies: Option<Box<dyn Any>>,
}

/// How [`resized_rgb`] and [`rgb_tensor`] fill in what a preprocessor config leaves out.
pub struct PixelDefaults {
    pub mean: [f64; 3],
    pub std: [f64; 3],
    pub filter: PilFilter,
}

/// `image` resized to `(height, width)` as Pillow does.
pub fn resized_rgb(
    image: &DynamicImage,
    (height, width): (usize, usize),
    config: &PreProcessorConfig,
    defaults: &PixelDefaults,
) -> anyhow::Result<RgbImage> {
    let filter = config.filter(defaults.filter)?;
    let rgb = image.to_rgb8();
    let size = (rgb.width() as usize, rgb.height() as usize);
    let resized = pil_resize(rgb.as_raw(), RGB, size, (width, height), filter);
    Ok(
        RgbImage::from_raw(u32::try_from(width)?, u32::try_from(height)?, resized)
            .expect("the buffer holds width * height pixels"),
    )
}

/// `rgb` normalized, as `(3, height, width)`.
pub fn rgb_tensor(
    rgb: &RgbImage,
    config: &PreProcessorConfig,
    defaults: &PixelDefaults,
) -> anyhow::Result<Tensor> {
    let (width, height) = (rgb.width() as usize, rgb.height() as usize);
    let pixels = normalize_rgb_chw(
        rgb,
        config.image_mean.unwrap_or(defaults.mean),
        config.image_std.unwrap_or(defaults.std),
    );
    Ok(Tensor::from_vec(
        pixels,
        (RGB, height, width),
        &Device::Cpu,
    )?)
}

/// `image` resized to `(height, width)` and normalized.
pub fn rgb_pixels(
    image: &DynamicImage,
    size: (usize, usize),
    config: &PreProcessorConfig,
    defaults: &PixelDefaults,
) -> anyhow::Result<Tensor> {
    rgb_tensor(
        &resized_rgb(image, size, config, defaults)?,
        config,
        defaults,
    )
}

/// `(height, width)` in whole cells of `cell` pixels, scaled where they hold fewer or more pixels than the two limits.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[allow(clippy::cast_precision_loss)]
pub fn fitted_cells(
    (height, width): (usize, usize),
    cell: usize,
    (min_pixels, max_pixels): (usize, usize),
) -> (usize, usize) {
    let sides = |scale: f64, round: fn(f64) -> f64| {
        let side = |side: usize| (round(side as f64 * scale / cell as f64) as usize).max(1) * cell;
        (side(height), side(width))
    };
    let (rows, columns) = sides(1., f64::round_ties_even);
    let scale = |pixels: usize| (pixels as f64 / (height * width) as f64).sqrt();
    if rows * columns > max_pixels {
        sides(scale(max_pixels), f64::floor)
    } else if rows * columns < min_pixels {
        sides(scale(min_pixels), f64::ceil)
    } else {
        (rows, columns)
    }
}

/// The request error for an image too small, or too narrow, for its model.
pub fn unusable_image(model: &str, image: &DynamicImage) -> anyhow::Error {
    let (width, height) = (image.width(), image.height());
    InputsProcessorValidationError(format!(
        "{model} cannot read an image of {width}x{height} pixels"
    ))
    .into()
}

/// What takes the place of one kind of placeholder: the runs of each image, one, or of each video.
struct Splice<'a> {
    kind: MultimodalKind,
    placeholder: u32,
    items: Vec<&'a [Vec<u32>]>,
    /// put behind the token that follows an item
    after: &'a [u32],
}

/// Prompt tokens and, for each [`Splice`], the `(start, length)` of every run's part from its first placeholder to its
/// last.
type SplicedPrompt = (Vec<u32>, Vec<Vec<(usize, usize)>>);

/// `ids` with every placeholder replaced by the runs of its item.
fn splice_runs(ids: &[u32], splices: &[Splice]) -> Option<SplicedPrompt> {
    let mut items = splices
        .iter()
        .map(|splice| splice.items.iter())
        .collect::<Vec<_>>();
    let mut after: &[u32] = &[];
    let mut spliced = Vec::with_capacity(ids.len());
    let mut ranges = vec![Vec::new(); splices.len()];
    for &id in ids {
        let Some(kind) = splices.iter().position(|splice| splice.placeholder == id) else {
            spliced.push(id);
            spliced.extend_from_slice(std::mem::take(&mut after));
            continue;
        };
        after = splices[kind].after;
        for run in *items[kind].next()? {
            let first = run.iter().position(|&token| token == id)?;
            let last = run.iter().rposition(|&token| token == id)?;
            ranges[kind].push((spliced.len() + first, last + 1 - first));
            spliced.extend_from_slice(run);
        }
    }
    let done = items.iter_mut().all(|items| items.next().is_none());
    done.then_some((spliced, ranges))
}

/// A sequence's media, preprocessed.
struct PreparedMedia {
    images: Vec<PreparedImage>,
    /// Those of every video, one after another.
    frames: Vec<PreparedImage>,
    captions: Vec<String>,
    frame_hashes: Vec<u64>,
    frame_indices: Vec<usize>,
    /// How many of `frames` each video has.
    video_lens: Vec<usize>,
    clips: Vec<PreparedClip>,
}

impl PreparedMedia {
    fn new(images: Vec<PreparedImage>) -> Self {
        Self {
            images,
            frames: Vec::new(),
            captions: Vec::new(),
            frame_hashes: Vec::new(),
            frame_indices: Vec::new(),
            video_lens: Vec::new(),
            clips: Vec::new(),
        }
    }

    fn push_video(&mut self, video: &VideoInput, runs: Vec<PreparedFrame>, placed: bool) {
        let hashes = video.frame_hashes();
        let frames_per_run = hashes.len().div_ceil(runs.len().max(1)).max(1);
        self.video_lens.push(runs.len());
        for (i, (run, hashes)) in (runs.into_iter().zip(hashes.chunks(frames_per_run))).enumerate()
        {
            let (rows, columns) = run.image.grid.whole;
            // a video's length may choose its frames' size
            let mut seen = [hashes, &[rows as u64, columns as u64]].concat();
            let first = i * frames_per_run;
            let index = match placed {
                true => video.sampled_indices.get(first).copied().unwrap_or(first),
                false => 0,
            };
            if placed {
                seen.push(index as u64);
            }
            self.frame_indices.push(index);
            self.frame_hashes
                .push(video_clip_hash(FRAME_HASH_TAG, &seen));
            self.captions.push(run.caption);
            self.frames.push(run.image);
        }
    }

    fn of(&self, kind: MultimodalKind) -> &[PreparedImage] {
        match kind {
            MultimodalKind::Video => &self.frames,
            _ => &self.images,
        }
    }

    /// The grids in prompt order, those of the last images and frames where the sequence dropped the first.
    fn grids(&self, features: &[MultiModalFeature]) -> Vec<ImageGrid> {
        let mut placed = Vec::new();
        for kind in [MultimodalKind::Image, MultimodalKind::Video] {
            let offsets = features.iter().filter(|feature| feature.kind == kind);
            let offsets = offsets.map(|feature| feature.offset).rev();
            let grids = self.of(kind).iter().map(|image| image.grid).rev();
            placed.extend(offsets.zip(grids));
        }
        placed.sort_by_key(|&(offset, _)| offset);
        placed.into_iter().map(|(_, grid)| grid).collect()
    }
}

/// The [`MultimodalInputsProcessor`] of a model that reads each image alone.
pub struct ImagePromptProcessor(pub Box<dyn ImagePrompt>);

impl ImagePromptProcessor {
    fn prepared(
        &self,
        seq: &mut dyn MediaSequence,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<Arc<PreparedMedia>> {
        cached_or_preprocess(seq, |seq| {
            let videos = seq.videos().unwrap_or_default();
            if !videos.is_empty() && self.0.video_placeholder().is_none() {
                return Err(InputsProcessorValidationError(format!(
                    "{} does not take videos",
                    self.0.model()
                ))
                .into());
            }
            let prepare = |image| self.0.prepare(image, config);
            let images = seq.images().unwrap_or_default();
            let mut media =
                PreparedMedia::new(images.iter().map(prepare).collect::<anyhow::Result<_>>()?);
            for video in videos {
                let runs = self.0.prepare_video(video, config)?;
                media.push_video(video, runs, self.0.places_frames());
            }
            if let Some(prompt) = self.0.clips() {
                let clips = mono_clips(&*seq, prompt.sample_rate())?;
                media.clips = clips
                    .iter()
                    .map(|clip| prompt.prepare(clip))
                    .collect::<anyhow::Result<_>>()?;
            }
            Ok(media)
        })
    }

    fn token_id(&self, tokenizer: Option<&Tokenizer>, token: PromptToken) -> anyhow::Result<u32> {
        match token {
            PromptToken::Id(id) => Ok(id),
            PromptToken::Text(text) => tokenizer
                .and_then(|tokenizer| tokenizer.token_to_id(text))
                .ok_or_else(|| {
                    anyhow::anyhow!("the {} tokenizer has no {text} token", self.0.model())
                }),
        }
    }

    fn caption_ids(
        &self,
        tokenizer: Option<&Tokenizer>,
        caption: &str,
    ) -> anyhow::Result<Vec<u32>> {
        if caption.is_empty() {
            return Ok(Vec::new());
        }
        let tokenizer =
            tokenizer.ok_or_else(|| anyhow::anyhow!("{} needs its tokenizer", self.0.model()))?;
        let encoded = tokenizer
            .encode_fast(caption, false)
            .map_err(anyhow::Error::msg)?;
        Ok(encoded.get_ids().to_vec())
    }

    fn video_token(&self, tokenizer: Option<&Tokenizer>) -> anyhow::Result<Option<u32>> {
        let token = self.0.video_placeholder();
        token
            .map(|token| self.token_id(tokenizer, token))
            .transpose()
    }

    fn clip_token(&self, tokenizer: Option<&Tokenizer>) -> anyhow::Result<Option<u32>> {
        let token = self.0.clips().map(ClipPrompt::placeholder);
        token
            .map(|token| self.token_id(tokenizer, token))
            .transpose()
    }

    fn has_media(&self, seq: &dyn MediaSequence) -> bool {
        let hears = self.0.clips().is_some();
        seq.has_images() || seq.has_videos() || (hears && seq.has_audios())
    }

    /// The prompt's tokens with each video's markers gone and its first caption in front of its placeholder, encoded
    /// with the text before it as a processor that works on the text does.
    fn ids_with_first_captions(
        &self,
        tokenizer: Option<&Tokenizer>,
        seq: &dyn MediaSequence,
        [open, close]: [&'static str; 2],
        media: &PreparedMedia,
    ) -> anyhow::Result<Vec<u32>> {
        if seq.multimodal().keep_prompt_tokens {
            return Err(InputsProcessorValidationError(
                "a prompt given as tokens takes images, not videos".to_string(),
            )
            .into());
        }
        let tokenizer =
            tokenizer.ok_or_else(|| anyhow::anyhow!("{} needs its tokenizer", self.0.model()))?;
        let placeholder = self
            .video_token(Some(tokenizer))?
            .and_then(|id| tokenizer.id_to_token(id))
            .ok_or_else(|| anyhow::anyhow!("{} has no video token", self.0.model()))?;
        let text = sequence_prompt(tokenizer, seq)?;
        let mut first = 0;
        let firsts = media.video_lens.iter().map(|len| {
            let caption = media.captions.get(first).map_or("", String::as_str);
            first += len;
            caption
        });
        let read = with_first_captions(&text, &placeholder, [open, close], firsts);
        encode_prompt(tokenizer, &read, false)
    }

    fn expand_prompt(
        &self,
        tokenizer: Option<&Tokenizer>,
        seq: &mut dyn MediaSequence,
        config: &PreProcessorConfig,
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        if seq.multimodal().has_changed_prompt {
            return Ok(());
        }
        let media = self.prepared(seq, config)?;
        let placeholder = self.token_id(tokenizer, self.0.placeholder())?;
        let images = media.images.iter().enumerate().map(|(index, image)| {
            let label = self.0.label(index, config);
            let tokens = label.iter().chain(&image.tokens);
            tokens
                .map(|&token| self.token_id(tokenizer, token))
                .collect()
        });
        let images = images.collect::<anyhow::Result<Vec<Vec<u32>>>>()?;
        let after = self.0.after_marker().into_iter();
        let after = after
            .map(|token| self.token_id(tokenizer, token))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let captioned = match self.0.video_markers() {
            Some(markers) if !media.frames.is_empty() => {
                Some(self.ids_with_first_captions(tokenizer, &*seq, markers, &media)?)
            }
            _ => None,
        };
        let mut starts = vec![false; media.frames.len()];
        if captioned.is_some() {
            let mut first = 0;
            for &len in &media.video_lens {
                starts[first] = true;
                first += len;
            }
        }
        let mut splices = Vec::new();
        if !images.is_empty() {
            splices.push(Splice {
                kind: MultimodalKind::Image,
                placeholder,
                items: images.chunks(1).collect(),
                after: &after,
            });
        }
        let video_token = self.video_token(tokenizer)?;
        let frames = media.frames.iter().zip(&media.captions).zip(starts);
        let frames = frames.map(|((frame, caption), is_in_text)| {
            let mut ids = match is_in_text {
                true => Vec::new(),
                false => self.caption_ids(tokenizer, caption)?,
            };
            for &token in &frame.tokens {
                ids.push(match video_token {
                    Some(video) if token == self.0.placeholder() => video,
                    _ => self.token_id(tokenizer, token)?,
                });
            }
            Ok(ids)
        });
        let frames = frames.collect::<anyhow::Result<Vec<Vec<u32>>>>()?;
        if let Some(placeholder) = video_token.filter(|_| !frames.is_empty()) {
            let mut rest = frames.as_slice();
            let items = media.video_lens.iter().map(|&len| {
                let (own, others) = rest.split_at(len);
                rest = others;
                own
            });
            splices.push(Splice {
                kind: MultimodalKind::Video,
                placeholder,
                items: items.collect(),
                after: &[],
            });
        }
        let clip_token = self.clip_token(tokenizer)?;
        let clips = media.clips.iter();
        let clips = clips
            .map(|clip| vec![clip_token.unwrap_or_default(); clip.tokens])
            .collect::<Vec<_>>();
        if let Some(placeholder) = clip_token.filter(|_| !clips.is_empty()) {
            splices.push(Splice {
                kind: MultimodalKind::Audio,
                placeholder,
                items: clips.chunks(1).collect(),
                after: &[],
            });
        }
        let Some((ids, ranges)) =
            splice_runs(captioned.as_deref().unwrap_or(seq.get_toks()), &splices)
        else {
            let counts = splices.iter().map(|splice| {
                let placeholders = seq.get_toks().iter();
                let placeholders = placeholders.filter(|&&id| id == splice.placeholder);
                let what = match splice.kind {
                    MultimodalKind::Image => "image",
                    MultimodalKind::Video => "video",
                    MultimodalKind::Audio => "clip",
                };
                let (count, items) = (placeholders.count(), splice.items.len());
                format!("{count} {what} placeholders for {items} {what}s")
            });
            return Err(InputsProcessorValidationError(format!(
                "a {} prompt has {}",
                self.0.model(),
                counts.collect::<Vec<_>>().join(" and ")
            ))
            .into());
        };
        let mut layout = MultimodalPromptLayout::default();
        for (splice, ranges) in splices.iter().zip(&ranges) {
            let hashes = match splice.kind {
                MultimodalKind::Image => seq.image_hashes().unwrap_or_default(),
                MultimodalKind::Video => media.frame_hashes.as_slice(),
                MultimodalKind::Audio => seq.audio_hashes().unwrap_or_default(),
            };
            layout.extend_ranges(ranges, hashes, splice.kind, self.0.attention());
        }
        seq.set_mm_features(layout.into_features());
        let grids = media.grids(seq.multimodal().mm_features());
        seq.multimodal_mut().prompt_positions = self.0.positions(&ids, &grids);
        let has_prefill_toks = seq.has_prefill_toks();
        seq.set_toks_and_reallocate(ids.clone(), paged_attn_metadata);
        if has_prefill_toks {
            seq.set_prefill_toks(ids);
        }
        seq.multimodal_mut().has_changed_prompt = true;
        Ok(())
    }

    // the step's own part of each prompt's positions, whose end each sequence keeps for decoding
    fn step_positions(
        &self,
        seqs: &mut [&mut dyn MediaSequence],
        config: Option<&Arc<dyn Any>>,
        device: &Device,
    ) -> anyhow::Result<Option<PromptPlanes>> {
        let mut parts = Vec::with_capacity(seqs.len());
        for seq in seqs {
            let computed = match seq.multimodal().prompt_positions.clone() {
                Some(positions) => Some(positions),
                None => {
                    // the sequence's own accessors say no in a chunk without images
                    let grids = if seq.multimodal().mm_features().is_empty() {
                        Vec::new()
                    } else {
                        let media = self.prepared(&mut **seq, preprocessor_config(config))?;
                        media.grids(seq.multimodal().mm_features())
                    };
                    self.0.positions(seq.whole_prompt_toks(), &grids)
                }
            };
            let ids = seq.whole_prompt_toks();
            let Some(PromptPositions { planes, next }) = computed else {
                return Ok(None);
            };
            // a prefix cache's hit leaves the rest of the prompt without a view of its own
            let query = seq
                .active_prompt_query_range()
                .unwrap_or(seq.prefix_cache_len().min(ids.len())..ids.len());
            let delta = i64::try_from(next)? - i64::try_from(ids.len())?;
            seq.multimodal_mut().mrope_position_delta = Some(delta);
            let len = query.len();
            let part = planes
                .iter()
                .flat_map(|plane| plane[query.clone()].iter().copied())
                .collect::<Vec<_>>();
            parts.push(Tensor::from_vec(part, (planes.len(), len), &Device::Cpu)?);
        }
        Ok(Some(PromptPlanes::new(&parts, device)?))
    }

    // the images past the prefix cache's hits, or the active chunk's; after a hit the sequence may keep only its last
    fn active_images(
        &self,
        seq: &dyn MediaSequence,
        media: &PreparedMedia,
        kind: MultimodalKind,
        token: u32,
    ) -> anyhow::Result<Vec<PromptImage>> {
        let hashes = match kind {
            MultimodalKind::Video => media.frame_hashes.as_slice(),
            // every image's hash; the sequence's own accessor gives a chunk's only
            _ => seq.multimodal().image_hashes().unwrap_or_default(),
        };
        let images = media.of(kind);
        let dropped = hashes.len().saturating_sub(images.len());
        let range = active_mm_item_range_checked(seq, kind, images.len(), self.0.model())?;
        images
            .iter()
            .zip(&hashes[dropped..])
            .enumerate()
            .skip(range.start)
            .take(range.len())
            .map(|(i, (image, &hash))| {
                let frame = match kind {
                    MultimodalKind::Video => media.frame_indices[i],
                    _ => 0,
                };
                Ok(PromptImage {
                    pixels: image.pixels.clone(),
                    grid: image.grid,
                    hash,
                    frame,
                    token,
                })
            })
            .collect()
    }
}

fn preprocessor_config(other_config: Option<&Arc<dyn Any>>) -> &PreProcessorConfig {
    other_config
        .and_then(|config| config.downcast_ref())
        .expect("an image model's processor gets its PreProcessorConfig")
}

impl MultimodalInputsProcessor for ImagePromptProcessor {
    fn retain_prefix_cached_images(&self) -> bool {
        self.0.positions_need_every_image()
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
            if !self.has_media(&**seq) || seq.multimodal().has_changed_prompt {
                continue;
            }
            self.expand_prompt(
                tokenizer.as_deref(),
                &mut **seq,
                preprocessor_config(other_config.as_ref()),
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
            anyhow::bail!("{} must have a kv cache.", self.0.model());
        }
        let mut args = ImagePromptArgs::default();
        if is_prompt {
            for seq in input_seqs.iter_mut() {
                if !self.has_media(&**seq) {
                    continue;
                }
                let config = preprocessor_config(other_config.as_ref());
                self.expand_prompt(
                    tokenizer.as_deref(),
                    &mut **seq,
                    config,
                    paged_attn_metadata.as_mut(),
                )?;
                let media = self.prepared(&mut **seq, config)?;
                let token = self.token_id(tokenizer.as_deref(), self.0.placeholder())?;
                if seq.has_images() {
                    let images =
                        self.active_images(&**seq, &media, MultimodalKind::Image, token)?;
                    args.images.extend(images);
                }
                if let Some(token) = self.video_token(tokenizer.as_deref())?
                    && seq.has_videos()
                {
                    let frames =
                        self.active_images(&**seq, &media, MultimodalKind::Video, token)?;
                    args.images.extend(frames);
                }
                if let Some(token) = self.clip_token(tokenizer.as_deref())?
                    && seq.has_audios()
                {
                    let range = active_clip_range(&**seq, media.clips.len(), self.0.model())?;
                    let clips = media.clips[range].iter().map(|clip| PromptClip {
                        features: clip.features.clone(),
                        token,
                    });
                    args.clips.extend(clips);
                }
            }
            args.positions = self.step_positions(input_seqs, other_config.as_ref(), device)?;
        }
        // whole prompts scored keep the model's own logits
        if !return_raw_logits {
            args.replies = self
                .0
                .replies(input_seqs, tokenizer.as_deref(), is_prompt)?;
        }
        let deltas = input_seqs
            .iter()
            .map(|seq| seq.multimodal().mrope_position_delta.unwrap_or(0))
            .collect::<Vec<_>>();
        let kind = recurrent_batch_kind_for_input(
            is_prompt,
            host.staged_batch_width(input_seqs).is_some(),
        );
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

/// `text` with the `markers` around each `placeholder` replaced by the next caption in front of it.
fn with_first_captions<'a>(
    text: &str,
    placeholder: &str,
    [open, close]: [&str; 2],
    mut captions: impl Iterator<Item = &'a str>,
) -> String {
    let mut parts = text.split(placeholder);
    let mut read = parts.next().unwrap_or_default().to_string();
    for part in parts {
        let before = read.trim_end().strip_suffix(open).map(str::len);
        let after = part.trim_start().strip_prefix(close);
        let rest = match (before, after) {
            (Some(before), Some(after)) => {
                read.truncate(before);
                after
            }
            _ => part,
        };
        read.push_str(captions.next().unwrap_or_default());
        read.push_str(placeholder);
        read.push_str(rest);
    }
    read
}

#[cfg(test)]
mod tests {
    use super::{MultimodalKind, Splice, splice_runs, with_first_captions};

    const PAD: u32 = 9;
    const FRAME: u32 = 8;

    fn splice<'a>(placeholder: u32, items: &[&'a [Vec<u32>]], after: &'a [u32]) -> Splice<'a> {
        Splice {
            kind: MultimodalKind::Image,
            placeholder,
            items: items.to_vec(),
            after,
        }
    }

    #[test]
    fn a_video_opens_with_its_first_caption_in_place_of_its_markers() {
        let read =
            |text| with_first_captions(text, "<v>", ["<s>", "</s>"], ["[0]", "[1]"].into_iter());
        assert_eq!(
            read("See this?<s><v></s>\nAnd <s> \n<v> </s>?"),
            "See this?[0]<v>\nAnd [1]<v>?"
        );
        // without both markers, what is there stays
        assert_eq!(read("<v></s> <s><v>"), "[0]<v></s> <s>[1]<v>");
        assert_eq!(read("<s>nothing</s>"), "<s>nothing</s>");
    }

    #[test]
    fn each_placeholder_becomes_its_images_run() {
        let ids = [1, PAD, 2, PAD, 3];
        let spliced = |ids: &[u32], runs: &[Vec<u32>], after: &[u32]| {
            splice_runs(
                ids,
                &[splice(PAD, &runs.chunks(1).collect::<Vec<_>>(), after)],
            )
        };
        assert_eq!(
            spliced(&ids, &[vec![7, PAD, PAD, 6], vec![PAD]], &[]),
            Some((
                vec![1, 7, PAD, PAD, 6, 2, PAD, 3],
                vec![vec![(2, 2), (6, 1)]]
            ))
        );
        assert_eq!(spliced(&ids, &[vec![PAD]], &[]), None);
        assert_eq!(spliced(&[1], &[vec![PAD]], &[]), None);
        assert_eq!(
            spliced(&ids, &[vec![PAD, PAD], vec![PAD]], &[5]),
            Some((
                vec![1, PAD, PAD, 2, 5, PAD, 3, 5],
                vec![vec![(1, 2), (5, 1)]]
            ))
        );
    }

    #[test]
    fn a_video_becomes_the_runs_of_its_frames() {
        let image = [vec![PAD, PAD]];
        let frames = [vec![7, FRAME, 6], vec![7, FRAME, FRAME, 6]];
        let splices = [splice(PAD, &[&image], &[5]), splice(FRAME, &[&frames], &[])];
        assert_eq!(
            splice_runs(&[FRAME, 1, PAD, 2], &splices),
            Some((
                vec![7, FRAME, 6, 7, FRAME, FRAME, 6, 1, PAD, PAD, 2, 5],
                vec![vec![(8, 2)], vec![(1, 1), (4, 2)]]
            ))
        );
        assert_eq!(splice_runs(&[PAD], &splices), None);
    }
}
