//! Replacing an image model's placeholder tokens with the run of tokens each image's features fill.

use std::{any::Any, sync::Arc};

use image::{DynamicImage, RgbImage};
use inference_tensor::{Device, Tensor};
use inference_vision::{PilFilter, pil_resize};
use tokenizers::Tokenizer;

use super::media::build_mm_features_from_ranges_with_policy;
use super::preprocessor_config::PreProcessorConfig;
use super::processor::{
    InputProcessorOutput, InputsHost, InputsProcessorValidationError, MediaSequence,
    MultimodalInputsProcessor,
};
use super::vision_common::{
    active_mm_item_range_checked, cached_or_preprocess, finalize_vision_inputs, normalize_rgb_chw,
};
use crate::device_map::DeviceMapper;
use crate::gdn::RecurrentBatchKind;
use crate::paged_attention::{
    PagedAttentionMeta,
    block_hash::{MultimodalAttentionPolicy, MultimodalKind},
};
use crate::vision::mrope::PromptPlanes;

const RGB: usize = 3;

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
    /// the prompt token its features take the place of
    pub token: u32,
}

/// An image's tower input and the tokens that stand for it in the prompt: its placeholders, and any text around them.
pub struct PreparedImage {
    pub pixels: Tensor,
    pub grid: ImageGrid,
    pub tokens: Vec<PromptToken>,
}

/// A prompt's positions, one plane after another, and the position that follows it.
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
    /// The positions of a whole prompt whose last images have these `grids`, where they are not a running count.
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
}

/// The images a prompt step encodes, in prompt order.
#[derive(Default)]
pub struct ImagePromptArgs {
    pub images: Vec<PromptImage>,
    pub positions: Option<PromptPlanes>,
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
    let filter = match config.resampling {
        None => defaults.filter,
        Some(1) => PilFilter::Lanczos,
        Some(2) => PilFilter::Bilinear,
        Some(3) => PilFilter::Bicubic,
        Some(other) => anyhow::bail!("resize filter {other} is not supported"),
    };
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

/// Prompt tokens and the `(start, length)` of each image's part, from its first placeholder to its last.
type SplicedPrompt = (Vec<u32>, Vec<(usize, usize)>);

/// `ids` with the `i`th `placeholder` replaced by `runs[i]`, which holds one at least, and `after` put behind the token
/// that follows each.
fn splice_runs(
    ids: &[u32],
    placeholder: u32,
    runs: &[&[u32]],
    after: &[u32],
) -> Option<SplicedPrompt> {
    let mut runs = runs.iter();
    let mut follows_image = false;
    let mut spliced = Vec::with_capacity(ids.len());
    let mut ranges = Vec::new();
    for &id in ids {
        if id != placeholder {
            spliced.push(id);
            if std::mem::take(&mut follows_image) {
                spliced.extend_from_slice(after);
            }
            continue;
        }
        follows_image = true;
        let run = runs.next()?;
        let first = run.iter().position(|&id| id == placeholder)?;
        let last = run.iter().rposition(|&id| id == placeholder)?;
        ranges.push((spliced.len() + first, last + 1 - first));
        spliced.extend_from_slice(run);
    }
    runs.next().is_none().then_some((spliced, ranges))
}

/// The [`MultimodalInputsProcessor`] of a model that reads each image alone.
pub struct ImagePromptProcessor(pub Box<dyn ImagePrompt>);

impl ImagePromptProcessor {
    fn prepared(
        &self,
        seq: &mut dyn MediaSequence,
        config: &PreProcessorConfig,
    ) -> anyhow::Result<Arc<Vec<PreparedImage>>> {
        cached_or_preprocess(seq, |seq| {
            seq.images()
                .unwrap_or_default()
                .iter()
                .map(|image| self.0.prepare(image, config))
                .collect()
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
        let images = self.prepared(seq, config)?;
        let placeholder = self.token_id(tokenizer, self.0.placeholder())?;
        let runs = images
            .iter()
            .enumerate()
            .map(|(index, image)| {
                let label = self.0.label(index, config);
                let tokens = label.iter().chain(&image.tokens);
                tokens
                    .map(|&token| self.token_id(tokenizer, token))
                    .collect()
            })
            .collect::<anyhow::Result<Vec<Vec<u32>>>>()?;
        let runs = runs.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let after = self.0.after_marker().into_iter();
        let after = after
            .map(|token| self.token_id(tokenizer, token))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let Some((ids, ranges)) = splice_runs(seq.get_toks(), placeholder, &runs, &after) else {
            let placeholders = seq.get_toks().iter().filter(|&&id| id == placeholder);
            return Err(InputsProcessorValidationError(format!(
                "a {} prompt has {} image placeholders for {} images",
                self.0.model(),
                placeholders.count(),
                images.len()
            ))
            .into());
        };
        let features = build_mm_features_from_ranges_with_policy(
            &ranges,
            seq.image_hashes().unwrap_or_default(),
            MultimodalKind::Image,
            self.0.attention(),
        );
        seq.set_mm_features(features);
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
            // the sequence's own accessor says no in a chunk without images
            let grids = if seq.multimodal().has_images() {
                let images = self.prepared(&mut **seq, preprocessor_config(config))?;
                images.iter().map(|image| image.grid).collect()
            } else {
                Vec::new()
            };
            let ids = seq.whole_prompt_toks();
            let Some(PromptPositions { planes, next }) = self.0.positions(ids, &grids) else {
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
        images: &[PreparedImage],
        token: u32,
    ) -> anyhow::Result<Vec<PromptImage>> {
        // every image's hash; the sequence's own accessor gives a chunk's only
        let hashes = seq.multimodal().image_hashes().unwrap_or_default();
        let dropped = hashes.len().saturating_sub(images.len());
        let range =
            active_mm_item_range_checked(seq, MultimodalKind::Image, images.len(), self.0.model())?;
        images
            .iter()
            .zip(&hashes[dropped..])
            .skip(range.start)
            .take(range.len())
            .map(|(image, &hash)| {
                Ok(PromptImage {
                    pixels: image.pixels.clone(),
                    grid: image.grid,
                    hash,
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
            if !seq.has_images() || seq.multimodal().has_changed_prompt {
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
            for seq in input_seqs.iter_mut().filter(|seq| seq.has_images()) {
                let config = preprocessor_config(other_config.as_ref());
                self.expand_prompt(
                    tokenizer.as_deref(),
                    &mut **seq,
                    config,
                    paged_attn_metadata.as_mut(),
                )?;
                let images = self.prepared(&mut **seq, config)?;
                let token = self.token_id(tokenizer.as_deref(), self.0.placeholder())?;
                args.images
                    .extend(self.active_images(&**seq, &images, token)?);
            }
            args.positions = self.step_positions(input_seqs, other_config.as_ref(), device)?;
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

#[cfg(test)]
mod tests {
    use super::splice_runs;

    #[test]
    fn each_placeholder_becomes_its_images_run() {
        const PAD: u32 = 9;
        let ids = [1, PAD, 2, PAD, 3];
        assert_eq!(
            splice_runs(&ids, PAD, &[&[7, PAD, PAD, 8], &[PAD]], &[]),
            Some((vec![1, 7, PAD, PAD, 8, 2, PAD, 3], vec![(2, 2), (6, 1)]))
        );
        assert_eq!(splice_runs(&ids, PAD, &[&[PAD]], &[]), None);
        assert_eq!(splice_runs(&[1], PAD, &[&[PAD]], &[]), None);
        assert_eq!(
            splice_runs(&ids, PAD, &[&[PAD, PAD], &[PAD]], &[5]),
            Some((vec![1, PAD, PAD, 2, 5, PAD, 3, 5], vec![(1, 2), (5, 1)]))
        );
    }
}
