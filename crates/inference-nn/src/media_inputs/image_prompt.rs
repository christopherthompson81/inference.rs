//! Replacing an image model's placeholder tokens with the run of tokens each image's features fill.

use std::{any::Any, sync::Arc};

use image::{DynamicImage, RgbImage};
use inference_tensor::{Device, Tensor};
use inference_vision::{PilFilter, pil_resize};
use tokenizers::Tokenizer;

use super::media::build_mm_features_from_ranges;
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
use crate::paged_attention::{PagedAttentionMeta, block_hash::MultimodalKind};

const RGB: usize = 3;

/// An image as its model's tower takes it.
#[derive(Clone)]
pub struct PromptImage {
    pub pixels: Tensor,
    /// patch rows and columns
    pub grid: (usize, usize),
    pub hash: u64,
}

/// An image's tower input and the tokens that stand for it in the prompt.
pub struct PreparedImage {
    pub pixels: Tensor,
    pub grid: (usize, usize),
    pub tokens: Vec<u32>,
}

/// What an image model adds to the input-processor steps every such model shares.
pub trait ImagePrompt: Send + Sync {
    /// The model name errors carry.
    fn model(&self) -> &'static str;
    /// The token the chat template writes once per image.
    fn placeholder(&self) -> u32;
    /// Tokens the published processor writes around each image's run.
    fn enclosing(&self) -> Option<[&'static str; 2]> {
        None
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

/// The request error for an image too small, or too narrow, for its model.
pub fn unusable_image(model: &str, image: &DynamicImage) -> anyhow::Error {
    let (width, height) = (image.width(), image.height());
    InputsProcessorValidationError(format!(
        "{model} cannot read an image of {width}x{height} pixels"
    ))
    .into()
}

/// Prompt tokens and the `(start, length)` of each image's run.
type SplicedPrompt = (Vec<u32>, Vec<(usize, usize)>);

/// `ids` with the `i`th `placeholder` replaced by `runs[i]`.
fn splice_runs(ids: &[u32], placeholder: u32, runs: &[&[u32]]) -> Option<SplicedPrompt> {
    let mut runs = runs.iter();
    let mut spliced = Vec::with_capacity(ids.len());
    let mut ranges = Vec::new();
    for &id in ids {
        if id != placeholder {
            spliced.push(id);
            continue;
        }
        let run = runs.next()?;
        ranges.push((spliced.len(), run.len()));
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

    fn enclosing_ids(
        &self,
        tokenizer: Option<&Tokenizer>,
        tokens: [&str; 2],
    ) -> anyhow::Result<[u32; 2]> {
        let id = |token: &str| {
            tokenizer
                .and_then(|tokenizer| tokenizer.token_to_id(token))
                .ok_or_else(|| {
                    anyhow::anyhow!("the {} tokenizer has no {token} token", self.0.model())
                })
        };
        Ok([id(tokens[0])?, id(tokens[1])?])
    }

    fn expand_prompt(
        &self,
        tokenizer: Option<&Tokenizer>,
        seq: &mut dyn MediaSequence,
        images: &[PreparedImage],
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        if seq.multimodal().has_changed_prompt {
            return Ok(());
        }
        let placeholder = self.0.placeholder();
        let enclosing = self
            .0
            .enclosing()
            .map(|tokens| self.enclosing_ids(tokenizer, tokens))
            .transpose()?;
        let runs = images
            .iter()
            .map(|image| match enclosing {
                Some([before, after]) => [&[before], image.tokens.as_slice(), &[after]].concat(),
                None => image.tokens.clone(),
            })
            .collect::<Vec<_>>();
        let runs = runs.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let Some((ids, ranges)) = splice_runs(seq.get_toks(), placeholder, &runs) else {
            let placeholders = seq.get_toks().iter().filter(|&&id| id == placeholder);
            return Err(InputsProcessorValidationError(format!(
                "a {} prompt has {} image placeholders for {} images",
                self.0.model(),
                placeholders.count(),
                images.len()
            ))
            .into());
        };
        let features = build_mm_features_from_ranges(
            &ranges,
            seq.image_hashes().unwrap_or_default(),
            MultimodalKind::Image,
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

    // the images past the prefix cache's hits, or the active chunk's; after a hit the sequence may keep only its last
    fn active_images(
        &self,
        seq: &dyn MediaSequence,
        images: &[PreparedImage],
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
            let images = self.prepared(&mut **seq, preprocessor_config(other_config.as_ref()))?;
            self.expand_prompt(
                tokenizer.as_deref(),
                &mut **seq,
                &images,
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
                let images =
                    self.prepared(&mut **seq, preprocessor_config(other_config.as_ref()))?;
                self.expand_prompt(
                    tokenizer.as_deref(),
                    &mut **seq,
                    &images,
                    paged_attn_metadata.as_mut(),
                )?;
                args.images.extend(self.active_images(&**seq, &images)?);
            }
        }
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
            None,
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
            splice_runs(&ids, PAD, &[&[7, PAD, PAD, 8], &[PAD]]),
            Some((vec![1, 7, PAD, PAD, 8, 2, PAD, 3], vec![(1, 4), (6, 1)]))
        );
        assert_eq!(splice_runs(&ids, PAD, &[&[PAD]]), None);
        assert_eq!(splice_runs(&[1], PAD, &[&[PAD]]), None);
    }
}
