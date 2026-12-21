//! Inputs processor for DeepSeek-V4-Flash-Vision (`<image>` placeholder expansion to N-layout blocks).

use std::{any::Any, sync::Arc};

use inference_nn::{
    device_map::DeviceMapper,
    media_inputs::{
        media::build_mm_features_from_ranges,
        processor::{
            InnerInputProcessorOutput, InputMetadata, InputProcessorOutput, InputsHost,
            InputsProcessorValidationError, MediaSequence, ModelInputs, MultimodalInputsProcessor,
            TextInputs,
        },
    },
    model::recurrent_batch_kind_for_input,
    paged_attention::{PagedAttentionMeta, block_hash::MultimodalKind},
};
use inference_tensor::{Device, Result, Tensor};
use tokenizers::Tokenizer;

use super::{
    DeepSeekV4VlArgs, ImageBlockInput, ImageBlockPlacement,
    config::Config,
    preprocess::{dsv4_block_layout, lead_pad_for_pos, preprocess_image},
};

pub const IMAGE_PLACEHOLDER: &str = "<image>";
const PLACEHOLDER_TOKEN_ID: u32 = 0;

struct PreprocessedImage {
    patches: Tensor,
    n_vit_h: usize,
    n_vit_w: usize,
    n_llm_h: usize,
    n_llm_w: usize,
    hash: Option<u64>,
}

struct Preprocessed {
    images: Vec<PreprocessedImage>,
}

pub struct DeepSeekV4VlInputsProcessor {
    config: Config,
}

impl DeepSeekV4VlInputsProcessor {
    pub fn new(config: Config) -> Self {
        Self { config }
    }

    fn cached_or_preprocess(
        &self,
        seq: &mut dyn MediaSequence,
        device: &Device,
    ) -> Result<Arc<Preprocessed>> {
        if let Some(cached) = seq
            .multimodal()
            .cached_media
            .clone()
            .and_then(|c| c.downcast::<Preprocessed>().ok())
        {
            return Ok(cached);
        }
        let raw_images = seq
            .take_images()
            .expect("Need to have images by this point.");
        let hashes = seq.image_hashes().map(<[u64]>::to_vec).unwrap_or_default();
        let r = self.config.vision.vision_downsample_ratio;
        let mut images = Vec::with_capacity(raw_images.len());
        for (i, img) in raw_images.iter().enumerate() {
            let (patches, n_vit_h, n_vit_w) = preprocess_image(img, &self.config.vision, device)?;
            images.push(PreprocessedImage {
                patches,
                n_vit_h,
                n_vit_w,
                n_llm_h: n_vit_h.div_ceil(r),
                n_llm_w: n_vit_w.div_ceil(r),
                hash: hashes.get(i).copied(),
            });
        }
        let processed = Arc::new(Preprocessed { images });
        seq.multimodal_mut().cached_media = Some(processed.clone());
        Ok(processed)
    }

    fn maybe_expand_prompt(
        &self,
        tokenizer: &Tokenizer,
        seq: &mut dyn MediaSequence,
        processed: &Preprocessed,
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<Vec<ImageBlockPlacement>> {
        if seq.multimodal().has_changed_prompt {
            let mut placements = Vec::with_capacity(processed.images.len());
            for (feat, img) in seq.mm_features().iter().zip(&processed.images) {
                let lead_pad = lead_pad_for_pos(feat.offset);
                placements.push(ImageBlockPlacement {
                    block_start: feat.offset,
                    block_len: feat.length,
                    lead_pad,
                    n_vit_h: img.n_vit_h,
                    n_vit_w: img.n_vit_w,
                    n_llm_h: img.n_llm_h,
                    n_llm_w: img.n_llm_w,
                    hash: img.hash,
                });
            }
            return Ok(placements);
        }

        let prompt = seq.get_initial_prompt();
        let placeholders = prompt.matches(IMAGE_PLACEHOLDER).count();
        if placeholders != processed.images.len() {
            return Err(InputsProcessorValidationError(format!(
                "The number of `{IMAGE_PLACEHOLDER}` placeholders ({placeholders}) must match the number of images ({})",
                processed.images.len()
            ))
            .into());
        }

        let mut ids = Vec::new();
        let mut ranges = Vec::with_capacity(processed.images.len());
        let mut hashes = Vec::with_capacity(processed.images.len());
        let mut placements = Vec::with_capacity(processed.images.len());
        let mut parts = prompt.split(IMAGE_PLACEHOLDER);
        if let Some(first) = parts.next()
            && !first.is_empty()
        {
            let encoded = tokenizer
                .encode_fast(first, false)
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            ids.extend_from_slice(encoded.get_ids());
        }
        for (img, seg) in processed.images.iter().zip(parts) {
            let block_start = ids.len();
            let lead_pad = lead_pad_for_pos(block_start);
            let layout = dsv4_block_layout(img.n_llm_w, img.n_llm_h, lead_pad);
            ids.resize(ids.len() + layout.n_out, PLACEHOLDER_TOKEN_ID);
            ranges.push((block_start, layout.n_out));
            hashes.push(img.hash.unwrap_or(0));
            placements.push(ImageBlockPlacement {
                block_start,
                block_len: layout.n_out,
                lead_pad,
                n_vit_h: img.n_vit_h,
                n_vit_w: img.n_vit_w,
                n_llm_h: img.n_llm_h,
                n_llm_w: img.n_llm_w,
                hash: img.hash,
            });
            if !seg.is_empty() {
                let encoded = tokenizer
                    .encode_fast(seg, false)
                    .map_err(|e| anyhow::anyhow!(e.to_string()))?;
                ids.extend_from_slice(encoded.get_ids());
            }
        }
        if seq.mm_features().is_empty() {
            seq.set_mm_features(build_mm_features_from_ranges(
                &ranges,
                &hashes,
                MultimodalKind::Image,
            ));
        }
        seq.set_toks_and_reallocate(ids, paged_attn_metadata);
        seq.multimodal_mut().has_changed_prompt = true;
        Ok(placements)
    }
}

impl MultimodalInputsProcessor for DeepSeekV4VlInputsProcessor {
    fn prepare_for_paged_prompt_planning(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        device: &Device,
        _other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        let Some(tokenizer) = tokenizer else {
            anyhow::bail!("DeepSeek-V4 vision processor requires a tokenizer");
        };
        for seq in input_seqs {
            if !seq.has_images() || seq.multimodal().has_changed_prompt {
                continue;
            }
            let processed = self.cached_or_preprocess(&mut **seq, device)?;
            self.maybe_expand_prompt(
                &tokenizer,
                &mut **seq,
                &processed,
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
        _other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<PagedAttentionMeta>,
        mapper: Option<&dyn DeviceMapper>,
    ) -> anyhow::Result<InputProcessorOutput> {
        let mut args = DeepSeekV4VlArgs::default();
        if is_prompt {
            let Some(tokenizer) = tokenizer else {
                anyhow::bail!("DeepSeek-V4 vision processor requires a tokenizer");
            };
            args.batch_blocks = Vec::with_capacity(input_seqs.len());
            for seq in input_seqs.iter_mut() {
                if !seq.has_images() {
                    args.batch_blocks.push(Vec::new());
                    continue;
                }
                let processed = self.cached_or_preprocess(&mut **seq, device)?;
                let placements = self.maybe_expand_prompt(
                    &tokenizer,
                    &mut **seq,
                    &processed,
                    paged_attn_metadata.as_mut(),
                )?;
                let blocks = placements
                    .into_iter()
                    .zip(&processed.images)
                    .map(|(placement, img)| ImageBlockInput {
                        placement,
                        patches: img.patches.clone(),
                    })
                    .collect();
                args.batch_blocks.push(blocks);
            }
        }
        let recurrent_batch_kind = recurrent_batch_kind_for_input(
            is_prompt,
            host.staged_batch_width(input_seqs).is_some(),
        );
        let toks = input_seqs
            .iter()
            .map(|seq| seq.get_toks())
            .collect::<Vec<_>>()
            .into();
        let text = TextInputs {
            device,
            last_n_context_len,
            return_raw_logits,
            paged_attn_metadata: paged_attn_metadata.as_mut(),
            mapper,
            sliding_window,
        };
        let InnerInputProcessorOutput {
            inputs:
                InputMetadata {
                    input,
                    positions,
                    context_lens,
                    position_ids,
                    paged_attn_meta,
                    flash_meta,
                },
            seq_indices,
        } = host.step_inputs(toks, input_seqs, text, is_prompt, no_kv_cache)?;
        Ok(InputProcessorOutput {
            inputs: Box::new(ModelInputs {
                input_ids: input,
                seqlen_offsets: positions,
                context_lens,
                position_ids,
                pixel_values: None,
                model_specific_args: Box::new(args),
                paged_attn_meta,
                flash_meta,
                recurrent_batch_kind,
            }),
            seq_indices,
        })
    }
}
