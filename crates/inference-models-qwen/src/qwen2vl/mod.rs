#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::attention::AttentionMask;
use crate::layers::masker::CausalMaskConfig;
use std::{
    any::Any,
    sync::{Arc, Mutex},
};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Context, DType, Device, IndexOp, Result, Tensor};
use vision::Qwen2VLVisionModel;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    decoder::{CausalLm, LayerMasks},
    device_map::DeviceMappedMask,
    kv_cache::EitherCache,
    layers::CausalMasker,
    layers::masker::PastKvLenCache,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata,
        block_hash::MultimodalKind,
        encoder_cache::{CacheModality, EncoderCacheManager},
    },
    utils::unvarbuilder::UnVarBuilder,
    vision::multimodal_layout::{
        MropePositionSource, MultimodalEncoderKey, MultimodalEncoderOutputs,
        PackedMultimodalLayout, gather_packed_mrope_positions,
    },
};

pub mod config;
pub mod inputs_processor;
pub mod text;
pub mod vision;

pub use config::Config;

/// The vision tower a Qwen2-VL family member plugs into the shared text model and wrapper.
pub trait QwenVlVision: Sized + Send + Sync {
    type Config: Sync;
    fn new(
        cfg: &Self::Config,
        vb: ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self>;
    fn spatial_merge_size(cfg: &Self::Config) -> usize;
    fn forward(&self, xs: &Tensor, grid_thw: &Tensor) -> Result<Tensor>;
    fn residual_tensors(&self) -> Vec<(String, Tensor)>;
}

impl QwenVlVision for Qwen2VLVisionModel {
    type Config = config::VisionConfig;
    fn new(
        cfg: &Self::Config,
        vb: ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        Qwen2VLVisionModel::new(cfg, vb, comm)
    }
    fn spatial_merge_size(cfg: &Self::Config) -> usize {
        cfg.spatial_merge_size
    }
    fn forward(&self, xs: &Tensor, grid_thw: &Tensor) -> Result<Tensor> {
        Qwen2VLVisionModel::forward(self, xs, grid_thw)
    }
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Qwen2VLVisionModel::residual_tensors(self)
    }
}

pub type Qwen2VLModel = QwenVlModel<Qwen2VLVisionModel>;

/// 3D MRoPE position ids and per-row position deltas for the Qwen2-VL family.
pub fn compute_rope_index(
    input_ids: &Tensor,
    image_grid_thw: Option<&Tensor>,
    video_grid_thw: Option<&Tensor>,
    attention_mask: &AttentionMask,
    spatial_merge_size: usize,
    image_token_id: u32,
    video_token_id: u32,
) -> Result<(Tensor, Tensor)> {
    let (batch, seq_len) = input_ids.dims2()?;
    let input_rows = input_ids.to_vec2::<u32>()?;
    let masks = match attention_mask {
        AttentionMask::Custom(mask) => mask.to_dtype(DType::F32)?.to_vec2::<f32>()?,
        _ => vec![vec![1.; seq_len]; batch],
    };
    let image_grids = image_grid_thw
        .map(Tensor::to_vec2::<u32>)
        .transpose()?
        .unwrap_or_default();
    let video_grids = video_grid_thw
        .map(Tensor::to_vec2::<u32>)
        .transpose()?
        .unwrap_or_default();
    let mut image_index = 0;
    let mut video_index = 0;
    let mut data = vec![1i64; 3 * batch * seq_len];
    let mut deltas = Vec::with_capacity(batch);

    for batch_index in 0..batch {
        let valid = input_rows[batch_index]
            .iter()
            .zip(&masks[batch_index])
            .enumerate()
            .filter_map(|(index, (&token, &mask))| (mask != 0.).then_some((index, token)))
            .collect::<Vec<_>>();
        let mut positions = Vec::with_capacity(valid.len());
        let mut cursor = 0;
        let mut next_position = 0i64;

        while cursor < valid.len() {
            let media_start = valid[cursor..]
                .iter()
                .position(|(_, token)| *token == image_token_id || *token == video_token_id)
                .map(|offset| cursor + offset);
            let Some(media_start) = media_start else {
                for offset in 0..valid.len() - cursor {
                    let position = next_position + offset as i64;
                    positions.push([position; 3]);
                }
                break;
            };
            for offset in 0..media_start - cursor {
                let position = next_position + offset as i64;
                positions.push([position; 3]);
            }
            next_position += (media_start - cursor) as i64;

            let media_token = valid[media_start].1;
            let media_end = valid[media_start..]
                .iter()
                .position(|(_, token)| *token != media_token)
                .map_or(valid.len(), |offset| media_start + offset);
            let grid = if media_token == image_token_id {
                let grid = image_grids.get(image_index).ok_or_else(|| {
                    inference_tensor::Error::msg("missing image grid for Qwen placeholder")
                })?;
                image_index += 1;
                grid
            } else {
                let grid = video_grids.get(video_index).ok_or_else(|| {
                    inference_tensor::Error::msg("missing video grid for Qwen placeholder")
                })?;
                video_index += 1;
                grid
            };
            if grid.len() != 3
                || grid[1] % spatial_merge_size as u32 != 0
                || grid[2] % spatial_merge_size as u32 != 0
            {
                inference_tensor::bail!("invalid Qwen multimodal grid");
            }
            let (grid_t, grid_h, grid_w) = (
                grid[0] as usize,
                grid[1] as usize / spatial_merge_size,
                grid[2] as usize / spatial_merge_size,
            );
            let media_len = grid_t * grid_h * grid_w;
            if media_end - media_start != media_len {
                inference_tensor::bail!(
                    "Qwen placeholder length {} does not match grid output {}",
                    media_end - media_start,
                    media_len
                );
            }
            for t in 0..grid_t {
                for h in 0..grid_h {
                    for w in 0..grid_w {
                        positions.push([
                            next_position + t as i64,
                            next_position + h as i64,
                            next_position + w as i64,
                        ]);
                    }
                }
            }
            next_position += grid_t.max(grid_h).max(grid_w) as i64;
            cursor = media_end;
        }

        if positions.len() != valid.len() {
            inference_tensor::bail!("Qwen MRoPE position count mismatch");
        }
        let max_position = positions
            .iter()
            .flat_map(|position| position.iter())
            .copied()
            .max()
            .unwrap_or(-1);
        deltas.push(max_position + 1 - valid.len() as i64);
        for ((original_index, _), position) in valid.iter().zip(positions) {
            for axis in 0..3 {
                data[(axis * batch + batch_index) * seq_len + original_index] = position[axis];
            }
        }
    }
    if image_index != image_grids.len() || video_index != video_grids.len() {
        inference_tensor::bail!("Qwen grid count does not match placeholder count");
    }
    Ok((
        Tensor::from_vec(data, (3, batch, seq_len), input_ids.device())?,
        Tensor::from_vec(deltas, (batch, 1), input_ids.device())?,
    ))
}

pub struct QwenVlModel<V> {
    text: CausalLm,
    /// The text stack ropes 1D positions itself (EXAONE 4.5) instead of taking M-RoPE tables.
    flat_positions: bool,
    sliding_window: Option<usize>,
    vision: V,
    vision_prefix: &'static str,
    spatial_merge_size: usize,
    image_token_id: u32,
    video_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

pub fn insert_current_visual_outputs(
    encoder_outputs: &mut MultimodalEncoderOutputs,
    kind: MultimodalKind,
    hashes: &[u64],
    outputs: Vec<Tensor>,
) -> Result<()> {
    if hashes.len() != outputs.len() {
        inference_tensor::bail!(
            "Qwen has {} current {kind:?} outputs but {} hashes",
            outputs.len(),
            hashes.len()
        );
    }
    for (&hash, output) in hashes.iter().zip(outputs) {
        encoder_outputs.insert(MultimodalEncoderKey { kind, hash }, vec![output]);
    }
    Ok(())
}

impl<V: QwenVlVision> QwenVlModel<V> {
    pub fn new(
        cfg: &config::QwenVlConfig<V::Config>,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let (vision, vision_prefix) =
            Self::load_vision(&cfg.vision_config, &vb, &normal_loading_metadata)?;
        let text = text::text_model(
            cfg,
            vb.clone(),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self::assemble(
            text,
            false,
            vision,
            vision_prefix,
            V::spatial_merge_size(&cfg.vision_config),
            (cfg.image_token_id, cfg.video_token_id),
        ))
    }

    /// The tower under `visual` (or `vision_tower`), on the real device.
    fn load_vision(
        cfg: &V::Config,
        vb: &ShardedVarBuilder,
        normal_loading_metadata: &NormalLoadingMetadata,
    ) -> Result<(V, &'static str)> {
        let (vision_vb, vision_prefix) =
            if vb.contains_tensor("vision_tower.patch_embed.proj.weight") {
                (vb.pp("vision_tower"), "vision_tower")
            } else {
                (vb.pp("visual"), "visual")
            };
        let vision_vb = vision_vb.without_lora_registry();
        let vision = V::new(
            cfg,
            vision_vb.set_device(normal_loading_metadata.real_device.clone()),
            &normal_loading_metadata.mapper.get_comm_for(0)?,
        )?;
        Ok((vision, vision_prefix))
    }

    /// A tower beside another family's text stack; `flat_positions` when that stack ropes 1D positions itself.
    pub fn assemble(
        text: CausalLm,
        flat_positions: bool,
        vision: V,
        vision_prefix: &'static str,
        spatial_merge_size: usize,
        (image_token_id, video_token_id): (u32, u32),
    ) -> Self {
        Self {
            sliding_window: NormalModel::config(&text).sliding_window,
            text,
            flat_positions,
            vision,
            vision_prefix,
            spatial_merge_size,
            image_token_id,
            video_token_id,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(32))),
        }
    }

    fn encode_visual_items(
        &self,
        pixel_values: &Tensor,
        grid_thw: &Tensor,
        hashes: &[u64],
        modality: CacheModality,
    ) -> Result<Vec<Tensor>> {
        let grids = grid_thw.to_vec2::<u32>()?;
        if grids.len() != hashes.len() {
            inference_tensor::bail!(
                "Qwen visual grid count {} does not match hash count {}",
                grids.len(),
                hashes.len()
            );
        }
        let patch_counts = grids
            .iter()
            .map(|grid| grid.iter().map(|value| *value as usize).product::<usize>())
            .collect::<Vec<_>>();
        let output_counts = grids
            .iter()
            .map(|grid| {
                grid[0] as usize
                    * (grid[1] as usize / self.spatial_merge_size)
                    * (grid[2] as usize / self.spatial_merge_size)
            })
            .collect::<Vec<_>>();
        let mut outputs = vec![None; hashes.len()];
        let mut misses = Vec::new();
        {
            let mut cache = self
                .encoder_cache
                .lock()
                .expect("encoder cache lock poisoned");
            for (index, &hash) in hashes.iter().enumerate() {
                match cache.get(modality, hash) {
                    Some(cached) => {
                        outputs[index] = Some(cached[0].clone());
                    }
                    _ => {
                        misses.push(index);
                    }
                }
            }
        }
        if !misses.is_empty() {
            let mut pixel_offset = 0;
            let mut miss_pixels = Vec::with_capacity(misses.len());
            let mut miss_grids = Vec::with_capacity(misses.len());
            for (index, &patch_count) in patch_counts.iter().enumerate() {
                if misses.contains(&index) {
                    miss_pixels.push(pixel_values.narrow(0, pixel_offset, patch_count)?);
                    miss_grids.push(grid_thw.i(index)?);
                }
                pixel_offset += patch_count;
            }
            let encoded = self.vision.forward(
                &Tensor::cat(&miss_pixels, 0)?,
                &Tensor::stack(&miss_grids, 0)?,
            )?;
            let mut output_offset = 0;
            let mut cache = self
                .encoder_cache
                .lock()
                .expect("encoder cache lock poisoned");
            for &index in &misses {
                let output = encoded.narrow(0, output_offset, output_counts[index])?;
                output_offset += output_counts[index];
                cache.insert(modality, hashes[index], vec![output.clone()]);
                outputs[index] = Some(output);
            }
        }
        outputs
            .into_iter()
            .map(|output| {
                output.ok_or_else(|| inference_tensor::Error::msg("missing Qwen visual output"))
            })
            .collect()
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        args: Qwen2VLVisionSpecificArgs,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let Qwen2VLVisionSpecificArgs {
            input_ids_full,
            pixel_values_videos,
            image_grid_thw,
            video_grid_thw,
            rope_img_grid_thw,
            rope_vid_grid_thw,
            seqlens,
            continuous_img_pad,
            continuous_vid_pad,
            image_hashes,
            video_hashes,
            packed_layout,
            prompt_position_ids,
        } = args;
        let (input_ids_full, image_hashes, video_hashes) = (
            &input_ids_full,
            image_hashes.as_slice(),
            video_hashes.as_slice(),
        );
        let (packed_layout, prompt_position_ids) =
            (packed_layout.as_ref(), prompt_position_ids.as_ref());

        let input_embeds = if pixel_values.is_some() || pixel_values_videos.is_some() {
            let mut xs = self.text.get_input_embeddings(input_ids)?;
            let mut packed_encoder_outputs = MultimodalEncoderOutputs::new();

            if let Some(pixel_values) = pixel_values {
                let mut pixel_values = pixel_values;
                let ndim = pixel_values.dims().len();
                if ndim > 2 {
                    let last_dim = pixel_values.dim(ndim - 1)?;
                    pixel_values = pixel_values.reshape(((), last_dim))?;
                }
                let grid_thw = image_grid_thw
                    .as_ref()
                    .context("pixel_values require image_grid_thw")?;

                let per_image = if image_hashes.is_empty() {
                    None
                } else {
                    Some(self.encode_visual_items(
                        &pixel_values,
                        grid_thw,
                        image_hashes,
                        CacheModality::Image,
                    )?)
                };
                let image_embeds = match &per_image {
                    Some(outputs) => Tensor::cat(outputs, 0)?,
                    None => self.vision.forward(&pixel_values, grid_thw)?,
                }
                .to_dtype(self.text.embed_dtype())?;

                if packed_layout.is_some() {
                    insert_current_visual_outputs(
                        &mut packed_encoder_outputs,
                        MultimodalKind::Image,
                        image_hashes,
                        per_image.unwrap_or_default(),
                    )?;
                } else {
                    let mut offset = 0;
                    for (batch, batch_ids) in continuous_img_pad.iter().enumerate() {
                        for &(start, end) in batch_ids {
                            let len = end - start;
                            xs = xs.slice_assign(
                                &[batch..batch + 1, start..end, 0..xs.dim(2)?],
                                &image_embeds.narrow(0, offset, len)?.unsqueeze(0)?,
                            )?;
                            offset += len;
                        }
                    }
                }
            }

            if let Some(pixel_values_videos) = pixel_values_videos {
                let grid = video_grid_thw
                    .as_ref()
                    .context("pixel_values_videos require video_grid_thw")?;
                let per_video = if video_hashes.is_empty() {
                    None
                } else {
                    Some(self.encode_visual_items(
                        &pixel_values_videos,
                        grid,
                        video_hashes,
                        CacheModality::Video,
                    )?)
                };
                let video_embeds = match &per_video {
                    Some(outputs) => Tensor::cat(outputs, 0)?,
                    None => self.vision.forward(&pixel_values_videos, grid)?,
                }
                .to_dtype(self.text.embed_dtype())?;

                if packed_layout.is_some() {
                    insert_current_visual_outputs(
                        &mut packed_encoder_outputs,
                        MultimodalKind::Video,
                        video_hashes,
                        per_video.unwrap_or_default(),
                    )?;
                } else {
                    let mut offset = 0;
                    for (batch, batch_ids) in continuous_vid_pad.iter().enumerate() {
                        for &(start, end) in batch_ids {
                            let len = end - start;
                            xs = xs.slice_assign(
                                &[batch..batch + 1, start..end, 0..xs.dim(2)?],
                                &video_embeds.narrow(0, offset, len)?.unsqueeze(0)?,
                            )?;
                            offset += len;
                        }
                    }
                }
            }

            if let Some(layout) = packed_layout {
                layout.splice_embeddings(&xs, &packed_encoder_outputs)?
            } else {
                xs
            }
        } else {
            self.text.get_input_embeddings(input_ids)?
        };

        // the stack masks and ropes 1D positions as a text model does, the verify step's rows included
        if self.flat_positions {
            return self.text.forward_embeds(input_ids, input_embeds, ctx);
        }
        let seqlen_offsets = ctx.seqlen_offsets();
        let attention_mask = CausalMasker.make_causal_mask(
            input_ids,
            &seqlen_offsets as &dyn PastKvLenCache,
            self.text.embed_dtype(),
            &CausalMaskConfig::default(),
        )?;
        let sliding_attention_mask = CausalMasker.make_causal_mask(
            input_ids,
            &seqlen_offsets as &dyn PastKvLenCache,
            self.text.embed_dtype(),
            &CausalMaskConfig {
                sliding_window: self.sliding_window,
                ..Default::default()
            },
        )?;
        let has_mask = !matches!(attention_mask, AttentionMask::None);
        let mapper = self.text.stack_mapper();
        let masks = LayerMasks::new(
            Some(DeviceMappedMask::new(attention_mask, mapper)?),
            Some(DeviceMappedMask::new(sliding_attention_mask, mapper)?),
            None,
        );
        let decode_position_ids = if rope_img_grid_thw.is_none() && rope_vid_grid_thw.is_none() {
            crate::vision::mrope::text_decode_mrope_position_ids_from_context(input_ids, ctx)?
        } else {
            None
        };
        let position_ids = if let Some(position_ids) = prompt_position_ids {
            position_ids.clone()
        } else if let Some(position_ids) = decode_position_ids {
            position_ids
        } else {
            let mut ropeidx_attn_mask_bs = Vec::new();
            let max_seqlens = *seqlens.iter().max().unwrap();
            for len in &seqlens {
                ropeidx_attn_mask_bs.push(Tensor::new(
                    [vec![1f32; *len], vec![0f32; max_seqlens - len]].concat(),
                    input_ids.device(),
                )?);
            }
            let ropeidx_attn_mask = Tensor::stack(&ropeidx_attn_mask_bs, 0)?;
            let ropeidx_input_ids = if packed_layout.is_some() {
                input_ids_full
            } else if has_mask {
                input_ids
            } else {
                input_ids_full
            };
            let (position_ids, mrope_position_deltas) = compute_rope_index(
                ropeidx_input_ids,
                rope_img_grid_thw.as_ref(),
                rope_vid_grid_thw.as_ref(),
                &AttentionMask::Custom(ropeidx_attn_mask),
                self.spatial_merge_size,
                self.image_token_id,
                self.video_token_id,
            )?;

            if packed_layout.is_some() {
                let sources = (0..seqlens.len())
                    .map(|batch| {
                        Ok(MropePositionSource {
                            position_ids: position_ids.i((.., batch, ..))?.unsqueeze(1)?,
                            delta: mrope_position_deltas.i((batch, 0))?.to_scalar::<i64>()?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let queries = seqlens.iter().map(|len| 0..*len).collect::<Vec<_>>();
                gather_packed_mrope_positions(&sources, &queries, input_ids.device())?
            } else if has_mask {
                position_ids
            } else {
                crate::vision::mrope::mrope_position_ids_for_input(
                    &position_ids,
                    &mrope_position_deltas,
                    input_ids,
                    seqlen_offsets,
                )?
            }
        };
        let (cos, sin) = self
            .text
            .mrope_tables(&position_ids, input_embeds.dtype())?;
        ctx.set_rope_tables(cos, sin);
        self.text.forward_with_masks(input_embeds, &masks, ctx)
    }
}

pub struct Qwen2VLVisionSpecificArgs {
    pub input_ids_full: Tensor,
    pub pixel_values_videos: Option<Tensor>,
    pub image_grid_thw: Option<Tensor>,
    pub video_grid_thw: Option<Tensor>,
    pub rope_img_grid_thw: Option<Tensor>,
    pub rope_vid_grid_thw: Option<Tensor>,
    pub seqlens: Vec<usize>,
    pub continuous_img_pad: Vec<Vec<(usize, usize)>>,
    pub continuous_vid_pad: Vec<Vec<(usize, usize)>>,
    pub image_hashes: Vec<u64>,
    pub video_hashes: Vec<u64>,
    pub packed_layout: Option<PackedMultimodalLayout>,
    pub prompt_position_ids: Option<Tensor>,
}

impl Qwen2VLVisionSpecificArgs {
    /// The image pixels of a forward's `pixel_values`: a video sent there moves to `pixel_values_videos`, and the rope
    /// grids default to the media's own.
    pub(crate) fn split_pixels(&mut self, pixel_values: Option<Tensor>) -> Option<Tensor> {
        if self.pixel_values_videos.is_none()
            && self.image_grid_thw.is_none()
            && self.video_grid_thw.is_some()
        {
            self.pixel_values_videos = pixel_values.clone();
        }
        self.rope_img_grid_thw = self
            .rope_img_grid_thw
            .take()
            .or(self.image_grid_thw.clone());
        self.rope_vid_grid_thw = self
            .rope_vid_grid_thw
            .take()
            .or(self.video_grid_thw.clone());
        self.image_grid_thw
            .is_some()
            .then_some(pixel_values)
            .flatten()
    }
}

// the text stack drafts with its MTP head (EXAONE 4.5's), when it has one
inference_nn::delegate_speculative_target!(@generic [V: QwenVlVision] QwenVlModel<V>, text: CausalLm);

impl<V: QwenVlVision> crate::model::BlockDiffusionMixin for QwenVlModel<V> {}

impl<V: QwenVlVision> MultimodalModel for QwenVlModel<V> {
    fn supports_packed_prefill(&self) -> bool {
        true
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut crate::model::ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut args: Qwen2VLVisionSpecificArgs = *model_specific_args
            .downcast()
            .expect("Cannot downcast into `Qwen2VLVisionSpecificArgs`");
        let pixel_values = args.split_pixels(pixel_values);
        self.forward(input_ids, pixel_values, args, ctx)
    }
    fn cache(&self) -> &EitherCache {
        NormalModel::cache(&self.text)
    }
    fn device(&self) -> &Device {
        NormalModel::device(&self.text)
    }
    fn max_seq_len(&self) -> usize {
        NormalModel::max_seq_len(&self.text)
    }
    fn config(&self) -> &ModelConfigMetadata {
        NormalModel::config(&self.text)
    }
    // the text model's, with its layers' windows
    fn model_config(
        &self,
    ) -> std::sync::Arc<dyn inference_nn::paged_attention::ModelConfigLike + Send + Sync> {
        inference_nn::model::NormalModel::model_config(&self.text)
    }
    fn default_model_specific_args(&self, input_ids: &Tensor) -> Box<dyn Any> {
        assert_eq!(input_ids.dims()[0], 1);
        Box::new(Qwen2VLVisionSpecificArgs {
            input_ids_full: input_ids.clone(),
            pixel_values_videos: None,
            image_grid_thw: None,
            video_grid_thw: None,
            rope_img_grid_thw: None,
            rope_vid_grid_thw: None,
            seqlens: vec![input_ids.dims()[1]],
            continuous_img_pad: vec![],
            continuous_vid_pad: vec![],
            image_hashes: vec![],
            video_hashes: vec![],
            packed_layout: None,
            prompt_position_ids: None,
        })
    }
    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
    fn encoder_cache_counters(
        &self,
    ) -> Option<(
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<std::sync::atomic::AtomicUsize>,
    )> {
        Some(
            self.encoder_cache
                .lock()
                .expect("encoder cache poisoned")
                .counters(),
        )
    }
}

impl<V: QwenVlVision> IsqModel for QwenVlModel<V> {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.extend(self.text.residual_tensors());
        uvb.pp(self.vision_prefix)
            .extend(self.vision.residual_tensors());
        uvb.to_safetensors()
    }
}

impl<V: QwenVlVision> AnyMoeBaseModelMixin for QwenVlModel<V> {}

#[cfg(test)]
mod tests {
    use super::*;

    const ENCODER_CACHE_CAPACITY: usize = 32;
    const EVICTION_BATCH_SIZE: usize = ENCODER_CACHE_CAPACITY + 1;

    #[test]
    fn current_visual_outputs_outlive_encoder_lru_eviction() -> Result<()> {
        let hashes = (0..EVICTION_BATCH_SIZE as u64).collect::<Vec<_>>();
        let outputs = (0..EVICTION_BATCH_SIZE)
            .map(|index| Tensor::new(&[index as f32], &Device::Cpu))
            .collect::<Result<Vec<_>>>()?;
        let mut cache = EncoderCacheManager::new(ENCODER_CACHE_CAPACITY);
        for (&hash, output) in hashes.iter().zip(&outputs) {
            cache.insert(CacheModality::Image, hash, vec![output.clone()]);
        }
        assert!(cache.get(CacheModality::Image, hashes[0]).is_none());

        let mut packed = MultimodalEncoderOutputs::new();
        insert_current_visual_outputs(&mut packed, MultimodalKind::Image, &hashes, outputs)?;
        assert_eq!(packed.len(), EVICTION_BATCH_SIZE);
        assert_eq!(
            packed[&MultimodalEncoderKey {
                kind: MultimodalKind::Image,
                hash: hashes[0],
            }][0]
                .to_vec1::<f32>()?,
            vec![0.]
        );
        Ok(())
    }

    #[test]
    fn mrope_positions_preserve_ragged_image_and_video_rows() -> Result<()> {
        let input_ids = Tensor::new(
            &[
                [10u32, 20, 20, 20, 20, 11, 7, 0],
                [8, 30, 30, 30, 30, 9, 0, 0],
            ],
            &Device::Cpu,
        )?;
        let mask = Tensor::new(
            &[
                [1f32, 1., 1., 1., 1., 1., 1., 0.],
                [1., 1., 1., 1., 1., 1., 0., 0.],
            ],
            &Device::Cpu,
        )?;
        let image_grid = Tensor::new(&[[1u32, 4, 4]], &Device::Cpu)?;
        let video_grid = Tensor::new(&[[2u32, 2, 4]], &Device::Cpu)?;
        let (positions, deltas) = compute_rope_index(
            &input_ids,
            Some(&image_grid),
            Some(&video_grid),
            &AttentionMask::Custom(mask),
            2,
            20,
            30,
        )?;

        assert_eq!(positions.dims(), &[3, 2, 8]);
        assert_eq!(
            positions.i((0, 0))?.to_vec1::<i64>()?,
            vec![0, 1, 1, 1, 1, 3, 4, 1]
        );
        assert_eq!(
            positions.i((1, 0))?.to_vec1::<i64>()?,
            vec![0, 1, 1, 2, 2, 3, 4, 1]
        );
        assert_eq!(
            positions.i((2, 1))?.to_vec1::<i64>()?,
            vec![0, 1, 2, 1, 2, 3, 1, 1]
        );
        assert_eq!(deltas.to_vec2::<i64>()?, vec![vec![-2], vec![-2]]);
        Ok(())
    }

    #[test]
    fn mrope_rejects_placeholder_grid_mismatch() -> Result<()> {
        let input_ids = Tensor::new(&[[20u32, 20, 20]], &Device::Cpu)?;
        let image_grid = Tensor::new(&[[1u32, 4, 4]], &Device::Cpu)?;
        let result = compute_rope_index(
            &input_ids,
            Some(&image_grid),
            None,
            &AttentionMask::None,
            2,
            20,
            30,
        );
        assert!(result.is_err());
        Ok(())
    }
}
