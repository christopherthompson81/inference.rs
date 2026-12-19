#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    any::Any,
    sync::{Arc, Mutex},
};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Context, Device, Result, Tensor};

use crate::{
    amoe::{AnyMoeBaseModelMixin, AnyMoeConfig, AnyMoeExpertType, MlpLayer},
    kv_cache::EitherCache,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata,
        block_hash::MultimodalKind,
        encoder_cache::{CacheModality, EncoderCacheManager},
    },
    qwen2vl::insert_current_visual_outputs,
    utils::unvarbuilder::UnVarBuilder,
    vision::multimodal_layout::{MultimodalEncoderOutputs, PackedMultimodalLayout},
};

pub mod config;
pub mod inputs_processor;
mod speculative;
pub mod text;
pub mod vision;

pub use config::Config;
use text::TextModel;
use vision::VisionModel;

const ENCODER_CACHE_CAPACITY: usize = 32;

fn split_model_builders(
    vb: ShardedVarBuilder,
    vision_device: &Device,
) -> (ShardedVarBuilder, ShardedVarBuilder) {
    let vision = vb
        .clone()
        .without_lora_registry()
        .set_device(vision_device.clone());
    (vision, vb)
}

const VISION_WEIGHT_SENTINEL: &str = "model.vision_tower.patch_embedder.patch_embedding.weight";

pub struct MuseGlimmerModel {
    text: TextModel,
    vision: Option<VisionModel>,
    merge_size: usize,
    video_pool_factor: usize,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl MuseGlimmerModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        if cfg.quantization_config.is_some() {
            cfg.text_config.quantization_config = cfg.quantization_config.clone();
        }
        cfg.validate()?;
        let comm = normal_loading_metadata.mapper.get_comm_for(0)?;
        let (vision_vb, text_vb) = split_model_builders(vb, &normal_loading_metadata.real_device);
        let vision = if vision_vb.contains_tensor(VISION_WEIGHT_SENTINEL) {
            Some(VisionModel::new(&cfg, vision_vb, &comm, is_gptx)?)
        } else {
            None
        };
        let text = TextModel::new(
            &cfg.text_config,
            text_vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            text,
            vision,
            merge_size: cfg.vision_config.merge_size,
            video_pool_factor: cfg.vision_config.video_pool_factor(),
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_CAPACITY))),
        })
    }

    fn split_outputs(
        &self,
        encoded: &Tensor,
        grids: &[[u32; 3]],
        is_video: bool,
    ) -> Result<Vec<Tensor>> {
        let divisor = self.merge_size * if is_video { self.video_pool_factor } else { 1 };
        let mut offset = 0usize;
        let mut outputs = Vec::with_capacity(grids.len());
        for [frames, height, width] in grids {
            let count =
                *frames as usize * (*height as usize / divisor) * (*width as usize / divisor);
            outputs.push(encoded.narrow(0, offset, count)?);
            offset += count;
        }
        if offset != encoded.dim(0)? {
            inference_tensor::bail!(
                "Muse-Glimmer vision produced {} tokens, expected {offset}",
                encoded.dim(0)?
            );
        }
        Ok(outputs)
    }

    fn encode_visual_items(
        &self,
        pixel_values: &Tensor,
        grid_thw: &Tensor,
        hashes: &[u64],
        modality: CacheModality,
    ) -> Result<Vec<Tensor>> {
        let vision = self.vision.as_ref().ok_or_else(|| {
            inference_tensor::Error::msg(
                "Muse-Glimmer was loaded without a vision projector; pass an mmproj to process images or video",
            )
        })?;
        let is_video = modality == CacheModality::Video;
        let divisor = self.merge_size * if is_video { self.video_pool_factor } else { 1 };
        let grids = grid_thw
            .to_vec2::<u32>()?
            .into_iter()
            .map(|grid| [grid[0], grid[1], grid[2]])
            .collect::<Vec<_>>();
        if hashes.is_empty() {
            let encoded = vision.forward(pixel_values, grid_thw, is_video)?;
            return self.split_outputs(&encoded, &grids, is_video);
        }
        if grids.len() != hashes.len() {
            inference_tensor::bail!(
                "Muse-Glimmer {modality:?} grid count {} does not match hash count {}",
                grids.len(),
                hashes.len()
            );
        }
        let patch_counts = grids
            .iter()
            .map(|[frames, height, width]| (*frames * *height * *width) as usize)
            .collect::<Vec<_>>();
        let mut outputs = vec![None; hashes.len()];
        let mut misses = Vec::new();
        {
            let mut cache = self
                .encoder_cache
                .lock()
                .expect("Muse-Glimmer encoder cache poisoned");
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
            let mut pixel_offset = 0usize;
            let mut miss_pixels = Vec::with_capacity(misses.len());
            let mut miss_grids = Vec::with_capacity(misses.len());
            for (index, &patch_count) in patch_counts.iter().enumerate() {
                if misses.contains(&index) {
                    miss_pixels.push(pixel_values.narrow(0, pixel_offset, patch_count)?);
                    miss_grids.push(grid_thw.get(index)?);
                }
                pixel_offset += patch_count;
            }
            let encoded = vision.forward(
                &Tensor::cat(&miss_pixels, 0)?,
                &Tensor::stack(&miss_grids, 0)?,
                is_video,
            )?;
            let miss_grid_values = misses.iter().map(|&index| grids[index]).collect::<Vec<_>>();
            let miss_outputs = self.split_outputs(&encoded, &miss_grid_values, is_video)?;
            let mut cache = self
                .encoder_cache
                .lock()
                .expect("Muse-Glimmer encoder cache poisoned");
            for ((&index, output), grid) in misses.iter().zip(miss_outputs).zip(miss_grid_values) {
                let expected =
                    grid[0] as usize * (grid[1] as usize / divisor) * (grid[2] as usize / divisor);
                debug_assert_eq!(output.dim(0)?, expected);
                cache.insert(modality, hashes[index], vec![output.clone()]);
                outputs[index] = Some(output);
            }
        }
        outputs
            .into_iter()
            .map(|output| {
                output.ok_or_else(|| {
                    inference_tensor::Error::msg("missing Muse-Glimmer vision output")
                })
            })
            .collect()
    }

    fn splice_ranges(
        mut input_embeds: Tensor,
        outputs: &[Tensor],
        ranges: &[Vec<(usize, usize)>],
        modality: &str,
    ) -> Result<Tensor> {
        let encoded = Tensor::cat(outputs, 0)?;
        let mut offset = 0usize;
        for (batch, batch_ranges) in ranges.iter().enumerate() {
            for &(start, end) in batch_ranges {
                if end < start {
                    inference_tensor::bail!(
                        "Muse-Glimmer {modality} placeholder range is reversed"
                    );
                }
                let len = end - start;
                if offset + len > encoded.dim(0)? {
                    inference_tensor::bail!(
                        "Muse-Glimmer {modality} placeholders require more encoded tokens than available"
                    );
                }
                input_embeds = input_embeds.slice_assign(
                    &[batch..batch + 1, start..end, 0..input_embeds.dim(2)?],
                    &encoded.narrow(0, offset, len)?.unsqueeze(0)?,
                )?;
                offset += len;
            }
        }
        if offset != encoded.dim(0)? {
            inference_tensor::bail!(
                "Muse-Glimmer has {} unused encoded {modality} tokens",
                encoded.dim(0)? - offset
            );
        }
        Ok(input_embeds)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inner(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        pixel_values_videos: Option<Tensor>,
        image_grid_thw: Option<Tensor>,
        video_grid_thw: Option<Tensor>,
        continuous_img_pad: Vec<Vec<(usize, usize)>>,
        continuous_vid_pad: Vec<Vec<(usize, usize)>>,
        image_hashes: &[u64],
        video_hashes: &[u64],
        packed_layout: Option<&PackedMultimodalLayout>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut input_embeds = self.text.embed_tokens(input_ids)?;
        let mut packed_outputs = MultimodalEncoderOutputs::new();

        if let Some(pixel_values) = pixel_values {
            let grid = image_grid_thw
                .as_ref()
                .context("Muse-Glimmer image pixels require image_grid_thw")?;
            let outputs =
                self.encode_visual_items(&pixel_values, grid, image_hashes, CacheModality::Image)?;
            if packed_layout.is_some() {
                insert_current_visual_outputs(
                    &mut packed_outputs,
                    MultimodalKind::Image,
                    image_hashes,
                    outputs,
                )?;
            } else {
                input_embeds =
                    Self::splice_ranges(input_embeds, &outputs, &continuous_img_pad, "image")?;
            }
        }

        if let Some(pixel_values_videos) = pixel_values_videos {
            if self
                .vision
                .as_ref()
                .is_some_and(VisionModel::collapsed_temporal)
            {
                inference_tensor::bail!(
                    "this Muse-Glimmer GGUF projector collapsed temporal patch weights and cannot process video"
                );
            }
            let grid = video_grid_thw
                .as_ref()
                .context("Muse-Glimmer video pixels require video_grid_thw")?;
            let outputs = self.encode_visual_items(
                &pixel_values_videos,
                grid,
                video_hashes,
                CacheModality::Video,
            )?;
            if packed_layout.is_some() {
                insert_current_visual_outputs(
                    &mut packed_outputs,
                    MultimodalKind::Video,
                    video_hashes,
                    outputs,
                )?;
            } else {
                input_embeds =
                    Self::splice_ranges(input_embeds, &outputs, &continuous_vid_pad, "video")?;
            }
        }

        if let Some(layout) = packed_layout {
            input_embeds = layout.splice_embeddings(&input_embeds, &packed_outputs)?;
        }
        self.text.forward_embeds(input_ids, input_embeds, ctx)
    }
}

#[derive(Default)]
pub struct MuseGlimmerSpecificArgs {
    pub pixel_values_videos: Option<Tensor>,
    pub image_grid_thw: Option<Tensor>,
    pub video_grid_thw: Option<Tensor>,
    pub continuous_img_pad: Vec<Vec<(usize, usize)>>,
    pub continuous_vid_pad: Vec<Vec<(usize, usize)>>,
    pub image_hashes: Vec<u64>,
    pub video_hashes: Vec<u64>,
    pub packed_layout: Option<PackedMultimodalLayout>,
}

impl crate::model::BlockDiffusionMixin for MuseGlimmerModel {}

impl MultimodalModel for MuseGlimmerModel {
    fn supports_packed_prefill(&self) -> bool {
        self.text.supports_packed_prefill()
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let MuseGlimmerSpecificArgs {
            pixel_values_videos,
            image_grid_thw,
            video_grid_thw,
            continuous_img_pad,
            continuous_vid_pad,
            image_hashes,
            video_hashes,
            packed_layout,
        } = *model_specific_args
            .downcast()
            .expect("Cannot downcast into MuseGlimmerSpecificArgs");
        let video_pixels = pixel_values_videos.or_else(|| {
            (image_grid_thw.is_none() && video_grid_thw.is_some())
                .then(|| pixel_values.clone())
                .flatten()
        });
        let image_pixels = image_grid_thw.is_some().then_some(pixel_values).flatten();
        self.forward_inner(
            input_ids,
            image_pixels,
            video_pixels,
            image_grid_thw,
            video_grid_thw,
            continuous_img_pad,
            continuous_vid_pad,
            &image_hashes,
            &video_hashes,
            packed_layout.as_ref(),
            ctx,
        )
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(MuseGlimmerSpecificArgs::default())
    }

    fn supports_decode_graphs(&self) -> bool {
        true
    }

    // measured and checked under `scripts/vulkan_replay_check.py` (0 nats across solo and batched decode)
    fn replays_vulkan_decode(&self) -> bool {
        true
    }

    fn cache(&self) -> &EitherCache {
        &self.text.cache
    }

    fn device(&self) -> &Device {
        &self.text.device
    }

    fn max_seq_len(&self) -> usize {
        self.text.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.text.cfg
    }

    fn model_config(&self) -> Arc<dyn crate::paged_attention::ModelConfigLike + Send + Sync> {
        self.text.model_config_like()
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
                .expect("Muse-Glimmer encoder cache poisoned")
                .counters(),
        )
    }
}

impl IsqModel for MuseGlimmerModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.extend(self.text.residual_tensors());
        if let Some(vision) = &self.vision {
            uvb.extend(vision.residual_tensors());
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for MuseGlimmerModel {
    fn get_mlps(&self) -> Vec<&dyn MlpLayer> {
        self.text.get_mlps()
    }

    fn get_mlps_mut(&mut self) -> Vec<&mut Box<dyn MlpLayer>> {
        self.text.get_mlps_mut()
    }

    fn create_anymoe_layers(
        &mut self,
        additional_vbs: Vec<ShardedVarBuilder>,
        config: AnyMoeConfig,
        layer_prefix: (String, String),
        layers: Vec<usize>,
        expert_type: AnyMoeExpertType,
        gate_vb: Option<ShardedVarBuilder>,
    ) -> Result<()> {
        self.text.create_anymoe_layers(
            additional_vbs,
            config,
            layer_prefix,
            layers,
            expert_type,
            gate_vb,
        )
    }

    fn amoe_supported(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use inference_quant::{LoraLayerRegistry, ShardedSafeTensors};
    use inference_tensor::{DType, Tensor};

    use super::*;

    #[test]
    fn dynamic_lora_registry_is_limited_to_text_sites() {
        let registry = Arc::new(LoraLayerRegistry::new());
        let vb =
            ShardedSafeTensors::wrap(HashMap::<String, Tensor>::new(), DType::F32, Device::Cpu)
                .with_lora_registry(registry.clone());
        let (vision_vb, text_vb) = split_model_builders(vb, &Device::Cpu);

        assert!(vision_vb.lora_registry().is_none());
        assert!(
            text_vb
                .lora_registry()
                .is_some_and(|text_registry| Arc::ptr_eq(text_registry, &registry))
        );
        assert_eq!(
            text_vb
                .pp("model")
                .pp("language_model")
                .pp("layers")
                .pp(0)
                .pp("self_attn")
                .pp("q_proj")
                .prefix(),
            "model.language_model.layers.0.self_attn.q_proj"
        );
        assert!(
            vision_vb
                .pp("model")
                .pp("vision_tower")
                .pp("layers")
                .pp(0)
                .pp("attn")
                .pp("q_proj")
                .lora_registry()
                .is_none()
        );
    }
}
