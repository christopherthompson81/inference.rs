//! Qwen3-Omni thinker (`Qwen3OmniMoeForConditionalGeneration`): Qwen3-VL-MoE text, Qwen3-VL vision tower with
//! deepstack mergers, and the AuT audio encoder shared with Qwen3-ASR.

pub mod config;
pub mod inputs_processor;

use std::{
    any::Any,
    collections::HashMap,
    sync::{Arc, Mutex},
};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::AttentionMask,
    decoder::{CausalLm, LayerMasks},
    device_map::DeviceMappedMask,
    kv_cache::EitherCache,
    layers::{CausalMasker, masker::CausalMaskConfig, masker::PastKvLenCache},
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata,
        block_hash::MultimodalKind,
        encoder_cache::{CacheModality, EncoderCacheManager},
    },
    qwen2vl::Qwen2VLVisionSpecificArgs,
    qwen3_asr::{AudioClip, audio::AudioEncoder, config::Layout as AudioLayout},
    qwen3_vl::{
        VisionTokens, encode_media, insert_current_visual_outputs, merge_visual_deepstack,
        splice_media,
    },
    utils::unvarbuilder::UnVarBuilder,
    vision::{multimodal_layout::MultimodalEncoderOutputs, qwen3_vl::Qwen3VLVisionModel},
};

pub use config::Config;

const MODEL: &str = "Qwen3-Omni";

pub struct Qwen3OmniSpecificArgs {
    pub vision: Qwen2VLVisionSpecificArgs,
    pub audio: Vec<AudioClip>,
}

pub struct Qwen3OmniMoeModel {
    text: CausalLm,
    vision: Qwen3VLVisionModel,
    audio: AudioEncoder,
    tokens: VisionTokens,
    audio_token_id: u32,
    tmrope: crate::vision::mrope::TmRopeConfig,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl Qwen3OmniMoeModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let thinker = &cfg.thinker_config;
        let device = normal_loading_metadata.real_device.clone();
        let tower_vb = vb
            .clone()
            .without_lora_registry()
            .set_device(device.clone());
        let vision =
            Qwen3VLVisionModel::new(&thinker.vision_config, tower_vb.pp("thinker.visual"))?;
        let audio = AudioEncoder::new(
            &thinker.audio_config,
            tower_vb,
            AudioLayout::Original,
            &device,
        )?;
        let mut text_config = thinker.text_config.clone();
        if let Some(quant) = cfg
            .quantization_config
            .as_ref()
            .or(thinker.quantization_config.as_ref())
        {
            text_config.quantization_config = Some(quant.clone());
        }
        let text = CausalLm::new_inner(
            &text_config.decoder_spec(thinker.tie_word_embeddings),
            vb.pp("thinker.model"),
            vb.pp("thinker.lm_head"),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            text,
            vision,
            audio,
            tokens: VisionTokens {
                spatial_merge_size: thinker.vision_config.spatial_merge_size,
                image_token_id: thinker.image_token_id,
                video_token_id: thinker.video_token_id,
                vision_start_token_id: thinker.vision_start_token_id,
                vision_end_token_id: thinker.vision_end_token_id,
            },
            audio_token_id: thinker.audio_token_id,
            tmrope: crate::vision::mrope::TmRopeConfig {
                spatial_merge_size: thinker.vision_config.spatial_merge_size,
                image_token_id: thinker.image_token_id,
                video_token_id: thinker.video_token_id,
                audio_token_id: thinker.audio_token_id,
                position_id_per_seconds: thinker.position_id_per_seconds,
                seconds_per_chunk: thinker.seconds_per_chunk,
            },
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(32))),
        })
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        args: Qwen3OmniSpecificArgs,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let Qwen3OmniSpecificArgs {
            vision:
                Qwen2VLVisionSpecificArgs {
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
                },
            audio,
        } = args;
        let seqlen_offsets = ctx.seqlen_offsets();
        let mut attention_mask = CausalMasker.make_causal_mask(
            input_ids,
            &seqlen_offsets as &dyn PastKvLenCache,
            self.text.embed_dtype(),
            &CausalMaskConfig::default(),
        )?;
        if !ctx.is_first_prompt_chunk() {
            attention_mask = AttentionMask::None;
        }

        let mut input_embeds = self.text.get_input_embeddings(input_ids)?;
        let (batch_size, seq_len, _) = input_embeds.dims3()?;
        let device = input_embeds.device().clone();
        let encode = |pixel_values: &Tensor, grid_thw: &Tensor, hashes: &[u64], modality| {
            encode_media(
                &self.vision,
                &self.encoder_cache,
                self.tokens.spatial_merge_size,
                pixel_values,
                grid_thw,
                hashes,
                modality,
                (&device, self.text.embed_dtype()),
            )
        };
        let mut packed_encoder_outputs = MultimodalEncoderOutputs::new();

        let mut image = None;
        if let Some(pixel_values) = &pixel_values {
            let Some(grid_thw) = image_grid_thw.as_ref() else {
                inference_tensor::bail!("pixel_values require image_grid_thw");
            };
            let media = encode(pixel_values, grid_thw, &image_hashes, CacheModality::Image)?;
            if packed_layout.is_some() {
                insert_current_visual_outputs(
                    &mut packed_encoder_outputs,
                    MultimodalKind::Image,
                    &image_hashes,
                    media.per_item.unwrap_or_default(),
                )?;
            } else {
                let (embeds, mask) =
                    splice_media(input_embeds, &media.embeds, &continuous_img_pad, "Image")?;
                input_embeds = embeds;
                image = Some((mask, media.deepstack));
            }
        }

        let mut video = None;
        if let Some(pixel_values_videos) = &pixel_values_videos {
            let Some(grid_thw) = video_grid_thw.as_ref() else {
                inference_tensor::bail!("pixel_values_videos require video_grid_thw");
            };
            let media = encode(
                pixel_values_videos,
                grid_thw,
                &video_hashes,
                CacheModality::Video,
            )?;
            if packed_layout.is_some() {
                insert_current_visual_outputs(
                    &mut packed_encoder_outputs,
                    MultimodalKind::Video,
                    &video_hashes,
                    media.per_item.unwrap_or_default(),
                )?;
            } else {
                let (embeds, mask) =
                    splice_media(input_embeds, &media.embeds, &continuous_vid_pad, "Video")?;
                input_embeds = embeds;
                video = Some((mask, media.deepstack));
            }
        }
        let (legacy_visual_pos_masks, legacy_deepstack_visual_embeds) =
            merge_visual_deepstack(image, video)?;

        let (visual_pos_masks, deepstack_visual_embeds) = if let Some(layout) = &packed_layout {
            input_embeds = layout.splice_embeddings(&input_embeds, &packed_encoder_outputs)?;
            let destinations = layout.destination_positions(0);
            let mut visual_mask = Tensor::zeros((batch_size * seq_len,), DType::F32, &device)?;
            if !destinations.is_empty() {
                let indices = Tensor::from_vec(
                    destinations
                        .iter()
                        .map(|position| {
                            u32::try_from(*position).map_err(inference_tensor::Error::wrap)
                        })
                        .collect::<Result<Vec<_>>>()?,
                    destinations.len(),
                    &device,
                )?;
                visual_mask = visual_mask.scatter_add(
                    &indices,
                    &Tensor::ones(destinations.len(), DType::F32, &device)?,
                    0,
                )?;
            }
            let visual_mask = visual_mask
                .reshape((batch_size, seq_len))?
                .to_dtype(DType::U8)?;
            let output_count = packed_encoder_outputs
                .values()
                .map(Vec::len)
                .min()
                .unwrap_or(1);
            let mut deepstack = Vec::with_capacity(output_count.saturating_sub(1));
            for output in 1..output_count {
                let outputs = packed_encoder_outputs
                    .iter()
                    .map(|(key, values)| (*key, vec![values[output].clone()]))
                    .collect::<HashMap<_, _>>();
                deepstack.push(layout.gather_output_embeddings(0, &input_embeds, &outputs)?);
            }
            (Some(visual_mask), Some(deepstack))
        } else {
            (legacy_visual_pos_masks, legacy_deepstack_visual_embeds)
        };

        if !audio.is_empty() {
            let mut encoded = Vec::with_capacity(audio.len());
            for clip in &audio {
                encoded.push(
                    self.audio
                        .forward(&clip.mel, clip.valid_frames)?
                        .to_dtype(input_embeds.dtype())?
                        .to_device(&device)?,
                );
            }
            let features = Tensor::cat(&encoded, 0)?;
            input_embeds = place_token_features(
                &input_embeds,
                input_ids,
                self.audio_token_id,
                &features,
                MODEL,
            )?;
        }

        let decode_position_ids = if rope_img_grid_thw.is_none() && rope_vid_grid_thw.is_none() {
            crate::vision::mrope::text_decode_mrope_position_ids_from_context(input_ids, ctx)?
        } else {
            None
        };
        let position_ids = if let Some(position_ids) = decode_position_ids {
            position_ids
        } else if let Some(position_ids) = &prompt_position_ids {
            position_ids.clone()
        } else if rope_vid_grid_thw.is_some() && !audio.is_empty() {
            let max_seqlen = *seqlens.iter().max().unwrap_or(&input_ids_full.dim(1)?);
            let rows = seqlens
                .iter()
                .map(|&len| {
                    Tensor::new(
                        [vec![1f32; len], vec![0f32; max_seqlen - len]].concat(),
                        input_ids.device(),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let (positions, deltas) = crate::vision::mrope::tmrope_position_ids(
                &input_ids_full,
                rope_img_grid_thw.as_ref(),
                rope_vid_grid_thw.as_ref(),
                &AttentionMask::Custom(Tensor::stack(&rows, 0)?),
                &self.tmrope,
            )?;
            crate::vision::mrope::mrope_position_ids_for_input(
                &positions,
                &deltas,
                input_ids,
                seqlen_offsets,
            )?
        } else {
            self.tokens.prompt_position_ids(
                input_ids,
                &input_ids_full,
                rope_img_grid_thw.as_ref(),
                rope_vid_grid_thw.as_ref(),
                &seqlens,
                seqlen_offsets,
            )?
        };
        let masks = LayerMasks::new(
            Some(DeviceMappedMask::new(
                attention_mask,
                self.text.stack_mapper(),
            )?),
            None,
            None,
        );
        let (cos, sin) = self
            .text
            .mrope_tables(&position_ids, input_embeds.dtype())?;
        ctx.set_rope_tables(cos, sin);
        let deepstack = |layer_idx: usize, xs: Tensor| match (
            visual_pos_masks.as_ref(),
            deepstack_visual_embeds.as_deref(),
        ) {
            (Some(visual_pos_masks), Some(deepstack)) if layer_idx < deepstack.len() => {
                crate::decoder::qwen3_vl::deepstack_process(
                    xs,
                    visual_pos_masks,
                    &deepstack[layer_idx],
                )
            }
            _ => Ok(xs),
        };
        self.text
            .forward_hooked(input_embeds, &masks, ctx, &deepstack)
    }
}

impl crate::speculative::SpeculativeTargetMixin for Qwen3OmniMoeModel {}

impl crate::model::BlockDiffusionMixin for Qwen3OmniMoeModel {}

impl MultimodalModel for Qwen3OmniMoeModel {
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
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut args: Qwen3OmniSpecificArgs = *model_specific_args
            .downcast()
            .expect("Cannot downcast into `Qwen3OmniSpecificArgs`");
        let pixel_values = args.vision.split_pixels(pixel_values);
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

    fn default_model_specific_args(&self, input_ids: &Tensor) -> Box<dyn Any> {
        assert_eq!(input_ids.dims()[0], 1);
        Box::new(Qwen3OmniSpecificArgs {
            vision: Qwen2VLVisionSpecificArgs {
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
            },
            audio: Vec::new(),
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

impl IsqModel for Qwen3OmniMoeModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tensors = self.text.residual_tensors_m(uvb.pp("thinker.model"));
        let visual_uvb = UnVarBuilder::new();
        self.vision
            .fill_residual_tensors(&visual_uvb.pp("thinker.visual"));
        tensors.extend(visual_uvb.to_safetensors());
        tensors.extend(self.audio.residual_tensors(AudioLayout::Original));
        tensors
    }
}

impl AnyMoeBaseModelMixin for Qwen3OmniMoeModel {}
