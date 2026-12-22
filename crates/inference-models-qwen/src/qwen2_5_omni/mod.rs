//! Qwen2.5-Omni thinker (`Qwen2_5OmniModel` / `Qwen2_5OmniForConditionalGeneration`): Qwen2.5-VL text and vision
//! tower under `thinker.`, plus the Whisper-style pooled audio encoder.

pub mod audio;
pub mod config;
pub mod inputs_processor;

use std::{
    any::Any,
    sync::{Arc, Mutex},
};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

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
        encoder_cache::{CacheModality, EncoderCacheManager},
    },
    qwen2vl::{Qwen2VLVisionSpecificArgs, compute_rope_index},
    utils::unvarbuilder::UnVarBuilder,
    vision::qwen2_5_vl::Qwen2_5VLVisionModel,
};
use audio::AudioEncoder;

pub use config::Config;

const MODEL: &str = "Qwen2.5-Omni";

pub struct AudioClip {
    pub mel: Tensor,
}

pub struct Qwen2_5OmniSpecificArgs {
    pub vision: Qwen2VLVisionSpecificArgs,
    pub audio: Vec<AudioClip>,
}

pub struct Qwen2_5OmniModel {
    text: CausalLm,
    vision: Qwen2_5VLVisionModel,
    audio: AudioEncoder,
    spatial_merge_size: usize,
    image_token_id: u32,
    video_token_id: u32,
    audio_token_id: u32,
    tmrope: crate::vision::mrope::TmRopeConfig,
    sliding_window: Option<usize>,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl Qwen2_5OmniModel {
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
        let vision = Qwen2_5VLVisionModel::new(
            &thinker.vision_config,
            tower_vb.pp("thinker.visual"),
            &normal_loading_metadata.mapper.get_comm_for(0)?,
        )?;
        let audio = AudioEncoder::new(&thinker.audio_config, tower_vb.pp("thinker.audio_tower"))?;
        let vl_cfg = thinker.text_config.qwen_vl_config(
            thinker.vision_config.clone(),
            thinker.image_token_id,
            thinker.video_token_id,
            thinker.tie_word_embeddings,
            cfg.quantization_config
                .clone()
                .or_else(|| thinker.quantization_config.clone()),
        );
        let sliding_window = vl_cfg
            .use_sliding_window
            .then_some(vl_cfg.sliding_window)
            .flatten();
        let text = CausalLm::new_inner(
            &vl_cfg.decoder_spec()?,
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
            spatial_merge_size: thinker.vision_config.spatial_merge_size,
            image_token_id: thinker.image_token_id,
            video_token_id: thinker.video_token_id,
            audio_token_id: thinker.audio_token_id,
            tmrope: crate::vision::mrope::TmRopeConfig {
                spatial_merge_size: thinker.vision_config.spatial_merge_size,
                image_token_id: thinker.image_token_id,
                video_token_id: thinker.video_token_id,
                audio_token_id: thinker.audio_token_id,
                position_id_per_seconds: thinker.position_id_per_seconds,
                seconds_per_chunk: thinker.seconds_per_chunk,
            },
            sliding_window,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(32))),
        })
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        args: Qwen2_5OmniSpecificArgs,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let Qwen2_5OmniSpecificArgs {
            vision:
                Qwen2VLVisionSpecificArgs {
                    input_ids_full,
                    pixel_values_videos,
                    image_grid_thw,
                    video_grid_thw,
                    rope_img_grid_thw,
                    rope_vid_grid_thw,
                    seqlens,
                    continuous_img_pad: _,
                    continuous_vid_pad: _,
                    image_hashes,
                    video_hashes,
                    packed_layout: _,
                    prompt_position_ids,
                },
            audio,
        } = args;
        let seqlen_offsets = ctx.seqlen_offsets();
        let mut attention_mask = CausalMasker.make_causal_mask(
            input_ids,
            &seqlen_offsets as &dyn PastKvLenCache,
            self.text.embed_dtype(),
            &CausalMaskConfig {
                sliding_window: self.sliding_window,
                ..Default::default()
            },
        )?;
        if !ctx.is_first_prompt_chunk() {
            attention_mask = AttentionMask::None;
        }

        let mut input_embeds = self.text.get_input_embeddings(input_ids)?;
        let device = input_embeds.device().clone();

        if let Some(pixel_values) = &pixel_values {
            let Some(grid_thw) = image_grid_thw.as_ref() else {
                inference_tensor::bail!("pixel_values require image_grid_thw");
            };
            let _ = (&image_hashes, CacheModality::Image);
            let embeds = self
                .vision
                .forward(pixel_values, grid_thw)?
                .to_device(&device)?
                .to_dtype(input_embeds.dtype())?;
            input_embeds = place_token_features(
                &input_embeds,
                input_ids,
                self.image_token_id,
                &embeds,
                MODEL,
            )?;
        }

        if let Some(pixel_values_videos) = &pixel_values_videos {
            let Some(grid_thw) = video_grid_thw.as_ref() else {
                inference_tensor::bail!("pixel_values_videos require video_grid_thw");
            };
            let _ = (&video_hashes, CacheModality::Video);
            let embeds = self
                .vision
                .forward(pixel_values_videos, grid_thw)?
                .to_device(&device)?
                .to_dtype(input_embeds.dtype())?;
            input_embeds = place_token_features(
                &input_embeds,
                input_ids,
                self.video_token_id,
                &embeds,
                MODEL,
            )?;
        }

        if !audio.is_empty() {
            let mut encoded = Vec::with_capacity(audio.len());
            for clip in &audio {
                encoded.push(
                    self.audio
                        .forward(&clip.mel, &device)?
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
        } else {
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
            let (positions, deltas) = if rope_vid_grid_thw.is_some() && !audio.is_empty() {
                crate::vision::mrope::tmrope_position_ids(
                    &input_ids_full,
                    rope_img_grid_thw.as_ref(),
                    rope_vid_grid_thw.as_ref(),
                    &AttentionMask::Custom(Tensor::stack(&rows, 0)?),
                    &self.tmrope,
                )?
            } else {
                compute_rope_index(
                    &input_ids_full,
                    rope_img_grid_thw.as_ref(),
                    rope_vid_grid_thw.as_ref(),
                    &AttentionMask::Custom(Tensor::stack(&rows, 0)?),
                    self.spatial_merge_size,
                    self.image_token_id,
                    self.video_token_id,
                )?
            };
            crate::vision::mrope::mrope_position_ids_for_input(
                &positions,
                &deltas,
                input_ids,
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
        self.text
            .forward_hooked(input_embeds, &masks, ctx, &|_, xs| Ok(xs))
    }
}

impl crate::speculative::SpeculativeTargetMixin for Qwen2_5OmniModel {}

impl crate::model::BlockDiffusionMixin for Qwen2_5OmniModel {}

impl MultimodalModel for Qwen2_5OmniModel {
    fn supports_packed_prefill(&self) -> bool {
        false
    }

    fn supports_mixed_media_batches(&self) -> bool {
        false
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut args: Qwen2_5OmniSpecificArgs = *model_specific_args
            .downcast()
            .expect("Cannot downcast into `Qwen2_5OmniSpecificArgs`");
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
        Box::new(Qwen2_5OmniSpecificArgs {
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

impl IsqModel for Qwen2_5OmniModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tensors = self.text.residual_tensors_m(uvb.pp("thinker.model"));
        let audio_uvb = UnVarBuilder::new();
        self.audio
            .residual_tensors(&audio_uvb.pp("thinker.audio_tower"));
        tensors.extend(audio_uvb.to_safetensors());
        tensors.extend(self.vision.residual_tensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for Qwen2_5OmniModel {}
