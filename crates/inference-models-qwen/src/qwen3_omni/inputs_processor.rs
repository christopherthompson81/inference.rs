//! Inputs processor for Qwen3-Omni: combines Qwen3-VL image/video preprocessing with Qwen3-ASR's AuT audio clips.

use std::{any::Any, sync::Arc};

use inference_tensor::Device;
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::media_inputs::{
    audio_prompt::{AudioPlaceholder, active_clip_range, expand_audio_placeholders, mono_clips},
    processor::{
        InputProcessorOutput, InputsHost, InputsProcessorValidationError, MediaSequence,
        ModelInputs, MultimodalInputsProcessor,
    },
};
use crate::paged_attention::PagedAttentionMeta;
use crate::qwen2vl::Qwen2VLVisionSpecificArgs;
use crate::qwen3_asr::inputs_processor::{
    AUDIO_END, AUDIO_START, AUDIO_TOKEN, SAMPLE_RATE, clip_features, clip_tokens,
};
use crate::qwen3_vl::inputs_processor::Qwen3VLImageProcessor;

use super::{Config, Qwen3OmniSpecificArgs};

const MODEL: &str = "Qwen3-Omni";

pub struct Qwen3OmniInputsProcessor {
    config: Config,
    vision: Qwen3VLImageProcessor,
}

impl Qwen3OmniInputsProcessor {
    pub fn new(config: Config, max_edge: Option<u32>) -> Self {
        Self {
            config,
            vision: Qwen3VLImageProcessor::new(max_edge),
        }
    }

    fn expand_audio(
        &self,
        tokenizer: &Tokenizer,
        seq: &mut dyn MediaSequence,
        clips: &[Vec<f32>],
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        let thinker = &self.config.thinker_config;
        let counts: Vec<usize> = clips
            .iter()
            .map(|clip| clip_tokens(&thinker.audio_config, clip))
            .collect();
        if seq.has_images() || seq.has_videos() {
            // Keep `has_changed_prompt` false so the vision processor expands image/video placeholders on top of these.
            if seq.multimodal().has_changed_prompt {
                return Ok(());
            }
            let prompt = seq.get_initial_prompt();
            let placeholders = prompt.matches(AUDIO_TOKEN).count();
            if placeholders != counts.len() {
                return Err(InputsProcessorValidationError(format!(
                    "The number of `{AUDIO_TOKEN}` tokens ({placeholders}) must match the number of audio clips ({})",
                    counts.len()
                ))
                .into());
            }
            let mut parts = prompt.split(AUDIO_TOKEN);
            let mut expanded = parts.next().unwrap_or_default().to_string();
            for (count, part) in counts.iter().zip(parts) {
                expanded.push_str(&AUDIO_TOKEN.repeat(*count));
                expanded.push_str(part);
            }
            seq.set_initial_prompt(expanded.clone());
            let ids = tokenizer
                .encode_fast(expanded, false)
                .map_err(|err| anyhow::anyhow!(err.to_string()))?
                .get_ids()
                .to_vec();
            seq.set_toks_and_reallocate(ids, paged_attn_metadata);
            Ok(())
        } else {
            let placeholder = AudioPlaceholder {
                model: MODEL,
                text: AUDIO_TOKEN,
                token: thinker.audio_token_id,
            };
            expand_audio_placeholders(tokenizer, seq, placeholder, &counts, paged_attn_metadata)
        }
    }
}

pub fn audio_prefix(audio_count: usize) -> String {
    format!("{AUDIO_START}{AUDIO_TOKEN}{AUDIO_END}").repeat(audio_count)
}

impl MultimodalInputsProcessor for Qwen3OmniInputsProcessor {
    fn prepare_for_paged_prompt_planning(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        device: &Device,
        other_config: Option<Arc<dyn Any>>,
        mut paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        if let Some(tokenizer) = tokenizer.as_ref() {
            for seq in input_seqs.iter_mut() {
                if !seq.has_audios() || seq.multimodal().has_changed_prompt {
                    continue;
                }
                let clips = mono_clips(&**seq, SAMPLE_RATE)?;
                self.expand_audio(
                    tokenizer,
                    &mut **seq,
                    &clips,
                    paged_attn_metadata.as_deref_mut(),
                )?;
            }
        }
        self.vision.prepare_for_paged_prompt_planning(
            tokenizer,
            input_seqs,
            device,
            other_config,
            paged_attn_metadata,
        )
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
        let mut audio = Vec::new();
        if is_prompt {
            let Some(tokenizer_ref) = tokenizer.as_ref() else {
                anyhow::bail!("{MODEL} inputs processor requires a tokenizer");
            };
            for seq in input_seqs.iter_mut().filter(|seq| seq.has_audios()) {
                let clips = mono_clips(&**seq, SAMPLE_RATE)?;
                self.expand_audio(
                    tokenizer_ref,
                    &mut **seq,
                    &clips,
                    paged_attn_metadata.as_mut(),
                )?;
                let range = if seq.has_images() || seq.has_videos() {
                    0..clips.len()
                } else {
                    active_clip_range(&**seq, clips.len(), MODEL)?
                };
                for clip in &clips[range] {
                    audio.push(clip_features(
                        &self.config.thinker_config.audio_config,
                        clip,
                        device,
                    )?);
                }
            }
        }

        let out = self.vision.process_inputs(
            host,
            tokenizer,
            input_seqs,
            is_prompt,
            device,
            no_kv_cache,
            last_n_context_len,
            return_raw_logits,
            sliding_window,
            other_config,
            paged_attn_metadata,
            mapper,
        )?;
        let mut model_inputs: ModelInputs = *out
            .inputs
            .downcast()
            .expect("Qwen3VLImageProcessor must return ModelInputs");
        let vision: Qwen2VLVisionSpecificArgs = *model_inputs
            .model_specific_args
            .downcast()
            .expect("Qwen3VLImageProcessor must return Qwen2VLVisionSpecificArgs");
        model_inputs.model_specific_args = Box::new(Qwen3OmniSpecificArgs { vision, audio });
        Ok(InputProcessorOutput {
            inputs: Box::new(model_inputs),
            seq_indices: out.seq_indices,
        })
    }
}
