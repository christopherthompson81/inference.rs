//! Inputs processor for Qwen2.5-Omni: combines Qwen2.5-VL image/video preprocessing with 16 kHz log-mel audio clips.

use std::{any::Any, sync::Arc};

use inference_audio::whisper::{LogMelMax, WhisperLogMel};
use inference_tensor::{Device, Tensor};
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
use crate::qwen2vl::inputs_processor::Qwen2VLImageProcessor;

use super::audio::audio_token_count;
use super::config::AudioConfig;
use super::{AudioClip, Config, Qwen2_5OmniSpecificArgs};

pub const AUDIO_TOKEN: &str = "<|AUDIO|>";
pub const SAMPLE_RATE: u32 = 16_000;
const MODEL: &str = "Qwen2.5-Omni";
const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
const MIN_SAMPLES: usize = 8000;

fn clip_mel(audio: &AudioConfig, clip: &[f32]) -> Vec<Vec<f32>> {
    let mut padded = clip.to_vec();
    if padded.len() < MIN_SAMPLES {
        padded.resize(MIN_SAMPLES, 0.0);
    }
    WhisperLogMel {
        sample_rate: SAMPLE_RATE,
        n_fft: N_FFT,
        hop_length: HOP_LENGTH,
        n_mels: audio.num_mel_bins,
    }
    .frames(&padded, LogMelMax::Clip)
}

pub fn clip_tokens(_audio: &AudioConfig, clip: &[f32]) -> usize {
    audio_token_count(clip.len().max(MIN_SAMPLES) / HOP_LENGTH)
}

pub fn clip_features(
    audio: &AudioConfig,
    clip: &[f32],
    device: &Device,
) -> anyhow::Result<AudioClip> {
    let frames = clip_mel(audio, clip);
    let n_frames = frames.len();
    let n_mels = audio.num_mel_bins;
    let mut mel = vec![0.0f32; n_mels * n_frames];
    for (t, frame) in frames.iter().enumerate() {
        for (m, &value) in frame.iter().enumerate() {
            mel[m * n_frames + t] = value;
        }
    }
    Ok(AudioClip {
        mel: Tensor::from_vec(mel, (n_mels, n_frames), device)?,
    })
}

pub struct Qwen2_5OmniInputsProcessor {
    config: Config,
    vision: Qwen2VLImageProcessor,
}

impl Qwen2_5OmniInputsProcessor {
    pub fn new(config: Config, max_edge: Option<u32>) -> Self {
        Self {
            config,
            vision: Qwen2VLImageProcessor::new(max_edge),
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

impl MultimodalInputsProcessor for Qwen2_5OmniInputsProcessor {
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
            .expect("Qwen2VLImageProcessor must return ModelInputs");
        let vision: Qwen2VLVisionSpecificArgs = *model_inputs
            .model_specific_args
            .downcast()
            .expect("Qwen2VLImageProcessor must return Qwen2VLVisionSpecificArgs");
        model_inputs.model_specific_args = Box::new(Qwen2_5OmniSpecificArgs { vision, audio });
        Ok(InputProcessorOutput {
            inputs: Box::new(model_inputs),
            seq_indices: out.seq_indices,
        })
    }
}
