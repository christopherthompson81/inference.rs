use std::{any::Any, sync::Arc};

use inference_audio::whisper::{LogMelMax, WhisperLogMel};
use inference_tensor::Device;
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::media_inputs::{
    audio_prompt::{
        AudioPlaceholder, AudioPrompt, audio_step_output, expand_audio_placeholders,
        plan_audio_prompts, step_audio_clips,
    },
    processor::{
        InputProcessorOutput, InputsHost, MediaSequence, MultimodalInputsProcessor, TextInputs,
    },
};
use crate::paged_attention::PagedAttentionMeta;

use super::audio::audio_token_count;
use super::config::AudioConfig;
use super::{AudioClip, Config, Qwen3AsrSpecificArgs};

pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_TOKEN: &str = "<|audio_pad|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const SAMPLE_RATE: u32 = 16_000;
const MODEL: &str = "Qwen3-ASR";
const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
// the feature extractor zero-pads shorter clips to half a second
const MIN_SAMPLES: usize = 8000;

pub struct Qwen3AsrInputsProcessor {
    config: Config,
}

fn log_mel(audio: &AudioConfig) -> WhisperLogMel {
    WhisperLogMel {
        sample_rate: SAMPLE_RATE,
        n_fft: N_FFT,
        hop_length: HOP_LENGTH,
        n_mels: audio.num_mel_bins,
    }
}

fn padded(clip: &[f32]) -> Vec<f32> {
    let mut clip = clip.to_vec();
    if clip.len() < MIN_SAMPLES {
        clip.resize(MIN_SAMPLES, 0.0);
    }
    clip
}

fn mel_frames(clip: &[f32]) -> usize {
    clip.len().max(MIN_SAMPLES) / HOP_LENGTH
}

/// How many placeholders a 16 kHz clip takes in the prompt.
pub fn clip_tokens(audio: &AudioConfig, clip: &[f32]) -> usize {
    audio_token_count(mel_frames(clip), audio.n_window)
}

/// A 16 kHz clip's `(n_mels, frames)` log-mel, padded with zeros to whole chunks, as the feature extractor pads the
/// mel axis.
pub fn clip_features(
    audio: &AudioConfig,
    clip: &[f32],
    device: &Device,
) -> anyhow::Result<AudioClip> {
    log_mel_chunks(audio, &padded(clip), device)
}

/// [`clip_features`] of a clip as it is, however short.
pub fn log_mel_chunks(
    audio: &AudioConfig,
    samples: &[f32],
    device: &Device,
) -> anyhow::Result<AudioClip> {
    let frames = log_mel(audio).frames(samples, LogMelMax::Clip);
    Ok(AudioClip::new(&frames, audio, device)?)
}

impl Qwen3AsrInputsProcessor {
    pub fn new(config: Config) -> Self {
        Self { config }
    }

    fn expand_prompt(
        &self,
        tokenizer: &Tokenizer,
        seq: &mut dyn MediaSequence,
        clips: &[Vec<f32>],
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        let audio = &self.config.thinker_config.audio_config;
        let counts = clips
            .iter()
            .map(|clip| clip_tokens(audio, clip))
            .collect::<Vec<_>>();
        let placeholder = AudioPlaceholder {
            model: MODEL,
            text: AUDIO_TOKEN,
            token: self.config.thinker_config.audio_token_id,
        };
        expand_audio_placeholders(tokenizer, seq, placeholder, &counts, paged_attn_metadata)
    }
}

impl AudioPrompt for Qwen3AsrInputsProcessor {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    fn expand_prompt(
        &self,
        tokenizer: &Tokenizer,
        seq: &mut dyn MediaSequence,
        clips: &[Vec<f32>],
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        Self::expand_prompt(self, tokenizer, seq, clips, paged_attn_metadata)
    }
}

impl MultimodalInputsProcessor for Qwen3AsrInputsProcessor {
    fn prepare_for_paged_prompt_planning(
        &self,
        tokenizer: Option<Arc<Tokenizer>>,
        input_seqs: &mut [&mut dyn MediaSequence],
        _device: &Device,
        _other_config: Option<Arc<dyn Any>>,
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) -> anyhow::Result<()> {
        plan_audio_prompts(self, tokenizer, input_seqs, paged_attn_metadata)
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
        let clips = step_audio_clips(
            self,
            tokenizer,
            input_seqs,
            is_prompt,
            no_kv_cache,
            paged_attn_metadata.as_mut(),
        )?;
        let audio = clips
            .iter()
            .map(|clip| clip_features(&self.config.thinker_config.audio_config, clip, device))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let text = TextInputs {
            device,
            last_n_context_len,
            return_raw_logits,
            paged_attn_metadata: paged_attn_metadata.as_mut(),
            mapper,
            sliding_window,
        };
        audio_step_output(
            host,
            input_seqs,
            is_prompt,
            no_kv_cache,
            text,
            Box::new(Qwen3AsrSpecificArgs { audio }),
        )
    }
}
