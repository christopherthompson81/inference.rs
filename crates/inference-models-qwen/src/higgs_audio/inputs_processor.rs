use std::{any::Any, ops::Range, sync::Arc};

use inference_audio::whisper::{LogMelMax, WhisperLogMel};
use inference_tensor::{Device, Tensor};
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

use super::{AudioClip, Config, HiggsAudioSpecificArgs, MODEL, encoder_positions, token_count};

pub use crate::qwen2_audio::inputs_processor::{AUDIO_BOS, AUDIO_EOS, AUDIO_TOKEN, SAMPLE_RATE};
const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
// the release's collator pads a clip's log-mel to whole multiples of this
const FRAME_MULTIPLE: usize = 16;

/// The samples of a chunk of `seconds`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn chunk_samples(seconds: f64) -> usize {
    ((seconds * f64::from(SAMPLE_RATE)) as usize).max(HOP_LENGTH)
}

// each chunk is heard on its own, and their tokens follow each other between one pair of markers
fn chunks(samples: usize, chunk: usize) -> impl Iterator<Item = Range<usize>> {
    (0..samples.max(1))
        .step_by(chunk)
        .map(move |start| start..(start + chunk).min(samples))
}

fn real_frames(samples: usize) -> usize {
    samples.div_ceil(HOP_LENGTH).max(1)
}

/// The tokens a clip of `samples` fills over its chunks.
pub fn clip_tokens(samples: usize, chunk: usize) -> usize {
    chunks(samples, chunk)
        .map(|range| token_count(encoder_positions(real_frames(range.len()))))
        .sum()
}

pub struct HiggsAudioInputsProcessor {
    audio_token: u32,
    chunk: usize,
    log_mel: WhisperLogMel,
}

impl HiggsAudioInputsProcessor {
    pub fn new(config: &Config) -> Self {
        Self {
            audio_token: config.audio_in_token_idx,
            chunk: chunk_samples(config.chunk_size_seconds),
            log_mel: WhisperLogMel {
                sample_rate: SAMPLE_RATE,
                n_fft: N_FFT,
                hop_length: HOP_LENGTH,
                n_mels: config.audio_encoder_config.num_mel_bins,
            },
        }
    }

    // a clip's last chunk is zero-padded to the others' length, one chunk alone is not; each log-mel has its own peak
    fn clip_features(&self, clip: &[f32], device: &Device) -> anyhow::Result<AudioClip> {
        let longest = clip.len().min(self.chunk);
        let width = real_frames(longest).next_multiple_of(FRAME_MULTIPLE);
        let n_mels = self.log_mel.n_mels;
        let ranges = chunks(clip.len(), self.chunk).collect::<Vec<_>>();
        let mut mel = vec![0.0f32; ranges.len() * n_mels * width];
        let mut positions = Vec::with_capacity(ranges.len());
        for (chunk, range) in ranges.into_iter().enumerate() {
            positions.push(encoder_positions(real_frames(range.len())));
            let mut padded = clip[range].to_vec();
            padded.resize(longest, 0.0);
            let frames = self.log_mel.frames(&padded, LogMelMax::Clip);
            for (t, frame) in frames.iter().enumerate() {
                for (m, &value) in frame.iter().enumerate() {
                    mel[(chunk * n_mels + m) * width + t] = value;
                }
            }
        }
        Ok(AudioClip {
            mel: Tensor::from_vec(mel, (positions.len(), n_mels, width), device)?,
            positions,
        })
    }
}

impl AudioPrompt for HiggsAudioInputsProcessor {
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
        let counts = clips
            .iter()
            .map(|clip| match clip_tokens(clip.len(), self.chunk) {
                0 => anyhow::bail!("{MODEL}: a clip of {} samples is too short", clip.len()),
                count => Ok(count),
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let placeholder = AudioPlaceholder {
            model: MODEL,
            text: AUDIO_TOKEN,
            token: self.audio_token,
        };
        expand_audio_placeholders(tokenizer, seq, placeholder, &counts, paged_attn_metadata)
    }
}

impl MultimodalInputsProcessor for HiggsAudioInputsProcessor {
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
            .map(|clip| self.clip_features(clip, device))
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
            Box::new(HiggsAudioSpecificArgs { audio }),
        )
    }
}
