use std::{any::Any, sync::Arc};

use inference_audio::whisper::WhisperLogMel;
use inference_tensor::Device;
use tokenizers::Tokenizer;

use crate::device_map::DeviceMapper;
use crate::media_inputs::{
    audio_prompt::{
        AudioPlaceholder, AudioPrompt, StepClip, audio_step_output, expand_audio_blocks,
        plan_audio_prompts, step_clips,
    },
    processor::{
        InputProcessorOutput, InputsHost, MediaSequence, MultimodalInputsProcessor, TextInputs,
    },
};
use crate::paged_attention::PagedAttentionMeta;
use crate::qwen3_asr::{AudioClip, audio::audio_token_count, config::AudioConfig};

pub use crate::qwen3_asr::inputs_processor::{AUDIO_END, AUDIO_START, AUDIO_TOKEN, SAMPLE_RATE};

use super::{ClipInput, FishRealtimeConfig, FishRealtimeSpecificArgs, MODEL};

const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
// the end of a clip is zero-padded to a multiple of this
const PAD_MULTIPLE: usize = 640;
// the fixed log10 power the 8-decade floor sits below, whatever the clip's own peak
const LOG_MEL_MAX: f32 = 1.441_597_5;

/// Cuts a clip into the encoder's blocks of a second as its samples arrive. A block needs the 15 ms after it, so one is
/// ready that much after its second ends.
pub struct AudioBlocks {
    log_mel: WhisperLogMel,
    frames: usize,
    // from the start of the next block
    pending: Vec<f32>,
}

impl AudioBlocks {
    pub fn new(audio: &AudioConfig) -> Self {
        Self {
            log_mel: WhisperLogMel {
                sample_rate: SAMPLE_RATE,
                n_fft: N_FFT,
                hop_length: HOP_LENGTH,
                n_mels: audio.num_mel_bins,
            },
            frames: 2 * audio.n_window,
            pending: Vec::new(),
        }
    }

    /// The log-mel frames of the blocks that `samples` (16 kHz) complete.
    pub fn push(&mut self, samples: &[f32]) -> Vec<Vec<f32>> {
        self.pending.extend_from_slice(samples);
        let ready = self.log_mel.uncentered_frame_count(self.pending.len());
        let whole = ready - ready % self.frames;
        let frames = self
            .log_mel
            .uncentered_frames(&self.pending, whole, LOG_MEL_MAX);
        self.pending.drain(..whole * HOP_LENGTH);
        frames
    }

    /// The rest of the clip, its last block shorter than a second.
    pub fn finish(&mut self) -> Vec<Vec<f32>> {
        let mut rest = std::mem::take(&mut self.pending);
        let padded = rest.len().next_multiple_of(PAD_MULTIPLE);
        rest.resize(padded, 0.0);
        let count = self.log_mel.uncentered_frame_count(padded);
        self.log_mel.uncentered_frames(&rest, count, LOG_MEL_MAX)
    }
}

/// The encoder's input for a clip from its first frame on. As in the release, a clip under a second is not padded to a
/// whole block, though the end of a longer one is.
pub fn clip_start(
    frames: &[Vec<f32>],
    audio: &AudioConfig,
    device: &Device,
) -> inference_tensor::Result<AudioClip> {
    if frames.len() < 2 * audio.n_window {
        AudioClip::with_width(frames, frames.len(), audio, device)
    } else {
        AudioClip::new(frames, audio, device)
    }
}

/// The tokens of each block of a clip of `samples`.
pub fn block_tokens(audio: &AudioConfig, samples: usize) -> Vec<usize> {
    let padded = samples.next_multiple_of(PAD_MULTIPLE);
    let frames = padded
        .checked_sub(N_FFT)
        .map_or(0, |rest| rest / HOP_LENGTH + 1);
    let block = 2 * audio.n_window;
    (0..frames)
        .step_by(block)
        .map(|start| audio_token_count((frames - start).min(block), audio.n_window))
        .collect()
}

pub struct FishRealtimeInputsProcessor {
    audio: AudioConfig,
    audio_token: u32,
}

impl FishRealtimeInputsProcessor {
    pub fn new(config: &FishRealtimeConfig) -> Self {
        Self {
            audio: config.audio_config.clone(),
            audio_token: config.audio_token_id,
        }
    }

    fn clip_input(&self, clip: StepClip, device: &Device) -> anyhow::Result<ClipInput> {
        if let Some(embeddings) = clip.heard {
            return Ok(ClipInput::Heard(embeddings));
        }
        let mut blocks = AudioBlocks::new(&self.audio);
        let mut frames = blocks.push(&clip.samples);
        frames.extend(blocks.finish());
        Ok(ClipInput::Features(clip_start(
            &frames,
            &self.audio,
            device,
        )?))
    }
}

impl AudioPrompt for FishRealtimeInputsProcessor {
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
        let blocks = clips
            .iter()
            .map(|clip| {
                anyhow::ensure!(!clip.is_empty(), "{MODEL}: an audio clip has no samples");
                Ok(block_tokens(&self.audio, clip.len()))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let placeholder = AudioPlaceholder {
            model: MODEL,
            text: AUDIO_TOKEN,
            token: self.audio_token,
        };
        expand_audio_blocks(
            tokenizer,
            seq,
            placeholder,
            &blocks,
            &format!("{AUDIO_END}{AUDIO_START}"),
            paged_attn_metadata,
        )
    }
}

impl MultimodalInputsProcessor for FishRealtimeInputsProcessor {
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
        let clips = step_clips(
            self,
            tokenizer,
            input_seqs,
            is_prompt,
            no_kv_cache,
            paged_attn_metadata.as_mut(),
        )?;
        let audio = clips
            .into_iter()
            .map(|clip| self.clip_input(clip, device))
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
            Box::new(FishRealtimeSpecificArgs { audio }),
        )
    }
}
