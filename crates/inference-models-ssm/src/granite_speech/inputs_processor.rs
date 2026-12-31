use std::{any::Any, sync::Arc};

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

use super::features::{SAMPLE_RATE, audio_token_count, log_mel_features};
use super::{Config, GraniteSpeechSpecificArgs};

pub const AUDIO_TOKEN: &str = "<|audio|>";
const MODEL: &str = "Granite Speech";

pub struct GraniteSpeechInputsProcessor {
    config: Config,
}

impl GraniteSpeechInputsProcessor {
    pub fn new(config: Config) -> Self {
        Self { config }
    }

    fn placeholder(&self) -> AudioPlaceholder {
        AudioPlaceholder {
            model: MODEL,
            text: AUDIO_TOKEN,
            token: self.config.audio_token_index,
        }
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
            .map(|clip| {
                audio_token_count(
                    clip.len(),
                    self.config.window_size,
                    self.config.downsample_rate,
                )
            })
            .collect::<Vec<_>>();
        expand_audio_placeholders(
            tokenizer,
            seq,
            self.placeholder(),
            &counts,
            paged_attn_metadata,
        )
    }
}

impl AudioPrompt for GraniteSpeechInputsProcessor {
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

impl MultimodalInputsProcessor for GraniteSpeechInputsProcessor {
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
        let audio_features = clips
            .iter()
            .map(|clip| {
                let (features, frames) = log_mel_features(clip);
                let width = features.len() / frames.max(1);
                Ok(Tensor::from_vec(features, (1, frames, width), device)?)
            })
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
            Box::new(GraniteSpeechSpecificArgs { audio_features }),
        )
    }
}
