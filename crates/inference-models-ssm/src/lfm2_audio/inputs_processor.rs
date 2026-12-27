use std::{any::Any, sync::Arc};

use inference_audio::nemo::NemoMel;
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

use super::{Lfm2AudioConfig, Lfm2AudioSpecificArgs, MODEL, reply};

/// The reference splices clips in as embeddings and names no token for them, so a reserved one stands in.
pub const AUDIO_TOKEN: &str = "<|reserved_117|>";
// the encoder's shortest input, one frame past its subsampling factor
const MIN_FRAMES: usize = 9;

pub struct Lfm2AudioInputsProcessor {
    mel: NemoMel,
    subsampling: usize,
}

impl Lfm2AudioInputsProcessor {
    pub fn new(config: &Lfm2AudioConfig) -> anyhow::Result<Self> {
        Ok(Self {
            mel: NemoMel::new(config.preprocessor.mel()?),
            subsampling: config.encoder.subsampling_factor,
        })
    }

    // the STFT's every frame, the last one NeMo masks included, as the reference counts them
    fn frames(&self, samples: usize) -> usize {
        (samples / self.mel.config().hop_length + 1).max(MIN_FRAMES)
    }

    /// The tokens a clip of `samples` fills.
    pub fn clip_tokens(&self, samples: usize) -> usize {
        self.frames(samples).div_ceil(self.subsampling)
    }

    fn placeholder(tokenizer: &Tokenizer) -> anyhow::Result<AudioPlaceholder> {
        let token = tokenizer
            .token_to_id(AUDIO_TOKEN)
            .ok_or_else(|| anyhow::anyhow!("the {MODEL} tokenizer has no `{AUDIO_TOKEN}`"))?;
        Ok(AudioPlaceholder {
            model: MODEL,
            text: AUDIO_TOKEN,
            token,
        })
    }

    fn clip_features(&self, clip: &[f32], device: &Device) -> anyhow::Result<Tensor> {
        let config = self.mel.config();
        let mut clip = std::borrow::Cow::Borrowed(clip);
        let shortest = (MIN_FRAMES - 1) * config.hop_length;
        if clip.len() < shortest {
            clip.to_mut().resize(shortest, 0.0);
        }
        let (mut features, _) = self.mel.features(&clip)?;
        let frames = self.frames(clip.len());
        // the masked frames, zero after the normalisation
        features.resize(frames * config.n_mels, 0.0);
        Ok(Tensor::from_vec(
            features,
            (1, frames, config.n_mels),
            device,
        )?)
    }
}

impl AudioPrompt for Lfm2AudioInputsProcessor {
    fn model(&self) -> &'static str {
        MODEL
    }

    fn sample_rate(&self) -> u32 {
        self.mel.config().sample_rate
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
            .map(|clip| self.clip_tokens(clip.len()))
            .collect::<Vec<_>>();
        expand_audio_placeholders(
            tokenizer,
            seq,
            Self::placeholder(tokenizer)?,
            &counts,
            paged_attn_metadata,
        )
    }
}

impl MultimodalInputsProcessor for Lfm2AudioInputsProcessor {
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
            tokenizer.clone(),
            input_seqs,
            is_prompt,
            no_kv_cache,
            paged_attn_metadata.as_mut(),
        )?;
        let audio = match (&tokenizer, clips.is_empty()) {
            (Some(tokenizer), false) => Some(super::AudioClips {
                token: Self::placeholder(tokenizer)?.token,
                features: clips
                    .iter()
                    .map(|clip| self.clip_features(clip, device))
                    .collect::<anyhow::Result<_>>()?,
            }),
            _ => None,
        };
        let replies = match &tokenizer {
            Some(tokenizer) => {
                super::ReplyStep::of(input_seqs, reply::FRAME_TOKEN, tokenizer, is_prompt)?
            }
            None => None,
        };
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
            Box::new(Lfm2AudioSpecificArgs { audio, replies }),
        )
    }
}
