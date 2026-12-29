//! Fish Audio Realtime's thinker, speech in and text out: Qwen3-ASR's audio tower with causal attention, which hears a
//! clip a second at a time, in front of Qwen3.5-MoE.

pub mod config;
pub mod inputs_processor;

use std::{any::Any, sync::Arc};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    audio::whisper::WhisperCausalState,
    kv_cache::EitherCache,
    media_inputs::media::place_token_features,
    model::{
        CausalAudio, HearingState, IsqModel, ModelForwardContext, MultimodalModel,
        NormalLoadingMetadata, NormalModel,
    },
    paged_attention::{AttentionImplementation, ModelConfigLike, ModelConfigMetadata},
    qwen3_5::Qwen3_5TextModel,
    qwen3_asr::{
        AudioClip,
        audio::AudioEncoder,
        config::{AudioConfig, TowerNames},
    },
};

pub use config::FishRealtimeConfig;
use inputs_processor::{AudioBlocks, SAMPLE_RATE, clip_start};

const MODEL: &str = "Fish Realtime";
pub const TOWER: TowerNames = TowerNames {
    tower: "audio_encoder",
    projector: ["audio_encoder.proj1", "audio_encoder.proj2"],
};
/// The seconds of a clip encoded at once, which bounds a long clip's activations.
pub const PIECE_BLOCKS: usize = 30;

/// A clip as a step takes it.
pub enum ClipInput {
    Features(AudioClip),
    /// what [`CausalAudio::hear`] made of it before the request came
    Heard(Tensor),
}

pub struct FishRealtimeSpecificArgs {
    /// The clips of the batch whose placeholders this step holds, in prompt order.
    pub audio: Vec<ClipInput>,
}

struct Hearing {
    blocks: AudioBlocks,
    encoder: WhisperCausalState,
    begun: bool,
}

pub struct FishRealtimeModel {
    audio: AudioEncoder,
    text: Qwen3_5TextModel,
    audio_config: AudioConfig,
    audio_token: u32,
    piece_frames: usize,
}

impl FishRealtimeModel {
    pub fn new(
        cfg: &FishRealtimeConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let device = normal_loading_metadata.real_device.clone();
        let audio_vb = vb
            .clone()
            .without_lora_registry()
            .set_device(device.clone());
        let audio = AudioEncoder::new(&cfg.audio_config, audio_vb, TOWER, &device)?;
        let text = Qwen3_5TextModel::new(
            &cfg.text_config,
            vb,
            cfg.tie_word_embeddings,
            cfg.mtp,
            cfg.mtp_checkpoint.as_deref().map(std::path::Path::new),
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            audio,
            text,
            audio_config: cfg.audio_config.clone(),
            audio_token: cfg.audio_token_id,
            piece_frames: PIECE_BLOCKS * 2 * cfg.audio_config.n_window,
        })
    }

    fn embed_audio(&self, clip: &AudioClip, state: &mut WhisperCausalState) -> Result<Tensor> {
        let frames = clip.mel.dim(1)?;
        let pieces = (0..frames)
            .step_by(self.piece_frames)
            .map(|start| {
                let length = self.piece_frames.min(frames - start);
                let valid = length.min(clip.valid_frames - start);
                let mel = clip.mel.narrow(1, start, length)?;
                self.audio.forward_causal(&mel, valid, state)
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&pieces, 0)
    }
}

impl CausalAudio for FishRealtimeModel {
    fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    fn start_hearing(&self) -> Result<HearingState> {
        Ok(Box::new(Hearing {
            blocks: AudioBlocks::new(&self.audio_config),
            encoder: self.audio.causal_state()?,
            begun: false,
        }))
    }

    fn hear(&self, state: &mut HearingState, samples: &[f32], end: bool) -> Result<Option<Tensor>> {
        let hearing = state
            .downcast_mut::<Hearing>()
            .expect("`start_hearing` made this state");
        let mut frames = hearing.blocks.push(samples);
        if end {
            frames.extend(hearing.blocks.finish());
        }
        if frames.is_empty() {
            return Ok(None);
        }
        let device = self.text.device();
        let clip = if hearing.begun {
            AudioClip::new(&frames, &self.audio_config, device)?
        } else {
            clip_start(&frames, &self.audio_config, device)?
        };
        hearing.begun = true;
        self.embed_audio(&clip, &mut hearing.encoder).map(Some)
    }
}

inference_nn::delegate_speculative_target!(FishRealtimeModel, text: Qwen3_5TextModel);

impl AnyMoeBaseModelMixin for FishRealtimeModel {}
impl crate::model::BlockDiffusionMixin for FishRealtimeModel {}

impl IsqModel for FishRealtimeModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self.text.residual_tensors();
        tensors.extend(self.audio.residual_tensors(TOWER));
        tensors
    }
}

impl MultimodalModel for FishRealtimeModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        NormalModel::layer_stream(&self.text)
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let FishRealtimeSpecificArgs { audio } = *model_specific_args
            .downcast()
            .expect("Cannot downcast into `FishRealtimeSpecificArgs`");
        let mut embeds = self.text.embed_tokens(input_ids)?;
        if !audio.is_empty() {
            let features = audio
                .into_iter()
                .map(|clip| match clip {
                    ClipInput::Features(clip) => {
                        self.embed_audio(&clip, &mut self.audio.causal_state()?)
                    }
                    ClipInput::Heard(embeddings) => Ok(embeddings),
                })
                .collect::<Result<Vec<_>>>()?;
            let features = Tensor::cat(&features, 0)?;
            embeds = place_token_features(&embeds, input_ids, self.audio_token, &features, MODEL)?;
        }
        self.text.forward_prompt(input_ids, embeds, None, ctx)
    }

    fn causal_audio(&self) -> Option<&dyn CausalAudio> {
        Some(self)
    }

    fn supports_packed_prefill(&self) -> bool {
        self.text.supports_packed_prefill()
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn supports_decode_graphs(&self) -> bool {
        self.text.supports_decode_graphs()
    }

    fn device(&self) -> &Device {
        self.text.device()
    }

    fn cache(&self) -> &EitherCache {
        self.text.cache()
    }

    fn max_seq_len(&self) -> usize {
        self.text.max_seq_len()
    }

    fn config(&self) -> &ModelConfigMetadata {
        NormalModel::config(&self.text)
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.text.model_config()
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(FishRealtimeSpecificArgs { audio: Vec::new() })
    }
}
