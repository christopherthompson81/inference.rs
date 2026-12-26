//! Fish Audio Realtime's thinker, speech in and text out: Qwen3-ASR's audio tower with causal attention, which hears a
//! clip a second at a time, in front of Qwen3.5-MoE.

pub mod config;
pub mod inputs_processor;

use std::{any::Any, sync::Arc};

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    kv_cache::EitherCache,
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, ModelConfigLike, ModelConfigMetadata},
    qwen3_5::Qwen3_5TextModel,
    qwen3_asr::{AudioClip, audio::AudioEncoder, config::TowerNames},
};

pub use config::FishRealtimeConfig;

const MODEL: &str = "Fish Realtime";
pub const TOWER: TowerNames = TowerNames {
    tower: "audio_encoder",
    projector: ["audio_encoder.proj1", "audio_encoder.proj2"],
};
/// The seconds of a clip encoded at once, which bounds a long clip's activations.
pub const PIECE_BLOCKS: usize = 30;

pub struct FishRealtimeSpecificArgs {
    /// The clips of the batch whose placeholders this step holds, in prompt order.
    pub audio: Vec<AudioClip>,
}

pub struct FishRealtimeModel {
    audio: AudioEncoder,
    text: Qwen3_5TextModel,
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
            audio_token: cfg.audio_token_id,
            piece_frames: PIECE_BLOCKS * 2 * cfg.audio_config.n_window,
        })
    }

    fn embed_audio(&self, clip: &AudioClip) -> Result<Tensor> {
        let mut state = self.audio.causal_state()?;
        let frames = clip.mel.dim(1)?;
        let pieces = (0..frames)
            .step_by(self.piece_frames)
            .map(|start| {
                let length = self.piece_frames.min(frames - start);
                let valid = length.min(clip.valid_frames - start);
                let mel = clip.mel.narrow(1, start, length)?;
                self.audio.forward_causal(&mel, valid, &mut state)
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&pieces, 0)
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
                .iter()
                .map(|clip| self.embed_audio(clip))
                .collect::<Result<Vec<_>>>()?;
            let features = Tensor::cat(&features, 0)?;
            embeds = place_token_features(&embeds, input_ids, self.audio_token, &features, MODEL)?;
        }
        self.text.forward_prompt(input_ids, embeds, None, ctx)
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
