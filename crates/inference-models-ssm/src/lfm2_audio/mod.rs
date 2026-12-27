//! LiquidAI's LFM2-Audio: NeMo's FastConformer and an MLP put audio clips among LFM2's token embeddings, and LFM2
//! answers in text, or in text and audio (`reply`). `speech` is the same model reading text aloud.

pub mod config;
pub mod inputs_processor;
pub mod reply;
pub mod speech;
pub mod tower;

use std::sync::Arc;

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    kv_cache::EitherCache,
    lfm2,
    media_inputs::{
        audio_reply::{AudioReplyHandle, AudioReplyOptions},
        media::place_token_features,
    },
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, ModelConfigLike, ModelConfigMetadata},
    utils::unvarbuilder::UnVarBuilder,
};
pub use config::Lfm2AudioConfig;
use reply::{ReplySpeaker, ReplyStep};
use tokenizers::Tokenizer;
use tower::AudioTower;

pub const MODEL: &str = "LFM2-Audio";
const TEXT: &str = "lfm";
const SPEECH_NEEDS: &str = "These weights lack LFM2-Audio's depthformer or its codec. To hear replies, load the original \
    safetensors repository, a UQFF written from it by this version, or an LFM2.5-Audio GGUF with its `vocoder-*.gguf` and \
    `tokenizer-*.gguf` beside it.";
const ENCODER: &str = "conformer";
const ADAPTER: &str = "audio_adapter";
const ADAPTER_LAYERS: &str = "model";

/// The clips a prompt step encodes, in prompt order.
pub struct AudioClips {
    /// the placeholder their embeddings replace
    pub token: u32,
    /// `(1, frames, mels)` each
    pub features: Vec<Tensor>,
}

pub struct Lfm2AudioSpecificArgs {
    pub audio: Option<AudioClips>,
    pub replies: Option<ReplyStep>,
}

pub struct Lfm2AudioModel {
    text: lfm2::Model,
    tower: AudioTower,
    speaker: Option<ReplySpeaker>,
}

impl Lfm2AudioModel {
    /// `config` is the JSON `cfg` was read from.
    pub fn new(
        cfg: &Lfm2AudioConfig,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> anyhow::Result<Self> {
        let device = normal_loading_metadata.real_device.clone();
        let audio_vb = vb.clone().without_lora_registry().set_device(device);
        let tower = AudioTower::new(
            &cfg.encoder.parakeet()?,
            &audio_vb.pp(ENCODER),
            &audio_vb.pp(ADAPTER).pp(ADAPTER_LAYERS),
        )?;
        // the head is tied to the token rows, and no checkpoint stores one
        let text_vb = vb.pp(TEXT);
        let text = lfm2::Model::new_inner(
            &cfg.lfm,
            text_vb.clone(),
            text_vb.pp("embed_tokens"),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        let speaker = ReplySpeaker::new(config, &audio_vb)?;
        Ok(Self {
            text,
            tower,
            speaker,
        })
    }

    fn forward_inner(
        &self,
        input_ids: &Tensor,
        args: Lfm2AudioSpecificArgs,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut embeds = self.text.embed(input_ids)?;
        if let Some(AudioClips { token, features }) = args.audio {
            let clips = features
                .into_iter()
                .map(|features| self.tower.forward(features))
                .collect::<Result<Vec<_>>>()?;
            embeds =
                place_token_features(&embeds, input_ids, token, &Tensor::cat(&clips, 0)?, MODEL)?;
        }
        let (Some(speaker), Some(step)) = (&self.speaker, args.replies) else {
            return self.text.forward_embeds(input_ids, embeds, ctx);
        };
        if !step.frames.is_empty() {
            let token = Tensor::new(&[step.frame_token], embeds.device())?;
            embeds = speaker.place_frames(embeds, input_ids, &step, &self.text.embed(&token)?)?;
        }
        let hidden = self.text.hidden_embeds(input_ids, embeds, ctx)?;
        let logits = ctx.lm_head(self.text.head(), &hidden)?;
        match step.rows.is_empty() {
            true => Ok(logits),
            false => reply::speak(&hidden, &logits, &step, |logits| Ok(logits.clone())),
        }
    }
}

impl IsqModel for Lfm2AudioModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.extend(self.text.residual_tensors_m(uvb.pp(TEXT)));
        uvb.pp(ENCODER)
            .extend(self.tower.encoder_tensors().to_vec());
        uvb.pp(ADAPTER)
            .pp(ADAPTER_LAYERS)
            .extend(self.tower.adapter_tensors());
        if let Some(speaker) = &self.speaker {
            speaker.residual_tensors(&uvb);
        }
        uvb.to_safetensors()
    }
}

impl crate::speculative::SpeculativeTargetMixin for Lfm2AudioModel {}
impl crate::model::BlockDiffusionMixin for Lfm2AudioModel {}
impl AnyMoeBaseModelMixin for Lfm2AudioModel {}

impl MultimodalModel for Lfm2AudioModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        self.text.layer_stream()
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn std::any::Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let args = *model_specific_args
            .downcast::<Lfm2AudioSpecificArgs>()
            .expect("Cannot downcast into `Lfm2AudioSpecificArgs`");
        self.forward_inner(input_ids, args, ctx)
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
        self.text.config()
    }

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        self.text.model_config()
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn std::any::Any> {
        Box::new(Lfm2AudioSpecificArgs {
            audio: None,
            replies: None,
        })
    }

    fn supports_packed_prefill(&self) -> bool {
        self.text.supports_packed_prefill()
    }

    fn speaks_replies(&self) -> bool {
        self.speaker.is_some()
    }

    fn speech_needs(&self) -> Option<&'static str> {
        self.speaker.is_none().then_some(SPEECH_NEEDS)
    }

    fn start_audio_reply(
        &self,
        options: &AudioReplyOptions,
        tokenizer: &Tokenizer,
    ) -> Result<Option<AudioReplyHandle>> {
        self.speaker
            .as_ref()
            .map(|speaker| speaker.start(options, tokenizer))
            .transpose()
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }
}
