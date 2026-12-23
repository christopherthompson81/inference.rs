//! LiquidAI's LFM2-Audio: NeMo's FastConformer and an MLP put audio clips among LFM2's token embeddings, and LFM2
//! answers in text. `speech` is the same model speaking.

pub mod config;
pub mod inputs_processor;
pub mod speech;
pub mod tower;

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    kv_cache::EitherCache,
    lfm2,
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    utils::unvarbuilder::UnVarBuilder,
};
pub use config::Lfm2AudioConfig;
use tower::AudioTower;

pub const MODEL: &str = "LFM2-Audio";
const TEXT: &str = "lfm";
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
}

pub struct Lfm2AudioModel {
    text: lfm2::Model,
    tower: AudioTower,
}

impl Lfm2AudioModel {
    pub fn new(
        cfg: &Lfm2AudioConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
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
        Ok(Self { text, tower })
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
        self.text.forward_embeds(input_ids, embeds, ctx)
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
        uvb.to_safetensors()
    }
}

impl crate::speculative::SpeculativeTargetMixin for Lfm2AudioModel {}
impl crate::model::BlockDiffusionMixin for Lfm2AudioModel {}
impl AnyMoeBaseModelMixin for Lfm2AudioModel {}

impl MultimodalModel for Lfm2AudioModel {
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

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn std::any::Any> {
        Box::new(Lfm2AudioSpecificArgs { audio: None })
    }

    fn supports_packed_prefill(&self) -> bool {
        self.text.supports_packed_prefill()
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }
}
