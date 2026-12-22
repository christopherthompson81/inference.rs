//! Combined Xiaomi MiMo V2.5 multimodal model (`MiMoV2VLForConditionalGeneration` /
//! `MiMoV2OmniForConditionalGeneration`): wires `MimoVlVisionModel` and optional
//! `MimoAudioEncoder` into `MimoV2Model`.

use std::any::Any;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::{Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    kv_cache::EitherCache,
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    utils::unvarbuilder::UnVarBuilder,
};

use super::{
    MimoV2Config, MimoV2Model, audio::MimoAudioConfig, audio::MimoAudioEncoder,
    vision::MimoVlVisionConfig, vision::MimoVlVisionModel,
};

const MODEL: &str = "MiMoV2";
const ENCODER_CACHE_ENTRIES: usize = 32;

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MimoV2MmConfig {
    pub image_token_id: u32,
    #[serde(default)]
    pub audio_token_id: Option<u32>,
    pub vision_config: MimoVlVisionConfig,
    #[serde(default)]
    pub audio_config: Option<MimoAudioConfig>,
    pub text_config: MimoV2Config,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MimoV2MmConfig {
    pub fn propagate_quantization_config(&mut self) {
        if self.text_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.text_config.quantization_config = self.quantization_config.clone();
        }
    }
}

#[derive(Default)]
pub struct MimoV2MmSpecificArgs {
    pub audio_mel: Option<Tensor>,
}

pub struct MimoV2MmModel {
    vision: MimoVlVisionModel,
    audio: Option<MimoAudioEncoder>,
    text: MimoV2Model,
    image_token_id: u32,
    audio_token_id: Option<u32>,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl MimoV2MmModel {
    pub fn new(
        cfg: &MimoV2MmConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let dev = normal_loading_metadata.real_device.clone();
        let tower_vb = vb.clone().without_lora_registry().set_device(dev);
        let vision = MimoVlVisionModel::new(
            &cfg.vision_config,
            cfg.text_config.hidden_size,
            tower_vb.pp("vision_tower"),
        )?;
        let audio = match &cfg.audio_config {
            Some(acfg) => Some(MimoAudioEncoder::new(
                acfg,
                cfg.text_config.hidden_size,
                tower_vb.pp("audio_tower"),
            )?),
            None => None,
        };
        let text = MimoV2Model::new(
            &cfg.text_config,
            vb.pp("language_model"),
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            vision,
            audio,
            text,
            image_token_id: cfg.image_token_id,
            audio_token_id: cfg.audio_token_id,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
        })
    }

    pub fn num_mtp_layers(&self) -> usize {
        self.text.num_mtp_layers()
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        audio_mel: Option<Tensor>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut embeds = self.text.get_input_embeddings(input_ids)?;
        let device = embeds.device().clone();
        if let Some(pixel_values) = pixel_values {
            let feats = self
                .vision
                .forward(&pixel_values)?
                .to_device(&device)?
                .to_dtype(embeds.dtype())?;
            embeds = place_token_features(&embeds, input_ids, self.image_token_id, &feats, MODEL)?;
        }
        if let (Some(audio), Some(mel), Some(audio_tok)) =
            (&self.audio, audio_mel, self.audio_token_id)
        {
            let feats = audio
                .forward(&mel)?
                .to_device(&device)?
                .to_dtype(embeds.dtype())?;
            embeds = place_token_features(&embeds, input_ids, audio_tok, &feats, MODEL)?;
        }
        self.text.forward_embeds(embeds, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for MimoV2MmModel {}

impl crate::model::BlockDiffusionMixin for MimoV2MmModel {}

impl MultimodalModel for MimoV2MmModel {
    fn supports_packed_prefill(&self) -> bool {
        false
    }

    fn supports_mixed_media_batches(&self) -> bool {
        false
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let audio_mel = model_specific_args
            .downcast_ref::<MimoV2MmSpecificArgs>()
            .and_then(|a| a.audio_mel.clone());
        self.forward(input_ids, pixel_values, audio_mel, ctx)
    }

    fn cache(&self) -> &EitherCache {
        NormalModel::cache(&self.text)
    }

    fn device(&self) -> &Device {
        NormalModel::device(&self.text)
    }

    fn max_seq_len(&self) -> usize {
        NormalModel::max_seq_len(&self.text)
    }

    fn config(&self) -> &ModelConfigMetadata {
        NormalModel::config(&self.text)
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(MimoV2MmSpecificArgs::default())
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }

    fn encoder_cache_counters(&self) -> Option<(Arc<AtomicUsize>, Arc<AtomicUsize>)> {
        Some(
            self.encoder_cache
                .lock()
                .expect("encoder cache poisoned")
                .counters(),
        )
    }
}

impl IsqModel for MimoV2MmModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tensors = self.text.residual_tensors();
        uvb.pp("vision_tower")
            .extend(self.vision.residual_tensors());
        if let Some(audio) = &self.audio {
            uvb.pp("audio_tower").extend(audio.residual_tensors());
        }
        tensors.extend(uvb.to_safetensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for MimoV2MmModel {}
