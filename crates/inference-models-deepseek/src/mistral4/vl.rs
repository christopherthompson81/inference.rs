//! Mistral Small 4 VL (`Mistral3ForConditionalGeneration` with `text_config.model_type == "mistral4"`):
//! Pixtral vision tower and multimodal projector in front of the `Mistral4` MLA MoE text stack.

use std::{
    any::Any,
    sync::{Arc, Mutex},
};

use inference_nn::vision::mistral3::{
    Mistral3Projector, Mistral3ProjectorConfig, Mistral3SpecificArgs, Mistral3VisionConfig,
    Mistral3VisionModel,
};
use inference_quant::{QuantizedConfig, ShardedVarBuilder};
use inference_tensor::{Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    deepseek_family::{MlaAttention, new_family_model},
    kv_cache::EitherCache,
    layers::Activation,
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    utils::unvarbuilder::UnVarBuilder,
};

use super::Mistral4;
use super::config::Mistral4Config;

const MODEL: &str = "Mistral Small 4";

#[derive(inference_json::FromJson, Debug, Clone)]
pub struct MistralSmall4Config {
    pub image_token_index: usize,
    pub multimodal_projector_bias: bool,
    pub projector_hidden_act: Activation,
    pub spatial_merge_size: usize,
    pub vision_feature_layer: isize,
    pub text_config: Mistral4Config,
    pub vision_config: Mistral3VisionConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl MistralSmall4Config {
    pub fn propagate_quantization_config(&mut self) {
        if self.text_config.quantization_config.is_none() && self.quantization_config.is_some() {
            self.text_config.quantization_config = self.quantization_config.clone();
        }
    }

    pub fn projector_config(&self) -> Mistral3ProjectorConfig {
        Mistral3ProjectorConfig {
            vision_hidden_size: self.vision_config.hidden_size,
            text_hidden_size: self.text_config.hidden_size,
            rms_norm_eps: self.text_config.rms_norm_eps,
            projector_bias: self.multimodal_projector_bias,
            projector_hidden_act: self.projector_hidden_act,
            spatial_merge_size: self.spatial_merge_size,
            patch_size: self.vision_config.patch_size,
        }
    }
}

pub struct MistralSmall4Model {
    text: Mistral4,
    vision: Mistral3VisionModel,
    projector: Mistral3Projector,
    image_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl MistralSmall4Model {
    pub fn new(
        cfg: &MistralSmall4Config,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let device = normal_loading_metadata.real_device.clone();
        let tower_vb = vb
            .clone()
            .without_lora_registry()
            .set_device(device.clone());
        let vision = Mistral3VisionModel::new(
            &cfg.vision_config,
            tower_vb.pp("vision_tower"),
            &normal_loading_metadata,
        )?;
        let projector = Mistral3Projector::new(
            &cfg.projector_config(),
            tower_vb.pp("multi_modal_projector"),
        )?;
        let text = new_family_model::<MlaAttention>(
            &cfg.text_config.family(),
            vb.pp("language_model"),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            text,
            vision,
            projector,
            image_token_id: u32::try_from(cfg.image_token_index)
                .map_err(inference_tensor::Error::wrap)?,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(32))),
        })
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        args: Mistral3SpecificArgs,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut embeds = self.text.get_input_embeddings(input_ids)?;
        let device = embeds.device().clone();
        if let (Some(pixel_values), Some(image_sizes)) = (pixel_values, args.image_sizes) {
            let feats = self.vision.forward(&pixel_values, image_sizes.clone())?;
            let projected = self
                .projector
                .forward(&feats.squeeze(0)?, image_sizes)?
                .to_device(&device)?
                .to_dtype(embeds.dtype())?;
            embeds =
                place_token_features(&embeds, input_ids, self.image_token_id, &projected, MODEL)?;
        }
        self.text.forward_embeds(input_ids, embeds, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for MistralSmall4Model {}

impl crate::model::BlockDiffusionMixin for MistralSmall4Model {}

impl MultimodalModel for MistralSmall4Model {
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
        let args: Mistral3SpecificArgs = *model_specific_args
            .downcast()
            .expect("Cannot downcast into `Mistral3SpecificArgs`");
        self.forward(input_ids, pixel_values, args, ctx)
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
        Box::new(Mistral3SpecificArgs {
            image_sizes: None,
            image_hashes: Vec::new(),
            packed_layout: None,
        })
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }

    fn encoder_cache_counters(
        &self,
    ) -> Option<(
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<std::sync::atomic::AtomicUsize>,
    )> {
        Some(
            self.encoder_cache
                .lock()
                .expect("encoder cache poisoned")
                .counters(),
        )
    }
}

impl IsqModel for MistralSmall4Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tensors = self
            .text
            .residual_tensors_m(uvb.pp("language_model").pp("model"));
        let vis_uvb = UnVarBuilder::new();
        vis_uvb
            .pp("vision_tower")
            .extend(self.vision.residual_tensors());
        vis_uvb
            .pp("multi_modal_projector")
            .extend(self.projector.residual_tensors());
        tensors.extend(vis_uvb.to_safetensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for MistralSmall4Model {}
