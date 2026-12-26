//! GLM-5.3-Flash multimodal (`Glm5NextForConditionalGeneration`): GLM-4V/5V vision tower
//! + hybrid KDA/nope-MLA k-pool DSA mHC text decoder with built-in NextN/MTP head.

pub mod config;
pub mod inputs_processor;

use std::any::Any;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use inference_nn::layers::contains_tensor_or_weight_source;
use inference_nn::vision::glm4v::Glm4vVisionModel;
use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::amoe::AnyMoeBaseModelMixin;
use crate::glm5_next::Model as TextModel;
use crate::kv_cache::EitherCache;
use crate::media_inputs::media::place_token_features;
use crate::model::{
    IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel,
};
use crate::paged_attention::encoder_cache::{CacheModality, EncoderCacheManager};
use crate::paged_attention::{AttentionImplementation, ModelConfigLike, ModelConfigMetadata};
use crate::utils::unvarbuilder::UnVarBuilder;

pub use config::Config;

const ENCODER_CACHE_ENTRIES: usize = 32;

/// Per-clip `(t, h, w)` grids and optional content hashes for the images/video slices in a forward pass.
#[derive(Default)]
pub struct Glm5NextVlSpecificArgs {
    pub grids: Vec<(usize, usize, usize)>,
    pub clip_hashes: Vec<u64>,
}

pub struct Glm5NextVlModel {
    vision: Glm4vVisionModel,
    text: TextModel,
    image_token_id: u32,
    vision_root: &'static str,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
    encoder_cache_hits: Arc<AtomicUsize>,
    encoder_cache_misses: Arc<AtomicUsize>,
}

impl Glm5NextVlModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let real_dev = normal_loading_metadata.real_device.clone();
        let vision_cfg = cfg.glm4v_vision_config();
        let text_cfg = cfg.effective_text_config();

        let (vision_vb, vision_root) = if contains_tensor_or_weight_source(
            &vb.pp("model").pp("visual").pp("patch_embed").pp("proj"),
            "weight",
        ) {
            (vb.pp("model").pp("visual"), "model.visual")
        } else {
            (vb.pp("visual"), "visual")
        };
        let vision = Glm4vVisionModel::load(vision_vb.set_device(real_dev), &vision_cfg)?;
        let text = TextModel::new(&text_cfg, vb, normal_loading_metadata, attention_mechanism)?;

        Ok(Self {
            vision,
            text,
            image_token_id: cfg.image_token_id,
            vision_root,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
            encoder_cache_hits: Arc::new(AtomicUsize::new(0)),
            encoder_cache_misses: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn encode_clips(&self, pixel_values: &Tensor, args: &Glm5NextVlSpecificArgs) -> Result<Tensor> {
        let mut features = Vec::with_capacity(args.grids.len());
        let mut offset = 0usize;
        for (i, &(t, h, w)) in args.grids.iter().enumerate() {
            let patches = t * h * w;
            let key = args.clip_hashes.get(i).copied();
            let hit = key.and_then(|k| {
                let mut cache = self.encoder_cache.lock().expect("encoder cache poisoned");
                cache.get(CacheModality::Image, k).map(|out| out[0].clone())
            });
            if let Some(hit) = hit {
                self.encoder_cache_hits.fetch_add(1, Ordering::Relaxed);
                offset += patches;
                features.push(hit);
                continue;
            }
            self.encoder_cache_misses.fetch_add(1, Ordering::Relaxed);
            let clip_pv = pixel_values.narrow(0, offset, patches)?;
            offset += patches;
            let projected = self.vision.forward_clip(&clip_pv, (t, h, w))?;
            if let Some(k) = key {
                self.encoder_cache
                    .lock()
                    .expect("encoder cache poisoned")
                    .insert(CacheModality::Image, k, vec![projected.clone()]);
            }
            features.push(projected);
        }
        if features.len() == 1 {
            Ok(features.pop().expect("single feature"))
        } else {
            Tensor::cat(&features, 0)
        }
    }
}

impl IsqModel for Glm5NextVlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.extend(self.text.residual_tensors());
        uvb.extend(self.vision.residual_tensors(self.vision_root));
        uvb.to_safetensors()
    }
}

inference_nn::delegate_speculative_target!(Glm5NextVlModel, text: crate::glm5_next::Model);
impl crate::model::BlockDiffusionMixin for Glm5NextVlModel {}
impl AnyMoeBaseModelMixin for Glm5NextVlModel {}

impl MultimodalModel for Glm5NextVlModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        crate::model::NormalModel::layer_stream(&self.text)
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let args = *model_specific_args
            .downcast::<Glm5NextVlSpecificArgs>()
            .expect("Cannot downcast into `Glm5NextVlSpecificArgs`");
        let mut embeds = self.text.get_input_embeddings(input_ids)?;
        if let Some(pv) = pixel_values
            && !args.grids.is_empty()
        {
            let features = self.encode_clips(&pv, &args)?;
            embeds = place_token_features(
                &embeds,
                input_ids,
                self.image_token_id,
                &features,
                "GLM-5.3-Flash",
            )?;
        }
        self.text.forward_embeds(input_ids, embeds, ctx)
    }

    fn device(&self) -> &Device {
        NormalModel::device(&self.text)
    }
    fn cache(&self) -> &EitherCache {
        NormalModel::cache(&self.text)
    }
    fn max_seq_len(&self) -> usize {
        NormalModel::max_seq_len(&self.text)
    }
    fn config(&self) -> &ModelConfigMetadata {
        NormalModel::config(&self.text)
    }
    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        NormalModel::model_config(&self.text)
    }
    fn encoder_cache_counters(&self) -> Option<(Arc<AtomicUsize>, Arc<AtomicUsize>)> {
        Some((
            self.encoder_cache_hits.clone(),
            self.encoder_cache_misses.clone(),
        ))
    }
    fn supports_decode_graphs(&self) -> bool {
        NormalModel::supports_decode_graphs(&self.text)
    }
    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(Glm5NextVlSpecificArgs::default())
    }
    fn supports_packed_prefill(&self) -> bool {
        false
    }
    fn supports_mixed_media_batches(&self) -> bool {
        true
    }
}
