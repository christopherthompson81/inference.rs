//! Kimi-K3 multimodal (`KimiK3ForConditionalGeneration`): MoonViT3d RMSNorm vision tower +
//! PatchMergerMLPV2 projector + hybrid KDA/MLA latent-MoE decoder.

pub mod config;
pub mod inputs_processor;

use std::any::Any;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use inference_nn::layers::contains_tensor_or_weight_source;
use inference_nn::vision::moonvit::{
    MoonVitModel, MoonVitPatchMergerProjector, MoonVitPatchMergerV2Projector,
};
use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::amoe::AnyMoeBaseModelMixin;
use crate::kimi_k3::Model as TextModel;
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

/// Per-clip `(t, h, w)` grids and optional content hashes for the images in a forward pass.
#[derive(Default)]
pub struct KimiK3VlSpecificArgs {
    pub grids: Vec<(usize, usize, usize)>,
    pub clip_hashes: Vec<u64>,
}

enum Projector {
    V2(MoonVitPatchMergerV2Projector),
    V1(MoonVitPatchMergerProjector),
}

impl Projector {
    fn forward(&self, merged: &Tensor) -> Result<Tensor> {
        match self {
            Self::V2(p) => p.forward(merged),
            Self::V1(p) => p.forward(merged),
        }
    }

    fn residual_tensors(&self, root: &str) -> Vec<(String, Tensor)> {
        match self {
            Self::V2(p) => p.residual_tensors(root),
            Self::V1(p) => p.residual_tensors(root),
        }
    }
}

pub struct KimiK3VlModel {
    vision: MoonVitModel,
    projector: Projector,
    text: TextModel,
    media_placeholder_token_id: u32,
    text_prefix: &'static str,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
    encoder_cache_hits: Arc<AtomicUsize>,
    encoder_cache_misses: Arc<AtomicUsize>,
}

impl KimiK3VlModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let real_dev = normal_loading_metadata.real_device.clone();
        let moonvit_cfg = cfg.moonvit_config();
        let text_cfg = cfg.effective_text_config();

        let vision = MoonVitModel::load(
            vb.pp("vision_tower").set_device(real_dev.clone()),
            &moonvit_cfg,
        )?;

        let proj_vb = vb.pp("mm_projector").set_device(real_dev);
        let projector = match cfg.vision_config.mm_projector_type.as_str() {
            "patchmergerv2" => Projector::V2(MoonVitPatchMergerV2Projector::load(
                proj_vb,
                moonvit_cfg.hidden_size,
                moonvit_cfg.merge_kernel_size,
                text_cfg.hidden_size,
                cfg.projector_ln_eps(),
            )?),
            "patchmerger" => Projector::V1(MoonVitPatchMergerProjector::load(
                proj_vb,
                moonvit_cfg.hidden_size,
                moonvit_cfg.merge_kernel_size,
                text_cfg.hidden_size,
                cfg.projector_ln_eps(),
            )?),
            other => inference_tensor::bail!("unsupported Kimi-K3 mm_projector_type `{other}`"),
        };

        let text_prefix = if contains_tensor_or_weight_source(
            &vb.pp("language_model").pp("model").pp("embed_tokens"),
            "weight",
        ) {
            "language_model"
        } else {
            ""
        };
        let text = TextModel::new(&text_cfg, vb, normal_loading_metadata, attention_mechanism)?;

        Ok(Self {
            vision,
            projector,
            text,
            media_placeholder_token_id: cfg.media_placeholder_token_id,
            text_prefix,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
            encoder_cache_hits: Arc::new(AtomicUsize::new(0)),
            encoder_cache_misses: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn encode_clips(&self, pixel_values: &Tensor, args: &KimiK3VlSpecificArgs) -> Result<Tensor> {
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
            let merged = self.vision.forward_clip(&clip_pv, (t, h, w))?;
            let projected = self.projector.forward(&merged)?;
            if let Some(k) = key {
                self.encoder_cache
                    .lock()
                    .expect("encoder cache poisoned")
                    .insert(CacheModality::Image, k, vec![projected.clone()]);
            }
            features.push(projected);
        }
        Tensor::cat(&features, 0)
    }
}

impl IsqModel for KimiK3VlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        if self.text_prefix.is_empty() {
            uvb.extend(self.text.residual_tensors());
        } else {
            uvb.pp(self.text_prefix)
                .extend(self.text.residual_tensors());
        }
        uvb.extend(self.vision.residual_tensors("vision_tower"));
        uvb.extend(self.projector.residual_tensors("mm_projector"));
        uvb.to_safetensors()
    }
}

impl crate::speculative::SpeculativeTargetMixin for KimiK3VlModel {}
impl crate::model::BlockDiffusionMixin for KimiK3VlModel {}
impl AnyMoeBaseModelMixin for KimiK3VlModel {}

impl MultimodalModel for KimiK3VlModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let args = *model_specific_args
            .downcast::<KimiK3VlSpecificArgs>()
            .expect("Cannot downcast into `KimiK3VlSpecificArgs`");
        let mut embeds = self.text.get_input_embeddings(input_ids)?;
        if let Some(pv) = pixel_values
            && !args.grids.is_empty()
        {
            let features = self.encode_clips(&pv, &args)?;
            embeds = place_token_features(
                &embeds,
                input_ids,
                self.media_placeholder_token_id,
                &features,
                "Kimi-K3",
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
    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(KimiK3VlSpecificArgs::default())
    }
    fn supports_packed_prefill(&self) -> bool {
        false
    }
    fn supports_mixed_media_batches(&self) -> bool {
        true
    }
}
