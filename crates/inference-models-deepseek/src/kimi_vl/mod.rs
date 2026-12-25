//! Kimi-VL (`KimiVLForConditionalGeneration`) and Kimi-K2.5 (`KimiK25ForConditionalGeneration`):
//! MoonViT / MoonViT3d native-resolution vision encoder + PatchMergerMLP projector + DeepSeek-V3 MLA/MoE decoder.

pub mod config;
pub mod inputs_processor;
pub mod preprocess;

use std::any::Any;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use inference_nn::layers::contains_tensor_or_weight_source;
use inference_nn::vision::moonvit::{MoonVitModel, MoonVitPatchMergerProjector};
use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::amoe::AnyMoeBaseModelMixin;
use crate::deepseek::DeepSeekVersion;
use crate::deepseek_family::{FamilyModel, MlaAttention, new_family_model};
use crate::kv_cache::EitherCache;
use crate::media_inputs::media::place_token_features;
use crate::model::{
    IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel,
};
use crate::paged_attention::encoder_cache::{CacheModality, EncoderCacheManager};
use crate::paged_attention::{AttentionImplementation, ModelConfigMetadata};
use crate::utils::unvarbuilder::UnVarBuilder;

pub use config::{Config, KimiVlVariant};

const ENCODER_CACHE_ENTRIES: usize = 32;

/// Per-clip `(t, h, w)` grids and optional content hashes for the images/video chunks in a forward pass.
#[derive(Default)]
pub struct KimiVlSpecificArgs {
    pub grids: Vec<(usize, usize, usize)>,
    pub clip_hashes: Vec<u64>,
}

pub struct KimiVlModel {
    vision: MoonVitModel,
    projector: MoonVitPatchMergerProjector,
    text: FamilyModel<MlaAttention>,
    media_placeholder_token_id: u32,
    vision_root: &'static str,
    projector_root: &'static str,
    text_prefix: &'static str,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
    encoder_cache_hits: Arc<AtomicUsize>,
    encoder_cache_misses: Arc<AtomicUsize>,
}

impl KimiVlModel {
    pub fn new(
        cfg: &Config,
        variant: KimiVlVariant,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let variant = cfg.variant(variant);
        let real_dev = normal_loading_metadata.real_device.clone();
        let moonvit_cfg = cfg.moonvit_config(variant);
        let text_cfg = cfg.effective_text_config();

        // Detect `transformers` K2.5/K2.6 (`model.vision_tower` / `model.mm_projector`) vs
        // native Moonshot / GGUF layout (`vision_tower` / `multi_modal_projector` or `mm_projector`).
        let transformers_root = !contains_tensor_or_weight_source(
            &vb.pp("vision_tower").pp("patch_embed").pp("proj"),
            "weight",
        ) && contains_tensor_or_weight_source(
            &vb.pp("model")
                .pp("vision_tower")
                .pp("patch_embed")
                .pp("proj"),
            "weight",
        );

        let (vision_vb, vision_root) = if transformers_root {
            (vb.pp("model").pp("vision_tower"), "model.vision_tower")
        } else {
            (vb.pp("vision_tower"), "vision_tower")
        };
        let vision = MoonVitModel::load(vision_vb.set_device(real_dev.clone()), &moonvit_cfg)?;

        let (proj_vb, projector_root) = if transformers_root {
            (vb.pp("model").pp("mm_projector"), "model.mm_projector")
        } else if contains_tensor_or_weight_source(
            &vb.pp("multi_modal_projector").pp("pre_norm"),
            "weight",
        ) {
            (vb.pp("multi_modal_projector"), "multi_modal_projector")
        } else {
            (vb.pp("mm_projector"), "mm_projector")
        };
        let projector = MoonVitPatchMergerProjector::load(
            proj_vb.set_device(real_dev),
            moonvit_cfg.hidden_size,
            moonvit_cfg.merge_kernel_size,
            text_cfg.hidden_size,
            cfg.projector_ln_eps(),
        )?;

        let (text_vb, text_prefix) = if contains_tensor_or_weight_source(
            &vb.pp("language_model").pp("model").pp("embed_tokens"),
            "weight",
        ) {
            (vb.pp("language_model"), "language_model")
        } else {
            (vb.clone(), "")
        };
        let text = new_family_model::<MlaAttention>(
            &text_cfg.family(DeepSeekVersion::V3),
            text_vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;

        Ok(Self {
            vision,
            projector,
            text,
            media_placeholder_token_id: cfg.media_placeholder_token_id,
            vision_root,
            projector_root,
            text_prefix,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
            encoder_cache_hits: Arc::new(AtomicUsize::new(0)),
            encoder_cache_misses: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn encode_clips(&self, pixel_values: &Tensor, args: &KimiVlSpecificArgs) -> Result<Tensor> {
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

impl IsqModel for KimiVlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        if self.text_prefix.is_empty() {
            uvb.extend(self.text.residual_tensors());
        } else {
            uvb.pp(self.text_prefix)
                .extend(self.text.residual_tensors());
        }
        uvb.extend(self.vision.residual_tensors(self.vision_root));
        uvb.extend(self.projector.residual_tensors(self.projector_root));
        uvb.to_safetensors()
    }
}

impl crate::speculative::SpeculativeTargetMixin for KimiVlModel {}
impl crate::model::BlockDiffusionMixin for KimiVlModel {}
impl AnyMoeBaseModelMixin for KimiVlModel {}

impl MultimodalModel for KimiVlModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        self.text.layer_stream()
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let args = *model_specific_args
            .downcast::<KimiVlSpecificArgs>()
            .expect("Cannot downcast into `KimiVlSpecificArgs`");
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
                "Kimi-VL",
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
        Box::new(KimiVlSpecificArgs::default())
    }
    fn supports_packed_prefill(&self) -> bool {
        false
    }
    fn supports_mixed_media_batches(&self) -> bool {
        true
    }
}
