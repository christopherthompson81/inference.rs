//! MiniMax-M3 multimodal (`MiniMaxM3SparseForConditionalGeneration`): Conv3d 3D-RoPE ViT +
//! dual-stage GELU patch-merge projector over the MiniMax-M3 sparse-attention MoE text backbone.

pub mod config;
pub mod inputs_processor;
pub mod vision;

use std::any::Any;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use inference_nn::{
    amoe::AnyMoeBaseModelMixin,
    kv_cache::EitherCache,
    media_inputs::media::place_token_features,
    model::{
        BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
        NormalModel,
    },
    paged_attention::{
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
        encoder_cache::{CacheModality, EncoderCacheManager},
    },
    utils::unvarbuilder::UnVarBuilder,
};
use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

pub use config::Config;
pub use vision::MiniMaxM3VisionModel;

const ENCODER_CACHE_ENTRIES: usize = 32;

pub struct MinimaxM3ClipSpec {
    pub grid: (usize, usize, usize),
    pub hash: Option<u64>,
    pub is_video: bool,
}

#[derive(Default)]
pub struct MinimaxM3VlSpecificArgs {
    pub clips: Vec<MinimaxM3ClipSpec>,
}

pub struct MinimaxM3VlModel {
    vision: MiniMaxM3VisionModel,
    text: crate::minimax_m3::Model,
    image_token_id: u32,
    video_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
    encoder_cache_hits: Arc<AtomicUsize>,
    encoder_cache_misses: Arc<AtomicUsize>,
}

impl MinimaxM3VlModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let real_dev = normal_loading_metadata.real_device.clone();
        let vision = MiniMaxM3VisionModel::load(vb.clone().set_device(real_dev), cfg)?;
        let text = crate::minimax_m3::Model::new(
            &cfg.effective_text_config(),
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            vision,
            text,
            image_token_id: cfg.image_token_index,
            video_token_id: cfg.video_token_index,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
            encoder_cache_hits: Arc::new(AtomicUsize::new(0)),
            encoder_cache_misses: Arc::new(AtomicUsize::new(0)),
        })
    }

    pub fn encode_clip(
        &self,
        pixel_values: &Tensor,
        grid: (usize, usize, usize),
    ) -> Result<Tensor> {
        self.vision.forward_clip(pixel_values, grid)
    }

    fn encode_clips(
        &self,
        pixel_values: &Tensor,
        args: &MinimaxM3VlSpecificArgs,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let mut image_feats = Vec::new();
        let mut video_feats = Vec::new();
        let mut offset = 0usize;
        for clip in &args.clips {
            let (t, h, w) = clip.grid;
            let patches = t * h * w;
            let modality = if clip.is_video {
                CacheModality::Video
            } else {
                CacheModality::Image
            };
            let hit = clip.hash.and_then(|k| {
                let mut cache = self.encoder_cache.lock().expect("encoder cache poisoned");
                cache.get(modality, k).map(|out| out[0].clone())
            });
            let projected = if let Some(hit) = hit {
                self.encoder_cache_hits.fetch_add(1, Ordering::Relaxed);
                hit
            } else {
                self.encoder_cache_misses.fetch_add(1, Ordering::Relaxed);
                let clip_pv = pixel_values.narrow(0, offset, patches)?;
                let out = self.vision.forward_clip(&clip_pv, clip.grid)?;
                if let Some(k) = clip.hash {
                    self.encoder_cache
                        .lock()
                        .expect("encoder cache poisoned")
                        .insert(modality, k, vec![out.clone()]);
                }
                out
            };
            offset += patches;
            if clip.is_video {
                video_feats.push(projected);
            } else {
                image_feats.push(projected);
            }
        }
        let cat_opt = |mut list: Vec<Tensor>| -> Result<Option<Tensor>> {
            if list.is_empty() {
                Ok(None)
            } else if list.len() == 1 {
                Ok(list.pop())
            } else {
                let refs: Vec<&Tensor> = list.iter().collect();
                Tensor::cat(&refs, 0).map(Some)
            }
        };
        Ok((cat_opt(image_feats)?, cat_opt(video_feats)?))
    }
}

impl IsqModel for MinimaxM3VlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.extend(self.text.residual_tensors());
        uvb.extend(self.vision.residual_tensors());
        uvb.to_safetensors()
    }
}

impl inference_nn::speculative::SpeculativeTargetMixin for MinimaxM3VlModel {}
impl BlockDiffusionMixin for MinimaxM3VlModel {}
impl AnyMoeBaseModelMixin for MinimaxM3VlModel {}

impl MultimodalModel for MinimaxM3VlModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let args = *model_specific_args
            .downcast::<MinimaxM3VlSpecificArgs>()
            .expect("Cannot downcast into `MinimaxM3VlSpecificArgs`");
        let mut embeds = self.text.embed(input_ids)?;
        if let Some(pv) = pixel_values
            && !args.clips.is_empty()
        {
            let (image_feats, video_feats) = self.encode_clips(&pv, &args)?;
            if let Some(feats) = image_feats {
                embeds = place_token_features(
                    &embeds,
                    input_ids,
                    self.image_token_id,
                    &feats,
                    "MiniMax-M3",
                )?;
            }
            if let Some(feats) = video_feats {
                embeds = place_token_features(
                    &embeds,
                    input_ids,
                    self.video_token_id,
                    &feats,
                    "MiniMax-M3",
                )?;
            }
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
        Box::new(MinimaxM3VlSpecificArgs::default())
    }

    fn supports_packed_prefill(&self) -> bool {
        false
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }
}
