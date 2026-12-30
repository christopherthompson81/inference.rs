//! GLM-4.1V, GLM-4.6V-Flash, GLM-OCR (`Glm4vModel`) and GLM-4.5V / GLM-4.6V (`Glm4vMoeModel`):
//! shared `Glm4vVisionModel` frontend + M-RoPE GLM-4 / GLM-4-MoE decoders.

pub mod config;
pub mod inputs_processor;
pub mod rope_index;

use std::any::Any;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use inference_nn::decoder::{CausalLm, LayerMasks};
use inference_nn::device_map::DeviceMappedMask;
use inference_nn::layers::masker::{CausalMaskConfig, PastKvLenCache};
use inference_nn::layers::{CausalMasker, contains_tensor_or_weight_source};
use inference_nn::vision::glm4v::{Glm4vVisionConfig, Glm4vVisionModel};
use inference_nn::vision::mrope::text_decode_mrope_position_ids_from_context;
use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::amoe::AnyMoeBaseModelMixin;
use crate::deepseek_family::new_family_model_with_prefix;
use crate::glm4_moe::{Glm4Moe, Glm4MoeAttention};
use crate::kv_cache::EitherCache;
use crate::media_inputs::media::place_token_features;
use crate::model::{
    IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel, RopePairing,
};
use crate::paged_attention::encoder_cache::{CacheModality, EncoderCacheManager};
use crate::paged_attention::{AttentionImplementation, ModelConfigLike, ModelConfigMetadata};
use crate::utils::unvarbuilder::UnVarBuilder;

pub use config::{Glm4vConfig, Glm4vMoeConfig};

const ENCODER_CACHE_ENTRIES: usize = 32;

/// Per-forward vision metadata for GLM-4V, GLM-4.5V, GLM-4.6V, and GLM-OCR.
#[derive(Default)]
pub struct Glm4vSpecificArgs {
    /// Full prompt token ids per batch row on host for chunked prefill M-RoPE computation.
    pub prompt_ids: Vec<Vec<u32>>,
    /// Per-row clip `(t, h, w)` grids (`t == 1`) in prompt order, covering images and video frames.
    pub clip_grids: Vec<Vec<(usize, usize, usize)>>,
    /// Optional content hashes aligned with the active clips in `pixel_values`.
    pub clip_hashes: Vec<u64>,
    /// Batch rows contributing active clip patches to `pixel_values`.
    pub vision_rows: Vec<usize>,
}

fn locate_prefixes(vb: &ShardedVarBuilder) -> (&'static str, &'static str) {
    let text_prefix = if contains_tensor_or_weight_source(
        &vb.pp("model").pp("language_model").pp("embed_tokens"),
        "weight",
    ) {
        "model.language_model"
    } else {
        "model"
    };
    let vision_prefix = if contains_tensor_or_weight_source(
        &vb.pp("model").pp("visual").pp("patch_embed").pp("proj"),
        "weight",
    ) {
        "model.visual"
    } else {
        "visual"
    };
    (text_prefix, vision_prefix)
}

fn vb_at(vb: &ShardedVarBuilder, prefix: &str) -> ShardedVarBuilder {
    prefix.split('.').fold(vb.clone(), |b, part| b.pp(part))
}

fn window_clips(
    full_ids: &[u32],
    offset: usize,
    window_image_tokens: usize,
    image_token_id: u32,
    row_grids: &[(usize, usize, usize)],
    merge: usize,
) -> Result<Range<usize>> {
    if window_image_tokens == 0 {
        return Ok(0..0);
    }
    let mut cursor = 0usize;
    let mut first = None;
    let mut tokens = 0usize;
    let mut end = 0usize;
    for (i, &(t, h, w)) in row_grids.iter().enumerate() {
        let clip_tokens = t * (h / merge) * (w / merge);
        let start = (cursor..full_ids.len())
            .find(|&pos| full_ids[pos] == image_token_id)
            .ok_or_else(|| {
                inference_tensor::Error::msg("GLM-4V prompt has fewer image tokens than clip grids")
            })?;
        if first.is_none() && start >= offset {
            first = Some(i);
            end = i;
        }
        if first.is_some() && tokens < window_image_tokens {
            tokens += clip_tokens;
            end = i + 1;
        }
        cursor = start + clip_tokens;
    }
    let first = first.unwrap_or(row_grids.len());
    if tokens != window_image_tokens {
        inference_tensor::bail!(
            "{window_image_tokens} GLM-4V image tokens in this pass do not align with whole clips after position {offset}"
        );
    }
    Ok(first..end)
}

struct VisionFrontend {
    vision: Glm4vVisionModel,
    vision_root: &'static str,
    image_token_id: u32,
    spatial_merge_size: usize,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
    encoder_cache_hits: Arc<AtomicUsize>,
    encoder_cache_misses: Arc<AtomicUsize>,
}

impl VisionFrontend {
    fn load(
        vb: &ShardedVarBuilder,
        vision_root: &'static str,
        real_dev: Device,
        vision_cfg: &Glm4vVisionConfig,
        image_token_id: u32,
    ) -> Result<Self> {
        let vision =
            Glm4vVisionModel::load(vb_at(vb, vision_root).set_device(real_dev), vision_cfg)?;
        Ok(Self {
            vision,
            vision_root,
            image_token_id,
            spatial_merge_size: vision_cfg.spatial_merge_size,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
            encoder_cache_hits: Arc::new(AtomicUsize::new(0)),
            encoder_cache_misses: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn position_ids(
        &self,
        input_ids: &Tensor,
        args: &Glm4vSpecificArgs,
        ctx: &ModelForwardContext<'_>,
        dev: &Device,
    ) -> Result<Tensor> {
        let (batch, len) = input_ids.dims2()?;
        // Decode steps carry +delta in ctx.position_ids() / device rope_positions, keeping graphs device-only.
        if args.vision_rows.is_empty()
            && let Some(positions) = text_decode_mrope_position_ids_from_context(input_ids, ctx)?
        {
            return Ok(positions);
        }
        let seqlen_offsets = ctx.seqlen_offsets();
        let grids: Vec<Vec<(usize, usize, usize)>> = if args.clip_grids.is_empty() {
            vec![Vec::new(); batch]
        } else {
            args.clip_grids.clone()
        };
        let prompt_ids = if args.prompt_ids.is_empty() {
            input_ids.to_vec2::<u32>()?
        } else {
            args.prompt_ids.clone()
        };
        rope_index::window_positions(
            &prompt_ids,
            &grids,
            self.image_token_id,
            self.spatial_merge_size,
            seqlen_offsets,
            len,
            dev,
        )
    }

    fn merge_embeds(
        &self,
        input_ids: &Tensor,
        text_embeds: Tensor,
        pixel_values: Option<Tensor>,
        args: &Glm4vSpecificArgs,
        seqlen_offsets: &[usize],
    ) -> Result<Tensor> {
        if args.vision_rows.is_empty() {
            return Ok(text_embeds);
        }
        let Some(pv) = pixel_values else {
            return Ok(text_embeds);
        };
        let (batch, _) = input_ids.dims2()?;
        let mut rows = (0..batch)
            .map(|b| text_embeds.narrow(0, b, 1))
            .collect::<Result<Vec<_>>>()?;
        let mut pv_offset = 0usize;
        let mut hash_cursor = 0usize;
        for &b in &args.vision_rows {
            let row_ids = input_ids.narrow(0, b, 1)?;
            let row_id_vec = row_ids.flatten_all()?.to_vec1::<u32>()?;
            let window_image_tokens = row_id_vec
                .iter()
                .filter(|&&id| id == self.image_token_id)
                .count();
            let row_grids = args.clip_grids.get(b).map(Vec::as_slice).unwrap_or(&[]);
            let full_ids = args
                .prompt_ids
                .get(b)
                .map(Vec::as_slice)
                .unwrap_or(&row_id_vec);
            let offset_in_prompt = seqlen_offsets.get(b).copied().unwrap_or(0);
            let active = window_clips(
                full_ids,
                offset_in_prompt,
                window_image_tokens,
                self.image_token_id,
                row_grids,
                self.spatial_merge_size,
            )?;
            if active.is_empty() {
                continue;
            }
            let mut features = Vec::with_capacity(active.len());
            for &(t, h, w) in &row_grids[active] {
                let patches = t * h * w;
                let key = args.clip_hashes.get(hash_cursor).copied();
                hash_cursor += 1;
                let hit = key.and_then(|k| {
                    let mut cache = self.encoder_cache.lock().expect("encoder cache poisoned");
                    cache.get(CacheModality::Image, k).map(|out| out[0].clone())
                });
                if let Some(hit) = hit {
                    self.encoder_cache_hits.fetch_add(1, Ordering::Relaxed);
                    pv_offset += patches;
                    features.push(hit);
                    continue;
                }
                self.encoder_cache_misses.fetch_add(1, Ordering::Relaxed);
                let clip_pv = pv.narrow(0, pv_offset, patches)?;
                pv_offset += patches;
                let projected = self.vision.forward_clip(&clip_pv, (t, h, w))?;
                if let Some(k) = key {
                    self.encoder_cache
                        .lock()
                        .expect("encoder cache poisoned")
                        .insert(CacheModality::Image, k, vec![projected.clone()]);
                }
                features.push(projected);
            }
            let row_features = if features.len() == 1 {
                features.pop().expect("single feature")
            } else {
                Tensor::cat(&features, 0)?
            };
            rows[b] = place_token_features(
                &rows[b],
                &row_ids,
                self.image_token_id,
                &row_features,
                "GLM-4V",
            )?;
        }
        Tensor::cat(&rows, 0)
    }

    fn counters(&self) -> (Arc<AtomicUsize>, Arc<AtomicUsize>) {
        (
            self.encoder_cache_hits.clone(),
            self.encoder_cache_misses.clone(),
        )
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        self.vision.residual_tensors(self.vision_root)
    }
}

pub struct Glm4vModel {
    frontend: VisionFrontend,
    text: CausalLm,
}

impl Glm4vModel {
    pub fn new(
        cfg: &Glm4vConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let (text_prefix, vision_prefix) = locate_prefixes(&vb);
        let real_dev = normal_loading_metadata.real_device.clone();
        let vision_cfg = cfg.glm4v_vision_config();
        let frontend = VisionFrontend::load(
            &vb,
            vision_prefix,
            real_dev,
            &vision_cfg,
            cfg.image_token_id,
        )?;
        // HF GLM-4V / GLM-OCR use adjacent pairs; GGUF M-RoPE permutes Q/K to half-split.
        let is_gptx = matches!(
            normal_loading_metadata.rope_pairing,
            Some(RopePairing::HalfSplit)
        );
        let spec = cfg.text_config.decoder_spec(
            cfg.is_glm_ocr(),
            text_prefix,
            cfg.tie_word_embeddings,
            cfg.quantization_config.as_ref(),
        );
        let text = CausalLm::new_inner(
            &spec,
            vb_at(&vb, text_prefix),
            vb.pp("lm_head"),
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self { frontend, text })
    }
}

impl IsqModel for Glm4vModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.extend(self.text.residual_tensors());
        uvb.extend(self.frontend.residual_tensors());
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for Glm4vModel {}
impl crate::speculative::SpeculativeTargetMixin for Glm4vModel {}
impl crate::model::BlockDiffusionMixin for Glm4vModel {}

impl MultimodalModel for Glm4vModel {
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
            .downcast::<Glm4vSpecificArgs>()
            .expect("Cannot downcast into `Glm4vSpecificArgs`");
        let dev = NormalModel::device(&self.text);
        let position_ids = self.frontend.position_ids(input_ids, &args, ctx, dev)?;
        let text_embeds = self.text.get_input_embeddings(input_ids)?;
        let seqlen_offsets = ctx.seqlen_offsets();
        let embeds = self.frontend.merge_embeds(
            input_ids,
            text_embeds,
            pixel_values,
            &args,
            seqlen_offsets,
        )?;
        let mask = CausalMasker.make_causal_mask(
            input_ids,
            &seqlen_offsets as &dyn PastKvLenCache,
            embeds.dtype(),
            &CausalMaskConfig::default(),
        )?;
        let masks = LayerMasks::new(
            Some(DeviceMappedMask::new(mask, self.text.stack_mapper())?),
            None,
            None,
        );
        let (cos, sin) = self.text.mrope_tables(&position_ids, embeds.dtype())?;
        ctx.set_rope_tables(cos, sin);
        self.text.forward_with_masks(embeds, &masks, ctx)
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
        Some(self.frontend.counters())
    }
    fn supports_decode_graphs(&self) -> bool {
        self.text.supports_decode_graphs_with_device_mrope()
    }
    fn default_model_specific_args(&self, input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(Glm4vSpecificArgs {
            prompt_ids: input_ids.to_vec2::<u32>().unwrap_or_default(),
            ..Default::default()
        })
    }
    fn supports_packed_prefill(&self) -> bool {
        false
    }
    fn supports_mixed_media_batches(&self) -> bool {
        true
    }
}

pub struct Glm4vMoeModel {
    frontend: VisionFrontend,
    text: Glm4Moe,
}

impl Glm4vMoeModel {
    pub fn new(
        cfg: &Glm4vMoeConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let (text_prefix, vision_prefix) = locate_prefixes(&vb);
        let real_dev = normal_loading_metadata.real_device.clone();
        let vision_cfg = cfg.glm4v_vision_config();
        let frontend = VisionFrontend::load(
            &vb,
            vision_prefix,
            real_dev,
            &vision_cfg,
            cfg.image_token_id,
        )?;
        // Both HF Glm4vMoe and GGUF glm4moe use half-split (NeoX) ordering.
        let is_gptx = !matches!(
            normal_loading_metadata.rope_pairing,
            Some(RopePairing::Adjacent)
        );
        let text_cfg = cfg.effective_text_config();
        let family = text_cfg.family_with_mrope(Some(cfg.mrope_section()))?;
        let text = new_family_model_with_prefix::<Glm4MoeAttention>(
            &family,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
            text_prefix,
        )?;
        Ok(Self { frontend, text })
    }
}

impl IsqModel for Glm4vMoeModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.extend(self.text.residual_tensors());
        uvb.extend(self.frontend.residual_tensors());
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for Glm4vMoeModel {}
impl crate::speculative::SpeculativeTargetMixin for Glm4vMoeModel {}
impl crate::model::BlockDiffusionMixin for Glm4vMoeModel {}

impl MultimodalModel for Glm4vMoeModel {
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
            .downcast::<Glm4vSpecificArgs>()
            .expect("Cannot downcast into `Glm4vSpecificArgs`");
        let dev = NormalModel::device(&self.text);
        let position_ids = self.frontend.position_ids(input_ids, &args, ctx, dev)?;
        let text_embeds = self.text.get_input_embeddings(input_ids)?;
        let seqlen_offsets = ctx.seqlen_offsets();
        let embeds = self.frontend.merge_embeds(
            input_ids,
            text_embeds,
            pixel_values,
            &args,
            seqlen_offsets,
        )?;
        let mask = CausalMasker.make_causal_mask(
            input_ids,
            &seqlen_offsets as &dyn PastKvLenCache,
            embeds.dtype(),
            &CausalMaskConfig::default(),
        )?;
        let masks = LayerMasks::new(
            Some(DeviceMappedMask::new(mask, self.text.stack_mapper())?),
            None,
            None,
        );
        let (cos, sin) = self
            .text
            .mrope_tables_with(|attn| attn.mrope_cos_sin(&position_ids, embeds.dtype()))?;
        ctx.set_rope_tables(cos, sin);
        self.text.forward_with_masks(embeds, &masks, ctx)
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
        Some(self.frontend.counters())
    }
    fn supports_decode_graphs(&self) -> bool {
        true
    }
    fn default_model_specific_args(&self, input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(Glm4vSpecificArgs {
            prompt_ids: input_ids.to_vec2::<u32>().unwrap_or_default(),
            ..Default::default()
        })
    }
    fn supports_packed_prefill(&self) -> bool {
        false
    }
    fn supports_mixed_media_batches(&self) -> bool {
        true
    }
}
