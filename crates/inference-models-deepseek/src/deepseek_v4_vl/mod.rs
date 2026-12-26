//! DeepSeek-V4 multimodal model (`DeepseekV4ForCausalLM` with `vision_n_layers > 0`).

pub mod config;
pub mod inputs_processor;
pub mod preprocess;
pub mod vision;

use std::any::Any;
use std::sync::{Arc, Mutex};

use inference_nn::{
    amoe::AnyMoeBaseModelMixin,
    kv_cache::EitherCache,
    model::{
        BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
        NormalModel,
    },
    paged_attention::{
        AttentionImplementation, ModelConfigLike, ModelConfigMetadata,
        encoder_cache::{CacheModality, EncoderCacheManager},
    },
};
use inference_quant::ShardedVarBuilder;
use inference_tensor::{Device, Result, Tensor};

use crate::deepseek_v4::{DeepseekV4, Dsv4ImageSpan};
pub use config::{Config, DeepseekV4VisionConfig};
use vision::DeepseekV4VisionTower;

const ENCODER_CACHE_PICTURES: usize = 32;

#[derive(Clone, Copy, Debug)]
pub struct ImageBlockPlacement {
    pub block_start: usize,
    pub block_len: usize,
    pub lead_pad: usize,
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    pub hash: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct ImageBlockInput {
    pub placement: ImageBlockPlacement,
    pub patches: Tensor,
}

#[derive(Default)]
pub struct DeepSeekV4VlArgs {
    pub batch_blocks: Vec<Vec<ImageBlockInput>>,
}

pub struct DeepSeekV4VlModel {
    text: DeepseekV4,
    tower: DeepseekV4VisionTower,
    encoder_cache: Mutex<EncoderCacheManager>,
}

type SplicedImages = (Tensor, Option<Tensor>, Option<Vec<Vec<Dsv4ImageSpan>>>);

impl DeepSeekV4VlModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let device = normal_loading_metadata.real_device.clone();
        let tower = DeepseekV4VisionTower::load(
            &cfg.vision,
            vb.clone().without_lora_registry().set_device(device),
        )?;
        let text = DeepseekV4::new(&cfg.text, vb, normal_loading_metadata, attention_mechanism)?;
        Ok(Self {
            text,
            tower,
            encoder_cache: Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_PICTURES)),
        })
    }

    fn encode_aligner_cached(&self, block: &ImageBlockInput) -> Result<Tensor> {
        let p = &block.placement;
        if let Some(hash) = p.hash {
            let cached = self
                .encoder_cache
                .lock()
                .expect("encoder cache lock poisoned")
                .get(CacheModality::Image, hash);
            if let Some(cached) = cached {
                return Ok(cached[0].clone());
            }
        }
        let rows = self
            .tower
            .encode_aligner(&block.patches, p.n_vit_h, p.n_vit_w)?;
        if let Some(hash) = p.hash {
            self.encoder_cache
                .lock()
                .expect("encoder cache lock poisoned")
                .insert(CacheModality::Image, hash, vec![rows.clone()]);
        }
        Ok(rows)
    }

    fn splice_images(
        &self,
        embeds: Tensor,
        offsets: &[usize],
        args: &DeepSeekV4VlArgs,
    ) -> Result<SplicedImages> {
        let (b, s, hidden) = embeds.dims3()?;
        if args.batch_blocks.iter().all(Vec::is_empty) {
            return Ok((embeds, None, None));
        }
        let dtype = embeds.dtype();
        let device = embeds.device();
        let mut mask_vals = vec![0u8; b * s];
        let mut all_spans = Vec::with_capacity(b);
        let mut any_overlap = false;
        let mut seq_rows = Vec::with_capacity(b);

        for bi in 0..b {
            let past = offsets[bi];
            let chunk_end = past + s;
            let seq_embed = embeds.narrow(0, bi, 1)?.squeeze(0)?;
            let mut spans = Vec::new();
            let mut pieces: Vec<(usize, usize, Tensor)> = Vec::new();

            if let Some(blocks) = args.batch_blocks.get(bi) {
                for block in blocks {
                    let p = &block.placement;
                    let block_end = p.block_start + p.block_len;
                    if block_end <= past || p.block_start >= chunk_end {
                        continue;
                    }
                    any_overlap = true;
                    let span_start = p.block_start + p.lead_pad;
                    let span_end = block_end - 1;
                    spans.push(Dsv4ImageSpan {
                        start: span_start,
                        end: span_end,
                    });

                    let ov_start = p.block_start.max(past);
                    let ov_end = block_end.min(chunk_end);
                    let rel_start = ov_start - past;
                    let rel_end = ov_end - past;
                    for t in rel_start..rel_end {
                        mask_vals[bi * s + t] = 1;
                    }

                    let aligner = self.encode_aligner_cached(block)?;
                    let full_block = self
                        .tower
                        .assemble_block(&aligner, p.n_llm_h, p.n_llm_w, p.lead_pad)?
                        .to_device(device)?
                        .to_dtype(dtype)?;
                    let slice =
                        full_block.narrow(0, ov_start - p.block_start, ov_end - ov_start)?;
                    pieces.push((rel_start, rel_end, slice));
                }
            }

            pieces.sort_by_key(|(start, _, _)| *start);
            let rebuilt = if pieces.is_empty() {
                seq_embed
            } else {
                let mut parts = Vec::new();
                let mut cursor = 0usize;
                for (start, end, slice) in pieces {
                    if start > cursor {
                        parts.push(seq_embed.narrow(0, cursor, start - cursor)?);
                    }
                    parts.push(slice);
                    cursor = end;
                }
                if cursor < s {
                    parts.push(seq_embed.narrow(0, cursor, s - cursor)?);
                }
                let refs: Vec<&Tensor> = parts.iter().collect();
                Tensor::cat(&refs, 0)?
            };
            seq_rows.push(rebuilt.reshape((1, s, hidden))?);
            all_spans.push(spans);
        }

        if !any_overlap {
            return Ok((embeds, None, None));
        }
        let refs: Vec<&Tensor> = seq_rows.iter().collect();
        let merged = Tensor::cat(&refs, 0)?;
        let image_mask = Tensor::from_vec(mask_vals, (b * s,), device)?;
        Ok((merged, Some(image_mask), Some(all_spans)))
    }
}

impl IsqModel for DeepSeekV4VlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self.text.residual_tensors();
        tensors.extend(self.tower.residual_tensors());
        tensors
    }

    fn residual_tensors_moe_experts_only(&self) -> Option<Vec<(String, Tensor)>> {
        let mut tensors = self.text.residual_tensors_moe_experts_only()?;
        tensors.extend(self.tower.residual_tensors());
        Some(tensors)
    }
}

impl BlockDiffusionMixin for DeepSeekV4VlModel {}
impl AnyMoeBaseModelMixin for DeepSeekV4VlModel {}
inference_nn::delegate_speculative_target!(DeepSeekV4VlModel, text: crate::deepseek_v4::DeepseekV4);

impl MultimodalModel for DeepSeekV4VlModel {
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        crate::model::NormalModel::layer_stream(&self.text)
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let embeds = self.text.embed(input_ids)?;
        let (embeds, image_mask, image_spans) =
            match model_specific_args.downcast::<DeepSeekV4VlArgs>() {
                Ok(args) => self.splice_images(embeds, ctx.seqlen_offsets(), &args)?,
                Err(_) => (embeds, None, None),
            };
        self.text.forward_embeds(
            embeds,
            input_ids,
            image_mask.as_ref(),
            image_spans.as_deref(),
            ctx,
        )
    }

    fn device(&self) -> &Device {
        NormalModel::device(&self.text)
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }

    fn token_window(&self) -> Option<usize> {
        NormalModel::token_window(&self.text)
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

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(DeepSeekV4VlArgs::default())
    }
}
