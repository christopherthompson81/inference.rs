//! An image tower in front of a text decoder: each image's features take the place of its placeholder tokens.

use std::{any::Any, sync::Mutex};

use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, FlashParams},
    decoder::{AttentionBlock, CausalLm, Ffn, LayerAttention, LayerFfn, LayerMasks},
    device_map::DeviceMappedMask,
    kv_cache::EitherCache,
    layers::{CausalMasker, masker::CausalMaskConfig},
    media_inputs::{
        image_prompt::{ImagePromptArgs, PromptImage},
        media::place_token_features,
    },
    model::{BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalModel},
    paged_attention::{
        ModelConfigMetadata,
        block_hash::MultimodalAttentionPolicy,
        encoder_cache::{CacheModality, EncoderCacheBatchLookup, EncoderCacheManager},
    },
    utils::unvarbuilder::UnVarBuilder,
    vision::{mrope::text_decode_position_ids_from_context, token_experts::TokenExperts},
};

const ENCODER_CACHE_IMAGES: usize = 32;

/// A vision encoder with its projector into the text model.
pub trait ImageTower: Send + Sync {
    /// One image's features, `(tokens, text hidden size)`.
    fn encode(&self, image: &PromptImage) -> Result<Tensor>;
    /// The tensors ISQ leaves alone, under their checkpoint names.
    fn residual_tensors(&self) -> Vec<(String, Tensor)>;
}

/// What a model says of itself beside its tower and decoder.
pub struct ImageTextNames {
    pub model: &'static str,
    /// The text stack's prefix in the checkpoint.
    pub text: &'static str,
}

pub struct ImageTextModel<A = AttentionBlock, F = Ffn> {
    names: ImageTextNames,
    tower: Box<dyn ImageTower>,
    text: CausalLm<A, F>,
    encoder_cache: Mutex<EncoderCacheManager>,
    position_planes: usize,
    count_every_plane: bool,
    image_attention: MultimodalAttentionPolicy,
    token_experts: bool,
}

impl<A: LayerAttention, F: LayerFfn> ImageTextModel<A, F> {
    pub fn new(names: ImageTextNames, tower: Box<dyn ImageTower>, text: CausalLm<A, F>) -> Self {
        Self {
            names,
            tower,
            text,
            encoder_cache: Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_IMAGES)),
            position_planes: 0,
            count_every_plane: false,
            image_attention: MultimodalAttentionPolicy::Causal,
            token_experts: false,
        }
    }

    /// The decoder rotates by `planes` planes of positions, the first a count and the rest zero outside images.
    pub fn with_position_planes(mut self, planes: usize) -> Self {
        self.position_planes = planes;
        self
    }

    /// The same, with every plane a count outside images.
    pub fn with_counted_position_planes(mut self, planes: usize) -> Self {
        self.count_every_plane = true;
        self.with_position_planes(planes)
    }

    /// An image's tokens attend to one another both ways.
    pub fn with_bidirectional_images(mut self) -> Self {
        self.image_attention = MultimodalAttentionPolicy::NonCausal;
        self
    }

    /// The last position plane marks the tokens each layer's vision weights take.
    pub fn with_token_experts(mut self) -> Self {
        self.token_experts = true;
        self
    }

    /// `(plane, batch, tokens)` positions of a step after the prompt.
    fn planes(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let (batch, tokens) = input_ids.dims2()?;
        let count = match text_decode_position_ids_from_context(input_ids, ctx)? {
            Some(count) => count,
            None => match ctx.text_positions(input_ids.device(), tokens)? {
                Some(count) => count.reshape((batch, tokens))?,
                None => inference_tensor::bail!("{} got no positions", self.names.model),
            },
        };
        let count = count.to_dtype(DType::U32)?.unsqueeze(0)?;
        if self.count_every_plane {
            return count.repeat((self.position_planes, 1, 1));
        }
        let rest = Tensor::zeros(
            (self.position_planes - 1, batch, tokens),
            DType::U32,
            count.device(),
        )?;
        Tensor::cat(&[&count, &rest], 0)
    }

    /// Masks that open each image's tokens to one another; `None` where a causal step will do, or where the paged
    /// kernels read the images' ranges themselves.
    fn image_masks(
        &self,
        input_ids: &Tensor,
        image_token: Option<u32>,
        dtype: DType,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Option<LayerMasks>> {
        if self.image_attention == MultimodalAttentionPolicy::Causal {
            return Ok(None);
        }
        let Some(image_token) = image_token else {
            return Ok(None);
        };
        let ids = input_ids.to_dtype(DType::U32)?.to_vec2::<u32>()?;
        let paged_ranges = ctx
            .paged_input_metadata()
            .is_some_and(|metadata| metadata.has_noncausal_mm_context);
        if paged_ranges && input_ids.device().is_cuda() && crate::utils::using_flash_attn() {
            return Ok(None);
        }
        if ctx.flash_params().packed {
            inference_tensor::bail!("{}'s packed images have no ranges", self.names.model);
        }
        let causal = CausalMasker.make_causal_mask(
            input_ids,
            &ctx.mask_cache(&self.text.cache().normal().0),
            dtype,
            &CausalMaskConfig {
                force_custom: true,
                ..Default::default()
            },
        )?;
        let AttentionMask::Custom(causal) = causal else {
            inference_tensor::bail!("a prompt step has a mask");
        };
        let causal = causal.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
        let keys = causal.dim(D::Minus1)?;
        let causal = causal.flatten_all()?.to_vec1::<f32>()?;
        let past = keys - ids[0].len();
        let mut masks = Vec::with_capacity(ids.len() * causal.len());
        for ids in &ids {
            let row = masks.len();
            masks.extend_from_slice(&causal);
            for run in token_runs(ids, image_token) {
                for query in run.clone() {
                    let start = row + query * keys + past;
                    masks[start + run.start..start + run.end].fill(0.);
                }
            }
        }
        let shape = (ids.len(), 1, ids[0].len(), keys);
        let mask = Tensor::from_vec(masks, shape, &Device::Cpu)?.to_dtype(dtype)?;
        let mask = DeviceMappedMask::new(AttentionMask::Custom(mask), self.text.stack_mapper())?;
        Ok(Some(LayerMasks::new(
            Some(mask),
            None,
            Some(FlashParams::empty(false)),
        )))
    }
}

fn prompt_experts(positions: Option<&Tensor>) -> Result<Option<TokenExperts>> {
    let Some(positions) = positions else {
        return Ok(None);
    };
    let vision = positions
        .get(positions.dim(0)? - 1)?
        .flatten_all()?
        .to_vec1::<u32>()?;
    let vision = vision.iter().map(|&of| of != 0).collect::<Vec<_>>();
    TokenExperts::new(&vision, positions.device())
}

/// The ranges of `ids` that hold nothing but `token`.
pub fn token_runs(ids: &[u32], token: u32) -> Vec<std::ops::Range<usize>> {
    let mut start = 0;
    ids.chunk_by(|a, b| (*a == token) == (*b == token))
        .filter_map(|run| {
            let range = start..start + run.len();
            start = range.end;
            (run[0] == token).then_some(range)
        })
        .collect()
}

/// The features of `images`, one after another, from `cache` where it has them.
pub fn encode_images(
    tower: &dyn ImageTower,
    images: &[PromptImage],
    cache: &Mutex<EncoderCacheManager>,
) -> Result<Tensor> {
    let hashes = images.iter().map(|image| image.hash).collect::<Vec<_>>();
    let mut lookup = EncoderCacheBatchLookup::lookup(CacheModality::Image, &hashes, cache);
    for miss in 0..lookup.miss_groups().len() {
        let image = &images[lookup.miss_groups()[miss][0]];
        let features = vec![tower.encode(image)?];
        cache.lock().expect("encoder cache poisoned").insert(
            CacheModality::Image,
            image.hash,
            features.clone(),
        );
        lookup.resolve_miss(miss, features);
    }
    let features = lookup.into_outputs()?.concat();
    Tensor::cat(&features, 0)
}

impl<A: LayerAttention, F: LayerFfn> IsqModel for ImageTextModel<A, F> {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.extend(self.tower.residual_tensors());
        let mut tensors = uvb.to_safetensors();
        let text = UnVarBuilder::new().pp(self.names.text);
        tensors.extend(self.text.residual_tensors_m(text));
        tensors
    }
}

impl<A: LayerAttention, F: LayerFfn> AnyMoeBaseModelMixin for ImageTextModel<A, F> {}
crate::delegate_speculative_target!(
    @generic [A: LayerAttention, F: LayerFfn] ImageTextModel<A, F>, text: CausalLm<A, F>
);
impl<A: LayerAttention, F: LayerFfn> BlockDiffusionMixin for ImageTextModel<A, F> {}

impl<A: LayerAttention, F: LayerFfn> MultimodalModel for ImageTextModel<A, F> {
    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let ImagePromptArgs { images, positions } = *model_specific_args
            .downcast()
            .expect("an image model's arguments are `ImagePromptArgs`");
        let mut embeds = self.text.embed(input_ids)?;
        let image_token = images.first().map(|image| image.token);
        if let Some(image_token) = image_token {
            let features = encode_images(&*self.tower, &images, &self.encoder_cache)?;
            embeds =
                place_token_features(&embeds, input_ids, image_token, &features, self.names.model)?;
        }
        if self.position_planes > 0 {
            let prompt = positions
                .map(|positions| positions.for_input(input_ids))
                .transpose()?;
            if self.token_experts {
                ctx.set_token_experts(prompt_experts(prompt.as_ref())?);
            }
            let planes = match prompt {
                Some(prompt) => prompt,
                None => self.planes(input_ids, ctx)?,
            };
            let tables = self
                .text
                .mrope_tables_with(|attention| attention.rope_tables(&planes, embeds.dtype()))?;
            ctx.set_rope_tables(tables.0, tables.1);
        }
        match self.image_masks(input_ids, image_token, embeds.dtype(), ctx)? {
            Some(masks) => self.text.forward_with_masks(embeds, &masks, ctx),
            None => self.text.forward_embeds(input_ids, embeds, ctx),
        }
    }

    fn supports_packed_prefill(&self) -> bool {
        self.text.supports_packed_prefill()
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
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

    fn model_config(
        &self,
    ) -> std::sync::Arc<dyn crate::paged_attention::ModelConfigLike + Send + Sync> {
        self.text.model_config()
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(ImagePromptArgs::default())
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    use super::*;
    use crate::media_inputs::image_prompt::ImageGrid;

    struct CountingTower(Arc<AtomicUsize>);

    impl ImageTower for CountingTower {
        fn encode(&self, image: &PromptImage) -> Result<Tensor> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(image.pixels.clone())
        }

        fn residual_tensors(&self) -> Vec<(String, Tensor)> {
            Vec::new()
        }
    }

    #[test]
    fn an_image_seen_before_is_not_encoded_again() -> Result<()> {
        let encoded = Arc::new(AtomicUsize::new(0));
        let tower = CountingTower(encoded.clone());
        let image = |hash: u8| -> Result<PromptImage> {
            Ok(PromptImage {
                pixels: Tensor::full(f32::from(hash), (1, 2), &Device::Cpu)?,
                grid: ImageGrid {
                    whole: (1, 1),
                    slices: None,
                },
                hash: u64::from(hash),
                token: 0,
            })
        };
        let cache = Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_IMAGES));
        encode_images(&tower, &[image(1)?, image(2)?], &cache)?;
        let again = encode_images(&tower, &[image(2)?, image(3)?, image(1)?], &cache)?;

        assert_eq!(encoded.load(Ordering::Relaxed), 3);
        assert_eq!(
            again.to_vec2::<f32>()?,
            [[2f32, 2.], [3., 3.], [1., 1.]].map(Vec::from)
        );
        Ok(())
    }
}
