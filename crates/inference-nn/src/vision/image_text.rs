//! An image tower in front of a text decoder: each image's features take the place of its placeholder tokens.

use std::{any::Any, sync::Mutex};

use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, FlashParams},
    decoder::{AttentionBlock, CausalLm, Ffn, LayerAttention, LayerFfn, LayerMasks, TextPlanes},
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
        self.text.set_text_planes(TextPlanes {
            count: planes,
            every_counts: self.count_every_plane,
        });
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
        let mask = open_token_runs(&causal, &ids, image_token, None)?;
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

/// `(rows, 1, queries, keys)`: the causal mask all of `rows` share, with each row's runs of `token` open to themselves,
/// as far as `window` reaches.
pub fn open_token_runs(
    causal: &Tensor,
    rows: &[Vec<u32>],
    token: u32,
    window: Option<usize>,
) -> Result<Tensor> {
    let (queries, keys) = causal.dims2()?;
    let past = keys - queries;
    let shared = causal
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let reach = window.map_or(queries, |window| window - 1);
    let mut masks = Vec::with_capacity(rows.len() * shared.len());
    for ids in rows {
        let row = masks.len();
        masks.extend_from_slice(&shared);
        for run in token_runs(ids, token) {
            for query in run.clone() {
                let first = run.start.max(query.saturating_sub(reach));
                let end = run.end.min(query + reach + 1);
                let start = row + query * keys + past;
                masks[start + first..start + end].fill(0.);
            }
        }
    }
    Tensor::from_vec(masks, (rows.len(), 1, queries, keys), &Device::Cpu)?.to_dtype(causal.dtype())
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

fn distinct_tokens(images: &[PromptImage]) -> Vec<u32> {
    let mut tokens = images.iter().map(|image| image.token).collect::<Vec<_>>();
    tokens.sort_unstable();
    tokens.dedup();
    tokens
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
    fn layer_stream(&self) -> Option<&dyn crate::model::LayerStream> {
        self.text.layer_stream()
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let ImagePromptArgs {
            images, positions, ..
        } = *model_specific_args
            .downcast()
            .expect("an image model's arguments are `ImagePromptArgs`");
        let mut embeds = self.text.embed(input_ids)?;
        let image_token = images.first().map(|image| image.token);
        if image_token.is_some() {
            // a video's frames have a token of their own
            for token in distinct_tokens(&images) {
                let own = images.iter().filter(|image| image.token == token);
                let own = own.cloned().collect::<Vec<_>>();
                let features = encode_images(&*self.tower, &own, &self.encoder_cache)?;
                embeds =
                    place_token_features(&embeds, input_ids, token, &features, self.names.model)?;
            }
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
            ctx.set_position_planes(planes.clone());
            if let Ok(tables) = self
                .text
                .mrope_tables_with(|attention| attention.rope_tables(&planes, embeds.dtype()))
            {
                ctx.set_rope_tables(tables.0, tables.1);
            }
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

    fn token_window(&self) -> Option<usize> {
        NormalModel::token_window(&self.text)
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

    // a dot for each key a query attends to, the first two keys cached before the ids
    fn drawn(window: Option<usize>) -> Result<Vec<Vec<String>>> {
        let causal = (0..4)
            .flat_map(|q| (0..6).map(move |k| if k <= q + 2 { 0. } else { f32::NEG_INFINITY }));
        let causal = Tensor::from_vec(causal.collect::<Vec<_>>(), (4, 6), &Device::Cpu)?;
        let ids = [vec![9, 9, 9, 1], vec![9, 1, 9, 9]];
        let mask = open_token_runs(&causal, &ids, 9, window)?;
        assert_eq!(mask.dims(), [2, 1, 4, 6]);
        let draw = |row: Vec<f32>| {
            row.iter()
                .map(|&k| if k == 0. { '.' } else { 'x' })
                .collect()
        };
        let rows = mask.squeeze(1)?.to_vec3::<f32>()?;
        Ok(rows
            .into_iter()
            .map(|row| row.into_iter().map(draw).collect())
            .collect())
    }

    #[test]
    fn each_rows_images_open_in_its_own_mask() -> Result<()> {
        let second = ["...xxx", "....xx", "......", "......"];
        assert_eq!(
            drawn(None)?,
            [[".....x", ".....x", ".....x", "......"], second]
        );
        assert_eq!(
            drawn(Some(2))?,
            [["....xx", ".....x", ".....x", "......"], second]
        );
        Ok(())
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
                frame: 0,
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
