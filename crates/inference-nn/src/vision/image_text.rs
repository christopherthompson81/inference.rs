//! An image tower in front of a text decoder: each image's features take the place of its placeholder tokens.

use std::{any::Any, sync::Mutex};

use inference_tensor::{Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    decoder::{AttentionBlock, CausalLm, Ffn, LayerAttention, LayerFfn},
    kv_cache::EitherCache,
    media_inputs::{
        image_prompt::{ImagePromptArgs, PromptImage},
        media::place_token_features,
    },
    model::{BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalModel},
    paged_attention::{
        ModelConfigMetadata,
        encoder_cache::{CacheModality, EncoderCacheBatchLookup, EncoderCacheManager},
    },
    speculative::SpeculativeTargetMixin,
    utils::unvarbuilder::UnVarBuilder,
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
    pub image_token: u32,
}

pub struct ImageTextModel<A = AttentionBlock, F = Ffn> {
    names: ImageTextNames,
    tower: Box<dyn ImageTower>,
    text: CausalLm<A, F>,
    encoder_cache: Mutex<EncoderCacheManager>,
}

impl<A: LayerAttention, F: LayerFfn> ImageTextModel<A, F> {
    pub fn new(names: ImageTextNames, tower: Box<dyn ImageTower>, text: CausalLm<A, F>) -> Self {
        Self {
            names,
            tower,
            text,
            encoder_cache: Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_IMAGES)),
        }
    }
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
impl<A: LayerAttention, F: LayerFfn> SpeculativeTargetMixin for ImageTextModel<A, F> {}
impl<A: LayerAttention, F: LayerFfn> BlockDiffusionMixin for ImageTextModel<A, F> {}

impl<A: LayerAttention, F: LayerFfn> MultimodalModel for ImageTextModel<A, F> {
    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let ImagePromptArgs { images } = *model_specific_args
            .downcast()
            .expect("an image model's arguments are `ImagePromptArgs`");
        let mut embeds = self.text.embed(input_ids)?;
        if !images.is_empty() {
            let features = encode_images(&*self.tower, &images, &self.encoder_cache)?;
            let names = &self.names;
            embeds = place_token_features(
                &embeds,
                input_ids,
                names.image_token,
                &features,
                names.model,
            )?;
        }
        self.text.forward_embeds(input_ids, embeds, ctx)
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
