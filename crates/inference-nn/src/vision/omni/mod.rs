//! Towers for sight and sound in front of a text decoder, which reads images, videos and clips in one prompt.

pub mod inputs;

use std::{any::Any, sync::Mutex};

use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::AttentionMask,
    decoder::{AttentionBlock, CausalLm, Ffn, LayerAttention, LayerFfn, LayerMasks},
    device_map::DeviceMappedMask,
    kv_cache::EitherCache,
    layers::{CausalMasker, masker::CausalMaskConfig},
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalModel},
    paged_attention::{
        ModelConfigMetadata,
        encoder_cache::{CacheModality, EncoderCacheBatchLookup, EncoderCacheManager},
    },
    utils::unvarbuilder::UnVarBuilder,
    vision::mrope::{
        PromptPlanes, text_decode_mrope_position_ids_from_context, text_mrope_position_ids,
    },
};
use inputs::OmniTokens;

const ENCODER_CACHE_ITEMS: usize = 32;

/// An image's or a video's patches, with its `(t, h, w)` grid of them.
#[derive(Clone)]
pub struct OmniVisual {
    pub patches: Tensor,
    pub grid: [u32; 3],
    pub hash: u64,
}

/// A clip's `(n_mels, frames)` log-mel, the first `valid_frames` of it sound, and the tokens it encodes to.
#[derive(Clone)]
pub struct OmniClip {
    pub mel: Tensor,
    pub valid_frames: usize,
    pub tokens: usize,
    pub hash: u64,
}

/// The media a step's tokens stand for, each kind in prompt order, and those tokens' positions.
#[derive(Default)]
pub struct OmniArgs {
    pub images: Vec<OmniVisual>,
    pub videos: Vec<OmniVisual>,
    pub audio: Vec<OmniClip>,
    pub positions: Option<PromptPlanes>,
}

/// A model's encoders.
pub trait OmniTowers: Send + Sync {
    /// The features of `patches` on a `(1, 3)` grid, then what each of the first decoder layers adds to them.
    fn see(&self, patches: &Tensor, grid: &Tensor) -> Result<Vec<Tensor>>;
    fn hear(&self, clip: &OmniClip, device: &Device) -> Result<Tensor>;
    fn residual_tensors(&self) -> Vec<(String, Tensor)>;
}

/// What a model says of itself beside its towers and decoder.
#[derive(Clone, Copy)]
pub struct OmniNames {
    pub model: &'static str,
    /// The text stack's prefix in the checkpoint.
    pub text: &'static str,
}

// a decoder's rotary tables at `(3, batch, tokens)` positions
type PlaneTables<A, F> = fn(&CausalLm<A, F>, &Tensor, DType) -> Result<(Tensor, Tensor)>;

pub struct OmniModel<A = AttentionBlock, F = Ffn> {
    names: OmniNames,
    tokens: OmniTokens,
    text: CausalLm<A, F>,
    towers: Box<dyn OmniTowers>,
    encoder_cache: Mutex<EncoderCacheManager>,
    // None where the decoder counts
    plane_tables: Option<PlaneTables<A, F>>,
}

impl<F: LayerFfn> OmniModel<AttentionBlock, F> {
    /// A model that places its media on three planes of positions.
    pub fn new(
        names: OmniNames,
        tokens: OmniTokens,
        text: CausalLm<AttentionBlock, F>,
        towers: Box<dyn OmniTowers>,
    ) -> Self {
        Self {
            plane_tables: Some(CausalLm::<AttentionBlock, F>::mrope_tables),
            ..Self::counted(names, tokens, text, towers)
        }
    }
}

impl<A: LayerAttention, F: LayerFfn> OmniModel<A, F> {
    /// A model whose decoder counts every token of a prompt.
    pub fn counted(
        names: OmniNames,
        tokens: OmniTokens,
        text: CausalLm<A, F>,
        towers: Box<dyn OmniTowers>,
    ) -> Self {
        Self {
            names,
            tokens,
            text,
            towers,
            encoder_cache: Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ITEMS)),
            plane_tables: None,
        }
    }

    // each item's outputs, from the cache where it has them, joined over the items
    fn encode<T>(
        &self,
        modality: CacheModality,
        items: &[T],
        hash: impl Fn(&T) -> u64,
        encode: impl Fn(&T) -> Result<Vec<Tensor>>,
    ) -> Result<Vec<Tensor>> {
        let hashes = items.iter().map(hash).collect::<Vec<_>>();
        let mut lookup = EncoderCacheBatchLookup::lookup(modality, &hashes, &self.encoder_cache);
        for miss in 0..lookup.miss_groups().len() {
            let item = lookup.miss_groups()[miss][0];
            let outputs = encode(&items[item])?;
            self.encoder_cache
                .lock()
                .expect("encoder cache poisoned")
                .insert(modality, hashes[item], outputs.clone());
            lookup.resolve_miss(miss, outputs);
        }
        let outputs = lookup.into_outputs()?;
        (0..outputs.first().map_or(0, Vec::len))
            .map(|output| {
                let output = outputs.iter().map(|item| &item[output]);
                Tensor::cat(&output.collect::<Vec<_>>(), 0)
            })
            .collect()
    }

    fn positions(
        &self,
        input_ids: &Tensor,
        prompt: Option<PromptPlanes>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        if let Some(prompt) = prompt {
            return prompt.for_input(input_ids);
        }
        if let Some(positions) = text_decode_mrope_position_ids_from_context(input_ids, ctx)? {
            return Ok(positions);
        }
        text_mrope_position_ids(input_ids, ctx)
    }
}

impl<A: LayerAttention, F: LayerFfn> MultimodalModel for OmniModel<A, F> {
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
        let OmniArgs {
            images,
            videos,
            audio,
            positions,
        } = *model_specific_args
            .downcast()
            .expect("an omni model's arguments are `OmniArgs`");
        let mut embeds = self.text.embed(input_ids)?;
        let device = embeds.device().clone();
        let mut added: Vec<Tensor> = Vec::new();
        for (modality, visuals, token) in [
            (CacheModality::Image, images, self.tokens.image),
            (CacheModality::Video, videos, self.tokens.video),
        ] {
            let outputs = self.encode(
                modality,
                &visuals,
                |visual| visual.hash,
                |visual| {
                    let grid = Tensor::new(&[visual.grid], &device)?;
                    self.towers.see(&visual.patches.to_device(&device)?, &grid)
                },
            )?;
            for (i, output) in outputs.iter().enumerate() {
                let place = |onto: &Tensor| {
                    place_token_features(onto, input_ids, token, output, self.names.model)
                };
                match i.checked_sub(1) {
                    None => embeds = place(&embeds)?,
                    Some(layer) => match added.get_mut(layer) {
                        Some(added) => *added = place(added)?,
                        None => added.push(place(&embeds.zeros_like()?)?),
                    },
                }
            }
        }
        let heard = self.encode(
            CacheModality::Audio,
            &audio,
            |clip| clip.hash,
            |clip| Ok(vec![self.towers.hear(clip, &device)?]),
        )?;
        if let Some(heard) = heard.first() {
            embeds = place_token_features(
                &embeds,
                input_ids,
                self.tokens.audio,
                heard,
                self.names.model,
            )?;
        }

        if let Some(tables) = self.plane_tables {
            let positions = self.positions(input_ids, positions, ctx)?;
            let (cos, sin) = tables(&self.text, &positions.to_dtype(DType::I64)?, embeds.dtype())?;
            ctx.set_rope_tables(cos, sin);
        }
        if added.is_empty() {
            return self.text.forward_embeds(input_ids, embeds, ctx);
        }
        let mask = if ctx.is_first_prompt_chunk() {
            CausalMasker.make_causal_mask(
                input_ids,
                &ctx.mask_cache(&self.text.cache().normal().0),
                embeds.dtype(),
                &CausalMaskConfig::default(),
            )?
        } else {
            AttentionMask::None
        };
        let mask = DeviceMappedMask::new(mask, self.text.stack_mapper())?;
        let masks = LayerMasks::new(Some(mask), None, None);
        self.text
            .forward_hooked(embeds, &masks, ctx, &|layer, xs| match added.get(layer) {
                Some(added) => &xs + added.to_device(xs.device())?.to_dtype(xs.dtype())?,
                None => Ok(xs),
            })
    }

    fn joint_decision(
        &self,
        hidden: &Tensor,
        layout: &crate::decision::JointLayout,
    ) -> Result<Vec<f32>> {
        self.text.joint_decision(hidden, layout)
    }

    fn supports_packed_prefill(&self) -> bool {
        self.text.supports_packed_prefill()
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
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

    fn model_config(
        &self,
    ) -> std::sync::Arc<dyn crate::paged_attention::ModelConfigLike + Send + Sync> {
        NormalModel::model_config(&self.text)
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(OmniArgs::default())
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
}

impl<A: LayerAttention, F: LayerFfn> IsqModel for OmniModel<A, F> {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let text = UnVarBuilder::new().pp(self.names.text);
        let mut tensors = self.text.residual_tensors_m(text);
        tensors.extend(self.towers.residual_tensors());
        tensors
    }
}

impl<A: LayerAttention, F: LayerFfn> AnyMoeBaseModelMixin for OmniModel<A, F> {}
crate::delegate_speculative_target!(
    @generic [A: LayerAttention, F: LayerFfn] OmniModel<A, F>, text: CausalLm<A, F>
);
impl<A: LayerAttention, F: LayerFfn> crate::model::BlockDiffusionMixin for OmniModel<A, F> {}
