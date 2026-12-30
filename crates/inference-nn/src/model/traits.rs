use std::{
    any::Any,
    sync::{Arc, Mutex, atomic::AtomicUsize},
};

use indicatif::MultiProgress;
use inference_tensor::{Device, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::FlashParams,
    device_map::DeviceMapper,
    kv_cache::EitherCache,
    matformer::MatformerSliceConfig,
    model::ModelForwardContext,
    paged_attention::{ModelConfigLike, ModelConfigMetadata, encoder_cache::EncoderCacheManager},
    speculative::SpeculativeTargetMixin,
};

/// A decoder a converter runs a layer at a time (writing EXL3 for a model larger than the device): each layer built
/// alone, on a device of the caller's choosing, from the checkpoint.
pub trait LayerStream: Sync {
    fn num_layers(&self) -> usize;
    /// The token embeddings of `ids` `(1, tokens)`, on the model's own device.
    fn embed(&self, ids: &Tensor) -> inference_tensor::Result<Tensor>;
    /// Layer `layer` built on `device`, its linears tracked as the load tracks them.
    fn build_layer(
        &self,
        layer: usize,
        device: &Device,
    ) -> inference_tensor::Result<Box<dyn StreamedLayer>>;
    /// Layer `layer` built on `device` from `weights`, a root over another checkpoint of the same model (a
    /// quantization of it), in place of the model's own.
    fn build_layer_from(
        &self,
        _layer: usize,
        _device: &Device,
        _weights: &inference_quant::ShardedVarBuilder,
    ) -> inference_tensor::Result<Box<dyn StreamedLayer>> {
        inference_tensor::bail!("this stack does not rebuild its layers from other weights")
    }
    /// As [`Self::embed`] over each of `ids`, from `weights` (as [`Self::build_layer_from`]) in place of the model's
    /// own embedding.
    fn embed_from(
        &self,
        _ids: &[Tensor],
        _weights: &inference_quant::ShardedVarBuilder,
    ) -> inference_tensor::Result<Vec<Tensor>> {
        inference_tensor::bail!("this stack does not build its embedding from other weights")
    }
    /// The output head built on `device` from `weights`, in place of the model's own.
    fn head_from(
        &self,
        _device: &Device,
        _weights: &inference_quant::ShardedVarBuilder,
    ) -> inference_tensor::Result<Arc<dyn inference_quant::QuantMethod>> {
        inference_tensor::bail!("this stack does not build its head from other weights")
    }
    /// The checkpoint layers (`layers.N`, `blk.N`) layer `layer` reads its weights from, for the read-ahead.
    fn checkpoint_layers(&self, layer: usize) -> Vec<usize> {
        vec![layer]
    }
    /// The final norm of hidden states `(1, tokens, hidden)`.
    fn final_norm(&self, xs: &Tensor) -> inference_tensor::Result<Tensor>;
    /// The output head.
    fn head(&self) -> Arc<dyn inference_quant::QuantMethod>;
    /// The model's logits from the head's, where it scales or bounds them.
    fn finish_logits(&self, logits: Tensor) -> inference_tensor::Result<Tensor> {
        Ok(logits)
    }
}

/// One layer a [`LayerStream`] built.
pub trait StreamedLayer: Send {
    /// The layer over one sequence `(1, tokens, hidden)` on its device, alone (causal, no cache).
    fn forward(&self, xs: &Tensor) -> inference_tensor::Result<Tensor>;
    /// As [`Self::forward`] for a layer that also reads the token ids, `tokens[i]` those of row `i` of `xs`.
    fn forward_tokens(&self, xs: &Tensor, _tokens: &[&[u32]]) -> inference_tensor::Result<Tensor> {
        self.forward(xs)
    }
    /// Its linears, captured unquantized under their checkpoint keys.
    fn modules(&self) -> &[inference_quant::TrackedModule];
}

pub trait IsqModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)>;

    fn residual_tensors_moe_experts_only(&self) -> Option<Vec<(String, Tensor)>> {
        None
    }
}

pub trait NormalModel: IsqModel + AnyMoeBaseModelMixin + SpeculativeTargetMixin {
    fn forward(
        &self,
        input_ids: &Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> inference_tensor::Result<Tensor>;
    fn device(&self) -> &Device;
    fn cache(&self) -> &EitherCache;
    /// The model as layers a converter can build one at a time, where it supports that.
    fn layer_stream(&self) -> Option<&dyn LayerStream> {
        None
    }
    /// The model as the backbone of one that speaks, where it can be.
    fn backbone(&self) -> Option<&dyn super::Backbone> {
        None
    }
    fn max_seq_len(&self) -> usize;
    fn config(&self) -> &ModelConfigMetadata;
    /// Steers the model by `set` from its next forward (an empty set stops); whether its CUDA graphs need capturing
    /// again, which only attaching a set where none was, or removing one, does.
    fn set_control_vectors(
        &self,
        _set: crate::control_vectors::ControlVectorSet,
    ) -> inference_tensor::Result<bool> {
        inference_tensor::bail!("this model takes no control vectors")
    }
    /// The control vectors the model is steered by, empty when none are.
    fn control_vectors(&self) -> crate::control_vectors::ControlVectorSet {
        Default::default()
    }
    /// Records each layer's output over the next forwards, unsteered, for deriving control vectors; false for a model
    /// that takes none.
    fn begin_layer_capture(&self) -> bool {
        false
    }
    /// The outputs recorded since [`NormalModel::begin_layer_capture`], a layer's visits pooled as rows.
    fn take_layer_capture(&self) -> inference_tensor::Result<Option<Vec<Tensor>>> {
        Ok(None)
    }
    /// How many tokens before each chunk the forward reads from `ModelForwardContext::token_window`; `None` when it
    /// reads no window.
    fn token_window(&self) -> Option<usize> {
        None
    }
    /// Whether the forward reads `ModelForwardContext::sequence_rows`.
    fn reads_sequence_rows(&self) -> bool {
        false
    }
    /// The token an encoder-decoder model's decoder starts from, which the engine appends to every prompt: the prompt
    /// before it is the encoder's, and what the sequence generates follows it.
    fn decoder_start_token(&self) -> Option<u32> {
        None
    }
    /// Whether Vulkan replays this model's decode steps from a capture by default (the model was measured, and checked
    /// with `scripts/vulkan_replay_check.py`); `INFERENCE_VULKAN_REPLAY` overrides it either way.
    fn replays_vulkan_decode(&self) -> bool {
        false
    }
    /// Host work a captured decode step leaves to its replays, before one is submitted (offloaded experts' admissions).
    fn before_vulkan_replay(&self) -> inference_tensor::Result<()> {
        Ok(())
    }
    /// Host work after capture `capture` is submitted (offloaded experts copying its routes out).
    fn after_vulkan_replay(&self, _capture: u64) -> inference_tensor::Result<()> {
        Ok(())
    }
    /// Readies what a one-token decode step reads from `window` on the device, so a captured step replays it (until
    /// [`NormalModel::unstage_decode_window`]); false for a model that cannot.
    fn stage_decode_window(
        &self,
        _window: &crate::model::TokenWindow,
    ) -> inference_tensor::Result<bool> {
        Ok(false)
    }
    fn unstage_decode_window(&self) {}
    /// As [`NormalModel::stage_decode_window`] for `window` (none: the window the last call left) advanced by `tokens`,
    /// which the device holds once the work recorded so far runs: the step waits on the device for the host to gather
    /// them, so it can be submitted before they exist. False for a model that cannot.
    fn stage_decode_window_after(
        &self,
        _window: Option<&crate::model::TokenWindow>,
        _tokens: &Tensor,
    ) -> inference_tensor::Result<bool> {
        Ok(false)
    }
    /// True only when the full forward handles packed prompts and never treats physical rows as logical requests.
    fn supports_packed_prefill(&self) -> bool {
        false
    }
    /// The forward takes `HybridCache::set_recurrent_captures`: recurrent states partway through a prompt chunk, so
    /// a chunk need not end where a prefix checkpoint goes.
    fn captures_recurrent_state_mid_chunk(&self) -> bool {
        false
    }
    /// The prompt is read bidirectionally, so it runs in one pass and no cached prefix stands for part of it.
    fn bidirectional_prompt(&self) -> bool {
        false
    }
    /// When true, `forward` returns committed block token ids as a u32 tensor
    /// `[bs, block_len]` rather than logits.
    fn is_block_diffusion(&self) -> bool {
        false
    }
    /// See [`BlockDiffusionMixin::denoiser_sampling`].
    fn denoiser_sampling(&self) -> Option<DenoiserSampling> {
        None
    }
    /// Hand the model the checkpoint's raw `generation_config.json` (the source of truth
    /// for denoising parameters). No-op for other models.
    fn configure_block_diffusion(&self, _generation_config_json: &str) {}
    /// Time the last forward spent in the denoising loop (vs encoding); lets the engine
    /// book that share as completion time rather than prompt time.
    fn take_block_denoise_time(&self) -> Option<std::time::Duration> {
        None
    }
    /// A joint decision head's option scores over a prompt's normed hidden states (clef).
    fn joint_decision(
        &self,
        _hidden: &Tensor,
        _layout: &crate::decision::JointLayout,
    ) -> inference_tensor::Result<Vec<f32>> {
        inference_tensor::bail!("this model has no joint decision head")
    }
    fn supports_decode_graphs(&self) -> bool {
        false
    }
    /// The most query tokens a captured decode step may hold (its batch bucket times its width); `None` for no limit.
    #[cfg(feature = "cuda")]
    fn cuda_decode_graph_max_tokens(&self) -> Option<usize> {
        None
    }
    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        Arc::new(self.config().clone())
    }
}

/// Metadata for loading a model with ISQ or device mapping.
pub struct NormalLoadingMetadata {
    // Device mapping metadata which can be used to construct a concrete device mapper
    pub mapper: Box<dyn DeviceMapper + Send + Sync>,
    // Flag to check if loading in ISQ
    pub loading_isq: bool,
    // Device mapping target device (the one that is not the cpu)
    pub real_device: Device,
    // MultiProgress support for parallelized loading
    pub multi_progress: Arc<MultiProgress>,
    // Optional Matryoshka Transformer slicing configuration
    pub matformer_slicing_config: Option<MatformerSliceConfig>,
    pub rope_pairing: Option<RopePairing>,
    // the paged cache the model's KV goes into, when it attends through one
    pub paged_kv: Option<crate::paged_attention::PagedKvLayout>,
}

impl NormalLoadingMetadata {
    /// Everything on `device`, unquantized: a model a pipeline builds itself (a speech decoder's stack).
    pub fn single_device(device: &Device) -> Self {
        Self {
            paged_kv: None,
            mapper: Box::new(crate::device_map::DummyDeviceMapper {
                nm_device: device.clone(),
            }),
            loading_isq: false,
            real_device: device.clone(),
            multi_progress: Arc::new(MultiProgress::new()),
            matformer_slicing_config: None,
            rope_pairing: None,
        }
    }
}

pub trait MultimodalModel:
    IsqModel + AnyMoeBaseModelMixin + SpeculativeTargetMixin + BlockDiffusionMixin
{
    // pixel_values and pixel_attention_mask only specified for prompt seqs
    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>, // pixel attention mask, or image sizes, or anything else
        ctx: &mut ModelForwardContext<'_>,
    ) -> inference_tensor::Result<Tensor>;
    /// The text model as layers a converter can build one at a time, over text alone, where it supports that.
    fn layer_stream(&self) -> Option<&dyn LayerStream> {
        None
    }
    /// As [`NormalModel::set_control_vectors`], for a model whose text stack takes them.
    fn set_control_vectors(
        &self,
        _set: crate::control_vectors::ControlVectorSet,
    ) -> inference_tensor::Result<bool> {
        inference_tensor::bail!("control vectors steer text models; this one is multimodal")
    }
    fn control_vectors(&self) -> crate::control_vectors::ControlVectorSet {
        Default::default()
    }
    fn begin_layer_capture(&self) -> bool {
        false
    }
    fn take_layer_capture(&self) -> inference_tensor::Result<Option<Vec<Tensor>>> {
        Ok(None)
    }
    fn supports_decode_graphs(&self) -> bool {
        false
    }
    fn supports_decode_graphs_for_args(&self, _model_specific_args: &dyn Any) -> bool {
        self.supports_decode_graphs()
    }
    /// The most query tokens a captured decode step may hold (its batch bucket times its width); `None` for no limit.
    #[cfg(feature = "cuda")]
    fn cuda_decode_graph_max_tokens(&self) -> Option<usize> {
        None
    }
    fn requires_uniform_completion_batch(&self) -> bool {
        self.is_block_diffusion()
    }
    fn supports_packed_prefill(&self) -> bool {
        false
    }
    /// The forward takes `HybridCache::set_recurrent_captures`: recurrent states partway through a prompt chunk, so
    /// a chunk need not end where a prefix checkpoint goes.
    fn captures_recurrent_state_mid_chunk(&self) -> bool {
        false
    }
    /// The prompt is read bidirectionally, so it runs in one pass and no cached prefix stands for part of it.
    fn bidirectional_prompt(&self) -> bool {
        false
    }
    fn supports_mixed_media_batches(&self) -> bool {
        false
    }
    /// Its sliding windows spare each sequence's prompt: decode sees the whole prompt and the window's newest keys.
    fn window_keeps_prompt(&self) -> bool {
        false
    }
    /// Runs before a request's prompt is expanded, for media whose token count depends on what the tower makes of it
    /// (a video whose redundant tokens are pruned): the result goes in the sequence's `encoded_media`.
    fn encode_prompt_media(
        &self,
        _seq: &mut dyn crate::media_inputs::processor::MediaSequence,
    ) -> inference_tensor::Result<()> {
        Ok(())
    }
    /// The model as one that hears a clip while it is recorded; `None` where the audio encoder needs the whole clip.
    fn causal_audio(&self) -> Option<&dyn super::CausalAudio> {
        None
    }
    /// Whether `start_audio_reply` starts one.
    fn speaks_replies(&self) -> bool {
        false
    }
    /// What a model whose architecture speaks has to load for it, where these weights do not.
    fn speech_needs(&self) -> Option<&'static str> {
        None
    }
    /// The state of a reply spoken beside its text, which the model fills as it decodes the sequence that carries it;
    /// `None` where it only writes.
    fn start_audio_reply(
        &self,
        _options: &crate::media_inputs::audio_reply::AudioReplyOptions,
        _tokenizer: &tokenizers::Tokenizer,
    ) -> inference_tensor::Result<Option<crate::media_inputs::audio_reply::AudioReplyHandle>> {
        Ok(None)
    }
    /// As `NormalModel::joint_decision`, for a text model under a vision tower.
    fn joint_decision(
        &self,
        _hidden: &Tensor,
        _layout: &crate::decision::JointLayout,
    ) -> inference_tensor::Result<Vec<f32>> {
        inference_tensor::bail!("this model has no joint decision head")
    }
    /// `transcript`'s words timed on `audio` by the model's alignment head; `None` without one.
    fn word_timestamps(
        &self,
        _audio: &inference_audio::AudioInput,
        _transcript: &str,
        _language: Option<&str>,
    ) -> anyhow::Result<Option<Vec<crate::loaders::AlignedWord>>> {
        Ok(None)
    }
    /// As `NormalModel::token_window`.
    fn token_window(&self) -> Option<usize> {
        None
    }
    /// As `NormalModel::replays_vulkan_decode`.
    fn replays_vulkan_decode(&self) -> bool {
        false
    }
    /// As `NormalModel::before_vulkan_replay`.
    fn before_vulkan_replay(&self) -> inference_tensor::Result<()> {
        Ok(())
    }
    /// As `NormalModel::after_vulkan_replay`.
    fn after_vulkan_replay(&self, _capture: u64) -> inference_tensor::Result<()> {
        Ok(())
    }
    /// As `NormalModel::stage_decode_window`.
    fn stage_decode_window(
        &self,
        _window: &crate::model::TokenWindow,
    ) -> inference_tensor::Result<bool> {
        Ok(false)
    }
    fn unstage_decode_window(&self) {}
    /// As `NormalModel::stage_decode_window_after`.
    fn stage_decode_window_after(
        &self,
        _window: Option<&crate::model::TokenWindow>,
        _tokens: &Tensor,
    ) -> inference_tensor::Result<bool> {
        Ok(false)
    }
    fn device(&self) -> &Device;
    fn cache(&self) -> &EitherCache;
    fn max_seq_len(&self) -> usize;
    fn config(&self) -> &ModelConfigMetadata;
    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        Arc::new(self.config().clone())
    }
    /// For a prompt without images. Requires batch size of 1!
    fn default_model_specific_args(&self, input_ids: &Tensor) -> Box<dyn Any>;
    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        None
    }
    fn configure_encoder_cache_memory_bytes(&self, max_bytes: usize) -> bool {
        let Some(cache) = self.encoder_cache() else {
            return false;
        };
        cache
            .lock()
            .expect("encoder cache poisoned")
            .set_max_logical_bytes(max_bytes);
        true
    }
    fn encoder_cache_counters(&self) -> Option<(Arc<AtomicUsize>, Arc<AtomicUsize>)> {
        self.encoder_cache()
            .map(|cache| cache.lock().expect("encoder cache poisoned").counters())
    }
    fn reset_model_specific_state(&self) {}
    fn reset_model_specific_state_for_sequences(&self, _sequence_ids: &[usize]) {
        self.reset_model_specific_state();
    }
}

pub trait EmbeddingModel: IsqModel + AnyMoeBaseModelMixin {
    fn forward(
        &self,
        input_ids: &Tensor,
        extras: &crate::embedding::EmbeddingExtras,
        flash_params: &FlashParams,
    ) -> inference_tensor::Result<Tensor>;
    fn device(&self) -> &Device;
}

pub trait DiffusionModel {
    /// This returns a tensor of shape (bs, c, h, w), with values in [0, 255].
    fn forward(
        &mut self,
        prompts: Vec<String>,
        params: DiffusionGenerationParams,
    ) -> inference_tensor::Result<Tensor>;
    fn device(&self) -> &Device;
    fn max_seq_len(&self) -> usize;
    /// Why this model refuses `params`, checked before the request is queued.
    fn validate(&self, _params: &DiffusionGenerationParams) -> std::result::Result<(), String> {
        Ok(())
    }
}

/// The most reference images one request may carry, which the API checks before fetching any.
pub const MAX_REFERENCE_IMAGES: usize = 16;

/// The images an edit or subject-reference request conditions on, shared by each of its choices.
#[derive(Clone, Default)]
pub struct ReferenceImages(pub std::sync::Arc<Vec<image::DynamicImage>>);

// the choices of one request share the images, which batching compares for every queued request
impl PartialEq for ReferenceImages {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}

impl std::fmt::Debug for ReferenceImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} reference images", self.0.len())
    }
}

impl ReferenceImages {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, inference_json::FromJson)]
pub struct DiffusionGenerationParams {
    pub height: usize,
    pub width: usize,
    #[serde(skip)]
    pub references: ReferenceImages,
    /// The output takes the only reference image's own size, in place of `width` and `height`.
    #[serde(default)]
    pub match_reference: bool,
    /// Denoising steps, when not the model's own.
    pub steps: Option<usize>,
    /// Classifier-free guidance scale, when not the model's own.
    pub guidance_scale: Option<f64>,
    /// Seeds the noise, for a reproducible image.
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopePairing {
    Adjacent,
    HalfSplit,
}

/// Fills a row of a block-diffusion model's tokens past the end of its block.
pub const BLOCK_PADDING: u32 = u32::MAX;

/// The sampling options of a request that a denoising model applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenoiserSampling {
    /// None of them: the checkpoint's schedule alone decides how tokens are drawn
    Schedule,
    /// Those that draw one token by itself: temperature, top-k, top-p, min-p and the seed
    EachToken,
}

/// Mixin for block-diffusion models. Defaults describe an ordinary autoregressive model;
/// diffusion models override all three.
pub trait BlockDiffusionMixin {
    /// When true, `forward` returns committed block token ids as a u32 tensor
    /// [bs, block_len] rather than logits, a shorter block padded with [`BLOCK_PADDING`].
    fn is_block_diffusion(&self) -> bool {
        false
    }

    /// Which of a request's sampling options the denoising applies; `None` for a model that samples token by token.
    fn denoiser_sampling(&self) -> Option<DenoiserSampling> {
        None
    }

    /// Hand the model the checkpoint's raw `generation_config.json` (the source of truth
    /// for denoising parameters). No-op for other models.
    fn configure_block_diffusion(&self, _generation_config_json: &str) {}

    /// Time the last forward spent in the denoising loop (vs encoding); lets the engine
    /// book that share as completion time rather than prompt time.
    fn take_block_denoise_time(&self) -> Option<std::time::Duration> {
        None
    }
}

impl Default for DiffusionGenerationParams {
    /// Image dimensions will be 720x1280.
    fn default() -> Self {
        Self {
            height: 720,
            width: 1280,
            references: ReferenceImages::default(),
            match_reference: false,
            steps: None,
            guidance_scale: None,
            seed: None,
        }
    }
}

/// Receives a block-diffusion model's per-step progress for one sequence.
pub trait BlockDenoisingProgressSink: Send + Sync {
    fn emit(
        &self,
        step: usize,
        total_steps: usize,
        tokens: &[u32],
        finished: bool,
        final_block: bool,
    );
}

/// Routes one batch row's denoising progress to the engine while the model runs its loop.
#[derive(Clone)]
pub struct BlockDenoisingProgressEmitter {
    batch_index: usize,
    sink: Arc<dyn BlockDenoisingProgressSink>,
}

impl BlockDenoisingProgressEmitter {
    pub fn new(batch_index: usize, sink: Arc<dyn BlockDenoisingProgressSink>) -> Self {
        Self { batch_index, sink }
    }

    pub fn emit(
        &self,
        step: usize,
        total_steps: usize,
        tokens: &[u32],
        finished: bool,
        final_block: bool,
    ) {
        self.sink
            .emit(step, total_steps, tokens, finished, final_block);
    }

    pub fn batch_index(&self) -> usize {
        self.batch_index
    }
}
