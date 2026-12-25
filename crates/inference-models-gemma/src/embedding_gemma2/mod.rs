//! EmbeddingGemma 2 (`EmbeddingGemma2Model`): Gemma 4's layers run as a bidirectional encoder whose per-layer inputs
//! come from the embeddings alone, with Gemma 4's vision and audio towers.

pub mod config;
mod media;
mod processor;

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder};
use inference_tensor::{DType, Device, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    device_map::DeviceMapper,
    embedding::{EmbeddingExtras, media::PlacedMedia},
    layers::{Activation, Mlp, RmsNorm, RotaryEmbedding, embedding, masker::BidirectionalMasker},
    model::{EmbeddingModel, IsqModel, NormalLoadingMetadata, text_positions_tensor},
    paged_attention::AttentionImplementation,
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::{EmbeddingGemma2Config, EmbeddingGemma2TextConfig};
pub use media::EmbeddingGemma2Media;
pub use processor::EmbeddingGemma2Processor;

/// The context the model card states; config.json keeps Gemma 4's 262,144 positions.
pub const MAX_TOKENS: usize = 8192;

const LANGUAGE_MODEL: &str = "language_model";
const PLE: &str = "ple";
const PLE_NORM: &str = "per_layer_projection_norm";
const PLE_BLOCK: &str = "ple_block";
const LAYER_SCALAR: &str = "layer_scalar";
const LAYER_NORMS: [&str; 4] = [
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
];

/// Where a layer's weights go.
struct LayerLoad<'a> {
    cfg: &'a EmbeddingGemma2Config,
    index: usize,
    mapper: &'a dyn DeviceMapper,
    loading_isq: bool,
}

impl LayerLoad<'_> {
    fn linear(
        &self,
        in_dim: usize,
        out_dim: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        inference_quant::linear_no_bias(
            in_dim,
            out_dim,
            &self.cfg.quantization_config,
            self.mapper.set_device(self.index, vb, self.loading_isq),
        )
    }

    fn norm(&self, size: usize, vb: ShardedVarBuilder) -> Result<RmsNorm> {
        let vb = self.mapper.set_device(self.index, vb, false);
        RmsNorm::new(size, self.cfg.text_config.rms_norm_eps, vb)
    }
}

struct Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    v_norm: RmsNorm,
    rotary: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn new(load: &LayerLoad, rotary: Arc<RotaryEmbedding>, vb: ShardedVarBuilder) -> Result<Self> {
        let cfg = &load.cfg.text_config;
        let shape = cfg.layer_shape(load.index);
        let (hidden, head_dim) = (cfg.hidden_size, shape.head_dim);
        let heads_width = cfg.num_attention_heads * head_dim;
        let kv_width = shape.num_key_value_heads * head_dim;
        let norm_vb = load.mapper.set_device(load.index, vb.clone(), false);
        Ok(Self {
            q_proj: load.linear(hidden, heads_width, vb.pp("q_proj"))?,
            k_proj: load.linear(hidden, kv_width, vb.pp("k_proj"))?,
            v_proj: load.linear(hidden, kv_width, vb.pp("v_proj"))?,
            o_proj: load.linear(heads_width, hidden, vb.pp("o_proj"))?,
            q_norm: load.norm(head_dim, vb.pp("q_norm"))?,
            k_norm: load.norm(head_dim, vb.pp("k_norm"))?,
            v_norm: RmsNorm::new_gemma_3n(head_dim, cfg.rms_norm_eps, false, norm_vb)?,
            rotary,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: shape.num_key_value_heads,
            head_dim,
        })
    }

    fn forward(&self, xs: &Tensor, mask: &AttentionMask, positions: &Tensor) -> Result<Tensor> {
        let (batch, len, _) = xs.dims3()?;
        let heads = |proj: &Arc<dyn QuantMethod>, norm: &RmsNorm, count: usize| {
            norm.forward(
                &proj
                    .forward(xs)?
                    .reshape((batch, len, count, self.head_dim))?,
            )?
            .transpose(1, 2)?
            .contiguous()
        };
        let q = heads(&self.q_proj, &self.q_norm, self.num_heads)?;
        let k = heads(&self.k_proj, &self.k_norm, self.num_kv_heads)?;
        let v = heads(&self.v_proj, &self.v_norm, self.num_kv_heads)?;
        let (q, k) = self.rotary.forward(&q, &k, positions)?;
        let params = SdpaParams {
            n_kv_groups: self.num_heads / self.num_kv_heads,
            softcap: None,
            softmax_scale: 1.0,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let out = Sdpa
            .run_attention(&q, &k, &v, mask, Some(&FlashParams::empty(false)), &params)?
            .transpose(1, 2)?
            .reshape((batch, len, ()))?;
        self.o_proj.forward(&out)
    }
}

/// The residual block after the MLP, gated by the layer's own slice of the per-layer inputs.
struct PerLayerBlock {
    gate: Arc<dyn QuantMethod>,
    proj: Arc<dyn QuantMethod>,
    norm: RmsNorm,
    act: Activation,
}

impl PerLayerBlock {
    fn forward(&self, xs: &Tensor, layer_input: &Tensor) -> Result<Tensor> {
        let gated = (self.act.forward(&self.gate.forward(xs)?)? * layer_input)?;
        xs + self.norm.forward(&self.proj.forward(&gated)?)?
    }
}

struct Layer {
    attention: Attention,
    mlp: Mlp,
    /// In [`LAYER_NORMS`]' order.
    norms: [RmsNorm; 4],
    per_layer: PerLayerBlock,
    scalar: Tensor,
    sliding: bool,
}

impl Layer {
    fn new(load: &LayerLoad, rotary: Arc<RotaryEmbedding>, vb: ShardedVarBuilder) -> Result<Self> {
        let cfg = &load.cfg.text_config;
        let (hidden, per_layer) = (cfg.hidden_size, cfg.hidden_size_per_layer_input);
        let block = vb.pp(PLE_BLOCK);
        let [input, attended, before_mlp, after_mlp] =
            LAYER_NORMS.map(|name| load.norm(hidden, vb.pp(name)));
        Ok(Self {
            attention: Attention::new(load, rotary, vb.pp("self_attn"))?,
            mlp: Mlp::new(
                load.mapper
                    .set_device(load.index, vb.pp("mlp"), load.loading_isq),
                hidden,
                cfg.intermediate_size,
                &load.cfg.quantization_config,
                cfg.hidden_activation,
                &load.mapper.get_comm_for(load.index)?,
            )?,
            norms: [input?, attended?, before_mlp?, after_mlp?],
            per_layer: PerLayerBlock {
                gate: load.linear(hidden, per_layer, block.pp("per_layer_input_gate"))?,
                proj: load.linear(per_layer, hidden, block.pp("per_layer_projection"))?,
                norm: load.norm(hidden, block.pp("post_per_layer_input_norm"))?,
                act: cfg.hidden_activation,
            },
            scalar: load
                .mapper
                .set_device(load.index, vb, false)
                .get(1, LAYER_SCALAR)?,
            sliding: cfg.is_sliding(load.index),
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        layer_input: &Tensor,
        mask: &AttentionMask,
        positions: &Tensor,
    ) -> Result<Tensor> {
        let [input, attended, before_mlp, after_mlp] = &self.norms;
        let out = self
            .attention
            .forward(&input.forward(xs)?, mask, positions)?;
        let xs = (xs + attended.forward(&out)?)?;
        let out = self.mlp.forward(&before_mlp.forward(&xs)?)?;
        let xs = (xs + after_mlp.forward(&out)?)?;
        self.per_layer
            .forward(&xs, layer_input)?
            .broadcast_mul(&self.scalar)
    }
}

pub struct EmbeddingGemma2Model {
    embed_tokens: Arc<dyn QuantMethod>,
    per_layer_proj: Arc<dyn QuantMethod>,
    per_layer_norm: RmsNorm,
    layers: Vec<Layer>,
    norm: RmsNorm,
    embedding_projection: Arc<dyn QuantMethod>,
    media: EmbeddingGemma2Media,
    hidden_size: usize,
    sliding_window: usize,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    dtype: DType,
    device: Device,
}

impl EmbeddingGemma2Model {
    pub fn new(
        cfg: &EmbeddingGemma2Config,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        if !matches!(attention_mechanism, AttentionImplementation::Eager) {
            inference_tensor::bail!("Expected AttentionImplementation::Eager");
        }
        let text = &cfg.text_config;
        if text.attention_bias {
            inference_tensor::bail!("EmbeddingGemma 2's projections have no biases");
        }
        let NormalLoadingMetadata {
            mapper,
            loading_isq,
            real_device,
            ..
        } = normal_loading_metadata;
        let towers = mapper.set_nm_device(vb.clone(), false);
        let vb = vb.pp(LANGUAGE_MODEL);
        let dtype = vb.dtype();
        let max_tokens = text.max_position_embeddings.min(MAX_TOKENS);
        let rotary = |layer: usize| -> Result<_> {
            RotaryEmbedding::new(
                text.rope_theta(layer),
                text.layer_shape(layer).head_dim,
                max_tokens,
                mapper.device_for(layer, false).unwrap_or(&real_device),
                is_gptx,
                dtype,
            )
            .map(Arc::new)
        };
        let mut ropes: Vec<(usize, Arc<RotaryEmbedding>)> = Vec::new();
        let mut layers = Vec::with_capacity(text.num_hidden_layers);
        for index in 0..text.num_hidden_layers {
            let device = |layer| mapper.device_for(layer, false).map(Device::location);
            let shared = ropes.iter().find(|(other, _)| {
                text.is_sliding(*other) == text.is_sliding(index)
                    && text.layer_shape(*other).head_dim == text.layer_shape(index).head_dim
                    && device(*other) == device(index)
            });
            let rope = match shared {
                Some((_, rope)) => rope.clone(),
                None => {
                    let rope = rotary(index)?;
                    ropes.push((index, rope.clone()));
                    rope
                }
            };
            let load = LayerLoad {
                cfg,
                index,
                mapper: &*mapper,
                loading_isq,
            };
            layers.push(Layer::new(&load, rope, vb.pp("layers").pp(index))?);
        }
        let ends = mapper.set_nm_device(vb.clone(), false);
        let quantized = mapper.set_nm_device(vb, loading_isq);
        let per_layer = text.hidden_size_per_layer_input;
        Ok(Self {
            embed_tokens: embedding(
                text.vocab_size,
                text.hidden_size,
                ends.pp("embed_tokens"),
                &cfg.quantization_config,
            )?,
            per_layer_proj: inference_quant::linear_no_bias(
                text.hidden_size,
                text.num_hidden_layers * per_layer,
                &cfg.quantization_config,
                quantized.pp(PLE).pp("per_layer_model_projection"),
            )?,
            per_layer_norm: RmsNorm::new(per_layer, text.rms_norm_eps, ends.pp(PLE).pp(PLE_NORM))?,
            layers,
            norm: RmsNorm::new(text.hidden_size, text.rms_norm_eps, ends.pp("norm"))?,
            embedding_projection: inference_quant::linear_no_bias(
                text.hidden_size,
                text.embedding_dim,
                &cfg.quantization_config,
                quantized.pp("embedding_projection"),
            )?,
            media: EmbeddingGemma2Media::new(cfg, towers)?,
            hidden_size: text.hidden_size,
            sliding_window: text.sliding_window,
            mapper,
            dtype,
            device: real_device,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn embed_scale(&self) -> f64 {
        (self.hidden_size as f64).sqrt()
    }

    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)? * self.embed_scale()
    }

    /// [`Self::embed`] with the features of each row's media in place of their tokens.
    fn embed_with_media(
        &self,
        input_ids: &Tensor,
        media: &[Option<Arc<Vec<PlacedMedia>>>],
    ) -> Result<Tensor> {
        let text = self.embed(input_ids)?;
        let mut rows = Vec::with_capacity(media.len());
        for (row, placed) in media.iter().enumerate() {
            let text = text.narrow(0, row, 1)?;
            let mut pieces = Vec::new();
            let mut done = 0;
            for item in placed.iter().flat_map(|placed| placed.iter()) {
                pieces.push(text.narrow(1, done, item.start - done)?);
                let features = self.media.embed(&item.input, item.tokens)?;
                pieces.push(features.to_device(text.device())?.to_dtype(text.dtype())?);
                done = item.start + item.tokens;
            }
            pieces.push(text.narrow(1, done, text.dim(1)? - done)?);
            rows.push(Tensor::cat(&pieces, 1)?);
        }
        Tensor::cat(&rows, 0)
    }

    /// `[batch, tokens, embedding_dim]` states of `[batch, tokens, hidden]` embeddings, to be mean pooled.
    pub fn forward_embeds(&self, mut xs: Tensor) -> Result<Tensor> {
        let (batch, len, _) = xs.dims3()?;
        let per_layer = (self.per_layer_proj.forward(&xs)? / self.embed_scale())?;
        let per_layer = self.per_layer_norm.forward(&per_layer.reshape((
            batch,
            len,
            self.layers.len(),
            (),
        ))?)?;
        // a prompt inside one window needs no mask on the sliding layers
        let window = self.sliding_window + 1;
        let sliding_mask = (len > window)
            .then(|| {
                let ids = Tensor::zeros((batch, len), DType::U32, xs.device())?;
                BidirectionalMasker.make_sliding_mask(&ids, xs.dtype(), window)
            })
            .transpose()?;
        let positions = text_positions_tensor(&vec![0; batch], len, xs.device())?;
        for (index, layer) in self.layers.iter().enumerate() {
            xs = self.mapper.map(xs, index)?;
            let mask = match &sliding_mask {
                Some(mask) if layer.sliding => AttentionMask::Custom(mask.to_device(xs.device())?),
                _ => AttentionMask::None,
            };
            let layer_input = per_layer.get_on_dim(2, index)?.to_device(xs.device())?;
            xs = layer.forward(&xs, &layer_input, &mask, &positions.to_device(xs.device())?)?;
        }
        self.embedding_projection
            .forward(&self.norm.forward(&xs.to_device(&self.device)?)?)
    }
}

impl EmbeddingModel for EmbeddingGemma2Model {
    fn forward(
        &self,
        input_ids: &Tensor,
        extras: &EmbeddingExtras,
        _flash_params: &FlashParams,
    ) -> Result<Tensor> {
        self.forward_embeds(if extras.media.is_empty() {
            self.embed(input_ids)?
        } else {
            self.embed_with_media(input_ids, &extras.media)?
        })
    }

    fn device(&self) -> &Device {
        &self.device
    }
}

impl IsqModel for EmbeddingGemma2Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let root = UnVarBuilder::new();
        let uvb = root.pp(LANGUAGE_MODEL);
        uvb.pp("embed_tokens").add(&self.embed_tokens);
        uvb.pp(PLE).pp(PLE_NORM).add(&self.per_layer_norm);
        uvb.pp("norm").add(&self.norm);
        for (index, layer) in self.layers.iter().enumerate() {
            let uvb = uvb.pp("layers").pp(index);
            for (name, norm) in LAYER_NORMS.iter().zip(&layer.norms) {
                uvb.pp(name).add(norm);
            }
            let attention = uvb.pp("self_attn");
            attention.pp("q_norm").add(&layer.attention.q_norm);
            attention.pp("k_norm").add(&layer.attention.k_norm);
            uvb.pp(PLE_BLOCK)
                .pp("post_per_layer_input_norm")
                .add(&layer.per_layer.norm);
            uvb.add_tensor(LAYER_SCALAR, layer.scalar.clone());
        }
        self.media.add_tensors(&root);
        root.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for EmbeddingGemma2Model {}
