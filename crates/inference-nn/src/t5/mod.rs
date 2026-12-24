//! The T5 encoder (T5, FLAN-T5, mT5, UMT5) and the layers its decoder is built from.
// https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/t5/modeling_t5.py

use std::sync::Arc;

use inference_quant::{
    QuantMethod, QuantMethodConfig, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder,
    UnquantLinear,
};
use inference_tensor::nn::{Activation, Linear, ops::softmax_last_dim};
use inference_tensor::quantized::GgmlDType;
use inference_tensor::residual::residual_activations;
use inference_tensor::{DType, Device, Module, Result, Tensor};
use serde::Serialize;

use crate::layers::{F32RmsNorm, contains_tensor_or_weight_source, embedding};
use crate::utils::unvarbuilder::UnVarBuilder;

pub mod gguf_names;

/// Tokens a T5 model takes by default: its positions are relative, so nothing in the weights bounds them.
pub const T5_MAX_SEQ_LEN: usize = 4096;
const MT5_MODEL_TYPE: &str = "mt5";

crate::serde_default_fn!(usize, default_d_kv, 64);
crate::serde_default_fn!(usize, default_num_buckets, 32);
crate::serde_default_fn!(usize, default_max_distance, 128);
crate::serde_default_fn!(f64, default_ln_eps, 1e-6);
crate::serde_default_fn!(String, default_ff_proj, "relu".to_string());
crate::serde_default_fn!(bool, default_tie_word_embeddings, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct T5Config {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_ff: usize,
    #[serde(default = "default_d_kv")]
    pub d_kv: usize,
    pub num_layers: usize,
    #[serde(default)]
    pub num_decoder_layers: Option<usize>,
    pub num_heads: usize,
    #[serde(default = "default_num_buckets")]
    pub relative_attention_num_buckets: usize,
    #[serde(default = "default_max_distance")]
    pub relative_attention_max_distance: usize,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_epsilon: f64,
    #[serde(default = "default_ff_proj")]
    pub feed_forward_proj: String,
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub scale_decoder_outputs: Option<bool>,
    #[serde(default)]
    pub decoder_start_token_id: Option<u32>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

crate::json_config!(T5Config);

impl T5Config {
    pub fn decoder_layers(&self) -> usize {
        self.num_decoder_layers.unwrap_or(self.num_layers)
    }

    pub fn decoder_start_token(&self) -> u32 {
        self.decoder_start_token_id
            .or(self.pad_token_id)
            .unwrap_or(0)
    }

    pub fn inner_dim(&self) -> usize {
        self.num_heads * self.d_kv
    }

    pub fn is_gated(&self) -> bool {
        self.feed_forward_proj.starts_with("gated-")
    }

    /// The factor on the decoder's output before the head, for the checkpoints that train one embedding as both.
    pub fn output_scale(&self) -> Option<f64> {
        let scaled = self.scale_decoder_outputs.unwrap_or_else(|| {
            self.tie_word_embeddings && self.model_type.as_deref() != Some(MT5_MODEL_TYPE)
        });
        #[allow(clippy::cast_precision_loss)]
        scaled.then(|| (self.d_model as f64).powf(-0.5))
    }

    fn activation(&self) -> Result<Activation> {
        match self
            .feed_forward_proj
            .strip_prefix("gated-")
            .unwrap_or(&self.feed_forward_proj)
        {
            "gelu" if self.is_gated() => Ok(Activation::NewGelu),
            "gelu" => Ok(Activation::Gelu),
            "gelu_new" => Ok(Activation::NewGelu),
            "silu" => Ok(Activation::Silu),
            "relu" => Ok(Activation::Relu),
            other => inference_tensor::bail!("unsupported T5 activation `{other}`"),
        }
    }
}

// the GGUF formats whose CUDA kernels also read what an int8 activation block rounds away
const RESIDUAL_FORMATS: [GgmlDType; 3] = [GgmlDType::Q4_0, GgmlDType::Q5_0, GgmlDType::Q8_0];

/// A linear whose GGUF blocks never meet rounded activations: T5's outliers lose whole tokens to an int8 block. Where
/// the format's kernel cannot make up for the rounding, the blocks are dequantized for each product.
#[derive(Debug, Clone)]
pub struct T5Linear(Arc<dyn QuantMethod>);

impl From<Arc<dyn QuantMethod>> for T5Linear {
    fn from(layer: Arc<dyn QuantMethod>) -> Self {
        Self(layer)
    }
}

impl T5Linear {
    fn new(in_dim: usize, out_dim: usize, cfg: &T5Config, vb: ShardedVarBuilder) -> Result<Self> {
        let layer = ReplicatedLayer::new(in_dim, out_dim, &cfg.quantization_config, false, vb)?;
        Ok(Self(layer))
    }

    fn unquantized_in(self, dtype: DType) -> Result<Self> {
        Ok(self.0.unquantized_in(dtype)?.map_or(self, Self))
    }

    fn to_device(&self, device: &Device) -> Result<Self> {
        let Some((weight, _)) = self.0.unquant_weight_bias() else {
            inference_tensor::bail!("quantized T5 layers cannot be offloaded between devices")
        };
        Ok(Self(Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(weight.to_device(device)?, None)),
        )?)))
    }
}

impl Module for T5Linear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let layer = self.0.resolved_layer().unwrap_or_else(|| self.0.clone());
        let Some(blocks) = layer.get_qtensor() else {
            return layer.forward(xs);
        };
        let native = xs.dtype() == DType::F32
            && xs.device().is_cuda()
            && residual_activations()
            && RESIDUAL_FORMATS.contains(&blocks.dtype());
        if native || blocks.dtype().block_size() == 1 {
            return layer.forward(xs);
        }
        let weight = blocks.dequantize(xs.device())?.to_dtype(xs.dtype())?;
        Linear::new(weight, None).forward(xs)
    }
}

/// The norm before each layer and after each stack, in F32 whatever the model's dtype.
pub fn t5_norm(cfg: &T5Config, vb: ShardedVarBuilder) -> Result<F32RmsNorm> {
    let weight = vb.get(cfg.d_model, "weight")?.to_dtype(DType::F32)?;
    Ok(F32RmsNorm::from_weight(weight, cfg.layer_norm_epsilon))
}

fn norm_to_device(norm: &F32RmsNorm, eps: f64, device: &Device) -> Result<F32RmsNorm> {
    Ok(F32RmsNorm::from_weight(
        norm.weight().to_device(device)?,
        eps,
    ))
}

/// Buckets of the relative positions `first..first + count` of a key to its query: near ones each have their own,
/// farther ones share logarithmically wider ones.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn relative_position_buckets(
    first: i64,
    count: usize,
    bidirectional: bool,
    num_buckets: usize,
    max_distance: usize,
) -> Vec<u32> {
    let one_way = if bidirectional {
        num_buckets / 2
    } else {
        num_buckets
    };
    let max_exact = one_way / 2;
    (first..)
        .take(count)
        .map(|relative| {
            let ahead = if bidirectional && relative > 0 {
                one_way
            } else {
                0
            };
            let distance = if bidirectional {
                relative.unsigned_abs()
            } else {
                relative.min(0).unsigned_abs()
            } as usize;
            let bucket = if distance < max_exact {
                distance
            } else {
                // torch computes the logarithms in f32
                let steps = (distance as f32 / max_exact as f32).ln()
                    / (max_distance as f64 / max_exact as f64).ln() as f32
                    * (one_way - max_exact) as f32;
                (max_exact + steps as usize).min(one_way - 1)
            };
            (ahead + bucket) as u32
        })
        .collect()
}

/// The bias each head adds to a score by how far the key is from the query.
#[derive(Debug, Clone)]
struct T5RelativeBias {
    table: Tensor,
    bidirectional: bool,
    num_buckets: usize,
    max_distance: usize,
}

impl T5RelativeBias {
    fn new(cfg: &T5Config, bidirectional: bool, vb: ShardedVarBuilder) -> Result<Self> {
        let table = vb
            .get(
                (cfg.relative_attention_num_buckets, cfg.num_heads),
                "weight",
            )?
            .to_dtype(DType::F32)?;
        Ok(Self {
            table,
            bidirectional,
            num_buckets: cfg.relative_attention_num_buckets,
            max_distance: cfg.relative_attention_max_distance,
        })
    }

    /// `[1, heads, queries, keys]`, the queries being the last of the keys' positions.
    fn forward(&self, queries: usize, keys: usize) -> Result<Tensor> {
        let device = self.table.device();
        let offset = i64::try_from(keys).map_err(inference_tensor::Error::wrap)?;
        // relative positions run from the last query's first key to the first query's last one
        let count = keys + queries - 1;
        let buckets = relative_position_buckets(
            1 - offset,
            count,
            self.bidirectional,
            self.num_buckets,
            self.max_distance,
        );
        let by_distance = self
            .table
            .index_select(&Tensor::from_vec(buckets, count, device)?, 0)?;
        let bias = if queries == 1 {
            by_distance
        } else {
            let span = |len: usize| -> Result<Tensor> {
                let len = u32::try_from(len).map_err(inference_tensor::Error::wrap)?;
                Tensor::arange(0u32, len, device)
            };
            let from_last = Tensor::full(
                u32::try_from(queries - 1).map_err(inference_tensor::Error::wrap)?,
                queries,
                device,
            )?
            .sub(&span(queries)?)?;
            let index = from_last
                .unsqueeze(1)?
                .broadcast_add(&span(keys)?.unsqueeze(0)?)?
                .flatten_all()?;
            by_distance.index_select(&index, 0)?
        };
        bias.reshape((queries, keys, ()))?
            .permute((2, 0, 1))?
            .contiguous()?
            .unsqueeze(0)
    }
}

/// One of a stack's attentions: unscaled dot products with an additive bias.
#[derive(Debug, Clone)]
pub struct T5Attention {
    q: T5Linear,
    k: T5Linear,
    v: T5Linear,
    o: T5Linear,
    relative_bias: Option<T5RelativeBias>,
    norm: F32RmsNorm,
    eps: f64,
    num_heads: usize,
    d_kv: usize,
    dtype: DType,
}

/// Where a [`T5Attention`] sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T5AttentionKind {
    EncoderSelf { layer: usize },
    DecoderSelf { layer: usize },
    Cross,
}

impl T5Attention {
    /// From the `layer.N` the attention and its norm make up.
    pub fn new(cfg: &T5Config, kind: T5AttentionKind, vb: ShardedVarBuilder) -> Result<Self> {
        let (name, bias) = match kind {
            T5AttentionKind::EncoderSelf { layer } => ("SelfAttention", Some((layer, true))),
            T5AttentionKind::DecoderSelf { layer } => ("SelfAttention", Some((layer, false))),
            T5AttentionKind::Cross => ("EncDecAttention", None),
        };
        let vb_a = vb.pp(name);
        let inner = cfg.inner_dim();
        let linear =
            |in_dim, out_dim, name: &str| T5Linear::new(in_dim, out_dim, cfg, vb_a.pp(name));
        Ok(Self {
            q: linear(cfg.d_model, inner, "q")?,
            k: linear(cfg.d_model, inner, "k")?,
            v: linear(cfg.d_model, inner, "v")?,
            o: linear(inner, cfg.d_model, "o")?,
            // UMT5 has one in every layer, which its configs do not all say; the others share the first layer's
            relative_bias: bias
                .map(|(layer, bidirectional)| {
                    (layer, bidirectional, vb_a.pp("relative_attention_bias"))
                })
                .filter(|(layer, _, vb)| {
                    *layer == 0 || contains_tensor_or_weight_source(vb, "weight")
                })
                .map(|(_, bidirectional, vb)| T5RelativeBias::new(cfg, bidirectional, vb))
                .transpose()?,
            norm: t5_norm(cfg, vb.pp("layer_norm"))?,
            eps: cfg.layer_norm_epsilon,
            num_heads: cfg.num_heads,
            d_kv: cfg.d_kv,
            dtype: vb.dtype(),
        })
    }

    /// This layer's own bias, `[1, heads, queries, keys]`, for the keys' last `queries` positions; `None` when it
    /// takes the first layer's.
    pub fn relative_bias(&self, queries: usize, keys: usize) -> Result<Option<Tensor>> {
        self.relative_bias
            .as_ref()
            .map(|bias| bias.forward(queries, keys))
            .transpose()
    }

    pub fn norm(&self, xs: &Tensor) -> Result<Tensor> {
        self.norm.forward(xs)?.to_dtype(self.dtype)
    }

    fn split_heads(&self, xs: Tensor) -> Result<Tensor> {
        let (batch, len, _) = xs.dims3()?;
        xs.reshape((batch, len, self.num_heads, self.d_kv))?
            .transpose(1, 2)?
            .contiguous()
    }

    /// `[batch, heads, len, d_kv]` keys and values of `source`: normed states, or an encoder's output.
    pub fn keys_values(&self, source: &Tensor) -> Result<(Tensor, Tensor)> {
        let source = source.to_dtype(self.dtype)?;
        Ok((
            self.split_heads(self.k.forward(&source)?)?,
            self.split_heads(self.v.forward(&source)?)?,
        ))
    }

    /// The attention of normed `xs` over `keys` and `values`, with `bias` (F32) added to the scores.
    pub fn attend(
        &self,
        xs: &Tensor,
        (keys, values): (&Tensor, &Tensor),
        bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (batch, len, _) = xs.dims3()?;
        let queries = self.split_heads(self.q.forward(xs)?)?;
        let keys = keys.to_dtype(queries.dtype())?;
        let mut scores = queries
            .matmul(&keys.transpose(2, 3)?.contiguous()?)?
            .to_dtype(DType::F32)?;
        if let Some(bias) = bias {
            scores = scores.broadcast_add(bias)?;
        }
        let probs = softmax_last_dim(&scores)?.to_dtype(queries.dtype())?;
        let out = probs
            .matmul(&values.to_dtype(queries.dtype())?)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, len, self.num_heads * self.d_kv))?;
        self.o.forward(&out)
    }

    fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            q: self.q.to_device(device)?,
            k: self.k.to_device(device)?,
            v: self.v.to_device(device)?,
            o: self.o.to_device(device)?,
            relative_bias: self
                .relative_bias
                .as_ref()
                .map(|bias| -> Result<_> {
                    Ok(T5RelativeBias {
                        table: bias.table.to_device(device)?,
                        ..bias.clone()
                    })
                })
                .transpose()?,
            norm: norm_to_device(&self.norm, self.eps, device)?,
            eps: self.eps,
            num_heads: self.num_heads,
            d_kv: self.d_kv,
            dtype: self.dtype,
        })
    }

    pub fn residual_tensors(&self, uvb: &UnVarBuilder) {
        uvb.pp("layer_norm").add(&self.norm);
        if let Some(bias) = &self.relative_bias {
            uvb.pp("SelfAttention")
                .pp("relative_attention_bias")
                .add_tensor("weight", bias.table.clone());
        }
    }
}

/// The feed-forward layer, plain (`wi`) or gated (`wi_0` through the activation, times `wi_1`), and its norm.
#[derive(Debug, Clone)]
pub struct T5FeedForward {
    wi: T5Linear,
    gate: Option<T5Linear>,
    wo: T5Linear,
    wo_dtype: DType,
    act: Activation,
    norm: F32RmsNorm,
    eps: f64,
    dtype: DType,
}

impl T5FeedForward {
    pub fn new(cfg: &T5Config, vb: ShardedVarBuilder) -> Result<Self> {
        let vb_ff = vb.pp("DenseReluDense");
        let linear =
            |in_dim, out_dim, name: &str| T5Linear::new(in_dim, out_dim, cfg, vb_ff.pp(name));
        let (wi, gate) = if cfg.is_gated() {
            (
                linear(cfg.d_model, cfg.d_ff, "wi_0")?,
                Some(linear(cfg.d_model, cfg.d_ff, "wi_1")?),
            )
        } else {
            (linear(cfg.d_model, cfg.d_ff, "wi")?, None)
        };
        let dtype = vb.dtype();
        // the published weights overflow f16 here
        let wo_dtype = if dtype == DType::F16 {
            DType::F32
        } else {
            dtype
        };
        Ok(Self {
            wi,
            gate,
            wo: linear(cfg.d_ff, cfg.d_model, "wo")?.unquantized_in(wo_dtype)?,
            wo_dtype,
            act: cfg.activation()?,
            norm: t5_norm(cfg, vb.pp("layer_norm"))?,
            eps: cfg.layer_norm_epsilon,
            dtype,
        })
    }

    /// The layer's output for the residual stream `xs`, to add to it.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.norm.forward(xs)?.to_dtype(self.dtype)?;
        let mut hidden = self
            .act
            .forward(&self.wi.forward(&xs)?)?
            .to_dtype(self.wo_dtype)?;
        if let Some(gate) = &self.gate {
            hidden = (hidden * gate.forward(&xs)?.to_dtype(self.wo_dtype)?)?;
        }
        self.wo.forward(&hidden)
    }

    fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            wi: self.wi.to_device(device)?,
            gate: self
                .gate
                .as_ref()
                .map(|gate| gate.to_device(device))
                .transpose()?,
            wo: self.wo.to_device(device)?,
            wo_dtype: self.wo_dtype,
            act: self.act,
            norm: norm_to_device(&self.norm, self.eps, device)?,
            eps: self.eps,
            dtype: self.dtype,
        })
    }

    pub fn residual_tensors(&self, uvb: &UnVarBuilder) {
        uvb.pp("layer_norm").add(&self.norm);
    }
}

#[derive(Debug, Clone)]
struct T5EncoderBlock {
    attention: T5Attention,
    feed_forward: T5FeedForward,
}

impl T5EncoderBlock {
    fn forward(&self, xs: &Tensor, bias: &mut Option<Tensor>) -> Result<Tensor> {
        let len = xs.dim(1)?;
        if let Some(own) = self.attention.relative_bias(len, len)? {
            *bias = Some(own);
        }
        let normed = self.attention.norm(xs)?;
        let (keys, values) = self.attention.keys_values(&normed)?;
        let attended = self
            .attention
            .attend(&normed, (&keys, &values), bias.as_ref())?;
        let xs = (xs + attended.to_dtype(DType::F32)?)?;
        &xs + self.feed_forward.forward(&xs)?.to_dtype(DType::F32)?
    }

    fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            attention: self.attention.to_device(device)?,
            feed_forward: self.feed_forward.to_device(device)?,
        })
    }
}

/// The token embedding every T5 checkpoint names `shared`, or its encoder's copy where only that is kept.
pub fn t5_token_embedding(cfg: &T5Config, vb: &ShardedVarBuilder) -> Result<Arc<dyn QuantMethod>> {
    let shared = vb.pp("shared");
    let vb = if contains_tensor_or_weight_source(&shared, "weight") {
        shared
    } else {
        vb.pp("encoder").pp("embed_tokens")
    };
    embedding(cfg.vocab_size, cfg.d_model, vb, &cfg.quantization_config)
}

#[derive(Debug, Clone)]
pub struct T5Encoder {
    embed: Arc<dyn QuantMethod>,
    blocks: Vec<T5EncoderBlock>,
    final_norm: F32RmsNorm,
    dtype: DType,
    // the device blocks held in host memory visit one at a time
    visit: Option<Device>,
}

impl T5Encoder {
    /// From the root of a checkpoint.
    pub fn new(
        cfg: &T5Config,
        embed: Arc<dyn QuantMethod>,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let vb_e = vb.pp("encoder");
        let blocks = (0..cfg.num_layers)
            .map(|layer| {
                let vb = vb_e.pp("block").pp(layer).pp("layer");
                Ok(T5EncoderBlock {
                    attention: T5Attention::new(
                        cfg,
                        T5AttentionKind::EncoderSelf { layer },
                        vb.pp(0),
                    )?,
                    feed_forward: T5FeedForward::new(cfg, vb.pp(1))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            embed,
            blocks,
            final_norm: t5_norm(cfg, vb_e.pp("final_layer_norm"))?,
            dtype: vb.dtype(),
            visit: None,
        })
    }

    /// An encoder that runs on `device` from weights in host memory, a block at a time.
    pub fn load_offloaded(cfg: &T5Config, vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let on_device = vb.clone().set_device(device.clone());
        let mut encoder = Self::new(
            cfg,
            t5_token_embedding(cfg, &on_device)?,
            &vb.clone().set_device(Device::Cpu),
        )?;
        encoder.final_norm = norm_to_device(&encoder.final_norm, cfg.layer_norm_epsilon, device)?;
        encoder.visit = Some(device.clone());
        Ok(encoder)
    }

    /// The last hidden state `[batch, len, d_model]` of rows without padding.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut xs = self.embed.embedding_forward(input_ids, DType::F32)?;
        let mut bias = None;
        for block in &self.blocks {
            xs = match &self.visit {
                Some(device) => block.to_device(device)?.forward(&xs, &mut bias)?,
                None => block.forward(&xs, &mut bias)?,
            };
        }
        self.final_norm.forward(&xs)?.to_dtype(self.dtype)
    }

    pub fn residual_tensors(&self, uvb: &UnVarBuilder) {
        let uvb_e = uvb.pp("encoder");
        uvb_e.pp("final_layer_norm").add(&self.final_norm);
        for (layer, block) in self.blocks.iter().enumerate() {
            let uvb = uvb_e.pp("block").pp(layer).pp("layer");
            block.attention.residual_tensors(&uvb.pp(0));
            block.feed_forward.residual_tensors(&uvb.pp(1));
        }
    }
}

/// `0` where `keep` holds and negative infinity elsewhere, `[rows, 1, queries, keys]`, to add to F32 scores.
pub fn additive_mask(
    dims: (usize, usize, usize),
    device: &Device,
    keep: impl Fn(usize, usize, usize) -> bool,
) -> Result<Tensor> {
    let (rows, queries, keys) = dims;
    let mut mask = Vec::with_capacity(rows * queries * keys);
    for row in 0..rows {
        for query in 0..queries {
            mask.extend((0..keys).map(|key| match keep(row, query, key) {
                true => 0f32,
                false => f32::NEG_INFINITY,
            }));
        }
    }
    Tensor::from_vec(mask, (rows, 1, queries, keys), device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_are_those_of_transformers() {
        // T5Attention._relative_position_bucket over -130, -64, -20, -16, -8, -1, 0, 1, 8, 16, 20, 64, 130
        let at = |bidirectional: bool| -> Vec<u32> {
            [-130, -64, -20, -16, -8, -1, 0, 1, 8, 16, 20, 64, 130]
                .into_iter()
                .map(|relative| relative_position_buckets(relative, 1, bidirectional, 32, 128)[0])
                .collect()
        };
        assert_eq!(at(true), [15, 14, 10, 10, 8, 1, 0, 17, 24, 26, 26, 30, 31]);
        assert_eq!(at(false), [31, 26, 17, 16, 8, 1, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn a_later_query_reads_the_whole_bias_last_rows() -> Result<()> {
        let table = Tensor::arange(0f32, 64f32, &Device::Cpu)?.reshape((32, 2))?;
        let bias = T5RelativeBias {
            table,
            bidirectional: false,
            num_buckets: 32,
            max_distance: 128,
        };
        let whole = bias.forward(7, 7)?;
        let last = bias.forward(2, 7)?;
        assert_eq!(
            whole.narrow(2, 5, 2)?.flatten_all()?.to_vec1::<f32>()?,
            last.flatten_all()?.to_vec1::<f32>()?
        );
        Ok(())
    }
}
