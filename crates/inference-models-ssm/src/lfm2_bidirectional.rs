//! LFM2 read both ways: centred short convolutions and non-causal attention, the trunk under LiquidAI's encoders and
//! embedders (`Lfm2BidirectionalModel`, `Lfm2BidirectionalForMaskedLM`) and under d1-omni's decision head.
#![allow(clippy::cast_precision_loss)]

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, FlashParams, SdpaParams},
    device_map::DeviceMapper,
    embedding::EmbeddingExtras,
    layers::{
        RmsNorm, RotaryEmbedding, Sdpa, apply_rotary_preselected_qk,
        contains_tensor_or_weight_source, embedding,
    },
    lfm2::{Config, LayerType},
    model::{EmbeddingModel, IsqModel, NormalLoadingMetadata},
    utils::unvarbuilder::UnVarBuilder,
};

// the short convolutions' taps: the previous token, the token, the next one
const CONV_TAPS: usize = 3;
/// `Lfm2BidirectionalForMaskedLM` keeps the encoder under this; the encoder alone is published at the root.
const MASKED_LM_PREFIX: &str = "lfm2";

/// A checkpoint's names for one trunk layer's tensors.
pub(crate) struct LayerNames {
    pub norm: &'static str,
    pub ffn_norm: &'static str,
    pub conv: &'static str,
    /// the depthwise kernel is PyTorch's `[width, 1, taps]`, not GGUF's `[width, taps]`
    pub conv_group_axis: bool,
    pub q: &'static str,
    pub k: &'static str,
    pub v: &'static str,
    pub o: &'static str,
    pub q_norm: &'static str,
    pub k_norm: &'static str,
    pub gate: &'static str,
    pub up: &'static str,
    pub down: &'static str,
}

const HF_NAMES: LayerNames = LayerNames {
    norm: "operator_norm",
    ffn_norm: "ffn_norm",
    conv: "conv",
    conv_group_axis: true,
    q: "self_attn.q_proj",
    k: "self_attn.k_proj",
    v: "self_attn.v_proj",
    o: "self_attn.out_proj",
    q_norm: "self_attn.q_layernorm",
    k_norm: "self_attn.k_layernorm",
    gate: "feed_forward.w1",
    up: "feed_forward.w3",
    down: "feed_forward.w2",
};

/// One trunk layer's sizes; no KV heads marks a short convolution.
pub(crate) struct LayerShape<'a> {
    pub width: usize,
    pub heads: usize,
    pub kv_heads: Option<usize>,
    pub intermediate_size: usize,
    pub rope_theta: f32,
    pub max_positions: usize,
    pub norm_eps: f64,
    pub quantization_config: &'a Option<QuantizedConfig>,
}

/// `out(c * conv(b * x))` over `[b | c | x] = in_proj(xs)`, the convolution centred on each token.
struct ShortConv {
    in_proj: Arc<dyn QuantMethod>,
    out_proj: Arc<dyn QuantMethod>,
    /// the depthwise kernel as the checkpoint shapes it
    conv: Tensor,
}

impl ShortConv {
    /// The last of `media_len` media entries does not read the text on its right.
    fn forward(&self, xs: &Tensor, media_len: usize) -> Result<Tensor> {
        let (b_sz, seq_len, width) = xs.dims3()?;
        let bcx = self.in_proj.forward(xs)?;
        let part = |i: usize| bcx.narrow(D::Minus1, i * width, width);
        let tap = |k: usize| self.conv.narrow(D::Minus1, k, 1)?.flatten_all();
        let bx = (part(0)? * part(2)?)?;
        let mut y = bx.broadcast_mul(&tap(1)?)?;
        if seq_len > 1 {
            // a tap outside the sequence reads zero
            let zero = Tensor::zeros((b_sz, 1, width), bx.dtype(), bx.device())?;
            let prev = Tensor::cat(&[&zero, &bx.narrow(1, 0, seq_len - 1)?], 1)?;
            let mut next = Tensor::cat(&[&bx.narrow(1, 1, seq_len - 1)?, &zero], 1)?;
            if media_len > 0 && media_len < seq_len {
                let mut keep = vec![1f32; seq_len];
                keep[media_len - 1] = 0.0;
                let keep =
                    Tensor::from_vec(keep, (1, seq_len, 1), bx.device())?.to_dtype(bx.dtype())?;
                next = next.broadcast_mul(&keep)?;
            }
            y = (y + prev.broadcast_mul(&tap(0)?)?)?;
            y = (y + next.broadcast_mul(&tap(2)?)?)?;
        }
        self.out_proj.forward(&(part(1)? * y)?)
    }
}

/// Grouped-query attention over the whole prompt, with RMS-normed q and k before NeoX rotary positions.
struct Attention {
    q: Arc<dyn QuantMethod>,
    k: Arc<dyn QuantMethod>,
    v: Arc<dyn QuantMethod>,
    o: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    rotary: Arc<RotaryEmbedding>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn forward(&self, xs: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
        let (b_sz, seq_len, width) = xs.dims3()?;
        let heads = |proj: &Arc<dyn QuantMethod>, n: usize, norm: Option<&RmsNorm>| {
            let x = proj
                .forward(xs)?
                .reshape((b_sz, seq_len, n, self.head_dim))?;
            let x = match norm {
                Some(norm) => norm.forward(&x)?,
                None => x,
            };
            x.transpose(1, 2)?.contiguous()
        };
        let q = heads(&self.q, self.heads, Some(&self.q_norm))?;
        let k = heads(&self.k, self.kv_heads, Some(&self.k_norm))?;
        let v = heads(&self.v, self.kv_heads, None)?;
        let (cos, sin) = self.rotary.get_cos_sin()?;
        let (q, k) = apply_rotary_preselected_qk(
            &q,
            &k,
            &cos.narrow(0, 0, seq_len)?,
            &sin.narrow(0, 0, seq_len)?,
            true,
        )?;
        let params = SdpaParams {
            n_kv_groups: self.heads / self.kv_heads,
            sliding_window: None,
            softcap: None,
            softmax_scale: 1.0 / (self.head_dim as f32).sqrt(),
            sinks: None,
            chunk: None,
        };
        let attn =
            Sdpa.run_attention(&q, &k, &v, mask, Some(&FlashParams::empty(false)), &params)?;
        self.o
            .forward(&attn.transpose(1, 2)?.reshape((b_sz, seq_len, width))?)
    }
}

enum Mixer {
    Conv(ShortConv),
    Attention(Attention),
}

pub(crate) struct TrunkLayer {
    norm: RmsNorm,
    mixer: Mixer,
    ffn_norm: RmsNorm,
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

impl TrunkLayer {
    /// `vb` is where the layer's projections load, `norm_vb` its norms and convolution, which ISQ leaves alone.
    fn new(
        shape: &LayerShape<'_>,
        names: &LayerNames,
        vb: &ShardedVarBuilder,
        norm_vb: &ShardedVarBuilder,
        rotary: impl FnOnce(&Device, DType) -> Result<Arc<RotaryEmbedding>>,
    ) -> Result<Self> {
        let width = shape.width;
        let head_dim = width / shape.heads;
        let linear = |i: usize, o: usize, vb: ShardedVarBuilder| {
            inference_quant::linear_no_bias(i, o, shape.quantization_config, vb)
        };
        let norm = |size: usize, name: &str| RmsNorm::new(size, shape.norm_eps, norm_vb.pp(name));
        let mixer = match shape.kv_heads {
            None => {
                let kernel = norm_vb.pp(names.conv).pp("conv");
                let conv = if names.conv_group_axis {
                    kernel.get((width, 1, CONV_TAPS), "weight")?
                } else {
                    kernel.get((width, CONV_TAPS), "weight")?
                };
                let vb = vb.pp(names.conv);
                Mixer::Conv(ShortConv {
                    in_proj: linear(width, 3 * width, vb.pp("in_proj"))?,
                    out_proj: linear(width, width, vb.pp("out_proj"))?,
                    conv,
                })
            }
            Some(kv_heads) => Mixer::Attention(Attention {
                q: linear(width, shape.heads * head_dim, vb.pp(names.q))?,
                k: linear(width, kv_heads * head_dim, vb.pp(names.k))?,
                v: linear(width, kv_heads * head_dim, vb.pp(names.v))?,
                o: linear(shape.heads * head_dim, width, vb.pp(names.o))?,
                q_norm: norm(head_dim, names.q_norm)?,
                k_norm: norm(head_dim, names.k_norm)?,
                rotary: rotary(norm_vb.device(), norm_vb.dtype())?,
                heads: shape.heads,
                kv_heads,
                head_dim,
            }),
        };
        let ff = shape.intermediate_size;
        Ok(Self {
            norm: norm(width, names.norm)?,
            mixer,
            ffn_norm: norm(width, names.ffn_norm)?,
            gate: linear(width, ff, vb.pp(names.gate))?,
            up: linear(width, ff, vb.pp(names.up))?,
            down: linear(ff, width, vb.pp(names.down))?,
        })
    }

    fn forward(&self, xs: &Tensor, mask: &AttentionMask, media_len: usize) -> Result<Tensor> {
        let normed = self.norm.forward(xs)?;
        let mixed = match &self.mixer {
            Mixer::Conv(conv) => conv.forward(&normed, media_len)?,
            Mixer::Attention(attn) => attn.forward(&normed, mask)?,
        };
        let xs = (xs + mixed)?;
        let normed = self.ffn_norm.forward(&xs)?;
        let gated = (self.gate.forward(&normed)?.silu()? * self.up.forward(&normed)?)?;
        xs + self.down.forward(&gated)?
    }

    fn residual_tensors(&self, names: &LayerNames, uvb: &UnVarBuilder) {
        uvb.pp(names.norm).add(&self.norm);
        uvb.pp(names.ffn_norm).add(&self.ffn_norm);
        match &self.mixer {
            Mixer::Conv(conv) => uvb
                .pp(names.conv)
                .pp("conv")
                .add_tensor("weight", conv.conv.clone()),
            Mixer::Attention(attn) => {
                uvb.pp(names.q_norm).add(&attn.q_norm);
                uvb.pp(names.k_norm).add(&attn.k_norm);
            }
        }
    }
}

/// The trunk's layers and its last norm, each layer on its mapped device.
pub(crate) struct Trunk {
    layers: Vec<TrunkLayer>,
    norm: RmsNorm,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl Trunk {
    pub(crate) fn new<'a>(
        shapes: impl Iterator<Item = LayerShape<'a>>,
        names: &LayerNames,
        layers_vb: &ShardedVarBuilder,
        norm_vb: ShardedVarBuilder,
        mapper: Box<dyn DeviceMapper + Send + Sync>,
        loading_isq: bool,
    ) -> Result<Self> {
        let mut ropes = std::collections::HashMap::new();
        let mut layers = Vec::new();
        let mut norm = None;
        for (i, shape) in shapes.enumerate() {
            let vb = layers_vb.pp(i);
            let rotary = |device: &Device, dtype: DType| -> Result<Arc<RotaryEmbedding>> {
                if let Some(rope) = ropes.get(&device.location()) {
                    return Ok(Arc::clone(rope));
                }
                let rope = Arc::new(RotaryEmbedding::new(
                    shape.rope_theta,
                    shape.width / shape.heads,
                    shape.max_positions,
                    device,
                    true,
                    dtype,
                )?);
                ropes.insert(device.location(), Arc::clone(&rope));
                Ok(rope)
            };
            layers.push(TrunkLayer::new(
                &shape,
                names,
                &mapper.set_device(i, vb.clone(), loading_isq),
                &mapper.set_device(i, vb, false),
                rotary,
            )?);
            norm = Some((shape.width, shape.norm_eps));
        }
        let Some((width, eps)) = norm else {
            inference_tensor::bail!("an LFM2 trunk has at least one layer");
        };
        Ok(Self {
            layers,
            norm: RmsNorm::new(width, eps, mapper.set_nm_device(norm_vb, false))?,
            mapper,
        })
    }

    /// `media_len` entries at the front are media, which `mask` keeps from reading the text after them.
    pub(crate) fn forward(
        &self,
        xs: Tensor,
        mask: Option<&Tensor>,
        media_len: usize,
    ) -> Result<Tensor> {
        let mut xs = xs;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = self.mapper.map(xs, i)?;
            let mask = match mask {
                Some(mask) => AttentionMask::Custom(mask.to_device(xs.device())?),
                None => AttentionMask::None,
            };
            xs = layer.forward(&xs, &mask, media_len)?;
        }
        self.norm.forward(&self.mapper.cast_nm_device(&xs, false)?)
    }

    pub(crate) fn residual_tensors(
        &self,
        names: &LayerNames,
        layers_uvb: &UnVarBuilder,
        norm_uvb: &UnVarBuilder,
    ) {
        norm_uvb.add(&self.norm);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(names, &layers_uvb.pp(i));
        }
    }
}

pub struct Lfm2BidirectionalModel {
    embed_tokens: Arc<dyn QuantMethod>,
    trunk: Trunk,
    dtype: DType,
    device: Device,
    prefix: &'static str,
}

impl Lfm2BidirectionalModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
    ) -> Result<Self> {
        if cfg.conv_l_cache != CONV_TAPS || cfg.conv_bias {
            inference_tensor::bail!(
                "bidirectional LFM2 needs a bias-free convolution over {CONV_TAPS} tokens, got {} with bias {}",
                cfg.conv_l_cache,
                cfg.conv_bias
            );
        }
        let mapper = normal_loading_metadata.mapper;
        let loading_isq = normal_loading_metadata.loading_isq;
        let prefixed = vb.pp(MASKED_LM_PREFIX);
        let (vb, prefix) =
            if contains_tensor_or_weight_source(&prefixed.pp("embed_tokens"), "weight") {
                (prefixed, MASKED_LM_PREFIX)
            } else {
                (vb, "")
            };
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb.pp("embed_tokens"), loading_isq),
            &cfg.quantization_config,
        )?;
        let shapes = cfg.layer_types().into_iter().map(|layer| LayerShape {
            width: cfg.hidden_size,
            heads: cfg.num_attention_heads,
            kv_heads: (layer == LayerType::Attention).then_some(cfg.num_key_value_heads),
            intermediate_size: cfg.intermediate_size(),
            rope_theta: cfg.rope_theta(),
            max_positions: cfg.max_position_embeddings,
            norm_eps: cfg.norm_eps,
            quantization_config: &cfg.quantization_config,
        });
        let trunk = Trunk::new(
            shapes,
            &HF_NAMES,
            &vb.pp("layers"),
            vb.pp("embedding_norm"),
            mapper,
            loading_isq,
        )?;
        Ok(Self {
            embed_tokens,
            trunk,
            dtype: vb.dtype(),
            device: normal_loading_metadata.real_device,
            prefix,
        })
    }

    /// Every token's last hidden state, `[batch, tokens, hidden_size]`.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let xs = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        self.trunk.forward(xs, None, 0)
    }
}

impl EmbeddingModel for Lfm2BidirectionalModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        _extras: &EmbeddingExtras,
        _flash_params: &FlashParams,
    ) -> Result<Tensor> {
        self.forward(input_ids)
    }

    fn device(&self) -> &Device {
        &self.device
    }
}

impl IsqModel for Lfm2BidirectionalModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new().pp(self.prefix);
        uvb.pp("embed_tokens").add(&self.embed_tokens);
        self.trunk
            .residual_tensors(&HF_NAMES, &uvb.pp("layers"), &uvb.pp("embedding_norm"));
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for Lfm2BidirectionalModel {}
