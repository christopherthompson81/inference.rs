//! LFM2 read both ways: centred short convolutions and non-causal attention, the trunk under LiquidAI's encoders and
//! embedders (`Lfm2BidirectionalModel`, `Lfm2BidirectionalForMaskedLM`) and under d1-omni's decision head. The same layers
//! also read left to right for LFM2-Audio's speech, and LFM3's do in LFM3-Audio's.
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
    lfm2::{Config, LayerType, POST_FFN_NORM, POST_OPERATOR_NORM, RopeParameters, inv_freq},
    model::{EmbeddingModel, IsqModel, NormalLoadingMetadata},
    utils::unvarbuilder::UnVarBuilder,
};

// the taps of the convolutions read both ways: the previous token, the token, the next one
pub(crate) const CONV_TAPS: usize = 3;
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
    /// the gate on each head
    pub head_gate: Option<&'static str>,
    pub gate: &'static str,
    pub up: &'static str,
    pub down: &'static str,
    /// the norms of what the mixer and the feed-forward give
    pub post_norms: Option<[&'static str; 2]>,
}

pub(crate) const HF_NAMES: LayerNames = LayerNames {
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
    head_gate: None,
    gate: "feed_forward.w1",
    up: "feed_forward.w3",
    down: "feed_forward.w2",
    post_norms: None,
};

pub(crate) const LFM3_NAMES: LayerNames = LayerNames {
    o: "self_attn.o_proj",
    q_norm: "self_attn.q_norm",
    k_norm: "self_attn.k_norm",
    head_gate: Some("self_attn.gate_proj"),
    post_norms: Some([POST_OPERATOR_NORM, POST_FFN_NORM]),
    ..HF_NAMES
};
/// LFM3 without its sandwich norms.
pub(crate) const LFM3_PLAIN_NAMES: LayerNames = LayerNames {
    post_norms: None,
    ..LFM3_NAMES
};

impl LayerNames {
    /// The modules of a layer of this shape, each with a weight and nothing else.
    pub(crate) fn tensors(&self, shape: &LayerShape<'_>) -> Vec<String> {
        let mixer = match shape.kv_heads {
            Some(_) => [self.q, self.k, self.v, self.o, self.q_norm, self.k_norm]
                .into_iter()
                .chain(self.head_gate)
                .map(String::from)
                .collect(),
            None => ["conv", "in_proj", "out_proj"]
                .map(|name| format!("{}.{name}", self.conv))
                .to_vec(),
        };
        [self.norm, self.ffn_norm, self.gate, self.up, self.down]
            .into_iter()
            .chain(self.post_norms.into_iter().flatten())
            .map(String::from)
            .chain(mixer)
            .collect()
    }
}

/// One trunk layer's sizes; no KV heads marks a short convolution.
pub(crate) struct LayerShape<'a> {
    pub width: usize,
    pub heads: usize,
    pub kv_heads: Option<usize>,
    pub head_dim: usize,
    pub conv_taps: usize,
    pub intermediate_size: usize,
    pub rope_theta: f32,
    /// the part of each head RoPE turns
    pub rotated: f64,
    /// how many tokens back attention reads, the token included, where the trunk is read left to right
    pub window: Option<usize>,
    /// RoPE over the two halves of a head, not over adjacent pairs
    pub is_gptx: bool,
    pub max_positions: usize,
    pub norm_eps: f64,
    pub quantization_config: &'a Option<QuantizedConfig>,
}

/// A config's layers, in LFM2's own rotary layout.
pub(crate) fn config_shapes(cfg: &Config) -> impl Iterator<Item = LayerShape<'_>> {
    cfg.layer_types().into_iter().map(|layer| LayerShape {
        width: cfg.hidden_size,
        heads: cfg.num_attention_heads,
        kv_heads: (layer != LayerType::Conv).then_some(cfg.num_key_value_heads),
        head_dim: cfg.head_dim(),
        conv_taps: cfg.conv_l_cache,
        intermediate_size: cfg.intermediate_size(),
        rope_theta: cfg.layer_rope_theta(layer),
        rotated: cfg.rotated(layer),
        window: cfg
            .sliding_window
            .filter(|_| layer == LayerType::SlidingAttention),
        is_gptx: true,
        max_positions: cfg.max_position_embeddings,
        norm_eps: cfg.norm_eps,
        quantization_config: &cfg.quantization_config,
    })
}

/// What one layer keeps of the tokens before.
enum LayerState {
    /// the last tokens the convolution's older taps read
    Conv(Tensor),
    Attention {
        k: Tensor,
        v: Tensor,
    },
}

/// A sequence read left to right, a piece at a time.
#[derive(Default)]
pub(crate) struct CausalState {
    layers: Vec<LayerState>,
    /// tokens read so far
    offset: usize,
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

    /// The taps over the tokens before and the token.
    fn forward_causal(
        &self,
        xs: &Tensor,
        past: Option<LayerState>,
    ) -> Result<(Tensor, LayerState)> {
        let (b_sz, seq_len, width) = xs.dims3()?;
        let before = self.conv.dim(D::Minus1)? - 1;
        let bcx = self.in_proj.forward(xs)?;
        let part = |i: usize| bcx.narrow(D::Minus1, i * width, width);
        let bx = (part(0)? * part(2)?)?;
        let past = match past {
            Some(LayerState::Conv(past)) => past,
            _ => Tensor::zeros((b_sz, before, width), bx.dtype(), bx.device())?,
        };
        let bx = Tensor::cat(&[&past, &bx], 1)?;
        let tap = |k: usize| {
            bx.narrow(1, k, seq_len)?
                .broadcast_mul(&self.conv.narrow(D::Minus1, k, 1)?.flatten_all()?)
        };
        let mut y = tap(0)?;
        for k in 1..=before {
            y = (y + tap(k)?)?;
        }
        let ys = self.out_proj.forward(&(part(1)? * y)?)?;
        Ok((ys, LayerState::Conv(bx.narrow(1, seq_len, before)?)))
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
    head_gate: Option<Arc<dyn QuantMethod>>,
    rotary: Arc<RotaryEmbedding>,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    is_gptx: bool,
    window: Option<usize>,
}

impl Attention {
    fn forward(&self, xs: &Tensor, mask: &AttentionMask) -> Result<Tensor> {
        let (q, k, v) = self.qkv(xs, 0)?;
        self.attend(xs, [&q, &k, &v], mask)
    }

    /// Reads `past` and `xs`, `offset` tokens in; `window` is how many tokens back a token reads, itself included.
    fn forward_causal(
        &self,
        xs: &Tensor,
        past: Option<LayerState>,
        offset: usize,
    ) -> Result<(Tensor, LayerState)> {
        let (q, mut k, mut v) = self.qkv(xs, offset)?;
        if let Some(LayerState::Attention {
            k: past_k,
            v: past_v,
        }) = past
        {
            k = Tensor::cat(&[&past_k, &k], 2)?;
            v = Tensor::cat(&[&past_v, &v], 2)?;
        }
        let (queries, keys) = (q.dim(2)?, k.dim(2)?);
        let window = self.window.unwrap_or(usize::MAX);
        let mask = if queries == 1 && keys <= window {
            AttentionMask::None
        } else {
            AttentionMask::Custom(causal_mask(queries, keys, window, q.dtype(), q.device())?)
        };
        let ys = self.attend(xs, [&q, &k, &v], &mask)?;
        // the next token reads itself and what is kept
        let kept = keys.min(window - 1);
        let tail = |xs: &Tensor| xs.narrow(2, keys - kept, kept)?.contiguous();
        let state = LayerState::Attention {
            k: tail(&k)?,
            v: tail(&v)?,
        };
        Ok((ys, state))
    }

    fn qkv(&self, xs: &Tensor, offset: usize) -> Result<(Tensor, Tensor, Tensor)> {
        let (b_sz, seq_len, _) = xs.dims3()?;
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
            &cos.narrow(0, offset, seq_len)?,
            &sin.narrow(0, offset, seq_len)?,
            self.is_gptx,
        )?;
        Ok((q, k, v))
    }

    fn attend(&self, xs: &Tensor, [q, k, v]: [&Tensor; 3], mask: &AttentionMask) -> Result<Tensor> {
        let (b_sz, _, seq_len, _) = q.dims4()?;
        let params = SdpaParams {
            n_kv_groups: self.heads / self.kv_heads,
            sliding_window: None,
            softcap: None,
            softmax_scale: 1.0 / (self.head_dim as f32).sqrt(),
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa.run_attention(q, k, v, mask, Some(&FlashParams::empty(false)), &params)?;
        let mut attn = attn.transpose(1, 2)?;
        if let Some(gate) = &self.head_gate {
            let gate = inference_tensor::nn::ops::sigmoid(&gate.forward(xs)?)?;
            attn = attn.broadcast_mul(&gate.unsqueeze(D::Minus1)?)?;
        }
        self.o.forward(&attn.reshape((b_sz, seq_len, ()))?)
    }
}

/// `(1, 1, queries, keys)`, the queries being the last of the keys, each reading `window` keys back from itself.
fn causal_mask(
    queries: usize,
    keys: usize,
    window: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let past = keys - queries;
    let mask = (0..queries)
        .flat_map(|i| (0..keys).map(move |j| (past + i, j)))
        .map(|(i, j)| match j <= i && i - j < window {
            true => 0f32,
            false => f32::NEG_INFINITY,
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(mask, (1, 1, queries, keys), device)?.to_dtype(dtype)
}

/// `(rows, 1, len, len)`, hiding the keys after each row's first `attended`.
fn attended_mask(attended: &[usize], len: usize, dtype: DType, device: &Device) -> Result<Tensor> {
    let mask = attended
        .iter()
        .flat_map(|&n| (0..len).map(move |key| if key < n { 0f32 } else { f32::NEG_INFINITY }))
        .collect::<Vec<_>>();
    Tensor::from_vec(mask, (attended.len(), 1, 1, len), device)?
        .to_dtype(dtype)?
        .broadcast_as((attended.len(), 1, len, len))?
        .contiguous()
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
    post_norms: Option<[RmsNorm; 2]>,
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
        let head_dim = shape.head_dim;
        let linear = |i: usize, o: usize, vb: ShardedVarBuilder| {
            inference_quant::linear_no_bias(i, o, shape.quantization_config, vb)
        };
        let norm = |size: usize, name: &str| RmsNorm::new(size, shape.norm_eps, norm_vb.pp(name));
        let mixer = match shape.kv_heads {
            None => {
                let kernel = norm_vb.pp(names.conv).pp("conv");
                let conv = if names.conv_group_axis {
                    kernel.get((width, 1, shape.conv_taps), "weight")?
                } else {
                    kernel.get((width, shape.conv_taps), "weight")?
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
                head_gate: names
                    .head_gate
                    .map(|name| linear(width, shape.heads, vb.pp(name)))
                    .transpose()?,
                rotary: rotary(norm_vb.device(), norm_vb.dtype())?,
                heads: shape.heads,
                kv_heads,
                head_dim,
                is_gptx: shape.is_gptx,
                window: shape.window,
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
            post_norms: match names.post_norms {
                Some([mixed, fed]) => Some([norm(width, mixed)?, norm(width, fed)?]),
                None => None,
            },
        })
    }

    fn forward(&self, xs: &Tensor, mask: &AttentionMask, media_len: usize) -> Result<Tensor> {
        let normed = self.norm.forward(xs)?;
        let mixed = match &self.mixer {
            Mixer::Conv(conv) => conv.forward(&normed, media_len)?,
            Mixer::Attention(attn) => attn.forward(&normed, mask)?,
        };
        self.finish(xs, mixed)
    }

    fn forward_causal(
        &self,
        xs: &Tensor,
        past: Option<LayerState>,
        offset: usize,
    ) -> Result<(Tensor, LayerState)> {
        let normed = self.norm.forward(xs)?;
        let (mixed, state) = match &self.mixer {
            Mixer::Conv(conv) => conv.forward_causal(&normed, past)?,
            Mixer::Attention(attn) => attn.forward_causal(&normed, past, offset)?,
        };
        Ok((self.finish(xs, mixed)?, state))
    }

    // the rest of a layer whose mixer gave `mixed` for `xs`
    fn finish(&self, xs: &Tensor, mixed: Tensor) -> Result<Tensor> {
        let post = |i: usize, ys: Tensor| match &self.post_norms {
            Some(norms) => norms[i].forward(&ys),
            None => Ok(ys),
        };
        let xs = (xs + post(0, mixed)?)?;
        let normed = self.ffn_norm.forward(&xs)?;
        let gated = (self.gate.forward(&normed)?.silu()? * self.up.forward(&normed)?)?;
        xs + post(1, self.down.forward(&gated)?)?
    }

    fn residual_tensors(&self, names: &LayerNames, uvb: &UnVarBuilder) {
        uvb.pp(names.norm).add(&self.norm);
        uvb.pp(names.ffn_norm).add(&self.ffn_norm);
        if let (Some(names), Some(norms)) = (names.post_norms, &self.post_norms) {
            for (name, norm) in names.into_iter().zip(norms) {
                uvb.pp(name).add(norm);
            }
        }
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

/// The trunk's layers and its last norm, if it has one, each layer on its mapped device.
pub(crate) struct Trunk {
    layers: Vec<TrunkLayer>,
    norm: Option<RmsNorm>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl Trunk {
    pub(crate) fn new<'a>(
        shapes: impl Iterator<Item = LayerShape<'a>>,
        names: &LayerNames,
        layers_vb: &ShardedVarBuilder,
        norm_vb: Option<ShardedVarBuilder>,
        mapper: Box<dyn DeviceMapper + Send + Sync>,
        loading_isq: bool,
    ) -> Result<Self> {
        let mut ropes = std::collections::HashMap::new();
        let mut layers = Vec::new();
        let mut norm = None;
        for (i, shape) in shapes.enumerate() {
            let vb = layers_vb.pp(i);
            let rotary = |device: &Device, dtype: DType| -> Result<Arc<RotaryEmbedding>> {
                let key = (
                    device.location(),
                    shape.rope_theta.to_bits(),
                    shape.rotated.to_bits(),
                );
                if let Some(rope) = ropes.get(&key) {
                    return Ok(Arc::clone(rope));
                }
                let rope = RopeParameters {
                    rope_theta: shape.rope_theta.into(),
                    rope_type: String::new(),
                    partial_rotary_factor: Some(shape.rotated),
                };
                let rope = Arc::new(RotaryEmbedding::from_inv_freq(
                    inv_freq(&rope, shape.head_dim, None),
                    shape.max_positions,
                    device,
                    shape.is_gptx,
                    dtype,
                )?);
                ropes.insert(key, Arc::clone(&rope));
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
            norm: norm_vb
                .map(|vb| RmsNorm::new(width, eps, mapper.set_nm_device(vb, false)))
                .transpose()?,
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
        self.last_norm(xs)
    }

    /// Reads `xs` after what `state` holds.
    pub(crate) fn forward_causal(&self, xs: Tensor, state: &mut CausalState) -> Result<Tensor> {
        let seq_len = xs.dim(1)?;
        let mut past = std::mem::take(&mut state.layers).into_iter();
        let mut xs = xs;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = self.mapper.map(xs, i)?;
            let kept;
            (xs, kept) = layer.forward_causal(&xs, past.next(), state.offset)?;
            state.layers.push(kept);
        }
        state.offset += seq_len;
        self.last_norm(xs)
    }

    fn last_norm(&self, xs: Tensor) -> Result<Tensor> {
        let xs = self.mapper.cast_nm_device(&xs, false)?;
        match &self.norm {
            Some(norm) => norm.forward(&xs),
            None => Ok(xs),
        }
    }

    pub(crate) fn add_norm(&self, uvb: &UnVarBuilder) {
        if let Some(norm) = &self.norm {
            uvb.add(norm);
        }
    }

    pub(crate) fn residual_tensors(
        &self,
        names: &LayerNames,
        layers_uvb: &UnVarBuilder,
        norm_uvb: &UnVarBuilder,
    ) {
        self.add_norm(norm_uvb);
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
        let trunk = Trunk::new(
            config_shapes(cfg),
            &HF_NAMES,
            &vb.pp("layers"),
            Some(vb.pp("embedding_norm")),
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

    /// Every token's last hidden state, `[batch, tokens, hidden_size]`. Attention reads the first `attended` tokens of
    /// each row; the convolutions read them all, as the checkpoints were trained.
    pub fn forward(&self, input_ids: &Tensor, attended: Option<&[usize]>) -> Result<Tensor> {
        let xs = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        let mask = match attended {
            Some(attended) => Some(attended_mask(
                attended,
                input_ids.dim(1)?,
                xs.dtype(),
                xs.device(),
            )?),
            None => None,
        };
        self.trunk.forward(xs, mask.as_ref(), 0)
    }
}

impl EmbeddingModel for Lfm2BidirectionalModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        extras: &EmbeddingExtras,
        _flash_params: &FlashParams,
    ) -> Result<Tensor> {
        self.forward(input_ids, extras.attended.as_deref())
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
