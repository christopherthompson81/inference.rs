//! Limite (`LimiteForCausalLM`): weightless norms, a second token embedding added to the values of some layers, each
//! head's output freed of its own value and gated, and layers that read a mix of earlier layers' inputs.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder};
use inference_tensor::{
    D, DType, Device, DeviceLocation, Module, Result, Tensor, nn::ops::sigmoid,
};
use serde::Serialize;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, SdpaParams},
    device_map::{DeviceMappedMask, DeviceMapper},
    kv_cache::{EitherCache, KvCache, NormalCache, NormalCacheType},
    layers::{CausalMasker, RmsNorm, RotaryEmbedding, Sdpa, embedding, masker::CausalMaskConfig},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, KvCacheLayout, ModelConfigMetadata, PagedAttention,
        PagedAttentionInputMetadata,
    },
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};

// the published norms leave the epsilon to torch, which takes f32's
const NORM_EPS: f64 = f32::EPSILON as f64;
// one layer's rows of the published mix, which holds every layer's in one tensor
const TAPS_DOWN: &str = "mudd_down";
const TAPS_UP: &str = "mudd_up";
// the share of its own value a head gives up: the checkpoint has its inverse tangent, as `XSA_ALPHA`
const XSA_SHARE: &str = "xsa_share";
const XSA_ALPHA: &str = "xsa_alpha";
const VALUE_GATE: &str = "ve_gate";
const HEAD_GATE: &str = "attn_gate";
// a factor of the projections that only the published weights keep apart
const PROJECTION_SCALE: &str = "qkv_scale";

serde_default_fn!(f64, default_one, 1.0);
serde_default_fn!(bool, default_true, true);

/// `scale * sigmoid((logit + shift) / temperature)`.
#[derive(Debug, Clone, Copy, Serialize, inference_json::FromJson)]
pub struct SigmoidCap {
    #[serde(rename = "a")]
    pub scale: f64,
    #[serde(rename = "b")]
    pub shift: f64,
    #[serde(rename = "c")]
    pub temperature: f64,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct LimiteConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub attention_softmax_scale: f64,
    /// The layers that attend everything, and without positions.
    pub global_layers: Vec<usize>,
    /// How far back the other layers look, so they see one token more.
    pub sliding_window: usize,
    pub rope_n_pairs: usize,
    pub rope_base_local: f64,
    /// The published rotation turns the other way; a GGUF has the pairs of its q and k swapped instead.
    #[serde(default = "default_true")]
    pub inverse_rope: bool,
    #[serde(default = "default_one")]
    pub attn_gate_scale: f64,
    #[serde(default = "default_one")]
    pub ve_gate_scale: f64,
    pub ve_dim: usize,
    #[serde(default)]
    pub xsa: bool,
    /// The layers whose shares it reads, every one where it names none.
    pub xsa_layers: Option<Vec<usize>>,
    #[serde(default)]
    pub xsa_normalize_eps: f64,
    #[serde(default = "default_true")]
    pub mudd: bool,
    /// By layer, the earlier layers whose inputs it mixes.
    #[serde(default)]
    pub mudd_tap_idx: HashMap<String, Vec<usize>>,
    pub softcap_logits: Option<SigmoidCap>,
    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

impl LimiteConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.tie_word_embeddings {
            inference_tensor::bail!("Limite with its own output embeddings is not supported");
        }
        if self.ve_dim != self.head_dim {
            inference_tensor::bail!(
                "Limite with value embeddings unlike its heads is not supported"
            );
        }
        if self.rope_n_pairs < 2 || 2 * self.rope_n_pairs > self.head_dim {
            inference_tensor::bail!("Limite can not rotate {} pairs", self.rope_n_pairs);
        }
        for (layer, taps) in &self.mudd_tap_idx {
            let known = layer.parse().is_ok_and(|layer: usize| {
                layer < self.num_hidden_layers && taps.iter().all(|&tap| tap <= layer)
            });
            if !known || taps.is_empty() {
                inference_tensor::bail!("Limite's layer {layer} can not read the layers {taps:?}");
            }
        }
        Ok(())
    }

    fn taps(&self, layer: usize) -> Option<&Vec<usize>> {
        let taps = self.mudd_tap_idx.get(&layer.to_string());
        taps.filter(|_| self.mudd)
    }

    fn has_xsa(&self, layer: usize) -> bool {
        self.xsa
            && self
                .xsa_layers
                .as_ref()
                .is_none_or(|layers| layers.contains(&layer))
    }

    /// The config of weights that have its factors and its rotation's direction in them already, as a GGUF's do.
    fn folded(&self) -> Self {
        Self {
            inverse_rope: false,
            attn_gate_scale: 1.0,
            ve_gate_scale: 1.0,
            ..self.clone()
        }
    }

    /// Each layer's window, `None` for one that attends everything.
    pub fn layer_windows(&self) -> Vec<Option<usize>> {
        (0..self.num_hidden_layers)
            .map(|layer| (!self.global_layers.contains(&layer)).then_some(self.sliding_window + 1))
            .collect()
    }

    fn inv_freq(&self) -> Vec<f32> {
        let last = (self.rope_n_pairs - 1) as f64;
        let sign = if self.inverse_rope { -1.0 } else { 1.0 };
        (0..self.rope_n_pairs)
            .map(|pair| (sign * self.rope_base_local.powf(-(pair as f64) / last)) as f32)
            .collect()
    }

    /// What each layer's weights take, the linears packed by `pack`.
    pub fn layer_sizes_in_bytes(
        &self,
        dtype: DType,
        pack: inference_quant::PackFactor,
    ) -> Vec<usize> {
        let (hidden, heads, kv) = (
            self.hidden_size,
            self.num_attention_heads,
            self.num_key_value_heads,
        );
        let linears =
            2 * hidden * (heads + kv) * self.head_dim + 3 * hidden * self.intermediate_size;
        let gates = (heads + kv) * hidden + heads;
        vec![(linears / pack + gates) * dtype.size_in_bytes(); self.num_hidden_layers]
    }

    pub fn metadata(&self) -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len: self.max_position_embeddings,
            num_layers: self.num_hidden_layers,
            hidden_size: self.hidden_size,
            num_kv_heads: self.num_key_value_heads,
            num_attn_heads: self.num_attention_heads,
            sliding_window: Some(self.sliding_window + 1),
            k_head_dim: self.head_dim,
            v_head_dim: self.head_dim,
            kv_cache_layout: KvCacheLayout::Standard,
        }
    }
}

/// A one-element tensor's value, 1 for one the checkpoint lacks.
fn scalar(vb: &ShardedVarBuilder, name: &str) -> Result<f64> {
    if !vb.contains_tensor(name) {
        return Ok(1.0);
    }
    let value = vb.get_unchecked_dtype(name, DType::F32)?.flatten_all()?;
    Ok(f64::from(value.to_vec1::<f32>()?[0]))
}

/// A sigmoid for each head from the input's first features, as many as `weight` has columns.
struct HeadGate {
    weight: Tensor,
}

impl HeadGate {
    fn new(vb: &ShardedVarBuilder, name: &str, heads: usize) -> Result<Option<Self>> {
        if !vb.contains_tensor(name) {
            return Ok(None);
        }
        // value gates are stored for heads the model does not have
        let weight = vb.get_unchecked(name)?.narrow(0, 0, heads)?.contiguous()?;
        Ok(Some(Self { weight }))
    }

    /// `[batch, tokens, heads, 1]`.
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        let (heads, channels) = self.weight.dims2()?;
        let read = xs.narrow(D::Minus1, 0, channels)?.contiguous()?;
        let read = read.reshape((batch * tokens, channels))?;
        sigmoid(&read.matmul(&self.weight.t()?)?)?.reshape((batch, tokens, heads, 1))
    }
}

struct Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    // the checkpoint's own factors of the projections, 1 in a GGUF, whose weights have them
    qkv_scale: f64,
    o_scale: f64,
    qk_norm: RmsNorm,
    head_gate: Option<HeadGate>,
    value_gate: Option<HeadGate>,
    // `[heads, 1]`
    xsa_share: Option<Tensor>,
    xsa_eps: f64,
    rotary: Option<Arc<RotaryEmbedding>>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    /// `value_embeds` are the tokens' own, `[batch, tokens, kv heads, head_dim]`.
    fn forward(
        &self,
        xs: &Tensor,
        value_embeds: &Tensor,
        mask: &AttentionMask,
        kv_cache: &mut KvCache,
        ctx: &mut ModelForwardContext<'_>,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        let (q, k, v) =
            crate::ops::qkv_projections(xs, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        let heads = |xs: Tensor, heads| xs.reshape((batch, tokens, heads, self.head_dim));
        // the norms take the factor out of the queries and keys
        let mut v = (heads(v, self.num_kv_heads)? * self.qkv_scale)?;
        if let Some(gate) = &self.value_gate {
            v = (v + value_embeds.broadcast_mul(&gate.forward(xs)?)?)?;
        }
        let q = heads(q, self.num_heads)?.transpose(1, 2)?;
        let k = heads(k, self.num_kv_heads)?.transpose(1, 2)?;
        let own_values = v;
        let v = own_values.transpose(1, 2)?;

        let (q, k) = match &self.rotary {
            Some(rotary) => {
                let positions = ctx
                    .text_positions(q.device(), tokens)?
                    .ok_or_else(|| inference_tensor::Error::msg("missing RoPE positions"))?;
                let (ones, eps) = (self.qk_norm.weight(), self.qk_norm.eps());
                rotary.forward_qk_norm(&q, &k, ones, ones, eps, eps, positions)?
            }
            None => {
                let norm = |xs: Tensor| self.qk_norm.forward(&xs.contiguous()?);
                (norm(q)?, norm(k)?)
            }
        };

        let flash_params = Some(ctx.flash_params());
        let ys = match &self.paged_attn {
            Some(paged_attn) => {
                let dummy;
                let (cache, metadata) = match ctx.paged_layer(layer_idx) {
                    Some((cache, metadata)) => (Some(cache), metadata),
                    None => {
                        dummy = PagedAttentionInputMetadata::dummy(q.device())?;
                        (None, &dummy)
                    }
                };
                let (keys, values) = cache.unzip();
                paged_attn.forward(
                    &q,
                    &k,
                    &v,
                    mask,
                    keys,
                    values,
                    metadata,
                    &self.sdpa_params,
                    flash_params,
                )?
            }
            None => {
                let (k, v) = kv_cache.append(&k, &v)?;
                Sdpa.run_attention(&q, &k, &v, mask, flash_params, &self.sdpa_params)?
            }
        };
        let ys = match mask {
            AttentionMask::None => ys,
            _ => ys.transpose(1, 2)?,
        };
        let mut ys = ys.reshape((batch, tokens, self.num_heads, self.head_dim))?;
        if let Some(share) = &self.xsa_share {
            ys = self.without_own_value(&ys, &own_values, share)?;
        }
        if let Some(gate) = &self.head_gate {
            ys = ys.broadcast_mul(&gate.forward(xs)?)?;
        }
        self.o_proj.forward(&ys.reshape((batch, tokens, ()))?)? * self.o_scale
    }

    /// Takes `share` of each head's projection on its token's own value out of it.
    fn without_own_value(&self, ys: &Tensor, values: &Tensor, share: &Tensor) -> Result<Tensor> {
        let (batch, tokens, heads, head_dim) = ys.dims4()?;
        let group = heads / self.num_kv_heads;
        let values = values.to_dtype(DType::F32)?;
        let length = values.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
        let unit = values.broadcast_div(&length.clamp(self.xsa_eps, f64::MAX)?)?;
        let unit = unit
            .unsqueeze(3)?
            .broadcast_as((batch, tokens, self.num_kv_heads, group, head_dim))?
            .contiguous()?
            .reshape((batch, tokens, heads, head_dim))?;
        let wide = ys.to_dtype(DType::F32)?;
        let along = (&wide * &unit)?.sum_keepdim(D::Minus1)?;
        let taken = unit.broadcast_mul(&along.broadcast_mul(share)?)?;
        (wide - taken)?.to_dtype(ys.dtype())
    }
}

/// Mixes earlier layers' inputs into what a layer attends to and into its residual, by weights from its own input.
struct TapMix {
    down: Tensor,
    // `[2 * taps, inner]`: the attention's weights, then the residual's
    up: Tensor,
    bias: Tensor,
    taps: Vec<usize>,
}

impl TapMix {
    fn new(cfg: &LimiteConfig, layer: usize, vb: &ShardedVarBuilder) -> Result<Option<Self>> {
        let Some(taps) = cfg.taps(layer).cloned() else {
            return Ok(None);
        };
        let vb_layer = vb.pp("layers").pp(layer);
        let (down, up, bias) = if vb_layer.pp(TAPS_DOWN).contains_tensor("weight") {
            (
                vb_layer.pp(TAPS_DOWN).get_unchecked("weight")?,
                vb_layer.pp(TAPS_UP).get_unchecked("weight")?,
                vb_layer.pp(TAPS_UP).get_unchecked("bias")?,
            )
        } else {
            let vb = vb.pp("mudd");
            let rows = |name: &str| vb.get_unchecked(name)?.get(layer)?.narrow(0, 0, taps.len());
            (
                vb.get_unchecked("dense1")?,
                Tensor::cat(&[rows("dense2")?, rows("dense2_mlp")?], 0)?,
                Tensor::cat(&[rows("bias")?, rows("bias_mlp")?], 0)?,
            )
        };
        Ok(Some(Self {
            down,
            up,
            bias,
            taps,
        }))
    }

    /// The attention's input and the residual, from the layers' `inputs` so far.
    fn forward(&self, norm: &RmsNorm, inputs: &[Tensor]) -> Result<(Tensor, Tensor)> {
        let xs = inputs
            .last()
            .ok_or_else(|| inference_tensor::Error::msg("Limite's layer has no input"))?;
        let (batch, tokens, hidden) = xs.dims3()?;
        let rows = norm.forward(xs)?.reshape((batch * tokens, hidden))?;
        let weights = rows.matmul(&self.down.t()?)?.gelu_erf()?;
        let weights = weights.matmul(&self.up.t()?)?.broadcast_add(&self.bias)?;
        let mix = |first: usize| {
            let mut mixed: Option<Tensor> = None;
            for (index, &tap) in self.taps.iter().enumerate() {
                let weight = weights
                    .narrow(1, first + index, 1)?
                    .reshape((batch, tokens, 1))?;
                let tapped = inputs[tap]
                    .to_device(weight.device())?
                    .broadcast_mul(&weight)?;
                mixed = Some(match mixed {
                    Some(mixed) => (mixed + tapped)?,
                    None => tapped,
                });
            }
            mixed.ok_or_else(|| inference_tensor::Error::msg("Limite's layer reads no other"))
        };
        Ok((mix(0)?, mix(self.taps.len())?))
    }
}

struct Layer {
    attention: Attention,
    taps: Option<TapMix>,
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    down_scale: f64,
    attn_residual_scale: f64,
    mlp_residual_scale: f64,
    // weightless
    norm: RmsNorm,
}

struct LayerLoad<'a> {
    cfg: &'a LimiteConfig,
    mapper: &'a (dyn DeviceMapper + Send + Sync),
    loading_isq: bool,
    // `model`, whose tensors of the mix every layer reads
    vb: &'a ShardedVarBuilder,
}

impl LayerLoad<'_> {
    fn layer(
        &self,
        layer: usize,
        rotary: Option<Arc<RotaryEmbedding>>,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Layer> {
        let cfg = self.cfg;
        let (hidden, head_dim) = (cfg.hidden_size, cfg.head_dim);
        let (heads, kv_heads) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        let vb = self.vb.pp("layers").pp(layer);
        let plain = self.mapper.set_device(layer, vb.clone(), false);
        let projections = self.mapper.set_device(layer, vb, self.loading_isq);
        let linear = |input, output, vb| {
            inference_quant::linear_no_bias(input, output, &cfg.quantization_config, vb)
        };
        let (attn, attn_plain) = (projections.pp("self_attn"), plain.pp("self_attn"));
        let unit = |size| {
            let ones = Tensor::ones(size, plain.dtype(), plain.device())?;
            RmsNorm::from_w(ones, NORM_EPS)
        };
        let xsa_share = if attn_plain.contains_tensor(XSA_SHARE) {
            Some(attn_plain.get_with_hints_dtype(
                heads,
                XSA_SHARE,
                Default::default(),
                DType::F32,
            )?)
        } else if cfg.has_xsa(layer) && attn_plain.contains_tensor(XSA_ALPHA) {
            let alpha = attn_plain.get_with_hints_dtype(
                heads,
                XSA_ALPHA,
                Default::default(),
                DType::F32,
            )?;
            Some(alpha.tanh()?)
        } else {
            None
        };
        let window = cfg.layer_windows()[layer];
        let attention = Attention {
            q_proj: linear(hidden, heads * head_dim, attn.pp("q_proj"))?,
            k_proj: linear(hidden, kv_heads * head_dim, attn.pp("k_proj"))?,
            v_proj: linear(hidden, kv_heads * head_dim, attn.pp("v_proj"))?,
            o_proj: linear(heads * head_dim, hidden, attn.pp("o_proj"))?,
            qkv_scale: scalar(&attn_plain, PROJECTION_SCALE)?,
            o_scale: scalar(&attn_plain, "o_scale")?
                * scalar(&plain, "post_lambda_attn")?
                * cfg.attn_gate_scale,
            qk_norm: unit(head_dim)?,
            head_gate: HeadGate::new(&attn_plain, HEAD_GATE, heads)?,
            value_gate: HeadGate::new(&attn_plain, VALUE_GATE, kv_heads)?,
            xsa_share: xsa_share.map(|share| share.unsqueeze(1)).transpose()?,
            xsa_eps: cfg.xsa_normalize_eps,
            rotary,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: heads / kv_heads,
                softcap: None,
                softmax_scale: cfg.attention_softmax_scale as f32,
                sliding_window: window,
                sinks: None,
                chunk: None,
            },
            num_heads: heads,
            num_kv_heads: kv_heads,
            head_dim,
        };
        let mlp = projections.pp("mlp");
        let ff = cfg.intermediate_size;
        Ok(Layer {
            attention,
            taps: TapMix::new(
                cfg,
                layer,
                &self.mapper.set_device(layer, self.vb.clone(), false),
            )?,
            gate_proj: linear(hidden, ff, mlp.pp("gate_proj"))?,
            up_proj: linear(hidden, ff, mlp.pp("up_proj"))?,
            down_proj: linear(ff, hidden, mlp.pp("down_proj"))?,
            down_scale: scalar(&plain, "post_lambda_mlp")?,
            attn_residual_scale: scalar(&plain, "resid_lambda_attn")?,
            mlp_residual_scale: scalar(&plain, "resid_lambda_mlp")?,
            norm: unit(hidden)?,
        })
    }
}

pub struct LimiteModel {
    embed_tokens: Arc<dyn QuantMethod>,
    value_embeds: Arc<dyn QuantMethod>,
    layers: Vec<Layer>,
    // the layers' inputs that later ones read
    tapped: HashSet<usize>,
    norm: RmsNorm,
    layer_windows: Vec<Option<usize>>,
    // whether the weights had the config's factors in them
    folded: bool,
    cache: EitherCache,
    device: Device,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    cfg: LimiteConfig,
    metadata: ModelConfigMetadata,
    dtype: DType,
}

impl LimiteModel {
    pub fn new(
        cfg: &LimiteConfig,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        cfg.validate()?;
        let mapper = normal_loading_metadata.mapper;
        let real_device = normal_loading_metadata.real_device;
        let loading_isq = normal_loading_metadata.loading_isq;
        let dtype = vb.dtype();
        let vb = vb.pp("model");
        let first = vb.pp("layers").pp(0).pp("self_attn");
        let folded = !first.contains_tensor(PROJECTION_SCALE);
        let cfg = &match folded {
            true => cfg.folded(),
            false => cfg.clone(),
        };
        let vb_plain = mapper.set_nm_device(vb.clone(), false);
        // tied to the head, which is quantized
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb.pp("embed_tokens"), loading_isq),
            &cfg.quantization_config,
        )?;
        let value_embeds = embedding(
            cfg.vocab_size,
            cfg.num_key_value_heads * cfg.head_dim,
            vb_plain.pp("value_embeds"),
            &cfg.quantization_config,
        )?;

        let device_of = |layer| mapper.device_for(layer, false).unwrap_or(&real_device);
        let layer_windows = cfg.layer_windows();
        let mut ropes: HashMap<DeviceLocation, Arc<RotaryEmbedding>> = HashMap::new();
        for layer in 0..cfg.num_hidden_layers {
            let device = device_of(layer);
            if let std::collections::hash_map::Entry::Vacant(entry) = ropes.entry(device.location())
            {
                entry.insert(Arc::new(RotaryEmbedding::from_inv_freq(
                    cfg.inv_freq(),
                    cfg.max_position_embeddings,
                    device,
                    is_gptx,
                    dtype,
                )?));
            }
        }
        let load = LayerLoad {
            cfg,
            mapper: &*mapper,
            loading_isq,
            vb: &vb,
        };
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer| {
            let device = device_of(layer);
            let rotary = layer_windows[layer].map(|_| ropes[&device.location()].clone());
            let paged_attn = match attention_mechanism {
                AttentionImplementation::Eager => None,
                AttentionImplementation::PagedAttention => Some(PagedAttention::new(device)?),
            };
            load.layer(layer, rotary, paged_attn)
        })?;
        let cache_types = layer_windows.iter().map(|&window| match window {
            Some(window) => NormalCacheType::SlidingWindow { window },
            None => NormalCacheType::Normal {
                max_seq_len: cfg.max_position_embeddings,
            },
        });
        let ones = Tensor::ones(cfg.hidden_size, dtype, vb_plain.device())?;
        Ok(Self {
            embed_tokens,
            value_embeds,
            tapped: cfg.mudd_tap_idx.values().flatten().copied().collect(),
            layers,
            norm: RmsNorm::from_w(ones, NORM_EPS)?,
            cache: EitherCache::Normal(NormalCache::from_types(cache_types.collect())),
            layer_windows,
            folded,
            device: real_device,
            mapper,
            cfg: cfg.clone(),
            metadata: cfg.metadata(),
            dtype,
        })
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let (batch, tokens) = input_ids.dims2()?;
        let xs = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        let mut xs = self.norm.forward(&xs)?;
        let value_embeds = self
            .value_embeds
            .embedding_forward(input_ids, self.dtype)?
            .reshape((
                batch,
                tokens,
                self.cfg.num_key_value_heads,
                self.cfg.head_dim,
            ))?;
        let mut value_embeds = (value_embeds * self.cfg.ve_gate_scale)?;

        let cache = &mut self.cache.normal().0;
        // later chunks attend through the paged cache, so only the first needs a mask
        let masked = ctx.is_first_prompt_chunk();
        let mask = |sliding_window| {
            let mask = match masked {
                true => CausalMasker.make_causal_mask(
                    input_ids,
                    &ctx.mask_cache(cache),
                    self.dtype,
                    &CausalMaskConfig {
                        sliding_window,
                        ..Default::default()
                    },
                )?,
                false => AttentionMask::None,
            };
            DeviceMappedMask::new(mask, &*self.mapper)
        };
        let full_mask = mask(None)?;
        let sliding_mask = mask(Some(self.cfg.sliding_window + 1))?;

        // every layer's input, an empty one where nothing reads it
        let mut inputs: Vec<Tensor> = Vec::with_capacity(self.layers.len());
        let unread = Tensor::zeros(0, self.dtype, &Device::Cpu)?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            xs = self.mapper.map(xs, layer_idx)?;
            value_embeds = value_embeds.to_device(xs.device())?;
            if let Some(last) = inputs.last_mut()
                && !self.tapped.contains(&(layer_idx - 1))
            {
                *last = unread.clone();
            }
            inputs.push(xs.clone());
            let (attended, residual) = match &layer.taps {
                Some(taps) => taps.forward(&layer.norm, &inputs)?,
                None => (xs.clone(), xs),
            };
            let mask = match self.layer_windows[layer_idx] {
                Some(_) => &sliding_mask,
                None => &full_mask,
            };
            let mask = mask.get(attended.device());
            let out = layer.attention.forward(
                &layer.norm.forward(&attended)?,
                &value_embeds,
                &mask,
                &mut cache[layer_idx],
                ctx,
                layer_idx,
            )?;
            let residual = ((residual * layer.attn_residual_scale)? + out)?;
            let normed = layer.norm.forward(&residual)?;
            let gate = layer.gate_proj.forward(&normed)?.silu()?;
            let out = layer
                .down_proj
                .forward(&(gate * layer.up_proj.forward(&normed)?)?)?;
            xs = ((residual * layer.mlp_residual_scale)? + (out * layer.down_scale)?)?;
        }

        let xs = self.mapper.cast_nm_device(&xs, false)?;
        let hidden = ctx.logits(&self.norm.forward(&xs)?)?;
        ctx.lm_head_scoring_with(&*self.embed_tokens, &hidden, &|logits| {
            let Some(cap) = &self.cfg.softcap_logits else {
                return Ok(logits);
            };
            let logits = logits.to_dtype(DType::F32)?;
            sigmoid(&((logits + cap.shift)? / cap.temperature)?)? * cap.scale
        })
    }
}

impl IsqModel for LimiteModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
        uvb_m.pp("value_embeds").add(&self.value_embeds);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb = uvb_m.pp("layers").pp(layer_idx);
            let uvb_attn = uvb.pp("self_attn");
            let attention = &layer.attention;
            let scalar = |value: f64| Tensor::new(&[value as f32], &Device::Cpu);
            // the config's own factor is applied again on loading
            let o_scale = attention.o_scale / self.cfg.attn_gate_scale;
            for (uvb, name, value) in [
                (&uvb_attn, "o_scale", o_scale),
                (&uvb, "post_lambda_mlp", layer.down_scale),
                (&uvb, "resid_lambda_attn", layer.attn_residual_scale),
                (&uvb, "resid_lambda_mlp", layer.mlp_residual_scale),
            ] {
                if let Ok(value) = scalar(value) {
                    uvb.add_tensor(name, value);
                }
            }
            if !self.folded
                && let Ok(value) = scalar(attention.qkv_scale)
            {
                uvb_attn.add_tensor(PROJECTION_SCALE, value);
            }
            for (name, gate) in [
                (HEAD_GATE, &attention.head_gate),
                (VALUE_GATE, &attention.value_gate),
            ] {
                if let Some(gate) = gate {
                    uvb_attn.add_tensor(name, gate.weight.clone());
                }
            }
            if let Some(Ok(share)) = attention.xsa_share.as_ref().map(|share| share.squeeze(1)) {
                uvb_attn.add_tensor(XSA_SHARE, share);
            }
            if let Some(taps) = &layer.taps {
                uvb.pp(TAPS_DOWN).add_tensor("weight", taps.down.clone());
                uvb.pp(TAPS_UP).add_tensor("weight", taps.up.clone());
                uvb.pp(TAPS_UP).add_tensor("bias", taps.bias.clone());
            }
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for LimiteModel {}
impl SpeculativeTargetMixin for LimiteModel {}

impl NormalModel for LimiteModel {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward(input_ids, ctx)
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn max_seq_len(&self) -> usize {
        self.cfg.max_position_embeddings
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.metadata
    }

    fn supports_packed_prefill(&self) -> bool {
        true
    }

    fn supports_decode_graphs(&self) -> bool {
        true
    }
}
