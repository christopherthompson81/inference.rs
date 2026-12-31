//! Quark (`QuarkForCausalLM`): sliding-window attention mixed feature by feature with LFM2's short convolution, a
//! full-attention layer every few, and in every layer after the first a gated residual of the first one's values.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, StoredPart};
use inference_tensor::{DType, Device, DeviceLocation, Module, Result, Tensor, nn::ops::sigmoid};
use serde::Serialize;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, SdpaParams},
    device_map::{DeviceMappedMask, DeviceMapper},
    gdn::RecurrentBatchKind,
    kv_cache::{
        EitherCache, HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, KvCache,
        RecurrentLayerConfig, RecurrentStateSpec,
    },
    layers::{
        Activation, CausalMasker, RmsNorm, RotaryEmbedding, Sdpa, embedding,
        masker::{CausalMaskConfig, PastKvLenCache},
    },
    lfm2::{ShortConv, ShortConvShape},
    model::{ForwardMaskCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, KvCacheLayout, ModelConfigLike, ModelConfigMetadata,
        PagedAttention, PagedAttentionInputMetadata,
    },
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
};

const YARN: &str = "yarn";
const ORIGINAL_MAX_POSITIONS: usize = 1_048_576;
// a GGUF's divisors of the full-attention layers' frequencies
const ROPE_FREQS: &str = "rope_freqs.weight";
// the attention's share of the mix: the checkpoint has its logit, as `MIX`
const MIX_SHARE: &str = "mix_share";
const MIX: &str = "mix";
const SINK: &str = "sink";
const VALUE_GATE: &str = "mgvr.w_z";
const VALUE_MIX: &str = "mgvr.lam";
const STORED_PARTS: [StoredPart; 5] = [
    half("k_proj", "kv_proj", 0),
    half("v_proj", "kv_proj", 1),
    half("gate_proj", "w_gate_up", 0),
    half("up_proj", "w_gate_up", 1),
    StoredPart::whole("down_proj", "w_down"),
];

const fn half(module: &'static str, within: &'static str, index: usize) -> StoredPart {
    StoredPart {
        module,
        within,
        index,
        of: 2,
        runs: 1,
    }
}

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_theta_local, 10_000.0);
serde_default_fn!(bool, default_tied, true);

/// The full-attention layers' YaRN, whose ramp runs over the rotations a frequency makes, not over its index.
#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct QuarkYarn {
    #[serde(alias = "type")]
    pub rope_type: Option<String>,
    pub factor: Option<f64>,
    pub original_max_position_embeddings: Option<usize>,
    pub beta_fast: Option<f64>,
    pub beta_slow: Option<f64>,
    pub mscale: Option<f64>,
}

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct QuarkConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    /// The full-attention layers'.
    pub num_key_value_heads: usize,
    pub num_local_key_value_heads: usize,
    pub head_dim: usize,
    pub global_every: usize,
    pub sliding_window: usize,
    pub conv_kernel_size: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub rope_theta_global: f64,
    #[serde(default = "default_theta_local")]
    pub rope_theta_local: f64,
    pub partial_rotary_factor: Option<f64>,
    pub partial_rotary_factor_local: Option<f64>,
    pub rope_scaling: Option<QuarkYarn>,
    pub rope_parameters: Option<QuarkYarn>,
    /// What a GGUF scales the full-attention layers' cosines and sines by.
    pub rope_attn_factor: Option<f64>,
    #[serde(default = "default_tied")]
    pub tie_word_embeddings: bool,
    pub quantization_config: Option<QuantizedConfig>,
}

/// The full-attention layers' frequencies and the scale of their cosines and sines.
struct GlobalRope {
    inv_freq: Vec<f32>,
    attn_factor: f64,
}

impl QuarkConfig {
    pub fn is_global(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.global_every)
    }

    pub fn kv_heads(&self, layer: usize) -> usize {
        match self.is_global(layer) {
            true => self.num_key_value_heads,
            false => self.num_local_key_value_heads,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let whole = |factor: Option<f64>| factor.is_none_or(|factor| (factor - 1.0).abs() < 1e-9);
        if !whole(self.partial_rotary_factor) || !whole(self.partial_rotary_factor_local) {
            inference_tensor::bail!("Quark with a partial RoPE is not supported");
        }
        if !self.tie_word_embeddings {
            inference_tensor::bail!("Quark with its own output embeddings is not supported");
        }
        if self.global_every == 0 || self.conv_kernel_size == 0 {
            inference_tensor::bail!("Quark needs `global_every` and `conv_kernel_size` above 0");
        }
        Ok(())
    }

    fn yarn(&self) -> Option<&QuarkYarn> {
        self.rope_scaling
            .as_ref()
            .or(self.rope_parameters.as_ref())
            .filter(|yarn| {
                yarn.rope_type.as_deref().unwrap_or(YARN) == YARN
                    && yarn.factor.unwrap_or(1.0) > 1.0
            })
    }

    fn frequencies(&self, theta: f64) -> impl Iterator<Item = f64> + '_ {
        let head_dim = self.head_dim as f64;
        (0..self.head_dim / 2).map(move |pair| theta.powf(-((2 * pair) as f64) / head_dim))
    }

    fn global_rope(&self, divisors: Option<&[f32]>) -> GlobalRope {
        let plain = self.frequencies(self.rope_theta_global);
        let yarn = self.yarn();
        let yarn_scale = yarn.map_or(1.0, |yarn| {
            (0.1 * yarn.factor.unwrap_or(1.0).ln() + 1.0) * yarn.mscale.unwrap_or(1.0)
        });
        if let Some(divisors) = divisors {
            return GlobalRope {
                inv_freq: plain
                    .zip(divisors)
                    .map(|(freq, &by)| (freq / f64::from(by)) as f32)
                    .collect(),
                attn_factor: self.rope_attn_factor.unwrap_or(yarn_scale),
            };
        }
        let Some(yarn) = yarn else {
            return GlobalRope {
                inv_freq: plain.map(|freq| freq as f32).collect(),
                attn_factor: 1.0,
            };
        };
        let factor = yarn.factor.unwrap_or(1.0);
        let original = yarn
            .original_max_position_embeddings
            .unwrap_or(ORIGINAL_MAX_POSITIONS) as f64;
        let fast = yarn.beta_fast.unwrap_or(32.0);
        let slow = yarn.beta_slow.unwrap_or(1.0);
        let scaled = plain.map(|freq| {
            let rotations = original * freq / std::f64::consts::TAU;
            let kept = if fast > slow {
                ((rotations - slow) / (fast - slow)).clamp(0.0, 1.0)
            } else {
                f64::from(u8::from(rotations >= fast))
            };
            ((1.0 - kept) * freq / factor + kept * freq) as f32
        });
        GlobalRope {
            inv_freq: scaled.collect(),
            attn_factor: yarn_scale,
        }
    }

    fn local_layers(&self) -> usize {
        (0..self.num_hidden_layers)
            .filter(|&layer| !self.is_global(layer))
            .count()
    }

    /// What each layer's weights take, the linears packed by `pack`.
    pub fn layer_sizes_in_bytes(
        &self,
        dtype: DType,
        pack: inference_quant::PackFactor,
    ) -> Vec<usize> {
        let (hidden, heads) = (self.hidden_size, self.num_attention_heads);
        let elems = |layer| {
            let (global, kv_heads) = (self.is_global(layer), self.kv_heads(layer));
            let mut linears = 2 * hidden * (heads + kv_heads) * self.head_dim
                + 3 * hidden * self.intermediate_size;
            let mut rest = 4 * hidden + 2 * self.head_dim;
            if !global {
                linears += 4 * hidden * hidden;
                rest += heads + hidden + hidden * self.conv_kernel_size;
            }
            if layer > 0 {
                let first = self.kv_heads(0);
                rest += kv_heads * (1 + first) * hidden + kv_heads * first;
            }
            linears / pack + rest
        };
        (0..self.num_hidden_layers)
            .map(|layer| elems(layer) * dtype.size_in_bytes())
            .collect()
    }

    pub fn metadata(&self) -> ModelConfigMetadata {
        ModelConfigMetadata {
            max_seq_len: self.max_position_embeddings,
            num_layers: self.num_hidden_layers,
            hidden_size: self.hidden_size,
            num_kv_heads: self.num_key_value_heads,
            num_attn_heads: self.num_attention_heads,
            sliding_window: Some(self.sliding_window),
            k_head_dim: self.head_dim,
            v_head_dim: self.head_dim,
            kv_cache_layout: KvCacheLayout::Standard,
        }
    }
}

impl ModelConfigLike for QuarkConfig {
    fn max_seq_len(&self) -> usize {
        self.max_position_embeddings
    }
    fn num_layers(&self) -> usize {
        self.num_hidden_layers
    }
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads
    }
    fn num_attn_heads(&self) -> usize {
        self.num_attention_heads
    }
    fn k_head_dim(&self) -> usize {
        self.head_dim
    }
    fn v_head_dim(&self) -> usize {
        self.head_dim
    }
    fn num_kv_heads_for_layer(&self, layer_idx: usize) -> usize {
        self.kv_heads(layer_idx)
    }
    fn layer_kv_cache_elements_per_token(&self, layer_idx: usize) -> Option<usize> {
        Some(2 * self.kv_heads(layer_idx) * self.head_dim)
    }
    fn recurrent_state_bytes_per_sequence(&self) -> usize {
        self.local_layers() * self.hidden_size * self.conv_kernel_size * DType::F32.size_in_bytes()
    }
}

/// Mixes the first layer's values into a later layer's, token by token.
struct ValueResidual {
    // `[kv heads * (1 + the first layer's), hidden]`: a gate for each head, then its weights of the first layer's
    w_z: Tensor,
    // `[kv heads, the first layer's]`
    lam: Tensor,
}

impl ValueResidual {
    fn new(cfg: &QuarkConfig, layer: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let (heads, first) = (cfg.kv_heads(layer), cfg.kv_heads(0));
        Ok(Self {
            w_z: vb.get((heads * (1 + first), cfg.hidden_size), VALUE_GATE)?,
            lam: vb.get((heads, first), VALUE_MIX)?,
        })
    }

    /// `v` and `first` as `[batch, tokens, heads, head_dim]`.
    fn forward(&self, x: &Tensor, v: &Tensor, first: &Tensor) -> Result<Tensor> {
        let (batch, tokens, hidden) = x.dims3()?;
        let (heads, first_heads) = self.lam.dims2()?;
        let rows = batch * tokens;
        let scale = 1.0 / (hidden as f64).sqrt();
        let z = (x.reshape((rows, hidden))?.matmul(&self.w_z.t()?)? * scale)?;
        let gate = (sigmoid(&z.narrow(1, 0, heads)?)? * 2.0)?;
        let mix = z
            .narrow(1, heads, heads * first_heads)?
            .contiguous()?
            .reshape((rows, heads, first_heads))?
            .tanh()?
            .broadcast_add(&self.lam)?;
        let first = first.reshape((rows, first_heads, ()))?;
        let mixed = mix.matmul(&first)?.reshape(v.shape())?;
        v.broadcast_mul(&gate.reshape((batch, tokens, heads, 1))?)? + mixed
    }
}

struct Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    value_residual: Option<ValueResidual>,
    rotary: Arc<RotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

/// What every layer of a pass reads.
struct Pass<'a, 'b> {
    ctx: &'a mut ModelForwardContext<'b>,
    // the first layer's values, once it has run
    first_values: Option<Tensor>,
}

impl Attention {
    fn forward(
        &self,
        x: &Tensor,
        mask: &AttentionMask,
        kv_cache: &mut KvCache,
        pass: &mut Pass<'_, '_>,
        layer_idx: usize,
    ) -> Result<Tensor> {
        let (batch, tokens, _) = x.dims3()?;
        let (q, k, v) =
            crate::ops::qkv_projections(x, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        let heads = |xs: Tensor, heads| xs.reshape((batch, tokens, heads, self.head_dim));
        let mut v = heads(v, self.num_kv_heads)?;
        match (&self.value_residual, &pass.first_values) {
            (Some(residual), Some(first)) => {
                v = residual.forward(x, &v, &first.to_device(v.device())?)?;
            }
            (None, _) => pass.first_values = Some(v.clone()),
            (Some(_), None) => inference_tensor::bail!("Quark's first layer has not run"),
        }
        let q = heads(q, self.num_heads)?.transpose(1, 2)?;
        let k = heads(k, self.num_kv_heads)?.transpose(1, 2)?;
        let v = v.transpose(1, 2)?;

        let ctx = &mut *pass.ctx;
        let positions = ctx
            .text_positions(q.device(), tokens)?
            .ok_or_else(|| inference_tensor::Error::msg("missing RoPE positions"))?;
        let (q, k) = self.rotary.forward_qk_norm(
            &q,
            &k,
            self.q_norm.weight(),
            self.k_norm.weight(),
            self.q_norm.eps(),
            self.k_norm.eps(),
            positions,
        )?;

        let flash_params = Some(ctx.flash_params());
        let y = match &self.paged_attn {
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
        let y = match mask {
            AttentionMask::None => y,
            _ => y.transpose(1, 2)?,
        };
        self.o_proj.forward(&y.reshape((batch, tokens, ()))?)
    }
}

/// A sliding layer's convolution and the attention's share of the two, `[hidden]`.
struct LocalMix {
    conv: ShortConv,
    share: Tensor,
}

struct Mlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = Activation::Relu2.forward(&self.gate_proj.forward(xs)?)?;
        self.down_proj.forward(&(gate * self.up_proj.forward(xs)?)?)
    }
}

struct Layer {
    norm_mix: RmsNorm,
    post_mix: RmsNorm,
    norm_mlp: RmsNorm,
    post_mlp: RmsNorm,
    attention: Attention,
    local: Option<LocalMix>,
    mlp: Mlp,
}

/// `residual` as the mean, root-mean-square-wise, of the `writes - 1` before it, with `out` the next.
fn write(residual: &Tensor, out: &Tensor, writes: usize) -> Result<Tensor> {
    let writes = writes as f64;
    (residual * ((writes - 1.0) / writes).sqrt())? + (out * (1.0 / writes).sqrt())?
}

struct LayerLoad<'a> {
    cfg: &'a QuarkConfig,
    mapper: &'a (dyn DeviceMapper + Send + Sync),
    loading_isq: bool,
}

impl LayerLoad<'_> {
    fn layer(
        &self,
        layer: usize,
        vb: &ShardedVarBuilder,
        rotary: Arc<RotaryEmbedding>,
        attn_factor: f64,
        paged_attn: Option<PagedAttention>,
    ) -> Result<Layer> {
        let cfg = self.cfg;
        let (hidden, head_dim) = (cfg.hidden_size, cfg.head_dim);
        let global = cfg.is_global(layer);
        let mixer = |vb: ShardedVarBuilder| match global {
            true => vb.pp("mixer"),
            false => vb.pp("mixer").pp("swa"),
        };
        let plain = self.mapper.set_device(layer, vb.clone(), false);
        let projections = self.mapper.set_device(layer, vb.clone(), self.loading_isq);
        let linear = |input, output, vb| {
            inference_quant::linear_no_bias(input, output, &cfg.quantization_config, vb)
        };
        let norm = |name: &str| RmsNorm::new(hidden, cfg.rms_norm_eps, plain.pp(name));
        let (attn, attn_plain) = (mixer(projections.clone()), mixer(plain.clone()));
        let (heads, kv_heads) = (cfg.num_attention_heads, cfg.kv_heads(layer));
        let head_norm = |name: &str| RmsNorm::new(head_dim, cfg.rms_norm_eps, attn_plain.pp(name));
        let attention = Attention {
            q_proj: linear(hidden, heads * head_dim, attn.pp("q_proj"))?,
            k_proj: linear(hidden, kv_heads * head_dim, attn.pp("k_proj"))?,
            v_proj: linear(hidden, kv_heads * head_dim, attn.pp("v_proj"))?,
            o_proj: linear(heads * head_dim, hidden, attn.pp("o_proj"))?,
            q_norm: head_norm("q_norm")?,
            k_norm: head_norm("k_norm")?,
            value_residual: (layer > 0)
                .then(|| ValueResidual::new(cfg, layer, &attn_plain))
                .transpose()?,
            rotary,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: heads / kv_heads,
                softcap: None,
                // the cosines' and sines' scale, once from the queries and once from the keys
                softmax_scale: (attn_factor * attn_factor / (head_dim as f64).sqrt()) as f32,
                sliding_window: (!global).then_some(cfg.sliding_window),
                sinks: (!global).then(|| attn_plain.get(heads, SINK)).transpose()?,
                chunk: None,
            },
            num_heads: heads,
            num_kv_heads: kv_heads,
            head_dim,
        };
        let local = (!global)
            .then(|| -> Result<LocalMix> {
                let vb = plain.pp("mixer");
                let share = match vb.contains_tensor(MIX_SHARE) {
                    true => vb.get(hidden, MIX_SHARE)?,
                    false => sigmoid(&vb.get(hidden, MIX)?)?,
                };
                let shape = ShortConvShape {
                    hidden_size: hidden,
                    l_cache: cfg.conv_kernel_size,
                    bias: false,
                    quantization: &cfg.quantization_config,
                };
                let conv = ShortConv::new(
                    &shape,
                    projections.pp("mixer").pp("conv"),
                    vb.pp("conv").pp("conv"),
                )?;
                Ok(LocalMix { conv, share })
            })
            .transpose()?;
        let mlp = projections.pp("mlp");
        Ok(Layer {
            norm_mix: norm("norm_mix")?,
            post_mix: norm("post_mix")?,
            norm_mlp: norm("norm_mlp")?,
            post_mlp: norm("post_mlp")?,
            attention,
            local,
            mlp: Mlp {
                gate_proj: linear(hidden, cfg.intermediate_size, mlp.pp("gate_proj"))?,
                up_proj: linear(hidden, cfg.intermediate_size, mlp.pp("up_proj"))?,
                down_proj: linear(cfg.intermediate_size, hidden, mlp.pp("down_proj"))?,
            },
        })
    }
}

pub struct QuarkModel {
    embed_tokens: Arc<dyn QuantMethod>,
    norm_emb: RmsNorm,
    layers: Vec<Layer>,
    // each layer's slot of convolution state, past the layers' own
    conv_slots: Vec<Option<usize>>,
    norm: RmsNorm,
    rope_freqs: Option<Tensor>,
    cache: EitherCache,
    device: Device,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    cfg: QuarkConfig,
    metadata: ModelConfigMetadata,
    dtype: DType,
}

impl QuarkModel {
    pub fn new(
        cfg: &QuarkConfig,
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
        let vb = vb.pp("model").with_stored_parts(&STORED_PARTS);
        let vb_plain = mapper.set_nm_device(vb.clone(), false);

        // tied to the head, which is quantized
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            mapper.set_nm_device(vb.pp("embed_tokens"), loading_isq),
            &cfg.quantization_config,
        )?;
        let rope_freqs = vb
            .contains_tensor(ROPE_FREQS)
            .then(|| vb.get_unchecked_dtype(ROPE_FREQS, DType::F32))
            .transpose()?;
        let divisors = rope_freqs
            .as_ref()
            .map(Tensor::to_vec1::<f32>)
            .transpose()?;
        let global_rope = cfg.global_rope(divisors.as_deref());
        let local_freqs = cfg
            .frequencies(cfg.rope_theta_local)
            .map(|freq| freq as f32)
            .collect::<Vec<_>>();
        let device_of = |layer| mapper.device_for(layer, false).unwrap_or(&real_device);
        let mut ropes: HashMap<(bool, DeviceLocation), Arc<RotaryEmbedding>> = HashMap::new();
        for layer in 0..cfg.num_hidden_layers {
            let (global, device) = (cfg.is_global(layer), device_of(layer));
            if let std::collections::hash_map::Entry::Vacant(entry) =
                ropes.entry((global, device.location()))
            {
                let freqs = match global {
                    true => &global_rope.inv_freq,
                    false => &local_freqs,
                };
                entry.insert(Arc::new(RotaryEmbedding::from_inv_freq(
                    freqs.clone(),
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
        };
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer| {
            let (global, device) = (cfg.is_global(layer), device_of(layer));
            let paged_attn = match attention_mechanism {
                AttentionImplementation::Eager => None,
                AttentionImplementation::PagedAttention => Some(PagedAttention::new(device)?),
            };
            load.layer(
                layer,
                &vb.pp("layers").pp(layer),
                ropes[&(global, device.location())].clone(),
                if global { global_rope.attn_factor } else { 1.0 },
                paged_attn,
            )
        })?;

        let mut layer_types = vec![HybridLayerType::Attention; cfg.num_hidden_layers];
        let mut layer_devices = (0..cfg.num_hidden_layers)
            .map(|layer| device_of(layer).clone())
            .collect::<Vec<_>>();
        let conv_slots = (0..cfg.num_hidden_layers)
            .map(|layer| {
                (!cfg.is_global(layer)).then(|| {
                    layer_types.push(HybridLayerType::Recurrent);
                    layer_devices.push(device_of(layer).clone());
                    layer_types.len() - 1
                })
            })
            .collect();
        let cache = HybridCache::new(
            HybridCacheConfig {
                initial_capacity: None,
                layer_types,
                max_seq_len: cfg.max_position_embeddings,
                recurrent: RecurrentLayerConfig {
                    conv_dim: cfg.hidden_size,
                    conv_width: cfg.conv_kernel_size,
                    state: RecurrentStateSpec::Opaque { dims: Vec::new() },
                    recurrent_dtype: None,
                },
                auxiliary: Vec::new(),
            },
            dtype,
            &layer_devices,
        )?;
        let norm = |name: &str| RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_plain.pp(name));
        Ok(Self {
            embed_tokens,
            norm_emb: norm("norm_emb")?,
            norm: norm("norm")?,
            layers,
            conv_slots,
            rope_freqs,
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(cache))),
            device: real_device,
            mapper,
            cfg: cfg.clone(),
            metadata: cfg.metadata(),
            dtype,
        })
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let recurrent = ctx
            .recurrent_metadata()
            .cloned()
            .ok_or_else(|| inference_tensor::Error::msg("Quark needs recurrent metadata"))?;
        let packed_query_lens = ctx
            .flash_params()
            .packed
            .then(|| {
                ctx.paged_input_metadata()
                    .and_then(|metadata| metadata.query_lens.clone())
                    .ok_or_else(|| {
                        inference_tensor::Error::msg("a packed Quark prompt needs query lengths")
                    })
            })
            .transpose()?;
        let batch_kind = recurrent.batch_kind();
        let use_existing_state =
            batch_kind == RecurrentBatchKind::Decode || !ctx.starts_sequences();

        let x = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        let mut x = self.norm_emb.forward(&x)?;
        let mut hybrid_cache = self.cache.hybrid();
        let paged_offsets = ForwardMaskCache::Paged(ctx.seqlen_offsets());
        let past = match ctx.is_paged() {
            true => &paged_offsets as &dyn PastKvLenCache,
            false => &*hybrid_cache,
        };
        // later chunks attend through the paged cache, so only the first needs a mask
        let masked = !ctx.is_paged() || ctx.is_first_prompt_chunk();
        let mask = |sliding_window| {
            let mask = match masked {
                true => CausalMasker.make_causal_mask(
                    input_ids,
                    past,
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
        let sliding_mask = mask(Some(self.cfg.sliding_window))?;

        let mut pass = Pass {
            ctx: &mut *ctx,
            first_values: None,
        };
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            x = self.mapper.map(x, layer_idx)?;
            let normed = layer.norm_mix.forward(&x)?;
            let mask = match layer.local {
                Some(_) => &sliding_mask,
                None => &full_mask,
            };
            let Some(HybridLayerCache::Attention(kv_cache)) = hybrid_cache.get_mut(layer_idx)
            else {
                inference_tensor::bail!("Quark's layer {layer_idx} has no K/V cache");
            };
            let mask = mask.get(x.device());
            let mut mixed = layer
                .attention
                .forward(&normed, &mask, kv_cache, &mut pass, layer_idx)?;

            if let (Some(local), Some(slot)) = (&layer.local, self.conv_slots[layer_idx]) {
                let indices = hybrid_cache.state_indices_for_layer(slot)?;
                let indices = indices.ok_or_else(|| {
                    inference_tensor::Error::msg("Quark's convolution has no state indices")
                })?;
                let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(slot) else {
                    inference_tensor::bail!("Quark's layer {layer_idx} has no convolution state");
                };
                let mut state = pool.gather_conv_state(&indices)?;
                let out = match packed_query_lens.as_deref() {
                    Some(lens) => local.conv.forward_packed_prefill(
                        &normed,
                        &mut state,
                        lens,
                        use_existing_state,
                    )?,
                    None => {
                        local
                            .conv
                            .forward(&normed, &mut state, batch_kind, use_existing_state)?
                    }
                };
                pool.scatter_conv_state_with_host_indices(
                    &indices,
                    recurrent.state_indices_host(),
                    &state,
                )?;
                mixed = (&out + (mixed - &out)?.broadcast_mul(&local.share)?)?;
            }

            // the normed embedding is the residual's first write, and each layer makes two
            let writes = 2 * layer_idx + 2;
            x = write(&x, &layer.post_mix.forward(&mixed)?, writes)?;
            let out = layer.mlp.forward(&layer.norm_mlp.forward(&x)?)?;
            x = write(&x, &layer.post_mlp.forward(&out)?, writes + 1)?;
        }

        let x = self.mapper.cast_nm_device(&x, false)?;
        let hidden = ctx.logits(&self.norm.forward(&x)?)?;
        ctx.lm_head_scoring(&*self.embed_tokens, &hidden, None)
    }
}

impl IsqModel for QuarkModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m.pp("embed_tokens").add(&self.embed_tokens);
        uvb_m.pp("norm_emb").add(&self.norm_emb);
        uvb_m.pp("norm").add(&self.norm);
        if let Some(divisors) = &self.rope_freqs {
            uvb_m.add_tensor(ROPE_FREQS, divisors.clone());
        }
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb = uvb_m.pp("layers").pp(layer_idx);
            for (name, norm) in [
                ("norm_mix", &layer.norm_mix),
                ("post_mix", &layer.post_mix),
                ("norm_mlp", &layer.norm_mlp),
                ("post_mlp", &layer.post_mlp),
            ] {
                uvb.pp(name).add(norm);
            }
            let uvb_mixer = uvb.pp("mixer");
            let uvb_attn = match &layer.local {
                Some(local) => {
                    uvb_mixer.add_tensor(MIX_SHARE, local.share.clone());
                    uvb_mixer.pp("conv").pp("conv").add(local.conv.conv());
                    uvb_mixer.pp("swa")
                }
                None => uvb_mixer,
            };
            let attention = &layer.attention;
            uvb_attn.pp("q_norm").add(&attention.q_norm);
            uvb_attn.pp("k_norm").add(&attention.k_norm);
            if let Some(sinks) = &attention.sdpa_params.sinks {
                uvb_attn.add_tensor(SINK, sinks.clone());
            }
            if let Some(residual) = &attention.value_residual {
                uvb_attn.add_tensor(VALUE_GATE, residual.w_z.clone());
                uvb_attn.add_tensor(VALUE_MIX, residual.lam.clone());
            }
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for QuarkModel {}
impl SpeculativeTargetMixin for QuarkModel {}

impl NormalModel for QuarkModel {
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

    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        Arc::new(self.cfg.clone())
    }

    fn supports_packed_prefill(&self) -> bool {
        true
    }

    fn supports_decode_graphs(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // the elements the tiny fixture's checkpoint has for each layer
    #[test]
    fn layer_sizes_are_the_checkpoints() -> anyhow::Result<()> {
        let config =
            include_str!("../../inference/tests/fixtures/published_tiny/quark/config.json");
        let whole = inference_quant::PackFactor::ONE;
        assert_eq!(
            QuarkConfig::from_json(config)?.layer_sizes_in_bytes(DType::U8, whole),
            [21828, 22484, 15848, 22484, 22484, 15848]
        );
        Ok(())
    }
}
