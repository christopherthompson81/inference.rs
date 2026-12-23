//! LiquidAI bidirectional LFM2 encoders & embedders
//! (`Lfm2BidirectionalModel`, `Lfm2BidirectionalForMaskedLM`):
//! hybrid non-causal GQA attention and non-causal centered short-conv (symmetric padding,
//! pads zeroed first), supporting both `model.` and `lfm2.` weight prefixes, plus an optional
//! `1_Dense` / `dense_2` projection for Embedding and ColBERT checkpoints.

use std::sync::Arc;

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    embedding::EmbeddingExtras,
    layers::{RmsNorm, contains_tensor_or_weight_source, embedding},
    model::{EmbeddingModel, IsqModel, NormalLoadingMetadata},
    paged_attention::AttentionImplementation,
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f64, default_rope_theta, 1_000_000.0);
serde_default_fn!(usize, default_conv_l_cache, 3);

#[derive(Debug, Clone, serde::Serialize, inference_json::FromJson)]
pub struct Lfm2BidirectionalConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default, rename = "conv_L_cache", alias = "conv_l_cache")]
    pub conv_l_cache: usize,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps", alias = "norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    /// Optional output projection dimension (`1_Dense` / `dense_2`, e.g. ColBERT 128).
    #[serde(default)]
    pub dense_out_dim: Option<usize>,
    #[serde(default)]
    pub quantization_config: Option<inference_quant::QuantizedConfig>,
}

impl Lfm2BidirectionalConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn effective_conv_k(&self) -> usize {
        if self.conv_l_cache == 0 {
            default_conv_l_cache()
        } else {
            self.conv_l_cache
        }
    }

    pub fn is_conv_layer(&self, layer_idx: usize) -> bool {
        self.layer_types
            .as_ref()
            .and_then(|t| t.get(layer_idx))
            .is_some_and(|s| s == "conv")
    }
}

fn apply_rope(xs: &Tensor, rope_theta: f64) -> Result<Tensor> {
    let (_, _, s, d) = xs.dims4()?;
    let half = d / 2;
    let d_f64 = f64::from(u32::try_from(d).map_err(inference_tensor::Error::wrap)?);
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let idx = f64::from(u32::try_from(i * 2).expect("head_dim fits u32"));
            #[allow(clippy::cast_possible_truncation)]
            {
                (1.0 / rope_theta.powf(idx / d_f64)) as f32
            }
        })
        .collect();
    let mut cos = Vec::with_capacity(s * half);
    let mut sin = Vec::with_capacity(s * half);
    for pos in 0..s {
        let p = f64::from(u32::try_from(pos).map_err(inference_tensor::Error::wrap)?);
        for &f in &inv_freq {
            let angle = p * f64::from(f);
            #[allow(clippy::cast_possible_truncation)]
            {
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    let cos = Tensor::from_vec(cos, (1, 1, s, half), xs.device())?.to_dtype(xs.dtype())?;
    let sin = Tensor::from_vec(sin, (1, 1, s, half), xs.device())?.to_dtype(xs.dtype())?;
    let x1 = xs.narrow(D::Minus1, 0, half)?;
    let x2 = xs.narrow(D::Minus1, half, half)?;
    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
    Tensor::cat(&[r1, r2], D::Minus1)
}

/// Non-causal centered short-conv: symmetric zero-padding over `k` taps.
struct BidirShortConv {
    in_proj: Arc<dyn QuantMethod>,
    out_proj: Arc<dyn QuantMethod>,
    taps: Vec<Tensor>,
    hidden_size: usize,
}

impl BidirShortConv {
    fn new(cfg: &Lfm2BidirectionalConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let k = cfg.effective_conv_k();
        let weight = vb.pp("conv").get((h, k), "weight")?;
        let mut taps = Vec::with_capacity(k);
        for i in 0..k {
            taps.push(weight.narrow(1, i, 1)?.squeeze(1)?);
        }
        Ok(Self {
            in_proj: ReplicatedLayer::new(
                h,
                3 * h,
                &cfg.quantization_config,
                false,
                vb.pp("in_proj"),
            )?,
            out_proj: ReplicatedLayer::new(
                h,
                h,
                &cfg.quantization_config,
                false,
                vb.pp("out_proj"),
            )?,
            taps,
            hidden_size: h,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let bcx = self.in_proj.forward(xs)?;
        let gate_b = bcx.narrow(D::Minus1, 0, self.hidden_size)?;
        let gate_c = bcx.narrow(D::Minus1, self.hidden_size, self.hidden_size)?;
        let x = bcx.narrow(D::Minus1, 2 * self.hidden_size, self.hidden_size)?;
        let bx = (gate_b * x)?;
        let bx_dtype = bx.dtype();
        let bx_device = bx.device().clone();

        let k = self.taps.len();
        let left_pad = k / 2;
        let right_pad = k - 1 - left_pad;
        let mut parts: Vec<Tensor> = Vec::with_capacity(3);
        if left_pad > 0 {
            parts.push(Tensor::zeros((b, left_pad, h), bx_dtype, &bx_device)?);
        }
        parts.push(bx);
        if right_pad > 0 {
            parts.push(Tensor::zeros((b, right_pad, h), bx_dtype, &bx_device)?);
        }
        let padded = Tensor::cat(&parts, 1)?.contiguous()?;

        let mut acc = Tensor::zeros((b, s, h), padded.dtype(), padded.device())?;
        for (i, tap) in self.taps.iter().enumerate() {
            let slice = padded.narrow(1, i, s)?;
            acc = (acc + slice.broadcast_mul(&tap.to_dtype(padded.dtype())?)?)?;
        }
        self.out_proj.forward(&(gate_c * acc)?)
    }
}

struct BidirAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    scale: f32,
}

impl BidirAttention {
    fn new(cfg: &Lfm2BidirectionalConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let nq = cfg.num_attention_heads;
        let nkv = cfg.kv_heads();
        let hd = cfg.head_dim();
        let scale_f64 =
            1.0 / f64::from(u32::try_from(hd).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            q_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                nq * hd,
                &cfg.quantization_config,
                false,
                vb.pp("q_proj"),
            )?,
            k_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                nkv * hd,
                &cfg.quantization_config,
                false,
                vb.pp("k_proj"),
            )?,
            v_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                nkv * hd,
                &cfg.quantization_config,
                false,
                vb.pp("v_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                nq * hd,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("out_proj"),
            )?,
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
            rope_theta: cfg.rope_theta,
            scale,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, s, self.num_q_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = apply_rope(&q, self.rope_theta)?.contiguous()?;
        let k = apply_rope(&k, self.rope_theta)?.contiguous()?;
        let params = SdpaParams {
            n_kv_groups: (self.num_q_heads / self.num_kv_heads).max(1),
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(
                &q,
                &k,
                &v,
                &AttentionMask::None,
                Some(&FlashParams::empty(false)),
                &params,
            )?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_q_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }
}

enum BidirMixer {
    Conv(BidirShortConv),
    Attn(BidirAttention),
}

impl BidirMixer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Conv(c) => c.forward(xs),
            Self::Attn(a) => a.forward(xs),
        }
    }
}

struct BidirLayer {
    operator_norm: RmsNorm,
    mixer: BidirMixer,
    ffn_norm: RmsNorm,
    w1: Arc<dyn QuantMethod>,
    w2: Arc<dyn QuantMethod>,
    w3: Arc<dyn QuantMethod>,
}

impl BidirLayer {
    fn new(cfg: &Lfm2BidirectionalConfig, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let mixer = if cfg.is_conv_layer(layer_idx) {
            BidirMixer::Conv(BidirShortConv::new(cfg, vb.pp("conv"))?)
        } else {
            BidirMixer::Attn(BidirAttention::new(cfg, vb.pp("self_attn"))?)
        };
        let ff = vb.pp("feed_forward");
        Ok(Self {
            operator_norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("operator_norm"))?,
            mixer,
            ffn_norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("ffn_norm"))?,
            w1: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                false,
                ff.pp("w1"),
            )?,
            w2: ReplicatedLayer::new(
                cfg.intermediate_size,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                ff.pp("w2"),
            )?,
            w3: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                false,
                ff.pp("w3"),
            )?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = (xs + self.mixer.forward(&self.operator_norm.forward(xs)?)?)?;
        let hn = self.ffn_norm.forward(&h)?;
        let mlp = self
            .w2
            .forward(&(self.w1.forward(&hn)?.silu()? * self.w3.forward(&hn)?)?)?;
        h + mlp
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("operator_norm").add(&self.operator_norm);
        uvb.pp("ffn_norm").add(&self.ffn_norm);
    }
}

pub struct Lfm2BidirectionalModel {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<BidirLayer>,
    norm: RmsNorm,
    dense_2: Option<Arc<dyn QuantMethod>>,
    dtype: DType,
    device: Device,
    root_prefix: &'static str,
}

impl Lfm2BidirectionalModel {
    pub fn new(
        cfg: &Lfm2BidirectionalConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        // Lfm2BidirectionalForMaskedLM checkpoints use `lfm2.` instead of `model.`.
        let root_prefix =
            if contains_tensor_or_weight_source(&vb.pp("lfm2").pp("embed_tokens"), "weight") {
                "lfm2"
            } else {
                "model"
            };
        let vb_m = vb.pp(root_prefix);
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            vb_m.pp("embed_tokens"),
            &cfg.quantization_config,
        )?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(BidirLayer::new(cfg, i, vb_m.pp("layers").pp(i))?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("embedding_norm"))?;
        let dense_2 = match cfg.dense_out_dim {
            Some(out_dim) if contains_tensor_or_weight_source(&vb.pp("dense_2"), "weight") => {
                Some(ReplicatedLayer::new(
                    cfg.hidden_size,
                    out_dim,
                    &cfg.quantization_config,
                    false,
                    vb.pp("dense_2"),
                )?)
            }
            _ => None,
        };
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            dense_2,
            dtype: vb.dtype(),
            device: normal_loading_metadata.real_device,
            root_prefix,
        })
    }

    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut xs = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        for layer in &self.layers {
            xs = layer.forward(&xs)?;
        }
        let xs = self.norm.forward(&xs)?;
        match &self.dense_2 {
            Some(proj) => proj.forward(&xs),
            None => Ok(xs),
        }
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
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp(self.root_prefix);
        uvb_m.pp("embedding_norm").add(&self.norm);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb_m.pp("layers").pp(i));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for Lfm2BidirectionalModel {}
