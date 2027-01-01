//! Qwen3-VL-8B text encoder backbone for Ideogram 4.6.
//!
//! Runs the causal text decoder (no vision tower) and taps 13 intermediate decoder layer outputs
//! `(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)` before the final norm, interleaving them
//! across the feature dimension: `(13, B, L, H) -> permute(1, 2, 3, 0) -> (B, L, H * 13)`.
//!
//! Supports both Diffusers (`language_model.*`, BF16) and ComfyUI (`model.*`, BF16 or
//! `comfy_quant` INT8-convrot, including INT8-convrot `embed_tokens`).

use inference_nn::attention::{AttentionMask, Sdpa, SdpaParams};
use inference_nn::layers::RmsNorm;
use inference_quant::{IsqType, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use crate::ltx2::{LtxLinear, apply_convrot_2d, parse_convrot_groupsize};

pub const QWEN3_VL_ACTIVATION_LAYERS: [usize; 13] =
    [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct TextEncoderConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
}

fn default_vocab_size() -> usize {
    151_936
}
fn default_hidden_size() -> usize {
    4096
}
fn default_intermediate_size() -> usize {
    12_288
}
fn default_num_hidden_layers() -> usize {
    36
}
fn default_num_attention_heads() -> usize {
    32
}
fn default_num_key_value_heads() -> usize {
    8
}
fn default_head_dim() -> usize {
    128
}
fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_rope_theta() -> f64 {
    5_000_000.0
}

impl Default for TextEncoderConfig {
    fn default() -> Self {
        Self {
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            num_hidden_layers: default_num_hidden_layers(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: default_num_key_value_heads(),
            head_dim: default_head_dim(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
        }
    }
}

impl TextEncoderConfig {
    /// Parses either a nested `{"text_config": {...}}` Qwen3-VL config or a flat text config.
    pub fn from_qwen3vl_json(json: &str) -> Result<Self> {
        let val: serde_json::Value =
            serde_json::from_str(json).map_err(inference_tensor::Error::msg)?;
        let target = val.get("text_config").unwrap_or(&val);
        serde_json::from_value(target.clone()).map_err(inference_tensor::Error::msg)
    }

    /// Indices of decoder layers tapped for Ideogram 4.6 conditioning.
    pub fn tap_layers(&self) -> Vec<usize> {
        if self.num_hidden_layers >= 36 {
            QWEN3_VL_ACTIVATION_LAYERS.to_vec()
        } else {
            (0..self.num_hidden_layers).collect()
        }
    }
}

enum EmbedTokens {
    Dense(Tensor),
    ComfyInt8 {
        weight_u8: Tensor,
        scale: Tensor,
        convrot_gs: Option<usize>,
        dtype: DType,
    },
}

impl EmbedTokens {
    fn load(vocab: usize, hidden: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let dtype = vb.dtype();
        if vb.contains_tensor("weight_scale") {
            let weight_u8 =
                vb.get_with_hints_dtype((vocab, hidden), "weight", Default::default(), DType::U8)?;
            let scale = vb
                .get_with_hints_dtype((vocab, 1), "weight_scale", Default::default(), DType::F32)
                .or_else(|_| {
                    vb.get_with_hints_dtype(
                        (vocab,),
                        "weight_scale",
                        Default::default(),
                        DType::F32,
                    )?
                    .reshape((vocab, 1))
                })?;
            let convrot_gs = parse_convrot_groupsize(&vb);
            Ok(Self::ComfyInt8 {
                weight_u8,
                scale,
                convrot_gs,
                dtype,
            })
        } else {
            let weight = vb.get((vocab, hidden), "weight")?.to_dtype(dtype)?;
            Ok(Self::Dense(weight))
        }
    }

    fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        let (b, l) = ids.dims2()?;
        let flat = ids.reshape((b * l,))?;
        match self {
            Self::Dense(w) => {
                let h = w.dim(1)?;
                w.index_select(&flat, 0)?.reshape((b, l, h))
            }
            Self::ComfyInt8 {
                weight_u8,
                scale,
                convrot_gs,
                dtype,
            } => {
                let h = weight_u8.dim(1)?;
                let rows_u8 = weight_u8.index_select(&flat, 0)?;
                let rows_f32 = rows_u8.to_dtype(DType::F32)?;
                // Reinterpret u8 [0..255] as signed i8 [-128..127]
                let wrap = rows_f32.ge(128.0f32)?.to_dtype(DType::F32)?;
                let rows_i8 = (rows_f32 - (wrap * 256.0)?)?;
                let sc = scale.index_select(&flat, 0)?;
                let mut deq = rows_i8.broadcast_mul(&sc)?.to_dtype(*dtype)?;
                if let Some(gs) = *convrot_gs {
                    deq = apply_convrot_2d(&deq, gs)?;
                }
                deq.reshape((b, l, h))
            }
        }
    }
}

fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

fn compute_1d_rope(
    positions: &[Vec<usize>],
    head_dim: usize,
    rope_theta: f64,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let b = positions.len();
    let l = positions.first().map_or(0, Vec::len);
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (1.0f64 / rope_theta.powf((2 * i) as f64 / head_dim as f64)) as f32)
        .collect();
    let mut cos_v = vec![0.0f32; b * l * head_dim];
    let mut sin_v = vec![0.0f32; b * l * head_dim];
    for (bi, seq) in positions.iter().enumerate() {
        for (li, &p) in seq.iter().enumerate() {
            let base = (bi * l + li) * head_dim;
            let pf = p as f32;
            for k in 0..half {
                let ang = pf * inv_freq[k];
                let c = ang.cos();
                let s = ang.sin();
                cos_v[base + k] = c;
                cos_v[base + half + k] = c;
                sin_v[base + k] = s;
                sin_v[base + half + k] = s;
            }
        }
    }
    let cos = Tensor::from_vec(cos_v, (b, 1, l, head_dim), device)?.to_dtype(dtype)?;
    let sin = Tensor::from_vec(sin_v, (b, 1, l, head_dim), device)?.to_dtype(dtype)?;
    Ok((cos, sin))
}

struct Qwen3Attention {
    q_proj: LtxLinear,
    k_proj: LtxLinear,
    v_proj: LtxLinear,
    o_proj: LtxLinear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl Qwen3Attention {
    fn load(cfg: &TextEncoderConfig, isq: Option<IsqType>, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let q_proj = LtxLinear::load(h, q_dim, false, isq, vb.pp("q_proj"))?;
        let k_proj = LtxLinear::load(h, kv_dim, false, isq, vb.pp("k_proj"))?;
        let v_proj = LtxLinear::load(h, kv_dim, false, isq, vb.pp("v_proj"))?;
        let o_proj = LtxLinear::load(q_dim, h, false, isq, vb.pp("o_proj"))?;
        let q_norm = RmsNorm::new(cfg.head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?;
        let k_norm = RmsNorm::new(cfg.head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?;
        let sdpa_params = SdpaParams {
            n_kv_groups: cfg.num_attention_heads / cfg.num_key_value_heads,
            softcap: None,
            softmax_scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            sdpa_params,
        })
    }

    fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            q_proj: self.q_proj.to_device(dev)?,
            k_proj: self.k_proj.to_device(dev)?,
            v_proj: self.v_proj.to_device(dev)?,
            o_proj: self.o_proj.to_device(dev)?,
            q_norm: RmsNorm::from_w(self.q_norm.weight().to_device(dev)?, self.q_norm.eps())?,
            k_norm: RmsNorm::from_w(self.k_norm.weight().to_device(dev)?, self.k_norm.eps())?,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            sdpa_params: self.sdpa_params.clone(),
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: &AttentionMask,
    ) -> Result<Tensor> {
        let (b, l, _) = x.dims3()?;
        let q = self
            .q_norm
            .forward(
                &self
                    .q_proj
                    .forward(x)?
                    .reshape((b, l, self.num_heads, self.head_dim))?,
            )?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_norm
            .forward(
                &self
                    .k_proj
                    .forward(x)?
                    .reshape((b, l, self.num_kv_heads, self.head_dim))?,
            )?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, l, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = (q.broadcast_mul(cos)? + rotate_half(&q)?.broadcast_mul(sin)?)?;
        let k = (k.broadcast_mul(cos)? + rotate_half(&k)?.broadcast_mul(sin)?)?;

        let out = Sdpa.run_attention(&q, &k, &v, mask, None, &self.sdpa_params)?;
        let out =
            out.transpose(1, 2)?
                .contiguous()?
                .reshape((b, l, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&out)
    }
}

struct Qwen3Mlp {
    gate_proj: LtxLinear,
    up_proj: LtxLinear,
    down_proj: LtxLinear,
}

impl Qwen3Mlp {
    fn load(cfg: &TextEncoderConfig, isq: Option<IsqType>, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let i = cfg.intermediate_size;
        Ok(Self {
            gate_proj: LtxLinear::load(h, i, false, isq, vb.pp("gate_proj"))?,
            up_proj: LtxLinear::load(h, i, false, isq, vb.pp("up_proj"))?,
            down_proj: LtxLinear::load(i, h, false, isq, vb.pp("down_proj"))?,
        })
    }

    fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            gate_proj: self.gate_proj.to_device(dev)?,
            up_proj: self.up_proj.to_device(dev)?,
            down_proj: self.down_proj.to_device(dev)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = inference_tensor::nn::ops::silu(&self.gate_proj.forward(x)?)?;
        let u = self.up_proj.forward(x)?;
        self.down_proj.forward(&(g * u)?)
    }
}

struct Qwen3Layer {
    self_attn: Qwen3Attention,
    mlp: Qwen3Mlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

impl Qwen3Layer {
    fn load(cfg: &TextEncoderConfig, isq: Option<IsqType>, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            self_attn: Qwen3Attention::load(cfg, isq, vb.pp("self_attn"))?,
            mlp: Qwen3Mlp::load(cfg, isq, vb.pp("mlp"))?,
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
        })
    }

    fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            self_attn: self.self_attn.to_device(dev)?,
            mlp: self.mlp.to_device(dev)?,
            input_layernorm: RmsNorm::from_w(
                self.input_layernorm.weight().to_device(dev)?,
                self.input_layernorm.eps(),
            )?,
            post_attention_layernorm: RmsNorm::from_w(
                self.post_attention_layernorm.weight().to_device(dev)?,
                self.post_attention_layernorm.eps(),
            )?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: &AttentionMask,
    ) -> Result<Tensor> {
        let h = self
            .self_attn
            .forward(&self.input_layernorm.forward(x)?, cos, sin, mask)?;
        let x = (x + h)?;
        let m = self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&x)?)?;
        &x + m
    }
}

pub struct Ideogram46TextEncoder {
    pub config: TextEncoderConfig,
    embed_tokens: EmbedTokens,
    layers: Vec<Qwen3Layer>,
    tap_layers: Vec<usize>,
    dtype: DType,
    device: Device,
}

impl Ideogram46TextEncoder {
    pub fn load(
        config: TextEncoderConfig,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let dtype = vb.dtype();
        let device = vb.device().clone();
        // Diffusers uses `language_model.*`, ComfyUI uses `model.*`.
        let root = if vb.contains_tensor("language_model.embed_tokens.weight") {
            vb.pp("language_model")
        } else if vb.contains_tensor("model.embed_tokens.weight") {
            vb.pp("model")
        } else {
            vb
        };

        let embed_tokens = EmbedTokens::load(
            config.vocab_size,
            config.hidden_size,
            root.pp("embed_tokens"),
        )?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(Qwen3Layer::load(
                &config,
                isq,
                root.pp(format!("layers.{i}")),
            )?);
        }
        let tap_layers = config.tap_layers();
        Ok(Self {
            config,
            embed_tokens,
            layers,
            tap_layers,
            dtype,
            device,
        })
    }

    /// Encodes left-padded token ids `[B, L]` with `lengths` (real token counts per batch item)
    /// and returns F32 features of shape `[B, L, hidden_size * tap_layers.len()]` with padding zeroed.
    pub fn encode(&self, token_ids: &[Vec<u32>], lengths: &[usize]) -> Result<Tensor> {
        self.encode_on(token_ids, lengths, &self.device)
    }

    /// Same as [`Self::encode`], but executes transformer layers on `compute_device`, streaming
    /// one layer (~230 MB) at a time when weights live on CPU so peak extra VRAM stays ~0.3 GB.
    pub fn encode_on(
        &self,
        token_ids: &[Vec<u32>],
        lengths: &[usize],
        compute_device: &Device,
    ) -> Result<Tensor> {
        let b = token_ids.len();
        let l = token_ids.first().map_or(0, Vec::len);
        let mut flat_ids = Vec::with_capacity(b * l);
        let mut positions = Vec::with_capacity(b);
        let mut mask_vals = vec![0.0f32; b * l];
        let mut has_padding = false;
        for (bi, (seq, &len)) in token_ids.iter().zip(lengths.iter()).enumerate() {
            flat_ids.extend_from_slice(seq);
            let pad = l - len;
            if pad > 0 {
                has_padding = true;
            }
            let mut pos = vec![0usize; l];
            for j in 0..len {
                pos[pad + j] = j;
                mask_vals[bi * l + pad + j] = 1.0;
            }
            positions.push(pos);
        }

        // If weights are already resident on a GPU (e.g. secondary GPU in a multi-GPU setup),
        // run entirely on `self.device` and copy only the small final features to `compute_device`.
        // If weights are on CPU, stream one layer (~230 MB) at a time onto `compute_device`.
        let exec_device = if !self.device.is_cpu() {
            &self.device
        } else {
            compute_device
        };

        // Embed tokens on `self.device` (avoids transferring the 622 MB vocab table) then move
        // the tiny [B, L, H] activation tensor to `exec_device`.
        let ids_t = Tensor::from_vec(flat_ids, (b, l), &self.device)?;
        let mut h = self.embed_tokens.forward(&ids_t)?;
        if !h.device().same_device(exec_device) {
            h = h.to_device(exec_device)?;
        }

        let (cos, sin) = compute_1d_rope(
            &positions,
            self.config.head_dim,
            self.config.rope_theta,
            self.dtype,
            exec_device,
        )?;

        // Build causal (+ left-padding) additive attention mask
        let mut attn_bias = vec![0.0f32; b * l * l];
        for (bi, &len) in lengths.iter().enumerate() {
            let pad = l - len;
            for qi in 0..l {
                for kj in 0..l {
                    let allowed = if has_padding {
                        kj >= pad && kj <= qi
                    } else {
                        kj <= qi
                    };
                    if !allowed {
                        attn_bias[(bi * l + qi) * l + kj] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        let attn_mask_t =
            Tensor::from_vec(attn_bias, (b, 1, l, l), exec_device)?.to_dtype(self.dtype)?;
        let attn_mask = AttentionMask::Custom(attn_mask_t);

        let stream_layers = !self.device.same_device(exec_device);
        let mut selected = Vec::with_capacity(self.tap_layers.len());
        for (idx, layer) in self.layers.iter().enumerate() {
            h = if stream_layers {
                let gpu_layer = layer.to_device(exec_device)?;
                gpu_layer.forward(&h, &cos, &sin, &attn_mask)?
            } else {
                layer.forward(&h, &cos, &sin, &attn_mask)?
            };
            if self.tap_layers.contains(&idx) {
                selected.push(h.clone());
            }
        }

        // Stack [n_tap, B, L, H] -> permute [B, L, H, n_tap] -> reshape [B, L, H * n_tap]
        let n_tap = selected.len();
        let stacked = Tensor::stack(&selected, 0)?
            .permute((1, 2, 3, 0))?
            .contiguous()?
            .reshape((b, l, self.config.hidden_size * n_tap))?
            .to_dtype(DType::F32)?;
        let pad_mask = Tensor::from_vec(mask_vals, (b, l, 1), exec_device)?;
        let out = stacked.broadcast_mul(&pad_mask)?;
        if out.device().same_device(compute_device) {
            Ok(out)
        } else {
            out.to_device(compute_device)
        }
    }
}
