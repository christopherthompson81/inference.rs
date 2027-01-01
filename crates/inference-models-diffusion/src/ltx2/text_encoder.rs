//! Gemma 4 prefill-only text encoder, multi-layer feature extractor, and 1D embeddings connectors.

use std::path::Path;

use inference_quant::{IsqType, ShardedVarBuilder};
use inference_tensor::nn::ops;
use inference_tensor::{DType, Device, Result, Tensor};
use serde_json::Value;

use crate::ltx2::rope::{LtxRopeType, precompute_freqs_cis};
use crate::ltx2::transformer::{Ltx2Attention, Ltx2FeedForward};
use crate::ltx2::{LtxLinear, RmsNormWeight, read_safetensors_config, rms_norm};

const DEFAULT_MAX_TEXT_LEN: usize = 1024;
const NEG_MASK_VAL: f32 = -1e9;

/// Gemma 4 text-tower config extracted from the LTX-2.5 text encoder safetensors metadata or `config.json`.
#[derive(Clone, Debug)]
pub struct Ltx2GemmaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: Option<usize>,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub sliding_window: usize,
    pub sliding_window_pattern: usize,
    pub rms_norm_eps: f64,
    pub rope_theta_full: f64,
    pub rope_theta_sliding: f64,
    pub partial_rotary_factor: f64,
    pub attention_k_eq_v: bool,
    pub layer_types: Vec<String>,
}

impl Default for Ltx2GemmaConfig {
    fn default() -> Self {
        Self {
            vocab_size: 262_144,
            hidden_size: 3840,
            intermediate_size: 15360,
            num_hidden_layers: 48,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            num_global_key_value_heads: None,
            head_dim: 256,
            global_head_dim: 512,
            sliding_window: 1024,
            sliding_window_pattern: 6,
            rms_norm_eps: 1e-6,
            rope_theta_full: 1_000_000.0,
            rope_theta_sliding: 10_000.0,
            partial_rotary_factor: 0.25,
            attention_k_eq_v: false,
            layer_types: Vec::new(),
        }
    }
}

impl Ltx2GemmaConfig {
    pub fn from_json(root: &Value) -> Self {
        let mut cfg = Self::default();
        let tc = root
            .get("text_config")
            .or_else(|| root.get("gemma_config").and_then(|g| g.get("text_config")))
            .or_else(|| root.get("gemma_config"))
            .unwrap_or(root);
        let get_u =
            |k: &str, d: usize| tc.get(k).and_then(|v| v.as_u64()).map_or(d, |x| x as usize);
        let get_f = |k: &str, d: f64| tc.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
        let get_b = |k: &str, d: bool| tc.get(k).and_then(|v| v.as_bool()).unwrap_or(d);

        cfg.vocab_size = get_u("vocab_size", cfg.vocab_size);
        cfg.hidden_size = get_u("hidden_size", cfg.hidden_size);
        cfg.intermediate_size = get_u("intermediate_size", cfg.intermediate_size);
        cfg.num_hidden_layers = get_u("num_hidden_layers", cfg.num_hidden_layers);
        cfg.num_attention_heads = get_u("num_attention_heads", cfg.num_attention_heads);
        cfg.num_key_value_heads = get_u("num_key_value_heads", cfg.num_key_value_heads);
        cfg.num_global_key_value_heads = tc
            .get("num_global_key_value_heads")
            .and_then(|v| v.as_u64())
            .map(|x| x as usize);
        cfg.head_dim = get_u("head_dim", cfg.head_dim);
        cfg.global_head_dim = get_u("global_head_dim", cfg.head_dim);
        cfg.sliding_window = get_u("sliding_window", cfg.sliding_window);
        cfg.sliding_window_pattern = get_u(
            "sliding_window_pattern",
            get_u("_sliding_window_pattern", cfg.sliding_window_pattern),
        );
        cfg.rms_norm_eps = get_f("rms_norm_eps", cfg.rms_norm_eps);
        cfg.attention_k_eq_v = get_b("attention_k_eq_v", cfg.attention_k_eq_v);

        if let Some(rp) = tc.get("rope_parameters") {
            if let Some(full) = rp.get("full_attention") {
                cfg.rope_theta_full = full
                    .get("rope_theta")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(cfg.rope_theta_full);
                cfg.partial_rotary_factor = full
                    .get("partial_rotary_factor")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(cfg.partial_rotary_factor);
            }
            if let Some(sl) = rp.get("sliding_attention") {
                cfg.rope_theta_sliding = sl
                    .get("rope_theta")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(cfg.rope_theta_sliding);
            }
        } else {
            cfg.rope_theta_full = get_f("rope_theta", cfg.rope_theta_full);
            cfg.rope_theta_sliding = get_f("rope_local_base_freq", cfg.rope_theta_sliding);
        }

        if let Some(lt) = tc.get("layer_types").and_then(|v| v.as_array()) {
            cfg.layer_types = lt
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
        }
        cfg
    }

    fn is_sliding(&self, layer_idx: usize) -> bool {
        if let Some(lt) = self.layer_types.get(layer_idx) {
            return lt == "sliding_attention";
        }
        self.sliding_window_pattern > 0
            && !(layer_idx + 1).is_multiple_of(self.sliding_window_pattern)
    }
}

struct Gemma4Layer {
    is_sliding: bool,
    sliding_window: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f64,
    norm_eps: f64,
    input_ln: RmsNormWeight,
    post_attn_ln: RmsNormWeight,
    pre_ff_ln: RmsNormWeight,
    post_ff_ln: RmsNormWeight,
    q_proj: LtxLinear,
    k_proj: LtxLinear,
    v_proj: Option<LtxLinear>,
    o_proj: LtxLinear,
    q_norm: RmsNormWeight,
    k_norm: RmsNormWeight,
    gate_proj: LtxLinear,
    up_proj: LtxLinear,
    down_proj: LtxLinear,
    layer_scalar: Option<Tensor>,
}

impl Gemma4Layer {
    fn load(
        cfg: &Ltx2GemmaConfig,
        layer_idx: usize,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let is_sliding = cfg.is_sliding(layer_idx);
        let head_dim = if is_sliding {
            cfg.head_dim
        } else {
            cfg.global_head_dim
        };
        let n_kv_heads = if is_sliding {
            cfg.num_key_value_heads
        } else {
            cfg.num_global_key_value_heads
                .unwrap_or(cfg.num_key_value_heads)
        };
        let rotary_dim = if is_sliding {
            head_dim
        } else {
            let rd = ((head_dim as f64) * cfg.partial_rotary_factor).round() as usize;
            rd.max(2) & !1
        };
        let rope_theta = if is_sliding {
            cfg.rope_theta_sliding
        } else {
            cfg.rope_theta_full
        };
        let attn_vb = vb.pp("self_attn");
        let k_eq_v = !is_sliding && cfg.attention_k_eq_v;

        let q_proj = LtxLinear::load(
            cfg.hidden_size,
            cfg.num_attention_heads * head_dim,
            false,
            isq,
            attn_vb.pp("q_proj"),
        )?;
        let k_proj = LtxLinear::load(
            cfg.hidden_size,
            n_kv_heads * head_dim,
            false,
            isq,
            attn_vb.pp("k_proj"),
        )?;
        let v_proj = if k_eq_v && !attn_vb.contains_tensor("v_proj.weight") {
            None
        } else {
            Some(LtxLinear::load(
                cfg.hidden_size,
                n_kv_heads * head_dim,
                false,
                isq,
                attn_vb.pp("v_proj"),
            )?)
        };
        let o_proj = LtxLinear::load(
            cfg.num_attention_heads * head_dim,
            cfg.hidden_size,
            false,
            isq,
            attn_vb.pp("o_proj"),
        )?;
        let q_norm = RmsNormWeight::load(head_dim, cfg.rms_norm_eps, attn_vb.pp("q_norm"))?;
        let k_norm = RmsNormWeight::load(head_dim, cfg.rms_norm_eps, attn_vb.pp("k_norm"))?;

        let mlp_vb = vb.pp("mlp");
        let gate_proj = LtxLinear::load(
            cfg.hidden_size,
            cfg.intermediate_size,
            false,
            isq,
            mlp_vb.pp("gate_proj"),
        )?;
        let up_proj = LtxLinear::load(
            cfg.hidden_size,
            cfg.intermediate_size,
            false,
            isq,
            mlp_vb.pp("up_proj"),
        )?;
        let down_proj = LtxLinear::load(
            cfg.intermediate_size,
            cfg.hidden_size,
            false,
            isq,
            mlp_vb.pp("down_proj"),
        )?;

        let layer_scalar = if vb.contains_tensor("layer_scalar") {
            Some(vb.get(1, "layer_scalar")?)
        } else {
            None
        };

        Ok(Self {
            is_sliding,
            sliding_window: cfg.sliding_window,
            n_heads: cfg.num_attention_heads,
            n_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta,
            norm_eps: cfg.rms_norm_eps,
            input_ln: RmsNormWeight::load(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            post_attn_ln: RmsNormWeight::load(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            pre_ff_ln: RmsNormWeight::load(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("pre_feedforward_layernorm"),
            )?,
            post_ff_ln: RmsNormWeight::load(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_feedforward_layernorm"),
            )?,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            gate_proj,
            up_proj,
            down_proj,
            layer_scalar,
        })
    }

    fn apply_partial_rope(&self, x: &Tensor) -> Result<Tensor> {
        let (_b, _h, t, d) = x.dims4()?;
        let r = self.rotary_dim;
        let half = r / 2;
        let device = x.device();
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| (1.0 / self.rope_theta.powf((2 * i) as f64 / r as f64)) as f32)
            .collect();
        let pos: Vec<f32> = (0..t).map(|i| i as f32).collect();
        let inv_t = Tensor::from_vec(inv_freq, (1, half), device)?;
        let pos_t = Tensor::from_vec(pos, (t, 1), device)?;
        let angles = pos_t.matmul(&inv_t)?;
        let cos = angles
            .cos()?
            .reshape((1, 1, t, half))?
            .to_dtype(x.dtype())?;
        let sin = angles
            .sin()?
            .reshape((1, 1, t, half))?
            .to_dtype(x.dtype())?;

        let x_rot = x.narrow(3, 0, r)?;
        let x1 = x_rot.narrow(3, 0, half)?;
        let x2 = x_rot.narrow(3, half, half)?;
        let o1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let o2 = (x2.broadcast_mul(&cos)? + x1.broadcast_mul(&sin)?)?;
        if r < d {
            let pass = x.narrow(3, r, d - r)?;
            Tensor::cat(&[&o1, &o2, &pass], 3)
        } else {
            Tensor::cat(&[&o1, &o2], 3)
        }
    }

    fn forward(&self, x: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let residual = x.clone();
        let h = self.input_ln.forward(x)?;

        let q = self
            .q_proj
            .forward(&h)?
            .reshape((b, t, self.n_heads, self.head_dim))?;
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?; // (B, H, T, D)
        let k_raw = self
            .k_proj
            .forward(&h)?
            .reshape((b, t, self.n_kv_heads, self.head_dim))?;
        let k = self.k_norm.forward(&k_raw)?.transpose(1, 2)?;
        let v_raw = match &self.v_proj {
            Some(vp) => vp
                .forward(&h)?
                .reshape((b, t, self.n_kv_heads, self.head_dim))?,
            None => k_raw,
        };
        let v = rms_norm(&v_raw, self.norm_eps)?.transpose(1, 2)?;

        let q = self.apply_partial_rope(&q)?;
        let k = self.apply_partial_rope(&k)?;

        let repeats = self.n_heads / self.n_kv_heads;
        let k = if repeats > 1 {
            k.unsqueeze(2)?.repeat((1, 1, repeats, 1, 1))?.reshape((
                b,
                self.n_heads,
                t,
                self.head_dim,
            ))?
        } else {
            k
        };
        let v = if repeats > 1 {
            v.unsqueeze(2)?.repeat((1, 1, repeats, 1, 1))?.reshape((
                b,
                self.n_heads,
                t,
                self.head_dim,
            ))?
        } else {
            v
        };

        // Causal + optional sliding window + padding mask (all on CPU/GPU cleanly for short prompts).
        let mut mask_vals = vec![0.0f32; t * t];
        for i in 0..t {
            for j in 0..t {
                let blocked = j > i
                    || (self.is_sliding
                        && i >= self.sliding_window
                        && j <= i - self.sliding_window);
                if blocked {
                    mask_vals[i * t + j] = NEG_MASK_VAL;
                }
            }
        }
        let causal = Tensor::from_vec(mask_vals, (1, 1, t, t), x.device())?;
        // Combine with key padding mask: attention_mask is (B, T) with 1=valid, 0=pad.
        let pad_bias = ((attention_mask.to_dtype(DType::F32)? - 1.0)?
            * (NEG_MASK_VAL.abs() as f64))?
            .reshape((b, 1, 1, t))?;
        let full_mask = causal.broadcast_add(&pad_bias)?;

        // Gemma 4 uses scale = 1.0 because q_norm/k_norm normalize Q and K.
        let scores = q
            .to_dtype(DType::F32)?
            .matmul(&k.to_dtype(DType::F32)?.t()?)?
            .broadcast_add(&full_mask)?;
        let probs = ops::softmax_last_dim(&scores)?.to_dtype(v.dtype())?;
        let attn_out =
            probs
                .matmul(&v)?
                .transpose(1, 2)?
                .reshape((b, t, self.n_heads * self.head_dim))?;
        let attn_out = self.o_proj.forward(&attn_out)?;
        let h = (residual + self.post_attn_ln.forward(&attn_out)?)?;

        let residual2 = h.clone();
        let ff_in = self.pre_ff_ln.forward(&h)?;
        let gate = self.gate_proj.forward(&ff_in)?.gelu()?;
        let up = self.up_proj.forward(&ff_in)?;
        let ff_out = self.down_proj.forward(&(gate * up)?)?;
        let mut out = (residual2 + self.post_ff_ln.forward(&ff_out)?)?;
        if let Some(s) = &self.layer_scalar {
            out = out.broadcast_mul(&s.to_dtype(out.dtype())?)?;
        }
        Ok(out)
    }
}

/// Prefill-only Gemma 4 text encoder returning all `num_hidden_layers + 1` hidden states.
pub struct Ltx2GemmaEncoder {
    pub config: Ltx2GemmaConfig,
    embed_tokens: Tensor,
    layers: Vec<Gemma4Layer>,
    norm: RmsNormWeight,
}

impl Ltx2GemmaEncoder {
    pub fn load(
        cfg: &Ltx2GemmaConfig,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let root = if vb.contains_tensor("model.language_model.embed_tokens.weight") {
            vb.pp("model").pp("language_model")
        } else if vb.contains_tensor("language_model.model.embed_tokens.weight") {
            vb.pp("language_model").pp("model")
        } else if vb.contains_tensor("model.embed_tokens.weight") {
            vb.pp("model")
        } else {
            vb
        };
        let embed_tokens = root
            .pp("embed_tokens")
            .get((cfg.vocab_size, cfg.hidden_size), "weight")?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let lvb = root.pp("layers");
        for i in 0..cfg.num_hidden_layers {
            layers.push(Gemma4Layer::load(cfg, i, isq, lvb.pp(i))?);
        }
        let norm = RmsNormWeight::load(cfg.hidden_size, cfg.rms_norm_eps, root.pp("norm"))?;
        Ok(Self {
            config: cfg.clone(),
            embed_tokens,
            layers,
            norm,
        })
    }

    /// Runs prefill and returns `(num_hidden_layers + 1)` hidden states, each `(B, T, D)`.
    pub fn forward_hidden_states(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
    ) -> Result<Vec<Tensor>> {
        let (b, t) = input_ids.dims2()?;
        let flat = input_ids.flatten_all()?;
        let scale = (self.config.hidden_size as f64).sqrt();
        let mut h = (self.embed_tokens.index_select(&flat, 0)?.reshape((
            b,
            t,
            self.config.hidden_size,
        ))? * scale)?;

        let mut states = Vec::with_capacity(self.layers.len() + 1);
        states.push(h.clone());
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, attention_mask)?;
            if i + 1 == self.layers.len() {
                states.push(self.norm.forward(&h)?);
            } else {
                states.push(h.clone());
            }
        }
        Ok(states)
    }
}

/// Feature extractor turning `(num_layers + 1)` Gemma hidden states into video & audio features.
pub enum FeatureExtractor {
    V1 {
        aggregate_embed: LtxLinear,
    },
    V2 {
        video_aggregate_embed: LtxLinear,
        audio_aggregate_embed: Option<LtxLinear>,
        embedding_dim: usize,
        video_out_dim: usize,
        audio_out_dim: usize,
    },
}

impl FeatureExtractor {
    pub fn forward(
        &self,
        hidden_states: &[Tensor],
        attention_mask: &Tensor,
    ) -> Result<(Tensor, Option<Tensor>)> {
        // Stack along last dim: (B, T, D, L)
        let stacked = Tensor::stack(hidden_states, 3)?;
        let (b, t, d, l) = stacked.dims4()?;
        let dtype = stacked.dtype();
        let mask_f = attention_mask.to_dtype(DType::F32)?;

        match self {
            Self::V1 { aggregate_embed } => {
                // Masked mean + range normalization across (T, D) per (B, L).
                let mask4 = mask_f.reshape((b, t, 1, 1))?;
                let sf = stacked.to_dtype(DType::F32)?;
                let masked = sf.broadcast_mul(&mask4)?;
                let seq_lens = mask_f.sum_keepdim(1)?.reshape((b, 1, 1, 1))?;
                let denom = ((seq_lens * (d as f64))? + 1e-6)?;
                let mean = masked
                    .sum_keepdim(1)?
                    .sum_keepdim(2)?
                    .broadcast_div(&denom)?;
                let inv_mask = (Tensor::ones_like(&mask4)? - &mask4)?;
                let min_v = (sf.clone() + (&inv_mask * 1e9)?)?
                    .min_keepdim(1)?
                    .min_keepdim(2)?;
                let max_v = (sf.clone() - (&inv_mask * 1e9)?)?
                    .max_keepdim(1)?
                    .max_keepdim(2)?;
                let range = ((max_v - min_v)? + 1e-6)?;
                let normed = (sf.broadcast_sub(&mean)? * 8.0)?
                    .broadcast_div(&range)?
                    .reshape((b, t, d * l))?
                    .broadcast_mul(&mask_f.reshape((b, t, 1))?)?
                    .to_dtype(dtype)?;
                let feat = aggregate_embed.forward(&normed)?;
                Ok((feat.clone(), Some(feat)))
            }
            Self::V2 {
                video_aggregate_embed,
                audio_aggregate_embed,
                embedding_dim,
                video_out_dim,
                audio_out_dim,
            } => {
                // Per-token RMSNorm across D, then flatten (D*L) and zero out padding.
                let sf = stacked.to_dtype(DType::F32)?;
                let var = sf.sqr()?.mean_keepdim(2)?;
                let normed = sf
                    .broadcast_mul(&(var + 1e-6)?.sqrt()?.recip()?)?
                    .reshape((b, t, d * l))?
                    .broadcast_mul(&mask_f.reshape((b, t, 1))?)?
                    .to_dtype(dtype)?;
                let v_scale = (*video_out_dim as f64 / *embedding_dim as f64).sqrt();
                let video = video_aggregate_embed.forward(&(&normed * v_scale)?)?;
                let audio = match audio_aggregate_embed {
                    Some(ae) => {
                        let a_scale = (*audio_out_dim as f64 / *embedding_dim as f64).sqrt();
                        Some(ae.forward(&(&normed * a_scale)?)?)
                    }
                    None => None,
                };
                Ok((video, audio))
            }
        }
    }
}

/// Config for a 1D embeddings connector (video or audio).
#[derive(Clone, Debug)]
pub struct ConnectorConfig {
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub num_layers: usize,
    pub positional_embedding_theta: f64,
    pub positional_embedding_max_pos: Vec<usize>,
    pub num_learnable_registers: Option<usize>,
    pub rope_type: LtxRopeType,
    pub double_precision_rope: bool,
    pub apply_gated_attention: bool,
    pub ff_bias: bool,
}

impl ConnectorConfig {
    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }
}

struct ConnectorBlock1D {
    attn1: Ltx2Attention,
    ff: Ltx2FeedForward,
}

impl ConnectorBlock1D {
    fn load(cfg: &ConnectorConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let dim = cfg.inner_dim();
        let attn1 = Ltx2Attention::load(
            dim,
            dim,
            cfg.num_attention_heads,
            cfg.attention_head_dim,
            1e-6,
            cfg.rope_type,
            cfg.apply_gated_attention,
            None,
            vb.pp("attn1"),
        )?;
        let ff = Ltx2FeedForward::load(dim, cfg.ff_bias, None, vb.pp("ff"))?;
        Ok(Self { attn1, ff })
    }

    fn forward(
        &self,
        x: &Tensor,
        additive_mask: Option<&Tensor>,
        pe: &(Tensor, Tensor),
    ) -> Result<Tensor> {
        let h = rms_norm(x, 1e-6)?;
        let x = (x + self
            .attn1
            .forward(&h, None, additive_mask, Some(pe), None)?)?;
        let h = rms_norm(&x, 1e-6)?;
        x + self.ff.forward(&h)?
    }
}

/// 1D Transformer connector with optional learnable registers replacing padded slots.
pub struct Embeddings1DConnector {
    config: ConnectorConfig,
    blocks: Vec<ConnectorBlock1D>,
    learnable_registers: Option<Tensor>,
}

impl Embeddings1DConnector {
    pub fn load(cfg: &ConnectorConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        let bvb = vb.pp("transformer_1d_blocks");
        for i in 0..cfg.num_layers {
            blocks.push(ConnectorBlock1D::load(cfg, bvb.pp(i))?);
        }
        let learnable_registers = match cfg.num_learnable_registers {
            Some(n) if n > 0 && vb.contains_tensor("learnable_registers") => {
                Some(vb.get((n, cfg.inner_dim()), "learnable_registers")?)
            }
            _ => None,
        };
        Ok(Self {
            config: cfg.clone(),
            blocks,
            learnable_registers,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (b, s, d) = hidden_states.dims3()?;
        let dtype = hidden_states.dtype();
        let device = hidden_states.device();

        let (mut x, mask_opt) = if let Some(regs) = &self.learnable_registers {
            let n_reg = regs.dim(0)?;
            let repeats = s.div_ceil(n_reg);
            let reg_tiled = regs
                .repeat((repeats, 1))?
                .narrow(0, 0, s)?
                .unsqueeze(0)?
                .repeat((b, 1, 1))?
                .to_dtype(dtype)?;
            let bin = attention_mask.to_dtype(dtype)?.reshape((b, s, 1))?;
            let inv = (Tensor::ones((b, s, 1), dtype, device)? - &bin)?;
            let blended = (hidden_states.broadcast_mul(&bin)? + reg_tiled.broadcast_mul(&inv)?)?;
            (blended, None)
        } else {
            let add_mask = ((attention_mask.to_dtype(DType::F32)? - 1.0)?
                * (NEG_MASK_VAL.abs() as f64))?
                .reshape((b, 1, 1, s))?;
            (hidden_states.clone(), Some(add_mask))
        };

        let pos_vals: Vec<f32> = (0..s).map(|i| i as f32).collect();
        let grid = Tensor::from_vec(pos_vals, (1, 1, s), device)?.repeat((b, 1, 1))?;
        let pe = precompute_freqs_cis(
            &grid,
            self.config.inner_dim(),
            dtype,
            self.config.positional_embedding_theta,
            &self.config.positional_embedding_max_pos,
            false,
            self.config.num_attention_heads,
            self.config.rope_type,
            self.config.double_precision_rope,
        )?;

        for block in &self.blocks {
            x = block.forward(&x, mask_opt.as_ref(), &pe)?;
        }
        x = rms_norm(&x, 1e-6)?;

        let out_mask = if self.learnable_registers.is_some() {
            Tensor::ones((b, s), DType::F32, device)?
        } else {
            attention_mask.to_dtype(DType::F32)?
        };
        debug_assert_eq!(x.dims(), &[b, s, d]);
        Ok((x, out_mask))
    }
}

/// Loads an embedded `tokenizer_json` U8 tensor from a bundled LTX-2.5 text encoder safetensors.
pub fn load_embedded_tokenizer(path: &Path) -> Result<Option<tokenizers::Tokenizer>> {
    let Some(bytes) = crate::ltx2::read_safetensors_tensor_bytes(path, "tokenizer_json")? else {
        return Ok(None);
    };
    let tok = tokenizers::Tokenizer::from_bytes(&bytes)
        .map_err(|e| inference_tensor::Error::Msg(format!("embedded tokenizer_json: {e}")))?;
    Ok(Some(tok))
}

fn connector_configs_from_meta(transformer_meta: &Value) -> (ConnectorConfig, ConnectorConfig) {
    let t = transformer_meta
        .get("transformer")
        .unwrap_or(transformer_meta);
    let get_u = |k: &str, d: usize| t.get(k).and_then(|v| v.as_u64()).map_or(d, |x| x as usize);
    let get_b = |k: &str, d: bool| t.get(k).and_then(|v| v.as_bool()).unwrap_or(d);
    let rope_type = t
        .get("rope_type")
        .and_then(|v| v.as_str())
        .map_or(LtxRopeType::Split, LtxRopeType::from_str_name);
    let double_rope = t.get("frequencies_precision").and_then(|v| v.as_str()) == Some("float64");
    let pe_max_pos: Vec<usize> = t
        .get("connector_positional_embedding_max_pos")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64().map(|u| u as usize))
                .collect()
        })
        .filter(|v: &Vec<usize>| !v.is_empty())
        .unwrap_or_else(|| vec![1]);
    let v_conn_cfg = ConnectorConfig {
        num_attention_heads: get_u("connector_num_attention_heads", 32),
        attention_head_dim: get_u("connector_attention_head_dim", 128),
        num_layers: get_u("connector_num_layers", 8),
        positional_embedding_theta: 10000.0,
        positional_embedding_max_pos: pe_max_pos.clone(),
        num_learnable_registers: Some(128),
        rope_type,
        double_precision_rope: double_rope,
        apply_gated_attention: get_b("connector_apply_gated_attention", false),
        ff_bias: get_b("connector_ff_bias", true),
    };
    let a_conn_cfg = ConnectorConfig {
        num_attention_heads: get_u(
            "audio_connector_num_attention_heads",
            v_conn_cfg.num_attention_heads,
        ),
        attention_head_dim: get_u(
            "audio_connector_attention_head_dim",
            v_conn_cfg.attention_head_dim,
        ),
        num_layers: get_u("audio_connector_num_layers", v_conn_cfg.num_layers),
        positional_embedding_theta: 10000.0,
        positional_embedding_max_pos: pe_max_pos,
        num_learnable_registers: Some(128),
        rope_type,
        double_precision_rope: double_rope,
        apply_gated_attention: get_b("connector_apply_gated_attention", false),
        ff_bias: get_b("connector_ff_bias", true),
    };
    (v_conn_cfg, a_conn_cfg)
}

/// Separate 1D video/audio connectors (in LTX-2.5 these live inside the transformer safetensors).
pub struct Ltx2Connectors {
    pub video_connector: Embeddings1DConnector,
    pub audio_connector: Option<Embeddings1DConnector>,
}

impl Ltx2Connectors {
    pub fn load_safetensors(
        path: &Path,
        transformer_meta: &Value,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let vb = crate::ltx2::open_safetensors(path, dtype, device)?;
        Self::load(transformer_meta, vb)
    }

    pub fn load(transformer_meta: &Value, vb: ShardedVarBuilder) -> Result<Self> {
        let (v_conn_cfg, a_conn_cfg) = connector_configs_from_meta(transformer_meta);
        let v_conn_vb = if vb.contains_tensor(
            "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight",
        ) {
            vb.pp("model")
                .pp("diffusion_model")
                .pp("video_embeddings_connector")
        } else if vb.contains_tensor(
            "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight",
        ) {
            vb.pp("video_embeddings_connector")
        } else {
            vb.pp("video_connector")
        };
        let video_connector = Embeddings1DConnector::load(&v_conn_cfg, v_conn_vb)?;

        let audio_connector = if vb.contains_tensor(
            "model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight",
        ) {
            Some(Embeddings1DConnector::load(
                &a_conn_cfg,
                vb.pp("model")
                    .pp("diffusion_model")
                    .pp("audio_embeddings_connector"),
            )?)
        } else if vb.contains_tensor(
            "audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight",
        ) {
            Some(Embeddings1DConnector::load(
                &a_conn_cfg,
                vb.pp("audio_embeddings_connector"),
            )?)
        } else if vb.contains_tensor("audio_connector.transformer_1d_blocks.0.attn1.to_q.weight") {
            Some(Embeddings1DConnector::load(
                &a_conn_cfg,
                vb.pp("audio_connector"),
            )?)
        } else {
            None
        };
        Ok(Self {
            video_connector,
            audio_connector,
        })
    }

    pub fn forward(
        &self,
        video_features: &Tensor,
        audio_features: Option<&Tensor>,
        attention_mask: &Tensor,
    ) -> Result<Ltx2TextEncoding> {
        let (video_context, out_mask) = self
            .video_connector
            .forward(video_features, attention_mask)?;
        let audio_context = match (&self.audio_connector, audio_features) {
            (Some(ac), Some(af)) => Some(ac.forward(af, attention_mask)?.0),
            _ => None,
        };
        Ok(Ltx2TextEncoding {
            video_context,
            audio_context,
            attention_mask: out_mask,
        })
    }
}

/// Bundled LTX-2.5 text encoder + feature extractor + optional video/audio 1D connectors.
pub struct Ltx2TextEncoder {
    pub gemma: Ltx2GemmaEncoder,
    pub feature_extractor: FeatureExtractor,
    pub video_connector: Option<Embeddings1DConnector>,
    pub audio_connector: Option<Embeddings1DConnector>,
    pub max_length: usize,
}

/// Output of `Ltx2TextEncoder::encode_tokens`.
pub struct Ltx2TextEncoding {
    pub video_context: Tensor,
    pub audio_context: Option<Tensor>,
    pub attention_mask: Tensor,
}

impl Ltx2TextEncoder {
    /// Loads the bundled LTX-2.5 Gemma 4 + projection safetensors file.
    pub fn load_safetensors(
        path: &Path,
        transformer_meta: &Value,
        dtype: DType,
        isq: Option<IsqType>,
        device: &Device,
    ) -> Result<Self> {
        let te_meta = read_safetensors_config(path)?;
        let gemma_cfg = Ltx2GemmaConfig::from_json(&te_meta);
        let vb = crate::ltx2::open_safetensors(path, dtype, device)?;
        Self::load(&gemma_cfg, transformer_meta, isq, vb)
    }

    pub fn load(
        gemma_cfg: &Ltx2GemmaConfig,
        transformer_meta: &Value,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let gemma = Ltx2GemmaEncoder::load(gemma_cfg, isq, vb.clone())?;
        let (v_conn_cfg, a_conn_cfg) = connector_configs_from_meta(transformer_meta);

        let flat_dim = gemma_cfg.hidden_size * (gemma_cfg.num_hidden_layers + 1);
        let fe_vb = if vb.contains_tensor("text_embedding_projection.video_aggregate_embed.weight")
        {
            vb.pp("text_embedding_projection")
        } else if vb.contains_tensor("feature_extractor.video_aggregate_embed.weight") {
            vb.pp("feature_extractor")
        } else {
            vb.clone()
        };

        let feature_extractor = if fe_vb.contains_tensor("video_aggregate_embed.weight") {
            let v_out = v_conn_cfg.inner_dim();
            let a_out = a_conn_cfg.inner_dim();
            let v_agg = LtxLinear::load(
                flat_dim,
                v_out,
                true,
                None,
                fe_vb.pp("video_aggregate_embed"),
            )?;
            let a_agg = if fe_vb.contains_tensor("audio_aggregate_embed.weight") {
                Some(LtxLinear::load(
                    flat_dim,
                    a_out,
                    true,
                    None,
                    fe_vb.pp("audio_aggregate_embed"),
                )?)
            } else {
                None
            };
            FeatureExtractor::V2 {
                video_aggregate_embed: v_agg,
                audio_aggregate_embed: a_agg,
                embedding_dim: gemma_cfg.hidden_size,
                video_out_dim: v_out,
                audio_out_dim: a_out,
            }
        } else {
            let agg_vb = if vb.contains_tensor("text_embedding_projection.aggregate_embed.weight") {
                vb.pp("text_embedding_projection").pp("aggregate_embed")
            } else {
                fe_vb.pp("aggregate_embed")
            };
            FeatureExtractor::V1 {
                aggregate_embed: LtxLinear::load(
                    flat_dim,
                    gemma_cfg.hidden_size,
                    false,
                    None,
                    agg_vb,
                )?,
            }
        };

        let has_local_connectors = vb.contains_tensor(
            "model.diffusion_model.video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight",
        ) || vb.contains_tensor(
            "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight",
        ) || vb.contains_tensor("video_connector.transformer_1d_blocks.0.attn1.to_q.weight");

        let (video_connector, audio_connector) = if has_local_connectors {
            let c = Ltx2Connectors::load(transformer_meta, vb)?;
            (Some(c.video_connector), c.audio_connector)
        } else {
            (None, None)
        };

        Ok(Self {
            gemma,
            feature_extractor,
            video_connector,
            audio_connector,
            max_length: DEFAULT_MAX_TEXT_LEN,
        })
    }

    /// Encodes padded token IDs `(B, S)` and binary attention mask `(B, S)` (1=valid, 0=pad).
    pub fn encode_tokens(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
    ) -> Result<Ltx2TextEncoding> {
        let hidden = self
            .gemma
            .forward_hidden_states(input_ids, attention_mask)?;
        let (v_feat, a_feat) = self.feature_extractor.forward(&hidden, attention_mask)?;
        let Some(vc) = &self.video_connector else {
            return Ok(Ltx2TextEncoding {
                video_context: v_feat,
                audio_context: a_feat,
                attention_mask: attention_mask.to_dtype(DType::F32)?,
            });
        };
        let (video_context, out_mask) = vc.forward(&v_feat, attention_mask)?;
        let audio_context = match (&self.audio_connector, a_feat) {
            (Some(ac), Some(af)) => Some(ac.forward(&af, attention_mask)?.0),
            _ => None,
        };
        Ok(Ltx2TextEncoding {
            video_context,
            audio_context,
            attention_mask: out_mask,
        })
    }
}
