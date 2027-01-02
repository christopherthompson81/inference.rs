//! Ideogram 4.6 single-stream flow-matching DiT (`Ideogram46Transformer2DModel`).
//!
//! Loads both Hugging Face Diffusers (`to_q`/`to_k`/`to_v`/`to_out.0`) and ComfyUI
//! (`qkv`/`o`, BF16 or `comfy_quant` INT8-convrot) checkpoints.

use inference_nn::attention::{AttentionMask, FlashParams, Sdpa, SdpaParams};
use inference_nn::layers::RmsNorm;
use inference_quant::{IsqType, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};

use crate::ltx2::LtxLinear;

pub const SEQUENCE_PADDING_INDICATOR: i64 = -1;
pub const OUTPUT_IMAGE_INDICATOR: i64 = 2;
pub const LLM_TOKEN_INDICATOR: i64 = 3;
pub const INPUT_IMAGE_LATENT_INDICATOR: i64 = 5;
pub const IMAGE_POSITION_OFFSET: i64 = 65_536;

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct TransformerConfig {
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_ref_in_channels")]
    pub ref_in_channels: usize,
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    #[serde(default = "default_head_dim")]
    pub attention_head_dim: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_adaln_dim")]
    pub adaln_dim: usize,
    #[serde(default = "default_llm_features_dim")]
    pub llm_features_dim: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: [usize; 3],
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f64,
}

fn default_in_channels() -> usize {
    128
}
fn default_ref_in_channels() -> usize {
    512
}
fn default_num_layers() -> usize {
    34
}
fn default_head_dim() -> usize {
    256
}
fn default_num_heads() -> usize {
    18
}
fn default_intermediate_size() -> usize {
    12_288
}
fn default_adaln_dim() -> usize {
    512
}
fn default_llm_features_dim() -> usize {
    53_248
}
fn default_rope_theta() -> f64 {
    5_000_000.0
}
fn default_mrope_section() -> [usize; 3] {
    [24, 20, 20]
}
fn default_norm_eps() -> f64 {
    1e-5
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            in_channels: default_in_channels(),
            ref_in_channels: default_ref_in_channels(),
            num_layers: default_num_layers(),
            attention_head_dim: default_head_dim(),
            num_attention_heads: default_num_heads(),
            intermediate_size: default_intermediate_size(),
            adaln_dim: default_adaln_dim(),
            llm_features_dim: default_llm_features_dim(),
            rope_theta: default_rope_theta(),
            mrope_section: default_mrope_section(),
            norm_eps: default_norm_eps(),
        }
    }
}

impl TransformerConfig {
    pub fn hidden_size(&self) -> usize {
        self.attention_head_dim * self.num_attention_heads
    }
}

/// Computes `(cos, sin)` of shape `(batch, 1, seq_len, head_dim)` in `target_dtype`
/// for Ideogram 4.6's interleaved 3-axis `(t, h, w)` MRoPE.
///
/// Frequency math is always computed in F32 on CPU to preserve precision past `IMAGE_POSITION_OFFSET = 65536`.
pub fn compute_mrope_cos_sin(
    position_ids: &[Vec<[i64; 3]>],
    head_dim: usize,
    rope_theta: f64,
    mrope_section: [usize; 3],
    target_dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let batch = position_ids.len();
    let seq_len = position_ids.first().map_or(0, Vec::len);
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (1.0f64 / rope_theta.powf((2 * i) as f64 / head_dim as f64)) as f32)
        .collect();

    // Axis assignment per frequency slot in 0..half:
    // default axis 0 (t), overwritten by axis 1 (h) at idx 1, 4, 7, ... (< 3*sec[1])
    // and axis 2 (w) at idx 2, 5, 8, ... (< 3*sec[2]).
    let mut axis_map = vec![0usize; half];
    let h_lim = (mrope_section[1] * 3).min(half);
    let mut idx = 1;
    while idx < h_lim {
        axis_map[idx] = 1;
        idx += 3;
    }
    let w_lim = (mrope_section[2] * 3).min(half);
    idx = 2;
    while idx < w_lim {
        axis_map[idx] = 2;
        idx += 3;
    }

    let total = batch * seq_len * head_dim;
    let mut cos_vec = vec![0.0f32; total];
    let mut sin_vec = vec![0.0f32; total];

    for (b, seq) in position_ids.iter().enumerate() {
        for (l, pos) in seq.iter().enumerate() {
            let base = (b * seq_len + l) * head_dim;
            for k in 0..half {
                let p = pos[axis_map[k]] as f32;
                let angle = p * inv_freq[k];
                let c = angle.cos();
                let s = angle.sin();
                cos_vec[base + k] = c;
                cos_vec[base + half + k] = c;
                sin_vec[base + k] = s;
                sin_vec[base + half + k] = s;
            }
        }
    }

    let cos =
        Tensor::from_vec(cos_vec, (batch, 1, seq_len, head_dim), device)?.to_dtype(target_dtype)?;
    let sin =
        Tensor::from_vec(sin_vec, (batch, 1, seq_len, head_dim), device)?.to_dtype(target_dtype)?;
    Ok((cos, sin))
}

fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let half = x.dim(D::Minus1)? / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

fn apply_mrope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    // x: (B, H, L, D), cos/sin: (B, 1, L, D)
    x.broadcast_mul(cos)? + rotate_half(x)?.broadcast_mul(sin)?
}

fn sinusoidal_embedding(t: &Tensor, dim: usize) -> Result<Tensor> {
    let t_f32 = t.to_dtype(DType::F32)?;
    let half = dim / 2;
    let scale = 1e4f64.ln() / (half.saturating_sub(1).max(1) as f64);
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-(i as f64) * scale).exp() as f32)
        .collect();
    let freq_t = Tensor::from_vec(freqs, (1, half), t.device())?;
    let emb = t_f32.unsqueeze(D::Minus1)?.broadcast_mul(&freq_t)?;
    let mut out = Tensor::cat(&[&emb.sin()?, &emb.cos()?], D::Minus1)?;
    if dim % 2 == 1 {
        let mut pad_shape = out.dims().to_vec();
        *pad_shape.last_mut().unwrap() = 1;
        let zeros = Tensor::zeros(pad_shape, DType::F32, t.device())?;
        out = Tensor::cat(&[&out, &zeros], D::Minus1)?;
    }
    Ok(out)
}

struct EmbedScalar {
    dim: usize,
    mlp_in: LtxLinear,
    mlp_out: LtxLinear,
}

impl EmbedScalar {
    fn load(dim: usize, isq: Option<IsqType>, vb: ShardedVarBuilder) -> Result<Self> {
        let mlp_in = LtxLinear::load(dim, dim, true, isq, vb.pp("mlp_in"))?;
        let mlp_out = LtxLinear::load(dim, dim, true, isq, vb.pp("mlp_out"))?;
        Ok(Self {
            dim,
            mlp_in,
            mlp_out,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let in_dtype = x.dtype();
        let scaled = (x.to_dtype(DType::F32)? * 1e4)?;
        let emb = sinusoidal_embedding(&scaled, self.dim)?.to_dtype(in_dtype)?;
        let h = inference_tensor::nn::ops::silu(&self.mlp_in.forward(&emb)?)?;
        self.mlp_out.forward(&h)
    }
}

enum QkvProj {
    Split {
        to_q: LtxLinear,
        to_k: LtxLinear,
        to_v: LtxLinear,
    },
    Fused(LtxLinear),
}

struct Ideogram46Attention {
    num_heads: usize,
    head_dim: usize,
    qkv: QkvProj,
    norm_q: RmsNorm,
    norm_k: RmsNorm,
    to_out: LtxLinear,
    sdpa_params: SdpaParams,
}

impl Ideogram46Attention {
    fn load(
        hidden_size: usize,
        num_heads: usize,
        eps: f64,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let head_dim = hidden_size / num_heads;
        let qkv = if vb.contains_tensor("qkv.weight") {
            QkvProj::Fused(LtxLinear::load(
                hidden_size,
                3 * hidden_size,
                false,
                isq,
                vb.pp("qkv"),
            )?)
        } else {
            QkvProj::Split {
                to_q: LtxLinear::load(hidden_size, hidden_size, false, isq, vb.pp("to_q"))?,
                to_k: LtxLinear::load(hidden_size, hidden_size, false, isq, vb.pp("to_k"))?,
                to_v: LtxLinear::load(hidden_size, hidden_size, false, isq, vb.pp("to_v"))?,
            }
        };
        let to_out = if vb.contains_tensor("o.weight") {
            LtxLinear::load(hidden_size, hidden_size, false, isq, vb.pp("o"))?
        } else {
            LtxLinear::load(hidden_size, hidden_size, false, isq, vb.pp("to_out.0"))?
        };
        let norm_q = RmsNorm::new(head_dim, eps, vb.pp("norm_q"))?;
        let norm_k = RmsNorm::new(head_dim, eps, vb.pp("norm_k"))?;
        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: 1.0 / (head_dim as f32).sqrt(),
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        Ok(Self {
            num_heads,
            head_dim,
            qkv,
            norm_q,
            norm_k,
            to_out,
            sdpa_params,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cos_sin_half: Option<(&Tensor, &Tensor)>,
        attn_mask: &AttentionMask,
    ) -> Result<Tensor> {
        let (b, l, _) = hidden_states.dims3()?;
        let (q, k, v) = match &self.qkv {
            QkvProj::Split { to_q, to_k, to_v } => (
                to_q.forward(hidden_states)?,
                to_k.forward(hidden_states)?,
                to_v.forward(hidden_states)?,
            ),
            QkvProj::Fused(qkv) => {
                let fused = qkv.forward(hidden_states)?;
                let h = self.num_heads * self.head_dim;
                (
                    fused.narrow(D::Minus1, 0, h)?,
                    fused.narrow(D::Minus1, h, h)?,
                    fused.narrow(D::Minus1, 2 * h, h)?,
                )
            }
        };

        let (q, k) = {
            #[cfg(feature = "cuda")]
            let fused_qk = if let Some((cos_half, sin_half)) = cos_sin_half {
                let q_view = q
                    .reshape((b, l, self.num_heads, self.head_dim))?
                    .transpose(1, 2)?;
                let k_view = k
                    .reshape((b, l, self.num_heads, self.head_dim))?
                    .transpose(1, 2)?;
                inference_nn::ops::try_cuda_qk_rms_norm_rope(
                    &q_view,
                    Some(&k_view),
                    self.norm_q.weight(),
                    Some(self.norm_k.weight()),
                    self.norm_q.eps() as f32,
                    self.norm_k.eps() as f32,
                    cos_half,
                    sin_half,
                    true,
                    inference_nn::ops::QkRopeOutputLayout::HeadsFirst,
                )?
            } else {
                None
            };
            #[cfg(not(feature = "cuda"))]
            let fused_qk: Option<(Tensor, Option<Tensor>)> = {
                let _ = cos_sin_half;
                None
            };

            if let Some((qf, Some(kf))) = fused_qk {
                (qf, kf)
            } else {
                let q = self
                    .norm_q
                    .forward(&q.reshape((b, l, self.num_heads, self.head_dim))?)?
                    .transpose(1, 2)?
                    .contiguous()?;
                let k = self
                    .norm_k
                    .forward(&k.reshape((b, l, self.num_heads, self.head_dim))?)?
                    .transpose(1, 2)?
                    .contiguous()?;
                (apply_mrope(&q, cos, sin)?, apply_mrope(&k, cos, sin)?)
            }
        };
        let v = v
            .reshape((b, l, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let flash = FlashParams::empty(false);
        let out = Sdpa.run_attention(&q, &k, &v, attn_mask, Some(&flash), &self.sdpa_params)?;
        let out =
            out.transpose(1, 2)?
                .contiguous()?
                .reshape((b, l, self.num_heads * self.head_dim))?;
        self.to_out.forward(&out)
    }
}

struct Ideogram46Mlp {
    w1: LtxLinear,
    w2: LtxLinear,
    w3: LtxLinear,
}

impl Ideogram46Mlp {
    fn load(
        dim: usize,
        hidden_dim: usize,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let w1 = LtxLinear::load(dim, hidden_dim, false, isq, vb.pp("w1"))?;
        let w2 = LtxLinear::load(hidden_dim, dim, false, isq, vb.pp("w2"))?;
        let w3 = LtxLinear::load(dim, hidden_dim, false, isq, vb.pp("w3"))?;
        Ok(Self { w1, w2, w3 })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate = self.w1.forward(x)?;
        let up = self.w3.forward(x)?;
        let act = inference_quant::fused_glu(&gate, &up, inference_quant::GluActivationType::Silu)?;
        self.w2.forward(&act)
    }
}

struct Ideogram46Block {
    attention: Ideogram46Attention,
    feed_forward: Ideogram46Mlp,
    attention_norm1: RmsNorm,
    ffn_norm1: RmsNorm,
    attention_norm2: RmsNorm,
    ffn_norm2: RmsNorm,
    adaln_modulation: LtxLinear,
    hidden_size: usize,
}

impl Ideogram46Block {
    fn load(cfg: &TransformerConfig, isq: Option<IsqType>, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size();
        let attention =
            Ideogram46Attention::load(h, cfg.num_attention_heads, 1e-5, isq, vb.pp("attention"))?;
        let feed_forward =
            Ideogram46Mlp::load(h, cfg.intermediate_size, isq, vb.pp("feed_forward"))?;
        let attention_norm1 = RmsNorm::new(h, cfg.norm_eps, vb.pp("attention_norm1"))?;
        let ffn_norm1 = RmsNorm::new(h, cfg.norm_eps, vb.pp("ffn_norm1"))?;
        let attention_norm2 = RmsNorm::new(h, cfg.norm_eps, vb.pp("attention_norm2"))?;
        let ffn_norm2 = RmsNorm::new(h, cfg.norm_eps, vb.pp("ffn_norm2"))?;
        let adaln_modulation =
            LtxLinear::load(cfg.adaln_dim, 4 * h, true, isq, vb.pp("adaln_modulation"))?;
        Ok(Self {
            attention,
            feed_forward,
            attention_norm1,
            ffn_norm1,
            attention_norm2,
            ffn_norm2,
            adaln_modulation,
            hidden_size: h,
        })
    }

    fn forward(
        &self,
        hidden_states: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cos_sin_half: Option<(&Tensor, &Tensor)>,
        attn_mask: &AttentionMask,
        adaln_input: &Tensor,
    ) -> Result<Tensor> {
        let mod4 = self.adaln_modulation.forward(adaln_input)?;
        let h = self.hidden_size;
        let scale_msa = (mod4.narrow(D::Minus1, 0, h)? + 1.0)?;
        let gate_msa = mod4.narrow(D::Minus1, h, h)?.tanh()?;
        let scale_mlp = (mod4.narrow(D::Minus1, 2 * h, h)? + 1.0)?;
        let gate_mlp = mod4.narrow(D::Minus1, 3 * h, h)?.tanh()?;

        // When batch == 1 (1D modulation vector), fold the per-channel AdaLN scale/gate
        // directly into the RmsNorm weight so norm+scale and norm+gate+residual run in
        // single fused kernels with zero extra full-activation broadcast_mul/add passes.
        if scale_msa.elem_count() == h {
            let s_msa = scale_msa.reshape(h)?;
            let g_msa = gate_msa.reshape(h)?;
            let s_mlp = scale_mlp.reshape(h)?;
            let g_mlp = gate_mlp.reshape(h)?;

            let attn_in = RmsNorm::from_w(
                (self.attention_norm1.weight() * &s_msa)?,
                self.attention_norm1.eps(),
            )?
            .forward(hidden_states)?;
            let attn_out = self
                .attention
                .forward(&attn_in, cos, sin, cos_sin_half, attn_mask)?;
            let hidden_states = RmsNorm::from_w(
                (self.attention_norm2.weight() * &g_msa)?,
                self.attention_norm2.eps(),
            )?
            .forward_residual(&attn_out, hidden_states)?;

            let mlp_in =
                RmsNorm::from_w((self.ffn_norm1.weight() * &s_mlp)?, self.ffn_norm1.eps())?
                    .forward(&hidden_states)?;
            let mlp_out = self.feed_forward.forward(&mlp_in)?;
            return RmsNorm::from_w((self.ffn_norm2.weight() * &g_mlp)?, self.ffn_norm2.eps())?
                .forward_residual(&mlp_out, &hidden_states);
        }

        let attn_in = self
            .attention_norm1
            .forward(hidden_states)?
            .broadcast_mul(&scale_msa)?;
        let attn_out = self
            .attention
            .forward(&attn_in, cos, sin, cos_sin_half, attn_mask)?;
        let hidden_states = (hidden_states
            + self
                .attention_norm2
                .forward(&attn_out)?
                .broadcast_mul(&gate_msa)?)?;

        let mlp_in = self
            .ffn_norm1
            .forward(&hidden_states)?
            .broadcast_mul(&scale_mlp)?;
        let mlp_out = self.feed_forward.forward(&mlp_in)?;
        &hidden_states + self.ffn_norm2.forward(&mlp_out)?.broadcast_mul(&gate_mlp)?
    }
}

struct FinalLayer {
    linear: LtxLinear,
    adaln_modulation: LtxLinear,
}

impl FinalLayer {
    fn load(
        hidden_size: usize,
        out_channels: usize,
        adaln_dim: usize,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let linear = LtxLinear::load(hidden_size, out_channels, true, isq, vb.pp("linear"))?;
        let adaln_modulation =
            LtxLinear::load(adaln_dim, hidden_size, true, isq, vb.pp("adaln_modulation"))?;
        Ok(Self {
            linear,
            adaln_modulation,
        })
    }

    fn forward(&self, hidden_states: &Tensor, conditioning: &Tensor) -> Result<Tensor> {
        // LayerNorm without affine (eps = 1e-6)
        let in_dtype = hidden_states.dtype();
        let x = hidden_states.to_dtype(DType::F32)?;
        let mean = x.mean_keepdim(D::Minus1)?;
        let xc = x.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = xc
            .broadcast_div(&(var + 1e-6)?.sqrt()?)?
            .to_dtype(in_dtype)?;

        let scale = (self
            .adaln_modulation
            .forward(&inference_tensor::nn::ops::silu(conditioning)?)?
            + 1.0)?;
        self.linear.forward(&normed.broadcast_mul(&scale)?)
    }
}

pub struct Ideogram46Transformer {
    pub config: TransformerConfig,
    input_proj: LtxLinear,
    ref_latent_proj: LtxLinear,
    llm_cond_norm: RmsNorm,
    llm_cond_proj: LtxLinear,
    t_embedding: EmbedScalar,
    adaln_proj: LtxLinear,
    embed_image_indicator: Tensor,      // [2, hidden_size]
    reference_latent_indicator: Tensor, // [2, hidden_size]
    layers: Vec<Ideogram46Block>,
    final_layer: FinalLayer,
    dtype: DType,
    device: Device,
}

impl Ideogram46Transformer {
    pub fn load(
        config: TransformerConfig,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let h = config.hidden_size();
        let dtype = vb.dtype();
        let device = vb.device().clone();

        let input_proj = LtxLinear::load(config.in_channels, h, true, None, vb.pp("input_proj"))?;
        let ref_latent_proj = LtxLinear::load(
            config.ref_in_channels,
            h,
            true,
            None,
            vb.pp("ref_latent_proj"),
        )?;
        let llm_cond_norm = RmsNorm::new(config.llm_features_dim, 1e-6, vb.pp("llm_cond_norm"))?;
        let llm_cond_proj = LtxLinear::load(
            config.llm_features_dim,
            h,
            true,
            isq,
            vb.pp("llm_cond_proj"),
        )?;
        let t_embedding = EmbedScalar::load(h, None, vb.pp("t_embedding"))?;
        let adaln_proj = LtxLinear::load(h, config.adaln_dim, true, None, vb.pp("adaln_proj"))?;
        let embed_image_indicator = vb
            .pp("embed_image_indicator")
            .get((2, h), "weight")?
            .to_dtype(dtype)?;
        let reference_latent_indicator = vb
            .pp("reference_latent_indicator")
            .get((2, h), "weight")?
            .to_dtype(dtype)?;

        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            layers.push(Ideogram46Block::load(
                &config,
                isq,
                vb.pp(format!("layers.{i}")),
            )?);
        }
        let final_layer = FinalLayer::load(
            h,
            config.in_channels,
            config.adaln_dim,
            None,
            vb.pp("final_layer"),
        )?;

        Ok(Self {
            config,
            input_proj,
            ref_latent_proj,
            llm_cond_norm,
            llm_cond_proj,
            t_embedding,
            adaln_proj,
            embed_image_indicator,
            reference_latent_indicator,
            layers,
            final_layer,
            dtype,
            device,
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Pre-projects text conditioning, optional reference latents, and static indicator embeddings
    /// once before the denoising loop so the 245M-param `llm_cond_proj` does not rerun every step.
    pub fn prepare_conditioning(
        &self,
        encoder_hidden_states: &Tensor,
        reference_hidden_states: Option<&Tensor>,
        indicator: &[Vec<i64>],
        cond_len: usize,
    ) -> Result<PreparedConditioning> {
        let batch = encoder_hidden_states.dim(0)?;
        let text_seq_len = encoder_hidden_states.dim(1)?;
        let hidden = self.config.hidden_size();

        let mut llm_mask_v = vec![0.0f32; batch * text_seq_len];
        let mut ref_ind_idx = vec![0u32; batch * cond_len];
        for (b, row) in indicator.iter().enumerate() {
            for (l, &ind) in row.iter().take(cond_len).enumerate() {
                if l < text_seq_len && ind == LLM_TOKEN_INDICATOR {
                    llm_mask_v[b * text_seq_len + l] = 1.0;
                }
                if ind == INPUT_IMAGE_LATENT_INDICATOR {
                    ref_ind_idx[b * cond_len + l] = 1;
                }
            }
        }
        let llm_mask = Tensor::from_vec(llm_mask_v, (batch, text_seq_len, 1), &self.device)?
            .to_dtype(self.dtype)?;

        let enc = self
            .llm_cond_norm
            .forward(&encoder_hidden_states.broadcast_mul(&llm_mask)?)?;
        let mut cond_embed = self.llm_cond_proj.forward(&enc)?.broadcast_mul(&llm_mask)?;
        if text_seq_len < cond_len {
            let pad = Tensor::zeros(
                (batch, cond_len - text_seq_len, hidden),
                self.dtype,
                &self.device,
            )?;
            cond_embed = Tensor::cat(&[&cond_embed, &pad], 1)?;
        }

        if let Some(ref_hs) = reference_hidden_states {
            let ref_seq_len = ref_hs.dim(1)?;
            let mut ref_mask_v = vec![0.0f32; batch * ref_seq_len];
            for (b, row) in indicator.iter().enumerate() {
                for l in 0..ref_seq_len {
                    if row[l] == INPUT_IMAGE_LATENT_INDICATOR {
                        ref_mask_v[b * ref_seq_len + l] = 1.0;
                    }
                }
            }
            let ref_mask = Tensor::from_vec(ref_mask_v, (batch, ref_seq_len, 1), &self.device)?
                .to_dtype(self.dtype)?;
            let mut r = self
                .ref_latent_proj
                .forward(&ref_hs.broadcast_mul(&ref_mask)?)?
                .broadcast_mul(&ref_mask)?;
            if ref_seq_len < cond_len {
                let pad = Tensor::zeros(
                    (batch, cond_len - ref_seq_len, hidden),
                    self.dtype,
                    &self.device,
                )?;
                r = Tensor::cat(&[&r, &pad], 1)?;
            }
            cond_embed = (cond_embed + r)?;
        }

        // Conditioning tokens all have embed_image_indicator[0].
        let non_img_emb = self
            .embed_image_indicator
            .narrow(0, 0, 1)?
            .reshape((1, 1, hidden))?;
        cond_embed = cond_embed.broadcast_add(&non_img_emb)?;

        let ref_ind_t = Tensor::from_vec(ref_ind_idx, (batch * cond_len,), &self.device)?;
        let ref_emb = self
            .reference_latent_indicator
            .index_select(&ref_ind_t, 0)?
            .reshape((batch, cond_len, hidden))?;
        cond_embed = (cond_embed + ref_emb)?;

        // Output image tokens all have embed_image_indicator[1] + reference_latent_indicator[0].
        let img_emb = self.embed_image_indicator.narrow(0, 1, 1)?;
        let non_ref_emb = self.reference_latent_indicator.narrow(0, 0, 1)?;
        let img_indicator_bias = (img_emb + non_ref_emb)?.reshape((1, 1, hidden))?;

        Ok(PreparedConditioning {
            cond_embed,
            img_indicator_bias,
            cond_len,
        })
    }

    /// Runs a single denoising step using pre-projected conditioning, returning only the
    /// `[B, num_image_tokens, in_channels]` output-image prediction.
    pub fn forward_prepared(
        &self,
        img_latents: &Tensor,
        timestep: &Tensor,
        prepared: &PreparedConditioning,
        cos: &Tensor,
        sin: &Tensor,
        attn_mask: &AttentionMask,
    ) -> Result<Tensor> {
        let (_, num_img, in_channels) = img_latents.dims3()?;
        if in_channels != self.config.in_channels {
            inference_tensor::bail!(
                "Ideogram46Transformer expected in_channels={}, got {in_channels}",
                self.config.in_channels
            );
        }

        let img_h = self
            .input_proj
            .forward(img_latents)?
            .broadcast_add(&prepared.img_indicator_bias)?;
        let mut h = Tensor::cat(&[&prepared.cond_embed, &img_h], 1)?;

        let mut t_cond = self.t_embedding.forward(timestep)?;
        if timestep.rank() == 1 {
            t_cond = t_cond.unsqueeze(1)?;
        }
        let adaln_input = inference_tensor::nn::ops::silu(&self.adaln_proj.forward(&t_cond)?)?;

        // Prepare half-width (B*L, head_dim/2) cos/sin tables once per step for fused CUDA QK-norm+MRoPE.
        let cos_sin_half_owned = if h.device().is_cuda() && cos.rank() == 4 {
            let (cb, _, cl, cd) = cos.dims4()?;
            let half = cd / 2;
            let ch = cos
                .narrow(D::Minus1, 0, half)?
                .reshape((cb * cl, half))?
                .contiguous()?;
            let sh = sin
                .narrow(D::Minus1, 0, half)?
                .reshape((cb * cl, half))?
                .contiguous()?;
            Some((ch, sh))
        } else {
            None
        };
        let cos_sin_half = cos_sin_half_owned.as_ref().map(|(c, s)| (c, s));

        for layer in &self.layers {
            h = layer.forward(&h, cos, sin, cos_sin_half, attn_mask, &adaln_input)?;
        }

        let img_out = h.narrow(1, prepared.cond_len, num_img)?;
        self.final_layer.forward(&img_out, &adaln_input)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        timestep: &Tensor,
        encoder_hidden_states: &Tensor,
        reference_hidden_states: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        attn_mask: &AttentionMask,
        indicator: &[Vec<i64>],
    ) -> Result<Tensor> {
        let (batch, seq_len, in_channels) = hidden_states.dims3()?;
        if in_channels != self.config.in_channels {
            inference_tensor::bail!(
                "Ideogram46Transformer expected in_channels={}, got {in_channels}",
                self.config.in_channels
            );
        }
        let cond_len = indicator.first().map_or(0, |row| {
            row.iter()
                .take_while(|&&v| v != OUTPUT_IMAGE_INDICATOR)
                .count()
        });
        let num_img = seq_len - cond_len;
        let prepared = self.prepare_conditioning(
            encoder_hidden_states,
            reference_hidden_states,
            indicator,
            cond_len,
        )?;
        let img_latents = hidden_states.narrow(1, cond_len, num_img)?;
        let img_pred =
            self.forward_prepared(&img_latents, timestep, &prepared, cos, sin, attn_mask)?;
        if cond_len == 0 {
            return Ok(img_pred);
        }
        let zeros = Tensor::zeros((batch, cond_len, in_channels), self.dtype, &self.device)?;
        Tensor::cat(&[&zeros, &img_pred], 1)
    }
}

/// Pre-projected conditioning tokens cached across all denoising steps.
pub struct PreparedConditioning {
    cond_embed: Tensor,
    img_indicator_bias: Tensor,
    cond_len: usize,
}
