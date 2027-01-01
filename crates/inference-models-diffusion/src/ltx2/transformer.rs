//! LTX-2.5 asymmetric dual-stream audio-video Diffusion Transformer (DiT) and flow-matching sampler.

use std::path::Path;

use inference_nn::attention::{AttentionMask, FlashParams, Sdpa, SdpaParams};
use inference_quant::{IsqType, ShardedVarBuilder};
use inference_tensor::nn::ops;
use inference_tensor::{D, DType, Device, Result, Tensor};
use serde_json::Value;

use crate::ltx2::rope::{LtxRopeType, apply_rotary_emb, precompute_freqs_cis};
use crate::ltx2::{LtxLinear, RmsNormWeight, read_safetensors_config, rms_norm};

const TIMESTEP_PROJ_DIM: usize = 256;
const ADALN_BASE_COEFF: usize = 6;
const ADALN_CA_EXTRA_COEFF: usize = 3;
const AV_CA_SCALE_SHIFT_COEFF: usize = 4;

/// Configuration parsed from the safetensors `"config"` metadata of an LTX-2.x transformer.
#[derive(Clone, Debug)]
pub struct Ltx2TransformerConfig {
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub num_layers: usize,
    pub cross_attention_dim: usize,
    pub norm_eps: f64,
    pub positional_embedding_theta: f64,
    pub positional_embedding_max_pos: Vec<usize>,
    pub timestep_scale_multiplier: f32,
    pub use_middle_indices_grid: bool,
    pub audio_enabled: bool,
    pub audio_num_attention_heads: usize,
    pub audio_attention_head_dim: usize,
    pub audio_in_channels: usize,
    pub audio_out_channels: usize,
    pub audio_cross_attention_dim: usize,
    pub audio_positional_embedding_max_pos: Vec<usize>,
    pub av_ca_timestep_scale_multiplier: f32,
    pub rope_type: LtxRopeType,
    pub double_precision_rope: bool,
    pub apply_gated_attention: bool,
    pub cross_attention_adaln: bool,
    pub use_prompt_adaln_single: bool,
    pub ff_bias: bool,
    pub audio_ff_bias: bool,
    pub caption_channels: Option<usize>,
}

impl Default for Ltx2TransformerConfig {
    fn default() -> Self {
        Self {
            num_attention_heads: 32,
            attention_head_dim: 128,
            in_channels: 128,
            out_channels: 128,
            num_layers: 48,
            cross_attention_dim: 4096,
            norm_eps: 1e-6,
            positional_embedding_theta: 10000.0,
            positional_embedding_max_pos: vec![20, 2048, 2048],
            timestep_scale_multiplier: 1000.0,
            use_middle_indices_grid: true,
            audio_enabled: true,
            audio_num_attention_heads: 32,
            audio_attention_head_dim: 64,
            audio_in_channels: 128,
            audio_out_channels: 128,
            audio_cross_attention_dim: 2048,
            audio_positional_embedding_max_pos: vec![20],
            av_ca_timestep_scale_multiplier: 1.0,
            rope_type: LtxRopeType::Split,
            double_precision_rope: false,
            apply_gated_attention: false,
            cross_attention_adaln: false,
            use_prompt_adaln_single: true,
            ff_bias: false,
            audio_ff_bias: false,
            caption_channels: None,
        }
    }
}

impl Ltx2TransformerConfig {
    pub fn from_metadata_json(root: &Value) -> Self {
        let mut cfg = Self::default();
        let t = root.get("transformer").unwrap_or(root);
        let get_usize =
            |k: &str, d: usize| t.get(k).and_then(|v| v.as_u64()).map_or(d, |x| x as usize);
        let get_f64 = |k: &str, d: f64| t.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
        let get_bool = |k: &str, d: bool| t.get(k).and_then(|v| v.as_bool()).unwrap_or(d);
        let get_vec = |k: &str, d: Vec<usize>| {
            t.get(k)
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64().map(|u| u as usize))
                        .collect()
                })
                .filter(|v: &Vec<usize>| !v.is_empty())
                .unwrap_or(d)
        };

        cfg.num_attention_heads = get_usize("num_attention_heads", cfg.num_attention_heads);
        cfg.attention_head_dim = get_usize("attention_head_dim", cfg.attention_head_dim);
        cfg.in_channels = get_usize("in_channels", cfg.in_channels);
        cfg.out_channels = get_usize("out_channels", cfg.out_channels);
        cfg.num_layers = get_usize("num_layers", cfg.num_layers);
        cfg.cross_attention_dim = get_usize("cross_attention_dim", cfg.cross_attention_dim);
        cfg.norm_eps = get_f64("norm_eps", cfg.norm_eps);
        cfg.positional_embedding_theta =
            get_f64("positional_embedding_theta", cfg.positional_embedding_theta);
        cfg.positional_embedding_max_pos = get_vec(
            "positional_embedding_max_pos",
            cfg.positional_embedding_max_pos,
        );
        cfg.timestep_scale_multiplier = get_f64(
            "timestep_scale_multiplier",
            cfg.timestep_scale_multiplier as f64,
        ) as f32;
        cfg.use_middle_indices_grid =
            get_bool("use_middle_indices_grid", cfg.use_middle_indices_grid);
        cfg.audio_enabled = get_bool("use_audio_video_cross_attention", true);
        cfg.audio_num_attention_heads =
            get_usize("audio_num_attention_heads", cfg.audio_num_attention_heads);
        cfg.audio_attention_head_dim =
            get_usize("audio_attention_head_dim", cfg.audio_attention_head_dim);
        cfg.audio_in_channels = get_usize("audio_in_channels", cfg.audio_in_channels);
        cfg.audio_out_channels = get_usize("audio_out_channels", cfg.audio_out_channels);
        cfg.audio_cross_attention_dim =
            get_usize("audio_cross_attention_dim", cfg.audio_cross_attention_dim);
        cfg.audio_positional_embedding_max_pos = get_vec(
            "audio_positional_embedding_max_pos",
            cfg.audio_positional_embedding_max_pos,
        );
        cfg.av_ca_timestep_scale_multiplier = get_f64(
            "av_ca_timestep_scale_multiplier",
            cfg.av_ca_timestep_scale_multiplier as f64,
        ) as f32;
        if let Some(s) = t.get("rope_type").and_then(|v| v.as_str()) {
            cfg.rope_type = LtxRopeType::from_str_name(s);
        }
        cfg.double_precision_rope =
            t.get("frequencies_precision").and_then(|v| v.as_str()) == Some("float64");
        cfg.apply_gated_attention = get_bool("apply_gated_attention", cfg.apply_gated_attention);
        cfg.cross_attention_adaln = get_bool("cross_attention_adaln", cfg.cross_attention_adaln);
        cfg.use_prompt_adaln_single =
            get_bool("use_prompt_adaln_single", cfg.use_prompt_adaln_single);
        cfg.ff_bias = get_bool("ff_bias", true);
        cfg.audio_ff_bias = get_bool("audio_ff_bias", cfg.ff_bias);

        let proj_before_connector = get_bool("caption_proj_before_connector", false);
        if !proj_before_connector {
            cfg.caption_channels = t
                .get("caption_channels")
                .and_then(|v| v.as_u64())
                .map(|u| u as usize);
        }
        cfg
    }

    pub fn video_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    pub fn audio_dim(&self) -> usize {
        self.audio_num_attention_heads * self.audio_attention_head_dim
    }

    fn adaln_coeff(&self) -> usize {
        ADALN_BASE_COEFF
            + if self.cross_attention_adaln {
                ADALN_CA_EXTRA_COEFF
            } else {
                0
            }
    }
}

/// Sinusoidal timestep embedding (`flip_sin_to_cos=true`, `downscale_freq_shift=0`).
pub fn sinusoidal_timestep_embedding(timesteps: &Tensor, dim: usize) -> Result<Tensor> {
    let half = dim / 2;
    let device = timesteps.device();
    let t = timesteps.to_dtype(DType::F32)?;
    let n = t.dim(0)?;
    let log_max = (10000.0f64).ln();
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-log_max * (i as f64) / (half as f64)).exp() as f32)
        .collect();
    let freq_t = Tensor::from_vec(freqs, (1, half), device)?;
    let args = t.reshape((n, 1))?.broadcast_mul(&freq_t)?;
    // flip_sin_to_cos = true -> [cos, sin]
    Tensor::cat(&[&args.cos()?, &args.sin()?], 1)
}

#[derive(Clone, Debug)]
pub struct PixArtTimestepEmbedder {
    linear_1: LtxLinear,
    linear_2: LtxLinear,
}

impl PixArtTimestepEmbedder {
    pub fn load(embedding_dim: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let te = vb.pp("timestep_embedder");
        let linear_1 = LtxLinear::load(
            TIMESTEP_PROJ_DIM,
            embedding_dim,
            true,
            None,
            te.pp("linear_1"),
        )?;
        let linear_2 =
            LtxLinear::load(embedding_dim, embedding_dim, true, None, te.pp("linear_2"))?;
        Ok(Self { linear_1, linear_2 })
    }

    pub fn forward(&self, timestep: &Tensor, hidden_dtype: DType) -> Result<Tensor> {
        let proj =
            sinusoidal_timestep_embedding(timestep, TIMESTEP_PROJ_DIM)?.to_dtype(hidden_dtype)?;
        let h = ops::silu(&self.linear_1.forward(&proj)?)?;
        self.linear_2.forward(&h)
    }
}

#[derive(Clone, Debug)]
pub struct AdaLayerNormSingle {
    emb: PixArtTimestepEmbedder,
    linear: LtxLinear,
}

impl AdaLayerNormSingle {
    pub fn load(embedding_dim: usize, coeff: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let emb = PixArtTimestepEmbedder::load(embedding_dim, vb.pp("emb"))?;
        let linear = LtxLinear::load(
            embedding_dim,
            coeff * embedding_dim,
            true,
            None,
            vb.pp("linear"),
        )?;
        Ok(Self { emb, linear })
    }

    pub fn forward(&self, timestep: &Tensor, hidden_dtype: DType) -> Result<(Tensor, Tensor)> {
        let embedded = self.emb.forward(timestep, hidden_dtype)?;
        let mod_out = self.linear.forward(&ops::silu(&embedded)?)?;
        Ok((mod_out, embedded))
    }
}

#[derive(Clone, Debug)]
pub struct CaptionProjection {
    linear_1: LtxLinear,
    linear_2: LtxLinear,
}

impl CaptionProjection {
    pub fn load(in_features: usize, hidden_size: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let linear_1 = LtxLinear::load(in_features, hidden_size, true, None, vb.pp("linear_1"))?;
        let linear_2 = LtxLinear::load(hidden_size, hidden_size, true, None, vb.pp("linear_2"))?;
        Ok(Self { linear_1, linear_2 })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.linear_1.forward(x)?.gelu()?;
        self.linear_2.forward(&h)
    }
}

#[derive(Clone, Debug)]
pub struct Ltx2FeedForward {
    proj_in: LtxLinear,
    proj_out: LtxLinear,
}

impl Ltx2FeedForward {
    pub fn load(
        dim: usize,
        bias: bool,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let inner = dim * 4;
        let net = vb.pp("net");
        let proj_in = LtxLinear::load(dim, inner, bias, isq, net.pp("0").pp("proj"))?;
        let proj_out = LtxLinear::load(inner, dim, bias, isq, net.pp("2"))?;
        Ok(Self { proj_in, proj_out })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.proj_in.forward(x)?.gelu()?;
        self.proj_out.forward(&h)
    }
}

/// Multi-head attention with Q/K RMSNorm, optional split/interleaved RoPE, and optional head gating.
#[derive(Clone, Debug)]
pub struct Ltx2Attention {
    heads: usize,
    dim_head: usize,
    rope_type: LtxRopeType,
    q_norm: RmsNormWeight,
    k_norm: RmsNormWeight,
    to_q: LtxLinear,
    to_k: LtxLinear,
    to_v: LtxLinear,
    to_gate_logits: Option<LtxLinear>,
    to_out: LtxLinear,
}

impl Ltx2Attention {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        query_dim: usize,
        context_dim: usize,
        heads: usize,
        dim_head: usize,
        norm_eps: f64,
        rope_type: LtxRopeType,
        gated: bool,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        let q_norm = RmsNormWeight::load(inner, norm_eps, vb.pp("q_norm"))?;
        let k_norm = RmsNormWeight::load(inner, norm_eps, vb.pp("k_norm"))?;
        let to_q = LtxLinear::load(query_dim, inner, true, isq, vb.pp("to_q"))?;
        let to_k = LtxLinear::load(context_dim, inner, true, isq, vb.pp("to_k"))?;
        let to_v = LtxLinear::load(context_dim, inner, true, isq, vb.pp("to_v"))?;
        let to_gate_logits = if gated {
            Some(LtxLinear::load(
                query_dim,
                heads,
                true,
                None,
                vb.pp("to_gate_logits"),
            )?)
        } else {
            None
        };
        let to_out = LtxLinear::load(inner, query_dim, true, isq, vb.pp("to_out").pp("0"))?;
        Ok(Self {
            heads,
            dim_head,
            rope_type,
            q_norm,
            k_norm,
            to_q,
            to_k,
            to_v,
            to_gate_logits,
            to_out,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        mask: Option<&Tensor>,
        pe: Option<&(Tensor, Tensor)>,
        k_pe: Option<&(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let ctx = context.unwrap_or(x);
        let mut q = self.q_norm.forward(&self.to_q.forward(x)?)?;
        let mut k = self.k_norm.forward(&self.to_k.forward(ctx)?)?;
        let v = self.to_v.forward(ctx)?;

        if let Some((cos, sin)) = pe {
            q = apply_rotary_emb(&q, cos, sin, self.rope_type)?;
            let (k_cos, k_sin) = match k_pe {
                Some((kc, ks)) => (kc, ks),
                None => (cos, sin),
            };
            k = apply_rotary_emb(&k, k_cos, k_sin, self.rope_type)?;
        }

        let (b, nq, _) = q.dims3()?;
        let nk = k.dim(1)?;
        let q4 = q
            .reshape((b, nq, self.heads, self.dim_head))?
            .transpose(1, 2)?
            .contiguous()?;
        let k4 = k
            .reshape((b, nk, self.heads, self.dim_head))?
            .transpose(1, 2)?
            .contiguous()?;
        let v4 = v
            .reshape((b, nk, self.heads, self.dim_head))?
            .transpose(1, 2)?
            .contiguous()?;

        let mut out = if let Some(m) = mask {
            let scale = 1.0 / (self.dim_head as f64).sqrt();
            let scores = (q4
                .to_dtype(DType::F32)?
                .matmul(&k4.to_dtype(DType::F32)?.t()?)?
                * scale)?;
            let scores = scores.broadcast_add(&m.to_dtype(DType::F32)?)?;
            let probs = ops::softmax_last_dim(&scores)?.to_dtype(v4.dtype())?;
            probs
                .matmul(&v4)?
                .transpose(1, 2)?
                .reshape((b, nq, self.heads * self.dim_head))?
        } else {
            let params = SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1.0 / (self.dim_head as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            };
            Sdpa.run_attention(
                &q4,
                &k4,
                &v4,
                &AttentionMask::None,
                Some(&FlashParams::empty(false)),
                &params,
            )?
            .transpose(1, 2)?
            .reshape((b, nq, self.heads * self.dim_head))?
        };

        if let Some(gate_proj) = &self.to_gate_logits {
            let gates = (ops::sigmoid(&gate_proj.forward(x)?)? * 2.0)?;
            out = out
                .reshape((b, nq, self.heads, self.dim_head))?
                .broadcast_mul(&gates.unsqueeze(3)?)?
                .reshape((b, nq, self.heads * self.dim_head))?;
        }

        self.to_out.forward(&out)
    }
}

struct BasicAVBlock {
    attn1: Ltx2Attention,
    attn2: Ltx2Attention,
    ff: Ltx2FeedForward,
    scale_shift_table: Tensor,
    prompt_scale_shift_table: Option<Tensor>,
    audio: Option<AudioBlockParts>,
    cross_attention_adaln: bool,
    norm_eps: f64,
}

struct AudioBlockParts {
    audio_attn1: Ltx2Attention,
    audio_attn2: Ltx2Attention,
    audio_ff: Ltx2FeedForward,
    audio_scale_shift_table: Tensor,
    audio_prompt_scale_shift_table: Option<Tensor>,
    audio_to_video_attn: Ltx2Attention,
    video_to_audio_attn: Ltx2Attention,
    scale_shift_table_a2v_ca_video: Tensor,
    scale_shift_table_a2v_ca_audio: Tensor,
}

struct StreamPrepared {
    x: Tensor,
    context: Tensor,
    context_mask: Option<Tensor>,
    pe: (Tensor, Tensor),
    cross_pe: Option<(Tensor, Tensor)>,
    modulation: Tensor, // (B, T_mod, coeff, D)
    embedded_timestep: Tensor,
    prompt_timestep: Option<Tensor>,
    cross_scale_shift: Option<Tensor>, // (B, T_mod, 4, D)
    cross_gate: Option<Tensor>,        // (B, T_mod, 1, D)
}

fn slice_ada(table: &Tensor, modulation: &Tensor, idx: usize) -> Result<Tensor> {
    let t = table
        .narrow(0, idx, 1)?
        .unsqueeze(0)?
        .to_dtype(modulation.dtype())?;
    let m = modulation.narrow(2, idx, 1)?;
    t.broadcast_add(&m)?.squeeze(2)
}

#[allow(clippy::too_many_arguments)]
fn apply_ca_adaln(
    x_normed: &Tensor,
    context: &Tensor,
    attn: &Ltx2Attention,
    table: &Tensor,
    prompt_table: &Tensor,
    modulation: &Tensor,
    prompt_timestep: Option<&Tensor>,
    context_mask: Option<&Tensor>,
) -> Result<Tensor> {
    let shift_q = slice_ada(table, modulation, 6)?;
    let scale_q = slice_ada(table, modulation, 7)?;
    let gate_q = slice_ada(table, modulation, 8)?;

    let b = x_normed.dim(0)?;
    let d = x_normed.dim(2)?;
    let mut kv_mod = prompt_table
        .unsqueeze(0)?
        .unsqueeze(0)?
        .to_dtype(x_normed.dtype())?;
    if let Some(pt) = prompt_timestep {
        let t_p = pt.dim(1)?;
        kv_mod = kv_mod.broadcast_add(&pt.reshape((b, t_p, 2, d))?)?;
    }
    let shift_kv = kv_mod.narrow(2, 0, 1)?.squeeze(2)?;
    let scale_kv = kv_mod.narrow(2, 1, 1)?.squeeze(2)?;

    let q_in = x_normed
        .broadcast_mul(&(scale_q + 1.0)?)?
        .broadcast_add(&shift_q)?;
    let ctx_in = context
        .broadcast_mul(&(scale_kv + 1.0)?)?
        .broadcast_add(&shift_kv)?;
    attn.forward(&q_in, Some(&ctx_in), context_mask, None, None)?
        .broadcast_mul(&gate_q)
}

impl BasicAVBlock {
    fn load(
        cfg: &Ltx2TransformerConfig,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let v_dim = cfg.video_dim();
        let coeff = cfg.adaln_coeff();
        let attn1 = Ltx2Attention::load(
            v_dim,
            v_dim,
            cfg.num_attention_heads,
            cfg.attention_head_dim,
            cfg.norm_eps,
            cfg.rope_type,
            cfg.apply_gated_attention,
            isq,
            vb.pp("attn1"),
        )?;
        let attn2 = Ltx2Attention::load(
            v_dim,
            cfg.cross_attention_dim,
            cfg.num_attention_heads,
            cfg.attention_head_dim,
            cfg.norm_eps,
            cfg.rope_type,
            cfg.apply_gated_attention,
            isq,
            vb.pp("attn2"),
        )?;
        let ff = Ltx2FeedForward::load(v_dim, cfg.ff_bias, isq, vb.pp("ff"))?;
        let scale_shift_table = vb.get((coeff, v_dim), "scale_shift_table")?;
        let prompt_scale_shift_table = if cfg.cross_attention_adaln {
            Some(vb.get((2, v_dim), "prompt_scale_shift_table")?)
        } else {
            None
        };

        let audio = if cfg.audio_enabled {
            let a_dim = cfg.audio_dim();
            let audio_attn1 = Ltx2Attention::load(
                a_dim,
                a_dim,
                cfg.audio_num_attention_heads,
                cfg.audio_attention_head_dim,
                cfg.norm_eps,
                cfg.rope_type,
                cfg.apply_gated_attention,
                isq,
                vb.pp("audio_attn1"),
            )?;
            let audio_attn2 = Ltx2Attention::load(
                a_dim,
                cfg.audio_cross_attention_dim,
                cfg.audio_num_attention_heads,
                cfg.audio_attention_head_dim,
                cfg.norm_eps,
                cfg.rope_type,
                cfg.apply_gated_attention,
                isq,
                vb.pp("audio_attn2"),
            )?;
            let audio_ff = Ltx2FeedForward::load(a_dim, cfg.audio_ff_bias, isq, vb.pp("audio_ff"))?;
            let audio_scale_shift_table = vb.get((coeff, a_dim), "audio_scale_shift_table")?;
            let audio_prompt_scale_shift_table = if cfg.cross_attention_adaln {
                Some(vb.get((2, a_dim), "audio_prompt_scale_shift_table")?)
            } else {
                None
            };
            let audio_to_video_attn = Ltx2Attention::load(
                v_dim,
                a_dim,
                cfg.audio_num_attention_heads,
                cfg.audio_attention_head_dim,
                cfg.norm_eps,
                cfg.rope_type,
                cfg.apply_gated_attention,
                isq,
                vb.pp("audio_to_video_attn"),
            )?;
            let video_to_audio_attn = Ltx2Attention::load(
                a_dim,
                v_dim,
                cfg.audio_num_attention_heads,
                cfg.audio_attention_head_dim,
                cfg.norm_eps,
                cfg.rope_type,
                cfg.apply_gated_attention,
                isq,
                vb.pp("video_to_audio_attn"),
            )?;
            let scale_shift_table_a2v_ca_video =
                vb.get((5, v_dim), "scale_shift_table_a2v_ca_video")?;
            let scale_shift_table_a2v_ca_audio =
                vb.get((5, a_dim), "scale_shift_table_a2v_ca_audio")?;
            Some(AudioBlockParts {
                audio_attn1,
                audio_attn2,
                audio_ff,
                audio_scale_shift_table,
                audio_prompt_scale_shift_table,
                audio_to_video_attn,
                video_to_audio_attn,
                scale_shift_table_a2v_ca_video,
                scale_shift_table_a2v_ca_audio,
            })
        } else {
            None
        };

        Ok(Self {
            attn1,
            attn2,
            ff,
            scale_shift_table,
            prompt_scale_shift_table,
            audio,
            cross_attention_adaln: cfg.cross_attention_adaln,
            norm_eps: cfg.norm_eps,
        })
    }

    fn forward(
        &self,
        video: &mut StreamPrepared,
        audio: Option<&mut StreamPrepared>,
    ) -> Result<()> {
        // Video self-attention + text cross-attention.
        let v_shift = slice_ada(&self.scale_shift_table, &video.modulation, 0)?;
        let v_scale = slice_ada(&self.scale_shift_table, &video.modulation, 1)?;
        let v_gate = slice_ada(&self.scale_shift_table, &video.modulation, 2)?;
        let norm_vx = rms_norm(&video.x, self.norm_eps)?
            .broadcast_mul(&(v_scale + 1.0)?)?
            .broadcast_add(&v_shift)?;
        let vx_msa = self
            .attn1
            .forward(&norm_vx, None, None, Some(&video.pe), None)?;
        let mut vx = (&video.x + vx_msa.broadcast_mul(&v_gate)?)?;
        let vx_normed = rms_norm(&vx, self.norm_eps)?;
        let vx_ca = if self.cross_attention_adaln {
            let pt = self
                .prompt_scale_shift_table
                .as_ref()
                .expect("prompt table");
            apply_ca_adaln(
                &vx_normed,
                &video.context,
                &self.attn2,
                &self.scale_shift_table,
                pt,
                &video.modulation,
                video.prompt_timestep.as_ref(),
                video.context_mask.as_ref(),
            )?
        } else {
            self.attn2.forward(
                &vx_normed,
                Some(&video.context),
                video.context_mask.as_ref(),
                None,
                None,
            )?
        };
        vx = (vx + vx_ca)?;

        // Audio self-attention + text cross-attention + bidirectional A2V / V2A cross-attention.
        if let (Some(ap), Some(aud)) = (&self.audio, audio) {
            let a_shift = slice_ada(&ap.audio_scale_shift_table, &aud.modulation, 0)?;
            let a_scale = slice_ada(&ap.audio_scale_shift_table, &aud.modulation, 1)?;
            let a_gate = slice_ada(&ap.audio_scale_shift_table, &aud.modulation, 2)?;
            let norm_ax = rms_norm(&aud.x, self.norm_eps)?
                .broadcast_mul(&(a_scale + 1.0)?)?
                .broadcast_add(&a_shift)?;
            let ax_msa = ap
                .audio_attn1
                .forward(&norm_ax, None, None, Some(&aud.pe), None)?;
            let mut ax = (&aud.x + ax_msa.broadcast_mul(&a_gate)?)?;
            let ax_normed = rms_norm(&ax, self.norm_eps)?;
            let ax_ca = if self.cross_attention_adaln {
                let pt = ap
                    .audio_prompt_scale_shift_table
                    .as_ref()
                    .expect("audio prompt table");
                apply_ca_adaln(
                    &ax_normed,
                    &aud.context,
                    &ap.audio_attn2,
                    &ap.audio_scale_shift_table,
                    pt,
                    &aud.modulation,
                    aud.prompt_timestep.as_ref(),
                    aud.context_mask.as_ref(),
                )?
            } else {
                ap.audio_attn2.forward(
                    &ax_normed,
                    Some(&aud.context),
                    aud.context_mask.as_ref(),
                    None,
                    None,
                )?
            };
            ax = (ax + ax_ca)?;

            // Snapshot pre-AV states so A2V and V2A are order-independent.
            let vx_pre = vx.clone();
            let ax_pre = ax.clone();
            if let (Some(v_cs), Some(v_cg), Some(a_cs), Some(a_cg), Some(v_cpe), Some(a_cpe)) = (
                &video.cross_scale_shift,
                &video.cross_gate,
                &aud.cross_scale_shift,
                &aud.cross_gate,
                &video.cross_pe,
                &aud.cross_pe,
            ) {
                // Audio -> Video cross-attention.
                let v_sc0 = slice_ada(&ap.scale_shift_table_a2v_ca_video, v_cs, 0)?;
                let v_sh0 = slice_ada(&ap.scale_shift_table_a2v_ca_video, v_cs, 1)?;
                let v_g = ap
                    .scale_shift_table_a2v_ca_video
                    .narrow(0, 4, 1)?
                    .unsqueeze(0)?
                    .to_dtype(v_cg.dtype())?
                    .broadcast_add(v_cg)?
                    .squeeze(2)?;
                let a_sc0 = slice_ada(&ap.scale_shift_table_a2v_ca_audio, a_cs, 0)?;
                let a_sh0 = slice_ada(&ap.scale_shift_table_a2v_ca_audio, a_cs, 1)?;
                let a2v_vx = rms_norm(&vx_pre, self.norm_eps)?
                    .broadcast_mul(&(v_sc0 + 1.0)?)?
                    .broadcast_add(&v_sh0)?;
                let a2v_ax = rms_norm(&ax_pre, self.norm_eps)?
                    .broadcast_mul(&(a_sc0 + 1.0)?)?
                    .broadcast_add(&a_sh0)?;
                let a2v_out = ap
                    .audio_to_video_attn
                    .forward(&a2v_vx, Some(&a2v_ax), None, Some(v_cpe), Some(a_cpe))?
                    .broadcast_mul(&v_g)?;
                vx = (vx + a2v_out)?;

                // Video -> Audio cross-attention.
                let a_sc2 = slice_ada(&ap.scale_shift_table_a2v_ca_audio, a_cs, 2)?;
                let a_sh2 = slice_ada(&ap.scale_shift_table_a2v_ca_audio, a_cs, 3)?;
                let a_g = ap
                    .scale_shift_table_a2v_ca_audio
                    .narrow(0, 4, 1)?
                    .unsqueeze(0)?
                    .to_dtype(a_cg.dtype())?
                    .broadcast_add(a_cg)?
                    .squeeze(2)?;
                let v_sc2 = slice_ada(&ap.scale_shift_table_a2v_ca_video, v_cs, 2)?;
                let v_sh2 = slice_ada(&ap.scale_shift_table_a2v_ca_video, v_cs, 3)?;
                let v2a_ax = rms_norm(&ax_pre, self.norm_eps)?
                    .broadcast_mul(&(a_sc2 + 1.0)?)?
                    .broadcast_add(&a_sh2)?;
                let v2a_vx = rms_norm(&vx_pre, self.norm_eps)?
                    .broadcast_mul(&(v_sc2 + 1.0)?)?
                    .broadcast_add(&v_sh2)?;
                let v2a_out = ap
                    .video_to_audio_attn
                    .forward(&v2a_ax, Some(&v2a_vx), None, Some(a_cpe), Some(v_cpe))?
                    .broadcast_mul(&a_g)?;
                ax = (ax + v2a_out)?;
            }

            // Audio FFN.
            let a_sh_mlp = slice_ada(&ap.audio_scale_shift_table, &aud.modulation, 3)?;
            let a_sc_mlp = slice_ada(&ap.audio_scale_shift_table, &aud.modulation, 4)?;
            let a_g_mlp = slice_ada(&ap.audio_scale_shift_table, &aud.modulation, 5)?;
            let ax_scaled = rms_norm(&ax, self.norm_eps)?
                .broadcast_mul(&(a_sc_mlp + 1.0)?)?
                .broadcast_add(&a_sh_mlp)?;
            aud.x = (ax + ap.audio_ff.forward(&ax_scaled)?.broadcast_mul(&a_g_mlp)?)?;
        }

        // Video FFN.
        let v_sh_mlp = slice_ada(&self.scale_shift_table, &video.modulation, 3)?;
        let v_sc_mlp = slice_ada(&self.scale_shift_table, &video.modulation, 4)?;
        let v_g_mlp = slice_ada(&self.scale_shift_table, &video.modulation, 5)?;
        let vx_scaled = rms_norm(&vx, self.norm_eps)?
            .broadcast_mul(&(v_sc_mlp + 1.0)?)?
            .broadcast_add(&v_sh_mlp)?;
        video.x = (vx + self.ff.forward(&vx_scaled)?.broadcast_mul(&v_g_mlp)?)?;
        Ok(())
    }
}

/// Input bundle for one modality stream (video or audio) passed into `Ltx2Transformer::forward`.
pub struct Ltx2ModalityInput {
    /// Patchified latent tokens `(B, T, C)`.
    pub latent: Tensor,
    /// Per-token or per-batch timesteps `(B, T)` or `(B, 1)` in `[0, 1]` (already multiplied by denoise mask).
    pub timesteps: Tensor,
    /// Position coordinate bounds: `(B, 3, T, 2)` for video, `(B, 1, T, 2)` for audio.
    pub positions: Tensor,
    /// Text conditioning embeddings `(B, S, D)`.
    pub context: Tensor,
    /// Optional additive attention mask `(B, 1, 1, S)`.
    pub context_mask: Option<Tensor>,
    /// Scalar sigma for cross-attention gate timestep.
    pub sigma: f32,
}

struct AudioHeadParts {
    patchify_proj: LtxLinear,
    caption_projection: Option<CaptionProjection>,
    adaln_single: AdaLayerNormSingle,
    prompt_adaln_single: Option<AdaLayerNormSingle>,
    scale_shift_table: Tensor,
    proj_out: LtxLinear,
    av_ca_video_scale_shift_adaln: AdaLayerNormSingle,
    av_ca_audio_scale_shift_adaln: AdaLayerNormSingle,
    av_ca_a2v_gate_adaln: AdaLayerNormSingle,
    av_ca_v2a_gate_adaln: AdaLayerNormSingle,
}

/// LTX-2.5 asymmetric dual-stream audio-video Diffusion Transformer.
pub struct Ltx2Transformer {
    pub config: Ltx2TransformerConfig,
    patchify_proj: LtxLinear,
    caption_projection: Option<CaptionProjection>,
    adaln_single: AdaLayerNormSingle,
    prompt_adaln_single: Option<AdaLayerNormSingle>,
    scale_shift_table: Tensor,
    proj_out: LtxLinear,
    audio: Option<AudioHeadParts>,
    blocks: Vec<BasicAVBlock>,
}

impl Ltx2Transformer {
    /// Loads the transformer from a single `.safetensors` checkpoint (BF16 or INT8-convrot).
    pub fn load_safetensors(
        path: &Path,
        dtype: DType,
        isq: Option<IsqType>,
        device: &Device,
    ) -> Result<Self> {
        let meta = read_safetensors_config(path)?;
        let cfg = Ltx2TransformerConfig::from_metadata_json(&meta);
        let vb = crate::ltx2::open_safetensors(path, dtype, device)?;
        let vb = if vb.contains_tensor("model.diffusion_model.patchify_proj.weight") {
            vb.pp("model").pp("diffusion_model")
        } else {
            vb
        };
        Self::load(&cfg, isq, vb)
    }

    pub fn load(
        cfg: &Ltx2TransformerConfig,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let v_dim = cfg.video_dim();
        let coeff = cfg.adaln_coeff();
        let patchify_proj =
            LtxLinear::load(cfg.in_channels, v_dim, true, None, vb.pp("patchify_proj"))?;
        let caption_projection = match cfg.caption_channels {
            Some(c) if vb.contains_tensor("caption_projection.linear_1.weight") => Some(
                CaptionProjection::load(c, v_dim, vb.pp("caption_projection"))?,
            ),
            _ => None,
        };
        let adaln_single = AdaLayerNormSingle::load(v_dim, coeff, vb.pp("adaln_single"))?;
        let prompt_adaln_single = if cfg.cross_attention_adaln && cfg.use_prompt_adaln_single {
            Some(AdaLayerNormSingle::load(
                v_dim,
                2,
                vb.pp("prompt_adaln_single"),
            )?)
        } else {
            None
        };
        let scale_shift_table = vb.get((2, v_dim), "scale_shift_table")?;
        let proj_out = LtxLinear::load(v_dim, cfg.out_channels, true, None, vb.pp("proj_out"))?;

        let audio = if cfg.audio_enabled {
            let a_dim = cfg.audio_dim();
            let a_patch = LtxLinear::load(
                cfg.audio_in_channels,
                a_dim,
                true,
                None,
                vb.pp("audio_patchify_proj"),
            )?;
            let a_cap = match cfg.caption_channels {
                Some(c) if vb.contains_tensor("audio_caption_projection.linear_1.weight") => Some(
                    CaptionProjection::load(c, a_dim, vb.pp("audio_caption_projection"))?,
                ),
                _ => None,
            };
            let a_adaln = AdaLayerNormSingle::load(a_dim, coeff, vb.pp("audio_adaln_single"))?;
            let a_prompt = if cfg.cross_attention_adaln && cfg.use_prompt_adaln_single {
                Some(AdaLayerNormSingle::load(
                    a_dim,
                    2,
                    vb.pp("audio_prompt_adaln_single"),
                )?)
            } else {
                None
            };
            let a_sst = vb.get((2, a_dim), "audio_scale_shift_table")?;
            let a_out = LtxLinear::load(
                a_dim,
                cfg.audio_out_channels,
                true,
                None,
                vb.pp("audio_proj_out"),
            )?;
            let av_v_ss = AdaLayerNormSingle::load(
                v_dim,
                AV_CA_SCALE_SHIFT_COEFF,
                vb.pp("av_ca_video_scale_shift_adaln_single"),
            )?;
            let av_a_ss = AdaLayerNormSingle::load(
                a_dim,
                AV_CA_SCALE_SHIFT_COEFF,
                vb.pp("av_ca_audio_scale_shift_adaln_single"),
            )?;
            let av_a2v_g =
                AdaLayerNormSingle::load(v_dim, 1, vb.pp("av_ca_a2v_gate_adaln_single"))?;
            let av_v2a_g =
                AdaLayerNormSingle::load(a_dim, 1, vb.pp("av_ca_v2a_gate_adaln_single"))?;
            Some(AudioHeadParts {
                patchify_proj: a_patch,
                caption_projection: a_cap,
                adaln_single: a_adaln,
                prompt_adaln_single: a_prompt,
                scale_shift_table: a_sst,
                proj_out: a_out,
                av_ca_video_scale_shift_adaln: av_v_ss,
                av_ca_audio_scale_shift_adaln: av_a_ss,
                av_ca_a2v_gate_adaln: av_a2v_g,
                av_ca_v2a_gate_adaln: av_v2a_g,
            })
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        let blocks_vb = vb.pp("transformer_blocks");
        for i in 0..cfg.num_layers {
            blocks.push(BasicAVBlock::load(cfg, isq, blocks_vb.pp(i))?);
        }

        Ok(Self {
            config: cfg.clone(),
            patchify_proj,
            caption_projection,
            adaln_single,
            prompt_adaln_single,
            scale_shift_table,
            proj_out,
            audio,
            blocks,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_stream(
        &self,
        input: &Ltx2ModalityInput,
        patchify: &LtxLinear,
        caption_proj: Option<&CaptionProjection>,
        adaln: &AdaLayerNormSingle,
        prompt_adaln: Option<&AdaLayerNormSingle>,
        cross_ss_adaln: Option<&AdaLayerNormSingle>,
        cross_gate_adaln: Option<&AdaLayerNormSingle>,
        inner_dim: usize,
        num_heads: usize,
        max_pos: &[usize],
        cross_pe_max_pos: Option<usize>,
    ) -> Result<StreamPrepared> {
        let x = patchify.forward(&input.latent)?;
        let h_dtype = x.dtype();
        let (b, _t, _) = x.dims3()?;
        let t_mod = input.timesteps.dim(1)?;
        let coeff = self.config.adaln_coeff();

        let ts_scaled =
            (input.timesteps.flatten_all()? * (self.config.timestep_scale_multiplier as f64))?;
        let (mod_flat, emb_flat) = adaln.forward(&ts_scaled, h_dtype)?;
        let modulation = mod_flat.reshape((b, t_mod, coeff, inner_dim))?;
        let embedded_timestep = emb_flat.reshape((b, t_mod, inner_dim))?;

        let prompt_timestep = match prompt_adaln {
            Some(pa) => {
                let s = Tensor::full(
                    input.sigma * self.config.timestep_scale_multiplier,
                    (b,),
                    x.device(),
                )?;
                let (pm, _) = pa.forward(&s, h_dtype)?;
                Some(pm.reshape((b, 1, 2 * inner_dim))?)
            }
            None => None,
        };

        let context = match caption_proj {
            Some(cp) => cp.forward(&input.context)?,
            None => input.context.to_dtype(h_dtype)?,
        };

        let pe = precompute_freqs_cis(
            &input.positions,
            inner_dim,
            h_dtype,
            self.config.positional_embedding_theta,
            max_pos,
            self.config.use_middle_indices_grid,
            num_heads,
            self.config.rope_type,
            self.config.double_precision_rope,
        )?;

        let (cross_pe, cross_scale_shift, cross_gate) = if let (Some(max_t), Some(css), Some(cg)) =
            (cross_pe_max_pos, cross_ss_adaln, cross_gate_adaln)
        {
            let time_pos = input.positions.narrow(1, 0, 1)?;
            let cpe = precompute_freqs_cis(
                &time_pos,
                self.config.audio_dim(),
                h_dtype,
                self.config.positional_embedding_theta,
                &[max_t],
                self.config.use_middle_indices_grid,
                self.config.audio_num_attention_heads,
                self.config.rope_type,
                self.config.double_precision_rope,
            )?;
            let (ss_flat, _) = css.forward(&ts_scaled, h_dtype)?;
            let ss = ss_flat.reshape((b, t_mod, AV_CA_SCALE_SHIFT_COEFF, inner_dim))?;
            let gate_ts = Tensor::full(
                input.sigma
                    * self.config.timestep_scale_multiplier
                    * self.config.av_ca_timestep_scale_multiplier,
                (b,),
                x.device(),
            )?;
            let (g_flat, _) = cg.forward(&gate_ts, h_dtype)?;
            let g = g_flat.reshape((b, 1, 1, inner_dim))?;
            (Some(cpe), Some(ss), Some(g))
        } else {
            (None, None, None)
        };

        Ok(StreamPrepared {
            x,
            context,
            context_mask: input.context_mask.clone(),
            pe,
            cross_pe,
            modulation,
            embedded_timestep,
            prompt_timestep,
            cross_scale_shift,
            cross_gate,
        })
    }

    fn finalize_stream(
        &self,
        table: &Tensor,
        proj_out: &LtxLinear,
        stream: &StreamPrepared,
    ) -> Result<Tensor> {
        let x = &stream.x;
        let orig_dtype = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let mean = xf.mean_keepdim(D::Minus1)?;
        let centered = xf.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = centered
            .broadcast_mul(&(var + self.config.norm_eps)?.sqrt()?.recip()?)?
            .to_dtype(orig_dtype)?;

        let ss = table
            .unsqueeze(0)?
            .unsqueeze(0)?
            .to_dtype(orig_dtype)?
            .broadcast_add(&stream.embedded_timestep.unsqueeze(2)?)?;
        let shift = ss.narrow(2, 0, 1)?.squeeze(2)?;
        let scale = ss.narrow(2, 1, 1)?.squeeze(2)?;
        let modulated = normed
            .broadcast_mul(&(scale + 1.0)?)?
            .broadcast_add(&shift)?;
        proj_out.forward(&modulated)
    }

    /// Runs velocity prediction for video and (optional) audio streams.
    pub fn forward_velocity(
        &self,
        video: &Ltx2ModalityInput,
        audio: Option<&Ltx2ModalityInput>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let cross_max = if audio.is_some() && self.audio.is_some() {
            Some(
                self.config.positional_embedding_max_pos[0]
                    .max(self.config.audio_positional_embedding_max_pos[0]),
            )
        } else {
            None
        };

        let mut v_stream = self.prepare_stream(
            video,
            &self.patchify_proj,
            self.caption_projection.as_ref(),
            &self.adaln_single,
            self.prompt_adaln_single.as_ref(),
            self.audio
                .as_ref()
                .map(|a| &a.av_ca_video_scale_shift_adaln),
            self.audio.as_ref().map(|a| &a.av_ca_a2v_gate_adaln),
            self.config.video_dim(),
            self.config.num_attention_heads,
            &self.config.positional_embedding_max_pos,
            cross_max,
        )?;

        let mut a_stream = match (audio, &self.audio) {
            (Some(a_in), Some(a_head)) => Some(self.prepare_stream(
                a_in,
                &a_head.patchify_proj,
                a_head.caption_projection.as_ref(),
                &a_head.adaln_single,
                a_head.prompt_adaln_single.as_ref(),
                Some(&a_head.av_ca_audio_scale_shift_adaln),
                Some(&a_head.av_ca_v2a_gate_adaln),
                self.config.audio_dim(),
                self.config.audio_num_attention_heads,
                &self.config.audio_positional_embedding_max_pos,
                cross_max,
            )?),
            _ => None,
        };

        for block in &self.blocks {
            block.forward(&mut v_stream, a_stream.as_mut())?;
        }

        let v_out = self.finalize_stream(&self.scale_shift_table, &self.proj_out, &v_stream)?;
        let a_out = match (&a_stream, &self.audio) {
            (Some(a_s), Some(a_h)) => {
                Some(self.finalize_stream(&a_h.scale_shift_table, &a_h.proj_out, a_s)?)
            }
            _ => None,
        };
        Ok((v_out, a_out))
    }

    /// X0 prediction: `x_0 = x_t - sigma * v`.
    pub fn forward_x0(
        &self,
        video: &Ltx2ModalityInput,
        audio: Option<&Ltx2ModalityInput>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (vv, av) = self.forward_velocity(video, audio)?;
        let v_x0 = to_denoised(&video.latent, &vv, &video.timesteps)?;
        let a_x0 = match (audio, av) {
            (Some(a_in), Some(a_vel)) => Some(to_denoised(&a_in.latent, &a_vel, &a_in.timesteps)?),
            _ => None,
        };
        Ok((v_x0, a_x0))
    }
}

/// Rectified-flow X0 conversion: `x0 = sample - velocity * sigma`.
pub fn to_denoised(sample: &Tensor, velocity: &Tensor, timesteps: &Tensor) -> Result<Tensor> {
    let orig = sample.dtype();
    let s = sample.to_dtype(DType::F32)?;
    let v = velocity.to_dtype(DType::F32)?;
    let ts = timesteps.to_dtype(DType::F32)?.unsqueeze(2)?;
    (s - v.broadcast_mul(&ts)?)?.to_dtype(orig)
}

/// Rectified-flow Euler / Euler-Ancestral step (LTX-2.5 uses `eta = 1.0`, `s_noise = 1.0`).
pub fn euler_ancestral_step(
    sample: &Tensor,
    denoised: &Tensor,
    sigma: f32,
    sigma_next: f32,
    eta: f32,
    s_noise: f32,
    noise: Option<&Tensor>,
) -> Result<Tensor> {
    let orig = sample.dtype();
    if sigma_next == 0.0 {
        return denoised.to_dtype(orig);
    }
    let x = sample.to_dtype(DType::F32)?;
    let d = denoised.to_dtype(DType::F32)?;

    let downstep_ratio = 1.0 + (sigma_next / sigma - 1.0) * eta;
    let sigma_down = sigma_next * downstep_ratio;
    let sigma_down_ratio = sigma_down / sigma;

    let mut x_next =
        ((&x * (sigma_down_ratio as f64))? + (&d * ((1.0 - sigma_down_ratio) as f64))?)?;
    if eta > 0.0 {
        let Some(n) = noise else {
            inference_tensor::bail!("euler_ancestral_step requires noise when eta > 0");
        };
        let alpha_next = 1.0 - sigma_next;
        let alpha_down = 1.0 - sigma_down;
        let renoise_var = (sigma_next * sigma_next
            - sigma_down * sigma_down * (alpha_next * alpha_next) / (alpha_down * alpha_down))
            .max(0.0);
        let renoise_coeff = renoise_var.sqrt() * s_noise;
        let scale_signal = alpha_next / alpha_down;
        x_next = ((x_next * (scale_signal as f64))?
            + (n.to_dtype(DType::F32)? * (renoise_coeff as f64))?)?;
    }
    x_next.to_dtype(orig)
}
