//! Shared MoonViT / MoonViT3d native-resolution vision encoder and patch-merger projector.
//! Used by Kimi-VL (`MoonViT`), Kimi-K2.5 (`MoonViT3d`), GLM-5V, and Kimi-K3 vision towers.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{LayerNorm, Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};

use crate::attention::{AttentionMask, FlashParams, SdpaParams};
use crate::layers::{
    Activation, RmsNorm, Sdpa, contains_tensor_or_weight_source, layer_norm, linear, linear_no_bias,
};
use crate::utils::unvarbuilder::UnVarBuilder;

const DEFAULT_ROPE_THETA: f64 = 10_000.0;
const BICUBIC_A: f32 = -0.75;

/// How 2D spatial RoPE pairs (W/X and H/Y axes) are laid out inside each attention head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoonVitRopeLayout {
    /// Native Moonshot checkpoints (`Kimi-VL`, `Kimi-K2.5`) and llama.cpp `kimivl` GGUF:
    /// adjacent complex pairs `(2j, 2j+1)` with interleaved axes `[W_0, H_0, W_1, H_1, ...]`.
    #[default]
    InterleavedAxisAdjacent,
    /// llama.cpp `kimik25` and `kimik3` mmproj GGUFs (permuted `(n_head, head_dim/4, 2, 2) -> (0, 2, 1, 3)`):
    /// adjacent complex pairs with W in `[0..head_dim/2)` and H in `[head_dim/2..head_dim)`.
    SplitAxisAdjacent,
    /// `transformers` `Kimi_K25` checkpoints (`PermuteForRope` on `q_proj`/`k_proj`):
    /// half-split (NeoX) pairs with interleaved axes `[W_0, H_0, W_1, H_1, ...]`.
    InterleavedAxisHalfSplit,
}

/// Interpolation mode used to resample the learned 2D position-embedding table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PosInterpMode {
    #[default]
    Bicubic,
    Bilinear,
}

/// Normalization layer used inside the MoonViT encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoonVitNormType {
    #[default]
    LayerNorm,
    RmsNorm,
}

/// Configuration for [`MoonVitModel`].
#[derive(Debug, Clone)]
pub struct MoonVitConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub num_channels: usize,
    pub init_pos_emb_height: usize,
    pub init_pos_emb_width: usize,
    /// `None` for 2D MoonViT (Kimi-VL); `Some(T)` for MoonViT3d (Kimi-K2.5 / GLM-5V / Kimi-K3).
    pub init_pos_emb_time: Option<usize>,
    pub merge_kernel_size: (usize, usize),
    pub layer_norm_eps: f64,
    pub rope_theta: f64,
    pub rope_layout: MoonVitRopeLayout,
    pub pos_interp_mode: PosInterpMode,
    pub norm_type: MoonVitNormType,
    pub patch_embed_proj_bias: bool,
    pub attn_bias: bool,
    pub linear_bias: bool,
}

impl MoonVitConfig {
    /// Weight element count of the MoonViT encoder (excluding the projector).
    pub fn encoder_weight_elems(&self) -> usize {
        let h = self.hidden_size;
        let qkv_out = self.num_attention_heads * self.head_dim;
        let norm_elems = match self.norm_type {
            MoonVitNormType::LayerNorm => 2 * h,
            MoonVitNormType::RmsNorm => h,
        };
        let patch = h * self.num_channels * self.patch_size * self.patch_size
            + if self.patch_embed_proj_bias { h } else { 0 };
        let pos = self.init_pos_emb_height * self.init_pos_emb_width * h;
        let attn_bias = if self.attn_bias { 3 * qkv_out + h } else { 0 };
        let mlp_bias = if self.linear_bias {
            self.intermediate_size + h
        } else {
            0
        };
        let layer = 2 * norm_elems
            + 3 * qkv_out * h
            + h * qkv_out
            + attn_bias
            + 2 * h * self.intermediate_size
            + mlp_bias;
        patch + pos + self.num_hidden_layers * layer + norm_elems
    }

    /// Weight element count of [`MoonVitPatchMergerProjector`].
    pub fn projector_weight_elems(&self, text_hidden_size: usize) -> usize {
        let h = self.hidden_size;
        let merged = h * self.merge_kernel_size.0 * self.merge_kernel_size.1;
        2 * h + merged * merged + merged + merged * text_hidden_size + text_hidden_size
    }

    /// Weight element count of [`MoonVitPatchMergerV2Projector`].
    pub fn projector_v2_weight_elems(&self, text_hidden_size: usize) -> usize {
        let h = self.hidden_size;
        let merged = h * self.merge_kernel_size.0 * self.merge_kernel_size.1;
        merged * merged + merged * text_hidden_size + text_hidden_size
    }

    /// Number of merged visual tokens emitted for a `(t, h, w)` patch grid.
    pub fn merged_token_count(&self, grid_h: usize, grid_w: usize) -> usize {
        (grid_h / self.merge_kernel_size.0) * (grid_w / self.merge_kernel_size.1)
    }

    pub fn default_rope_theta() -> f64 {
        DEFAULT_ROPE_THETA
    }
}

/// Exact Keys bicubic (a = -0.75) or bilinear 1D resampling matrix `(dst_size, src_size)` matching
/// `torch.nn.functional.interpolate(..., align_corners=False)`.
fn interp_axis_matrix(src_size: usize, dst_size: usize, mode: PosInterpMode) -> Vec<f32> {
    let mut mat = vec![0f32; dst_size * src_size];
    let scale = src_size as f32 / dst_size as f32;
    let max_idx = (src_size - 1) as isize;
    for i in 0..dst_size {
        let src = (i as f32 + 0.5) * scale - 0.5;
        let floor = src.floor() as isize;
        let row_base = i * src_size;
        match mode {
            PosInterpMode::Bilinear => {
                for offset in 0..=1_isize {
                    let tap = (floor + offset).clamp(0, max_idx) as usize;
                    let dist = (src - (floor + offset) as f32).abs();
                    let w = (1.0 - dist).max(0.0);
                    mat[row_base + tap] += w;
                }
            }
            PosInterpMode::Bicubic => {
                for offset in -1..=2_isize {
                    let tap = (floor + offset).clamp(0, max_idx) as usize;
                    let d = (src - (floor + offset) as f32).abs();
                    let w = if d <= 1.0 {
                        ((BICUBIC_A + 2.0) * d - (BICUBIC_A + 3.0)) * d * d + 1.0
                    } else if d < 2.0 {
                        ((BICUBIC_A * d - 5.0 * BICUBIC_A) * d + 8.0 * BICUBIC_A) * d
                            - 4.0 * BICUBIC_A
                    } else {
                        0.0
                    };
                    mat[row_base + tap] += w;
                }
            }
        }
    }
    mat
}

/// Resamples a `(src_h, src_w, c)` position table to `(dst_h * dst_w, c)` via separable 2D matmuls.
pub fn interpolate_2d_pos_emb(
    table: &Tensor,
    dst_h: usize,
    dst_w: usize,
    mode: PosInterpMode,
) -> Result<Tensor> {
    let (src_h, src_w, c) = table.dims3()?;
    if dst_h == src_h && dst_w == src_w {
        return table.reshape((dst_h * dst_w, c));
    }
    let dev = table.device();
    let dtype = table.dtype();
    let wh = Tensor::from_vec(interp_axis_matrix(src_h, dst_h, mode), (dst_h, src_h), dev)?;
    let ww = Tensor::from_vec(interp_axis_matrix(src_w, dst_w, mode), (dst_w, src_w), dev)?;
    let t_f32 = table.to_dtype(DType::F32)?;
    let after_h = wh
        .matmul(&t_f32.reshape((src_h, src_w * c))?)?
        .reshape((dst_h, src_w, c))?;
    let after_w = after_h
        .transpose(1, 2)?
        .contiguous()?
        .reshape((dst_h * c, src_w))?
        .matmul(&ww.t()?.contiguous()?)?
        .reshape((dst_h, c, dst_w))?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((dst_h * dst_w, c))?;
    after_w.to_dtype(dtype)
}

/// Fixed 1D sinusoidal temporal embedding `(num_frames, dim)` matching `get_1d_sincos_pos_embed`.
fn build_1d_sincos_time_emb(
    dim: usize,
    num_frames: usize,
    dev: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let half = dim / 2;
    let omega: Vec<f64> = (0..half)
        .map(|k| 1.0 / DEFAULT_ROPE_THETA.powf(k as f64 / half as f64))
        .collect();
    let mut data = vec![0f32; num_frames * dim];
    for t in 0..num_frames {
        let base = t * dim;
        for (k, &w) in omega.iter().enumerate() {
            let angle = t as f64 * w;
            data[base + k] = angle.sin() as f32;
            data[base + half + k] = angle.cos() as f32;
        }
    }
    Tensor::from_vec(data, (num_frames, dim), dev)?.to_dtype(dtype)
}

/// Computes `(cos, sin)` of shape `(t * h * w, head_dim / 2)` for 2D axial vision RoPE.
fn build_moonvit_rope(
    (t, h, w): (usize, usize, usize),
    head_dim: usize,
    theta: f64,
    layout: MoonVitRopeLayout,
    dev: &Device,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let inv_freq: Vec<f64> = (0..quarter)
        .map(|k| 1.0 / theta.powf((4 * k) as f64 / head_dim as f64))
        .collect();
    let frame_tokens = h * w;
    let mut frame_cos = vec![0f32; frame_tokens * half];
    let mut frame_sin = vec![0f32; frame_tokens * half];
    for y in 0..h {
        for x in 0..w {
            let base = (y * w + x) * half;
            for (k, &freq) in inv_freq.iter().enumerate() {
                let ax = x as f64 * freq;
                let ay = y as f64 * freq;
                match layout {
                    MoonVitRopeLayout::InterleavedAxisAdjacent
                    | MoonVitRopeLayout::InterleavedAxisHalfSplit => {
                        frame_cos[base + 2 * k] = ax.cos() as f32;
                        frame_cos[base + 2 * k + 1] = ay.cos() as f32;
                        frame_sin[base + 2 * k] = ax.sin() as f32;
                        frame_sin[base + 2 * k + 1] = ay.sin() as f32;
                    }
                    MoonVitRopeLayout::SplitAxisAdjacent => {
                        frame_cos[base + k] = ax.cos() as f32;
                        frame_cos[base + quarter + k] = ay.cos() as f32;
                        frame_sin[base + k] = ax.sin() as f32;
                        frame_sin[base + quarter + k] = ay.sin() as f32;
                    }
                }
            }
        }
    }
    let (cos_vec, sin_vec) = if t == 1 {
        (frame_cos, frame_sin)
    } else {
        let mut c = Vec::with_capacity(t * frame_cos.len());
        let mut s = Vec::with_capacity(t * frame_sin.len());
        for _ in 0..t {
            c.extend_from_slice(&frame_cos);
            s.extend_from_slice(&frame_sin);
        }
        (c, s)
    };
    let n = t * frame_tokens;
    Ok((
        Tensor::from_vec(cos_vec, (n, half), dev)?.to_dtype(dtype)?,
        Tensor::from_vec(sin_vec, (n, half), dev)?.to_dtype(dtype)?,
    ))
}

enum MoonVitNorm {
    LayerNorm(LayerNorm),
    RmsNorm(RmsNorm),
}

impl MoonVitNorm {
    fn load(
        size: usize,
        eps: f64,
        norm_type: MoonVitNormType,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        match norm_type {
            MoonVitNormType::LayerNorm => Ok(Self::LayerNorm(layer_norm(size, eps, vb)?)),
            MoonVitNormType::RmsNorm => Ok(Self::RmsNorm(RmsNorm::new(size, eps, vb)?)),
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::LayerNorm(ln) => ln.forward(x),
            Self::RmsNorm(rn) => rn.forward(x),
        }
    }

    fn add_to(&self, uvb: &UnVarBuilder) {
        match self {
            Self::LayerNorm(ln) => uvb.add(ln),
            Self::RmsNorm(rn) => uvb.add(rn),
        }
    }
}

struct MoonVisionPatchEmbed {
    weight: Tensor, // (hidden, C * patch * patch)
    bias: Option<Tensor>,
    pos_emb: Tensor, // (init_h, init_w, hidden)
    time_emb: Option<Tensor>,
    num_channels: usize,
    patch_size: usize,
    pos_interp_mode: PosInterpMode,
}

impl MoonVisionPatchEmbed {
    fn load(vb: ShardedVarBuilder, cfg: &MoonVitConfig, transformers_layout: bool) -> Result<Self> {
        let flat = cfg.num_channels * cfg.patch_size * cfg.patch_size;
        let proj = vb.pp("proj");
        let w = proj.get(
            (
                cfg.hidden_size,
                cfg.num_channels,
                cfg.patch_size,
                cfg.patch_size,
            ),
            "weight",
        )?;
        let bias = if cfg.patch_embed_proj_bias {
            Some(proj.get(cfg.hidden_size, "bias")?)
        } else {
            None
        };
        let pos_vb = vb.pp("pos_emb");
        let pos_name = if transformers_layout {
            "position_embeddings"
        } else {
            "weight"
        };
        // `kimivl` GGUF flattens pos_emb to (H*W, C); HF and `kimik25` GGUF store (H, W, C).
        let pos_emb = match pos_vb.get(
            (
                cfg.init_pos_emb_height,
                cfg.init_pos_emb_width,
                cfg.hidden_size,
            ),
            pos_name,
        ) {
            Ok(t) => t,
            Err(_) => pos_vb
                .get(
                    (
                        cfg.init_pos_emb_height * cfg.init_pos_emb_width,
                        cfg.hidden_size,
                    ),
                    pos_name,
                )?
                .reshape((
                    cfg.init_pos_emb_height,
                    cfg.init_pos_emb_width,
                    cfg.hidden_size,
                ))?,
        };
        let time_emb = cfg
            .init_pos_emb_time
            .map(|t| build_1d_sincos_time_emb(cfg.hidden_size, t, w.device(), w.dtype()))
            .transpose()?;
        Ok(Self {
            weight: w.reshape((cfg.hidden_size, flat))?,
            bias,
            pos_emb,
            time_emb,
            num_channels: cfg.num_channels,
            patch_size: cfg.patch_size,
            pos_interp_mode: cfg.pos_interp_mode,
        })
    }

    fn forward(&self, pixel_values: &Tensor, t: usize, h: usize, w: usize) -> Result<Tensor> {
        let n = pixel_values.dim(0)?;
        let flat = self.num_channels * self.patch_size * self.patch_size;
        let x = pixel_values
            .reshape((n, flat))?
            .to_dtype(self.weight.dtype())?;
        let x = x.matmul(&self.weight.t()?)?;
        let x = match &self.bias {
            Some(bias) => x.broadcast_add(bias)?,
            None => x,
        };
        let pos_2d = interpolate_2d_pos_emb(&self.pos_emb, h, w, self.pos_interp_mode)?;
        let pos = if t == 1 {
            pos_2d
        } else {
            let Some(ref time_emb) = self.time_emb else {
                inference_tensor::bail!(
                    "MoonViT received temporal grid t={t}, but temporal embeddings are disabled"
                );
            };
            let max_t = time_emb.dim(0)?;
            if t > max_t {
                inference_tensor::bail!(
                    "MoonViT3d temporal chunk t={t} exceeds init_pos_emb_time={max_t}"
                );
            }
            let c = pos_2d.dim(1)?;
            let pos_2d_rep = pos_2d.unsqueeze(0)?.broadcast_as((t, h * w, c))?;
            let time_slice = time_emb.narrow(0, 0, t)?.unsqueeze(1)?;
            pos_2d_rep
                .broadcast_add(&time_slice)?
                .reshape((t * h * w, c))?
        };
        x.broadcast_add(&pos.to_dtype(x.dtype())?)
    }
}

enum QkvProj {
    Fused(Linear),
    Split { q: Linear, k: Linear, v: Linear },
}

struct MoonVitEncoderLayer {
    norm0: MoonVitNorm,
    norm1: MoonVitNorm,
    qkv: QkvProj,
    wo: Linear,
    fc0: Linear,
    fc1: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    is_neox_rope: bool,
}

fn load_linear(in_dim: usize, out_dim: usize, bias: bool, vb: ShardedVarBuilder) -> Result<Linear> {
    if bias {
        linear(in_dim, out_dim, vb)
    } else {
        linear_no_bias(in_dim, out_dim, vb)
    }
}

impl MoonVitEncoderLayer {
    fn load(
        vb: ShardedVarBuilder,
        cfg: &MoonVitConfig,
        transformers_layout: bool,
        rope_layout: MoonVitRopeLayout,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let qkv_dim = cfg.num_attention_heads * cfg.head_dim;
        let (norm0, norm1, qkv, wo, fc0, fc1) = if transformers_layout {
            let attn = vb.pp("attn");
            let mlp = vb.pp("mlp");
            (
                MoonVitNorm::load(h, cfg.layer_norm_eps, cfg.norm_type, vb.pp("norm1"))?,
                MoonVitNorm::load(h, cfg.layer_norm_eps, cfg.norm_type, vb.pp("norm2"))?,
                QkvProj::Split {
                    q: load_linear(h, qkv_dim, cfg.attn_bias, attn.pp("q_proj"))?,
                    k: load_linear(h, qkv_dim, cfg.attn_bias, attn.pp("k_proj"))?,
                    v: load_linear(h, qkv_dim, cfg.attn_bias, attn.pp("v_proj"))?,
                },
                load_linear(qkv_dim, h, cfg.attn_bias, attn.pp("proj"))?,
                load_linear(h, cfg.intermediate_size, cfg.linear_bias, mlp.pp("fc1"))?,
                load_linear(cfg.intermediate_size, h, cfg.linear_bias, mlp.pp("fc2"))?,
            )
        } else {
            let qkv = if contains_tensor_or_weight_source(&vb.pp("wqkv"), "weight") {
                QkvProj::Fused(load_linear(h, 3 * qkv_dim, cfg.attn_bias, vb.pp("wqkv"))?)
            } else {
                QkvProj::Split {
                    q: load_linear(h, qkv_dim, cfg.attn_bias, vb.pp("wq"))?,
                    k: load_linear(h, qkv_dim, cfg.attn_bias, vb.pp("wk"))?,
                    v: load_linear(h, qkv_dim, cfg.attn_bias, vb.pp("wv"))?,
                }
            };
            let mlp = vb.pp("mlp");
            (
                MoonVitNorm::load(h, cfg.layer_norm_eps, cfg.norm_type, vb.pp("norm0"))?,
                MoonVitNorm::load(h, cfg.layer_norm_eps, cfg.norm_type, vb.pp("norm1"))?,
                qkv,
                load_linear(qkv_dim, h, cfg.attn_bias, vb.pp("wo"))?,
                load_linear(h, cfg.intermediate_size, cfg.linear_bias, mlp.pp("fc0"))?,
                load_linear(cfg.intermediate_size, h, cfg.linear_bias, mlp.pp("fc1"))?,
            )
        };
        Ok(Self {
            norm0,
            norm1,
            qkv,
            wo,
            fc0,
            fc1,
            num_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
            scale: (cfg.head_dim as f32).powf(-0.5),
            is_neox_rope: matches!(rope_layout, MoonVitRopeLayout::InterleavedAxisHalfSplit),
        })
    }

    fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let n = x.dim(0)?;
        let h_norm = self.norm0.forward(x)?;
        let qkv_dim = self.num_heads * self.head_dim;
        let (q_raw, k_raw, v_raw) = match &self.qkv {
            QkvProj::Fused(proj) => {
                let qkv = proj.forward(&h_norm)?;
                (
                    qkv.narrow(1, 0, qkv_dim)?,
                    qkv.narrow(1, qkv_dim, qkv_dim)?,
                    qkv.narrow(1, 2 * qkv_dim, qkv_dim)?,
                )
            }
            QkvProj::Split { q, k, v } => (
                q.forward(&h_norm)?,
                k.forward(&h_norm)?,
                v.forward(&h_norm)?,
            ),
        };
        let to_heads = |t: Tensor| {
            t.reshape((1, n, self.num_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let (q, k) = inference_quant::rotary::apply_rotary_qk_preselected(
            &to_heads(q_raw)?,
            &to_heads(k_raw)?,
            cos,
            sin,
            self.is_neox_rope,
        )?;
        let v = to_heads(v_raw)?;

        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            sliding_window: None,
            softcap: None,
            softmax_scale: self.scale,
            sinks: None,
            chunk: None,
        };
        let flash_params = FlashParams::empty(false);
        let ctx = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::None,
            Some(&flash_params),
            &sdpa_params,
        )?;
        let ctx = ctx
            .squeeze(0)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n, qkv_dim))?;
        let x = (x + self.wo.forward(&ctx)?)?;

        let mlp_in = self.norm1.forward(&x)?;
        let mlp_mid = Activation::GeluPytorchTanh.forward(&self.fc0.forward(&mlp_in)?)?;
        &x + self.fc1.forward(&mlp_mid)?
    }
}

/// Shared MoonViT / MoonViT3d vision encoder (`patch_embed` + `encoder` + spatial/temporal patch merger).
pub struct MoonVitModel {
    patch_embed: MoonVisionPatchEmbed,
    blocks: Vec<MoonVitEncoderLayer>,
    final_layernorm: MoonVitNorm,
    cfg: MoonVitConfig,
    rope_layout: MoonVitRopeLayout,
    transformers_layout: bool,
}

impl MoonVitModel {
    pub fn load(vb: ShardedVarBuilder, cfg: &MoonVitConfig) -> Result<Self> {
        let transformers_layout =
            !contains_tensor_or_weight_source(&vb.pp("encoder").pp("blocks").pp(0), "norm0.weight")
                && contains_tensor_or_weight_source(&vb.pp("layers").pp(0), "norm1.weight");
        let rope_layout = if transformers_layout {
            MoonVitRopeLayout::InterleavedAxisHalfSplit
        } else {
            cfg.rope_layout
        };
        let patch_embed =
            MoonVisionPatchEmbed::load(vb.pp("patch_embed"), cfg, transformers_layout)?;
        let blocks_vb = if transformers_layout {
            vb.pp("layers")
        } else {
            vb.pp("encoder").pp("blocks")
        };
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            blocks.push(MoonVitEncoderLayer::load(
                blocks_vb.pp(i),
                cfg,
                transformers_layout,
                rope_layout,
            )?);
        }
        let final_ln_vb = if transformers_layout {
            vb.pp("final_layernorm")
        } else {
            vb.pp("encoder").pp("final_layernorm")
        };
        let final_layernorm = MoonVitNorm::load(
            cfg.hidden_size,
            cfg.layer_norm_eps,
            cfg.norm_type,
            final_ln_vb,
        )?;
        Ok(Self {
            patch_embed,
            blocks,
            final_layernorm,
            cfg: cfg.clone(),
            rope_layout,
            transformers_layout,
        })
    }

    /// Encodes one image (`t == 1`) or temporal video chunk (`t >= 1`) of patches `(t*h*w, C, ps, ps)`
    /// into spatially merged (and temporally pooled when `t > 1`) features `((h/kh)*(w/kw), kh*kw, hidden)`.
    pub fn forward_clip(
        &self,
        pixel_values: &Tensor,
        (t, h, w): (usize, usize, usize),
    ) -> Result<Tensor> {
        let (kh, kw) = self.cfg.merge_kernel_size;
        if h % kh != 0 || w % kw != 0 {
            inference_tensor::bail!(
                "MoonViT grid ({h}, {w}) must be divisible by merge_kernel_size ({kh}, {kw})"
            );
        }
        let mut x = self.patch_embed.forward(pixel_values, t, h, w)?;
        let (cos, sin) = build_moonvit_rope(
            (t, h, w),
            self.cfg.head_dim,
            self.cfg.rope_theta,
            self.rope_layout,
            x.device(),
            x.dtype(),
        )?;
        for block in &self.blocks {
            x = block.forward(&x, &cos, &sin)?;
        }
        let x = self.final_layernorm.forward(&x)?;
        tpool_patch_merge(&x, (t, h, w), (kh, kw))
    }

    pub fn config(&self) -> &MoonVitConfig {
        &self.cfg
    }

    pub fn residual_tensors(&self, root: &str) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_v = uvb.pp(root);
        let pe = uvb_v.pp("patch_embed");
        let conv_w = self
            .patch_embed
            .weight
            .reshape((
                self.cfg.hidden_size,
                self.cfg.num_channels,
                self.cfg.patch_size,
                self.cfg.patch_size,
            ))
            .expect("MoonViT patch embed weight reshape");
        pe.pp("proj").add_tensor("weight", conv_w);
        if let Some(ref bias) = self.patch_embed.bias {
            pe.pp("proj").add_tensor("bias", bias.clone());
        }
        let pos_name = if self.transformers_layout {
            "position_embeddings"
        } else {
            "weight"
        };
        pe.pp("pos_emb")
            .add_tensor(pos_name, self.patch_embed.pos_emb.clone());

        let (blocks_uvb, ln_uvb) = if self.transformers_layout {
            (uvb_v.pp("layers"), uvb_v.pp("final_layernorm"))
        } else {
            let enc = uvb_v.pp("encoder");
            (enc.pp("blocks"), enc.pp("final_layernorm"))
        };
        for (i, block) in self.blocks.iter().enumerate() {
            let b = blocks_uvb.pp(i);
            if self.transformers_layout {
                block.norm0.add_to(&b.pp("norm1"));
                block.norm1.add_to(&b.pp("norm2"));
                let attn = b.pp("attn");
                if let QkvProj::Split { q, k, v } = &block.qkv {
                    attn.pp("q_proj").add(q);
                    attn.pp("k_proj").add(k);
                    attn.pp("v_proj").add(v);
                }
                attn.pp("proj").add(&block.wo);
                b.pp("mlp").pp("fc1").add(&block.fc0);
                b.pp("mlp").pp("fc2").add(&block.fc1);
            } else {
                block.norm0.add_to(&b.pp("norm0"));
                block.norm1.add_to(&b.pp("norm1"));
                match &block.qkv {
                    QkvProj::Fused(qkv) => b.pp("wqkv").add(qkv),
                    QkvProj::Split { q, k, v } => {
                        b.pp("wq").add(q);
                        b.pp("wk").add(k);
                        b.pp("wv").add(v);
                    }
                }
                b.pp("wo").add(&block.wo);
                b.pp("mlp").pp("fc0").add(&block.fc0);
                b.pp("mlp").pp("fc1").add(&block.fc1);
            }
        }
        self.final_layernorm.add_to(&ln_uvb);
        uvb.to_safetensors()
    }
}

/// Spatial `(kh, kw)` patch merge with temporal mean pooling across `t` frames (`sd2_tpool`).
pub fn tpool_patch_merge(
    x: &Tensor,
    (t, h, w): (usize, usize, usize),
    (kh, kw): (usize, usize),
) -> Result<Tensor> {
    let d = x.dim(1)?;
    let new_h = h / kh;
    let new_w = w / kw;
    let reshaped = x
        .reshape((t, new_h, kh, new_w, kw, d))?
        .permute((0, 1, 3, 2, 4, 5))?
        .contiguous()?;
    let pooled = if t == 1 {
        reshaped.squeeze(0)?
    } else {
        reshaped.mean(0)?
    };
    pooled.reshape((new_h * new_w, kh * kw, d))
}

#[derive(Clone, Copy)]
enum ProjectorNaming {
    /// `pre_norm`, `linear_1`, `linear_2` (Kimi-VL, GLM-5V, GGUF).
    Linear12,
    /// `pre_norm`, `proj.0`, `proj.2` (Kimi-K2.5 HF remote code).
    Proj02,
    /// `pre_norm`, `in_proj`, `out_proj` (`transformers` Kimi-K2.5/K2.6).
    InOutProj,
}

/// PatchMergerMLP projector: `LayerNorm(d) -> flatten(kh*kw*d) -> Linear -> GELU -> Linear`.
pub struct MoonVitPatchMergerProjector {
    pre_norm: LayerNorm,
    linear_1: Linear,
    linear_2: Linear,
    merged_dim: usize,
    naming: ProjectorNaming,
}

impl MoonVitPatchMergerProjector {
    pub fn load(
        vb: ShardedVarBuilder,
        vision_hidden_size: usize,
        merge_kernel_size: (usize, usize),
        text_hidden_size: usize,
        ln_eps: f64,
    ) -> Result<Self> {
        let merged_dim = vision_hidden_size * merge_kernel_size.0 * merge_kernel_size.1;
        let pre_norm = layer_norm(vision_hidden_size, ln_eps, vb.pp("pre_norm"))?;
        let (naming, l1_vb, l2_vb) =
            if contains_tensor_or_weight_source(&vb.pp("linear_1"), "weight") {
                (
                    ProjectorNaming::Linear12,
                    vb.pp("linear_1"),
                    vb.pp("linear_2"),
                )
            } else if contains_tensor_or_weight_source(&vb.pp("proj").pp("0"), "weight") {
                (
                    ProjectorNaming::Proj02,
                    vb.pp("proj").pp("0"),
                    vb.pp("proj").pp("2"),
                )
            } else {
                (
                    ProjectorNaming::InOutProj,
                    vb.pp("in_proj"),
                    vb.pp("out_proj"),
                )
            };
        let linear_1 = linear(merged_dim, merged_dim, l1_vb)?;
        let linear_2 = linear(merged_dim, text_hidden_size, l2_vb)?;
        Ok(Self {
            pre_norm,
            linear_1,
            linear_2,
            merged_dim,
            naming,
        })
    }

    pub fn forward(&self, merged: &Tensor) -> Result<Tensor> {
        let n_merged = merged.dim(0)?;
        let normed = self
            .pre_norm
            .forward(merged)?
            .reshape((n_merged, self.merged_dim))?;
        let hidden = self.linear_1.forward(&normed)?.gelu_erf()?;
        self.linear_2.forward(&hidden)
    }

    pub fn residual_tensors(&self, root: &str) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let p = uvb.pp(root);
        p.pp("pre_norm").add(&self.pre_norm);
        match self.naming {
            ProjectorNaming::Linear12 => {
                p.pp("linear_1").add(&self.linear_1);
                p.pp("linear_2").add(&self.linear_2);
            }
            ProjectorNaming::Proj02 => {
                p.pp("proj").pp("0").add(&self.linear_1);
                p.pp("proj").pp("2").add(&self.linear_2);
            }
            ProjectorNaming::InOutProj => {
                p.pp("in_proj").add(&self.linear_1);
                p.pp("out_proj").add(&self.linear_2);
            }
        }
        uvb.to_safetensors()
    }
}

/// PatchMergerMLPV2 projector: `flatten(kh*kw*d) -> Linear(no bias) -> GELU -> Linear(no bias) -> RMSNorm`.
pub struct MoonVitPatchMergerV2Projector {
    linear_1: Linear,
    linear_2: Linear,
    post_norm: RmsNorm,
    merged_dim: usize,
}

impl MoonVitPatchMergerV2Projector {
    pub fn load(
        vb: ShardedVarBuilder,
        vision_hidden_size: usize,
        merge_kernel_size: (usize, usize),
        text_hidden_size: usize,
        post_norm_eps: f64,
    ) -> Result<Self> {
        let merged_dim = vision_hidden_size * merge_kernel_size.0 * merge_kernel_size.1;
        let linear_1 = linear_no_bias(merged_dim, merged_dim, vb.pp("proj").pp("0"))?;
        let linear_2 = linear_no_bias(merged_dim, text_hidden_size, vb.pp("proj").pp("2"))?;
        let post_norm = RmsNorm::new(text_hidden_size, post_norm_eps, vb.pp("post_norm"))?;
        Ok(Self {
            linear_1,
            linear_2,
            post_norm,
            merged_dim,
        })
    }

    pub fn forward(&self, merged: &Tensor) -> Result<Tensor> {
        let n_merged = merged.dim(0)?;
        let flat = merged.reshape((n_merged, self.merged_dim))?;
        let hidden = self.linear_1.forward(&flat)?.gelu_erf()?;
        let out = self.linear_2.forward(&hidden)?;
        self.post_norm.forward(&out)
    }

    pub fn residual_tensors(&self, root: &str) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let p = uvb.pp(root);
        p.pp("proj").pp("0").add(&self.linear_1);
        p.pp("proj").pp("2").add(&self.linear_2);
        p.pp("post_norm").add(&self.post_norm);
        uvb.to_safetensors()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bicubic_preserves_identity_and_constant_field() -> Result<()> {
        let table = Tensor::ones((4, 4, 3), DType::F32, &Device::Cpu)?;
        let same = interpolate_2d_pos_emb(&table, 4, 4, PosInterpMode::Bicubic)?;
        assert_eq!(same.dims(), &[16, 3]);
        let resized = interpolate_2d_pos_emb(&table, 6, 8, PosInterpMode::Bicubic)?;
        assert_eq!(resized.dims(), &[48, 3]);
        let vals = resized.flatten_all()?.to_vec1::<f32>()?;
        for v in vals {
            assert!((v - 1.0).abs() < 1e-5, "expected 1.0, got {v}");
        }
        Ok(())
    }

    #[test]
    fn rope_layouts_match_under_channel_permutation() -> Result<()> {
        // Verify that permuting Q/K with llama.cpp's (n_head, head_dim/4, 2, 2) -> (0, 2, 1, 3)
        // and applying SplitAxisAdjacent produces the exact same dot products as InterleavedAxisAdjacent.
        let dev = &Device::Cpu;
        let (h, w, n_head, head_dim) = (2, 3, 2, 16);
        let n = h * w;
        let q_data: Vec<f32> = (0..(n * n_head * head_dim))
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let k_data: Vec<f32> = (0..(n * n_head * head_dim))
            .map(|i| ((i as f32) * 0.17 + 0.3).cos())
            .collect();
        let q = Tensor::from_vec(q_data, (1, n_head, n, head_dim), dev)?;
        let k = Tensor::from_vec(k_data, (1, n_head, n, head_dim), dev)?;

        let (cos_i, sin_i) = build_moonvit_rope(
            (1, h, w),
            head_dim,
            DEFAULT_ROPE_THETA,
            MoonVitRopeLayout::InterleavedAxisAdjacent,
            dev,
            DType::F32,
        )?;
        let (qi, ki) =
            inference_quant::rotary::apply_rotary_qk_preselected(&q, &k, &cos_i, &sin_i, false)?;
        let scores_i = qi.matmul(&ki.transpose(2, 3)?)?;

        let permute_split = |t: &Tensor| -> Result<Tensor> {
            t.reshape((1, n_head, n, head_dim / 4, 2, 2))?
                .permute((0, 1, 2, 4, 3, 5))?
                .contiguous()?
                .reshape((1, n_head, n, head_dim))
        };
        let (cos_s, sin_s) = build_moonvit_rope(
            (1, h, w),
            head_dim,
            DEFAULT_ROPE_THETA,
            MoonVitRopeLayout::SplitAxisAdjacent,
            dev,
            DType::F32,
        )?;
        let (qs, ks) = inference_quant::rotary::apply_rotary_qk_preselected(
            &permute_split(&q)?,
            &permute_split(&k)?,
            &cos_s,
            &sin_s,
            false,
        )?;
        let scores_s = qs.matmul(&ks.transpose(2, 3)?)?;
        let diff_s = (&scores_i - &scores_s)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(diff_s < 1e-5, "split-axis RoPE diff {diff_s}");

        let permute_neox = |t: &Tensor| -> Result<Tensor> {
            t.reshape((1, n_head, n, head_dim / 2, 2))?
                .transpose(3, 4)?
                .contiguous()?
                .reshape((1, n_head, n, head_dim))
        };
        let (cos_n, sin_n) = build_moonvit_rope(
            (1, h, w),
            head_dim,
            DEFAULT_ROPE_THETA,
            MoonVitRopeLayout::InterleavedAxisHalfSplit,
            dev,
            DType::F32,
        )?;
        let (qn, kn) = inference_quant::rotary::apply_rotary_qk_preselected(
            &permute_neox(&q)?,
            &permute_neox(&k)?,
            &cos_n,
            &sin_n,
            true,
        )?;
        let scores_n = qn.matmul(&kn.transpose(2, 3)?)?;
        let diff_n = (&scores_i - &scores_n)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(diff_n < 1e-5, "half-split RoPE diff {diff_n}");
        Ok(())
    }

    #[test]
    fn tpool_patch_merge_averages_frames() -> Result<()> {
        let dev = &Device::Cpu;
        // t=2, h=2, w=2, d=2: frame 0 has all 1.0, frame 1 has all 3.0 -> mean is 2.0.
        let mut data = vec![1.0f32; 4 * 2];
        data.extend(vec![3.0f32; 4 * 2]);
        let x = Tensor::from_vec(data, (8, 2), dev)?;
        let out = tpool_patch_merge(&x, (2, 2, 2), (2, 2))?;
        assert_eq!(out.dims(), &[1, 4, 2]);
        let vals = out.flatten_all()?.to_vec1::<f32>()?;
        assert!(vals.iter().all(|&v| (v - 2.0).abs() < 1e-6));
        Ok(())
    }

    #[test]
    fn rmsnorm_bias_free_moonvit_and_patch_merger_v2() -> Result<()> {
        let dev = &Device::Cpu;
        let cfg = MoonVitConfig {
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            head_dim: 12,
            patch_size: 2,
            num_channels: 3,
            init_pos_emb_height: 4,
            init_pos_emb_width: 4,
            init_pos_emb_time: Some(2),
            merge_kernel_size: (2, 2),
            layer_norm_eps: f64::from(f32::EPSILON),
            rope_theta: DEFAULT_ROPE_THETA,
            rope_layout: MoonVitRopeLayout::InterleavedAxisAdjacent,
            pos_interp_mode: PosInterpMode::Bilinear,
            norm_type: MoonVitNormType::RmsNorm,
            patch_embed_proj_bias: false,
            attn_bias: false,
            linear_bias: false,
        };
        let qkv_dim = cfg.num_attention_heads * cfg.head_dim;
        let text_hidden = 24;
        let merged_dim = cfg.hidden_size * 4;
        let mut tensors = std::collections::HashMap::new();
        tensors.insert(
            "vision_tower.patch_embed.proj.weight".to_string(),
            Tensor::randn(0f32, 0.1, (cfg.hidden_size, 3, 2, 2), dev)?,
        );
        tensors.insert(
            "vision_tower.patch_embed.pos_emb.weight".to_string(),
            Tensor::randn(0f32, 0.1, (4, 4, cfg.hidden_size), dev)?,
        );
        tensors.insert(
            "vision_tower.encoder.blocks.0.norm0.weight".to_string(),
            Tensor::ones(cfg.hidden_size, DType::F32, dev)?,
        );
        tensors.insert(
            "vision_tower.encoder.blocks.0.norm1.weight".to_string(),
            Tensor::ones(cfg.hidden_size, DType::F32, dev)?,
        );
        tensors.insert(
            "vision_tower.encoder.blocks.0.wqkv.weight".to_string(),
            Tensor::randn(0f32, 0.1, (3 * qkv_dim, cfg.hidden_size), dev)?,
        );
        tensors.insert(
            "vision_tower.encoder.blocks.0.wo.weight".to_string(),
            Tensor::randn(0f32, 0.1, (cfg.hidden_size, qkv_dim), dev)?,
        );
        tensors.insert(
            "vision_tower.encoder.blocks.0.mlp.fc0.weight".to_string(),
            Tensor::randn(0f32, 0.1, (cfg.intermediate_size, cfg.hidden_size), dev)?,
        );
        tensors.insert(
            "vision_tower.encoder.blocks.0.mlp.fc1.weight".to_string(),
            Tensor::randn(0f32, 0.1, (cfg.hidden_size, cfg.intermediate_size), dev)?,
        );
        tensors.insert(
            "vision_tower.encoder.final_layernorm.weight".to_string(),
            Tensor::ones(cfg.hidden_size, DType::F32, dev)?,
        );
        tensors.insert(
            "mm_projector.proj.0.weight".to_string(),
            Tensor::randn(0f32, 0.1, (merged_dim, merged_dim), dev)?,
        );
        tensors.insert(
            "mm_projector.proj.2.weight".to_string(),
            Tensor::randn(0f32, 0.1, (text_hidden, merged_dim), dev)?,
        );
        tensors.insert(
            "mm_projector.post_norm.weight".to_string(),
            Tensor::ones(text_hidden, DType::F32, dev)?,
        );
        let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let vision = MoonVitModel::load(vb.pp("vision_tower"), &cfg)?;
        let projector = MoonVitPatchMergerV2Projector::load(
            vb.pp("mm_projector"),
            cfg.hidden_size,
            cfg.merge_kernel_size,
            text_hidden,
            1e-5,
        )?;
        let pv = Tensor::randn(0f32, 0.5, (2 * 6 * 4, 3, 2, 2), dev)?;
        let merged = vision.forward_clip(&pv, (2, 6, 4))?;
        assert_eq!(merged.dims(), &[6, 4, cfg.hidden_size]);
        let projected = projector.forward(&merged)?;
        assert_eq!(projected.dims(), &[6, text_hidden]);
        let vr = vision.residual_tensors("vision_tower");
        assert!(vr.iter().all(|(k, _)| !k.ends_with(".bias")));
        assert_eq!(
            vr.iter().map(|(_, t)| t.elem_count()).sum::<usize>(),
            cfg.encoder_weight_elems()
        );
        let pr = projector.residual_tensors("mm_projector");
        assert_eq!(
            pr.iter().map(|(_, t)| t.elem_count()).sum::<usize>(),
            cfg.projector_v2_weight_elems(text_hidden)
        );
        Ok(())
    }
}
