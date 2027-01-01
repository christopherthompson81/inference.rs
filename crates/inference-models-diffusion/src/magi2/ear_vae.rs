//! MAGI-2 εar-VAE stereo 44.1 kHz audio decoder (`earlab/EAR_VAE`).
//!
//! Converts normalized 64-channel audio latents `[A, 64]` into stereo waveforms
//! `[2, A * 1024]` at 44,100 Hz via a 2-layer rotary latent transformer and an
//! Oobleck SnakeBeta transposed-convolution decoder.

use std::path::Path;

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Linear, ops};
use inference_tensor::{D, DType, Device, Module, Result, Tensor};
use serde::{Deserialize, Serialize};

use crate::ltx2::open_safetensors;

/// Configuration for `EarVae` (defaults match the 44.1 kHz stereo εar-VAE used by MAGI-2).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EarVaeConfig {
    #[serde(default = "default_channels")]
    pub channels: usize,
    #[serde(default = "default_latent_dim")]
    pub latent_dim: usize,
    #[serde(default = "default_out_channels")]
    pub out_channels: usize,
    #[serde(default = "default_c_mults")]
    pub c_mults: Vec<usize>,
    #[serde(default = "default_strides")]
    pub strides: Vec<usize>,
    #[serde(default = "default_transformer_depth")]
    pub transformer_depth: usize,
    #[serde(default = "default_transformer_dim_heads")]
    pub transformer_dim_heads: usize,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
}

fn default_channels() -> usize {
    128
}
fn default_latent_dim() -> usize {
    64
}
fn default_out_channels() -> usize {
    2
}
fn default_c_mults() -> Vec<usize> {
    vec![1, 2, 4, 8, 16]
}
fn default_strides() -> Vec<usize> {
    vec![2, 4, 4, 4, 8]
}
fn default_transformer_depth() -> usize {
    2
}
fn default_transformer_dim_heads() -> usize {
    32
}
fn default_sample_rate() -> u32 {
    44_100
}

impl Default for EarVaeConfig {
    fn default() -> Self {
        Self {
            channels: default_channels(),
            latent_dim: default_latent_dim(),
            out_channels: default_out_channels(),
            c_mults: default_c_mults(),
            strides: default_strides(),
            transformer_depth: default_transformer_depth(),
            transformer_dim_heads: default_transformer_dim_heads(),
            sample_rate: default_sample_rate(),
        }
    }
}

impl EarVaeConfig {
    pub fn hop_length(&self) -> usize {
        self.strides.iter().product()
    }
}

/// Resolves `torch.nn.utils.weight_norm` (`weight_g` + `weight_v`) or a pre-fused `weight`.
fn load_weight_norm(shape: (usize, usize, usize), vb: ShardedVarBuilder) -> Result<Tensor> {
    if let (Ok(wg), Ok(wv)) = (
        vb.get((shape.0, 1, 1), "weight_g"),
        vb.get(shape, "weight_v"),
    ) {
        let dtype = wv.dtype();
        let wv_f = wv.to_dtype(DType::F32)?;
        let wg_f = wg.to_dtype(DType::F32)?;
        let norm = wv_f
            .sqr()?
            .sum_keepdim(2)?
            .sum_keepdim(1)?
            .sqrt()?
            .clamp(1e-12f32, f32::MAX)?;
        let w = wv_f.broadcast_div(&norm)?.broadcast_mul(&wg_f)?;
        w.to_dtype(dtype)
    } else {
        vb.get(shape, "weight")
    }
}

/// Weight-normalized 1D convolution.
struct WnConv1d {
    weight: Tensor,
    bias: Option<Tensor>,
    padding: usize,
    stride: usize,
    dilation: usize,
}

impl WnConv1d {
    #[allow(clippy::too_many_arguments)]
    fn load(
        in_c: usize,
        out_c: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        has_bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let weight = load_weight_norm((out_c, in_c, kernel), vb.clone())?;
        let bias = if has_bias {
            vb.get(out_c, "bias").ok()
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            padding,
            stride,
            dilation,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig = x.dtype();
        let x_w = x.to_dtype(self.weight.dtype())?;
        let mut y = x_w.conv1d(&self.weight, self.padding, self.stride, self.dilation, 1)?;
        if let Some(bias) = &self.bias {
            let c_out = bias.dim(0)?;
            let b_t = bias.to_dtype(y.dtype())?.reshape((1, c_out, 1))?;
            y = y.broadcast_add(&b_t)?;
        }
        y.to_dtype(orig)
    }
}

/// Weight-normalized 1D transposed convolution.
struct WnConvTranspose1d {
    weight: Tensor,
    bias: Option<Tensor>,
    padding: usize,
    stride: usize,
}

impl WnConvTranspose1d {
    fn load(
        in_c: usize,
        out_c: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let weight = load_weight_norm((in_c, out_c, kernel), vb.clone())?;
        let bias = vb.get(out_c, "bias").ok();
        Ok(Self {
            weight,
            bias,
            padding,
            stride,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig = x.dtype();
        let x_w = x.to_dtype(self.weight.dtype())?;
        let mut y = x_w.conv_transpose1d(&self.weight, self.padding, 0, self.stride, 1, 1)?;
        if let Some(bias) = &self.bias {
            let c_out = bias.dim(0)?;
            let b_t = bias.to_dtype(y.dtype())?.reshape((1, c_out, 1))?;
            y = y.broadcast_add(&b_t)?;
        }
        y.to_dtype(orig)
    }
}

/// `SnakeBeta`: `x + 1 / (exp(beta) + 1e-9) * sin(x * exp(alpha))^2`.
struct SnakeBeta {
    alpha: Tensor,
    beta: Tensor,
}

impl SnakeBeta {
    fn load(channels: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let alpha = vb.get(channels, "alpha")?.reshape((1, channels, 1))?;
        let beta = vb.get(channels, "beta")?.reshape((1, channels, 1))?;
        Ok(Self { alpha, beta })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let a = self.alpha.to_dtype(DType::F32)?.exp()?;
        let b = self.beta.to_dtype(DType::F32)?.exp()?;
        let sin_sq = xf.broadcast_mul(&a)?.sin()?.sqr()?;
        let inv_b = (b + 1e-9f64)?.recip()?;
        (xf + sin_sq.broadcast_mul(&inv_b)?)?.to_dtype(orig)
    }
}

/// Dilated `ResidualUnit` with `SnakeBeta` activations.
struct ResidualUnit {
    act0: SnakeBeta,
    conv1: WnConv1d,
    act2: SnakeBeta,
    conv3: WnConv1d,
}

impl ResidualUnit {
    fn load(channels: usize, dilation: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let layers = vb.pp("layers");
        let act0 = SnakeBeta::load(channels, layers.pp("0"))?;
        let padding = (dilation * 6) / 2;
        let conv1 = WnConv1d::load(
            channels,
            channels,
            7,
            1,
            padding,
            dilation,
            true,
            layers.pp("1"),
        )?;
        // In PyTorch EAR_VAE, `layers.0` and `layers.2` share the same SnakeBeta instance;
        // fall back to `layers.0` if `layers.2` is omitted from a deduplicated checkpoint.
        let act2 = SnakeBeta::load(channels, layers.pp("2"))
            .or_else(|_| SnakeBeta::load(channels, layers.pp("0")))?;
        let conv3 = WnConv1d::load(channels, channels, 1, 1, 0, 1, true, layers.pp("3"))?;
        Ok(Self {
            act0,
            conv1,
            act2,
            conv3,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.act0.forward(x)?;
        let h = self.conv1.forward(&h)?;
        let h = self.act2.forward(&h)?;
        let h = self.conv3.forward(&h)?;
        x + h
    }
}

/// `DecoderBlock`: `SnakeBeta -> WNConvTranspose1d -> 3x ResidualUnit (d=1,3,9)`.
struct DecoderBlock {
    act: SnakeBeta,
    up_conv: WnConvTranspose1d,
    res1: ResidualUnit,
    res3: ResidualUnit,
    res9: ResidualUnit,
}

impl DecoderBlock {
    fn load(in_c: usize, out_c: usize, stride: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let layers = vb.pp("layers");
        let act = SnakeBeta::load(in_c, layers.pp("0"))?;
        let up_conv = WnConvTranspose1d::load(
            in_c,
            out_c,
            2 * stride,
            stride,
            stride.div_ceil(2),
            layers.pp("1"),
        )?;
        let res1 = ResidualUnit::load(out_c, 1, layers.pp("2"))?;
        let res3 = ResidualUnit::load(out_c, 3, layers.pp("3"))?;
        let res9 = ResidualUnit::load(out_c, 9, layers.pp("4"))?;
        Ok(Self {
            act,
            up_conv,
            res1,
            res3,
            res9,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.act.forward(x)?;
        let h = self.up_conv.forward(&h)?;
        let h = self.res1.forward(&h)?;
        let h = self.res3.forward(&h)?;
        self.res9.forward(&h)
    }
}

/// `OobleckDecoder`: `[B, latent_dim, A]` -> `[B, out_channels, A * prod(strides)]`.
struct OobleckDecoder {
    in_conv: WnConv1d,
    blocks: Vec<DecoderBlock>,
    final_act: SnakeBeta,
    out_conv: WnConv1d,
}

impl OobleckDecoder {
    fn load(cfg: &EarVaeConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let mut widths = Vec::with_capacity(cfg.c_mults.len() + 1);
        widths.push(cfg.channels);
        for &m in &cfg.c_mults {
            widths.push(cfg.channels * m);
        }
        let layers = vb.pp("layers");
        let in_conv = WnConv1d::load(
            cfg.latent_dim,
            *widths.last().expect("non-empty widths"),
            7,
            1,
            3,
            1,
            true,
            layers.pp("0"),
        )?;

        let mut blocks = Vec::with_capacity(cfg.strides.len());
        for (block_idx, i) in (1..=cfg.strides.len()).rev().enumerate() {
            blocks.push(DecoderBlock::load(
                widths[i],
                widths[i - 1],
                cfg.strides[i - 1],
                layers.pp((block_idx + 1).to_string()),
            )?);
        }
        let final_act = SnakeBeta::load(widths[0], layers.pp((cfg.strides.len() + 1).to_string()))?;
        let out_conv = WnConv1d::load(
            widths[0],
            cfg.out_channels,
            7,
            1,
            3,
            1,
            false,
            layers.pp((cfg.strides.len() + 2).to_string()),
        )?;
        Ok(Self {
            in_conv,
            blocks,
            final_act,
            out_conv,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = self.in_conv.forward(x)?;
        for b in &self.blocks {
            h = b.forward(&h)?;
        }
        let h = self.final_act.forward(&h)?;
        self.out_conv.forward(&h)
    }
}

/// Bias-less LayerNorm matching `ear_vae.LayerNorm` (`gamma` parameter, zero `beta`).
struct EarLayerNorm {
    gamma: Tensor,
}

impl EarLayerNorm {
    fn load(dim: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let gamma = vb.get(dim, "gamma")?;
        Ok(Self { gamma })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let mean = xf.mean_keepdim(D::Minus1)?;
        let centered = xf.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_std = (var + 1e-5f64)?.sqrt()?.recip()?;
        let g = self.gamma.to_dtype(DType::F32)?;
        centered
            .broadcast_mul(&inv_std)?
            .broadcast_mul(&g)?
            .to_dtype(orig)
    }
}

fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let last = x.dim(D::Minus1)?;
    let half = last / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

fn apply_partial_rope(t: &Tensor, freqs: &Tensor) -> Result<Tensor> {
    let orig = t.dtype();
    let rot_dim = freqs.dim(D::Minus1)?;
    let head_dim = t.dim(D::Minus1)?;
    let tf = t.to_dtype(DType::F32)?;
    let cos = freqs.cos()?.unsqueeze(0)?.unsqueeze(0)?;
    let sin = freqs.sin()?.unsqueeze(0)?.unsqueeze(0)?;
    let t_rot = tf.narrow(D::Minus1, 0, rot_dim)?;
    let rotated = (t_rot.broadcast_mul(&cos)? + rotate_half(&t_rot)?.broadcast_mul(&sin)?)?;
    let out = if rot_dim < head_dim {
        let t_pass = tf.narrow(D::Minus1, rot_dim, head_dim - rot_dim)?;
        Tensor::cat(&[&rotated, &t_pass], D::Minus1)?
    } else {
        rotated
    };
    out.to_dtype(orig)
}

struct EarAttention {
    num_heads: usize,
    head_dim: usize,
    to_qkv: Linear,
    to_out: Linear,
}

impl EarAttention {
    fn load(dim: usize, dim_heads: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let num_heads = dim / dim_heads;
        let to_qkv = Linear::new(vb.pp("to_qkv").get((dim * 3, dim), "weight")?, None);
        let to_out = Linear::new(vb.pp("to_out").get((dim, dim), "weight")?, None);
        Ok(Self {
            num_heads,
            head_dim: dim_heads,
            to_qkv,
            to_out,
        })
    }

    fn forward(&self, x: &Tensor, freqs: &Tensor) -> Result<Tensor> {
        let (b, n, dim) = x.dims3()?;
        let qkv = self.to_qkv.forward(x)?;
        let q = qkv
            .narrow(2, 0, dim)?
            .reshape((b, n, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = qkv
            .narrow(2, dim, dim)?
            .reshape((b, n, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = qkv
            .narrow(2, dim * 2, dim)?
            .reshape((b, n, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = apply_partial_rope(&q, freqs)?;
        let k = apply_partial_rope(&k, freqs)?;

        let orig = x.dtype();
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let qf = q.to_dtype(DType::F32)?;
        let kf = k.to_dtype(DType::F32)?;
        let vf = v.to_dtype(DType::F32)?;
        let scores = (qf.matmul(&kf.transpose(2, 3)?.contiguous()?)? * scale)?;
        let probs = ops::softmax_last_dim(&scores)?;
        let out = probs
            .matmul(&vf)?
            .to_dtype(orig)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, n, dim))?;
        self.to_out.forward(&out)
    }
}

struct EarFeedForward {
    glu_proj: Linear,
    out_proj: Linear,
}

impl EarFeedForward {
    fn load(dim: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let inner = dim * 4;
        let ff = vb.pp("ff");
        let p0 = ff.pp("0").pp("proj");
        let glu_proj = Linear::new(
            p0.get((inner * 2, dim), "weight")?,
            p0.get(inner * 2, "bias").ok(),
        );
        let p2 = ff.pp("2");
        let out_proj = Linear::new(p2.get((dim, inner), "weight")?, p2.get(dim, "bias").ok());
        Ok(Self { glu_proj, out_proj })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.glu_proj.forward(x)?;
        let half = h.dim(D::Minus1)? / 2;
        let val = h.narrow(D::Minus1, 0, half)?;
        let gate = ops::silu(&h.narrow(D::Minus1, half, half)?)?;
        self.out_proj.forward(&(val * gate)?)
    }
}

struct EarTransformerBlock {
    pre_norm: EarLayerNorm,
    self_attn: EarAttention,
    ff_norm: EarLayerNorm,
    ff: EarFeedForward,
}

impl EarTransformerBlock {
    fn load(dim: usize, dim_heads: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            pre_norm: EarLayerNorm::load(dim, vb.pp("pre_norm"))?,
            self_attn: EarAttention::load(dim, dim_heads, vb.pp("self_attn"))?,
            ff_norm: EarLayerNorm::load(dim, vb.pp("ff_norm"))?,
            ff: EarFeedForward::load(dim, vb.pp("ff"))?,
        })
    }

    fn forward(&self, x: &Tensor, freqs: &Tensor) -> Result<Tensor> {
        let x = (x + self.self_attn.forward(&self.pre_norm.forward(x)?, freqs)?)?;
        &x + self.ff.forward(&self.ff_norm.forward(&x)?)?
    }
}

struct ContinuousTransformer {
    rot_dim: usize,
    layers: Vec<EarTransformerBlock>,
}

impl ContinuousTransformer {
    fn load(dim: usize, depth: usize, dim_heads: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let rot_dim = (dim_heads / 2).max(32).min(dim_heads);
        let mut layers = Vec::with_capacity(depth);
        for i in 0..depth {
            layers.push(EarTransformerBlock::load(
                dim,
                dim_heads,
                vb.pp("layers").pp(i.to_string()),
            )?);
        }
        Ok(Self { rot_dim, layers })
    }

    fn freqs(&self, seq_len: usize, device: &Device) -> Result<Tensor> {
        let half = self.rot_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / self.rot_dim as f32))
            .collect();
        let mut data = Vec::with_capacity(seq_len * self.rot_dim);
        for t in 0..seq_len {
            let tf = t as f32;
            for &f in &inv_freq {
                data.push(tf * f);
            }
            for &f in &inv_freq {
                data.push(tf * f);
            }
        }
        Tensor::from_vec(data, (seq_len, self.rot_dim), device)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let seq_len = x.dim(1)?;
        let freqs = self.freqs(seq_len, x.device())?;
        let mut h = x.clone();
        for layer in &self.layers {
            h = layer.forward(&h, &freqs)?;
        }
        Ok(h)
    }
}

/// Core εar-VAE decoder (`ContinuousTransformer` + `OobleckDecoder`).
pub struct EarVae {
    pub config: EarVaeConfig,
    transformers: ContinuousTransformer,
    decoder: OobleckDecoder,
}

impl EarVae {
    pub fn load(cfg: &EarVaeConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let transformers = ContinuousTransformer::load(
            cfg.latent_dim,
            cfg.transformer_depth,
            cfg.transformer_dim_heads,
            vb.pp("transformers"),
        )?;
        let decoder = OobleckDecoder::load(cfg, vb.pp("decoder"))?;
        Ok(Self {
            config: cfg.clone(),
            transformers,
            decoder,
        })
    }

    /// Decodes unnormalized latents `[B, latent_dim, A]` -> `[B, out_channels, A * hop_length]`.
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let zt = z.transpose(1, 2)?.contiguous()?;
        let zt = self.transformers.forward(&zt)?;
        let z = zt.transpose(1, 2)?.contiguous()?;
        self.decoder.forward(&z)
    }
}

/// MAGI-2 AudioVAE wrapping `EarVae` and per-channel `audio_latent_stats.safetensors`.
pub struct AudioVae {
    pub vae: EarVae,
    pub mean: Tensor,
    pub std: Tensor,
}

impl AudioVae {
    /// Loads `EarVae` weights from `weights_path` (`.safetensors`) and latent stats from `stats_path`.
    pub fn load_safetensors(
        cfg: &EarVaeConfig,
        weights_path: &Path,
        stats_path: Option<&Path>,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let vb = open_safetensors(weights_path, dtype, device)?;
        let vae = EarVae::load(cfg, vb)?;
        let (mean, std) = if let Some(sp) = stats_path {
            let svb = open_safetensors(sp, DType::F32, device)?;
            let m = svb
                .get(cfg.latent_dim, "mean")?
                .reshape((1, cfg.latent_dim, 1))?;
            let s = svb
                .get(cfg.latent_dim, "std")?
                .reshape((1, cfg.latent_dim, 1))?;
            (m, s)
        } else {
            let m = Tensor::zeros((1, cfg.latent_dim, 1), DType::F32, device)?;
            let s = Tensor::ones((1, cfg.latent_dim, 1), DType::F32, device)?;
            (m, s)
        };
        Ok(Self { vae, mean, std })
    }

    /// Decodes normalized MAGI-2 audio latents `[A, latent_dim]` -> `[out_channels, A * hop_length]`.
    pub fn decode(&self, latents: &Tensor) -> Result<Tensor> {
        let z = latents
            .transpose(0, 1)?
            .contiguous()?
            .unsqueeze(0)?
            .to_dtype(DType::F32)?;
        let z = z.broadcast_mul(&self.std)?.broadcast_add(&self.mean)?;
        self.vae.decode(&z)?.squeeze(0)
    }

    pub fn sample_rate(&self) -> u32 {
        self.vae.config.sample_rate
    }
}
