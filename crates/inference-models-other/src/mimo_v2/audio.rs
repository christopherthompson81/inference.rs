//! MiMo-V2.5 audio encoder (`mimo_audio`): conv1d stem, transformer with full/windowed layers
//! and a skip connection, strided-conv downsample, residual vector quantization (RVQ) against
//! codebooks, and projection into text hidden space.

use inference_quant::{Convolution, ShardedVarBuilder};
use inference_tensor::nn::{Conv1d, Conv1dConfig, LayerNorm, Linear, Module};
use inference_tensor::{DType, Device, IndexOp, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    layers, serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

serde_default_fn!(usize, default_n_mels, 128);
serde_default_fn!(usize, default_downsample_stride, 2);
serde_default_fn!(usize, default_window_size, 16);
serde_default_fn!(usize, default_rvq_quantizers, 2);
serde_default_fn!(usize, default_rvq_codebook_size, 64);
serde_default_fn!(f64, default_ln_eps, 1e-5);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MimoAudioConfig {
    #[serde(default = "default_n_mels")]
    pub n_mels: usize,
    pub d_model: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_window_size")]
    pub window_size: usize,
    #[serde(default)]
    pub window_layer_indices: Option<Vec<usize>>,
    #[serde(default = "default_downsample_stride")]
    pub downsample_stride: usize,
    #[serde(default = "default_rvq_quantizers")]
    pub rvq_num_quantizers: usize,
    #[serde(default = "default_rvq_codebook_size")]
    pub rvq_codebook_size: usize,
    #[serde(default)]
    pub rvq_dim: Option<usize>,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f64,
}

impl MimoAudioConfig {
    pub fn head_dim(&self) -> usize {
        self.d_model / self.num_attention_heads
    }

    pub fn effective_rvq_dim(&self) -> usize {
        self.rvq_dim.unwrap_or(self.d_model)
    }

    pub fn is_window_layer(&self, layer_idx: usize) -> bool {
        self.window_layer_indices
            .as_ref()
            .is_some_and(|v| v.contains(&layer_idx))
    }
}

fn symmetric_window_mask(
    seq_len: usize,
    window: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let mut data = vec![f32::NEG_INFINITY; seq_len * seq_len];
    for r in 0..seq_len {
        for c in 0..seq_len {
            if r.abs_diff(c) <= window {
                data[r * seq_len + c] = 0.0;
            }
        }
    }
    Tensor::from_vec(data, (1, 1, seq_len, seq_len), device)?.to_dtype(dtype)
}

struct MimoAudioLayer {
    norm1: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    num_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    scale: f32,
}

impl MimoAudioLayer {
    fn new(cfg: &MimoAudioConfig, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let d = cfg.d_model;
        let head_dim = cfg.head_dim();
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            norm1: layers::layer_norm(d, cfg.layer_norm_eps, vb.pp("norm1"))?,
            q_proj: layers::linear(d, d, vb.pp("q_proj"))?,
            k_proj: layers::linear(d, d, vb.pp("k_proj"))?,
            v_proj: layers::linear(d, d, vb.pp("v_proj"))?,
            o_proj: layers::linear(d, d, vb.pp("o_proj"))?,
            norm2: layers::layer_norm(d, cfg.layer_norm_eps, vb.pp("norm2"))?,
            fc1: layers::linear(d, cfg.intermediate_size, vb.pp("fc1"))?,
            fc2: layers::linear(cfg.intermediate_size, d, vb.pp("fc2"))?,
            num_heads: cfg.num_attention_heads,
            head_dim,
            window: cfg.is_window_layer(layer_idx).then_some(cfg.window_size),
            scale,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let xn = self.norm1.forward(xs)?;
        let q = self
            .q_proj
            .forward(&xn)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(&xn)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(&xn)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let mask = match self.window {
            Some(w) => AttentionMask::Custom(symmetric_window_mask(s, w, q.dtype(), q.device())?),
            None => AttentionMask::None,
        };
        let params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, Some(&FlashParams::empty(false)), &params)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        let h = (xs + self.o_proj.forward(&attn)?)?;
        let hn = self.norm2.forward(&h)?;
        &h + self.fc2.forward(&self.fc1.forward(&hn)?.gelu()?)?
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("norm1").add(&self.norm1);
        uvb.pp("norm2").add(&self.norm2);
    }
}

/// Residual vector quantizer over `n` codebooks of shape `[codebook_size, dim]`.
struct ResidualVectorQuantizer {
    codebooks: Vec<Tensor>,
}

impl ResidualVectorQuantizer {
    fn new(
        num_quantizers: usize,
        codebook_size: usize,
        dim: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let mut codebooks = Vec::with_capacity(num_quantizers);
        for q in 0..num_quantizers {
            codebooks.push(vb.pp(q).get((codebook_size, dim), "weight")?);
        }
        Ok(Self { codebooks })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, d) = xs.dims3()?;
        let flat = xs.reshape((b * s, d))?.to_dtype(DType::F32)?;
        let mut residual = flat.to_vec2::<f32>()?;
        let mut quantized = vec![vec![0.0f32; d]; b * s];
        for cb in &self.codebooks {
            let entries = cb.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            for (ti, rvec) in residual.iter_mut().enumerate() {
                let mut best_idx = 0usize;
                let mut best_dist = f32::INFINITY;
                for (ci, cvec) in entries.iter().enumerate() {
                    let dist: f32 = rvec
                        .iter()
                        .zip(cvec.iter())
                        .map(|(&rv, &cv)| (rv - cv) * (rv - cv))
                        .sum();
                    if dist < best_dist {
                        best_dist = dist;
                        best_idx = ci;
                    }
                }
                let chosen = &entries[best_idx];
                for j in 0..d {
                    rvec[j] -= chosen[j];
                    quantized[ti][j] += chosen[j];
                }
            }
        }
        let mut flat_out = Vec::with_capacity(b * s * d);
        for row in quantized {
            flat_out.extend(row);
        }
        Tensor::from_vec(flat_out, (b, s, d), xs.device())?.to_dtype(xs.dtype())
    }
}

pub struct MimoAudioEncoder {
    conv1: Conv1d,
    conv2: Conv1d,
    layers: Vec<MimoAudioLayer>,
    downsample: Conv1d,
    rvq_in: Option<Linear>,
    rvq: ResidualVectorQuantizer,
    projector: Linear,
}

impl MimoAudioEncoder {
    pub fn new(
        cfg: &MimoAudioConfig,
        text_hidden_size: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let stem_cfg = Conv1dConfig {
            padding: 1,
            stride: 1,
            dilation: 1,
            groups: 1,
        };
        let conv1 = layers::conv1d(cfg.n_mels, cfg.d_model, 3, stem_cfg, vb.pp("conv1"))?;
        let conv2 = layers::conv1d(cfg.d_model, cfg.d_model, 3, stem_cfg, vb.pp("conv2"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(MimoAudioLayer::new(cfg, i, vb.pp("layers").pp(i))?);
        }
        let ds_cfg = Conv1dConfig {
            padding: 1,
            stride: cfg.downsample_stride,
            dilation: 1,
            groups: 1,
        };
        let downsample = layers::conv1d(cfg.d_model, cfg.d_model, 3, ds_cfg, vb.pp("downsample"))?;
        let rvq_dim = cfg.effective_rvq_dim();
        let rvq_in = if rvq_dim == cfg.d_model {
            None
        } else {
            Some(layers::linear(cfg.d_model, rvq_dim, vb.pp("rvq_in"))?)
        };
        let rvq = ResidualVectorQuantizer::new(
            cfg.rvq_num_quantizers,
            cfg.rvq_codebook_size,
            rvq_dim,
            vb.pp("rvq").pp("codebooks"),
        )?;
        let projector = layers::linear(rvq_dim, text_hidden_size, vb.pp("projector"))?;
        Ok(Self {
            conv1,
            conv2,
            layers,
            downsample,
            rvq_in,
            rvq,
            projector,
        })
    }

    /// Forward `[batch, n_mels, frames]` -> `[batch * downsampled_frames, text_hidden_size]`.
    pub fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let h = Convolution.forward_1d(&self.conv1, mel)?.gelu()?;
        let h = Convolution.forward_1d(&self.conv2, &h)?.gelu()?;
        let mut xs = h.transpose(1, 2)?.contiguous()?;
        let mut skip: Option<Tensor> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs)?;
            if i == 0 {
                skip = Some(xs.clone());
            }
        }
        if let Some(skip) = skip {
            xs = (xs + skip)?;
        }
        let ds = Convolution
            .forward_1d(&self.downsample, &xs.transpose(1, 2)?.contiguous()?)?
            .transpose(1, 2)?
            .contiguous()?;
        let q_in = match &self.rvq_in {
            Some(lin) => lin.forward(&ds)?,
            None => ds,
        };
        let q = self.rvq.forward(&q_in)?;
        let (b, s, d) = q.dims3()?;
        let proj = self.projector.forward(&q.reshape((b * s, d))?)?;
        // Keep the index op import used for future per-sample slicing.
        let _ = proj.i(0)?;
        Ok(proj)
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb.pp("layers").pp(i));
        }
        uvb.to_safetensors()
    }
}
