//! Hyper-connections: manifold-constrained (DeepSeek-V4, GLM-5.3-Flash) and independent (Hy4).

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder};
use inference_tensor::{D, DType, Result, Tensor};

// Standard RMSNorm without learned affine weight, computed in F32.
pub fn unweighted_rms_norm_f32(x: &Tensor, eps: f64) -> Result<Tensor> {
    let x_f32 = if x.dtype() == DType::F32 {
        x.clone()
    } else {
        x.to_dtype(DType::F32)?
    };
    let mean_sq = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
    let rsqrt = (mean_sq + eps)?.sqrt()?.recip()?;
    x_f32.broadcast_mul(&rsqrt)
}

pub fn unweighted_rms_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let out = unweighted_rms_norm_f32(x, eps)?;
    if out.dtype() == dtype {
        Ok(out)
    } else {
        out.to_dtype(dtype)
    }
}

#[derive(Clone)]
enum HcLinear {
    DenseF32(Tensor),
    Quant {
        proj: Arc<dyn QuantMethod>,
        input_dtype: DType,
    },
}

impl HcLinear {
    fn load(in_dim: usize, out_dim: usize, vb: &ShardedVarBuilder, name: &str) -> Result<Self> {
        let sub = vb.pp(name);
        if crate::layers::contains_tensor_or_uqff(&sub, "weight") {
            let input_dtype = sub.dtype();
            let proj = inference_quant::linear_no_bias(in_dim, out_dim, &None, sub)?;
            return Ok(Self::Quant { proj, input_dtype });
        }
        let w = vb.get_with_hints_dtype((out_dim, in_dim), name, Default::default(), DType::F32)?;
        Ok(Self::DenseF32(w))
    }

    fn add_residual(&self, uvb: &crate::utils::unvarbuilder::UnVarBuilder, name: String) {
        match self {
            Self::DenseF32(w) => uvb.add_tensor(name, w.clone()),
            Self::Quant { proj, .. } => uvb.pp(name).add(proj),
        }
    }

    // Input is F32 [..., in_dim]; returns F32 [..., out_dim].
    fn forward_f32(&self, x_f32: &Tensor) -> Result<Tensor> {
        match self {
            Self::DenseF32(w) => {
                let dims = x_f32.dims();
                let in_dim = *dims.last().unwrap_or(&0);
                let out_dim = w.dim(0)?;
                let rows = x_f32.elem_count() / in_dim.max(1);
                let y = x_f32
                    .reshape((rows, in_dim))?
                    .contiguous()?
                    .matmul(&w.t()?.contiguous()?)?;
                let mut out_dims = dims.to_vec();
                *out_dims.last_mut().unwrap() = out_dim;
                y.reshape(out_dims)
            }
            Self::Quant { proj, input_dtype } => {
                let inp = if x_f32.dtype() == *input_dtype {
                    x_f32.clone()
                } else {
                    x_f32.to_dtype(*input_dtype)?
                };
                let y = proj.forward(&inp)?;
                if y.dtype() == DType::F32 {
                    Ok(y)
                } else {
                    y.to_dtype(DType::F32)
                }
            }
        }
    }
}

/// `streams: [B, S, hc_mult, D]` summed by the F32 `weights: [B, S, hc_mult]`.
pub fn collapse(streams: &Tensor, weights: &Tensor) -> Result<Tensor> {
    weights
        .unsqueeze(D::Minus1)?
        .broadcast_mul(&streams.to_dtype(DType::F32)?)?
        .sum(2)?
        .to_dtype(streams.dtype())
}

/// Mixing weights produced by [`HyperConnection::pre_collapse`] and consumed by [`HyperConnection::post_merge`].
pub struct HyperConnectionMix {
    pub post: Tensor,
    /// How the residual streams mix; an independent connection keeps them as they are.
    pub comb: Option<Tensor>,
}

/// How a hyper-connection returns a block's output to its residual streams.
#[derive(Clone, Copy, Debug)]
pub enum StreamMixing {
    Manifold {
        sinkhorn_iters: usize,
        /// Add `hc_eps` to `sigmoid(pre)` and `softmax(comb)` (DeepSeek-V4 / GLM-5.3-Flash).
        pre_eps: bool,
        /// Clamp raw `comb` logits to `[-limit, limit]` before softmax (Xing 4.0: `Some(30.0)`).
        comb_clamp: Option<f64>,
        /// Transpose `comb` before `comb @ residual` (DeepSeek-V4: `true`; Xing 4.0: `false`).
        comb_transposed: bool,
    },
    Independent {
        magnitude: f64,
    },
}

/// How a multi-stream stack collapses its streams before the final norm.
#[derive(Clone, Copy, Debug)]
pub enum StreamHead {
    Learned {
        module: &'static str,
        param: &'static str,
    },
    Mean,
}

const MANIFOLD_MAGNITUDE: f64 = 2.0;

/// The names and numbers of a decoder's hyper-connections, under each layer and under the stack.
#[derive(Clone, Copy, Debug)]
pub struct StreamSpec {
    pub count: usize,
    pub mixing: StreamMixing,
    pub eps: f64,
    pub attn: [&'static str; 2],
    pub ffn: [&'static str; 2],
    /// `{param}_fn`, `{param}_base` and `{param}_scale` under each of a layer's two connections.
    pub param: &'static str,
    pub head: StreamHead,
}

/// Hyper-connection over `hc_mult` parallel residual streams.
pub struct HyperConnection {
    hc_mult: usize,
    mixing: StreamMixing,
    hc_eps: f64,
    rms_norm_eps: f64,
    fn_proj: HcLinear,
    base: Tensor,
    scale: Tensor,
}

impl HyperConnection {
    /// Load from `transformers` layout (`fn`, `base`, `scale` under `vb`) or prefixed layout
    /// (`{prefix}_fn`, `{prefix}_base`, `{prefix}_scale` under `vb`).
    pub fn load(
        hidden_size: usize,
        hc_mult: usize,
        sinkhorn_iters: usize,
        hc_eps: f64,
        rms_norm_eps: f64,
        vb: &ShardedVarBuilder,
        flat_prefix: Option<&str>,
    ) -> Result<Self> {
        let hc_dim = hc_mult * hidden_size;
        let mix_dim = (2 + hc_mult) * hc_mult;
        let (fn_name, base_name, scale_name) = match flat_prefix {
            Some(p) => (format!("{p}_fn"), format!("{p}_base"), format!("{p}_scale")),
            None => ("fn".to_string(), "base".to_string(), "scale".to_string()),
        };
        let fn_proj = HcLinear::load(hc_dim, mix_dim, vb, &fn_name)?;
        let base = load_f32_param(vb, mix_dim, &base_name)?;
        let scale = load_f32_param(vb, 3, &scale_name)?;
        Ok(Self {
            hc_mult,
            mixing: StreamMixing::Manifold {
                sinkhorn_iters,
                pre_eps: true,
                comb_clamp: None,
                comb_transposed: true,
            },
            hc_eps,
            rms_norm_eps,
            fn_proj,
            base,
            scale,
        })
    }

    /// Loads a connection described by [`StreamSpec`], under `{param}_fn`, `{param}_base` and `{param}_scale`.
    pub fn load_from_spec(
        hidden_size: usize,
        spec: &StreamSpec,
        rms_norm_eps: f64,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let StreamSpec {
            count,
            mixing,
            eps,
            param,
            ..
        } = *spec;
        let (mix_dim, scale_len) = match mixing {
            StreamMixing::Independent { .. } => (2 * count, 2),
            StreamMixing::Manifold { .. } => ((2 + count) * count, 3),
        };
        let fn_name = format!("{param}_fn");
        Ok(Self {
            hc_mult: count,
            mixing,
            hc_eps: eps,
            rms_norm_eps,
            fn_proj: HcLinear::load(count * hidden_size, mix_dim, vb, &fn_name)?,
            base: load_f32_param(vb, mix_dim, &format!("{param}_base"))?,
            scale: load_f32_param(vb, scale_len, &format!("{param}_scale"))?,
        })
    }

    /// Collapse `hidden_streams` `[B, S, hc_mult, D]` into `[B, S, D]` and return `(collapsed, mix)`.
    pub fn pre_collapse(&self, hidden_streams: &Tensor) -> Result<(Tensor, HyperConnectionMix)> {
        let (pre, mix) = self.mixes(hidden_streams)?;
        Ok((collapse(hidden_streams, &pre)?, mix))
    }

    /// The weights `[B, S, hc_mult]` that collapse `hidden_streams`, and how the block's output merges into them.
    pub fn mixes(&self, hidden_streams: &Tensor) -> Result<(Tensor, HyperConnectionMix)> {
        let (b, s, hc, d) = hidden_streams.dims4()?;
        if hc != self.hc_mult {
            inference_tensor::bail!(
                "HyperConnection expected hc_mult={}, got {hc}",
                self.hc_mult
            );
        }
        let flat = hidden_streams.reshape((b, s, hc * d))?;
        let flat_norm = unweighted_rms_norm_f32(&flat, self.rms_norm_eps)?;
        let mixes = self.fn_proj.forward_f32(&flat_norm)?;

        let pre_w = mixes.narrow(D::Minus1, 0, hc)?;
        let post_w = mixes.narrow(D::Minus1, hc, hc)?;

        let pre_b = self.base.narrow(0, 0, hc)?;
        let post_b = self.base.narrow(0, hc, hc)?;

        let (magnitude, pre_eps) = match self.mixing {
            StreamMixing::Independent { magnitude } => (magnitude, true),
            StreamMixing::Manifold { pre_eps, .. } => (MANIFOLD_MAGNITUDE, pre_eps),
        };

        let pre_s = self.scale.narrow(0, 0, 1)?;
        let post_s = self.scale.narrow(0, 1, 1)?;

        let mut pre = inference_tensor::nn::ops::sigmoid(
            &pre_w.broadcast_mul(&pre_s)?.broadcast_add(&pre_b)?,
        )?;
        if pre_eps {
            pre = (pre + self.hc_eps)?;
        }
        let post = (inference_tensor::nn::ops::sigmoid(
            &post_w.broadcast_mul(&post_s)?.broadcast_add(&post_b)?,
        )? * magnitude)?;
        let (post, comb) = match self.mixing {
            StreamMixing::Independent { .. } => ((post + self.hc_eps)?, None),
            StreamMixing::Manifold {
                sinkhorn_iters,
                pre_eps,
                comb_clamp,
                ..
            } => {
                let comb_w = mixes
                    .narrow(D::Minus1, 2 * hc, hc * hc)?
                    .reshape((b, s, hc, hc))?;
                let comb_b = self.base.narrow(0, 2 * hc, hc * hc)?.reshape((hc, hc))?;
                let comb_s = self.scale.narrow(0, 2, 1)?;
                let mut logits = comb_w.broadcast_mul(&comb_s)?.broadcast_add(&comb_b)?;
                if let Some(limit) = comb_clamp {
                    logits = logits.clamp(-limit, limit)?;
                }
                let mut comb = inference_tensor::nn::ops::softmax_last_dim(&logits)?;
                if pre_eps {
                    comb = (comb + self.hc_eps)?;
                }
                (
                    post,
                    Some(sinkhorn_knopp(comb, sinkhorn_iters, self.hc_eps)?),
                )
            }
        };

        Ok((pre, HyperConnectionMix { post, comb }))
    }

    /// Merge block output `[B, S, D]` back into `[B, S, hc_mult, D]` streams using `comb.T @ residual`, in their dtype.
    pub fn post_merge(
        &self,
        block_out: &Tensor,
        residual: &Tensor,
        mix: &HyperConnectionMix,
    ) -> Result<Tensor> {
        let dtype = residual.dtype();
        let (b, s, hc, d) = residual.dims4()?;
        let post = mix.post.to_dtype(dtype)?.unsqueeze(D::Minus1)?;
        let expanded = post.broadcast_mul(&block_out.to_dtype(dtype)?.unsqueeze(2)?)?;
        let Some(comb) = &mix.comb else {
            return expanded + residual;
        };
        let comb_mat = if matches!(
            self.mixing,
            StreamMixing::Manifold {
                comb_transposed: true,
                ..
            }
        ) {
            comb.to_dtype(dtype)?.transpose(2, 3)?
        } else {
            comb.to_dtype(dtype)?
        }
        .contiguous()?
        .reshape((b * s, hc, hc))?;
        let res_flat = residual.contiguous()?.reshape((b * s, hc, d))?;
        let mixed = comb_mat.matmul(&res_flat)?.reshape((b, s, hc, d))?;
        expanded + mixed
    }

    /// Exports the mHC parameters as ISQ residuals under `flat_prefix` (or nested `fn`/`base`/`scale`).
    pub fn add_residual(
        &self,
        uvb: &crate::utils::unvarbuilder::UnVarBuilder,
        flat_prefix: Option<&str>,
    ) {
        let (fn_name, base_name, scale_name) = match flat_prefix {
            Some(p) => (format!("{p}_fn"), format!("{p}_base"), format!("{p}_scale")),
            None => ("fn".to_string(), "base".to_string(), "scale".to_string()),
        };
        self.fn_proj.add_residual(uvb, fn_name);
        uvb.add_tensor(base_name, self.base.clone());
        uvb.add_tensor(scale_name, self.scale.clone());
    }
}

/// Final mHC collapse head before the output RMSNorm and LM head.
#[derive(Clone)]
pub struct HyperHead {
    hc_mult: usize,
    hc_eps: f64,
    rms_norm_eps: f64,
    fn_proj: HcLinear,
    base: Tensor,
    scale: Tensor,
}

impl HyperHead {
    pub fn load(
        hidden_size: usize,
        hc_mult: usize,
        hc_eps: f64,
        rms_norm_eps: f64,
        vb: &ShardedVarBuilder,
        flat_prefix: Option<&str>,
    ) -> Result<Self> {
        let hc_dim = hc_mult * hidden_size;
        let (fn_name, base_name, scale_name) = match flat_prefix {
            Some(p) => (format!("{p}_fn"), format!("{p}_base"), format!("{p}_scale")),
            None => (
                "hc_fn".to_string(),
                "hc_base".to_string(),
                "hc_scale".to_string(),
            ),
        };
        let fn_proj = HcLinear::load(hc_dim, hc_mult, vb, &fn_name)?;
        let base = load_f32_param(vb, hc_mult, &base_name)?;
        let scale = load_f32_param(vb, 1, &scale_name)?;
        Ok(Self {
            hc_mult,
            hc_eps,
            rms_norm_eps,
            fn_proj,
            base,
            scale,
        })
    }

    /// Exports the head's parameters as ISQ residuals under `flat_prefix`.
    pub fn add_residual(&self, uvb: &crate::utils::unvarbuilder::UnVarBuilder, flat_prefix: &str) {
        self.fn_proj.add_residual(uvb, format!("{flat_prefix}_fn"));
        uvb.add_tensor(format!("{flat_prefix}_base"), self.base.clone());
        uvb.add_tensor(format!("{flat_prefix}_scale"), self.scale.clone());
    }

    /// Collapse `hidden_streams` `[B, S, hc_mult, D]` into `[B, S, D]`.
    pub fn forward(&self, hidden_streams: &Tensor) -> Result<Tensor> {
        let (b, s, hc, d) = hidden_streams.dims4()?;
        if hc != self.hc_mult {
            inference_tensor::bail!("HyperHead expected hc_mult={}, got {hc}", self.hc_mult);
        }
        let dtype = hidden_streams.dtype();
        let flat = hidden_streams.reshape((b, s, hc * d))?;
        let flat_norm = unweighted_rms_norm_f32(&flat, self.rms_norm_eps)?;
        let mixes = self.fn_proj.forward_f32(&flat_norm)?;
        let pre = (inference_tensor::nn::ops::sigmoid(
            &mixes
                .broadcast_mul(&self.scale)?
                .broadcast_add(&self.base)?,
        )? + self.hc_eps)?;
        let streams_f32 = if dtype == DType::F32 {
            hidden_streams.clone()
        } else {
            hidden_streams.to_dtype(DType::F32)?
        };
        pre.unsqueeze(D::Minus1)?
            .broadcast_mul(&streams_f32)?
            .sum(2)?
            .to_dtype(dtype)
    }
}

fn load_f32_param(vb: &ShardedVarBuilder, len: usize, name: &str) -> Result<Tensor> {
    let sub = vb.pp(name);
    if sub.contains_tensor("weight") {
        sub.get_with_hints_dtype(len, "weight", Default::default(), DType::F32)
    } else {
        vb.get_with_hints_dtype(len, name, Default::default(), DType::F32)
    }
}

fn sinkhorn_knopp(comb: Tensor, iters: usize, eps: f64) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if iters > 0 && crate::cuda::hyper::takes_sinkhorn(&comb) {
        return crate::cuda::hyper::sinkhorn(&comb, iters, eps);
    }
    sinkhorn_by_ops(comb, iters, eps)
}

fn sinkhorn_by_ops(mut comb: Tensor, iters: usize, eps: f64) -> Result<Tensor> {
    if iters == 0 {
        return Ok(comb);
    }
    let col_sum = (comb.sum_keepdim(2)? + eps)?;
    comb = comb.broadcast_div(&col_sum)?;
    for _ in 1..iters {
        let row_sum = (comb.sum_keepdim(3)? + eps)?;
        comb = comb.broadcast_div(&row_sum)?;
        let col_sum = (comb.sum_keepdim(2)? + eps)?;
        comb = comb.broadcast_div(&col_sum)?;
    }
    Ok(comb)
}

/// A Metis connection as the checkpoint has it: logits for `streams` streams that a controller moves for each pass.
pub struct PassConnection<'a> {
    pub streams: usize,
    pub iterations: usize,
    /// `[passes, width]`.
    pub passes: &'a [f32],
    /// `[streams * (streams + 2), width]`: the mix's, the read's and then the write's.
    pub controller: &'a [f32],
    pub controller_bias: &'a [f32],
    /// `[streams, streams]`.
    pub mix: &'a [f32],
    pub read: &'a [f32],
    pub write: &'a [f32],
}

/// What a [`PassConnection`] comes to, pass by pass: they depend on nothing the model reads.
#[derive(Default)]
pub struct PassWeights {
    /// `[passes, streams, streams]`, rows and columns summing to 1.
    pub mix: Vec<f32>,
    /// `[passes, streams]`, as is `write`.
    pub read: Vec<f32>,
    pub write: Vec<f32>,
}

impl PassConnection<'_> {
    /// Rounded to bf16, as the published model has them.
    pub fn weights(&self) -> PassWeights {
        let streams = self.streams;
        let width = self.controller.len() / self.controller_bias.len();
        let round = |x: f32| half::bf16::from_f32(x).to_f32();
        let softmax = |logits: Vec<f32>| {
            let sum = log_sum_exp(logits.iter().copied());
            logits.into_iter().map(move |x| round((x - sum).exp()))
        };
        let mut weights = PassWeights::default();
        for pass in self.passes.chunks(width) {
            let deltas = self.controller.chunks(width).zip(self.controller_bias);
            let deltas = deltas
                .map(|(row, bias)| {
                    let sum = row.iter().zip(pass).map(|(w, x)| w * x).sum::<f32>();
                    round(sum + bias)
                })
                .collect::<Vec<_>>();
            let moved = |logits: &[f32], deltas: &[f32]| {
                let moved = logits
                    .iter()
                    .zip(deltas)
                    .map(|(logit, delta)| logit + delta);
                moved.collect::<Vec<_>>()
            };
            let (mix, rest) = deltas.split_at(streams * streams);
            let (read, write) = rest.split_at(streams);
            let mut mix = moved(self.mix, mix);
            for _ in 0..self.iterations {
                for row in mix.chunks_mut(streams) {
                    let sum = log_sum_exp(row.iter().copied());
                    row.iter_mut().for_each(|x| *x -= sum);
                }
                for column in 0..streams {
                    let sum = log_sum_exp(mix.iter().copied().skip(column).step_by(streams));
                    let column = mix.iter_mut().skip(column).step_by(streams);
                    column.for_each(|x| *x -= sum);
                }
            }
            weights.mix.extend(mix.into_iter().map(|x| round(x.exp())));
            weights.read.extend(softmax(moved(self.read, read)));
            weights.write.extend(softmax(moved(self.write, write)));
        }
        weights
    }
}

fn log_sum_exp(values: impl Iterator<Item = f32> + Clone) -> f32 {
    let largest = values.clone().fold(f32::NEG_INFINITY, f32::max);
    largest + values.map(|x| (x - largest).exp()).sum::<f32>().ln()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use inference_quant::ShardedSafeTensors;
    use inference_tensor::{DType, Device, Tensor};

    use super::*;

    // over whole and cut-off thread blocks
    #[cfg(feature = "cuda")]
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn the_fused_sinkhorn_matches_the_tensor_ops() -> Result<()> {
        const TOLERANCE: f32 = 1e-6;
        const EPS: f64 = 1e-6;
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        for (tokens, streams, iters) in [(1, 4, 20), (600, 4, 20), (3, 8, 3), (5, 2, 1)] {
            let shape = (2, tokens, streams, streams);
            let values = (0..2 * tokens * streams * streams)
                .map(|i| ((i * 37 + i / 7) % 211) as f32 / 40.0 - 2.0)
                .collect::<Vec<_>>();
            let logits = Tensor::from_vec(values, shape, &Device::Cpu)?;
            let comb = (inference_tensor::nn::ops::softmax_last_dim(&logits)? + EPS)?;
            let expected = sinkhorn_by_ops(comb.clone(), iters, EPS)?;
            let comb = comb.to_device(&cuda)?;
            assert!(crate::cuda::hyper::takes_sinkhorn(&comb));
            let got = crate::cuda::hyper::sinkhorn(&comb, iters, EPS)?;
            let off = (got.to_device(&Device::Cpu)? - &expected)?.abs()?;
            let off = off.max_all()?.to_scalar::<f32>()?;
            assert!(off < TOLERANCE, "{shape:?}, {iters} iterations: {off}");
        }
        Ok(())
    }

    #[test]
    fn sinkhorn_produces_doubly_stochastic_matrix() -> Result<()> {
        let dev = Device::Cpu;
        let raw = Tensor::from_vec(
            vec![
                0.5f32, -1.2, 2.3, 0.1, -0.7, 1.4, -0.3, 0.9, 1.8, -0.5, 0.2, -1.1, 0.0, 0.6, -0.8,
                1.5,
            ],
            (1, 1, 4, 4),
            &dev,
        )?;
        let comb = (inference_tensor::nn::ops::softmax_last_dim(&raw)? + 1e-6)?;
        let ds = sinkhorn_knopp(comb, 20, 1e-6)?;
        let row_sums = ds.sum(3)?.flatten_all()?.to_vec1::<f32>()?;
        let col_sums = ds.sum(2)?.flatten_all()?.to_vec1::<f32>()?;
        for s in row_sums.into_iter().chain(col_sums) {
            assert!(
                (s - 1.0).abs() < 1e-4,
                "expected doubly stochastic sum ~1, got {s}"
            );
        }
        Ok(())
    }

    #[test]
    fn hyper_connection_pre_post_and_head_roundtrip() -> Result<()> {
        let dev = Device::Cpu;
        let hc = 4usize;
        let d = 8usize;
        let mix_dim = (2 + hc) * hc;
        let tensors = HashMap::from([
            (
                "fn".to_string(),
                Tensor::zeros((mix_dim, hc * d), DType::F32, &dev)?,
            ),
            (
                "base".to_string(),
                Tensor::zeros(mix_dim, DType::F32, &dev)?,
            ),
            ("scale".to_string(), Tensor::ones(3, DType::F32, &dev)?),
            (
                "head.hc_fn".to_string(),
                Tensor::zeros((hc, hc * d), DType::F32, &dev)?,
            ),
            (
                "head.hc_base".to_string(),
                Tensor::zeros(hc, DType::F32, &dev)?,
            ),
            (
                "head.hc_scale".to_string(),
                Tensor::ones(1, DType::F32, &dev)?,
            ),
        ]);
        let vb = ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let conn = HyperConnection::load(d, hc, 20, 1e-6, 1e-6, &vb, None)?;
        let head = HyperHead::load(d, hc, 1e-6, 1e-6, &vb.pp("head"), None)?;

        let streams = Tensor::ones((1, 2, hc, d), DType::F32, &dev)?;
        let (collapsed, mix) = conn.pre_collapse(&streams)?;
        assert_eq!(collapsed.dims(), &[1, 2, d]);
        // sigmoid(0) = 0.5 per stream across 4 streams -> sum = 2.0
        let c0 = collapsed.flatten_all()?.to_vec1::<f32>()?[0];
        assert!((c0 - 2.0).abs() < 1e-4, "expected ~2.0, got {c0}");

        let merged =
            conn.post_merge(&Tensor::zeros((1, 2, d), DType::F32, &dev)?, &streams, &mix)?;
        assert_eq!(merged.dims(), &[1, 2, hc, d]);
        // Doubly stochastic matrix preserves constant-ones streams.
        let m0 = merged.flatten_all()?.to_vec1::<f32>()?[0];
        assert!((m0 - 1.0).abs() < 1e-4, "expected ~1.0, got {m0}");

        let out = head.forward(&merged)?;
        assert_eq!(out.dims(), &[1, 2, d]);
        let o0 = out.flatten_all()?.to_vec1::<f32>()?[0];
        assert!((o0 - 2.0).abs() < 1e-4, "expected ~2.0, got {o0}");
        Ok(())
    }

    #[test]
    fn xing4_0_manifold_mhc_clamps_comb_and_does_not_transpose() -> Result<()> {
        let dev = Device::Cpu;
        let hc = 4usize;
        let d = 2usize;
        let mix_dim = (2 + hc) * hc;
        // Build an asymmetric base for `comb` so `comb @ residual` != `comb.T @ residual`,
        // with one extreme logit (> 30) to exercise the [-30, 30] clamp.
        let mut base = vec![0.0f32; mix_dim];
        // comb[dst=0, src=1] = 100.0 (clamped to 30.0); comb[dst=1, src=0] = -100.0 (clamped to -30.0)
        base[2 * hc + 1] = 100.0;
        base[2 * hc + hc] = -100.0;
        let tensors = HashMap::from([
            (
                "hc_fn".to_string(),
                Tensor::zeros((mix_dim, hc * d), DType::F32, &dev)?,
            ),
            (
                "hc_base".to_string(),
                Tensor::from_vec(base, mix_dim, &dev)?,
            ),
            ("hc_scale".to_string(), Tensor::ones(3, DType::F32, &dev)?),
        ]);
        let vb = ShardedSafeTensors::wrap(tensors, DType::F32, dev.clone());
        let spec = StreamSpec {
            count: hc,
            mixing: StreamMixing::Manifold {
                sinkhorn_iters: 20,
                pre_eps: false,
                comb_clamp: Some(30.0),
                comb_transposed: false,
            },
            eps: 1e-6,
            attn: ["attn_hc", ""],
            ffn: ["ffn_hc", ""],
            param: "hc",
            head: StreamHead::Mean,
        };
        let conn = HyperConnection::load_from_spec(d, &spec, 1e-6, &vb)?;
        // Distinct stream values: stream s has value [s + 1, s + 1].
        let stream_vals = vec![1.0f32, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0];
        let streams = Tensor::from_vec(stream_vals, (1, 1, hc, d), &dev)?;
        let (collapsed, mix) = conn.pre_collapse(&streams)?;
        // With pre_eps=false and zero logits, pre = sigmoid(0) = 0.5 -> sum = 0.5*(1+2+3+4) = 5.0
        let c0 = collapsed.flatten_all()?.to_vec1::<f32>()?[0];
        assert!((c0 - 5.0).abs() < 1e-5, "expected 5.0, got {c0}");

        let merged =
            conn.post_merge(&Tensor::zeros((1, 1, d), DType::F32, &dev)?, &streams, &mix)?;
        let comb = mix.comb.as_ref().unwrap().reshape((hc, hc))?;
        let expected = comb.matmul(&streams.reshape((hc, d))?)?;
        let diff = (merged.reshape((hc, d))? - expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-5, "comb @ residual mismatch: {diff}");
        Ok(())
    }
}
