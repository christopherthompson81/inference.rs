//! The pre-norm transformer layers of a plain ViT, under whatever names its checkpoint gives them.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{LayerNorm, Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams, SdpaParams},
    layers::{Activation, Sdpa, apply_rotary_preselected_qk, layer_norm, linear},
    utils::unvarbuilder::UnVarBuilder,
};

const QKV: usize = 3;

#[derive(Clone, Copy, Debug)]
pub enum VitQkvNames {
    Split([&'static str; QKV]),
    /// PyTorch's `MultiheadAttention`: one weight and one bias, each a tensor's whole name.
    Fused {
        weight: &'static str,
        bias: &'static str,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct VitLayerNames {
    pub qkv: VitQkvNames,
    pub output: &'static str,
    /// Before the attention and before the MLP.
    pub norms: [&'static str; 2],
    /// Up and down.
    pub mlp: [&'static str; 2],
    /// The tensors that scale what each sublayer adds.
    pub layer_scales: Option<[&'static str; 2]>,
}

#[derive(Clone, Copy, Debug)]
pub struct VitShape {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub layer_norm_eps: f64,
    pub act: Activation,
}

impl VitShape {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// The weights of one layer, two layer scales included.
    pub fn layer_elems(&self) -> usize {
        let (h, ff) = (self.hidden_size, self.intermediate_size);
        4 * (h * h + h) + 2 * h * ff + ff + h + 6 * h
    }
}

/// The cosines and sines each token's queries and keys turn by.
pub enum VitRope {
    /// `(tokens, head_dim / 2)`: an angle for each neighbouring pair.
    Pairs(Tensor, Tensor),
    /// `(tokens, head_dim)`: an angle for each value, so that the two of a pair may differ.
    Values(Tensor, Tensor),
}

impl VitRope {
    fn turn(&self, q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Pairs(cos, sin) => apply_rotary_preselected_qk(q, k, cos, sin, false),
            Self::Values(cos, sin) => Ok((turn_values(q, cos, sin)?, turn_values(k, cos, sin)?)),
        }
    }
}

fn turn_values(xs: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (batch, heads, tokens, head_dim) = xs.dims4()?;
    let single = xs.to_dtype(DType::F32)?;
    let pairs = single.reshape((batch, heads, tokens, head_dim / 2, 2))?;
    let (first, second) = (pairs.narrow(4, 0, 1)?, pairs.narrow(4, 1, 1)?);
    let crossed = Tensor::cat(&[&second.neg()?, &first], 4)?.reshape(xs.shape())?;
    (single.broadcast_mul(cos)? + crossed.broadcast_mul(sin)?)?.to_dtype(xs.dtype())
}

enum Qkv {
    Split([Linear; QKV]),
    Fused(Linear),
}

pub struct VitLayer {
    names: VitLayerNames,
    shape: VitShape,
    qkv: Qkv,
    output: Linear,
    norms: [LayerNorm; 2],
    mlp: [Linear; 2],
    layer_scales: Option<[Tensor; 2]>,
}

fn try_each<T, const N: usize>(
    names: [&'static str; N],
    load: impl Fn(&'static str) -> Result<T>,
) -> Result<[T; N]> {
    let loaded = names.into_iter().map(load).collect::<Result<Vec<_>>>()?;
    Ok(loaded
        .try_into()
        .unwrap_or_else(|_| unreachable!("one for each name")))
}

impl VitLayer {
    pub fn new(shape: VitShape, names: VitLayerNames, vb: &ShardedVarBuilder) -> Result<Self> {
        let (hidden, ff) = (shape.hidden_size, shape.intermediate_size);
        let qkv = match names.qkv {
            VitQkvNames::Split(names) => {
                Qkv::Split(try_each(names, |name| linear(hidden, hidden, vb.pp(name)))?)
            }
            VitQkvNames::Fused { weight, bias } => Qkv::Fused(Linear::new(
                vb.get((QKV * hidden, hidden), weight)?,
                Some(vb.get(QKV * hidden, bias)?),
            )),
        };
        let [up, down] = names.mlp;
        Ok(Self {
            qkv,
            output: linear(hidden, hidden, vb.pp(names.output))?,
            norms: try_each(names.norms, |name| {
                layer_norm(hidden, shape.layer_norm_eps, vb.pp(name))
            })?,
            mlp: [
                linear(hidden, ff, vb.pp(up))?,
                linear(ff, hidden, vb.pp(down))?,
            ],
            layer_scales: names
                .layer_scales
                .map(|names| try_each(names, |name| vb.get(hidden, name)))
                .transpose()?,
            names,
            shape,
        })
    }

    fn attention(&self, xs: &Tensor, rope: Option<&VitRope>) -> Result<Tensor> {
        let (batch, tokens, hidden) = xs.dims3()?;
        let heads = |xs: Tensor| {
            xs.reshape((batch, tokens, self.shape.num_heads, ()))?
                .transpose(1, 2)?
                .contiguous()
        };
        let [q, k, v] = match &self.qkv {
            Qkv::Split([q, k, v]) => [q.forward(xs)?, k.forward(xs)?, v.forward(xs)?],
            Qkv::Fused(qkv) => {
                let qkv = qkv.forward(xs)?;
                let part = |i| qkv.narrow(D::Minus1, i * hidden, hidden);
                [part(0)?, part(1)?, part(2)?]
            }
        };
        let (mut q, mut k, v) = (heads(q)?, heads(k)?, heads(v)?);
        if let Some(rope) = rope {
            (q, k) = rope.turn(&q, &k)?;
        }
        #[allow(clippy::cast_precision_loss)]
        let params = SdpaParams {
            n_kv_groups: 1,
            sliding_window: None,
            softcap: None,
            softmax_scale: (self.shape.head_dim() as f32).powf(-0.5),
            sinks: None,
            chunk: None,
        };
        let flash = FlashParams::empty(false);
        let out = Sdpa.run_attention(&q, &k, &v, &AttentionMask::None, Some(&flash), &params)?;
        self.output
            .forward(&out.transpose(1, 2)?.reshape((batch, tokens, hidden))?)
    }

    /// `xs` is `(batch, tokens, hidden)`.
    pub fn forward(&self, xs: &Tensor, rope: Option<&VitRope>) -> Result<Tensor> {
        let scaled = |xs: Tensor, sublayer: usize| match &self.layer_scales {
            Some(scales) => xs.broadcast_mul(&scales[sublayer]),
            None => Ok(xs),
        };
        let attended = self.attention(&self.norms[0].forward(xs)?, rope)?;
        let xs = (xs + scaled(attended, 0)?)?;
        let [up, down] = &self.mlp;
        let mlp = up.forward(&self.norms[1].forward(&xs)?)?;
        let mlp = down.forward(&self.shape.act.forward(&mlp)?)?;
        &xs + scaled(mlp, 1)?
    }

    pub fn add_residual(&self, uvb: &UnVarBuilder) {
        match (&self.qkv, self.names.qkv) {
            (Qkv::Split(projections), VitQkvNames::Split(names)) => {
                for (name, projection) in names.into_iter().zip(projections) {
                    uvb.pp(name).add(projection);
                }
            }
            (Qkv::Fused(qkv), VitQkvNames::Fused { weight, bias }) => {
                uvb.add_tensor(weight, qkv.weight().clone());
                uvb.add_tensor(bias, qkv.bias().expect("loaded with one").clone());
            }
            _ => unreachable!("loaded as named"),
        }
        uvb.pp(self.names.output).add(&self.output);
        for (name, norm) in self.names.norms.into_iter().zip(&self.norms) {
            uvb.pp(name).add(norm);
        }
        for (name, linear) in self.names.mlp.into_iter().zip(&self.mlp) {
            uvb.pp(name).add(linear);
        }
        let scales = self.names.layer_scales.iter().flatten();
        for (name, scale) in scales.zip(self.layer_scales.iter().flatten()) {
            uvb.add_tensor(*name, scale.clone());
        }
    }
}

/// Which of a token's two places turns the first half of each head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstAxis {
    Column,
    Row,
}

/// The cosines and sines of a `(rows, columns)` grid's tokens: the head's first half turned by the column, the rest by
/// the row, in neighbouring pairs.
pub fn column_row_rope(
    grid: (usize, usize),
    head_dim: usize,
    theta: f64,
    vb: &ShardedVarBuilder,
) -> Result<VitRope> {
    let (cos, sin) = grid_rope(
        grid,
        FirstAxis::Column,
        head_dim,
        theta,
        vb.dtype(),
        vb.device(),
    )?;
    Ok(VitRope::Pairs(cos, sin))
}

/// The cosines and sines of a `(rows, columns)` grid's tokens, half of each head's pairs turned by either axis.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn grid_rope(
    (rows, columns): (usize, usize),
    first: FirstAxis,
    head_dim: usize,
    theta: f64,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let axis = head_dim / 2;
    let angles = (0..rows)
        .flat_map(|row| (0..columns).map(move |column| (row, column)))
        .flat_map(|(row, column)| {
            let places = match first {
                FirstAxis::Column => [column, row],
                FirstAxis::Row => [row, column],
            };
            places.into_iter().flat_map(move |at| {
                let pairs = (0..axis).step_by(2);
                pairs.map(move |i| at as f64 / theta.powf(i as f64 / axis as f64))
            })
        })
        .collect::<Vec<_>>();
    let table = |of: fn(f64) -> f64| {
        let values = angles.iter().map(|&angle| of(angle) as f32).collect();
        Tensor::from_vec::<_, f32>(values, (rows * columns, head_dim / 2), device)?.to_dtype(dtype)
    };
    Ok((table(f64::cos)?, table(f64::sin)?))
}
