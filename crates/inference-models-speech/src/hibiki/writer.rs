//! The small model that writes a frame's codes one after another, from what the backbone thought and the text it wrote.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Linear, Module, ops::softmax_last_dim};
use inference_tensor::{D, DType, Result, Tensor};

use super::Shape;

struct Norm {
    scale: Tensor,
    eps: f64,
}

impl Module for Norm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = xs.to_dtype(DType::F32)?;
        let size = (xs.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?;
        xs.broadcast_div(&size)?.broadcast_mul(&self.scale)
    }
}

// one layer's matrices for one code of the frame
struct Matrices {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

struct Layer {
    attention_norm: Norm,
    ffn_norm: Norm,
    codes: Vec<Matrices>,
}

pub(super) struct Writer {
    input: Vec<Linear>,
    text: Tensor,
    codes: Vec<Tensor>,
    layers: Vec<Layer>,
    heads: Vec<Linear>,
    attention_heads: usize,
    dtype: DType,
}

fn pages(vb: &ShardedVarBuilder, name: &str) -> Result<Vec<Tensor>> {
    let stacked = vb.get_unchecked(name)?;
    (0..stacked.dim(0)?).map(|i| stacked.get(i)).collect()
}

fn linears(vb: &ShardedVarBuilder, name: &str) -> Result<Vec<Linear>> {
    let matrices = pages(vb, &format!("{name}.weight"))?;
    Ok(matrices.into_iter().map(|w| Linear::new(w, None)).collect())
}

impl Writer {
    pub fn new(shape: &Shape, vb: &ShardedVarBuilder) -> Result<Self> {
        let layer = |i: usize| -> Result<Layer> {
            let vb = vb.pp("layers").pp(i);
            let norm = |name: &str| -> Result<Norm> {
                Ok(Norm {
                    scale: vb.get_unchecked(name)?.to_dtype(DType::F32)?,
                    eps: shape.writer_eps,
                })
            };
            let mut parts = [
                "attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down",
            ]
            .map(|name| linears(&vb, name).map(Vec::into_iter));
            let mut codes = Vec::new();
            let mut next = |at: usize| match &mut parts[at] {
                Ok(matrices) => Ok(matrices.next()),
                Err(err) => Err(std::mem::replace(
                    err,
                    inference_tensor::Error::Msg(String::new()),
                )),
            };
            while let Some(q) = next(0)? {
                let mut rest = |at| {
                    next(at)?.ok_or_else(|| {
                        inference_tensor::Error::Msg("a layer lacks a code's matrix".to_string())
                    })
                };
                codes.push(Matrices {
                    q,
                    k: rest(1)?,
                    v: rest(2)?,
                    o: rest(3)?,
                    gate: rest(4)?,
                    up: rest(5)?,
                    down: rest(6)?,
                });
            }
            Ok(Layer {
                attention_norm: norm("ln1.weight")?,
                ffn_norm: norm("ln2.weight")?,
                codes,
            })
        };
        Ok(Self {
            input: linears(vb, "input")?,
            text: vb.get_unchecked("text.weight")?,
            codes: pages(vb, "codes.weight")?,
            layers: (0..shape.writer_layers).map(layer).collect::<Result<_>>()?,
            heads: linears(vb, "heads")?,
            attention_heads: shape.writer_heads,
            dtype: vb.dtype(),
        })
    }

    /// The codes in a frame.
    pub fn codebooks(&self) -> usize {
        self.heads.len()
    }

    /// The codes of the frame whose `text` token, `(1)`, was drawn from `thought`, `(1, width)`; `draw` picks each one
    /// from its logits, `(1, codes)`.
    pub fn write(
        &self,
        thought: &Tensor,
        text: &Tensor,
        draw: impl Fn(usize, &Tensor) -> Result<Tensor>,
    ) -> Result<Vec<Tensor>> {
        let mut past: Vec<Option<(Tensor, Tensor)>> = vec![None; self.layers.len()];
        let mut codes: Vec<Tensor> = Vec::with_capacity(self.heads.len());
        for (k, head) in self.heads.iter().enumerate() {
            // the later codes may share the last matrices
            let at = k.min(self.input.len() - 1);
            let before = match codes.last() {
                None => self.text.index_select(text, 0)?,
                Some(code) => self.codes[k - 1].index_select(code, 0)?,
            };
            let mut xs = (self.input[at].forward(thought)? + before)?;
            for (layer, past) in self.layers.iter().zip(&mut past) {
                xs = self.layer(layer, at, xs, past)?;
            }
            codes.push(draw(k, &head.forward(&xs)?.to_dtype(DType::F32)?)?);
        }
        Ok(codes)
    }

    fn layer(
        &self,
        layer: &Layer,
        at: usize,
        xs: Tensor,
        past: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let matrices = &layer.codes[at];
        let hs = layer.attention_norm.forward(&xs)?.to_dtype(self.dtype)?;
        // `(heads, 1, width)`, in no order of place: the frame's codes have no positions
        let heads = |xs: Tensor| xs.reshape((self.attention_heads, 1, ()));
        let q = heads(matrices.q.forward(&hs)?)?;
        let (mut k, mut v) = (
            heads(matrices.k.forward(&hs)?)?,
            heads(matrices.v.forward(&hs)?)?,
        );
        if let Some((past_k, past_v)) = past {
            k = Tensor::cat(&[&*past_k, &k], 1)?;
            v = Tensor::cat(&[&*past_v, &v], 1)?;
        }
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (q.dim(D::Minus1)? as f64).sqrt();
        let scores = (q
            .matmul(&k.transpose(1, 2)?.contiguous()?)?
            .to_dtype(DType::F32)?
            * scale)?;
        let attended = softmax_last_dim(&scores)?
            .to_dtype(self.dtype)?
            .matmul(&v)?;
        *past = Some((k, v));
        let xs = (xs + matrices.o.forward(&attended.reshape((1, ()))?)?)?;
        let hs = layer.ffn_norm.forward(&xs)?.to_dtype(self.dtype)?;
        let hs = (matrices.gate.forward(&hs)?.silu()? * matrices.up.forward(&hs)?)?;
        xs + matrices.down.forward(&hs)?
    }
}
