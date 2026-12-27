//! Walks through a draft block's candidate lattice: each row's `K` candidates scored given the candidate the row before
//! it took, picked greedily or drawn from the scores' softmax. Tensor ops only, so a captured graph can hold a walk.

use inference_tensor::{D, DType, IndexOp, Result, Tensor};

/// A block's candidates `[b, n, K]` U32 and their F32 scores `[b, n, sender, candidate]`, the senders being the row
/// before's candidates (row 0's are all the anchor).
pub(crate) struct Lattice<'a> {
    pub candidates: &'a Tensor,
    pub scores: &'a Tensor,
}

/// Greedy tokens `[b, n]` given each sender's best candidate `[b, n, K]`.
pub(crate) fn chain(idx: &Tensor, cand: &Tensor) -> Result<Tensor> {
    let (b, n, _) = cand.dims3()?;
    let mut j = Tensor::zeros((b, 1), DType::U32, cand.device())?;
    let mut picks = Vec::with_capacity(n);
    for row in 0..n {
        let next = idx
            .i((.., row))?
            .to_dtype(DType::U32)?
            .contiguous()?
            .gather(&j, 1)?;
        picks.push(cand.i((.., row))?.contiguous()?.gather(&next, 1)?);
        j = next;
    }
    Tensor::cat(&picks, 1)
}

impl Lattice<'_> {
    pub fn greedy(&self) -> Result<Tensor> {
        chain(&self.scores.argmax(D::Minus1)?, self.candidates)
    }

    /// Tokens `[b, n]` drawn row by row from the temperature softmax over each row's candidates, and those softmaxes
    /// `[b, n, K]`. A sequence at inverse temperature 0 takes its `greedy` tokens, its distributions one-hot. `cdf` is
    /// `[K, K]` upper-triangular ones, built once by the caller so a captured graph copies nothing.
    pub fn sample(
        &self,
        greedy: &Tensor,
        inverse_temperatures: &Tensor,
        uniforms: &Tensor,
        cdf: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let cand = self.candidates;
        let (b, n, k) = cand.dims3()?;
        let inv_t = inverse_temperatures.to_dtype(DType::F32)?.reshape((b, 1))?;
        let uniforms = uniforms.to_dtype(DType::F32)?.reshape((b, n))?;
        let mut sender = Tensor::zeros((b, 1), DType::U32, cand.device())?;
        let (mut tokens, mut probs) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for row in 0..n {
            let scores = self
                .scores
                .i((.., row))?
                .contiguous()?
                .gather(
                    &sender.unsqueeze(2)?.broadcast_as((b, 1, k))?.contiguous()?,
                    1,
                )?
                .squeeze(1)?
                .broadcast_mul(&inv_t)?;
            let p = inference_tensor::nn::ops::softmax_last_dim(&scores)?;
            let cumulative = p.matmul(cdf)?;
            let threshold = uniforms
                .narrow(1, row, 1)?
                .broadcast_mul(&cumulative.narrow(1, k - 1, 1)?)?;
            #[allow(clippy::cast_precision_loss)]
            let choice = threshold
                .broadcast_ge(&cumulative)?
                .to_dtype(DType::F32)?
                .sum_keepdim(1)?
                .minimum((k - 1) as f64)?
                .to_dtype(DType::U32)?;
            tokens.push(cand.i((.., row))?.contiguous()?.gather(&choice, 1)?);
            probs.push(p);
            sender = choice;
        }
        let sampled = Tensor::cat(&tokens, 1)?;
        let probs = Tensor::stack(&probs, 1)?;
        let greedy_rows = inv_t.le(0.0)?;
        let tokens = greedy_rows
            .broadcast_as((b, n))?
            .where_cond(greedy, &sampled)?;
        let one_hot = cand
            .broadcast_eq(&greedy.unsqueeze(2)?)?
            .to_dtype(DType::F32)?;
        let probs = greedy_rows
            .unsqueeze(2)?
            .broadcast_as((b, n, k))?
            .where_cond(&one_hot, &probs)?;
        Ok((tokens, probs))
    }
}
