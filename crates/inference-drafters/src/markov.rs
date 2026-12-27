//! DSpark's Markov heads: what a draft's logits gain from the pick before it, so that the picks chain greedily across
//! the block. The vanilla head adds `w2 . w1[prev]`; the recurrent one (`rnn`) reads `w1[prev]` through a rank-`r`
//! state gated by each draft row, as vLLM's `CohereDSparkMarkovHead` does.

use std::sync::Arc;

use inference_quant::QuantMethod;
use inference_tensor::{D, DType, IndexOp, Result, Tensor};

/// One step of a recurrent head from its joint projection `[batch, 3 rank]` (gate, candidate, output): the next state
/// and the latent its bias is read from.
pub(crate) fn gated_step(joint: &Tensor, state: &Tensor) -> Result<(Tensor, Tensor)> {
    let rank = state.dim(D::Minus1)?;
    let gate = inference_tensor::nn::ops::sigmoid(&joint.narrow(1, 0, rank)?)?;
    let candidate = joint.narrow(1, rank, rank)?.tanh()?;
    let state = ((&gate * state)? + ((1.0 - &gate)? * candidate)?)?;
    Ok((state, joint.narrow(1, 2 * rank, rank)?.tanh()?))
}

/// The recurrent head's joint projection, F32: its `[state, w1[prev]]` rows `[2 rank, 3 rank]`, its draft row's
/// `[hidden, 3 rank]` and its bias `[3 rank]`.
pub(crate) struct JointProjection {
    step: Tensor,
    row: Tensor,
    bias: Tensor,
}

impl JointProjection {
    /// From the checkpoint's `[3 rank, 2 rank + hidden]` weight and its bias.
    pub(crate) fn new(weight: &Tensor, bias: &Tensor) -> Result<Self> {
        let (rows, cols) = weight.dims2()?;
        let step = 2 * (rows / 3);
        let weight = weight.to_dtype(DType::F32)?.t()?;
        Ok(Self {
            step: weight.narrow(0, 0, step)?.contiguous()?,
            row: weight.narrow(0, step, cols - step)?.contiguous()?,
            bias: bias.to_dtype(DType::F32)?,
        })
    }
}

pub(crate) struct MarkovHead {
    // `[target vocab, rank]`
    pub(crate) w1: Tensor,
    // `rank` to the draft vocabulary
    pub(crate) w2: Arc<dyn QuantMethod>,
    pub(crate) joint: Option<JointProjection>,
}

impl MarkovHead {
    /// Greedy picks `[batch, drafts]`, as target ids, from the draft rows `[batch, drafts, hidden]`, their base logits
    /// `[batch, drafts, draft vocab]` and each row's anchor `[batch]`; `target_ids` maps a reduced draft vocabulary.
    pub(crate) fn chain_greedy(
        &self,
        rows: &Tensor,
        logits: &Tensor,
        anchors: &Tensor,
        target_ids: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (batch, drafts, _) = logits.dims3()?;
        let recurrence = self
            .joint
            .as_ref()
            .map(|joint| -> Result<_> {
                let row_terms = rows
                    .to_dtype(DType::F32)?
                    .broadcast_matmul(&joint.row)?
                    .broadcast_add(&joint.bias)?;
                let state = Tensor::zeros((batch, self.w1.dim(1)?), DType::F32, rows.device())?;
                Ok((joint, row_terms, state))
            })
            .transpose()?;
        let mut state = recurrence.as_ref().map(|(_, _, state)| state.clone());
        let mut prev = anchors.clone();
        let mut picks = Vec::with_capacity(drafts);
        for i in 0..drafts {
            let mut latent = self.w1.index_select(&prev, 0)?;
            if let (Some((joint, row_terms, _)), Some(last)) = (&recurrence, &state) {
                let joint = Tensor::cat(&[last, &latent.to_dtype(DType::F32)?], 1)?
                    .matmul(&joint.step)?
                    .add(&row_terms.i((.., i))?)?;
                let (next, output) = gated_step(&joint, last)?;
                state = Some(next);
                latent = output.to_dtype(latent.dtype())?;
            }
            let bias = self.w2.forward(&latent)?.to_dtype(logits.dtype())?;
            prev = to_target((logits.i((.., i))? + bias)?.argmax(D::Minus1)?, target_ids)?;
            picks.push(prev.clone());
        }
        Tensor::stack(&picks, 1)
    }
}

/// Draft ids of any shape as target ids.
pub(crate) fn to_target(ids: Tensor, target_ids: Option<&Tensor>) -> Result<Tensor> {
    match target_ids {
        Some(table) => table
            .index_select(&ids.flatten_all()?, 0)?
            .reshape(ids.shape()),
        None => Ok(ids),
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use inference_quant::{QuantMethod, QuantMethodConfig, UnquantLinear};
    use inference_tensor::{DType, Device, Result, Tensor};

    use super::{JointProjection, MarkovHead};

    // vLLM's heads over random weights and a reduced vocabulary (`scripts/dspark_tiny_reference.py`)
    const FIXTURE: &[u8] = include_bytes!("fixtures/dspark_tiny.safetensors");

    fn chains_match_the_reference(device: &Device) -> Result<()> {
        let fixture: HashMap<String, Tensor> =
            inference_tensor::safetensors::load_buffer(FIXTURE, device)?;
        let ids = |name: &str| fixture[name].to_dtype(DType::U32);
        let weight = |name: &str| &fixture[&format!("markov_head.{name}")];
        let linear = inference_tensor::nn::Linear::new(weight("markov_w2.weight").clone(), None);
        let w2: Arc<dyn QuantMethod> =
            Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(linear))?);
        let target_ids = ids("target_ids")?;
        for (chain, recurrent) in [("recurrent", true), ("vanilla", false)] {
            let head = MarkovHead {
                w1: weight("markov_w1.weight").clone(),
                w2: w2.clone(),
                joint: recurrent
                    .then(|| {
                        JointProjection::new(weight("joint_proj.weight"), weight("joint_proj.bias"))
                    })
                    .transpose()?,
            };
            let picks = head.chain_greedy(
                &fixture["rows"],
                &fixture["logits"],
                &ids("anchors")?,
                Some(&target_ids),
            )?;
            assert_eq!(
                picks.to_vec2::<u32>()?,
                ids(chain)?.to_vec2::<u32>()?,
                "{chain}"
            );
        }
        Ok(())
    }

    #[test]
    fn the_chains_match_the_reference() -> Result<()> {
        chains_match_the_reference(&Device::Cpu)
    }

    #[test]
    fn the_chains_match_the_reference_on_vulkan() -> Result<()> {
        match Device::new_vulkan(0) {
            Ok(device) => chains_match_the_reference(&device),
            Err(_) => Ok(()),
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn the_chains_match_the_reference_on_cuda() -> Result<()> {
        inference_nn::skip_without_cuda!();
        chains_match_the_reference(&Device::new_cuda(0)?)
    }
}
