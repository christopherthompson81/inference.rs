//! The residual streams: every sublayer reads its input as a weighted sum of them and writes its output into each, which
//! first forgets a little. The weights are constants of the checkpoint.

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Result, Tensor, nn::ops::sigmoid};

use super::config::WideResidual;
use crate::utils::unvarbuilder::UnVarBuilder;

// the checkpoint's logits, and the weights they stand for as a GGUF or a UQFF file holds them
const READ_LOGIT: &str = "read_logit";
const READ: &str = "read";
const WRITE_LOGIT: &str = "write_logit";
const WRITE: &str = "write";
const RETENTION_LOGIT: &str = "discount.retention_logit";
const RETENTION: &str = "retention";
// the published modules put the logits in a reader and a writer of a connection
const READER: &str = "reader";
const WRITER: &str = "writer";

// `[streams]` f32 weights: stored as they are, or as the logits `convert` takes
fn weights(
    vb: &ShardedVarBuilder,
    streams: usize,
    [stored, logit]: [&str; 2],
    convert: impl FnOnce(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    let vb = vb.clone().set_dtype(DType::F32);
    if vb.contains_tensor(stored) {
        return vb.get(streams, stored);
    }
    convert(&vb.get(streams, logit)?)
}

#[derive(Clone)]
pub(super) struct StreamRead {
    // `(1, streams)`
    weights: Tensor,
}

impl StreamRead {
    pub(super) fn load(streams: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let weights = weights(vb, streams, [READ, READ_LOGIT], sigmoid)?;
        Ok(Self {
            weights: weights.reshape((1, streams))?,
        })
    }

    /// `(batch, tokens, hidden)` out of `(batch, tokens, streams, hidden)`.
    pub(super) fn forward(&self, streams: &Tensor) -> Result<Tensor> {
        let (batch, tokens, count, hidden) = streams.dims4()?;
        let weights = self
            .weights
            .to_device(streams.device())?
            .broadcast_as((batch * tokens, 1, count))?
            .contiguous()?;
        weights
            .matmul(&streams.reshape((batch * tokens, count, hidden))?)?
            .reshape((batch, tokens, hidden))
    }

    pub(super) fn add_residual(&self, uvb: &UnVarBuilder) {
        if let Ok(weights) = self.weights.flatten_all() {
            uvb.add_tensor(READ, weights);
        }
    }
}

/// A sublayer's connection to the streams.
#[derive(Clone)]
pub(super) struct StreamWrite {
    pub(super) read: StreamRead,
    // `(streams, 1)`
    write: Tensor,
    retention: Tensor,
}

impl StreamWrite {
    pub(super) fn load(cfg: &WideResidual, vb: ShardedVarBuilder) -> Result<Self> {
        let (streams, max_forget) = (cfg.num_residuals, cfg.retention.max_forget);
        let vb_write = vb.pp(WRITER);
        let write = weights(&vb_write, streams, [WRITE, WRITE_LOGIT], |logit| {
            sigmoid(logit)? * 2.
        })?;
        let retention = weights(&vb_write, streams, [RETENTION, RETENTION_LOGIT], |logit| {
            (sigmoid(&logit.neg()?)? * -max_forget)? + 1.
        })?;
        Ok(Self {
            read: StreamRead::load(streams, &vb.pp(READER))?,
            write: write.reshape((streams, 1))?,
            retention: retention.reshape((streams, 1))?,
        })
    }

    /// The streams with `update`, `(batch, tokens, hidden)`, written into them.
    pub(super) fn forward(&self, streams: &Tensor, update: &Tensor) -> Result<Tensor> {
        let update = update.to_dtype(streams.dtype())?.unsqueeze(2)?;
        streams.broadcast_mul(&self.retention)? + update.broadcast_mul(&self.write)?
    }

    pub(super) fn add_residual(&self, uvb: &UnVarBuilder) {
        self.read.add_residual(&uvb.pp(READER));
        let uvb = uvb.pp(WRITER);
        for (name, weights) in [(WRITE, &self.write), (RETENTION, &self.retention)] {
            if let Ok(weights) = weights.flatten_all() {
                uvb.add_tensor(name, weights);
            }
        }
    }
}
