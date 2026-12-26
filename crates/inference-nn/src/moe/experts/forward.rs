use std::sync::Arc;

use inference_quant::{
    HadamardRotation, LoraExpertExecution, QuantizedExpertKeys, QuantizedWeightSource,
};
use inference_tensor::{DType, Device, Result, Tensor};

use crate::layers::Activation;

#[derive(Clone, Copy)]
pub(super) enum MoEForwardPhase {
    Prefill,
    Decode,
}

impl MoEForwardPhase {
    pub(super) fn from_shape(seq_len: usize) -> Self {
        if seq_len > 1 {
            Self::Prefill
        } else {
            Self::Decode
        }
    }

    pub(super) fn is_prefill(self) -> bool {
        matches!(self, Self::Prefill)
    }
}

#[derive(Clone, Copy)]
pub(super) struct MoEForwardShape {
    pub batch_size: usize,
    pub seq_len: usize,
    pub hidden_dim: usize,
    pub num_tokens: usize,
    pub phase: MoEForwardPhase,
}

impl MoEForwardShape {
    pub(super) fn new(batch_size: usize, seq_len: usize, hidden_dim: usize) -> Self {
        Self {
            batch_size,
            seq_len,
            hidden_dim,
            num_tokens: batch_size * seq_len,
            phase: MoEForwardPhase::from_shape(seq_len),
        }
    }

    pub(super) fn flat(self) -> (usize, usize) {
        (self.num_tokens, self.hidden_dim)
    }

    pub(super) fn output(self) -> (usize, usize, usize) {
        (self.batch_size, self.seq_len, self.hidden_dim)
    }
}

pub(super) struct MoEForward<'a> {
    pub xs: &'a Tensor,
    pub xs_flat: &'a Tensor,
    pub topk_weights: &'a Tensor,
    pub topk_ids: &'a Tensor,
    pub original_dtype: DType,
    pub shape: MoEForwardShape,
    pub lora: Option<LoraExpertExecution>,
    // what the hidden rows of a folded down projection take before it
    pub down_rotation: Option<&'a HadamardRotation>,
}

/// What experts stored folded need of their activations: gate's and up's input rotated, and down's.
#[derive(Clone, Default)]
pub(super) struct ExpertRotations {
    pub input: Option<Arc<HadamardRotation>>,
    pub down: Option<Arc<HadamardRotation>>,
}

impl ExpertRotations {
    /// `None` where the fused paths cannot apply them: a gate and up folded apart, or value heads to regroup.
    pub(super) fn new(
        [gate, up, down]: [Option<Arc<HadamardRotation>>; 3],
    ) -> Option<ExpertRotations> {
        let alike = match (&gate, &up) {
            (Some(gate), Some(up)) => Arc::ptr_eq(gate, up),
            (None, None) => true,
            _ => false,
        };
        let by_row = [&gate, &down]
            .into_iter()
            .flatten()
            .all(|r| r.rotates_rows());
        (alike && by_row).then_some(ExpertRotations { input: gate, down })
    }

    /// The rotations of `source`'s stacks, on `device`.
    pub(super) fn read(
        source: &dyn QuantizedWeightSource,
        keys: &QuantizedExpertKeys,
        device: &Device,
    ) -> Result<Option<ExpertRotations>> {
        let [gate, up, down] =
            [&keys.gate, &keys.up, &keys.down].map(|key| source.rotation(key, device));
        Ok(Self::new([gate?, up?, down?]))
    }

    /// `xs_flat` as gate and up read it.
    pub(super) fn rotate_input(&self, xs_flat: Tensor) -> Result<Tensor> {
        match &self.input {
            Some(rotation) => rotation.rotate(&xs_flat),
            None => Ok(xs_flat),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct MoEForwardConfig {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub act: Activation,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub(super) enum MoECudaFastPath {
    Decode,
    GroupedPrefill,
}
