//! A draft LM head over a reduced vocabulary, read out over the target's: the target verifies every draft, so a token
//! outside it costs acceptance, never output.

use std::fmt::Debug;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    IsqPlanParams, IsqRequest, IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard,
    QuantizedSerde,
};

/// `head`'s logits at its rows' target ids, `-inf` at every other id.
pub struct ReducedHead {
    head: Arc<dyn QuantMethod>,
    // `[target vocab]` u32 rows of `head`, one past them for an id it has none for
    gather: Tensor,
    // `[1]` `-inf`, the logit of an id without a row
    floor: Tensor,
    rows: usize,
}

impl Debug for ReducedHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ReducedHead({} rows, {:?})", self.rows, self.head)
    }
}

impl ReducedHead {
    /// `target_ids` holds the target id of each of `head`'s rows.
    pub fn new(
        head: Arc<dyn QuantMethod>,
        target_ids: &[u32],
        target_vocab: usize,
    ) -> Result<Self> {
        let missing = u32::try_from(target_ids.len()).map_err(inference_tensor::Error::wrap)?;
        let mut gather = vec![missing; target_vocab];
        for (row, &id) in (0u32..).zip(target_ids) {
            gather[id as usize] = row;
        }
        let (_, device) = head.dtype_and_device();
        Ok(Self {
            head,
            gather: Tensor::from_vec(gather, target_vocab, &device)?,
            floor: Tensor::new(&[f32::NEG_INFINITY], &device)?,
            rows: target_ids.len(),
        })
    }
}

impl QuantizedSerde for ReducedHead {
    fn name(&self) -> &'static str {
        "reduced-head"
    }
}

impl QuantMethod for ReducedHead {
    fn new(_method: QuantMethodConfig) -> Result<Self> {
        inference_tensor::bail!("a reduced head wraps a loaded head")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.head.dequantize_w()
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        let logits = self.head.forward_raw(a)?;
        let mut column = logits.dims().to_vec();
        *column.last_mut().expect("logits have a vocabulary") = 1;
        let floor = self.floor.to_dtype(logits.dtype())?.broadcast_as(column)?;
        Tensor::cat(&[&logits, &floor], D::Minus1)?.index_select(&self.gather, D::Minus1)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        self.head.quantized_act_type()
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        self.head.dtype_and_device()
    }

    fn plan_isq(&self, request: &IsqRequest) -> Result<IsqPlanParams> {
        self.head.plan_isq(request)
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("a reduced draft head takes no adapter")
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let head = self.head.clone().apply_isq(
            dtype,
            device.clone(),
            n_quantized,
            imatrix_weight,
            guard,
        )?;
        Ok(Arc::new(Self {
            head,
            gather: self.gather.to_device(&device)?,
            floor: self.floor.to_device(&device)?,
            rows: self.rows,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::UnquantLinear;

    #[test]
    fn logits_land_on_their_target_ids() -> Result<()> {
        let weight = Tensor::new(&[[1f32, 0.0], [0.0, 1.0], [1.0, 1.0]], &Device::Cpu)?;
        let linear = inference_tensor::nn::Linear::new(weight, None);
        let head = ReducedHead::new(
            Arc::new(<UnquantLinear as QuantMethod>::new(
                QuantMethodConfig::Unquantized(linear),
            )?),
            &[4, 0, 2],
            5,
        )?;
        let xs = Tensor::new(&[[[3f32, 5.0]], [[-1.0, 2.0]]], &Device::Cpu)?;
        let none = f32::NEG_INFINITY;
        assert_eq!(
            head.forward_raw(&xs)?.to_vec3::<f32>()?,
            [
                [[5.0, none, 8.0, none, 3.0]],
                [[2.0, none, 1.0, none, -1.0]]
            ]
        );
        Ok(())
    }
}
