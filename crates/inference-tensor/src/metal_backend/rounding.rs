//! How far a 16-bit kernel's output is from one rounding of the exact result.

use crate::{DType, Device, Result, Tensor};

/// The 16-bit dtypes, and the most one rounding moves a value of each, relative to it.
pub(super) const HALVES: [(DType, f64); 2] = [
    (DType::F16, 1. / 2048.), // 11 significant bits
    (DType::BF16, 1. / 256.), // 8
];

/// The largest distance of `got` from `want` (in f64) over one rounding of it plus `floor`.
pub(super) fn half_steps_off(
    got: &Tensor,
    want: &Tensor,
    half_step: f64,
    floor: f64,
) -> Result<f64> {
    let got = got.to_device(&Device::Cpu)?.to_dtype(DType::F64)?;
    let allowed = ((want.abs()? * half_step)? + floor)?;
    let off = (got - want)?.abs()?.div(&allowed)?.flatten_all()?;
    // a NaN is lost to a maximum
    let off = off.to_vec1::<f64>()?;
    Ok(off
        .into_iter()
        .fold(0., |worst, x| if x <= worst { worst } else { x }))
}
