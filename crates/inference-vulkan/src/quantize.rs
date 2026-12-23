//! GGUF 32-value block weight encoders on Vulkan (`quantize_weight.comp`).

use std::sync::Arc;

use crate::kit::Buffer;
use crate::{Error, Recorder, Result};

pub(crate) const QUANTIZE_WEIGHT_BINDINGS: usize = 2;
pub(crate) const QUANTIZE_WEIGHT_PUSH_BYTES: u32 = 4 * 4;
const WORKGROUP_SIZE: usize = 128;

/// A GGUF weight format encoded by `quantize_weight.comp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightQuantKind {
    Q8_0,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Mxfp4,
}

impl WeightQuantKind {
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Mxfp4 => 17,
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Q8_0 => 0,
            Self::Q4_0 => 1,
            Self::Q4_1 => 2,
            Self::Q5_0 => 3,
            Self::Q5_1 => 4,
            Self::Mxfp4 => 5,
        }
    }
}

/// Source element type of `QuantizeWeight::src`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizeSrcDType {
    F32,
    F16,
    Bf16,
}

impl QuantizeSrcDType {
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Bf16 => 2,
        }
    }
}

/// Quantizes `blocks` consecutive 32-value blocks from `src` into `out`.
pub struct QuantizeWeight<'a> {
    pub kind: WeightQuantKind,
    pub src_dtype: QuantizeSrcDType,
    pub src: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
    pub blocks: usize,
}

impl Recorder<'_> {
    /// Records [`QuantizeWeight`].
    pub fn quantize_weight(&self, op: &QuantizeWeight<'_>) -> Result<()> {
        let src_bytes = op.blocks * 32 * op.src_dtype.elem_bytes();
        let out_bytes = op.blocks * op.kind.block_bytes();
        if op.src.len() < src_bytes || op.out.len() < out_bytes {
            return Err(Error::Invalid(format!(
                "{:?} quantize of {} blocks needs {src_bytes} src / {out_bytes} out bytes, got {} / {}",
                op.kind,
                op.blocks,
                op.src.len(),
                op.out.len()
            )));
        }
        if op.kind == WeightQuantKind::Mxfp4 && !op.blocks.is_multiple_of(2) {
            return Err(Error::Invalid(
                "Vulkan MXFP4 encoder requires an even number of 32-value blocks".to_string(),
            ));
        }
        if op.blocks == 0 {
            return Ok(());
        }
        let threads = if op.kind == WeightQuantKind::Mxfp4 {
            op.blocks / 2
        } else {
            op.blocks
        };
        let push = crate::fp8::push(&[
            op.blocks,
            op.kind.code() as usize,
            op.src_dtype.code() as usize,
            0,
        ])?;
        let groups = threads.div_ceil(WORKGROUP_SIZE);
        let groups_x = crate::ops::grid_x(groups);
        self.context.kernels.quantize_weight.dispatch(
            self,
            &[op.src.buffer, op.out.buffer],
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(op.src.clone());
        self.retain(op.out.clone());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    fn e8m0_to_f32_half(e: u8) -> f32 {
        f32::from_bits(match e {
            0 | 1 => 0x0020_0000u32 << e,
            _ => u32::from(e - 1) << 23,
        })
    }

    fn ref_encode(kind: WeightQuantKind, values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity((values.len() / 32) * kind.block_bytes());
        for blk in values.as_chunks::<32>().0 {
            match kind {
                WeightQuantKind::Q8_0 => {
                    let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let d = amax / 127.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    for &v in blk {
                        let q = (v * id).round().clamp(-128.0, 127.0) as i8;
                        out.push(q as u8);
                    }
                }
                WeightQuantKind::Q4_0 => {
                    let (mut amax, mut mx) = (0.0f32, 0.0f32);
                    for &v in blk {
                        if amax < v.abs() {
                            amax = v.abs();
                            mx = v;
                        }
                    }
                    let d = mx / -8.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    for j in 0..16 {
                        let x0 = ((blk[j] * id + 8.5) as i32).clamp(0, 15) as u8;
                        let x1 = ((blk[j + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
                        out.push(x0 | (x1 << 4));
                    }
                }
                WeightQuantKind::Q4_1 => {
                    let vmin = blk.iter().fold(f32::MAX, |m, &v| m.min(v));
                    let vmax = blk.iter().fold(f32::MIN, |m, &v| m.max(v));
                    let d = (vmax - vmin) / 15.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    out.extend_from_slice(&half::f16::from_f32(vmin).to_le_bytes());
                    for j in 0..16 {
                        let x0 = (((blk[j] - vmin) * id + 0.5) as i32).clamp(0, 15) as u8;
                        let x1 = (((blk[j + 16] - vmin) * id + 0.5) as i32).clamp(0, 15) as u8;
                        out.push(x0 | (x1 << 4));
                    }
                }
                WeightQuantKind::Q5_0 => {
                    let (mut amax, mut mx) = (0.0f32, 0.0f32);
                    for &v in blk {
                        if amax < v.abs() {
                            amax = v.abs();
                            mx = v;
                        }
                    }
                    let d = mx / -16.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    let mut qh = 0u32;
                    let mut qs = [0u8; 16];
                    for j in 0..16 {
                        let x0 = ((blk[j] * id + 16.5) as i32).clamp(0, 31) as u8;
                        let x1 = ((blk[j + 16] * id + 16.5) as i32).clamp(0, 31) as u8;
                        qs[j] = (x0 & 0x0f) | ((x1 & 0x0f) << 4);
                        qh |= u32::from((x0 >> 4) & 1) << j;
                        qh |= u32::from((x1 >> 4) & 1) << (j + 16);
                    }
                    out.extend_from_slice(&qh.to_le_bytes());
                    out.extend_from_slice(&qs);
                }
                WeightQuantKind::Q5_1 => {
                    let vmin = blk.iter().fold(f32::MAX, |m, &v| m.min(v));
                    let vmax = blk.iter().fold(f32::MIN, |m, &v| m.max(v));
                    let d = (vmax - vmin) / 31.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    out.extend_from_slice(&half::f16::from_f32(vmin).to_le_bytes());
                    let mut qh = 0u32;
                    let mut qs = [0u8; 16];
                    for j in 0..16 {
                        let x0 = (((blk[j] - vmin) * id + 0.5) as i32).clamp(0, 31) as u8;
                        let x1 = (((blk[j + 16] - vmin) * id + 0.5) as i32).clamp(0, 31) as u8;
                        qs[j] = (x0 & 0x0f) | ((x1 & 0x0f) << 4);
                        qh |= u32::from((x0 >> 4) & 1) << j;
                        qh |= u32::from((x1 >> 4) & 1) << (j + 16);
                    }
                    out.extend_from_slice(&qh.to_le_bytes());
                    out.extend_from_slice(&qs);
                }
                WeightQuantKind::Mxfp4 => {
                    const TBL: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
                    let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let e = if amax > 0.0 {
                        (amax.log2().floor() - 2.0 + 127.0) as u8
                    } else {
                        0
                    };
                    let d = e8m0_to_f32_half(e);
                    let best = |x: f32| -> u8 {
                        let (mut bi, mut be) = (0u8, (f32::from(TBL[0]) * d - x).abs());
                        for (i, &t) in TBL.iter().enumerate().skip(1) {
                            let err = (f32::from(t) * d - x).abs();
                            if err < be {
                                be = err;
                                bi = i as u8;
                            }
                        }
                        bi
                    };
                    out.push(e);
                    for j in 0..16 {
                        out.push(best(blk[j]) | (best(blk[j + 16]) << 4));
                    }
                }
            }
        }
        out
    }

    #[test]
    fn vulkan_weight_quantizers_match_reference() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        let blocks = 8usize;
        let mut raw: Vec<f32> = (0..blocks * 32)
            .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
            .collect();
        // Include an all-zero block and a negative-dominant block.
        raw[32..64].fill(0.0);
        for (j, v) in raw[64..96].iter_mut().enumerate() {
            *v = -((j as f32 + 1.0) * 0.05);
        }

        for src_dtype in [
            QuantizeSrcDType::F32,
            QuantizeSrcDType::F16,
            QuantizeSrcDType::Bf16,
        ] {
            let (src_bytes, decoded): (Vec<u8>, Vec<f32>) = match src_dtype {
                QuantizeSrcDType::F32 => (
                    raw.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    raw.clone(),
                ),
                QuantizeSrcDType::F16 => {
                    let h: Vec<half::f16> = raw.iter().map(|&v| half::f16::from_f32(v)).collect();
                    (
                        h.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        h.iter().map(|v| v.to_f32()).collect(),
                    )
                }
                QuantizeSrcDType::Bf16 => {
                    let h: Vec<half::bf16> = raw.iter().map(|&v| half::bf16::from_f32(v)).collect();
                    (
                        h.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        h.iter().map(|v| v.to_f32()).collect(),
                    )
                }
            };
            let src = Arc::new(Buffer::with_bytes(context.device(), &src_bytes)?);
            for kind in [
                WeightQuantKind::Q8_0,
                WeightQuantKind::Q4_0,
                WeightQuantKind::Q4_1,
                WeightQuantKind::Q5_0,
                WeightQuantKind::Q5_1,
                WeightQuantKind::Mxfp4,
            ] {
                let want = ref_encode(kind, &decoded);
                let out = Arc::new(Buffer::new(context.device(), want.len())?);
                let op = QuantizeWeight {
                    kind,
                    src_dtype,
                    src: &src,
                    out: &out,
                    blocks,
                };
                context.submit(|r| r.quantize_weight(&op))?;
                let got = out.read()?;
                assert_eq!(got, want, "{kind:?} / {src_dtype:?}");
            }
        }
        Ok(())
    }
}
