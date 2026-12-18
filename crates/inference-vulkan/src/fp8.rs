//! FP8 (E4M3) checkpoint linears kept as their bytes: the W8A16 matvec for decode rows, and the dequantization a prompt
//! pass's matmul takes, each scaled by the checkpoint's grid (a tensor's one scale, a row's, or a block's).

use std::sync::Arc;

use crate::kit::Buffer;
use crate::{Error, Recorder, Result};

pub(crate) const FP8_MATVEC_BINDINGS: usize = 4;
pub(crate) const FP8_MATVEC_PUSH_BYTES: u32 = 10 * 4;
pub(crate) const FP8_DEQUANT_BINDINGS: usize = 3;
pub(crate) const FP8_DEQUANT_PUSH_BYTES: u32 = 8 * 4;
/// The activation rows the FP8 matvec takes; more is a prompt pass, which dequantizes for a matmul.
pub const FP8_MATVEC_MAX_ROWS: usize = 8;
/// The columns the FP8 kernels need a row and a scale block to be a multiple of: the matvec reads 16 bytes a step.
pub const FP8_COLS: usize = 16;
// fp8_mat_vec's W rows a workgroup
const MATVEC_ROWS_PER_GROUP: usize = 4;
// fp8_dequant's threads a workgroup, each a word of four values
const DEQUANT_THREADS: usize = 256;
const DEQUANT_VALUES: usize = 4;

/// An E4M3 weight (`rows` x `cols` bytes from `w_offset`, 16-aligned) and its f32 scale grid (`(rows / block[0]) x
/// scale_cols` from `s_offset`, in floats); scale (i, j) covers rows `i * block[0]..` and columns `j * block[1]..`.
pub struct Fp8Weight<'a> {
    pub w: &'a Arc<Buffer>,
    pub w_offset: usize,
    pub scales: &'a Arc<Buffer>,
    pub s_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub block: [usize; 2],
    pub scale_cols: usize,
}

impl Fp8Weight<'_> {
    fn check(&self) -> Result<()> {
        let fits = self.cols.is_multiple_of(FP8_COLS)
            && self.block[1].is_multiple_of(FP8_COLS)
            && self.block[0] > 0
            && self.w_offset.is_multiple_of(FP8_COLS)
            && self.w.len() >= self.w_offset + self.rows * self.cols
            && self.scale_cols >= self.cols.div_ceil(self.block[1])
            && self.scales.len() / 4
                >= self.s_offset + self.rows.div_ceil(self.block[0]) * self.scale_cols;
        if fits {
            Ok(())
        } else {
            Err(Error::Invalid(format!(
                "an FP8 {}x{} weight at byte {} with {:?} scale blocks ({} a row)",
                self.rows, self.cols, self.w_offset, self.block, self.scale_cols
            )))
        }
    }

    fn words(&self) -> [usize; 4] {
        [self.block[0], self.block[1], self.scale_cols, self.s_offset]
    }
}

/// `y[r] = W x[r]` for `x_rows` (1..=[`FP8_MATVEC_MAX_ROWS`]) contiguous f32 rows of `cols` at `x_offset` (floats, a
/// multiple of 4),
/// into `x_rows` rows of `rows` at `y_offset`.
pub struct Fp8MatVec<'a> {
    pub weight: Fp8Weight<'a>,
    pub x: &'a Arc<Buffer>,
    pub x_offset: usize,
    pub x_rows: usize,
    pub y: &'a Arc<Buffer>,
    pub y_offset: usize,
    /// x's and y's 16-bit float type, f32 without one
    pub half: Option<crate::Half>,
}

/// The weight times its scales, row-major from `out_offset` (elements) of `out`: f32, or bf16/f16 by `half`.
pub struct Fp8Dequant<'a> {
    pub weight: Fp8Weight<'a>,
    pub out: &'a Arc<Buffer>,
    pub out_offset: usize,
    pub half: Option<crate::Half>,
}

pub(crate) fn push(values: &[usize]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        let v = u32::try_from(v)
            .map_err(|_| Error::Invalid(format!("FP8 kernel constant {v} past u32")))?;
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(bytes)
}

impl Recorder<'_> {
    /// Records [`Fp8MatVec`].
    pub fn fp8_mat_vec(&self, op: &Fp8MatVec<'_>) -> Result<()> {
        let w = &op.weight;
        w.check()?;
        let width = if op.half.is_some() { 2 } else { 4 };
        if !(1..=FP8_MATVEC_MAX_ROWS).contains(&op.x_rows)
            || op.x.len() / width < op.x_offset + op.x_rows * w.cols
            || op.y.len() / width < op.y_offset + op.x_rows * w.rows
            || !op.x_offset.is_multiple_of(4)
        {
            return Err(Error::Invalid(format!(
                "an FP8 matvec of {} rows of {} into {} outputs",
                op.x_rows, w.cols, w.rows
            )));
        }
        let [block_rows, block_cols, scale_cols, s_offset] = w.words();
        let bytes = push(&[
            w.rows,
            w.cols,
            op.x_rows,
            w.w_offset / FP8_COLS,
            s_offset,
            op.x_offset / 4,
            op.y_offset,
            block_rows,
            block_cols,
            scale_cols,
        ])?;
        self.add_work((w.rows * w.cols * op.x_rows) as u64);
        self.profile_shape(
            || format!("m={} n={} k={} e4m3", w.rows, op.x_rows, w.cols),
            w.rows * w.cols * op.x_rows,
        );
        self.profile_bytes(w.rows * w.cols + width * op.x_rows * (w.cols + w.rows));
        let groups = w.rows.div_ceil(MATVEC_ROWS_PER_GROUP);
        let groups_x = crate::ops::grid_x(groups);
        let kernels = &self.context.kernels;
        let pipeline = match op.half {
            None => &kernels.fp8_mat_vec,
            Some(crate::Half::Bf16) => &kernels.fp8_mat_vec_bf16,
            Some(crate::Half::F16) => &kernels.fp8_mat_vec_f16,
        };
        pipeline.dispatch(
            self,
            &[w.w.buffer, w.scales.buffer, op.x.buffer, op.y.buffer],
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [w.w, w.scales, op.x, op.y] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    /// Records [`Fp8Dequant`].
    pub fn fp8_dequant(&self, op: &Fp8Dequant<'_>) -> Result<()> {
        let w = &op.weight;
        w.check()?;
        let width = if op.half.is_some() { 2 } else { 4 };
        if op.out.len() < (op.out_offset + w.rows * w.cols) * width
            || (op.half.is_some() && !op.out_offset.is_multiple_of(2))
        {
            return Err(Error::Invalid(format!(
                "an FP8 dequantization of {}x{} into {} bytes at element {}",
                w.rows,
                w.cols,
                op.out.len(),
                op.out_offset
            )));
        }
        let [block_rows, block_cols, scale_cols, s_offset] = w.words();
        let bytes = push(&[
            w.rows,
            w.cols,
            w.w_offset / DEQUANT_VALUES,
            s_offset,
            op.out_offset,
            block_rows,
            block_cols,
            scale_cols,
        ])?;
        self.profile_shape(|| format!("{}x{} e4m3 to {}", w.rows, w.cols, width * 8), 0);
        self.profile_bytes(w.rows * w.cols * (1 + width));
        let kernels = &self.context.kernels;
        let pipeline = match op.half {
            None => &kernels.fp8_dequant,
            Some(crate::Half::Bf16) => &kernels.fp8_dequant_bf16,
            Some(crate::Half::F16) => &kernels.fp8_dequant_f16,
        };
        let groups = (w.rows * w.cols / DEQUANT_VALUES).div_ceil(DEQUANT_THREADS);
        let groups_x = crate::ops::grid_x(groups);
        pipeline.dispatch(
            self,
            &[w.w.buffer, w.scales.buffer, op.out.buffer],
            &bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [w.w, w.scales, op.out] {
            self.retain(buffer.clone());
        }
        Ok(())
    }
}
