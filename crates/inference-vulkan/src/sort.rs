//! Argsort along contiguous rows (asort_*.comp): a bitonic sort of each row's indices by order-preserving u32 keys,
//! in shared memory for rows up to [`SORT_SHARED_MAX_COLS`] padded, else over padded scratch rows a step a dispatch.

use std::sync::Arc;

use crate::ops::{At, grid_x};
use crate::{Buffer, Error, Half, Recorder, Result};

/// The widest padded row a workgroup sorts in shared memory (asort_rows.comp's MAX_PAD).
pub const SORT_SHARED_MAX_COLS: usize = 2048;
pub(crate) const SORT_ROWS_BINDINGS: usize = 2;
pub(crate) const SORT_ROWS_PUSH_BYTES: u32 = 5 * 4;
pub(crate) const SORT_FILL_BINDINGS: usize = 3;
pub(crate) const SORT_FILL_PUSH_BYTES: u32 = 4 * 4;
pub(crate) const SORT_STEP_BINDINGS: usize = 2;
pub(crate) const SORT_STEP_PUSH_BYTES: u32 = 6 * 4;
pub(crate) const SORT_UNPAD_BINDINGS: usize = 2;
pub(crate) const SORT_UNPAD_PUSH_BYTES: u32 = 3 * 4;
// the flat passes' threads a workgroup
const SORT_THREADS: usize = 256;

/// What a sort's values are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortValues {
    F32,
    Half(Half),
    U32,
}

/// The u32 indices that sort each of `rows` contiguous rows of `cols` values at `src`, into `out`.
pub struct ArgSort<'a> {
    pub rows: usize,
    pub cols: usize,
    pub ascending: bool,
    pub values: SortValues,
    pub src: At<'a>,
    pub out: &'a Arc<Buffer>,
    /// two buffers of [`ArgSort::scratch_bytes`] each (keys, indices) where rows are too long for shared memory
    pub scratch: Option<[&'a Arc<Buffer>; 2]>,
}

impl ArgSort<'_> {
    /// The bytes of each of the two scratch buffers a sort of `rows` rows of `cols` needs (the padded rows' keys,
    /// then their indices), `None` when its rows sort in shared memory.
    pub fn scratch_bytes(rows: usize, cols: usize) -> Option<usize> {
        let pad = cols.next_power_of_two();
        (pad > SORT_SHARED_MAX_COLS).then_some(rows * pad * 4)
    }
}

fn words(values: &[usize]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        let w =
            u32::try_from(v).map_err(|_| Error::Invalid(format!("a sort index {v} past u32")))?;
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    Ok(bytes)
}

// a flat pass's grid over `count` threads
fn flat_grid(count: usize) -> [u32; 3] {
    let groups = count.div_ceil(SORT_THREADS);
    let x = grid_x(groups).max(1);
    [x as u32, groups.div_ceil(x).max(1) as u32, 1]
}

impl Recorder<'_> {
    pub fn arg_sort(&self, op: &ArgSort<'_>) -> Result<()> {
        let count = op.rows * op.cols;
        if count == 0 {
            return Ok(());
        }
        let pad = op.cols.next_power_of_two();
        let kernels = &self.context.kernels;
        let [rows_kernel, fill_kernel] = match op.values {
            SortValues::F32 => [&kernels.asort_rows_f32, &kernels.asort_fill_f32],
            SortValues::Half(Half::Bf16) => [&kernels.asort_rows_bf16, &kernels.asort_fill_bf16],
            SortValues::Half(Half::F16) => [&kernels.asort_rows_f16, &kernels.asort_fill_f16],
            SortValues::U32 => [&kernels.asort_rows_u32, &kernels.asort_fill_u32],
        };
        let asc = usize::from(op.ascending);
        let Some(scratch_bytes) = ArgSort::scratch_bytes(op.rows, op.cols) else {
            let x = grid_x(op.rows).max(1);
            rows_kernel.dispatch(
                self,
                &[op.src.0.buffer, op.out.buffer],
                &words(&[op.cols, pad, asc, op.src.1, op.rows])?,
                [x as u32, op.rows.div_ceil(x) as u32, 1],
            );
            self.retain(op.src.0.clone());
            self.retain(op.out.clone());
            return Ok(());
        };
        let [keys, idx] = op
            .scratch
            .filter(|s| s.iter().all(|b| b.len() >= scratch_bytes))
            .ok_or_else(|| {
                Error::Invalid(format!(
                    "a sort of {} rows of {} without its scratch",
                    op.rows, op.cols
                ))
            })?;
        let total = op.rows * pad;
        fill_kernel.dispatch(
            self,
            &[op.src.0.buffer, keys.buffer, idx.buffer],
            &words(&[op.cols, pad, op.src.1, total])?,
            flat_grid(total),
        );
        let mut k = 2;
        while k <= pad {
            let mut j = k / 2;
            while j > 0 {
                kernels.asort_step.dispatch(
                    self,
                    &[keys.buffer, idx.buffer],
                    &words(&[op.cols, pad, asc, total, j, k])?,
                    flat_grid(total),
                );
                j /= 2;
            }
            k *= 2;
        }
        kernels.asort_unpad.dispatch(
            self,
            &[idx.buffer, op.out.buffer],
            &words(&[op.cols, pad, count])?,
            flat_grid(count),
        );
        self.retain(op.src.0.clone());
        self.retain(keys.clone());
        self.retain(idx.clone());
        self.retain(op.out.clone());
        Ok(())
    }
}
