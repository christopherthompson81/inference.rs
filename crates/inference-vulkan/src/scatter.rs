//! Scatters into a buffer in place (scatter.comp): set, add, and index_add's adds, a thread a (left, right) position.

use std::sync::Arc;

use crate::ops::At;
use crate::{Buffer, Error, Half, Recorder, Result};

pub(crate) const SCATTER_BINDINGS: usize = 3;
pub(crate) const SCATTER_PUSH_BYTES: u32 = 8 * 4;
const SCATTER_THREADS: usize = 256;
// the workgroups a scatter spreads its positions over
const SCATTER_MAX_GROUPS: usize = 4096;

/// What a scatter writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScatterMode {
    /// `dst[l, ids[l, j, r], r] = src[l, j, r]`, ids laid out as src
    Set,
    /// `dst[l, ids[l, j, r], r] += src[l, j, r]`
    Add,
    /// `dst[l, ids[j], r] += src[l, j, r]`, an id a `j`
    IndexAdd,
}

/// A scatter of `src` (left, src_dim, right) into `dst` (left, dst_dim, right), both contiguous, with u32 ids; an id
/// past `dst_dim` is skipped. Values f32, or a 16-bit float (summed in f32).
pub struct Scatter<'a> {
    pub mode: ScatterMode,
    pub left: usize,
    pub src_dim: usize,
    pub dst_dim: usize,
    pub right: usize,
    pub half: Option<Half>,
    pub ids: At<'a>,
    pub src: At<'a>,
    pub dst: At<'a>,
}

impl Recorder<'_> {
    pub fn scatter(&self, op: &Scatter<'_>) -> Result<()> {
        let positions = op.left * op.right;
        if positions == 0 || op.src_dim == 0 {
            return Ok(());
        }
        let small = |v: usize| {
            u32::try_from(v).map_err(|_| Error::Invalid(format!("a scatter index {v} past u32")))
        };
        let mode = match op.mode {
            ScatterMode::Set => 0,
            ScatterMode::Add => 1,
            ScatterMode::IndexAdd => 2,
        };
        let words = [
            small(op.left)?,
            small(op.src_dim)?,
            small(op.dst_dim)?,
            small(op.right)?,
            mode,
            small(op.ids.1)?,
            small(op.src.1)?,
            small(op.dst.1)?,
        ];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let kernels = &self.context.kernels;
        let pipeline = match op.half {
            None => &kernels.scatter_f32,
            Some(Half::Bf16) => &kernels.scatter_bf16,
            Some(Half::F16) => &kernels.scatter_f16,
        };
        let groups = positions.div_ceil(SCATTER_THREADS).min(SCATTER_MAX_GROUPS) as u32;
        pipeline.dispatch(
            self,
            &[op.ids.0.buffer, op.src.0.buffer, op.dst.0.buffer],
            &bytes,
            [groups, 1, 1],
        );
        for buffer in [op.ids.0, op.src.0, op.dst.0] {
            self.retain(Arc::<Buffer>::clone(buffer));
        }
        Ok(())
    }
}
