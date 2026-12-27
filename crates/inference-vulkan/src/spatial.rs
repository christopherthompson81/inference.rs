//! Transposed convolutions, pooling and upsampling (conv_transpose.comp, pool2d.comp, upsample2d.comp): a thread an
//! output over strided f32 or 16-bit float input, into a contiguous output.

use std::sync::Arc;

use crate::ops::{
    At, MAX_GROUPS_Z, MatMul, MatOperand, TILED_MIN, UNFOLD_MAX_BYTES, grid_x, words,
};
use crate::{Buffer, Half, Recorder, Result};

pub(crate) const CONV_TRANSPOSE_BINDINGS: usize = 3;
pub(crate) const CONV_TRANSPOSE_PUSH_BYTES: u32 = 23 * 4;
pub(crate) const CONV_FOLD_BINDINGS: usize = 2;
pub(crate) const CONV_FOLD_PUSH_BYTES: u32 = 7 * 4;
pub(crate) const POOL_BINDINGS: usize = 2;
pub(crate) const POOL_PUSH_BYTES: u32 = 14 * 4;
pub(crate) const UPSAMPLE_BINDINGS: usize = 2;
pub(crate) const UPSAMPLE_PUSH_BYTES: u32 = 15 * 4;
const SPATIAL_THREADS: usize = 256;

/// x's (batch, channel, h, w) strides.
pub type Strides4 = [usize; 4];

/// A transposed 2D convolution: `x` (batch, c_in, i_h, i_w) and `w` (c_in, c_out, k_h, k_w), both strided, into `out`
/// (batch, c_out, o_h, o_w).
pub struct ConvTranspose2d<'a> {
    pub batch: usize,
    pub c_in: usize,
    pub c_out: usize,
    pub i_h: usize,
    pub i_w: usize,
    pub k_h: usize,
    pub k_w: usize,
    pub o_h: usize,
    pub o_w: usize,
    pub stride: usize,
    /// along h and w
    pub padding: (usize, usize),
    pub dilation: usize,
    pub x: At<'a>,
    pub x_strides: Strides4,
    pub w: At<'a>,
    pub w_strides: Strides4,
    pub out: &'a Arc<Buffer>,
}

/// A pooling's reduction over its window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolOp {
    Avg,
    Max,
}

/// Pooling of `x` (batch, channels, h, w) over (k_h, k_w) windows stepped by `stride`, into `out` (batch, channels,
/// o_h, o_w).
pub struct Pool2d<'a> {
    pub op: PoolOp,
    pub batch: usize,
    pub channels: usize,
    pub o_h: usize,
    pub o_w: usize,
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub x: At<'a>,
    pub x_strides: Strides4,
    pub out: &'a Arc<Buffer>,
}

/// How an upsample reads its source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UpsampleMode {
    Nearest,
    /// with the source step along h and w
    Bilinear {
        align_corners: bool,
        scale: (f32, f32),
    },
}

/// Upsampling of `x` (batch, channels, i_h, i_w) into `out` (batch, channels, o_h, o_w).
pub struct Upsample2d<'a> {
    pub mode: UpsampleMode,
    pub batch: usize,
    pub channels: usize,
    pub i_h: usize,
    pub i_w: usize,
    pub o_h: usize,
    pub o_w: usize,
    pub x: At<'a>,
    pub x_strides: Strides4,
    pub out: &'a Arc<Buffer>,
}

impl Recorder<'_> {
    pub fn conv_transpose2d(&self, op: &ConvTranspose2d<'_>, half: Option<Half>) -> Result<()> {
        if half.is_none() && self.conv_transpose1d_folded(op)? {
            return Ok(());
        }
        let [sb, sc, sh, sw] = op.x_strides;
        let [wi, wo, wh, ww] = op.w_strides;
        let bytes = words(&[
            op.batch,
            op.c_in,
            op.c_out,
            op.i_h,
            op.i_w,
            op.k_h,
            op.k_w,
            op.o_h,
            op.o_w,
            op.stride,
            op.padding.0,
            op.padding.1,
            op.dilation,
            op.x.1,
            sb,
            sc,
            sh,
            sw,
            op.w.1,
            wi,
            wo,
            wh,
            ww,
        ])?;
        let k = &self.context.kernels;
        let pipeline = match half {
            None => &k.conv_transpose_f32,
            Some(Half::Bf16) => &k.conv_transpose_bf16,
            Some(Half::F16) => &k.conv_transpose_f16,
        };
        let count = op.batch * op.c_out * op.o_h * op.o_w;
        self.spatial(pipeline, &[op.x.0, op.w.0, op.out], &bytes, count);
        Ok(())
    }

    // a dense f32 transposed convolution of one row as a matmul and an overlap-add; whether it took it (a thread an
    // output, the direct kernel reads each channel from a cache line of its own)
    fn conv_transpose1d_folded(&self, op: &ConvTranspose2d<'_>) -> Result<bool> {
        let [sb, sc, _, sw] = op.x_strides;
        let [wi, wo, _, ww] = op.w_strides;
        let m = op.c_out * op.k_w;
        let bytes = op.batch * m * op.i_w * 4;
        if (op.i_h, op.k_h, op.o_h, op.padding.0) != (1, 1, 1, 0)
            || (wo, ww) != (op.k_w, 1)
            || op.dilation != 1
            || op.c_in < TILED_MIN
            || op.i_w < TILED_MIN
            || m < TILED_MIN
            || op.batch > MAX_GROUPS_Z
            || bytes > UNFOLD_MAX_BYTES
        {
            return Ok(false);
        }
        let products = Arc::new(Buffer::new(op.out.device(), bytes)?);
        self.matmul_f32_exact(&MatMul {
            batch: op.batch,
            m,
            n: op.i_w,
            k: op.c_in,
            a: MatOperand {
                buffer: op.w.0,
                offset: op.w.1,
                batch_stride: 0,
                row_stride: 1,
                col_stride: wi,
            },
            b: MatOperand {
                buffer: op.x.0,
                offset: op.x.1,
                batch_stride: sb,
                row_stride: sc,
                col_stride: sw,
            },
            out: &products,
        })?;
        let bytes = words(&[
            op.batch,
            op.c_out,
            op.i_w,
            op.k_w,
            op.o_w,
            op.stride,
            op.padding.1,
        ])?;
        let count = op.batch * op.c_out * op.o_w;
        let fold = &self.context.kernels.conv_fold;
        self.spatial(fold, &[&products, op.out], &bytes, count);
        Ok(true)
    }

    pub fn pool2d(&self, op: &Pool2d<'_>, half: Option<Half>) -> Result<()> {
        let [sb, sc, sh, sw] = op.x_strides;
        let bytes = words(&[
            op.batch * op.channels,
            op.channels,
            op.o_h,
            op.o_w,
            op.kernel.0,
            op.kernel.1,
            op.stride.0,
            op.stride.1,
            usize::from(op.op == PoolOp::Max),
            op.x.1,
            sb,
            sc,
            sh,
            sw,
        ])?;
        let k = &self.context.kernels;
        let pipeline = match half {
            None => &k.pool2d_f32,
            Some(Half::Bf16) => &k.pool2d_bf16,
            Some(Half::F16) => &k.pool2d_f16,
        };
        let count = op.batch * op.channels * op.o_h * op.o_w;
        self.spatial(pipeline, &[op.x.0, op.out], &bytes, count);
        Ok(())
    }

    pub fn upsample2d(&self, op: &Upsample2d<'_>, half: Option<Half>) -> Result<()> {
        let [sb, sc, sh, sw] = op.x_strides;
        let (bilinear, align_corners, (scale_h, scale_w)) = match op.mode {
            UpsampleMode::Nearest => (0, 0, (0.0, 0.0)),
            UpsampleMode::Bilinear {
                align_corners,
                scale,
            } => (1, usize::from(align_corners), scale),
        };
        let head = words(&[
            op.batch * op.channels,
            op.channels,
            op.i_h,
            op.i_w,
            op.o_h,
            op.o_w,
            bilinear,
            align_corners,
        ])?;
        let tail = words(&[op.x.1, sb, sc, sh, sw])?;
        let bytes: Vec<u8> = [
            head,
            scale_h.to_le_bytes().to_vec(),
            scale_w.to_le_bytes().to_vec(),
            tail,
        ]
        .concat();
        let k = &self.context.kernels;
        let pipeline = match half {
            None => &k.upsample2d_f32,
            Some(Half::Bf16) => &k.upsample2d_bf16,
            Some(Half::F16) => &k.upsample2d_f16,
        };
        let count = op.batch * op.channels * op.o_h * op.o_w;
        self.spatial(pipeline, &[op.x.0, op.out], &bytes, count);
        Ok(())
    }

    fn spatial(
        &self,
        pipeline: &crate::kit::Pipeline,
        buffers: &[&Arc<Buffer>],
        bytes: &[u8],
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let groups = count.div_ceil(SPATIAL_THREADS);
        let groups_x = grid_x(groups);
        let handles: Vec<_> = buffers.iter().map(|b| b.buffer).collect();
        pipeline.dispatch(
            self,
            &handles,
            bytes,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in buffers {
            self.retain(Arc::<Buffer>::clone(buffer));
        }
    }
}
