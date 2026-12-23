//! GGUF 32-value block weight encoders on Vulkan (`quantize_weight.comp`).

use std::sync::Arc;

use crate::kit::Buffer;
use crate::{Error, Recorder, Result};

pub(crate) const QUANTIZE_WEIGHT_BINDINGS: usize = 2;
pub(crate) const IQ_IMAT_QUANTIZE_BINDINGS: usize = 3;
pub(crate) const IQ_GRID_QUANTIZE_BINDINGS: usize = 6;
pub(crate) const KT_QUANTIZE_BINDINGS: usize = 5;
pub(crate) const MXFP4_QUANTIZE_BINDINGS: usize = 3;
pub(crate) const AFQ_QUANTIZE_BINDINGS: usize = 4;
pub(crate) const QUANTIZE_WEIGHT_PUSH_BYTES: u32 = 4 * 4;
pub(crate) const IQ_IMAT_QUANTIZE_PUSH_BYTES: u32 = 8 * 4;
pub(crate) const IQ_GRID_QUANTIZE_PUSH_BYTES: u32 = 8 * 4;
pub(crate) const KT_QUANTIZE_PUSH_BYTES: u32 = 16 * 4;
const WORKGROUP_SIZE: usize = 128;
const K_WORKGROUP_SIZE: usize = 64;
const HQQ_WORKGROUP_SIZE: usize = 256;

/// Quantizes `total_groups` groups of `group_size` values from `src` into packed `w_q`, `scales`, and `biases`.
pub struct AfqQuantize<'a> {
    pub src_dtype: QuantizeSrcDType,
    pub bits: usize,
    pub group_size: usize,
    pub total_groups: usize,
    pub src: &'a Arc<Buffer>,
    pub w_q: &'a Arc<Buffer>,
    pub scales: &'a Arc<Buffer>,
    pub biases: &'a Arc<Buffer>,
}

/// Packs HQQ quantized codes into `out` (matches `hqq_bitpack.cu` for 1, 2, 3, 4, and 8 bits).
pub struct HqqBitpack<'a> {
    pub bits: usize,
    pub num_input_rows: usize,
    pub input_width: usize,
    pub src: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
}

/// Quantizes `total_blocks` 32-value blocks into MXFP4Layer layout (`blocks` + `scales`).
pub struct Mxfp4Quantize<'a> {
    pub src_dtype: QuantizeSrcDType,
    pub total_blocks: usize,
    pub src: &'a Arc<Buffer>,
    pub blocks: &'a Arc<Buffer>,
    pub scales: &'a Arc<Buffer>,
}

/// Quantizes `rows` rows of `cols` values (`cols % 256 == 0`) into GGUF `IQ4_KS` rows (optional imatrix).
pub struct Iq4KsQuantize<'a> {
    pub src_dtype: QuantizeSrcDType,
    pub rows: usize,
    pub cols: usize,
    pub src: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
    pub imatrix: Option<&'a Arc<Buffer>>,
    pub rows_per_imatrix: usize,
}

/// A GGUF lattice/grid 256-value super-block format encoded by `quantize_iq_grid.comp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IqGridQuantKind {
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq1S,
    Iq1M,
}

impl IqGridQuantKind {
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq2S => 82,
            Self::Iq3Xxs => 98,
            Self::Iq3S => 110,
            Self::Iq1S => 50,
            Self::Iq1M => 56,
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Iq2Xxs => 0,
            Self::Iq2Xs => 1,
            Self::Iq2S => 2,
            Self::Iq3Xxs => 3,
            Self::Iq3S => 4,
            Self::Iq1S => 5,
            Self::Iq1M => 6,
        }
    }
}

/// Quantizes `rows` rows of `cols` values (`cols % 256 == 0`) with precomputed grid tables and optional imatrix.
pub struct QuantizeIqGrid<'a> {
    pub kind: IqGridQuantKind,
    pub src_dtype: QuantizeSrcDType,
    pub rows: usize,
    pub cols: usize,
    pub src: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
    pub grid: &'a Arc<Buffer>,
    pub map: &'a Arc<Buffer>,
    pub neighbours: &'a Arc<Buffer>,
    pub imatrix: Option<&'a Arc<Buffer>>,
    pub rows_per_imatrix: usize,
}

/// A GGUF block format of ternary, sign or two-bit values, encoded by `quantize_tq.comp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TqQuantKind {
    Tq1_0,
    Tq2_0,
    Q1_0,
    Q2_0,
}

impl TqQuantKind {
    pub fn block_values(self) -> usize {
        match self {
            Self::Tq1_0 | Self::Tq2_0 => 256,
            Self::Q1_0 => 128,
            Self::Q2_0 => 64,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::Tq1_0 => 54,
            Self::Tq2_0 => 66,
            Self::Q1_0 | Self::Q2_0 => 18,
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Tq1_0 => 0,
            Self::Tq2_0 => 1,
            Self::Q1_0 => 2,
            Self::Q2_0 => 3,
        }
    }
}

/// Quantizes `blocks` consecutive blocks from `src` into `out`.
pub struct QuantizeTq<'a> {
    pub kind: TqQuantKind,
    pub src_dtype: QuantizeSrcDType,
    pub src: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
    pub blocks: usize,
}

/// A GGUF trellis row weight format encoded by `quantize_kt.comp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KtQuantKind {
    Iq1Kt,
    Iq2Kt,
    Iq3Kt,
    Iq4Kt,
}

impl KtQuantKind {
    pub fn row_bytes(self, cols: usize) -> usize {
        let nb = cols / 256;
        match self {
            Self::Iq1Kt => 4 + nb * 56,
            Self::Iq2Kt => 4 + nb * 68,
            Self::Iq3Kt => 4 + nb * 100,
            Self::Iq4Kt => 4 + nb * 128,
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Iq1Kt => 0,
            Self::Iq2Kt => 1,
            Self::Iq3Kt => 2,
            Self::Iq4Kt => 3,
        }
    }
}

/// Element offsets into the packed `tables_f32` and `tables_u32` buffers passed to [`QuantizeKt`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KtTableOffsets {
    pub ncodes: usize,
    pub f_off0: usize,
    pub f_off1: usize,
    pub f_off2: usize,
    pub u_off0: usize,
    pub u_off1: usize,
    pub u_off2: usize,
}

/// Quantizes `rows` rows of `cols` values (`cols % 256 == 0`, `cols <= 16384`) into a trellis format.
pub struct QuantizeKt<'a> {
    pub kind: KtQuantKind,
    pub src_dtype: QuantizeSrcDType,
    pub rows: usize,
    pub cols: usize,
    pub src: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
    pub tables_f32: &'a Arc<Buffer>,
    pub tables_u32: &'a Arc<Buffer>,
    pub offsets: KtTableOffsets,
    pub imatrix: Option<&'a Arc<Buffer>>,
    pub rows_per_imatrix: usize,
}

/// An `ik_llama.cpp` row-based table quant format encoded by `quantize_iq_ks_kl.comp` (no imatrix, `cols % 256 == 0`, `cols <= 16384`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IqKsKlQuantKind {
    Iq2Ks,
    Iq2Kl,
    Iq5Ks,
}

impl IqKsKlQuantKind {
    pub fn row_bytes(self, cols: usize) -> usize {
        let nb = cols / 256;
        match self {
            Self::Iq2Ks => 2 + nb * 70,
            Self::Iq2Kl => 2 + nb * 86,
            Self::Iq5Ks => 4 + nb * 168,
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Iq2Ks => 0,
            Self::Iq2Kl => 1,
            Self::Iq5Ks => 2,
        }
    }
}

/// Quantizes `rows` rows of `cols` values (`cols % 256 == 0`, `cols <= 16384`) from `src` into `out` (optional imatrix).
pub struct QuantizeIqKsKl<'a> {
    pub kind: IqKsKlQuantKind,
    pub src_dtype: QuantizeSrcDType,
    pub rows: usize,
    pub cols: usize,
    pub src: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
    pub imatrix: Option<&'a Arc<Buffer>>,
    pub rows_per_imatrix: usize,
}

/// An `ik_llama.cpp` 256-value super-block table quant format encoded by `quantize_iq_k.comp` (no imatrix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IqKQuantKind {
    Iq2K,
    Iq3K,
    Iq4K,
    Iq5K,
    Iq6K,
}

impl IqKQuantKind {
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Iq2K => 76,
            Self::Iq3K => 110,
            Self::Iq4K => 144,
            Self::Iq5K => 176,
            Self::Iq6K => 212,
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Iq2K => 0,
            Self::Iq3K => 1,
            Self::Iq4K => 2,
            Self::Iq5K => 3,
            Self::Iq6K => 4,
        }
    }
}

/// Quantizes `supers` consecutive 256-value super-blocks from `src` into `out` (optional imatrix).
pub struct QuantizeIqK<'a> {
    pub kind: IqKQuantKind,
    pub src_dtype: QuantizeSrcDType,
    pub src: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
    pub supers: usize,
    pub cols: usize,
    pub imatrix: Option<&'a Arc<Buffer>>,
    pub rows_per_imatrix: usize,
}

/// A GGUF weight format encoded by `quantize_q2k_q3k_nvfp4.comp` (no imatrix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtWeightQuantKind {
    Q2K,
    Q3K,
    Nvfp4,
}

impl ExtWeightQuantKind {
    pub fn block_size(self) -> usize {
        match self {
            Self::Q2K | Self::Q3K => 256,
            Self::Nvfp4 => 64,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Nvfp4 => 36,
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Q2K => 0,
            Self::Q3K => 1,
            Self::Nvfp4 => 2,
        }
    }
}

/// Quantizes `blocks` consecutive blocks (`256` values for `Q2K`/`Q3K`, `64` for `Nvfp4`) from `src` into `out`.
pub struct QuantizeExtWeight<'a> {
    pub kind: ExtWeightQuantKind,
    pub src_dtype: QuantizeSrcDType,
    pub src: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
    pub blocks: usize,
}

/// A GGUF 256-value super-block weight format encoded by `quantize_k_weight.comp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuperBlockQuantKind {
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
}

impl SuperBlockQuantKind {
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Xs => 136,
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Q4K => 0,
            Self::Q5K => 1,
            Self::Q6K => 2,
            Self::Iq4Xs => 3,
        }
    }
}

/// Quantizes `supers` consecutive 256-value super-blocks from `src` into `out` (no imatrix).
pub struct QuantizeKWeight<'a> {
    pub kind: SuperBlockQuantKind,
    pub src_dtype: QuantizeSrcDType,
    pub src: &'a Arc<Buffer>,
    pub out: &'a Arc<Buffer>,
    pub supers: usize,
}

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

    /// Records [`QuantizeIqGrid`].
    pub fn quantize_iq_grid(&self, op: &QuantizeIqGrid<'_>) -> Result<()> {
        let supers = (op.rows * op.cols) / 256;
        let src_bytes = op.rows * op.cols * op.src_dtype.elem_bytes();
        let out_bytes = supers * op.kind.block_bytes();
        if op.cols == 0
            || !op.cols.is_multiple_of(256)
            || op.src.len() < src_bytes
            || op.out.len() < out_bytes
        {
            return Err(Error::Invalid(format!(
                "{:?} quantize ({}x{}) needs cols % 256 == 0 and {src_bytes} src / {out_bytes} out bytes",
                op.kind, op.rows, op.cols
            )));
        }
        if supers == 0 {
            return Ok(());
        }
        let requires_imatrix = matches!(
            op.kind,
            IqGridQuantKind::Iq2Xxs | IqGridQuantKind::Iq2Xs | IqGridQuantKind::Iq1S
        );
        if requires_imatrix && op.imatrix.is_none() {
            return Err(Error::Invalid(format!(
                "{:?} quantize requires an imatrix buffer",
                op.kind
            )));
        }
        let (has_imatrix, imat_buf, rows_per_imatrix) = match op.imatrix {
            Some(buf) => (1usize, buf, op.rows_per_imatrix.max(1)),
            None => (0usize, op.src, 1usize),
        };
        let push = crate::fp8::push(&[
            supers,
            op.cols,
            op.kind.code() as usize,
            op.src_dtype.code() as usize,
            has_imatrix,
            rows_per_imatrix,
            0,
            0,
        ])?;
        let groups = supers.div_ceil(K_WORKGROUP_SIZE);
        let groups_x = crate::ops::grid_x(groups);
        self.context.kernels.quantize_iq_grid.dispatch(
            self,
            &[
                op.src.buffer,
                op.out.buffer,
                op.grid.buffer,
                op.map.buffer,
                op.neighbours.buffer,
                imat_buf.buffer,
            ],
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.src, op.out, op.grid, op.map, op.neighbours, imat_buf] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    /// Records [`QuantizeTq`].
    pub fn quantize_tq(&self, op: &QuantizeTq<'_>) -> Result<()> {
        let src_bytes = op.blocks * op.kind.block_values() * op.src_dtype.elem_bytes();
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
        if op.blocks == 0 {
            return Ok(());
        }
        let push = crate::fp8::push(&[
            op.blocks,
            op.kind.code() as usize,
            op.src_dtype.code() as usize,
            0,
        ])?;
        let groups = op.blocks.div_ceil(K_WORKGROUP_SIZE);
        let groups_x = crate::ops::grid_x(groups);
        self.context.kernels.quantize_tq.dispatch(
            self,
            &[op.src.buffer, op.out.buffer],
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(op.src.clone());
        self.retain(op.out.clone());
        Ok(())
    }

    /// Records [`QuantizeKt`].
    pub fn quantize_kt(&self, op: &QuantizeKt<'_>) -> Result<()> {
        let src_bytes = op.rows * op.cols * op.src_dtype.elem_bytes();
        let out_bytes = op.rows * op.kind.row_bytes(op.cols);
        if op.cols == 0
            || !op.cols.is_multiple_of(256)
            || op.cols > 16384
            || op.src.len() < src_bytes
            || op.out.len() < out_bytes
        {
            return Err(Error::Invalid(format!(
                "{:?} quantize ({}x{}) needs cols % 256 == 0 (<= 16384) and {src_bytes} src / {out_bytes} out bytes",
                op.kind, op.rows, op.cols
            )));
        }
        if op.rows == 0 {
            return Ok(());
        }
        let (has_imatrix, imat_buf, rows_per_imatrix) = match op.imatrix {
            Some(buf) => (1usize, buf, op.rows_per_imatrix.max(1)),
            None => (0usize, op.src, 1usize),
        };
        let push = crate::fp8::push(&[
            op.rows,
            op.cols,
            op.kind.code() as usize,
            op.src_dtype.code() as usize,
            has_imatrix,
            rows_per_imatrix,
            op.offsets.ncodes,
            op.offsets.f_off0,
            op.offsets.f_off1,
            op.offsets.f_off2,
            op.offsets.u_off0,
            op.offsets.u_off1,
            op.offsets.u_off2,
            0,
            0,
            0,
        ])?;
        let groups_x = crate::ops::grid_x(op.rows);
        self.context.kernels.quantize_kt.dispatch(
            self,
            &[
                op.src.buffer,
                op.out.buffer,
                op.tables_f32.buffer,
                op.tables_u32.buffer,
                imat_buf.buffer,
            ],
            &push,
            [groups_x as u32, op.rows.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.src, op.out, op.tables_f32, op.tables_u32, imat_buf] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    /// Records [`QuantizeIqKsKl`].
    pub fn quantize_iq_ks_kl(&self, op: &QuantizeIqKsKl<'_>) -> Result<()> {
        let src_bytes = op.rows * op.cols * op.src_dtype.elem_bytes();
        let out_bytes = op.rows * op.kind.row_bytes(op.cols);
        if op.cols == 0
            || !op.cols.is_multiple_of(256)
            || op.cols > 16384
            || op.src.len() < src_bytes
            || op.out.len() < out_bytes
        {
            return Err(Error::Invalid(format!(
                "{:?} quantize ({}x{}) needs cols % 256 == 0 (<= 16384) and {src_bytes} src / {out_bytes} out bytes",
                op.kind, op.rows, op.cols
            )));
        }
        if op.rows == 0 {
            return Ok(());
        }
        let (has_imatrix, imat_buf, rows_per_imatrix) = match op.imatrix {
            Some(buf) => (1usize, buf, op.rows_per_imatrix.max(1)),
            None => (0usize, op.src, 1usize),
        };
        let push = crate::fp8::push(&[
            op.rows,
            op.cols,
            op.kind.code() as usize,
            op.src_dtype.code() as usize,
            has_imatrix,
            rows_per_imatrix,
            0,
            0,
        ])?;
        let groups_x = crate::ops::grid_x(op.rows);
        self.context.kernels.quantize_iq_ks_kl.dispatch(
            self,
            &[op.src.buffer, op.out.buffer, imat_buf.buffer],
            &push,
            [groups_x as u32, op.rows.div_ceil(groups_x) as u32, 1],
        );
        self.retain(op.src.clone());
        self.retain(op.out.clone());
        self.retain(imat_buf.clone());
        Ok(())
    }

    /// Records [`QuantizeIqK`].
    pub fn quantize_iq_k(&self, op: &QuantizeIqK<'_>) -> Result<()> {
        let src_bytes = op.supers * 256 * op.src_dtype.elem_bytes();
        let out_bytes = op.supers * op.kind.block_bytes();
        if op.src.len() < src_bytes || op.out.len() < out_bytes {
            return Err(Error::Invalid(format!(
                "{:?} quantize of {} super-blocks needs {src_bytes} src / {out_bytes} out bytes, got {} / {}",
                op.kind,
                op.supers,
                op.src.len(),
                op.out.len()
            )));
        }
        if op.supers == 0 {
            return Ok(());
        }
        let cols = if op.cols == 0 { 256 } else { op.cols };
        let (has_imatrix, imat_buf, rows_per_imatrix) = match op.imatrix {
            Some(buf) => (1usize, buf, op.rows_per_imatrix.max(1)),
            None => (0usize, op.src, 1usize),
        };
        let push = crate::fp8::push(&[
            op.supers,
            op.kind.code() as usize,
            op.src_dtype.code() as usize,
            cols,
            has_imatrix,
            rows_per_imatrix,
            0,
            0,
        ])?;
        let groups = op.supers.div_ceil(K_WORKGROUP_SIZE);
        let groups_x = crate::ops::grid_x(groups);
        self.context.kernels.quantize_iq_k.dispatch(
            self,
            &[op.src.buffer, op.out.buffer, imat_buf.buffer],
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(op.src.clone());
        self.retain(op.out.clone());
        self.retain(imat_buf.clone());
        Ok(())
    }

    /// Records [`QuantizeExtWeight`].
    pub fn quantize_ext_weight(&self, op: &QuantizeExtWeight<'_>) -> Result<()> {
        let src_bytes = op.blocks * op.kind.block_size() * op.src_dtype.elem_bytes();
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
        if op.blocks == 0 {
            return Ok(());
        }
        let push = crate::fp8::push(&[
            op.blocks,
            op.kind.code() as usize,
            op.src_dtype.code() as usize,
            0,
        ])?;
        let groups = op.blocks.div_ceil(K_WORKGROUP_SIZE);
        let groups_x = crate::ops::grid_x(groups);
        self.context.kernels.quantize_q2k_q3k_nvfp4.dispatch(
            self,
            &[op.src.buffer, op.out.buffer],
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(op.src.clone());
        self.retain(op.out.clone());
        Ok(())
    }

    /// Records [`QuantizeKWeight`].
    pub fn quantize_k_weight(&self, op: &QuantizeKWeight<'_>) -> Result<()> {
        let src_bytes = op.supers * 256 * op.src_dtype.elem_bytes();
        let out_bytes = op.supers * op.kind.block_bytes();
        if op.src.len() < src_bytes || op.out.len() < out_bytes {
            return Err(Error::Invalid(format!(
                "{:?} quantize of {} super-blocks needs {src_bytes} src / {out_bytes} out bytes, got {} / {}",
                op.kind,
                op.supers,
                op.src.len(),
                op.out.len()
            )));
        }
        if op.supers == 0 {
            return Ok(());
        }
        let push = crate::fp8::push(&[
            op.supers,
            op.kind.code() as usize,
            op.src_dtype.code() as usize,
            256,
            0,
            1,
            0,
            0,
        ])?;
        let bindings = [op.src.buffer, op.out.buffer, op.src.buffer];
        let groups = op
            .supers
            .div_ceil(if op.kind == SuperBlockQuantKind::Iq4Xs {
                8
            } else {
                K_WORKGROUP_SIZE
            });
        let groups_x = crate::ops::grid_x(groups);
        let kernel = if op.kind == SuperBlockQuantKind::Iq4Xs {
            &self.context.kernels.quantize_iq4_xs
        } else {
            &self.context.kernels.quantize_k_weight
        };
        kernel.dispatch(
            self,
            &bindings,
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(op.src.clone());
        self.retain(op.out.clone());
        Ok(())
    }

    /// Records [`AfqQuantize`].
    pub fn afq_quantize(&self, op: &AfqQuantize<'_>) -> Result<()> {
        let valid_bits = matches!(op.bits, 2 | 3 | 4 | 6 | 8);
        let valid_group = op.group_size > 0 && op.group_size.is_multiple_of(32);
        let src_bytes = op.total_groups * op.group_size * op.src_dtype.elem_bytes();
        let w_q_bytes = (op.total_groups * op.group_size * op.bits) / 8;
        let sb_bytes = op.total_groups * op.src_dtype.elem_bytes();
        if !valid_bits
            || !valid_group
            || op.src.len() < src_bytes
            || op.w_q.len() < w_q_bytes
            || op.scales.len() < sb_bytes
            || op.biases.len() < sb_bytes
        {
            return Err(Error::Invalid(format!(
                "AFQ quantize ({}-bit, group {}, {} groups) needs {src_bytes}/{w_q_bytes}/{sb_bytes} bytes",
                op.bits, op.group_size, op.total_groups
            )));
        }
        if op.total_groups == 0 {
            return Ok(());
        }
        let push = crate::fp8::push(&[
            op.total_groups,
            op.group_size,
            op.bits,
            op.src_dtype.code() as usize,
        ])?;
        let groups = op.total_groups.div_ceil(WORKGROUP_SIZE);
        let groups_x = crate::ops::grid_x(groups);
        self.context.kernels.afq_quantize.dispatch(
            self,
            &[
                op.src.buffer,
                op.w_q.buffer,
                op.scales.buffer,
                op.biases.buffer,
            ],
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.src, op.w_q, op.scales, op.biases] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    /// Records [`HqqBitpack`].
    pub fn hqq_bitpack(&self, op: &HqqBitpack<'_>) -> Result<()> {
        let (step, src_bytes, out_bytes) = match op.bits {
            1 => (
                op.num_input_rows / 8,
                op.num_input_rows * op.input_width,
                (op.num_input_rows / 8) * op.input_width,
            ),
            2 => (
                op.num_input_rows / 4,
                op.num_input_rows * op.input_width,
                (op.num_input_rows / 4) * op.input_width,
            ),
            3 => (
                op.num_input_rows / 10,
                op.num_input_rows * op.input_width * 4,
                (op.num_input_rows / 10) * op.input_width * 4,
            ),
            4 => (
                op.num_input_rows / 2,
                op.num_input_rows * op.input_width,
                (op.num_input_rows / 2) * op.input_width,
            ),
            8 => (
                op.num_input_rows,
                op.num_input_rows * op.input_width,
                op.num_input_rows * op.input_width,
            ),
            _ => {
                return Err(Error::Invalid(format!(
                    "unsupported HQQ bitpack width: {}",
                    op.bits
                )));
            }
        };
        if step == 0 || op.src.len() < src_bytes || op.out.len() < out_bytes {
            return Err(Error::Invalid(format!(
                "HQQ {}-bit bitpack ({}x{}) needs {src_bytes} src / {out_bytes} out bytes",
                op.bits, op.num_input_rows, op.input_width
            )));
        }
        let total_out_words = out_bytes.div_ceil(4);
        let push =
            crate::fp8::push(&[op.bits, op.num_input_rows, op.input_width, total_out_words])?;
        let groups = total_out_words.div_ceil(HQQ_WORKGROUP_SIZE);
        let groups_x = crate::ops::grid_x(groups);
        self.context.kernels.hqq_bitpack.dispatch(
            self,
            &[op.src.buffer, op.out.buffer],
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        self.retain(op.src.clone());
        self.retain(op.out.clone());
        Ok(())
    }

    /// Records [`Mxfp4Quantize`].
    pub fn mxfp4_quantize(&self, op: &Mxfp4Quantize<'_>) -> Result<()> {
        let src_bytes = op.total_blocks * 32 * op.src_dtype.elem_bytes();
        let blocks_bytes = op.total_blocks * 16;
        let scales_bytes = op.total_blocks;
        if op.src.len() < src_bytes
            || op.blocks.len() < blocks_bytes
            || op.scales.len() < scales_bytes
        {
            return Err(Error::Invalid(format!(
                "MXFP4 quantize of {} blocks needs {src_bytes}/{blocks_bytes}/{scales_bytes} bytes",
                op.total_blocks
            )));
        }
        if op.total_blocks == 0 {
            return Ok(());
        }
        let threads = op.total_blocks.div_ceil(4);
        let push = crate::fp8::push(&[op.total_blocks, op.src_dtype.code() as usize, 0, 0])?;
        let groups = threads.div_ceil(WORKGROUP_SIZE);
        let groups_x = crate::ops::grid_x(groups);
        self.context.kernels.mxfp4_quantize.dispatch(
            self,
            &[op.src.buffer, op.blocks.buffer, op.scales.buffer],
            &push,
            [groups_x as u32, groups.div_ceil(groups_x) as u32, 1],
        );
        for buffer in [op.src, op.blocks, op.scales] {
            self.retain(buffer.clone());
        }
        Ok(())
    }

    /// Records [`Iq4KsQuantize`].
    pub fn quantize_iq4_ks(&self, op: &Iq4KsQuantize<'_>) -> Result<()> {
        let src_bytes = op.rows * op.cols * op.src_dtype.elem_bytes();
        let row_bytes = 4 + (op.cols / 256) * 136;
        let out_bytes = op.rows * row_bytes;
        if op.cols == 0
            || !op.cols.is_multiple_of(256)
            || op.src.len() < src_bytes
            || op.out.len() < out_bytes
        {
            return Err(Error::Invalid(format!(
                "IQ4_KS quantize ({}x{}) needs {src_bytes} src / {out_bytes} out bytes",
                op.rows, op.cols
            )));
        }
        if op.rows == 0 {
            return Ok(());
        }
        let (has_imatrix, imat_buf, rows_per_imatrix) = match op.imatrix {
            Some(buf) => (1usize, buf, op.rows_per_imatrix.max(1)),
            None => (0usize, op.src, 1usize),
        };
        let push = crate::fp8::push(&[
            op.rows,
            op.cols,
            op.src_dtype.code() as usize,
            has_imatrix,
            rows_per_imatrix,
            0,
            0,
            0,
        ])?;
        let groups_x = crate::ops::grid_x(op.rows);
        self.context.kernels.quantize_iq4_ks.dispatch(
            self,
            &[op.src.buffer, op.out.buffer, imat_buf.buffer],
            &push,
            [groups_x as u32, op.rows.div_ceil(groups_x) as u32, 1],
        );
        self.retain(op.src.clone());
        self.retain(op.out.clone());
        self.retain(imat_buf.clone());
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

    fn dequantize_super(kind: SuperBlockQuantKind, bytes: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity((bytes.len() / kind.block_bytes()) * 256);
        for blk in bytes.chunks(kind.block_bytes()) {
            match kind {
                SuperBlockQuantKind::Q4K => {
                    let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                    let sc = &blk[4..16];
                    let qs = &blk[16..144];
                    for j in 0..8 {
                        let (s, m) = if j < 4 {
                            (sc[j] & 63, sc[j + 4] & 63)
                        } else {
                            (
                                (sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4),
                                (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
                            )
                        };
                        let sd = d * f32::from(s);
                        let sm = dmin * f32::from(m);
                        let qbase = (j / 2) * 32;
                        let shift = if j % 2 == 0 { 0 } else { 4 };
                        for i in 0..32 {
                            let q = (qs[qbase + i] >> shift) & 0xf;
                            out.push(sd * f32::from(q) - sm);
                        }
                    }
                }
                SuperBlockQuantKind::Q5K => {
                    let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dmin = half::f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                    let sc = &blk[4..16];
                    let qh = &blk[16..48];
                    let ql = &blk[48..176];
                    for j in 0..8 {
                        let (s, m) = if j < 4 {
                            (sc[j] & 63, sc[j + 4] & 63)
                        } else {
                            (
                                (sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4),
                                (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
                            )
                        };
                        let sd = d * f32::from(s);
                        let sm = dmin * f32::from(m);
                        let qbase = (j / 2) * 32;
                        let shift = if j % 2 == 0 { 0 } else { 4 };
                        let mask = 1u8 << j;
                        for i in 0..32 {
                            let lo = (ql[qbase + i] >> shift) & 0xf;
                            let hi = if qh[i] & mask != 0 { 16 } else { 0 };
                            out.push(sd * f32::from(lo + hi) - sm);
                        }
                    }
                }
                SuperBlockQuantKind::Q6K => {
                    let ql = &blk[0..128];
                    let qh = &blk[128..192];
                    let sc = &blk[192..208];
                    let d = half::f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                    for h in 0..2 {
                        let mut vals = [0f32; 128];
                        for l in 0..32 {
                            let ql0 = ql[64 * h + l];
                            let ql1 = ql[64 * h + l + 32];
                            let qhb = qh[32 * h + l];
                            let is = h * 8 + l / 16;
                            let q1 = i32::from((ql0 & 0xf) | ((qhb & 3) << 4)) - 32;
                            let q2 = i32::from((ql1 & 0xf) | (((qhb >> 2) & 3) << 4)) - 32;
                            let q3 = i32::from((ql0 >> 4) | (((qhb >> 4) & 3) << 4)) - 32;
                            let q4 = i32::from((ql1 >> 4) | (((qhb >> 6) & 3) << 4)) - 32;
                            vals[l] = d * f32::from(sc[is] as i8) * q1 as f32;
                            vals[l + 32] = d * f32::from(sc[is + 2] as i8) * q2 as f32;
                            vals[l + 64] = d * f32::from(sc[is + 4] as i8) * q3 as f32;
                            vals[l + 96] = d * f32::from(sc[is + 6] as i8) * q4 as f32;
                        }
                        out.extend_from_slice(&vals);
                    }
                }
                SuperBlockQuantKind::Iq4Xs => {
                    const TBL: [i8; 16] = [
                        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                    ];
                    let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                    let scales_l = &blk[4..8];
                    let qs = &blk[8..136];
                    for ib in 0..8 {
                        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
                            | ((((scales_h >> (2 * ib)) & 3) as u8) << 4);
                        let dl = d * (i32::from(ls) - 32) as f32;
                        let qb = &qs[ib * 16..(ib + 1) * 16];
                        let mut vals = [0f32; 32];
                        for j in 0..16 {
                            vals[j] = dl * f32::from(TBL[usize::from(qb[j] & 0xf)]);
                            vals[j + 16] = dl * f32::from(TBL[usize::from(qb[j] >> 4)]);
                        }
                        out.extend_from_slice(&vals);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn vulkan_k_weight_quantizers_roundtrip() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        let supers = 4usize;
        let mut raw: Vec<f32> = (0..supers * 256)
            .map(|i| ((i as f32 * 0.19).sin()) * 0.5)
            .collect();
        // Zero super-block and negative-dominant super-block.
        raw[256..512].fill(0.0);
        for (j, v) in raw[512..768].iter_mut().enumerate() {
            *v = -((j as f32 + 1.0) * 0.005);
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
            for (kind, max_rmse) in [
                (SuperBlockQuantKind::Q4K, 0.04f32),
                (SuperBlockQuantKind::Q5K, 0.02),
                (SuperBlockQuantKind::Q6K, 0.015),
                (SuperBlockQuantKind::Iq4Xs, 0.04),
            ] {
                let out_len = supers * kind.block_bytes();
                let out = Arc::new(Buffer::new(context.device(), out_len)?);
                let op = QuantizeKWeight {
                    kind,
                    src_dtype,
                    src: &src,
                    out: &out,
                    supers,
                };
                context.submit(|r| r.quantize_k_weight(&op))?;
                let got = out.read()?;
                let recon = dequantize_super(kind, &got);
                assert_eq!(recon.len(), decoded.len());
                let zero_max = recon[256..512].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                assert!(
                    zero_max <= 1e-6,
                    "{kind:?}/{src_dtype:?} zero blk {zero_max}"
                );
                let mse = recon
                    .iter()
                    .zip(&decoded)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    / decoded.len() as f32;
                let rmse = mse.sqrt();
                assert!(
                    rmse < max_rmse,
                    "{kind:?}/{src_dtype:?} rmse {rmse} >= {max_rmse}"
                );
            }
        }
        Ok(())
    }

    fn afq_unpack(bits: usize, group_size: usize, w_q: &[u8], s: &[f32], b: &[f32]) -> Vec<f32> {
        let total_groups = s.len();
        let mut out = Vec::with_capacity(total_groups * group_size);
        let mask = (1u32 << bits) - 1;
        for g in 0..total_groups {
            for i in 0..group_size {
                let idx = g * group_size + i;
                let bit_pos = idx * bits;
                let word_idx = bit_pos / 32;
                let bit_off = bit_pos % 32;
                let w0 =
                    u32::from_le_bytes(w_q[word_idx * 4..word_idx * 4 + 4].try_into().unwrap());
                let q = if bit_off + bits <= 32 {
                    (w0 >> bit_off) & mask
                } else {
                    let w1 = u32::from_le_bytes(
                        w_q[(word_idx + 1) * 4..(word_idx + 1) * 4 + 4]
                            .try_into()
                            .unwrap(),
                    );
                    ((w0 >> bit_off) | (w1 << (32 - bit_off))) & mask
                };
                out.push(q as f32 * s[g] + b[g]);
            }
        }
        out
    }

    #[test]
    fn vulkan_afq_quantize_roundtrips() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        let total_values = 256usize;
        let mut raw: Vec<f32> = (0..total_values)
            .map(|i| ((i as f32 * 0.27).sin()) * 0.8)
            .collect();
        // Zero group at [64..128].
        raw[64..128].fill(0.0);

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
            let elem = src_dtype.elem_bytes();
            for group_size in [32usize, 64] {
                let total_groups = total_values / group_size;
                for (bits, max_err) in [(2, 0.30f32), (3, 0.14), (4, 0.08), (6, 0.02), (8, 0.015)] {
                    let w_q = Arc::new(Buffer::new(context.device(), (total_values * bits) / 8)?);
                    let scales = Arc::new(Buffer::new(context.device(), total_groups * elem)?);
                    let biases = Arc::new(Buffer::new(context.device(), total_groups * elem)?);
                    let op = AfqQuantize {
                        src_dtype,
                        bits,
                        group_size,
                        total_groups,
                        src: &src,
                        w_q: &w_q,
                        scales: &scales,
                        biases: &biases,
                    };
                    context.submit(|r| r.afq_quantize(&op))?;
                    let sb_decode = |bytes: &[u8]| -> Vec<f32> {
                        match src_dtype {
                            QuantizeSrcDType::F32 => bytes
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|&c| f32::from_le_bytes(c))
                                .collect(),
                            QuantizeSrcDType::F16 => bytes
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|&c| half::f16::from_le_bytes(c).to_f32())
                                .collect(),
                            QuantizeSrcDType::Bf16 => bytes
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|&c| half::bf16::from_le_bytes(c).to_f32())
                                .collect(),
                        }
                    };
                    let s = sb_decode(&scales.read()?);
                    let b = sb_decode(&biases.read()?);
                    let recon = afq_unpack(bits, group_size, &w_q.read()?, &s, &b);
                    let zero_max = recon[64..128].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    assert!(
                        zero_max <= 1e-6,
                        "afq{bits}/g{group_size}/{src_dtype:?} zero"
                    );
                    let err = recon
                        .iter()
                        .zip(&decoded)
                        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(
                        err <= max_err,
                        "afq{bits}/g{group_size}/{src_dtype:?} max_err {err} > {max_err}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn vulkan_hqq_bitpack_matches_reference() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        let width = 8usize;
        for bits in [1usize, 2, 3, 4, 8] {
            let rows = if bits == 3 { 20 } else { 16 };
            let (src_bytes, want): (Vec<u8>, Vec<u8>) = if bits == 3 {
                let vals: Vec<u32> = (0..rows * width)
                    .map(|i| (i * 5 + 3) as u32 & 0x7)
                    .collect();
                let step = rows / 10;
                let mut out = vec![0u8; step * width * 4];
                for r in 0..step {
                    for c in 0..width {
                        let mut packed = 0u32;
                        for i in 0..10 {
                            packed |= (vals[(r + i * step) * width + c] & 0x7) << (27 - i * 3);
                        }
                        let off = (r * width + c) * 4;
                        out[off..off + 4].copy_from_slice(&packed.to_le_bytes());
                    }
                }
                (vals.iter().flat_map(|v| v.to_le_bytes()).collect(), out)
            } else {
                let mask = ((1u32 << bits) - 1) as u8;
                let vals: Vec<u8> = (0..rows * width)
                    .map(|i| ((i * 7 + 3) as u8) & mask)
                    .collect();
                let per_byte = 8 / bits;
                let step = rows / per_byte;
                let mut out = vec![0u8; step * width];
                for r in 0..step {
                    for c in 0..width {
                        let mut packed = 0u8;
                        for i in 0..per_byte {
                            let shift = 8 - (i + 1) * bits;
                            packed |= (vals[(r + i * step) * width + c] & mask) << shift;
                        }
                        out[r * width + c] = packed;
                    }
                }
                (vals, out)
            };
            let src = Arc::new(Buffer::with_bytes(context.device(), &src_bytes)?);
            let out_len = want.len().next_multiple_of(4);
            let out = Arc::new(Buffer::new(context.device(), out_len)?);
            let op = HqqBitpack {
                bits,
                num_input_rows: rows,
                input_width: width,
                src: &src,
                out: &out,
            };
            context.submit(|r| r.hqq_bitpack(&op))?;
            let got = out.read()?;
            assert_eq!(&got[..want.len()], want.as_slice(), "hqq {bits}-bit");
        }
        Ok(())
    }

    #[test]
    fn vulkan_mxfp4_quantize_matches_reference() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        // 7 blocks exercises the partial last 4-block word.
        let total_blocks = 7usize;
        let mut raw: Vec<f32> = (0..total_blocks * 32)
            .map(|i| ((i as f32 * 0.41).sin()) * 3.0)
            .collect();
        raw[32..64].fill(0.0);

        let quant_fp4 = |val: f32| -> u8 {
            let sign = if val < 0.0 { 8u8 } else { 0u8 };
            let av = val.abs();
            let n = if av < 0.25 {
                0
            } else if av < 0.75 {
                1
            } else if av < 1.25 {
                2
            } else if av < 1.75 {
                3
            } else if av < 2.5 {
                4
            } else if av < 3.5 {
                5
            } else if av < 5.0 {
                6
            } else {
                7
            };
            n | sign
        };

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
            let mut want_blocks = vec![0u8; total_blocks * 16];
            let mut want_scales = vec![0u8; total_blocks];
            for (b, blk) in decoded.as_chunks::<32>().0.iter().enumerate() {
                let max_abs = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = if max_abs == 0.0 {
                    127u8
                } else {
                    ((max_abs / 6.0).log2().floor() as i32 + 127).clamp(0, 254) as u8
                };
                want_scales[b] = scale;
                let inv = 1.0 / 2.0f32.powi(i32::from(scale) - 127);
                for j in 0..16 {
                    let lo = quant_fp4(blk[2 * j] * inv);
                    let hi = quant_fp4(blk[2 * j + 1] * inv);
                    want_blocks[b * 16 + j] = lo | (hi << 4);
                }
            }
            let src = Arc::new(Buffer::with_bytes(context.device(), &src_bytes)?);
            let blocks = Arc::new(Buffer::new(context.device(), total_blocks * 16)?);
            let scales = Arc::new(Buffer::new(
                context.device(),
                total_blocks.next_multiple_of(4),
            )?);
            let op = Mxfp4Quantize {
                src_dtype,
                total_blocks,
                src: &src,
                blocks: &blocks,
                scales: &scales,
            };
            context.submit(|r| r.mxfp4_quantize(&op))?;
            assert_eq!(blocks.read()?, want_blocks, "mxfp4 blocks/{src_dtype:?}");
            assert_eq!(
                &scales.read()?[..total_blocks],
                want_scales.as_slice(),
                "mxfp4 scales/{src_dtype:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn vulkan_iq4_ks_quantize_roundtrip() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        const BASE: [i8; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        const SHIFT: [i8; 16] = [
            -123, -100, -79, -61, -45, -31, -18, -6, 5, 17, 29, 42, 57, 73, 93, 117,
        ];
        let (rows, cols) = (3usize, 256usize);
        let mut raw: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.23).sin()) * 0.5)
            .collect();
        // Zero row.
        raw[cols..2 * cols].fill(0.0);

        let row_bytes = 4 + (cols / 256) * 136;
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
            let out = Arc::new(Buffer::new(context.device(), rows * row_bytes)?);
            let op = Iq4KsQuantize {
                src_dtype,
                rows,
                cols,
                src: &src,
                out: &out,
                imatrix: None,
                rows_per_imatrix: 1,
            };
            context.submit(|r| r.quantize_iq4_ks(&op))?;
            let got = out.read()?;
            let mut recon = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                let row = &got[r * row_bytes..(r + 1) * row_bytes];
                let d = f32::from_le_bytes(row[0..4].try_into().unwrap());
                for sb in 0..(cols / 256) {
                    let blk = &row[4 + sb * 136..4 + (sb + 1) * 136];
                    for ib in 0..8 {
                        let sc = blk[ib];
                        let tbl = if sc & 1 != 0 { &SHIFT } else { &BASE };
                        let l = i32::from(sc & 0xfe) - 127;
                        let dl = d * l as f32;
                        let qs = &blk[8 + ib * 16..8 + (ib + 1) * 16];
                        let mut vals = [0f32; 32];
                        for j in 0..16 {
                            vals[j] = dl * f32::from(tbl[usize::from(qs[j] & 0xf)]);
                            vals[j + 16] = dl * f32::from(tbl[usize::from(qs[j] >> 4)]);
                        }
                        recon.extend_from_slice(&vals);
                    }
                }
            }
            let zero_max = recon[cols..2 * cols]
                .iter()
                .fold(0.0f32, |m, &v| m.max(v.abs()));
            assert_eq!(zero_max, 0.0, "iq4_ks zero row/{src_dtype:?}");
            let mse = recon
                .iter()
                .zip(&decoded)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / decoded.len() as f32;
            let rmse = mse.sqrt();
            assert!(rmse < 0.04, "iq4_ks/{src_dtype:?} rmse {rmse} >= 0.04");
        }
        Ok(())
    }

    fn ref_nvfp4(values: &[f32]) -> Vec<u8> {
        const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
        fn f32_to_ue4m3(mut x: f32) -> u8 {
            if x <= 0.0 || x.is_nan() {
                return 0;
            }
            if x > 448.0 {
                x = 448.0;
            }
            let bits = x.to_bits();
            let fp32_exp = ((bits >> 23) & 0xff) as i32 - 127;
            let fp32_man = ((bits >> 20) & 0x7) as i32;
            let mut ue4m3_exp = fp32_exp + 7;
            if ue4m3_exp <= 0 {
                return (x * 512.0 + 0.5).clamp(0.0, 7.0) as u8;
            }
            if ue4m3_exp >= 15 {
                return 0x7e;
            }
            let round_bit = ((bits >> 19) & 1) as i32;
            let mut ue4m3_man = fp32_man + round_bit;
            if ue4m3_man > 7 {
                ue4m3_man = 0;
                ue4m3_exp += 1;
                if ue4m3_exp >= 15 {
                    return 0x7e;
                }
            }
            ((ue4m3_exp << 3) | ue4m3_man) as u8
        }
        fn ue4m3_to_f32_half(x: u8) -> f32 {
            let code = x & 0x7f;
            if code == 0 || code == 0x7f {
                return 0.0;
            }
            let exp = ((code >> 3) & 0xf) as i32;
            let man = f32::from(code & 0x7);
            let v = if exp == 0 {
                man * 2f32.powi(-9)
            } else {
                (1.0 + man * 0.125) * 2f32.powi(exp - 7)
            };
            v * 0.5
        }
        fn best_index(x: f32, d: f32) -> u8 {
            let mut best = 0u8;
            let mut best_err = (f32::from(KVALUES_FP4[0]) * d - x).abs();
            for (i, &v) in KVALUES_FP4.iter().enumerate().skip(1) {
                let err = (f32::from(v) * d - x).abs();
                if err < best_err {
                    best_err = err;
                    best = i as u8;
                }
            }
            best
        }
        let mut out = Vec::with_capacity((values.len() / 64) * 36);
        for blk in values.as_chunks::<64>().0 {
            let mut scales = [0u8; 4];
            let mut qs = [0u8; 32];
            for s in 0..4 {
                let xb = &blk[s * 16..(s + 1) * 16];
                let amax = xb.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let sc = f32_to_ue4m3(amax / 6.0);
                scales[s] = sc;
                let d = ue4m3_to_f32_half(sc);
                for j in 0..8 {
                    qs[s * 8 + j] = best_index(xb[j], d) | (best_index(xb[j + 8], d) << 4);
                }
            }
            out.extend_from_slice(&scales);
            out.extend_from_slice(&qs);
        }
        out
    }

    #[test]
    fn vulkan_ext_weight_quantize_matches_reference() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        let n = 4096usize;
        let mut raw: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.17).sin()) * 1.5).collect();
        raw[0..256].fill(0.0);
        for kind in [
            ExtWeightQuantKind::Q2K,
            ExtWeightQuantKind::Q3K,
            ExtWeightQuantKind::Nvfp4,
        ] {
            let blocks = n / kind.block_size();
            let out_bytes = blocks * kind.block_bytes();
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
                        let h: Vec<half::f16> =
                            raw.iter().map(|&v| half::f16::from_f32(v)).collect();
                        (
                            h.iter().flat_map(|v| v.to_le_bytes()).collect(),
                            h.iter().map(|v| v.to_f32()).collect(),
                        )
                    }
                    QuantizeSrcDType::Bf16 => {
                        let h: Vec<half::bf16> =
                            raw.iter().map(|&v| half::bf16::from_f32(v)).collect();
                        (
                            h.iter().flat_map(|v| v.to_le_bytes()).collect(),
                            h.iter().map(|v| v.to_f32()).collect(),
                        )
                    }
                };
                let src = Arc::new(Buffer::with_bytes(context.device(), &src_bytes)?);
                let out = Arc::new(Buffer::new(
                    context.device(),
                    out_bytes.next_multiple_of(4),
                )?);
                let op = QuantizeExtWeight {
                    kind,
                    src_dtype,
                    src: &src,
                    out: &out,
                    blocks,
                };
                context.submit(|r| r.quantize_ext_weight(&op))?;
                let got = out.read()?;
                assert_eq!(got.len(), out_bytes.next_multiple_of(4));
                assert!(
                    got[kind.block_bytes()..out_bytes].iter().any(|&b| b != 0),
                    "{kind:?}/{src_dtype:?} produced all zeros"
                );
                if kind == ExtWeightQuantKind::Nvfp4 {
                    let want = ref_nvfp4(&decoded);
                    assert_eq!(
                        &got[..out_bytes],
                        want.as_slice(),
                        "NVFP4 byte mismatch/{src_dtype:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn vulkan_iq_k_quantize_smoke() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        let n = 1024usize;
        let mut raw: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.17).sin()) * 0.8).collect();
        raw[0..256].fill(0.0);
        for kind in [
            IqKQuantKind::Iq2K,
            IqKQuantKind::Iq3K,
            IqKQuantKind::Iq4K,
            IqKQuantKind::Iq5K,
            IqKQuantKind::Iq6K,
        ] {
            let supers = n / 256;
            let out_bytes = supers * kind.block_bytes();
            for src_dtype in [
                QuantizeSrcDType::F32,
                QuantizeSrcDType::F16,
                QuantizeSrcDType::Bf16,
            ] {
                let src_bytes: Vec<u8> = match src_dtype {
                    QuantizeSrcDType::F32 => raw.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    QuantizeSrcDType::F16 => raw
                        .iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                        .collect(),
                    QuantizeSrcDType::Bf16 => raw
                        .iter()
                        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                        .collect(),
                };
                let src = Arc::new(Buffer::with_bytes(context.device(), &src_bytes)?);
                let out = Arc::new(Buffer::new(
                    context.device(),
                    out_bytes.next_multiple_of(4),
                )?);
                let op = QuantizeIqK {
                    kind,
                    src_dtype,
                    src: &src,
                    out: &out,
                    supers,
                    cols: 256,
                    imatrix: None,
                    rows_per_imatrix: 1,
                };
                context.submit(|r| r.quantize_iq_k(&op))?;
                let got = out.read()?;
                if kind == IqKQuantKind::Iq4K {
                    assert_eq!(
                        &got[0..2],
                        &[0x00, 0x80],
                        "Iq4K/{src_dtype:?} zero super-block scale should be -0.0"
                    );
                } else {
                    assert!(
                        got[..kind.block_bytes()].iter().all(|&b| b == 0),
                        "{kind:?}/{src_dtype:?} zero super-block produced non-zero bytes"
                    );
                }
                assert!(
                    got[kind.block_bytes()..out_bytes].iter().any(|&b| b != 0),
                    "{kind:?}/{src_dtype:?} produced all zeros"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn vulkan_iq_ks_kl_quantize_smoke() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        let (rows, cols) = (3usize, 256usize);
        let mut raw: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.21).sin()) * 0.7)
            .collect();
        raw[cols..2 * cols].fill(0.0);
        for kind in [
            IqKsKlQuantKind::Iq2Ks,
            IqKsKlQuantKind::Iq2Kl,
            IqKsKlQuantKind::Iq5Ks,
        ] {
            let row_bytes = kind.row_bytes(cols);
            let out_bytes = rows * row_bytes;
            for src_dtype in [
                QuantizeSrcDType::F32,
                QuantizeSrcDType::F16,
                QuantizeSrcDType::Bf16,
            ] {
                let src_bytes: Vec<u8> = match src_dtype {
                    QuantizeSrcDType::F32 => raw.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    QuantizeSrcDType::F16 => raw
                        .iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                        .collect(),
                    QuantizeSrcDType::Bf16 => raw
                        .iter()
                        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                        .collect(),
                };
                let src = Arc::new(Buffer::with_bytes(context.device(), &src_bytes)?);
                let out = Arc::new(Buffer::new(
                    context.device(),
                    out_bytes.next_multiple_of(4),
                )?);
                let op = QuantizeIqKsKl {
                    kind,
                    src_dtype,
                    rows,
                    cols,
                    src: &src,
                    out: &out,
                    imatrix: None,
                    rows_per_imatrix: 1,
                };
                context.submit(|r| r.quantize_iq_ks_kl(&op))?;
                let got = out.read()?;
                assert!(
                    got[row_bytes..2 * row_bytes].iter().all(|&b| b == 0),
                    "{kind:?}/{src_dtype:?} zero row produced non-zero bytes"
                );
                assert!(
                    got[..row_bytes].iter().any(|&b| b != 0),
                    "{kind:?}/{src_dtype:?} produced all zeros"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn vulkan_tq_quantizers_match_reference() -> Result<()> {
        let Ok(context) = Context::new() else {
            return Ok(());
        };
        let to_trit =
            |v: f32, inv_d: f32| -> u16 { ((v * inv_d).round().clamp(-1.0, 1.0) + 1.0) as u16 };
        let ref_tq = |kind: TqQuantKind, values: &[f32]| -> Vec<u8> {
            let mut out = Vec::new();
            for blk in values.chunks_exact(kind.block_values()) {
                let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let d = half::f16::from_f32(amax);
                let df = d.to_f32();
                let inv_d = if df > 0.0 { 1.0 / df } else { 0.0 };
                match kind {
                    TqQuantKind::Tq1_0 => {
                        let mut qs = [0u8; 48];
                        let mut off = 0usize;
                        for m in 0..32 {
                            let mut q = 0u16;
                            for n in 0..5 {
                                q = q * 3 + to_trit(blk[off + m + n * 32], inv_d);
                            }
                            qs[m] = (q * 256).div_ceil(243) as u8;
                        }
                        off += 160;
                        for m in 0..16 {
                            let mut q = 0u16;
                            for n in 0..5 {
                                q = q * 3 + to_trit(blk[off + m + n * 16], inv_d);
                            }
                            qs[32 + m] = (q * 256).div_ceil(243) as u8;
                        }
                        off += 80;
                        let mut qh = [0u8; 4];
                        for (j, slot) in qh.iter_mut().enumerate() {
                            let mut q = 0u16;
                            for n in 0..4 {
                                q = q * 3 + to_trit(blk[off + j + n * 4], inv_d);
                            }
                            *slot = (q * 256).div_ceil(81) as u8;
                        }
                        out.extend_from_slice(&qs);
                        out.extend_from_slice(&qh);
                        out.extend_from_slice(&d.to_le_bytes());
                    }
                    TqQuantKind::Tq2_0 => {
                        let mut qs = [0u8; 64];
                        for j in (0..64).step_by(32) {
                            let base = j * 4;
                            for m in 0..32 {
                                let mut b = 0u8;
                                for l in 0..4 {
                                    b |= (to_trit(blk[base + l * 32 + m], inv_d) as u8) << (l * 2);
                                }
                                qs[j + m] = b;
                            }
                        }
                        out.extend_from_slice(&qs);
                        out.extend_from_slice(&d.to_le_bytes());
                    }
                    TqQuantKind::Q1_0 => {
                        let mean = blk.iter().fold(0.0f32, |s, v| s + v.abs()) / 128.0;
                        out.extend_from_slice(&half::f16::from_f32(mean).to_le_bytes());
                        for eight in blk.as_chunks::<8>().0 {
                            let bits = eight.iter().enumerate();
                            out.push(bits.fold(0, |b, (i, &v)| b | (u8::from(v >= 0.0) << i)));
                        }
                    }
                    TqQuantKind::Q2_0 => {
                        let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
                        out.extend_from_slice(&d.to_le_bytes());
                        for four in blk.as_chunks::<4>().0 {
                            let codes = four.iter().enumerate();
                            out.push(
                                codes
                                    .fold(0, |b, (i, &v)| b | ((to_trit(v, inv) as u8) << (2 * i))),
                            );
                        }
                    }
                }
            }
            out
        };

        let mut raw: Vec<f32> = (0..2048).map(|i| ((i as f32 * 0.19).sin()) * 2.0).collect();
        raw[256..512].fill(0.0);
        // signs of zeros and of a subnormal, and a value half way between two codes
        raw[512..516].copy_from_slice(&[-0.0, -1e-40, 2.0, -1.0]);
        // a maximum its f16 rounds up from, and a value past half of the one but not of the other
        raw[576..578].copy_from_slice(&[2.0015, 2.0015 * 0.50005]);
        for kind in [
            TqQuantKind::Tq1_0,
            TqQuantKind::Tq2_0,
            TqQuantKind::Q1_0,
            TqQuantKind::Q2_0,
        ] {
            let blocks = raw.len() / kind.block_values();
            let out_bytes = blocks * kind.block_bytes();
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
                        let h: Vec<half::f16> =
                            raw.iter().map(|&v| half::f16::from_f32(v)).collect();
                        (
                            h.iter().flat_map(|v| v.to_le_bytes()).collect(),
                            h.iter().map(|v| v.to_f32()).collect(),
                        )
                    }
                    QuantizeSrcDType::Bf16 => {
                        let h: Vec<half::bf16> =
                            raw.iter().map(|&v| half::bf16::from_f32(v)).collect();
                        (
                            h.iter().flat_map(|v| v.to_le_bytes()).collect(),
                            h.iter().map(|v| v.to_f32()).collect(),
                        )
                    }
                };
                let src = Arc::new(Buffer::with_bytes(context.device(), &src_bytes)?);
                let out = Arc::new(Buffer::new(
                    context.device(),
                    out_bytes.next_multiple_of(4),
                )?);
                let op = QuantizeTq {
                    kind,
                    src_dtype,
                    src: &src,
                    out: &out,
                    blocks,
                };
                context.submit(|r| r.quantize_tq(&op))?;
                let got = out.read()?;
                let want = ref_tq(kind, &decoded);
                assert_eq!(
                    &got[..out_bytes],
                    want.as_slice(),
                    "{kind:?}/{src_dtype:?} byte mismatch"
                );
            }
        }
        Ok(())
    }
}
