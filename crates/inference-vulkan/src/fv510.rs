//! FV510 trellis quantization and Neutrino-2 packed NF / tiered LM head compute ops on Vulkan.

use std::sync::Arc;

use crate::kit::Buffer;
use crate::{Error, Recorder, Result};

pub(crate) const FV510_ROTATE_BINDINGS: usize = 4;
pub(crate) const FV510_ROTATE_PUSH_BYTES: u32 = 8 * 4;
pub(crate) const FV510_TB_GEMV_BINDINGS: usize = 5;
pub(crate) const FV510_TB_GEMV_PUSH_BYTES: u32 = 9 * 4;
pub(crate) const FV510_TB_GATHER_GEMV_BINDINGS: usize = 9;
pub(crate) const FV510_TB_GATHER_GEMV_PUSH_BYTES: u32 = 14 * 4;
pub(crate) const FV510_TB_DEQUANT_BINDINGS: usize = 4;
pub(crate) const FV510_TB_DEQUANT_PUSH_BYTES: u32 = 7 * 4;
pub(crate) const NEUTRINO_NF_GEMV_BINDINGS: usize = 4;
pub(crate) const NEUTRINO_NF_GEMV_PUSH_BYTES: u32 = 11 * 4;
pub(crate) const NEUTRINO_NF_DEQUANT_BINDINGS: usize = 3;
pub(crate) const NEUTRINO_NF_DEQUANT_PUSH_BYTES: u32 = 9 * 4;
pub(crate) const NEUTRINO_HEAD_GATHER_BINDINGS: usize = 6;
pub(crate) const NEUTRINO_HEAD_GATHER_PUSH_BYTES: u32 = 12 * 4;

/// Maximum `in_padded = had_size * q_size` supported by `fv510_rotate.comp`'s shared memory.
pub const FV510_ROTATE_MAX_PADDED: usize = 8192;

/// Input rotation for FV510 / Neutrino-2 (`[num_rows, in_features]` -> `[num_rows, had_size * q_size]`).
pub struct Fv510Rotate<'a> {
    pub src: &'a Arc<Buffer>,
    pub src_offset: usize,
    pub signs: &'a Arc<Buffer>,
    pub signs_offset: usize,
    pub q_mat: &'a Arc<Buffer>,
    pub q_offset: usize,
    pub dst: &'a Arc<Buffer>,
    pub dst_offset: usize,
    pub num_rows: usize,
    pub in_features: usize,
    pub had_size: usize,
    pub q_size: usize,
}

/// FV510 TB trellis GEMV (`[num_rows, in_padded]` x `[rows, tiles]` -> `[num_rows, rows]` in F32).
pub struct Fv510TbGemv<'a> {
    pub x_rot: &'a Arc<Buffer>,
    pub x_offset: usize,
    pub tiles: &'a Arc<Buffer>,
    pub tiles_byte_offset: usize,
    pub alphas: &'a Arc<Buffer>,
    pub alphas_offset: usize,
    pub lut: &'a Arc<Buffer>,
    pub lut_word_offset: usize,
    pub out: &'a Arc<Buffer>,
    pub out_offset: usize,
    pub num_rows: usize,
    pub rows: usize,
    pub in_padded: usize,
    pub rate: usize,
}

/// FV510 TB 3D MoE gather GEMV (`[num_x, in_padded]` + `indices[total_pairs]` -> `[total_pairs, out_features]`).
pub struct Fv510TbGatherGemv<'a> {
    pub x_rot: &'a Arc<Buffer>,
    pub x_offset: usize,
    pub indices: &'a Arc<Buffer>,
    pub indices_offset: usize,
    pub tiles: &'a Arc<Buffer>,
    pub tiles_byte_offset: usize,
    pub rates: &'a Arc<Buffer>,
    pub rates_byte_offset: usize,
    pub expert_offsets: &'a Arc<Buffer>,
    pub offsets_offset: usize,
    pub alphas: &'a Arc<Buffer>,
    pub alphas_offset: usize,
    pub lut: &'a Arc<Buffer>,
    pub lut_word_offset: usize,
    pub bias: Option<(&'a Arc<Buffer>, usize)>,
    pub out: &'a Arc<Buffer>,
    pub out_offset: usize,
    pub total_pairs: usize,
    pub out_features: usize,
    pub in_padded: usize,
    pub topk: usize,
    pub x_has_topk: bool,
}

/// FV510 TB -> F32 weight dequantization (`[rows, in_padded]`).
pub struct Fv510TbDequant<'a> {
    pub tiles: &'a Arc<Buffer>,
    pub tiles_byte_offset: usize,
    pub alphas: &'a Arc<Buffer>,
    pub alphas_offset: usize,
    pub lut: &'a Arc<Buffer>,
    pub lut_word_offset: usize,
    pub out: &'a Arc<Buffer>,
    pub out_offset: usize,
    pub rows: usize,
    pub in_padded: usize,
    pub rate: usize,
}

/// Coalesced split-group Neutrino-2 3/4/5-bit NF GEMV (`[num_rows, cols]` -> `[num_rows, rows]`).
pub struct NeutrinoNfGemv<'a> {
    pub x_rot: &'a Arc<Buffer>,
    pub x_offset: usize,
    pub nf_data: &'a Arc<Buffer>,
    pub data_offset: usize,
    pub nf_table: &'a Arc<Buffer>,
    pub table_offset: usize,
    pub out: &'a Arc<Buffer>,
    pub out_offset: usize,
    pub num_rows: usize,
    pub rows: usize,
    pub cols: usize,
    pub groups: usize,
    pub stride: usize,
    pub group_size: usize,
    pub bits: usize,
}

/// Coalesced Neutrino-2 3/4/5-bit NF -> F32 weight dequantization (`[rows, cols]`).
pub struct NeutrinoNfDequant<'a> {
    pub nf_data: &'a Arc<Buffer>,
    pub data_offset: usize,
    pub nf_table: &'a Arc<Buffer>,
    pub table_offset: usize,
    pub out: &'a Arc<Buffer>,
    pub out_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub groups: usize,
    pub stride: usize,
    pub group_size: usize,
    pub bits: usize,
}

/// Neutrino-2 tiered LM head gather (`[y4 | y3 | y_tail | y_rest]` -> `[num_rows, vocab]`).
pub struct NeutrinoHeadGather<'a> {
    pub y4: &'a Arc<Buffer>,
    pub y4_offset: usize,
    pub y3: &'a Arc<Buffer>,
    pub y3_offset: usize,
    pub y_tail: &'a Arc<Buffer>,
    pub y_tail_offset: usize,
    pub y_rest: &'a Arc<Buffer>,
    pub y_rest_offset: usize,
    pub nf_pos: &'a Arc<Buffer>,
    pub pos_offset: usize,
    pub out: &'a Arc<Buffer>,
    pub out_offset: usize,
    pub num_rows: usize,
    pub vocab: usize,
    pub n4: usize,
    pub n3: usize,
    pub n_tail: usize,
    pub n_rest: usize,
}

impl Recorder<'_> {
    pub fn fv510_rotate(&self, op: &Fv510Rotate<'_>) -> Result<()> {
        let in_padded = op.had_size * op.q_size;
        if op.num_rows == 0 || in_padded == 0 {
            return Ok(());
        }
        if !op.had_size.is_power_of_two()
            || op.q_size == 0
            || in_padded > FV510_ROTATE_MAX_PADDED
            || op.in_features > in_padded
        {
            return Err(Error::Invalid(format!(
                "fv510_rotate unsupported shape in_features={} had_size={} q_size={}",
                op.in_features, op.had_size, op.q_size
            )));
        }
        let push = crate::fp8::push(&[
            op.num_rows,
            op.in_features,
            op.had_size,
            op.q_size,
            op.src_offset,
            op.signs_offset,
            op.q_offset,
            op.dst_offset,
        ])?;
        self.context.kernels.fv510_rotate.dispatch(
            self,
            &[
                op.src.buffer,
                op.signs.buffer,
                op.q_mat.buffer,
                op.dst.buffer,
            ],
            &push,
            [op.num_rows as u32, 1, 1],
        );
        Ok(())
    }

    pub fn fv510_tb_gemv(&self, op: &Fv510TbGemv<'_>) -> Result<()> {
        if op.num_rows == 0 || op.rows == 0 {
            return Ok(());
        }
        if !op.in_padded.is_multiple_of(576) || !(1..=8).contains(&op.rate) {
            return Err(Error::Invalid(format!(
                "fv510_tb_gemv invalid in_padded={} rate={}",
                op.in_padded, op.rate
            )));
        }
        let push = crate::fp8::push(&[
            op.num_rows,
            op.rows,
            op.in_padded,
            op.rate,
            op.x_offset,
            op.tiles_byte_offset,
            op.alphas_offset,
            op.lut_word_offset,
            op.out_offset,
        ])?;
        let gx = op.rows.div_ceil(4) as u32;
        self.context.kernels.fv510_tb_gemv.dispatch(
            self,
            &[
                op.x_rot.buffer,
                op.tiles.buffer,
                op.alphas.buffer,
                op.lut.buffer,
                op.out.buffer,
            ],
            &push,
            [gx, op.num_rows as u32, 1],
        );
        Ok(())
    }

    pub fn fv510_tb_gather_gemv(&self, op: &Fv510TbGatherGemv<'_>) -> Result<()> {
        if op.total_pairs == 0 || op.out_features == 0 {
            return Ok(());
        }
        if !op.in_padded.is_multiple_of(576) {
            return Err(Error::Invalid(format!(
                "fv510_tb_gather_gemv invalid in_padded={}",
                op.in_padded
            )));
        }
        let (bias_buf, bias_offset, has_bias) = match op.bias {
            Some((b, off)) => (b.buffer, off, true),
            None => (op.alphas.buffer, 0, false),
        };
        let flags = usize::from(op.x_has_topk) | (usize::from(has_bias) << 1);
        let push = crate::fp8::push(&[
            op.total_pairs,
            op.out_features,
            op.in_padded,
            op.topk,
            flags,
            op.x_offset,
            op.indices_offset,
            op.tiles_byte_offset,
            op.rates_byte_offset,
            op.offsets_offset,
            op.alphas_offset,
            op.lut_word_offset,
            bias_offset,
            op.out_offset,
        ])?;
        let gx = op.out_features.div_ceil(4) as u32;
        self.context.kernels.fv510_tb_gather_gemv.dispatch(
            self,
            &[
                op.x_rot.buffer,
                op.indices.buffer,
                op.tiles.buffer,
                op.rates.buffer,
                op.expert_offsets.buffer,
                op.alphas.buffer,
                op.lut.buffer,
                bias_buf,
                op.out.buffer,
            ],
            &push,
            [gx, op.total_pairs as u32, 1],
        );
        Ok(())
    }

    pub fn fv510_tb_dequant(&self, op: &Fv510TbDequant<'_>) -> Result<()> {
        if op.rows == 0 {
            return Ok(());
        }
        if !op.in_padded.is_multiple_of(576) || !(1..=8).contains(&op.rate) {
            return Err(Error::Invalid(format!(
                "fv510_tb_dequant invalid in_padded={} rate={}",
                op.in_padded, op.rate
            )));
        }
        let push = crate::fp8::push(&[
            op.rows,
            op.in_padded,
            op.rate,
            op.tiles_byte_offset,
            op.alphas_offset,
            op.lut_word_offset,
            op.out_offset,
        ])?;
        let gx = op.rows.div_ceil(4) as u32;
        self.context.kernels.fv510_tb_dequant.dispatch(
            self,
            &[
                op.tiles.buffer,
                op.alphas.buffer,
                op.lut.buffer,
                op.out.buffer,
            ],
            &push,
            [gx, 1, 1],
        );
        Ok(())
    }

    pub fn neutrino_nf_gemv(&self, op: &NeutrinoNfGemv<'_>) -> Result<()> {
        if op.num_rows == 0 || op.rows == 0 {
            return Ok(());
        }
        if !(3..=5).contains(&op.bits) || !op.group_size.is_multiple_of(32) {
            return Err(Error::Invalid(format!(
                "neutrino_nf_gemv invalid bits={} group_size={}",
                op.bits, op.group_size
            )));
        }
        let push = crate::fp8::push(&[
            op.num_rows,
            op.rows,
            op.cols,
            op.groups,
            op.stride,
            op.group_size,
            op.bits,
            op.x_offset,
            op.data_offset,
            op.table_offset,
            op.out_offset,
        ])?;
        let gx = op.rows.div_ceil(32) as u32;
        self.context.kernels.neutrino_nf_gemv.dispatch(
            self,
            &[
                op.x_rot.buffer,
                op.nf_data.buffer,
                op.nf_table.buffer,
                op.out.buffer,
            ],
            &push,
            [gx, op.num_rows as u32, 1],
        );
        Ok(())
    }

    pub fn neutrino_nf_dequant(&self, op: &NeutrinoNfDequant<'_>) -> Result<()> {
        if op.rows == 0 || op.groups == 0 {
            return Ok(());
        }
        if !(3..=5).contains(&op.bits) || !op.group_size.is_multiple_of(32) {
            return Err(Error::Invalid(format!(
                "neutrino_nf_dequant invalid bits={} group_size={}",
                op.bits, op.group_size
            )));
        }
        let push = crate::fp8::push(&[
            op.rows,
            op.cols,
            op.groups,
            op.stride,
            op.group_size,
            op.bits,
            op.data_offset,
            op.table_offset,
            op.out_offset,
        ])?;
        let blocks_32 = op.rows.div_ceil(32);
        let gx = blocks_32.div_ceil(4) as u32;
        self.context.kernels.neutrino_nf_dequant.dispatch(
            self,
            &[op.nf_data.buffer, op.nf_table.buffer, op.out.buffer],
            &push,
            [gx, op.groups as u32, 1],
        );
        Ok(())
    }

    pub fn neutrino_head_gather(&self, op: &NeutrinoHeadGather<'_>) -> Result<()> {
        let total = op.num_rows * op.vocab;
        if total == 0 {
            return Ok(());
        }
        let push = crate::fp8::push(&[
            op.num_rows,
            op.vocab,
            op.n4,
            op.n3,
            op.n_tail,
            op.n_rest,
            op.y4_offset,
            op.y3_offset,
            op.y_tail_offset,
            op.y_rest_offset,
            op.pos_offset,
            op.out_offset,
        ])?;
        let groups = total.div_ceil(256);
        let gx = crate::ops::grid_x(groups);
        self.context.kernels.neutrino_head_gather.dispatch(
            self,
            &[
                op.y4.buffer,
                op.y3.buffer,
                op.y_tail.buffer,
                op.y_rest.buffer,
                op.nf_pos.buffer,
                op.out.buffer,
            ],
            &push,
            [gx as u32, groups.div_ceil(gx) as u32, 1],
        );
        Ok(())
    }
}
