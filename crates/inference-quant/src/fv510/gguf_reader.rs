//! Reader for community packed Neutrino-2 GGUFs (`danslo/neutrino2-vulkan` layout: `trellis_codebook`,
//! `tb_*` interleaved trellis experts, `nf_*` rotated normal-float attention with optional `corr_{a,b}`,
//! and tiered `output.nf_*` head). Read-only: inference.rs writes FV510 via UQFF, never custom GGUF types.

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use half::f16;
use inference_tensor::{DType, Device, Result, Shape, Tensor};
use rayon::prelude::*;

use crate::{
    GgufArchive, GgufWeightSource, IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard,
    QuantizedSerde, QuantizedWeightSource, Shard,
};

use super::Fv510Layer;
use super::codebook::{CODEBOOK_SCALE, LUT_ENTRIES, STEP_WEIGHTS, expand_lut, lut_from_u8_slice};
use super::codec::{dot_tile, tile_bytes, validate_rate};
use super::rotation::{STEPS, TILE, rotate_row, unrotate_row};

const NF_TABLE_LEN: usize = 1347;
const NF_OFF_3: usize = 0;
const NF_OFF_4: usize = 64;
const NF_OFF_5: usize = 320;
const NF_FACTORS_OFF: usize = 1344;

/// Returns true if `archive` uses the community packed Neutrino-2 GGUF layout.
pub fn is_neutrino_packed_gguf(archive: &GgufArchive) -> bool {
    archive.contains_tensor("trellis_codebook")
}

fn read_i32_vec(archive: &GgufArchive, name: &str) -> Result<Vec<i32>> {
    let data = archive.tensor_data(name)?;
    let bytes = data.bytes();
    if !bytes.len().is_multiple_of(4) {
        inference_tensor::bail!(
            "GGUF tensor `{name}` byte length {} not multiple of 4",
            bytes.len()
        );
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect())
}

fn read_f32_vec(archive: &GgufArchive, name: &str) -> Result<Vec<f32>> {
    let data = archive.tensor_data(name)?;
    let bytes = data.bytes();
    if !bytes.len().is_multiple_of(4) {
        inference_tensor::bail!(
            "GGUF tensor `{name}` byte length {} not multiple of 4",
            bytes.len()
        );
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn read_f16_as_f32_vec(archive: &GgufArchive, name: &str) -> Result<Vec<f32>> {
    let data = archive.tensor_data(name)?;
    let bytes = data.bytes();
    if !bytes.len().is_multiple_of(2) {
        inference_tensor::bail!(
            "GGUF tensor `{name}` byte length {} not multiple of 2",
            bytes.len()
        );
    }
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f16::from_le_bytes(*b).to_f32())
        .collect())
}

fn codebook_i32_to_u8(cb_i32: &[i32]) -> Result<Vec<u8>> {
    if cb_i32.len() != LUT_ENTRIES {
        inference_tensor::bail!(
            "Neutrino GGUF codebook expects {LUT_ENTRIES} i32 entries, got {}",
            cb_i32.len()
        );
    }
    let mut out = Vec::with_capacity(LUT_ENTRIES * STEP_WEIGHTS);
    for &w in cb_i32 {
        out.extend_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

#[inline]
fn tile_words(rate: u8) -> usize {
    (STEPS * usize::from(rate)).div_ceil(32)
}

/// De-interleaves 32-row packed GGUF `tb_data` for rows `[row_start..row_end]` of one expert
/// back into standard FV510 `18 * rate`-byte tiles.
fn deinterleave_tb_expert(
    tb_data: &[i32],
    first_word: usize,
    rate: u8,
    total_rows: usize,
    row_start: usize,
    row_end: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    validate_rate(rate)?;
    if !total_rows.is_multiple_of(32)
        || !row_start.is_multiple_of(32)
        || !row_end.is_multiple_of(32)
    {
        inference_tensor::bail!(
            "Neutrino GGUF tb_data row bounds must be multiples of 32 (total={total_rows}, {row_start}..{row_end})"
        );
    }
    let tiles_per_row = cols / TILE;
    let nw = tile_words(rate);
    let tbytes = tile_bytes(rate);
    let odd = (rate & 1) != 0;
    let out_rows = row_end - row_start;
    let mut out = vec![0u8; out_rows * tiles_per_row * tbytes];
    let mut word_bytes = vec![0u8; nw * 4];

    for r in 0..out_rows {
        let abs_row = row_start + r;
        let rb = abs_row / 32;
        let r_in = abs_row % 32;
        for ti in 0..tiles_per_row {
            let block_base = first_word + (rb * tiles_per_row + ti) * nw * 32;
            for wi in 0..nw {
                let w = tb_data[block_base + wi * 32 + r_in] as u32;
                word_bytes[wi * 4..(wi + 1) * 4].copy_from_slice(&w.to_be_bytes());
            }
            let src = if odd {
                &word_bytes[2..2 + tbytes]
            } else {
                &word_bytes[..tbytes]
            };
            let dst_off = (r * tiles_per_row + ti) * tbytes;
            out[dst_off..dst_off + tbytes].copy_from_slice(src);
        }
    }
    Ok(out)
}

fn load_tb_experts_layer(
    archive: &GgufArchive,
    gguf_prefix: &str,
    half: Option<usize>,
    device: &Device,
) -> Result<Arc<dyn QuantMethod>> {
    let tb_data = read_i32_vec(archive, &format!("{gguf_prefix}.tb_data"))?;
    let tb_index = read_i32_vec(archive, &format!("{gguf_prefix}.tb_index"))?;
    let tb_scale = read_f32_vec(archive, &format!("{gguf_prefix}.tb_scale"))?;
    let rot_sign = read_f32_vec(archive, &format!("{gguf_prefix}.tb_rot_sign"))?;
    let rot_q = read_f32_vec(archive, &format!("{gguf_prefix}.tb_rot_q"))?;
    let cb_u8 = codebook_i32_to_u8(&read_i32_vec(archive, "trellis_codebook")?)?;

    let scale_shape = archive
        .tensor_info(&format!("{gguf_prefix}.tb_scale"))?
        .shape();
    let (num_experts, total_rows) = (scale_shape[0], scale_shape[1]);
    let cols = rot_sign.len();
    let q_shape = archive
        .tensor_info(&format!("{gguf_prefix}.tb_rot_q"))?
        .shape();
    let q_size = q_shape[0];
    let had_size = cols / q_size;

    let (row_start, row_end) = match half {
        Some(0) => (0, total_rows / 2),
        Some(1) => (total_rows / 2, total_rows),
        None => (0, total_rows),
        Some(other) => inference_tensor::bail!("invalid expert half {other}"),
    };
    let out_rows = row_end - row_start;

    let mut all_tiles = Vec::new();
    let mut rates = Vec::with_capacity(num_experts);
    let mut expert_offsets = Vec::with_capacity(num_experts);
    let mut all_alphas = Vec::with_capacity(num_experts * out_rows);

    for e in 0..num_experts {
        let first_word = tb_index[e * 2] as usize;
        let rate = tb_index[e * 2 + 1] as u8;
        let offset = u32::try_from(all_tiles.len())
            .map_err(|_| inference_tensor::Error::Msg("Neutrino tb_data exceeds u32".into()))?;
        expert_offsets.push(offset);
        rates.push(rate);
        let tiles = deinterleave_tb_expert(
            &tb_data, first_word, rate, total_rows, row_start, row_end, cols,
        )?;
        all_tiles.extend_from_slice(&tiles);
        for r in row_start..row_end {
            // tb_scale is pre-divided by CODEBOOK_SCALE; Fv510Layer divides codebook entries by CODEBOOK_SCALE
            all_alphas.push(f16::from_f32(tb_scale[e * total_rows + r] * CODEBOOK_SCALE));
        }
    }

    let encoded = super::codec::EncodedMatrix {
        tiles: all_tiles,
        rates,
        expert_offsets,
        alpha: all_alphas,
        rot_sign,
        rot_q,
        had_size,
        q_size,
        in_padded: cols,
    };
    let layer = Fv510Layer::from_encoded(
        encoded,
        cb_u8,
        Shape::from_dims(&[num_experts, out_rows, cols]),
        None,
        device,
    )?;
    Ok(Arc::new(layer))
}

#[derive(Debug, Clone)]
struct NfTable {
    pairs: Vec<i32>,
    inv_factors: [f32; 3],
    raw_u32: Vec<u32>,
}

impl NfTable {
    fn load(archive: &GgufArchive) -> Result<Self> {
        let raw = read_i32_vec(archive, "nf_table")?;
        if raw.len() != NF_TABLE_LEN {
            inference_tensor::bail!(
                "Neutrino GGUF nf_table expects {NF_TABLE_LEN} i32s, got {}",
                raw.len()
            );
        }
        let inv_factors = [
            f32::from_bits(raw[NF_FACTORS_OFF] as u32),
            f32::from_bits(raw[NF_FACTORS_OFF + 1] as u32),
            f32::from_bits(raw[NF_FACTORS_OFF + 2] as u32),
        ];
        let raw_u32: Vec<u32> = raw.iter().map(|&v| v as u32).collect();
        Ok(Self {
            pairs: raw[..NF_FACTORS_OFF].to_vec(),
            inv_factors,
            raw_u32,
        })
    }

    #[inline]
    fn pair_offset(bits: usize) -> usize {
        match bits {
            3 => NF_OFF_3,
            4 => NF_OFF_4,
            5 => NF_OFF_5,
            _ => unreachable!("NF bits must be 3, 4, or 5"),
        }
    }
}

#[derive(Debug)]
struct NfMatrix {
    data: Vec<u32>,
    groups: usize,
    stride: usize,
    group_size: usize,
    bits: usize,
    rows: usize,
    cols: usize,
    table: Arc<NfTable>,
}

impl NfMatrix {
    fn load(archive: &GgufArchive, name: &str, cols: usize, table: Arc<NfTable>) -> Result<Self> {
        let shape = archive.tensor_info(name)?.shape().to_vec();
        if shape.len() != 3 {
            inference_tensor::bail!("Neutrino NF tensor `{name}` expects rank 3, got {shape:?}");
        }
        let (blocks, groups, stride) = (shape[0], shape[1], shape[2]);
        let group_size = cols / groups;
        let bits = (stride - 16) / group_size;
        if !(3..=5).contains(&bits) || 16 + group_size * bits != stride {
            inference_tensor::bail!(
                "Neutrino NF tensor `{name}` has invalid layout shape={shape:?} cols={cols}"
            );
        }
        let data: Vec<u32> = read_i32_vec(archive, name)?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        Ok(Self {
            data,
            groups,
            stride,
            group_size,
            bits,
            rows: blocks * 32,
            cols,
            table,
        })
    }

    fn decode_row(&self, row: usize, dst: &mut [f32]) {
        let b = row / 32;
        let r = row % 32;
        let pair_off = NfTable::pair_offset(self.bits);
        let inv_f = self.table.inv_factors[self.bits - 3];
        let mask = (1u64 << (2 * self.bits)) - 1;
        let chunks_per_group = self.group_size / 32;
        let mut w = [0u32; 5];

        for g in 0..self.groups {
            let base = (b * self.groups + g) * self.stride;
            let sc_word = self.data[base + r / 2];
            let sc_bits = if (r & 1) == 0 {
                (sc_word & 0xFFFF) as u16
            } else {
                (sc_word >> 16) as u16
            };
            let scale = f16::from_bits(sc_bits).to_f32() * inv_f;
            let col_group = g * self.group_size;

            for c in 0..chunks_per_group {
                let c_base = base + 16 + c * self.bits * 32;
                for (k, slot) in w.iter_mut().take(self.bits).enumerate() {
                    *slot = self.data[c_base + k * 32 + r];
                }
                let col_chunk = col_group + c * 32;
                for p in 0..16 {
                    let bit_pos = p * 2 * self.bits;
                    let wi = bit_pos / 32;
                    let sh = bit_pos % 32;
                    let lo = u64::from(w[wi]);
                    let hi = u64::from(w[(wi + 1).min(self.bits - 1)]);
                    let code = (((hi << 32) | lo) >> sh) & mask;
                    let pair = self.table.pairs[pair_off + code as usize];
                    let v0 = ((pair & 0xFF) as i8) as f32 * scale;
                    let v1 = (((pair >> 8) & 0xFF) as i8) as f32 * scale;
                    dst[col_chunk + 2 * p] = v0;
                    dst[col_chunk + 2 * p + 1] = v1;
                }
            }
        }
    }

    fn matmul_rotated(&self, x_rot: &[f32], num_rows: usize) -> Vec<f32> {
        let cols = self.cols;
        let rows = self.rows;
        let y_by_row: Vec<Vec<f32>> = (0..rows)
            .into_par_iter()
            .map(|row| {
                let mut w_row = vec![0.0f32; cols];
                self.decode_row(row, &mut w_row);
                let mut accs = vec![0.0f32; num_rows];
                for (m, acc) in accs.iter_mut().enumerate() {
                    let x = &x_rot[m * cols..(m + 1) * cols];
                    let mut s = 0.0f32;
                    for i in 0..cols {
                        s += w_row[i] * x[i];
                    }
                    *acc = s;
                }
                accs
            })
            .collect();
        let mut out = vec![0.0f32; num_rows * rows];
        for (r, col) in y_by_row.iter().enumerate() {
            for (m, &v) in col.iter().enumerate() {
                out[m * rows + r] = v;
            }
        }
        out
    }
}

#[derive(Debug)]
struct NeutrinoNfGpuBuffers {
    nf_data: Tensor,
    nf_table: Tensor,
    rot_sign: Tensor,
    rot_q: Tensor,
    corr_a_t: Option<Tensor>, // [rank, rows] F32
    corr_b_t: Option<Tensor>, // [cols, rank] F32
}

/// Rotated 3/4/5-bit normal-float linear projection with optional EoRA low-rank correction (`corr_a @ corr_b`).
#[derive(Debug)]
struct NeutrinoNfLayer {
    nf: NfMatrix,
    rot_sign: Vec<f32>,
    rot_q: Vec<f32>,
    had_size: usize,
    q_size: usize,
    corr_a: Option<(Vec<f32>, usize)>, // ([rows, rank], rank)
    corr_b: Option<Vec<f32>>,          // [rank, cols]
    device: Device,
    gpu: Option<NeutrinoNfGpuBuffers>,
}

impl NeutrinoNfLayer {
    fn load(
        archive: &GgufArchive,
        gguf_prefix: &str,
        rot_prefix: &str,
        table: Arc<NfTable>,
        device: &Device,
    ) -> Result<Self> {
        let rot_sign = read_f32_vec(archive, &format!("{rot_prefix}.nf_rot_sign"))?;
        let rot_q = read_f32_vec(archive, &format!("{rot_prefix}.nf_rot_q"))?;
        let cols = rot_sign.len();
        let q_size = archive
            .tensor_info(&format!("{rot_prefix}.nf_rot_q"))?
            .shape()[0];
        let had_size = cols / q_size;
        let nf = NfMatrix::load(archive, &format!("{gguf_prefix}.nf_data"), cols, table)?;

        let a_name = format!("{gguf_prefix}.corr_a");
        let b_name = format!("{gguf_prefix}.corr_b");
        let (corr_a, corr_b) =
            if archive.contains_tensor(&a_name) && archive.contains_tensor(&b_name) {
                let rank = archive.tensor_info(&a_name)?.shape()[1];
                (
                    Some((read_f16_as_f32_vec(archive, &a_name)?, rank)),
                    Some(read_f16_as_f32_vec(archive, &b_name)?),
                )
            } else {
                (None, None)
            };

        let gpu = if (cfg!(feature = "cuda") && device.is_cuda()) || device.is_vulkan() {
            let (corr_a_t, corr_b_t) = match (&corr_a, &corr_b) {
                (Some((ca, rank)), Some(cb)) => {
                    let a_t = Tensor::from_slice(ca, (nf.rows, *rank), device)?
                        .t()?
                        .contiguous()?;
                    let b_t = Tensor::from_slice(cb, (*rank, cols), device)?
                        .t()?
                        .contiguous()?;
                    (Some(a_t), Some(b_t))
                }
                _ => (None, None),
            };
            Some(NeutrinoNfGpuBuffers {
                nf_data: Tensor::from_slice(&nf.data, (nf.data.len(),), device)?,
                nf_table: Tensor::from_slice(&nf.table.raw_u32, (nf.table.raw_u32.len(),), device)?,
                rot_sign: Tensor::from_slice(&rot_sign, (rot_sign.len(),), device)?,
                rot_q: Tensor::from_slice(&rot_q, (rot_q.len(),), device)?,
                corr_a_t,
                corr_b_t,
            })
        } else {
            None
        };

        Ok(Self {
            nf,
            rot_sign,
            rot_q,
            had_size,
            q_size,
            corr_a,
            corr_b,
            device: device.clone(),
            gpu,
        })
    }
}

impl QuantMethod for NeutrinoNfLayer {
    fn new(_: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        inference_tensor::bail!("NeutrinoNfLayer is read-only from packed GGUFs")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        let rows = self.nf.rows;
        let cols = self.nf.cols;
        let mut out = vec![0.0f32; rows * cols];
        out.par_chunks_exact_mut(cols)
            .enumerate()
            .for_each(|(r, dst)| {
                let mut w_rot = vec![0.0f32; cols];
                self.nf.decode_row(r, &mut w_rot);
                unrotate_row(
                    &w_rot,
                    dst,
                    &self.rot_sign,
                    &self.rot_q,
                    self.had_size,
                    self.q_size,
                );
                if let (Some((a, rank)), Some(b)) = (&self.corr_a, &self.corr_b) {
                    let a_row = &a[r * rank..(r + 1) * rank];
                    for (k, &ak) in a_row.iter().enumerate() {
                        let b_row = &b[k * cols..(k + 1) * cols];
                        for (c, &bv) in b_row.iter().enumerate() {
                            dst[c] += ak * bv;
                        }
                    }
                }
            });
        Tensor::from_vec(out, (rows, cols), &self.device)
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        let in_dtype = a.dtype();
        let in_device = a.device().clone();
        let a_dims = a.dims();
        let cols = self.nf.cols;
        let rows = self.nf.rows;
        let num_rows: usize = a_dims[..a_dims.len() - 1].iter().product();
        let mut out_dims = a_dims[..a_dims.len() - 1].to_vec();
        out_dims.push(rows);

        #[cfg(feature = "cuda")]
        if let Some(ref gpu) = self.gpu
            && in_device.is_cuda()
            && in_device.same_device(&self.device)
        {
            let x_f32 = a.to_dtype(DType::F32)?.reshape((num_rows, cols))?;
            let x_rot = super::cuda_ops::cuda_rotate_f32(
                &x_f32,
                &gpu.rot_sign,
                &gpu.rot_q,
                num_rows,
                cols,
                self.had_size,
                self.q_size,
            )?;
            let mut y = super::cuda_ops::cuda_nf_gemv_f32(
                &x_rot,
                &gpu.nf_data,
                &gpu.nf_table,
                num_rows,
                rows,
                cols,
                self.nf.groups,
                self.nf.stride,
                self.nf.group_size,
                self.nf.bits,
            )?;
            if let (Some(a_t), Some(b_t)) = (&gpu.corr_a_t, &gpu.corr_b_t) {
                let corr = x_f32.matmul(b_t)?.matmul(a_t)?;
                y = (y + corr)?;
            }
            return y.reshape(out_dims)?.to_dtype(in_dtype);
        }

        if let Some(ref gpu) = self.gpu
            && in_device.is_vulkan()
            && in_device.same_device(&self.device)
        {
            let x_f32 = a.to_dtype(DType::F32)?.reshape((num_rows, cols))?;
            if let Some(x_rot) = inference_tensor::vulkan::fv510_rotate_f32(
                &x_f32,
                &gpu.rot_sign,
                &gpu.rot_q,
                num_rows,
                cols,
                self.had_size,
                self.q_size,
            )? {
                let y_opt = if num_rows >= 16 && rows <= 16_384 {
                    inference_tensor::vulkan::neutrino_nf_dequant_f32(
                        &gpu.nf_data,
                        &gpu.nf_table,
                        rows,
                        cols,
                        self.nf.groups,
                        self.nf.stride,
                        self.nf.group_size,
                        self.nf.bits,
                    )?
                    .map(|w| x_rot.matmul(&w.t()?))
                    .transpose()?
                } else {
                    inference_tensor::vulkan::neutrino_nf_gemv_f32(
                        &x_rot,
                        &gpu.nf_data,
                        &gpu.nf_table,
                        num_rows,
                        rows,
                        cols,
                        self.nf.groups,
                        self.nf.stride,
                        self.nf.group_size,
                        self.nf.bits,
                    )?
                };
                if let Some(mut y) = y_opt {
                    if let (Some(a_t), Some(b_t)) = (&gpu.corr_a_t, &gpu.corr_b_t) {
                        let corr = x_f32.matmul(b_t)?.matmul(a_t)?;
                        y = (y + corr)?;
                    }
                    return y.reshape(out_dims)?.to_dtype(in_dtype);
                }
            }
        }

        if !in_device.is_cpu() {
            inference_tensor::cpu_fallback::note_cpu_fallback("neutrino_nf_forward", in_dtype);
        }
        let x_f32: Vec<f32> = a
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;

        let mut x_rot = vec![0.0f32; num_rows * cols];
        x_rot
            .par_chunks_exact_mut(cols)
            .enumerate()
            .for_each(|(m, dst)| {
                rotate_row(
                    &x_f32[m * cols..(m + 1) * cols],
                    dst,
                    &self.rot_sign,
                    &self.rot_q,
                    self.had_size,
                    self.q_size,
                );
            });

        let mut y = self.nf.matmul_rotated(&x_rot, num_rows);
        if let (Some((ca, rank)), Some(cb)) = (&self.corr_a, &self.corr_b) {
            for m in 0..num_rows {
                let xm = &x_f32[m * cols..(m + 1) * cols];
                let mut tmp = vec![0.0f32; *rank];
                for (k, t) in tmp.iter_mut().enumerate() {
                    let b_row = &cb[k * cols..(k + 1) * cols];
                    let mut s = 0.0f32;
                    for i in 0..cols {
                        s += b_row[i] * xm[i];
                    }
                    *t = s;
                }
                let ym = &mut y[m * rows..(m + 1) * rows];
                for (r, out_val) in ym.iter_mut().enumerate() {
                    let a_row = &ca[r * rank..(r + 1) * rank];
                    let mut s = 0.0f32;
                    for k in 0..*rank {
                        s += a_row[k] * tmp[k];
                    }
                    *out_val += s;
                }
            }
        }

        Tensor::from_vec(y, out_dims, &in_device)?.to_dtype(in_dtype)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (DType::F16, self.device.clone())
    }

    fn has_bias(&self) -> bool {
        false
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        Ok(crate::plan_weight_isq(
            DType::F16,
            self.device.clone(),
            vec![self.nf.rows, self.nf.cols],
            request,
            false,
        ))
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("NeutrinoNfLayer does not support LoRA delta merge")
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        _device: Device,
        _n_quantized: &AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if dtype.is_none() {
            Ok(self)
        } else {
            inference_tensor::bail!("NeutrinoNfLayer cannot be re-quantized via ISQ")
        }
    }
}

impl QuantizedSerde for NeutrinoNfLayer {
    fn name(&self) -> &'static str {
        "neutrino-nf-linear"
    }
}

#[derive(Debug)]
struct NeutrinoHeadGpuBuffers {
    q4_data: Tensor,
    q3_data: Tensor,
    nf_table: Tensor,
    tail_tiles: Tensor,
    tail_alpha_f32: Tensor,
    tail_lut: Tensor,
    rest_t: Tensor, // [cols, n_rest] F32
    nf_pos_u32: Tensor,
    rot_sign: Tensor,
    rot_q: Tensor,
}

/// Tiered Neutrino-2 output head (`output.nf_q4`, `output.nf_q3`, `output.nf_tail`, `output.rest`, `output.nf_pos`).
#[derive(Debug)]
struct NeutrinoHeadLayer {
    nf_q4: NfMatrix,
    nf_q3: NfMatrix,
    tail_tiles: Vec<u8>,
    tail_rate: u8,
    tail_scale: Vec<f32>,
    tail_expanded_lut: Vec<[f32; STEP_WEIGHTS]>,
    rest: Vec<f32>,
    n_rest: usize,
    nf_pos: Vec<usize>,
    rot_sign: Vec<f32>,
    rot_q: Vec<f32>,
    had_size: usize,
    q_size: usize,
    cols: usize,
    device: Device,
    gpu: Option<NeutrinoHeadGpuBuffers>,
}

impl NeutrinoHeadLayer {
    fn load(archive: &GgufArchive, table: Arc<NfTable>, device: &Device) -> Result<Self> {
        let rot_sign = read_f32_vec(archive, "output.nf_rot_sign")?;
        let rot_q = read_f32_vec(archive, "output.nf_rot_q")?;
        let cols = rot_sign.len();
        let q_size = archive.tensor_info("output.nf_rot_q")?.shape()[0];
        let had_size = cols / q_size;

        let nf_q4 = NfMatrix::load(archive, "output.nf_q4", cols, table.clone())?;
        let nf_q3 = NfMatrix::load(archive, "output.nf_q3", cols, table)?;

        let tail_index = read_i32_vec(archive, "output.nf_tail_index")?;
        let tail_first_word = tail_index[0] as usize;
        let tail_rate = tail_index[1] as u8;
        let tail_scale = read_f32_vec(archive, "output.nf_tail_scale")?;
        let n_tail = tail_scale.len();
        let tail_data = read_i32_vec(archive, "output.nf_tail")?;
        let tail_tiles = deinterleave_tb_expert(
            &tail_data,
            tail_first_word,
            tail_rate,
            n_tail,
            0,
            n_tail,
            cols,
        )?;
        let tail_cb_u8 = codebook_i32_to_u8(&read_i32_vec(archive, "output.nf_tail_codebook")?)?;
        let tail_expanded_lut = expand_lut(&lut_from_u8_slice(&tail_cb_u8)?);

        let rest = read_f32_vec(archive, "output.rest")?;
        let n_rest = archive.tensor_info("output.rest")?.shape()[0];
        let nf_pos: Vec<usize> = read_i32_vec(archive, "output.nf_pos")?
            .into_iter()
            .map(|v| v as usize)
            .collect();

        let gpu = if (cfg!(feature = "cuda") && device.is_cuda()) || device.is_vulkan() {
            let tail_alphas: Vec<f32> = tail_scale.iter().map(|&s| s * CODEBOOK_SCALE).collect();
            let nf_pos_u32_vec: Vec<u32> = nf_pos.iter().map(|&p| p as u32).collect();
            Some(NeutrinoHeadGpuBuffers {
                q4_data: Tensor::from_slice(&nf_q4.data, (nf_q4.data.len(),), device)?,
                q3_data: Tensor::from_slice(&nf_q3.data, (nf_q3.data.len(),), device)?,
                nf_table: Tensor::from_slice(
                    &nf_q4.table.raw_u32,
                    (nf_q4.table.raw_u32.len(),),
                    device,
                )?,
                tail_tiles: Tensor::from_slice(&tail_tiles, (tail_tiles.len(),), device)?,
                tail_alpha_f32: Tensor::from_vec(tail_alphas, (n_tail,), device)?,
                tail_lut: Tensor::from_slice(&tail_cb_u8, (tail_cb_u8.len(),), device)?,
                rest_t: Tensor::from_slice(&rest, (n_rest, cols), device)?
                    .t()?
                    .contiguous()?,
                nf_pos_u32: Tensor::from_vec(nf_pos_u32_vec, (nf_pos.len(),), device)?,
                rot_sign: Tensor::from_slice(&rot_sign, (rot_sign.len(),), device)?,
                rot_q: Tensor::from_slice(&rot_q, (rot_q.len(),), device)?,
            })
        } else {
            None
        };

        Ok(Self {
            nf_q4,
            nf_q3,
            tail_tiles,
            tail_rate,
            tail_scale,
            tail_expanded_lut,
            rest,
            n_rest,
            nf_pos,
            rot_sign,
            rot_q,
            had_size,
            q_size,
            cols,
            device: device.clone(),
            gpu,
        })
    }
}

impl QuantMethod for NeutrinoHeadLayer {
    fn new(_: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        inference_tensor::bail!("NeutrinoHeadLayer is read-only from packed GGUFs")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        let vocab = self.nf_pos.len();
        let cols = self.cols;
        let n4 = self.nf_q4.rows;
        let n3 = self.nf_q3.rows;
        let n_tail = self.tail_scale.len();
        let tbytes = tile_bytes(self.tail_rate);
        let tiles_per_row = cols / TILE;
        let row_bytes = tiles_per_row * tbytes;

        let mut out = vec![0.0f32; vocab * cols];
        out.par_chunks_exact_mut(cols)
            .enumerate()
            .for_each(|(v, dst)| {
                let p = self.nf_pos[v];
                if p < n4 {
                    let mut w_rot = vec![0.0f32; cols];
                    self.nf_q4.decode_row(p, &mut w_rot);
                    unrotate_row(
                        &w_rot,
                        dst,
                        &self.rot_sign,
                        &self.rot_q,
                        self.had_size,
                        self.q_size,
                    );
                } else if p < n4 + n3 {
                    let mut w_rot = vec![0.0f32; cols];
                    self.nf_q3.decode_row(p - n4, &mut w_rot);
                    unrotate_row(
                        &w_rot,
                        dst,
                        &self.rot_sign,
                        &self.rot_q,
                        self.had_size,
                        self.q_size,
                    );
                } else if p < n4 + n3 + n_tail {
                    let r = p - n4 - n3;
                    let alpha = self.tail_scale[r] * CODEBOOK_SCALE;
                    let mut w_rot = vec![0.0f32; cols];
                    let mut tile_buf = [0.0f32; TILE];
                    for ti in 0..tiles_per_row {
                        let off = r * row_bytes + ti * tbytes;
                        super::codec::decode_tile(
                            &self.tail_tiles[off..off + tbytes],
                            self.tail_rate,
                            &self.tail_expanded_lut,
                            alpha,
                            &mut tile_buf,
                        );
                        w_rot[ti * TILE..(ti + 1) * TILE].copy_from_slice(&tile_buf);
                    }
                    unrotate_row(
                        &w_rot,
                        dst,
                        &self.rot_sign,
                        &self.rot_q,
                        self.had_size,
                        self.q_size,
                    );
                } else {
                    let r = p - n4 - n3 - n_tail;
                    dst.copy_from_slice(&self.rest[r * cols..(r + 1) * cols]);
                }
            });
        Tensor::from_vec(out, (vocab, cols), &self.device)
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        let in_dtype = a.dtype();
        let in_device = a.device().clone();
        let a_dims = a.dims();
        let cols = self.cols;
        let vocab = self.nf_pos.len();
        let num_rows: usize = a_dims[..a_dims.len() - 1].iter().product();
        let mut out_dims = a_dims[..a_dims.len() - 1].to_vec();
        out_dims.push(vocab);

        #[cfg(feature = "cuda")]
        if let Some(ref gpu) = self.gpu
            && in_device.is_cuda()
            && in_device.same_device(&self.device)
        {
            let x_f32 = a.to_dtype(DType::F32)?.reshape((num_rows, cols))?;
            let x_rot = super::cuda_ops::cuda_rotate_f32(
                &x_f32,
                &gpu.rot_sign,
                &gpu.rot_q,
                num_rows,
                cols,
                self.had_size,
                self.q_size,
            )?;
            let y4 = super::cuda_ops::cuda_nf_gemv_f32(
                &x_rot,
                &gpu.q4_data,
                &gpu.nf_table,
                num_rows,
                self.nf_q4.rows,
                cols,
                self.nf_q4.groups,
                self.nf_q4.stride,
                self.nf_q4.group_size,
                self.nf_q4.bits,
            )?;
            let y3 = super::cuda_ops::cuda_nf_gemv_f32(
                &x_rot,
                &gpu.q3_data,
                &gpu.nf_table,
                num_rows,
                self.nf_q3.rows,
                cols,
                self.nf_q3.groups,
                self.nf_q3.stride,
                self.nf_q3.group_size,
                self.nf_q3.bits,
            )?;
            let y_tail = super::cuda_ops::cuda_tb_gemv_f32(
                &x_rot,
                &gpu.tail_tiles,
                &gpu.tail_alpha_f32,
                &gpu.tail_lut,
                num_rows,
                self.tail_scale.len(),
                cols,
                self.tail_rate,
            )?;
            let y_rest = x_f32.matmul(&gpu.rest_t)?;
            let out = super::cuda_ops::cuda_head_gather_f32(
                &y4,
                &y3,
                &y_tail,
                &y_rest,
                &gpu.nf_pos_u32,
                num_rows,
                vocab,
                self.nf_q4.rows,
                self.nf_q3.rows,
                self.tail_scale.len(),
                self.n_rest,
            )?;
            return out.reshape(out_dims)?.to_dtype(in_dtype);
        }

        if let Some(ref gpu) = self.gpu
            && in_device.is_vulkan()
            && in_device.same_device(&self.device)
        {
            let x_f32 = a.to_dtype(DType::F32)?.reshape((num_rows, cols))?;
            if let Some(x_rot) = inference_tensor::vulkan::fv510_rotate_f32(
                &x_f32,
                &gpu.rot_sign,
                &gpu.rot_q,
                num_rows,
                cols,
                self.had_size,
                self.q_size,
            )? && let Some(y4) = inference_tensor::vulkan::neutrino_nf_gemv_f32(
                &x_rot,
                &gpu.q4_data,
                &gpu.nf_table,
                num_rows,
                self.nf_q4.rows,
                cols,
                self.nf_q4.groups,
                self.nf_q4.stride,
                self.nf_q4.group_size,
                self.nf_q4.bits,
            )? && let Some(y3) = inference_tensor::vulkan::neutrino_nf_gemv_f32(
                &x_rot,
                &gpu.q3_data,
                &gpu.nf_table,
                num_rows,
                self.nf_q3.rows,
                cols,
                self.nf_q3.groups,
                self.nf_q3.stride,
                self.nf_q3.group_size,
                self.nf_q3.bits,
            )? && let Some(y_tail) = inference_tensor::vulkan::fv510_tb_gemv_f32(
                &x_rot,
                &gpu.tail_tiles,
                &gpu.tail_alpha_f32,
                &gpu.tail_lut,
                num_rows,
                self.tail_scale.len(),
                cols,
                self.tail_rate,
            )? {
                let y_rest = x_f32.matmul(&gpu.rest_t)?;
                if let Some(out) = inference_tensor::vulkan::neutrino_head_gather_f32(
                    &y4,
                    &y3,
                    &y_tail,
                    &y_rest,
                    &gpu.nf_pos_u32,
                    num_rows,
                    vocab,
                    self.nf_q4.rows,
                    self.nf_q3.rows,
                    self.tail_scale.len(),
                    self.n_rest,
                )? {
                    return out.reshape(out_dims)?.to_dtype(in_dtype);
                }
            }
        }

        if !in_device.is_cpu() {
            inference_tensor::cpu_fallback::note_cpu_fallback("neutrino_head_forward", in_dtype);
        }
        let x_f32: Vec<f32> = a
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;

        let mut x_rot = vec![0.0f32; num_rows * cols];
        x_rot
            .par_chunks_exact_mut(cols)
            .enumerate()
            .for_each(|(m, dst)| {
                rotate_row(
                    &x_f32[m * cols..(m + 1) * cols],
                    dst,
                    &self.rot_sign,
                    &self.rot_q,
                    self.had_size,
                    self.q_size,
                );
            });

        let y4 = self.nf_q4.matmul_rotated(&x_rot, num_rows);
        let y3 = self.nf_q3.matmul_rotated(&x_rot, num_rows);

        let n4 = self.nf_q4.rows;
        let n3 = self.nf_q3.rows;
        let n_tail = self.tail_scale.len();
        let tbytes = tile_bytes(self.tail_rate);
        let tiles_per_row = cols / TILE;
        let row_bytes = tiles_per_row * tbytes;

        let y_tail_rows: Vec<Vec<f32>> = (0..n_tail)
            .into_par_iter()
            .map(|r| {
                let alpha = self.tail_scale[r] * CODEBOOK_SCALE;
                let mut accs = vec![0.0f32; num_rows];
                for m in 0..num_rows {
                    let xr = &x_rot[m * cols..(m + 1) * cols];
                    let mut acc = 0.0f32;
                    for ti in 0..tiles_per_row {
                        let off = r * row_bytes + ti * tbytes;
                        acc += dot_tile(
                            &self.tail_tiles[off..off + tbytes],
                            self.tail_rate,
                            &self.tail_expanded_lut,
                            &xr[ti * TILE..(ti + 1) * TILE],
                        );
                    }
                    accs[m] = acc * alpha;
                }
                accs
            })
            .collect();

        let mut y_rest = vec![0.0f32; num_rows * self.n_rest];
        for m in 0..num_rows {
            let xm = &x_f32[m * cols..(m + 1) * cols];
            for r in 0..self.n_rest {
                let row = &self.rest[r * cols..(r + 1) * cols];
                let mut s = 0.0f32;
                for i in 0..cols {
                    s += row[i] * xm[i];
                }
                y_rest[m * self.n_rest + r] = s;
            }
        }

        let mut out = vec![0.0f32; num_rows * vocab];
        for m in 0..num_rows {
            let dst = &mut out[m * vocab..(m + 1) * vocab];
            for (v, &p) in self.nf_pos.iter().enumerate() {
                dst[v] = if p < n4 {
                    y4[m * n4 + p]
                } else if p < n4 + n3 {
                    y3[m * n3 + (p - n4)]
                } else if p < n4 + n3 + n_tail {
                    y_tail_rows[p - n4 - n3][m]
                } else {
                    y_rest[m * self.n_rest + (p - n4 - n3 - n_tail)]
                };
            }
        }

        Tensor::from_vec(out, out_dims, &in_device)?.to_dtype(in_dtype)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (DType::F16, self.device.clone())
    }

    fn has_bias(&self) -> bool {
        false
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        Ok(crate::plan_weight_isq(
            DType::F16,
            self.device.clone(),
            vec![self.nf_pos.len(), self.cols],
            request,
            false,
        ))
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("NeutrinoHeadLayer does not support LoRA delta merge")
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        _device: Device,
        _n_quantized: &AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if dtype.is_none() {
            Ok(self)
        } else {
            inference_tensor::bail!("NeutrinoHeadLayer cannot be re-quantized via ISQ")
        }
    }
}

impl QuantizedSerde for NeutrinoHeadLayer {
    fn name(&self) -> &'static str {
        "neutrino-head"
    }
}

/// Composite `QuantizedWeightSource` that intercepts Neutrino-2 packed GGUF tensors (`tb_*`, `nf_*`,
/// `output.nf_*`) and delegates all standard GGUF tensors to `GgufWeightSource`.
pub struct NeutrinoGgufWeightSource {
    inner: Arc<GgufWeightSource>,
    archive: Arc<GgufArchive>,
    nf_table: Option<Arc<NfTable>>,
}

impl NeutrinoGgufWeightSource {
    pub fn new(inner: Arc<GgufWeightSource>, archive: Arc<GgufArchive>) -> Result<Self> {
        let nf_table = if archive.contains_tensor("nf_table") {
            Some(Arc::new(NfTable::load(&archive)?))
        } else {
            None
        };
        Ok(Self {
            inner,
            archive,
            nf_table,
        })
    }

    fn resolve_neutrino_key(&self, key: &str) -> Option<NeutrinoKey> {
        let key = key.strip_suffix(".weight").unwrap_or(key);
        if key == "lm_head" && self.archive.contains_tensor("output.nf_pos") {
            return Some(NeutrinoKey::Head);
        }
        let rest = key.strip_prefix("model.layers.")?;
        let (layer_str, sub) = rest.split_once('.')?;
        let layer: usize = layer_str.parse().ok()?;

        match sub {
            "mlp.experts.gate_proj" => {
                let prefix = format!("blk.{layer}.ffn_gate_up_exps");
                self.archive
                    .contains_tensor(&format!("{prefix}.tb_data"))
                    .then_some(NeutrinoKey::TbExperts {
                        prefix,
                        half: Some(0),
                    })
            }
            "mlp.experts.up_proj" => {
                let prefix = format!("blk.{layer}.ffn_gate_up_exps");
                self.archive
                    .contains_tensor(&format!("{prefix}.tb_data"))
                    .then_some(NeutrinoKey::TbExperts {
                        prefix,
                        half: Some(1),
                    })
            }
            "mlp.experts.down_proj" => {
                let prefix = format!("blk.{layer}.ffn_down_exps");
                self.archive
                    .contains_tensor(&format!("{prefix}.tb_data"))
                    .then_some(NeutrinoKey::TbExperts { prefix, half: None })
            }
            _ => {
                let (role, rot_role) = match sub {
                    "self_attn.q_proj" => ("attn_q", "attn_q"),
                    "self_attn.k_proj" => ("attn_k", "attn_q"),
                    "self_attn.v_proj" => ("attn_v", "attn_q"),
                    "self_attn.gate_proj" => ("attn_gate", "attn_q"),
                    "self_attn.r_proj" => ("attn_rel", "attn_q"),
                    "self_attn.o_proj" => ("attn_output", "attn_output"),
                    _ => return None,
                };
                let prefix = format!("blk.{layer}.{role}");
                self.archive
                    .contains_tensor(&format!("{prefix}.nf_data"))
                    .then_some(NeutrinoKey::NfAttn {
                        prefix,
                        rot_prefix: format!("blk.{layer}.{rot_role}"),
                    })
            }
        }
    }
}

enum NeutrinoKey {
    TbExperts { prefix: String, half: Option<usize> },
    NfAttn { prefix: String, rot_prefix: String },
    Head,
}

impl QuantizedWeightSource for NeutrinoGgufWeightSource {
    fn contains(&self, name: &str) -> bool {
        self.resolve_neutrino_key(name).is_some() || self.inner.contains(name)
    }

    fn load_linear(
        &self,
        key: &str,
        device: &Device,
        shard: Shard,
    ) -> Result<Option<Arc<dyn QuantMethod>>> {
        if let Some(target) = self.resolve_neutrino_key(key) {
            if !matches!(shard, Shard::Simple { world_size: 1, .. }) {
                inference_tensor::bail!(
                    "Neutrino packed GGUF layer `{key}` does not support tensor-parallel sharding"
                );
            }
            return match target {
                NeutrinoKey::TbExperts { prefix, half } => {
                    load_tb_experts_layer(&self.archive, &prefix, half, device).map(Some)
                }
                NeutrinoKey::NfAttn { prefix, rot_prefix } => {
                    let table = self.nf_table.clone().ok_or_else(|| {
                        inference_tensor::Error::Msg("Neutrino GGUF missing nf_table".into())
                    })?;
                    Ok(Some(Arc::new(NeutrinoNfLayer::load(
                        &self.archive,
                        &prefix,
                        &rot_prefix,
                        table,
                        device,
                    )?)))
                }
                NeutrinoKey::Head => {
                    let table = self.nf_table.clone().ok_or_else(|| {
                        inference_tensor::Error::Msg("Neutrino GGUF missing nf_table".into())
                    })?;
                    Ok(Some(Arc::new(NeutrinoHeadLayer::load(
                        &self.archive,
                        table,
                        device,
                    )?)))
                }
            };
        }
        self.inner.load_linear(key, device, shard)
    }

    fn load_optional_tensor(&self, name: &str, device: &Device) -> Result<Option<Tensor>> {
        self.inner.load_optional_tensor(name, device)
    }

    fn shard_alignment(&self, key: &str) -> Result<usize> {
        if self.resolve_neutrino_key(key).is_some() {
            return Ok(1);
        }
        self.inner.shard_alignment(key)
    }

    fn pack_factor(&self, dtype: DType) -> Result<crate::PackFactor> {
        Ok(IsqType::FV510.pack_factor(dtype))
    }

    fn pack_factor_for(&self, key: &str, dtype: DType) -> Result<Option<crate::PackFactor>> {
        if self.resolve_neutrino_key(key).is_some() {
            return Ok(Some(IsqType::FV510.pack_factor(dtype)));
        }
        self.inner.pack_factor_for(key, dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fv510::codebook::default_lut_i8;
    use crate::fv510::codec::pack_tile_symbols;
    use crate::fv510::rotation::generate_rotation;
    use crate::gguf::GgufBindingMap;
    use inference_tensor::quantized::gguf_file::{self, Value};

    fn interleave_tb_expert(tiles: &[u8], rate: u8, rows: usize, cols: usize) -> Vec<i32> {
        let tiles_per_row = cols / TILE;
        let tbytes = tile_bytes(rate);
        let nw = tile_words(rate);
        let odd = (rate & 1) != 0;
        let row_blocks = rows / 32;
        let mut out = vec![0i32; row_blocks * tiles_per_row * nw * 32];
        let mut padded = vec![0u8; nw * 4];

        for rb in 0..row_blocks {
            for r_in in 0..32 {
                let row = rb * 32 + r_in;
                for ti in 0..tiles_per_row {
                    let src_off = (row * tiles_per_row + ti) * tbytes;
                    let src = &tiles[src_off..src_off + tbytes];
                    if odd {
                        padded[0] = src[tbytes - 2];
                        padded[1] = src[tbytes - 1];
                        padded[2..2 + tbytes].copy_from_slice(src);
                    } else {
                        padded[..tbytes].copy_from_slice(src);
                    }
                    let block_base = (rb * tiles_per_row + ti) * nw * 32;
                    for wi in 0..nw {
                        let w = u32::from_be_bytes([
                            padded[wi * 4],
                            padded[wi * 4 + 1],
                            padded[wi * 4 + 2],
                            padded[wi * 4 + 3],
                        ]);
                        out[block_base + wi * 32 + r_in] = w as i32;
                    }
                }
            }
        }
        out
    }

    fn build_test_nf_table() -> Vec<i32> {
        let mut table = Vec::with_capacity(NF_TABLE_LEN);
        for bits in [3usize, 4, 5] {
            let n = 1usize << bits;
            let vals: Vec<i8> = (0..n)
                .map(|i| (((i as f32 / (n - 1) as f32) * 2.0 - 1.0) * 100.0).round() as i8)
                .collect();
            for &c1 in &vals {
                for &c0 in &vals {
                    let packed = (c0 as u8 as i32) | ((c1 as u8 as i32) << 8);
                    table.push(packed);
                }
            }
        }
        // inverse factors for 3, 4, 5 bits
        for f in [1.0f32 / 100.0, 1.0f32 / 100.0, 1.0f32 / 100.0] {
            table.push(f.to_bits() as i32);
        }
        assert_eq!(table.len(), NF_TABLE_LEN);
        table
    }

    fn pack_test_nf(rows: usize, cols: usize, group_size: usize, bits: usize) -> Vec<i32> {
        let blocks = rows / 32;
        let groups = cols / group_size;
        let stride = 16 + group_size * bits;
        let chunks = group_size / 32;
        let mut out = vec![0i32; blocks * groups * stride];
        let mask = (1u32 << bits) - 1;

        for b in 0..blocks {
            for g in 0..groups {
                let base = (b * groups + g) * stride;
                // f16 scales: 2 per u32
                for r in 0..32 {
                    let sc = f16::from_f32(0.25 + 0.01 * ((b * 32 + r + g) % 17) as f32).to_bits();
                    let word = &mut out[base + r / 2];
                    if (r & 1) == 0 {
                        *word = (*word & !0xFFFF) | i32::from(sc);
                    } else {
                        *word = (*word & 0xFFFF) | (i32::from(sc) << 16);
                    }
                }
                for c in 0..chunks {
                    let c_base = base + 16 + c * bits * 32;
                    for r in 0..32 {
                        let mut words = [0u32; 5];
                        for col_i in 0..32 {
                            let code = ((b * 31 + g * 13 + c * 7 + r * 5 + col_i) as u32) & mask;
                            let bit_pos = col_i * bits;
                            let wi = bit_pos / 32;
                            let sh = bit_pos % 32;
                            words[wi] |= code << sh;
                            if sh + bits > 32 {
                                words[wi + 1] |= code >> (32 - sh);
                            }
                        }
                        for (k, &w) in words.iter().take(bits).enumerate() {
                            out[c_base + k * 32 + r] = w as i32;
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn tb_interleave_deinterleave_roundtrip_even_and_odd_rates() -> Result<()> {
        let rows = 64;
        let cols = TILE;
        for rate in 4u8..=8 {
            let tbytes = tile_bytes(rate);
            let mask = (1u16 << rate) - 1;
            let mut orig = vec![0u8; rows * tbytes];
            for r in 0..rows {
                let mut syms = [0u8; STEPS];
                for (t, s) in syms.iter_mut().enumerate() {
                    *s = (((r * 29 + t * 17 + 3) as u16) & mask) as u8;
                }
                pack_tile_symbols(&syms, rate, &mut orig[r * tbytes..(r + 1) * tbytes]);
            }
            let packed = interleave_tb_expert(&orig, rate, rows, cols);
            let full = deinterleave_tb_expert(&packed, 0, rate, rows, 0, rows, cols)?;
            assert_eq!(full, orig, "full mismatch rate={rate}");

            let gate = deinterleave_tb_expert(&packed, 0, rate, rows, 0, rows / 2, cols)?;
            let up = deinterleave_tb_expert(&packed, 0, rate, rows, rows / 2, rows, cols)?;
            assert_eq!(
                gate,
                orig[..(rows / 2) * tbytes],
                "gate mismatch rate={rate}"
            );
            assert_eq!(up, orig[(rows / 2) * tbytes..], "up mismatch rate={rate}");
        }
        Ok(())
    }

    fn write_synthetic_gguf(
        path: &std::path::Path,
        tensors: &[(&str, Tensor, inference_tensor::quantized::GgmlDType)],
    ) -> Result<()> {
        use inference_tensor::quantized::QTensor;
        let mut file = std::fs::File::create(path)?;
        let arch = Value::String("inkling2_loop".to_string());
        let meta: Vec<(&str, &Value)> = vec![("general.architecture", &arch)];
        let qtensors: Vec<(&str, QTensor)> = tensors
            .iter()
            .map(|(name, t, dt)| {
                let qt = QTensor::quantize(t, *dt)?;
                Ok((*name, qt))
            })
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<(&str, &QTensor)> = qtensors.iter().map(|(n, q)| (*n, q)).collect();
        gguf_file::write(&mut file, &meta, &refs)?;
        Ok(())
    }

    fn i32_tensor_as_f32_bits(vals: &[i32], shape: &[usize]) -> Result<Tensor> {
        // gguf_file::write stores raw F32 bytes verbatim; we bitcast i32 -> f32 so the exact bytes land in the file
        let f32s: Vec<f32> = vals.iter().map(|&v| f32::from_bits(v as u32)).collect();
        Tensor::from_vec(f32s, shape, &Device::Cpu)
    }

    #[test]
    fn neutrino_packed_gguf_synthetic_load_and_forward() -> Result<()> {
        let cols = TILE; // 576 (had_size=64, q_size=9)
        let (rot_sign, rot_q) = generate_rotation(cols, 1337);
        let q_size = 9;

        // 1. Codebook
        let lut = default_lut_i8();
        let cb_i32: Vec<i32> = lut
            .iter()
            .map(|row| i32::from_le_bytes([row[0] as u8, row[1] as u8, row[2] as u8, row[3] as u8]))
            .collect();

        // 2. NF table
        let nf_table_vec = build_test_nf_table();

        // 3. 2 experts, 64 rows (32 gate + 32 up), mixed rates [4, 5]
        let mut tb_data = Vec::new();
        let mut tb_index = Vec::new();
        let mut tb_scale = Vec::new();
        for (e, &rate) in [4u8, 5u8].iter().enumerate() {
            tb_index.push(tb_data.len() as i32);
            tb_index.push(i32::from(rate));
            let tbytes = tile_bytes(rate);
            let mask = (1u16 << rate) - 1;
            let mut raw_tiles = vec![0u8; 64 * tbytes];
            for r in 0..64 {
                let mut syms = [0u8; STEPS];
                for (t, s) in syms.iter_mut().enumerate() {
                    *s = (((e * 101 + r * 19 + t * 7) as u16) & mask) as u8;
                }
                pack_tile_symbols(&syms, rate, &mut raw_tiles[r * tbytes..(r + 1) * tbytes]);
                tb_scale.push((0.5 + 0.01 * (r as f32)) / CODEBOOK_SCALE);
            }
            tb_data.extend_from_slice(&interleave_tb_expert(&raw_tiles, rate, 64, cols));
        }

        // 4. NF attention projection (32 x 576, 4-bit, group_size=64) + rank-2 EoRA
        let attn_nf = pack_test_nf(32, cols, 64, 4);
        let corr_a: Vec<f16> = (0..32 * 2)
            .map(|i| f16::from_f32(((i % 11) as f32 - 5.0) * 0.02))
            .collect();
        let corr_b: Vec<f16> = (0..2 * cols)
            .map(|i| f16::from_f32(((i % 13) as f32 - 6.0) * 0.02))
            .collect();

        // 5. Tiered output head: 32 NF4 + 32 NF3 + 32 tail (rate 6) + 4 rest = 100 vocab
        let head_q4 = pack_test_nf(32, cols, 64, 4);
        let head_q3 = pack_test_nf(32, cols, 64, 3);
        let tail_rate = 6u8;
        let tail_tbytes = tile_bytes(tail_rate);
        let mut tail_raw = vec![0u8; 32 * tail_tbytes];
        let mut tail_scale = Vec::with_capacity(32);
        for r in 0..32 {
            let mut syms = [0u8; STEPS];
            for (t, s) in syms.iter_mut().enumerate() {
                *s = (((r * 23 + t * 11) as u16) & 63) as u8;
            }
            pack_tile_symbols(
                &syms,
                tail_rate,
                &mut tail_raw[r * tail_tbytes..(r + 1) * tail_tbytes],
            );
            tail_scale.push((0.4 + 0.01 * r as f32) / CODEBOOK_SCALE);
        }
        let head_tail = interleave_tb_expert(&tail_raw, tail_rate, 32, cols);
        let head_tail_index = vec![0i32, i32::from(tail_rate)];
        let head_rest: Vec<f32> = (0..4 * cols)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
            .collect();
        // permute vocab indices deterministically
        let nf_pos: Vec<i32> = (0i32..100).map(|v| (v * 37 + 11) % 100).collect();

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("neutrino-synthetic.gguf");
        use inference_tensor::quantized::GgmlDType::{F16 as GF16, F32 as GF32};
        let tensors = vec![
            (
                "trellis_codebook",
                i32_tensor_as_f32_bits(&cb_i32, &[LUT_ENTRIES])?,
                GF32,
            ),
            (
                "nf_table",
                i32_tensor_as_f32_bits(&nf_table_vec, &[NF_TABLE_LEN])?,
                GF32,
            ),
            (
                "blk.0.ffn_gate_up_exps.tb_data",
                i32_tensor_as_f32_bits(&tb_data, &[tb_data.len()])?,
                GF32,
            ),
            (
                "blk.0.ffn_gate_up_exps.tb_index",
                i32_tensor_as_f32_bits(&tb_index, &[2, 2])?,
                GF32,
            ),
            (
                "blk.0.ffn_gate_up_exps.tb_scale",
                Tensor::from_vec(tb_scale, (2, 64), &Device::Cpu)?,
                GF32,
            ),
            (
                "blk.0.ffn_gate_up_exps.tb_rot_sign",
                Tensor::from_slice(&rot_sign, (cols,), &Device::Cpu)?,
                GF32,
            ),
            (
                "blk.0.ffn_gate_up_exps.tb_rot_q",
                Tensor::from_slice(&rot_q, (q_size, q_size), &Device::Cpu)?,
                GF32,
            ),
            (
                "blk.0.attn_q.nf_data",
                i32_tensor_as_f32_bits(&attn_nf, &[1, cols / 64, 16 + 64 * 4])?,
                GF32,
            ),
            (
                "blk.0.attn_q.nf_rot_sign",
                Tensor::from_slice(&rot_sign, (cols,), &Device::Cpu)?,
                GF32,
            ),
            (
                "blk.0.attn_q.nf_rot_q",
                Tensor::from_slice(&rot_q, (q_size, q_size), &Device::Cpu)?,
                GF32,
            ),
            (
                "blk.0.attn_q.corr_a",
                Tensor::from_vec(corr_a, (32, 2), &Device::Cpu)?.to_dtype(DType::F32)?,
                GF16,
            ),
            (
                "blk.0.attn_q.corr_b",
                Tensor::from_vec(corr_b, (2, cols), &Device::Cpu)?.to_dtype(DType::F32)?,
                GF16,
            ),
            (
                "output.nf_q4",
                i32_tensor_as_f32_bits(&head_q4, &[1, cols / 64, 16 + 64 * 4])?,
                GF32,
            ),
            (
                "output.nf_q3",
                i32_tensor_as_f32_bits(&head_q3, &[1, cols / 64, 16 + 64 * 3])?,
                GF32,
            ),
            (
                "output.nf_tail",
                i32_tensor_as_f32_bits(&head_tail, &[head_tail.len()])?,
                GF32,
            ),
            (
                "output.nf_tail_index",
                i32_tensor_as_f32_bits(&head_tail_index, &[2])?,
                GF32,
            ),
            (
                "output.nf_tail_scale",
                Tensor::from_vec(tail_scale, (32,), &Device::Cpu)?,
                GF32,
            ),
            (
                "output.nf_tail_codebook",
                i32_tensor_as_f32_bits(&cb_i32, &[LUT_ENTRIES])?,
                GF32,
            ),
            (
                "output.rest",
                Tensor::from_vec(head_rest, (4, cols), &Device::Cpu)?,
                GF32,
            ),
            (
                "output.nf_pos",
                i32_tensor_as_f32_bits(&nf_pos, &[100])?,
                GF32,
            ),
            (
                "output.nf_rot_sign",
                Tensor::from_slice(&rot_sign, (cols,), &Device::Cpu)?,
                GF32,
            ),
            (
                "output.nf_rot_q",
                Tensor::from_slice(&rot_q, (q_size, q_size), &Device::Cpu)?,
                GF32,
            ),
        ];
        write_synthetic_gguf(&path, &tensors)?;

        let archive = Arc::new(GgufArchive::open(&[path])?);
        assert!(is_neutrino_packed_gguf(&archive));
        let inner = Arc::new(GgufWeightSource::new(
            archive.clone(),
            &GgufBindingMap::new(),
            DType::F32,
        )?);
        let source = NeutrinoGgufWeightSource::new(inner, archive)?;

        let x_vec: Vec<f32> = (0..2 * cols)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.03)
            .collect();
        let x = Tensor::from_vec(x_vec, (2, cols), &Device::Cpu)?;

        // Check gate_proj and up_proj stacked experts
        for key in [
            "model.layers.0.mlp.experts.gate_proj",
            "model.layers.0.mlp.experts.up_proj",
        ] {
            let layer = source
                .load_linear(key, &Device::Cpu, Shard::default())?
                .expect("expert layer");
            let indices = Tensor::from_vec(vec![0u32, 1, 1, 0], (2, 2), &Device::Cpu)?;
            let y = layer.gather_forward_raw(&x, &indices)?;
            let deq = layer.dequantize_w()?;
            let y_vec: Vec<f32> = y.flatten_all()?.to_vec1()?;
            for tok in 0..2 {
                let x_tok = x.narrow(0, tok, 1)?;
                for slot in 0..2 {
                    let exp = [0usize, 1, 1, 0][tok * 2 + slot];
                    let w_exp = deq.narrow(0, exp, 1)?.squeeze(0)?;
                    let y_ref: Vec<f32> = x_tok.matmul(&w_exp.t()?)?.flatten_all()?.to_vec1()?;
                    let got = &y_vec[(tok * 2 + slot) * 32..(tok * 2 + slot + 1) * 32];
                    let d = y_ref
                        .iter()
                        .zip(got.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(d < 1e-3, "{key} tok={tok} slot={slot} diff={d}");
                }
            }
        }

        // Check NF attention projection
        let attn = source
            .load_linear(
                "model.layers.0.self_attn.q_proj",
                &Device::Cpu,
                Shard::default(),
            )?
            .expect("attn_q");
        let y_attn = attn.forward_raw(&x)?;
        let y_attn_ref = x.matmul(&attn.dequantize_w()?.t()?)?;
        let d_attn = (&y_attn - &y_attn_ref)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(d_attn < 1e-3, "attn_q diff={d_attn}");

        // Check tiered output head (NF4 + NF3 + trellis tail + unrotated rest)
        let head = source
            .load_linear("lm_head", &Device::Cpu, Shard::default())?
            .expect("lm_head");
        let y_head = head.forward_raw(&x)?;
        let y_head_ref = x.matmul(&head.dequantize_w()?.t()?)?;
        let d_head = (&y_head - &y_head_ref)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(d_head < 1e-3, "lm_head diff={d_head}");

        // Verify CUDA kernel parity against CPU for TB experts, NF attention, and tiered head
        #[cfg(feature = "cuda")]
        if let Ok(cuda) = Device::new_cuda(0) {
            let x_gpu = x.to_device(&cuda)?;
            let gate_gpu = source
                .load_linear(
                    "model.layers.0.mlp.experts.gate_proj",
                    &cuda,
                    Shard::default(),
                )?
                .expect("gate_gpu");
            let gate_cpu = source
                .load_linear(
                    "model.layers.0.mlp.experts.gate_proj",
                    &Device::Cpu,
                    Shard::default(),
                )?
                .expect("gate_cpu");
            let ids_cpu = Tensor::from_vec(vec![0u32, 1, 1, 0], (2, 2), &Device::Cpu)?;
            let yg_cpu = gate_cpu.gather_forward_raw(&x.reshape((2, 1, cols))?, &ids_cpu)?;
            let yg_gpu = gate_gpu
                .gather_forward_raw(&x_gpu.reshape((2, 1, cols))?, &ids_cpu.to_device(&cuda)?)?
                .to_device(&Device::Cpu)?;
            let dg = (&yg_cpu - &yg_gpu)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            assert!(dg < 1e-3, "CUDA vs CPU TB gate_proj diff={dg}");

            let attn_gpu = source
                .load_linear("model.layers.0.self_attn.q_proj", &cuda, Shard::default())?
                .expect("attn_gpu");
            let y_attn_gpu = attn_gpu.forward_raw(&x_gpu)?.to_device(&Device::Cpu)?;
            let da = (&y_attn - &y_attn_gpu)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            assert!(da < 1e-3, "CUDA vs CPU NF attn_q diff={da}");

            let head_gpu = source
                .load_linear("lm_head", &cuda, Shard::default())?
                .expect("head_gpu");
            let y_head_gpu = head_gpu.forward_raw(&x_gpu)?.to_device(&Device::Cpu)?;
            let dh = (&y_head - &y_head_gpu)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            assert!(dh < 1e-3, "CUDA vs CPU tiered lm_head diff={dh}");
        }

        // Verify Vulkan kernel parity against CPU for TB experts, NF attention, and tiered head
        if let Ok(vk) = Device::new_vulkan(0) {
            let x_gpu = x.to_device(&vk)?;
            let gate_gpu = source
                .load_linear(
                    "model.layers.0.mlp.experts.gate_proj",
                    &vk,
                    Shard::default(),
                )?
                .expect("gate_gpu");
            let gate_cpu = source
                .load_linear(
                    "model.layers.0.mlp.experts.gate_proj",
                    &Device::Cpu,
                    Shard::default(),
                )?
                .expect("gate_cpu");
            let ids_cpu = Tensor::from_vec(vec![0u32, 1, 1, 0], (2, 2), &Device::Cpu)?;
            let yg_cpu = gate_cpu.gather_forward_raw(&x.reshape((2, 1, cols))?, &ids_cpu)?;
            let yg_gpu = gate_gpu
                .gather_forward_raw(&x_gpu.reshape((2, 1, cols))?, &ids_cpu.to_device(&vk)?)?
                .to_device(&Device::Cpu)?;
            let dg = (&yg_cpu - &yg_gpu)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            assert!(dg < 1e-3, "Vulkan vs CPU TB gate_proj diff={dg}");

            let attn_gpu = source
                .load_linear("model.layers.0.self_attn.q_proj", &vk, Shard::default())?
                .expect("attn_gpu");
            let y_attn_gpu = attn_gpu.forward_raw(&x_gpu)?.to_device(&Device::Cpu)?;
            let da = (&y_attn - &y_attn_gpu)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            assert!(da < 1e-3, "Vulkan vs CPU NF attn_q diff={da}");

            // Also test prefill dequant+matmul path (M = 20 >= 16)
            let x_pre = Tensor::from_vec(
                (0..20 * cols)
                    .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
                    .collect(),
                (20, cols),
                &Device::Cpu,
            )?;
            let y_attn_pre_cpu = attn.forward_raw(&x_pre)?;
            let y_attn_pre_vk = attn_gpu
                .forward_raw(&x_pre.to_device(&vk)?)?
                .to_device(&Device::Cpu)?;
            let dap = (&y_attn_pre_cpu - &y_attn_pre_vk)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            // Prefill matmul uses Vulkan cooperative-matrix / tiled paths (~0.1% rel diff).
            assert!(dap < 5e-3, "Vulkan vs CPU NF attn_q prefill diff={dap}");

            let head_gpu = source
                .load_linear("lm_head", &vk, Shard::default())?
                .expect("head_gpu");
            let y_head_gpu = head_gpu.forward_raw(&x_gpu)?.to_device(&Device::Cpu)?;
            let dh = (&y_head - &y_head_gpu)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            assert!(dh < 1e-3, "Vulkan vs CPU tiered lm_head diff={dh}");
        }
        Ok(())
    }
}
