//! `comfy_quant` W3A8 / W4A8 / W5A8 / W6A8 packed-weight codec and 256-channel signed Hadamard
//! (`ConvRot`) rotation used by `AtomicChat/MAGI-2-W3A8` and sibling quantized releases.
//!
//! Storage contract (matching `comfy_kitchen.tensor.w4a8_packed` and `w4a8_int8`):
//! - `qdata`: `I8` `[N, K * bits / 8]` stored as bit planes:
//!   - 3 bits: `K/4`-byte 2-bit low plane (LSB-first) + `K/8`-byte 1-bit high plane
//!   - 4 bits: `K/2`-byte 4-bit nibble plane (even col = low nibble)
//!   - 5 bits: `K/2`-byte 4-bit low plane + `K/8`-byte 1-bit high plane
//!   - 6 bits: `K/2`-byte 4-bit low plane + `K/4`-byte 2-bit high plane
//! - `weight_s_rel`: `F8_E4M3` (or `F32`) `[N, K / group_size]` per-group relative scale
//! - `weight_s_channel`: `F32` `[N]` per-output-row channel scale
//! - `weight_codebook`: `F32` `[8]` (3-bit) or `[16]` (4-bit), omitted for uniform 5/6-bit
//! - `comfy_quant`: `U8` UTF-8 JSON `{"format": "w3a8_int8", "group_size": 16, "convrot_groupsize": 256, ...}`

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use inference_tensor::{DType, Device, Result, Tensor};
use serde::Deserialize;

/// Frozen 8-level Lloyd-Max codebook for 3-bit rotated Gaussian weights (`_FIXED_LUT8`).
pub const FIXED_LUT8: [f32; 8] = [
    -0.923_975, -0.594_572, -0.336_347, -0.109_145, 0.109_145, 0.336_347, 0.594_572, 0.923_975,
];

/// Frozen 16-level Lloyd-Max codebook for 4-bit rotated Gaussian weights (`_FIXED_LUT`).
pub const FIXED_LUT16: [f32; 16] = [
    -0.980_602, -0.794_529, -0.638_165, -0.500_986, -0.377_321, -0.263_187, -0.155_210, -0.050_720,
    0.052_541, 0.156_985, 0.265_284, 0.379_533, 0.502_636, 0.638_953, 0.794_876, 0.980_671,
];

/// MAGI-2's signed 4x4 Hadamard base matrix `H_4` (symmetric and orthogonal: `H_4^2 = 4 I`).
const H4: [[f32; 4]; 4] = [
    [1.0, 1.0, 1.0, -1.0],
    [1.0, 1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0, 1.0],
];

/// Parsed `comfy_quant` metadata tensor JSON.
#[derive(Clone, Debug, Deserialize)]
pub struct ComfyQuantMeta {
    pub format: String,
    #[serde(default = "default_group_size")]
    pub group_size: usize,
    #[serde(default)]
    pub convrot_groupsize: usize,
    #[serde(default)]
    pub num_experts: Option<usize>,
}

fn default_group_size() -> usize {
    16
}

impl ComfyQuantMeta {
    pub fn bits(&self) -> Result<usize> {
        match self.format.as_str() {
            "w3a8_int8" => Ok(3),
            "w4a8_int8" | "asym_w4a8_int8" | "prog_w24_int8" => Ok(4),
            "w5a8_int8" => Ok(5),
            "w6a8_int8" => Ok(6),
            other => inference_tensor::bail!("unsupported MAGI-2 comfy_quant format `{other}`"),
        }
    }

    pub fn is_uniform(&self) -> Result<bool> {
        Ok(matches!(self.bits()?, 5 | 6))
    }
}

/// Build the normalized Kronecker power `H_4^{\otimes p} / sqrt(size)` for any power-of-4 `size`.
pub fn build_hadamard_matrix(size: usize) -> Result<Vec<f32>> {
    if size == 0 || !size.is_power_of_two() || size.trailing_zeros() % 2 != 0 {
        inference_tensor::bail!("ConvRot Hadamard size must be a power of 4, got {size}");
    }
    let mut mat = vec![1.0f32];
    let mut cur = 1usize;
    while cur < size {
        let next = cur * 4;
        let mut out = vec![0.0f32; next * next];
        for r in 0..cur {
            for c in 0..cur {
                let v = mat[r * cur + c];
                for hr in 0..4 {
                    for hc in 0..4 {
                        out[(r * 4 + hr) * next + (c * 4 + hc)] = v * H4[hr][hc];
                    }
                }
            }
        }
        mat = out;
        cur = next;
    }
    let inv_sqrt = 1.0f32 / (size as f32).sqrt();
    for v in &mut mat {
        *v *= inv_sqrt;
    }
    Ok(mat)
}

type HadamardCache = Mutex<HashMap<(String, usize, DType), Tensor>>;

/// Cached normalized Hadamard matrix `[size, size]` on `(device_location, size, dtype)`.
pub fn hadamard_tensor(size: usize, dtype: DType, device: &Device) -> Result<Tensor> {
    static CACHE: OnceLock<HadamardCache> = OnceLock::new();
    let key = (format!("{device:?}"), size, dtype);
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(t) = cache.lock().unwrap().get(&key) {
        return Ok(t.clone());
    }
    let data = build_hadamard_matrix(size)?;
    let t = Tensor::from_vec(data, (size, size), device)?.to_dtype(dtype)?;
    cache.lock().unwrap().insert(key, t.clone());
    Ok(t)
}

/// Apply grouped signed Hadamard rotation `(..., K) -> (..., K)` in blocks of `size` along the last dim.
/// Because `H` is symmetric and orthogonal (`H^T = H`, `H^2 = I`), the same transform maps both
/// forward and inverse between the rotated and unrotated bases.
pub fn rotate_groups(x: &Tensor, size: usize) -> Result<Tensor> {
    if size == 0 {
        return Ok(x.clone());
    }
    let dims = x.dims();
    let last = *dims
        .last()
        .ok_or_else(|| inference_tensor::Error::Msg("rotate_groups: empty tensor".into()))?;
    if !last.is_multiple_of(size) {
        inference_tensor::bail!("rotate_groups: last dim {last} is not a multiple of {size}");
    }
    let lead: usize = dims[..dims.len() - 1].iter().product();
    let groups = lead * (last / size);
    let h = hadamard_tensor(size, x.dtype(), x.device())?;
    let flat = x.contiguous()?.reshape((groups, size))?;
    flat.matmul(&h)?.reshape(dims)
}

/// Pack unsigned codes `[n_rows, k]` (`0..(1 << bits)`) into `comfy_kitchen` bit-plane bytes `[n_rows, k * bits / 8]`.
pub fn pack_codes_cpu(codes: &[u8], n_rows: usize, k: usize, bits: usize) -> Result<Vec<u8>> {
    if codes.len() != n_rows * k {
        inference_tensor::bail!(
            "pack_codes_cpu: expected {} codes, got {}",
            n_rows * k,
            codes.len()
        );
    }
    if !(k * bits).is_multiple_of(8) {
        inference_tensor::bail!("pack_codes_cpu: k={k} * bits={bits} is not byte-aligned");
    }
    let row_bytes = k * bits / 8;
    let mut out = vec![0u8; n_rows * row_bytes];
    for r in 0..n_rows {
        let src = &codes[r * k..(r + 1) * k];
        let dst = &mut out[r * row_bytes..(r + 1) * row_bytes];
        match bits {
            3 => {
                let p0 = k / 4;
                for c in 0..k {
                    let code = src[c] & 0x7;
                    dst[c / 4] |= (code & 0x3) << (2 * (c % 4));
                    dst[p0 + c / 8] |= ((code >> 2) & 0x1) << (c % 8);
                }
            }
            4 => {
                for c in 0..k {
                    let code = src[c] & 0xF;
                    dst[c / 2] |= code << (4 * (c % 2));
                }
            }
            5 => {
                let p0 = k / 2;
                for c in 0..k {
                    let code = src[c] & 0x1F;
                    dst[c / 2] |= (code & 0xF) << (4 * (c % 2));
                    dst[p0 + c / 8] |= ((code >> 4) & 0x1) << (c % 8);
                }
            }
            6 => {
                let p0 = k / 2;
                for c in 0..k {
                    let code = src[c] & 0x3F;
                    dst[c / 2] |= (code & 0xF) << (4 * (c % 2));
                    dst[p0 + c / 4] |= ((code >> 4) & 0x3) << (2 * (c % 4));
                }
            }
            _ => inference_tensor::bail!("unsupported pack_codes bits: {bits}"),
        }
    }
    Ok(out)
}

/// Unpack `comfy_kitchen` bit-plane bytes `[n_rows, k * bits / 8]` into unsigned codes `[n_rows, k]`.
pub fn unpack_codes_cpu(packed: &[u8], n_rows: usize, k: usize, bits: usize) -> Result<Vec<u8>> {
    let row_bytes = k * bits / 8;
    if packed.len() != n_rows * row_bytes {
        inference_tensor::bail!(
            "unpack_codes_cpu: expected {} bytes for [{n_rows}, {k}] @ {bits}-bit, got {}",
            n_rows * row_bytes,
            packed.len()
        );
    }
    let mut codes = vec![0u8; n_rows * k];
    for r in 0..n_rows {
        let src = &packed[r * row_bytes..(r + 1) * row_bytes];
        let dst = &mut codes[r * k..(r + 1) * k];
        match bits {
            3 => {
                let p0 = k / 4;
                for (c, slot) in dst.iter_mut().enumerate() {
                    let lo = (src[c / 4] >> (2 * (c % 4))) & 0x3;
                    let hi = (src[p0 + c / 8] >> (c % 8)) & 0x1;
                    *slot = lo | (hi << 2);
                }
            }
            4 => {
                for (c, slot) in dst.iter_mut().enumerate() {
                    *slot = (src[c / 2] >> (4 * (c % 2))) & 0xF;
                }
            }
            5 => {
                let p0 = k / 2;
                for (c, slot) in dst.iter_mut().enumerate() {
                    let lo = (src[c / 2] >> (4 * (c % 2))) & 0xF;
                    let hi = (src[p0 + c / 8] >> (c % 8)) & 0x1;
                    *slot = lo | (hi << 4);
                }
            }
            6 => {
                let p0 = k / 2;
                for (c, slot) in dst.iter_mut().enumerate() {
                    let lo = (src[c / 2] >> (4 * (c % 2))) & 0xF;
                    let hi = (src[p0 + c / 4] >> (2 * (c % 4))) & 0x3;
                    *slot = lo | (hi << 4);
                }
            }
            _ => inference_tensor::bail!("unsupported unpack_codes bits: {bits}"),
        }
    }
    Ok(codes)
}

/// Dequantize packed `w{3,4,5,6}a8_int8` weight `[n_rows, k]` in the **rotated** basis on CPU.
///
/// Matches `comfy_kitchen.backends.eager.w4a8_int8._grid_levels`:
/// `level = round(codebook[code] * s_rel).clamp(-127.0, 127.0)`
/// `w_rot = level * s_channel`
#[allow(clippy::too_many_arguments)]
pub fn dequantize_rotated_cpu(
    packed_bytes: &[u8],
    s_rel: &[f32],
    s_channel: &[f32],
    codebook: Option<&[f32]>,
    n_rows: usize,
    k: usize,
    group_size: usize,
    bits: usize,
) -> Result<Vec<f32>> {
    if !k.is_multiple_of(group_size) {
        inference_tensor::bail!(
            "dequantize_rotated_cpu: k={k} not divisible by group_size={group_size}"
        );
    }
    let n_groups = k / group_size;
    if s_rel.len() != n_rows * n_groups || s_channel.len() != n_rows {
        inference_tensor::bail!(
            "dequantize_rotated_cpu: scale shape mismatch (s_rel={}, s_channel={}, expected {} and {})",
            s_rel.len(),
            s_channel.len(),
            n_rows * n_groups,
            n_rows
        );
    }
    let codes = unpack_codes_cpu(packed_bytes, n_rows, k, bits)?;
    let uniform = matches!(bits, 5 | 6);
    let uniform_table: Vec<f32> = if uniform {
        let top: i32 = if bits == 5 { 15 } else { 31 };
        (-top..=top).map(|v| v as f32).collect()
    } else {
        Vec::new()
    };
    let table: &[f32] = if uniform {
        &uniform_table
    } else if let Some(cb) = codebook {
        cb
    } else if bits == 3 {
        &FIXED_LUT8
    } else {
        &FIXED_LUT16
    };

    let mut out = vec![0.0f32; n_rows * k];
    for r in 0..n_rows {
        let sc = s_channel[r];
        let row_codes = &codes[r * k..(r + 1) * k];
        let row_sr = &s_rel[r * n_groups..(r + 1) * n_groups];
        let row_out = &mut out[r * k..(r + 1) * k];
        for (g, &sr) in row_sr.iter().enumerate().take(n_groups) {
            let base = g * group_size;
            for j in 0..group_size {
                let raw_code = row_codes[base + j] as usize;
                let idx = if uniform {
                    raw_code.saturating_sub(1).min(table.len() - 1)
                } else {
                    raw_code.min(table.len() - 1)
                };
                let level = (table[idx] * sr).round().clamp(-127.0, 127.0);
                row_out[base + j] = level * sc;
            }
        }
    }
    Ok(out)
}

/// Dequantize a `w{3,4,5,6}a8_int8` weight tensor into `[n_rows, k]` on `device` in `out_dtype`.
/// If `apply_inv_rotation` is true, also applies the inverse `ConvRot` Hadamard transform to the weight;
/// if false, leaves the weight in the rotated basis so callers can rotate activations once instead.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_weight_tensor(
    packed_bytes: &[u8],
    s_rel: &[f32],
    s_channel: &[f32],
    codebook: Option<&[f32]>,
    n_rows: usize,
    k: usize,
    meta: &ComfyQuantMeta,
    apply_inv_rotation: bool,
    out_dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let bits = meta.bits()?;
    let w_rot = dequantize_rotated_cpu(
        packed_bytes,
        s_rel,
        s_channel,
        codebook,
        n_rows,
        k,
        meta.group_size,
        bits,
    )?;
    let t = Tensor::from_vec(w_rot, (n_rows, k), device)?.to_dtype(out_dtype)?;
    if apply_inv_rotation && meta.convrot_groupsize > 0 {
        rotate_groups(&t, meta.convrot_groupsize)
    } else {
        Ok(t)
    }
}

/// A bias-free MAGI-2 linear weight that may be either plain (`BF16`/`F32`) or `comfy_quant` rotated.
///
/// For quantized weights with `convrot_groupsize > 0`, the weight is kept in the rotated basis and
/// inputs are rotated once with `H_256` before the matmul (`(x @ H) @ W_rot^T == x @ (W_rot @ H)^T`),
/// avoiding rotating huge weight matrices.
#[derive(Clone)]
pub struct Magi2Linear {
    pub weight: Tensor,
    pub convrot_groupsize: usize,
    pub num_modality: usize,
    pub out_features: usize,
    pub in_features: usize,
}

impl Magi2Linear {
    pub fn from_weight(
        weight: Tensor,
        num_modality: usize,
        convrot_groupsize: usize,
    ) -> Result<Self> {
        let (total_out, in_features) = weight.dims2()?;
        if num_modality == 0 || !total_out.is_multiple_of(num_modality) {
            inference_tensor::bail!(
                "Magi2Linear: total_out={total_out} not divisible by num_modality={num_modality}"
            );
        }
        Ok(Self {
            weight,
            convrot_groupsize,
            num_modality,
            out_features: total_out / num_modality,
            in_features,
        })
    }

    /// Forward for `[rows, in_features]` -> `[rows, out_features]`.
    /// When `num_modality > 1`, `sizes` gives the contiguous row counts per modality.
    pub fn forward(&self, x: &Tensor, sizes: &[usize]) -> Result<Tensor> {
        let x = if x.dtype() != self.weight.dtype() {
            x.to_dtype(self.weight.dtype())?
        } else {
            x.clone()
        };
        let x = if self.convrot_groupsize > 0 {
            rotate_groups(&x, self.convrot_groupsize)?
        } else {
            x
        };
        if self.num_modality == 1 {
            return x.matmul(&self.weight.t()?);
        }
        let mut parts = Vec::with_capacity(self.num_modality);
        let mut offset = 0usize;
        for (m, &sz) in sizes.iter().enumerate() {
            if sz == 0 {
                continue;
            }
            let x_slice = x.narrow(0, offset, sz)?;
            let w_slice = self
                .weight
                .narrow(0, m * self.out_features, self.out_features)?;
            parts.push(x_slice.matmul(&w_slice.t()?)?);
            offset += sz;
        }
        if parts.is_empty() {
            Tensor::zeros((0, self.out_features), x.dtype(), x.device())
        } else if parts.len() == 1 {
            Ok(parts.remove(0))
        } else {
            let refs: Vec<&Tensor> = parts.iter().collect();
            Tensor::cat(&refs, 0)
        }
    }
}
