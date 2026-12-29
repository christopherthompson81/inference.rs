//! The quantized paged KV cache's row formats: per 32-value group, `bits` bits a value and one f16 scale; or NVFP4,
//! per 16 values one E4M3 scale and E2M1 codes (the format Qwen4 is trained for).

/// Values sharing one scale and one Hadamard rotation.
pub const GROUP: usize = 32;
pub const MIN_BITS: u32 = 2;
pub const MAX_BITS: u32 = 8;
// a row's head dim must make its byte length a multiple of 4, which the attention loader addresses rows in
pub const HEAD_DIM_MULTIPLE: usize = 64;
const SCALE_BYTES: usize = 2;
// keeps an all-zero group's scale positive
const MIN_SCALE: f32 = 1e-10;

/// Bytes one head's row of `head_dim` values takes at `bits` bits.
pub fn row_bytes(head_dim: usize, bits: u32) -> usize {
    head_dim * bits as usize / 8 + head_dim / GROUP * SCALE_BYTES
}

/// The bit width of a quantized row of `row_bytes` bytes holding `head_dim` values, if it is one.
pub fn bits_of(row_bytes: usize, head_dim: usize) -> Option<u32> {
    if head_dim == 0 || !head_dim.is_multiple_of(HEAD_DIM_MULTIPLE) {
        return None;
    }
    let data = row_bytes.checked_sub(head_dim / GROUP * SCALE_BYTES)?;
    let bits = u32::try_from(data * 8 / head_dim).ok()?;
    ((MIN_BITS..=MAX_BITS).contains(&bits) && row_bytes == self::row_bytes(head_dim, bits))
        .then_some(bits)
}

// One group per rotation: with a scale per group of 32, a wider rotation spreads an outlier channel into every group's
// scale, which cost a dense model 15% perplexity at 4-bit K and 5x at 3-bit (kv_cache_quant_investigation.md, Run 6)
const ROTATION: usize = GROUP;

/// The Hadamard rotation width of K rows, which Q is rotated by too.
pub fn k_rotation(_head_dim: usize) -> usize {
    ROTATION
}

/// The Hadamard rotation width of V rows, which the attention output is rotated back by.
pub fn v_rotation(_head_dim: usize) -> usize {
    ROTATION
}

/// The normalized Hadamard transform over each `GROUP` values of `x`, as the kernels rotate rows (its own inverse).
pub fn hadamard_groups(x: &mut [f32]) {
    let norm = (GROUP as f32).sqrt().recip();
    for g in x.as_chunks_mut::<GROUP>().0 {
        let mut s = 1;
        while s < GROUP {
            for i in (0..GROUP).filter(|i| i & s == 0) {
                let (a, b) = (g[i], g[i | s]);
                g[i] = a + b;
                g[i | s] = a - b;
            }
            s <<= 1;
        }
        g.iter_mut().for_each(|v| *v *= norm);
    }
}

/// One row of `values` (a multiple of `GROUP`) at `bits`, rotated and quantized into `row` as the cache stores it; the
/// CPU counterpart of the write kernels.
pub fn quantize_row(values: &[f32], bits: u32, row: &mut [u8]) {
    let mut rotated = values.to_vec();
    hadamard_groups(&mut rotated);
    let width = bits as usize;
    let mid = (1u32 << (bits - 1)) as f32;
    let qmax = (1i32 << bits) - 1;
    let data = values.len() * width / 8;
    row[..data].fill(0);
    for (g, group) in rotated.as_chunks::<GROUP>().0.iter().enumerate() {
        let scale = group
            .iter()
            .fold(0f32, |m, x| m.max(x.abs()))
            .max(MIN_SCALE);
        for (k, &x) in group.iter().enumerate() {
            let q = ((x / scale).mul_add(mid, mid).floor() as i32).clamp(0, qmax) as u16;
            let bit = (g * GROUP + k) * width;
            let (byte, shift) = (bit / 8, bit % 8);
            row[byte] |= (q << shift) as u8;
            if shift + width > 8 {
                row[byte + 1] |= (q >> (8 - shift)) as u8;
            }
        }
        row[data + SCALE_BYTES * g..data + SCALE_BYTES * (g + 1)]
            .copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
    }
}

/// The values a row of `out.len()` at `bits` holds, still rotated.
pub fn dequantize_row(row: &[u8], bits: u32, out: &mut [f32]) {
    let width = bits as usize;
    let mid = (1u32 << (bits - 1)) as f32;
    let mask = (1u16 << bits) - 1;
    let data = out.len() * width / 8;
    for (d, o) in out.iter_mut().enumerate() {
        let bit = d * width;
        let (byte, shift) = (bit / 8, bit % 8);
        let mut q = u16::from(row[byte]) >> shift;
        if shift + width > 8 {
            q |= u16::from(row[byte + 1]) << (8 - shift);
        }
        let at = data + SCALE_BYTES * (d / GROUP);
        let scale = half::f16::from_le_bytes([row[at], row[at + 1]]).to_f32();
        *o = (f32::from(q & mask) + 0.5 - mid) / mid * scale;
    }
}

/// Average bytes a value takes at `bits` bits, scales included.
pub fn bytes_per_value(bits: u32) -> f64 {
    (2 * bits + 1) as f64 / 16.0
}

/// The `bits` an NVFP4 cache reports wherever a quantized cache's width is passed (attention's `KvBits`, the kernels'
/// `k_bits`/`v_bits`): no uniform width has it.
pub const NVFP4_BITS: u32 = 16;
const _: () = assert!(NVFP4_BITS == inference_tensor::vulkan::NVFP4_KV_BITS);
/// Values sharing one NVFP4 scale.
pub const NVFP4_GROUP: usize = 16;
/// An NVFP4 cache's element type: its bytes as 16-bit units, so a row the length of a q4 row is told apart by type.
pub const NVFP4_CACHE_DTYPE: inference_tensor::DType = inference_tensor::DType::I16;
const FP4_MIN_SCALE: f32 = 1.0 / 512.0;
const FP4_MAX_SCALE: f32 = 448.0;
// an E4M3 NaN, the scale of a group holding a NaN or an infinity
const FP4_NAN_SCALE: u8 = 0x7F;
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
// |x| against these multiples of the scale, alternately > and >=, gives the code rounded to nearest even
const E2M1_MIDPOINTS: [(f32, bool); 7] = [
    (0.25, false),
    (0.75, true),
    (1.25, false),
    (1.75, true),
    (2.5, false),
    (3.5, true),
    (5.0, false),
];

/// Whether `dtype` is a quantized cache's element type: u8 rows of a uniform width, or NVFP4 rows.
pub fn is_quant_cache(dtype: inference_tensor::DType) -> bool {
    matches!(dtype, inference_tensor::DType::U8 | NVFP4_CACHE_DTYPE)
}

/// Bytes one head's NVFP4 row of `head_dim` values takes: the codes, then a scale byte a group.
pub fn nvfp4_row_bytes(head_dim: usize) -> usize {
    head_dim / 2 + head_dim / NVFP4_GROUP
}

/// The `bits` of a quantized cache whose rows are `row_len` elements of `dtype` long for `head_dim` values: a uniform
/// width for u8 rows, [`NVFP4_BITS`] for [`NVFP4_CACHE_DTYPE`] ones.
pub fn cache_bits(dtype: inference_tensor::DType, row_len: usize, head_dim: usize) -> Option<u32> {
    match dtype {
        inference_tensor::DType::U8 => bits_of(row_len, head_dim),
        NVFP4_CACHE_DTYPE => (head_dim.is_multiple_of(HEAD_DIM_MULTIPLE)
            && row_len * 2 == nvfp4_row_bytes(head_dim))
        .then_some(NVFP4_BITS),
        _ => None,
    }
}

/// One NVFP4 row of `values` (a multiple of 16), as the cache stores it; the CPU reference of the write kernel.
pub fn nvfp4_quantize(values: &[f32]) -> Vec<u8> {
    let groups = values.len() / NVFP4_GROUP;
    let mut row = vec![0u8; nvfp4_row_bytes(values.len())];
    for g in 0..groups {
        let group: Vec<f32> = values[g * NVFP4_GROUP..(g + 1) * NVFP4_GROUP]
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect();
        let amax = group
            .iter()
            .map(|v| if v.is_nan() { f32::INFINITY } else { v.abs() })
            .fold(0.0f32, f32::max);
        let clamped = (amax * (1.0 / 6.0)).clamp(FP4_MIN_SCALE, FP4_MAX_SCALE);
        let rounded = float8::F8E4M3::from_f32(clamped);
        let s = rounded.to_f32();
        for (i, &v) in group.iter().enumerate() {
            let a = v.abs();
            let code = E2M1_MIDPOINTS
                .iter()
                .filter(|&&(m, ge)| if ge { a >= m * s } else { a > m * s })
                .count() as u8
                | (u8::from(v.is_sign_negative()) << 3);
            row[g * NVFP4_GROUP / 2 + i / 2] |= code << (4 * (i % 2));
        }
        row[values.len() / 2 + g] = if amax.is_infinite() {
            FP4_NAN_SCALE
        } else {
            rounded.to_bits()
        };
    }
    row
}

/// The values an NVFP4 row of `head_dim` holds.
pub fn nvfp4_dequantize(row: &[u8], head_dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; head_dim];
    nvfp4_dequantize_into(row, &mut out);
    out
}

/// The values an NVFP4 row of `out.len()` holds, into `out`.
pub fn nvfp4_dequantize_into(row: &[u8], out: &mut [f32]) {
    let head_dim = out.len();
    for (i, o) in out.iter_mut().enumerate() {
        let code = (row[i / 2] >> (4 * (i % 2))) & 0xF;
        let value = E2M1[usize::from(code & 7)];
        let s = float8::F8E4M3::from_bits(row[head_dim / 2 + i / NVFP4_GROUP]).to_f32();
        *o = if code & 8 != 0 { -value * s } else { value * s };
    }
}

// NVFP4 rows hold K and V as they are; every other width holds them rotated
pub(crate) fn rotated(bits: u32) -> bool {
    bits != NVFP4_BITS
}

/// A quantized cache pair's shape, `[blocks, kv_heads, block_size, row]`, and its rows' widths.
pub(crate) struct QuantGeom {
    pub(crate) kv_heads: usize,
    pub(crate) head_size: usize,
    pub(crate) block_size: usize,
    pub(crate) k_bits: u32,
    pub(crate) v_bits: u32,
    // bytes
    pub(crate) k_row: usize,
    pub(crate) v_row: usize,
}

impl QuantGeom {
    pub(crate) fn of(
        key_cache: &inference_tensor::Tensor,
        value_cache: &inference_tensor::Tensor,
        head_size: usize,
    ) -> inference_tensor::Result<Self> {
        let (blocks, kv_heads, block_size, k_len) = key_cache.dims4()?;
        let (v_blocks, v_heads, v_block_size, v_len) = value_cache.dims4()?;
        if (blocks, kv_heads, block_size) != (v_blocks, v_heads, v_block_size)
            || key_cache.dtype() != value_cache.dtype()
        {
            inference_tensor::bail!(
                "shape mismatch key_cache {:?} and value_cache {:?}",
                key_cache.shape(),
                value_cache.shape()
            );
        }
        let bits = |cache: &inference_tensor::Tensor, len| {
            cache_bits(cache.dtype(), len, head_size).ok_or_else(|| {
                inference_tensor::Error::msg(format!(
                    "a {:?} cache's rows {:?} hold no {head_size}-value quantized row",
                    cache.dtype(),
                    cache.shape()
                ))
            })
        };
        let unit = key_cache.dtype().size_in_bytes();
        Ok(Self {
            kv_heads,
            head_size,
            block_size,
            k_bits: bits(key_cache, k_len)?,
            v_bits: bits(value_cache, v_len)?,
            k_row: k_len * unit,
            v_row: v_len * unit,
        })
    }

    // the cache row (in rows) of `head`'s position `t` in `block`
    pub(crate) fn row(&self, block: usize, head: usize, t: usize) -> usize {
        (block * self.kv_heads + head) * self.block_size + t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_lengths_round_trip_to_their_bit_width() {
        for head_dim in [64, 128, 256, 512] {
            for bits in MIN_BITS..=MAX_BITS {
                let bytes = row_bytes(head_dim, bits);
                assert_eq!(bytes % 4, 0, "{head_dim} at {bits} bits");
                assert_eq!(bits_of(bytes, head_dim), Some(bits));
                assert_eq!(bytes as f64, bytes_per_value(bits) * head_dim as f64);
            }
        }
        assert_eq!(bits_of(row_bytes(96, 4), 96), None);
        assert_eq!(bits_of(128 * 2, 128), None);
    }

    // an NVFP4 row is a q4 row's length; only its element type tells them apart
    #[test]
    fn nvfp4_rows_are_told_apart_from_q4_by_type() {
        for head_dim in [64, 128, 256, 512] {
            let bytes = nvfp4_row_bytes(head_dim);
            assert_eq!(bytes, row_bytes(head_dim, 4));
            assert_eq!(
                cache_bits(NVFP4_CACHE_DTYPE, bytes / 2, head_dim),
                Some(NVFP4_BITS)
            );
            assert_eq!(
                cache_bits(inference_tensor::DType::U8, bytes, head_dim),
                Some(4)
            );
        }
    }

    // the reference's grid: every E2M1 value times a scale comes back exactly, ties go to the even code, and an
    // all-zero group keeps the smallest scale
    #[test]
    fn nvfp4_rounds_to_nearest_even_on_its_grid() {
        let mut values = vec![0f32; NVFP4_GROUP];
        for (i, v) in E2M1.iter().enumerate() {
            values[i] = *v;
            values[i + 8] = -*v;
        }
        let row = nvfp4_quantize(&values);
        assert_eq!(nvfp4_dequantize(&row, NVFP4_GROUP), values);
        // scale 1 (amax 6): 0.25 and 0.75 are ties, to codes 0 and 2 (values 0 and 1)
        let mut ties = vec![0f32; NVFP4_GROUP];
        ties[0] = 6.0;
        ties[1] = 0.25;
        ties[2] = 0.75;
        ties[3] = 2.5;
        let back = nvfp4_dequantize(&nvfp4_quantize(&ties), NVFP4_GROUP);
        assert_eq!(&back[..4], &[6.0, 0.0, 1.0, 2.0]);
        let zeros = nvfp4_quantize(&[0f32; NVFP4_GROUP]);
        assert_eq!(
            zeros[NVFP4_GROUP / 2],
            float8::F8E4M3::from_f32(FP4_MIN_SCALE).to_bits()
        );
    }
}
