use super::{MetalStorage, buffer_o, kernels};
use crate::{DType, Layout, Result, Shape};
use candle_metal_kernels::metal::ComputeCommandEncoder;
use objc2_metal::MTLSize;

struct Kernel {
    dim: usize,
    f16: &'static str,
    bf16: &'static str,
}

macro_rules! kernels {
    ($($dim:literal),+) => {
        [$(Kernel {
            dim: $dim,
            f16: concat!("attention_f16_", $dim),
            bf16: concat!("attention_bf16_", $dim),
        }),+]
    };
}

// the instantiations in attention.metal
const KERNELS: [Kernel; 8] = kernels![32, 64, 72, 80, 96, 128, 256, 512];
// the queries a threadgroup takes, by head size
const QUERIES: usize = 32;
const WIDE_QUERIES: usize = 8;
const WIDE: usize = 512;
// `RUNS` in attention.metal
const THREADS_PER_QUERY: usize = 4;

/// Scores to attend with: `q` (batch, heads, queries, dim) against `k` and `v` (batch, kv heads, keys, dim).
pub(crate) struct Attention<'a> {
    pub q: &'a Layout,
    pub k: (&'a MetalStorage, &'a Layout),
    pub v: (&'a MetalStorage, &'a Layout),
    /// Added to the scores, broadcast to (batch, heads, queries, keys).
    pub mask: Option<(&'a MetalStorage, &'a Layout)>,
    pub causal: bool,
    pub scale: f32,
}

// `AttentionParams` in attention.metal
#[repr(C)]
struct AttentionParams {
    heads: i32,
    groups: i32,
    queries: i32,
    keys: i32,
    scale: f32,
    q_strides: [u64; 3],
    k_strides: [u64; 3],
    v_strides: [u64; 3],
    mask_strides: [u64; 4],
}

fn strides<const N: usize>(layout: &Layout) -> [u64; N] {
    std::array::from_fn(|dim| layout.stride()[dim] as u64)
}

impl MetalStorage {
    /// Attention over more than one 16-bit query, summed in f32 and rounded once.
    pub(crate) fn attention(&self, attention: &Attention) -> Result<(Self, Shape)> {
        let Attention { q, k, v, mask, .. } = *attention;
        let (batch, heads, queries, dim) = q.shape().dims4()?;
        let (_, kv_heads, keys, _) = k.1.shape().dims4()?;
        let kernel = KERNELS.iter().find(|kernel| kernel.dim == dim);
        let name = match (self.dtype, kernel) {
            (DType::F16, Some(kernel)) => kernel.f16,
            (DType::BF16, Some(kernel)) => kernel.bf16,
            _ => crate::bail!(
                "no Metal attention kernel takes {:?} heads of {dim}",
                self.dtype
            ),
        };
        let shape = Shape::from((batch, heads, queries, dim));
        let dst = self
            .device
            .new_buffer_builder()
            .with_size_for(shape.elem_count(), self.dtype)
            .with_label("attention")
            .build()?;
        let params = AttentionParams {
            heads: heads as i32,
            groups: (heads / kv_heads) as i32,
            queries: queries as i32,
            keys: keys as i32,
            scale: attention.scale * std::f32::consts::LOG2_E,
            q_strides: strides(q),
            k_strides: strides(k.1),
            v_strides: strides(v.1),
            mask_strides: mask.map(|(_, l)| strides(l)).unwrap_or_default(),
        };
        let constants = [mask.is_some(), attention.causal && mask.is_none()];
        let pipeline = kernels::specialized_pipeline(&self.device.device, name, Some(constants))?;
        let tile = if dim == WIDE { WIDE_QUERIES } else { QUERIES };
        let guard = self.device.command_encoder()?;
        guard.set_label("attention");
        let encoder: &ComputeCommandEncoder = guard.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        for (index, input) in [(0, Some((self, q))), (1, Some(k)), (2, Some(v)), (5, mask)] {
            if let Some((storage, layout)) = input {
                let input = buffer_o(&storage.buffer, layout, self.dtype);
                encoder.set_input_buffer(index, Some(input.buffer), input.offset_in_bytes);
            }
        }
        encoder.set_output_buffer(3, Some(&dst), 0);
        encoder.set_bytes(4, &params);
        let groups = MTLSize {
            width: queries.div_ceil(tile),
            height: heads,
            depth: batch,
        };
        let group = MTLSize {
            width: tile * THREADS_PER_QUERY,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(groups, group);
        drop(guard);
        let out = Self::new(dst, self.device.clone(), shape.elem_count(), self.dtype);
        Ok((out, shape))
    }
}

#[cfg(test)]
mod tests {
    use super::super::rounding::{HALVES, half_steps_off};
    use super::KERNELS;
    use crate::nn::ops::{sdpa, softmax_last_dim};
    use crate::{D, DType, Device, Result, Tensor};

    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const BATCH: usize = 2;
    // one rounding, and the f32 arithmetic before it
    const LIMIT: f64 = 1.02;
    // f32's own error, mostly in the scores' exponents
    const FLOOR: f64 = 2e-5;
    const FAR: f32 = 32752.;

    crate::gpu_cases!(
        metal_cases,
        [
            attention_rounds_once_at_every_head_size,
            attention_over_many_keys_rounds_once,
            attention_reads_any_layout,
            a_query_that_sees_no_key_gets_zeros,
            empty_inputs_read_nothing
        ]
    );

    fn states(heads: usize, rows: usize, dim: usize) -> Result<Tensor> {
        Tensor::randn(0f32, 1.5, (BATCH, heads, rows, dim), &Device::Cpu)
    }

    fn scale(dim: usize) -> f32 {
        1. / (dim as f32).sqrt()
    }

    // softmax(q k^T scale + mask) v in f64
    fn exact(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let wide = |t: &Tensor| t.to_device(&Device::Cpu)?.to_dtype(DType::F64);
        let shared = |t: &Tensor| {
            wide(t)?
                .unsqueeze(2)?
                .repeat((1, 1, HEADS / KV_HEADS, 1, 1))?
                .flatten(1, 2)
        };
        let keys = shared(k)?.t()?.contiguous()?;
        let mut scores =
            (wide(q)?.contiguous()?.matmul(&keys)? * f64::from(scale(q.dim(D::Minus1)?)))?;
        if let Some(mask) = mask {
            scores = scores.broadcast_add(&wide(mask)?)?;
        }
        softmax_last_dim(&scores)?.matmul(&shared(v)?)
    }

    fn hiding(
        queries: usize,
        keys: usize,
        hidden: impl Fn(usize, usize) -> bool,
    ) -> Result<Tensor> {
        let bias: Vec<f32> = (0..queries * keys)
            .map(|at| {
                if hidden(at / keys, at % keys) {
                    f32::NEG_INFINITY
                } else {
                    0.
                }
            })
            .collect();
        Tensor::from_vec(bias, (1, 1, queries, keys), &Device::Cpu)
    }

    fn check(metal: &Device, dim: usize, queries: usize, keys: usize) -> Result<()> {
        let (q, k, v) = (
            states(HEADS, queries, dim)?,
            states(KV_HEADS, keys, dim)?,
            states(KV_HEADS, keys, dim)?,
        );
        let later = |query: usize, key: usize| key + queries > keys + query;
        let causal = hiding(queries, keys, later)?;
        let scattered = hiding(queries, keys, |query, key| {
            key != 0 && (query * 7 + key * 3) % 5 < 2
        })?;
        // finite biases, one of them half of what f16 holds, and heads apart
        let far = Tensor::from_vec(
            (0..keys)
                .map(|key| if key % 7 == 3 { -FAR } else { 0. })
                .collect(),
            keys,
            &Device::Cpu,
        )?;
        let near = Tensor::randn(0f32, 4., (BATCH, HEADS, queries, keys), &Device::Cpu)?;
        let biased = near.broadcast_add(&far)?;
        for (dtype, half_step) in HALVES {
            let on = |t: &Tensor| t.to_dtype(dtype)?.to_device(metal);
            // as the kernel reads them
            let biased = biased.to_dtype(dtype)?.to_dtype(DType::F32)?;
            let (q, k, v) = (on(&q)?, on(&k)?, on(&v)?);
            let biased = biased.broadcast_add(&scattered)?;
            // the mask of each case, and whether the kernel gets it as one or hides later keys itself
            let cases = [
                (None, false, false),
                (Some(&causal), true, false),
                (Some(&causal), false, true),
                (Some(&scattered), true, false),
                (Some(&biased), true, false),
            ];
            for (mask, passed, do_causal) in cases {
                let bias = mask
                    .filter(|_| passed)
                    .map(|mask| on(mask)?.broadcast_as((BATCH, HEADS, queries, keys)))
                    .transpose()?;
                let got = sdpa(&q, &k, &v, bias.as_ref(), do_causal, scale(dim), 1.)?;
                assert_eq!((got.dims(), got.dtype()), (q.dims(), dtype));
                let off = half_steps_off(&got, &exact(&q, &k, &v, mask)?, half_step, FLOOR)?;
                assert!(
                    off <= LIMIT,
                    "{dtype:?} heads of {dim}, {queries} over {keys}, masked {passed}, causal {do_causal}: \
                     {off} roundings"
                );
            }
        }
        Ok(())
    }

    fn attention_rounds_once_at_every_head_size() -> Result<()> {
        let metal = Device::new_metal(0)?;
        for kernel in &KERNELS {
            for (queries, keys) in [(2, 9), (33, 65), (64, 64)] {
                check(&metal, kernel.dim, queries, keys)?;
            }
        }
        Ok(())
    }

    fn attention_over_many_keys_rounds_once() -> Result<()> {
        let metal = Device::new_metal(0)?;
        for dim in [64, 256] {
            check(&metal, dim, 5, 8000)?;
        }
        Ok(())
    }

    fn attention_reads_any_layout() -> Result<()> {
        const DIM: usize = 64;
        const QUERIES: usize = 35;
        const KEYS: usize = 50;
        const DROPPED: usize = 3;
        let metal = Device::new_metal(0)?;
        for (dtype, half_step) in HALVES {
            let on = |t: Tensor| t.to_dtype(dtype)?.to_device(&metal);
            // token-major storage, from an offset
            let token_major = |heads: usize, rows: usize| {
                on(states(rows + DROPPED, heads, DIM)?)?
                    .narrow(1, DROPPED, rows)?
                    .transpose(1, 2)
            };
            let (q, k) = (token_major(HEADS, QUERIES)?, token_major(KV_HEADS, KEYS)?);
            // a cache with room to grow
            let v = on(states(KV_HEADS, KEYS + DROPPED, DIM)?)?.narrow(2, DROPPED, KEYS)?;
            let mask = Tensor::randn(0f32, 1., (KEYS + DROPPED, QUERIES), &Device::Cpu)?;
            let mask = on(mask)?.t()?.narrow(1, DROPPED, KEYS)?;
            let mask = mask.broadcast_as((BATCH, HEADS, QUERIES, KEYS))?;
            let got = sdpa(&q, &k, &v, Some(&mask), false, scale(DIM), 1.)?;
            let off = half_steps_off(&got, &exact(&q, &k, &v, Some(&mask))?, half_step, FLOOR)?;
            assert!(off <= LIMIT, "{dtype:?}: {off} roundings");
        }
        Ok(())
    }

    fn a_query_that_sees_no_key_gets_zeros() -> Result<()> {
        const DIM: usize = 64;
        const ROWS: usize = 40;
        const BLIND: usize = 33;
        let metal = Device::new_metal(0)?;
        let mask = hiding(ROWS, ROWS, |query, _| query == BLIND)?;
        for (dtype, _) in HALVES {
            let on = |t: Tensor| t.to_dtype(dtype)?.to_device(&metal);
            let k = on(states(KV_HEADS, ROWS, DIM)?)?;
            let mask = on(mask.clone())?.broadcast_as((BATCH, HEADS, ROWS, ROWS))?;
            let q = on(states(HEADS, ROWS, DIM)?)?;
            let got = sdpa(&q, &k, &k, Some(&mask), false, scale(DIM), 1.)?;
            let got = got.to_dtype(DType::F32)?.abs()?;
            let blind = got.narrow(2, BLIND, 1)?.max_all()?.to_scalar::<f32>()?;
            assert_eq!(blind, 0., "{dtype:?}");
            assert!(got.sum_all()?.to_scalar::<f32>()?.is_finite());
        }
        Ok(())
    }

    fn empty_inputs_read_nothing() -> Result<()> {
        const DIM: usize = 64;
        let metal = Device::new_metal(0)?;
        for dtype in [DType::F16, DType::BF16, DType::F32] {
            for (batch, queries, keys) in [(0, 3, 5), (2, 0, 5), (2, 3, 0), (2, 1, 0)] {
                let q = Tensor::ones((batch, HEADS, queries, DIM), dtype, &metal)?;
                let k = Tensor::ones((batch, KV_HEADS, keys, DIM), dtype, &metal)?;
                let got = sdpa(&q, &k, &k, None, false, scale(DIM), 1.)?;
                assert_eq!(got.dims(), q.dims());
                let got = got.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                assert!(
                    got.iter().all(|&x| x == 0.),
                    "{dtype:?} {queries} over {keys}"
                );
            }
        }
        Ok(())
    }
}
