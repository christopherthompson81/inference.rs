#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvCacheScales {
    pub k: f32,
    pub v: f32,
}

pub const DEFAULT_FP8_KV_CACHE_SCALES: KvCacheScales = KvCacheScales { k: 1.0, v: 1.0 };

/// Head sizes Metal's paged decode kernel is instantiated for.
pub const METAL_PAGED_HEAD_SIZES: [usize; 8] = [64, 80, 96, 112, 128, 192, 256, 512];

pub mod cpu;
pub mod kv_quant;

#[cfg(not(any(all(feature = "cuda", target_family = "unix"), feature = "metal")))]
pub use cpu::{
    copy_blocks, gather_kv_cache, gather_kv_cache_quant, kv_scale_update, paged_attention,
    reshape_and_cache,
};

#[cfg(all(feature = "cuda", target_family = "unix"))]
mod cuda;
#[cfg(all(feature = "cuda", target_family = "unix"))]
pub use cuda::*;
#[cfg(feature = "metal")]
mod metal;
#[cfg(feature = "metal")]
pub use metal::*;
// a GPU build's other devices run the shared module's kernels, which hand Vulkan tensors to its backend
#[cfg(any(all(feature = "cuda", target_family = "unix"), feature = "metal"))]
pub use by_device::{
    copy_blocks, gather_kv_cache, gather_kv_cache_quant, paged_attention, reshape_and_cache,
};

#[cfg(any(all(feature = "cuda", target_family = "unix"), feature = "metal"))]
mod by_device {
    use std::collections::HashMap;

    use inference_tensor::{DType, Result, Tensor};

    #[cfg(all(feature = "cuda", target_family = "unix"))]
    use crate::cuda as gpu;
    #[cfg(not(all(feature = "cuda", target_family = "unix")))]
    use crate::metal as gpu;

    fn on_gpu(cache: &Tensor) -> bool {
        cache.device().is_cuda() || cache.device().is_metal()
    }

    pub fn reshape_and_cache(
        key: &Tensor,
        value: &Tensor,
        k_scale: Option<&Tensor>,
        v_scale: Option<&Tensor>,
        key_cache: &Tensor,
        value_cache: &Tensor,
        slot_mapping: &Tensor,
    ) -> Result<()> {
        let write = if !on_gpu(key_cache) {
            crate::cpu::reshape_and_cache
        } else {
            gpu::reshape_and_cache
        };
        write(
            key,
            value,
            k_scale,
            v_scale,
            key_cache,
            value_cache,
            slot_mapping,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather_kv_cache(
        key_cache: &Tensor,
        value_cache: &Tensor,
        k_scale: Option<&Tensor>,
        v_scale: Option<&Tensor>,
        block_table: &Tensor,
        cu_seq_lens: &Tensor,
        num_tokens: usize,
        out_dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        let gather = if !on_gpu(key_cache) {
            crate::cpu::gather_kv_cache
        } else {
            gpu::gather_kv_cache
        };
        gather(
            key_cache,
            value_cache,
            k_scale,
            v_scale,
            block_table,
            cu_seq_lens,
            num_tokens,
            out_dtype,
        )
    }

    /// [`crate::cpu::gather_kv_cache_quant`] on the cache's device.
    pub fn gather_kv_cache_quant(
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_table: &Tensor,
        cu_seq_lens: &Tensor,
        num_tokens: usize,
        head_dim: usize,
        out_dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        let gather = if !on_gpu(key_cache) {
            crate::cpu::gather_kv_cache_quant
        } else {
            gpu::gather_kv_cache_quant
        };
        gather(
            key_cache,
            value_cache,
            block_table,
            cu_seq_lens,
            num_tokens,
            head_dim,
            out_dtype,
        )
    }

    pub fn copy_blocks(
        key_caches: Vec<&mut Tensor>,
        value_caches: Vec<&mut Tensor>,
        block_mapping: &HashMap<usize, Vec<usize>>,
    ) -> Result<()> {
        let cache_on_gpu = key_caches.first().is_some_and(|cache| on_gpu(cache));
        let copy = if !cache_on_gpu {
            crate::cpu::copy_blocks
        } else {
            gpu::copy_blocks
        };
        copy(key_caches, value_caches, block_mapping)
    }

    /// The Standard layout's paged decode, which on a CUDA build only Vulkan and CPU devices run.
    #[cfg(all(feature = "cuda", target_family = "unix"))]
    pub use crate::cpu::paged_attention;

    #[cfg(not(all(feature = "cuda", target_family = "unix")))]
    #[allow(clippy::too_many_arguments)]
    pub fn paged_attention(
        q: &Tensor,
        k_scale: Option<&Tensor>,
        v_scale: Option<&Tensor>,
        key_cache: &Tensor,
        value_cache: &Tensor,
        block_tables: &Tensor,
        context_lens: &Tensor,
        alibi_slopes: Option<&Tensor>,
        max_context_len: usize,
        softmax_scale: f32,
        softcapping: f32,
        sinks: Option<&Tensor>,
        sliding_window: Option<usize>,
    ) -> Result<Tensor> {
        let attend = if !on_gpu(key_cache) {
            crate::cpu::paged_attention
        } else {
            gpu::paged_attention
        };
        attend(
            q,
            k_scale,
            v_scale,
            key_cache,
            value_cache,
            block_tables,
            context_lens,
            alibi_slopes,
            max_context_len,
            softmax_scale,
            softcapping,
            sinks,
            sliding_window,
        )
    }
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use inference_tensor::{DType, Device, Result, Tensor};

    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_SIZE: usize = 64;
    const BLOCK_SIZE: usize = 8;
    const BLOCKS: usize = 4;
    const TOKENS: usize = 13;
    const F32_CHUNK: usize = 4;
    const TOLERANCE: f32 = 1e-4;

    // written to blocks 2 and 0 and read back through them
    fn paged_reads(device: &Device, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Vec<Vec<f32>>> {
        let on = |t: &Tensor| t.to_device(device);
        let key_cache = Tensor::zeros(
            (
                BLOCKS,
                KV_HEADS,
                HEAD_SIZE / F32_CHUNK,
                BLOCK_SIZE,
                F32_CHUNK,
            ),
            DType::F32,
            device,
        )?;
        let value_cache = Tensor::zeros(
            (BLOCKS, KV_HEADS, HEAD_SIZE, BLOCK_SIZE),
            DType::F32,
            device,
        )?;
        let slots = (0..TOKENS)
            .map(|t| [2, 0][t / BLOCK_SIZE] * BLOCK_SIZE as i64 + (t % BLOCK_SIZE) as i64)
            .collect::<Vec<_>>();
        let slots = Tensor::new(slots, device)?;
        crate::reshape_and_cache(
            &on(k)?,
            &on(v)?,
            None,
            None,
            &key_cache,
            &value_cache,
            &slots,
        )?;
        let table = Tensor::new(&[[2u32, 0]], device)?;
        let attended = crate::paged_attention(
            &on(q)?,
            None,
            None,
            &key_cache,
            &value_cache,
            &table,
            &Tensor::new(&[TOKENS as u32], device)?,
            None,
            TOKENS,
            1.0 / (HEAD_SIZE as f32).sqrt(),
            1.0,
            None,
            None,
        )?;
        let ends = Tensor::new(&[0u32, TOKENS as u32], device)?;
        let (k, v) = crate::gather_kv_cache(
            &key_cache,
            &value_cache,
            None,
            None,
            &table,
            &ends,
            TOKENS,
            DType::F32,
        )?;
        [attended, k, v]
            .iter()
            .map(|t| t.flatten_all()?.to_vec1::<f32>())
            .collect()
    }

    #[test]
    fn each_device_runs_its_own_kernels_and_they_agree() -> Result<()> {
        let rand = |shape| Tensor::randn(0f32, 1f32, shape, &Device::Cpu);
        let q = rand((1, HEADS, HEAD_SIZE))?;
        let k = rand((TOKENS, KV_HEADS, HEAD_SIZE))?;
        let v = rand((TOKENS, KV_HEADS, HEAD_SIZE))?;
        let cpu = paged_reads(&Device::Cpu, &q, &k, &v)?;
        let metal = paged_reads(&Device::new_metal(0)?, &q, &k, &v)?;
        for (cpu, metal) in cpu.iter().flatten().zip(metal.iter().flatten()) {
            assert!(
                (cpu - metal).abs() < TOLERANCE,
                "{cpu} on the CPU, {metal} on Metal"
            );
        }
        assert_eq!(cpu[1], k.flatten_all()?.to_vec1::<f32>()?);
        assert_eq!(cpu[2], v.flatten_all()?.to_vec1::<f32>()?);
        Ok(())
    }
}
