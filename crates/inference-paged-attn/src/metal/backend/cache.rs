use std::{collections::HashMap, iter::zip};

use inference_tensor::{
    CpuStorage, Device, Layout, MetalDevice, MetalStorage, Result, Storage, Tensor, WithDType,
    backend::BackendStorage,
};

use crate::metal::kernels;

pub fn copy_blocks(
    key_caches: Vec<&mut Tensor>,
    value_caches: Vec<&mut Tensor>,
    block_mapping: &HashMap<usize, Vec<usize>>,
) -> Result<()> {
    if key_caches.len() != value_caches.len() {
        inference_tensor::bail!("copy_blocks requires the same number of key and value caches");
    }
    let pairs = block_mapping
        .iter()
        .flat_map(|(&src, dsts)| dsts.iter().map(move |&dst| [src, dst]))
        .collect::<Vec<_>>();
    let (Some(first), Some(last_block)) = (key_caches.first(), pairs.iter().flatten().max()) else {
        return Ok(());
    };
    let (cache_dev, dtype) = (first.device().clone(), first.dtype());
    let dev = cache_dev.as_metal_device()?;

    for cache in key_caches.iter().chain(&value_caches) {
        if !cache_dev.same_device(cache.device()) || cache.dtype() != dtype {
            inference_tensor::bail!("copy_blocks caches must share one device and dtype");
        }
        if !cache.is_contiguous() {
            inference_tensor::bail!("copy_blocks caches must be contiguous");
        }
        if *last_block >= cache.dim(0)? {
            inference_tensor::bail!(
                "copy_blocks block {last_block} is out of bounds for a cache of {:?}",
                cache.shape()
            );
        }
    }

    let block_mapping = pairs
        .iter()
        .flatten()
        .map(|&block| i64::try_from(block))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let block_mapping = dev.new_buffer_with_data(&block_mapping)?;
    let kernels = kernels::Kernels::new();

    for (key_cache, value_cache) in zip(&key_caches, &value_caches) {
        let numel_per_block_key = i32::try_from(key_cache.elem_count() / key_cache.dim(0)?)?;
        let numel_per_block_value = i32::try_from(value_cache.elem_count() / value_cache.dim(0)?)?;
        if numel_per_block_key == 0 && numel_per_block_value == 0 {
            continue;
        }

        let (key_storage, key_layout) = key_cache.storage_and_layout();
        let (value_storage, value_layout) = value_cache.storage_and_layout();
        let (Storage::Metal(key_storage), Storage::Metal(value_storage)) =
            (&*key_storage, &*value_storage)
        else {
            unreachable!()
        };

        let encoder = dev.command_encoder()?;
        encoder.set_label("copy-blocks");

        kernels::call_copy_blocks(
            dev.device(),
            &encoder,
            &kernels,
            dtype,
            key_storage.buffer(),
            key_layout.start_offset() * dtype.size_in_bytes(),
            value_storage.buffer(),
            value_layout.start_offset() * dtype.size_in_bytes(),
            &block_mapping,
            0,
            pairs.len(),
            numel_per_block_key,
            numel_per_block_value,
        )
        .map_err(inference_tensor::Error::wrap)?;
    }

    Ok(())
}

// `dst` REALLY should be &mut. That's the only reason this is unsafe.
/// # Safety
/// `dst` is the only shared reference and upholds the `&mut` aliasing guarantee.
pub unsafe fn swap_blocks(
    src: Tensor,
    dst: &Tensor,
    block_mapping: HashMap<usize, usize>,
) -> Result<()> {
    let block_size_in_bytes = src.dtype().size_in_bytes() * src.dims()[0];
    if src.device().location() != dst.device().location() {
        inference_tensor::bail!(
            "Tensors must be on the same device to copy, got locations {:?} (src) and {:?} (dst).",
            src.device().location(),
            dst.device().location()
        );
    }
    match (src.device(), dst.device()) {
        (Device::Metal(src_dev), Device::Metal(_)) => {
            let (src_storage, src_layout) = src.storage_and_layout();
            let (dst_storage, dst_layout) = dst.storage_and_layout();
            assert!(matches!(&*src_storage, Storage::Metal(_)));
            assert!(matches!(&*dst_storage, Storage::Metal(_)));
            let Storage::Metal(src_storage) = &*src_storage else {
                unreachable!()
            };
            let Storage::Metal(dst_storage) = &*dst_storage else {
                unreachable!()
            };

            for (src_block_number, dst_block_number) in block_mapping {
                // We copy by bytes
                let src_offset = src_block_number * block_size_in_bytes
                    + src_layout.start_offset() * src_storage.dtype().size_in_bytes();
                let dst_offset = dst_block_number * block_size_in_bytes
                    + dst_layout.start_offset() * dst_storage.dtype().size_in_bytes();

                let mut blit = src_dev.blit_command_encoder()?;
                blit.set_label("swap-blocks-gpu-gpu");
                let length = src_layout.shape().elem_count() * src_storage.dtype().size_in_bytes();
                blit.copy_from_buffer(
                    src_storage.buffer(),
                    src_offset,
                    dst_storage.buffer(),
                    dst_offset,
                    length,
                );
            }
        }
        (Device::Cpu, Device::Metal(dev)) => {
            let (src_storage, src_layout) = src.storage_and_layout();
            let (dst_storage, dst_layout) = dst.storage_and_layout();
            assert!(matches!(&*src_storage, Storage::Cpu(_)));
            assert!(matches!(&*dst_storage, Storage::Metal(_)));
            let Storage::Cpu(src_storage) = &*src_storage else {
                unreachable!()
            };
            let Storage::Metal(dst_storage) = &*dst_storage else {
                unreachable!()
            };

            fn swap_thunk<SRCT: WithDType>(
                src_slice: &[SRCT],
                src_layout: &Layout,
                dst_storage: &MetalStorage,
                dst_layout: &Layout,
                dev: &MetalDevice,
                block_size_in_bytes: usize,
                block_mapping: HashMap<usize, usize>,
            ) -> Result<()> {
                for (src_block_number, dst_block_number) in block_mapping {
                    let src_offset = src_block_number * block_size_in_bytes
                        + src_layout.start_offset() * SRCT::DTYPE.size_in_bytes();
                    let dst_offset = dst_block_number * block_size_in_bytes
                        + dst_layout.start_offset() * dst_storage.dtype().size_in_bytes();
                    // We copy by bytes
                    let src_buffer = dev.new_buffer_with_data(
                        &src_slice[src_offset..src_offset + block_size_in_bytes],
                    )?;

                    let mut blit = dev.blit_command_encoder()?;
                    blit.set_label("swap-blocks-cpu-gpu");
                    let length = src_layout.shape().elem_count() * SRCT::DTYPE.size_in_bytes();
                    blit.copy_from_buffer(
                        &src_buffer,
                        src_offset,
                        dst_storage.buffer(),
                        dst_offset,
                        length,
                    );
                }
                Ok(())
            }

            match src_storage {
                CpuStorage::BF16(s) => swap_thunk(
                    s,
                    src_layout,
                    dst_storage,
                    dst_layout,
                    dev,
                    block_size_in_bytes,
                    block_mapping,
                )?,
                CpuStorage::F16(s) => swap_thunk(
                    s,
                    src_layout,
                    dst_storage,
                    dst_layout,
                    dev,
                    block_size_in_bytes,
                    block_mapping,
                )?,
                CpuStorage::F32(s) => swap_thunk(
                    s,
                    src_layout,
                    dst_storage,
                    dst_layout,
                    dev,
                    block_size_in_bytes,
                    block_mapping,
                )?,
                _ => inference_tensor::bail!("expected bf16, f16, or f32 for cpu<>gpu swap-blocks"),
            }
        }
        (src, dst) => {
            inference_tensor::bail!(
                "Tensors must be on either the GPU or CPU to swap, got {src:?} (src) and {dst:?} (dst)."
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use float8::F8E4M3;
    use half::{bf16, f16};
    use inference_tensor::{DType, Device, IndexOp, Result, Tensor, WithDType};

    use super::copy_blocks;

    const LAYERS: usize = 3;
    const FIRST_BLOCK: usize = 2;
    const BLOCKS: usize = 7;
    const POOL_BLOCKS: usize = FIRST_BLOCK + BLOCKS + 1;
    // odd, so neighbouring blocks differ, and small enough that every bit pattern is finite
    const BYTE_PATTERNS: usize = 119;
    const HALF_PATTERNS: usize = 31_741;

    // blocks 0 and 4 of every layer stay as they were
    fn mapping() -> HashMap<usize, Vec<usize>> {
        HashMap::from([(3, vec![5, 1]), (2, vec![6])])
    }

    // each layer a view into one pool, as the windowed pool's are
    fn layers(pool: &Tensor) -> Result<Vec<Tensor>> {
        (0..LAYERS)
            .map(|layer| pool.i(layer)?.narrow(0, FIRST_BLOCK, BLOCKS))
            .collect()
    }

    type CopyBlocks =
        fn(Vec<&mut Tensor>, Vec<&mut Tensor>, &HashMap<usize, Vec<usize>>) -> Result<()>;

    fn copy_in_pools(copy: CopyBlocks, keys: &Tensor, values: &Tensor) -> Result<()> {
        let (mut keys, mut values) = (layers(keys)?, layers(values)?);
        copy(
            keys.iter_mut().collect(),
            values.iter_mut().collect(),
            &mapping(),
        )
    }

    // the CPU copies the elements' ids, exact in f32, so one reference serves dtypes its cache does not take
    fn matches_the_cpu<T: WithDType>(
        key_block: usize,
        value_block: usize,
        elem: impl Fn(usize) -> T,
        bits: impl Fn(T) -> u32,
    ) -> Result<()> {
        let metal = Device::new_metal(0)?;
        let what = format!("{:?}, blocks of {key_block} and {value_block}", T::DTYPE);
        let ids = |block: usize, first: usize| {
            let count = LAYERS * POOL_BLOCKS * block;
            let ids = (first..first + count).map(|id| id as f32).collect();
            Tensor::from_vec(ids, (LAYERS, POOL_BLOCKS, block), &Device::Cpu)
        };
        let to_metal = |ids: &Tensor| {
            let elems = ids.flatten_all()?.to_vec1::<f32>()?;
            let elems = elems.iter().map(|&id| elem(id as usize)).collect();
            Tensor::from_vec(elems, ids.shape(), &metal)
        };
        let (key_ids, value_ids) = (ids(key_block, 0)?, ids(value_block, 1)?);
        let (keys, values) = (to_metal(&key_ids)?, to_metal(&value_ids)?);
        copy_in_pools(crate::cpu::copy_blocks, &key_ids, &value_ids)?;
        copy_in_pools(copy_blocks, &keys, &values)?;
        for (side, got, want) in [("key", keys, key_ids), ("value", values, value_ids)] {
            for layer in 0..LAYERS {
                for block in 0..POOL_BLOCKS {
                    let got = got.i((layer, block))?.to_vec1::<T>()?;
                    let want = want.i((layer, block))?.to_vec1::<f32>()?;
                    let wrong = got
                        .iter()
                        .zip(&want)
                        .filter(|&(&got, &id)| bits(got) != bits(elem(id as usize)))
                        .count();
                    assert_eq!(
                        wrong, 0,
                        "{what}: wrong {side} elements in layer {layer}, pool block {block}"
                    );
                }
            }
        }
        Ok(())
    }

    // under a threadgroup's threads, and over them without being a multiple
    const SMALL_BLOCK: usize = 24;
    const LARGE_BLOCK: usize = 2176;

    fn each_block_size(check: impl Fn(usize, usize) -> Result<()>) -> Result<()> {
        for (key_block, value_block) in [
            (SMALL_BLOCK, SMALL_BLOCK),
            (LARGE_BLOCK, LARGE_BLOCK),
            (SMALL_BLOCK, LARGE_BLOCK),
            (LARGE_BLOCK, SMALL_BLOCK),
        ] {
            check(key_block, value_block)?;
        }
        Ok(())
    }

    fn f32_copies_match_the_cpu() -> Result<()> {
        each_block_size(|k, v| matches_the_cpu(k, v, |id| id as f32, f32::to_bits))
    }

    fn f16_copies_match_the_cpu() -> Result<()> {
        let elem = |id| f16::from_bits((id % HALF_PATTERNS) as u16);
        each_block_size(|k, v| matches_the_cpu(k, v, elem, |x| u32::from(x.to_bits())))
    }

    fn bf16_copies_match_the_cpu() -> Result<()> {
        let elem = |id| bf16::from_bits((id % HALF_PATTERNS) as u16);
        each_block_size(|k, v| matches_the_cpu(k, v, elem, |x| u32::from(x.to_bits())))
    }

    fn u8_copies_match_the_cpu() -> Result<()> {
        each_block_size(|k, v| matches_the_cpu(k, v, |id| (id % BYTE_PATTERNS) as u8, u32::from))
    }

    fn f8e4m3_copies_match_the_cpu() -> Result<()> {
        let elem = |id| F8E4M3::from_bits((id % BYTE_PATTERNS) as u8);
        each_block_size(|k, v| matches_the_cpu(k, v, elem, |x| u32::from(x.to_bits())))
    }

    fn nothing_to_copy_leaves_the_caches() -> Result<()> {
        let metal = Device::new_metal(0)?;
        let mut key = Tensor::arange(0f32, 12., &metal)?.reshape((3, 4))?;
        let mut value = key.copy()?;
        for mapping in [HashMap::new(), HashMap::from([(1, vec![])])] {
            copy_blocks(vec![&mut key], vec![&mut value], &mapping)?;
        }
        copy_blocks(vec![], vec![], &HashMap::from([(0, vec![1])]))?;
        let want = (0..12).map(|x| x as f32).collect::<Vec<_>>();
        assert_eq!(key.flatten_all()?.to_vec1::<f32>()?, want);
        assert_eq!(value.flatten_all()?.to_vec1::<f32>()?, want);
        Ok(())
    }

    fn caches_the_kernel_would_misread_are_refused() -> Result<()> {
        let metal = Device::new_metal(0)?;
        let cache = |shape: (usize, usize), dtype| Tensor::zeros(shape, dtype, &metal);
        let f32_cache = || cache((4, 6), DType::F32);
        let copy = HashMap::from([(0, vec![1])]);
        for (why, keys, values, mapping) in [
            (
                "source out of range",
                vec![f32_cache()?],
                vec![f32_cache()?],
                HashMap::from([(4, vec![1])]),
            ),
            (
                "destination out of range",
                vec![f32_cache()?],
                vec![f32_cache()?],
                HashMap::from([(0, vec![1, 4])]),
            ),
            (
                "fewer value blocks",
                vec![f32_cache()?],
                vec![cache((2, 6), DType::F32)?],
                HashMap::from([(0, vec![2])]),
            ),
            (
                "not contiguous",
                vec![cache((6, 4), DType::F32)?.t()?],
                vec![f32_cache()?],
                copy.clone(),
            ),
            (
                "dtypes differ",
                vec![f32_cache()?],
                vec![cache((4, 6), DType::F16)?],
                copy.clone(),
            ),
            (
                "a later layer's dtype",
                vec![f32_cache()?, cache((4, 6), DType::F16)?],
                vec![f32_cache()?, f32_cache()?],
                copy.clone(),
            ),
            (
                "a layer without values",
                vec![f32_cache()?, f32_cache()?],
                vec![f32_cache()?],
                copy.clone(),
            ),
            (
                "on the CPU",
                vec![f32_cache()?],
                vec![f32_cache()?.to_device(&Device::Cpu)?],
                copy.clone(),
            ),
            (
                "no kernel for the dtype",
                vec![cache((4, 6), DType::I64)?],
                vec![cache((4, 6), DType::I64)?],
                copy.clone(),
            ),
        ] {
            let (mut keys, mut values) = (keys, values);
            let copied = copy_blocks(
                keys.iter_mut().collect(),
                values.iter_mut().collect(),
                &mapping,
            );
            assert!(copied.is_err(), "{why}");
        }
        Ok(())
    }

    inference_tensor::gpu_cases!(
        metal_copy_blocks_cases,
        [
            f32_copies_match_the_cpu,
            f16_copies_match_the_cpu,
            bf16_copies_match_the_cpu,
            u8_copies_match_the_cpu,
            f8e4m3_copies_match_the_cpu,
            nothing_to_copy_leaves_the_caches,
            caches_the_kernel_would_misread_are_refused,
        ]
    );
}
