use std::{collections::HashMap, iter::zip};

use inference_tensor::{Result, Storage, Tensor};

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
