//! A device cache of the blocks QSA's decode keeps, for a K/V the GPU reads from host memory (`--pa-kv-on-host`): a
//! step's kept cells come from VRAM when an earlier step kept their block, from the host otherwise (filling it).
//! Consecutive steps keep most of the same blocks, so the bus carries a small share of what a gather would.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use inference_tensor::cuda_backend::CudaDType;
use inference_tensor::{DType, Device, Result, Tensor, TensorId};

use super::mapped::tensor_ptr;

const CELLS: usize = 4;
// a layer's slots, each one block of `CELLS` cells: 4,096 miss ~2% of a 32K decode's kept blocks
const SLOTS: usize = crate::paged_attention::QSA_BLOCK_CACHE_TOKENS / CELLS;
const WAYS: usize = 16;
const EMPTY: u32 = u32::MAX;

/// One layer's cache: K and V rows of `SLOTS` blocks, and their owners and last-kept steps.
pub struct QsaBlockCache {
    k: Tensor,
    v: Tensor,
    owner: Tensor,
    stamp: Tensor,
    clock: Tensor,
}

impl QsaBlockCache {
    // `(pages, heads, block_size, row)` caches
    fn new(key_cache: &Tensor, value_cache: &Tensor) -> Result<Self> {
        let device = key_cache.device();
        let slots = |cache: &Tensor| -> Result<Tensor> {
            let (_, heads, _, row) = cache.dims4()?;
            Tensor::zeros((SLOTS, heads, CELLS, row), cache.dtype(), device)
        };
        Ok(Self {
            k: slots(key_cache)?,
            v: slots(value_cache)?,
            owner: Tensor::from_vec(vec![EMPTY; SLOTS], SLOTS, &Device::Cpu)?.to_device(device)?,
            stamp: Tensor::zeros(SLOTS, DType::U32, device)?,
            clock: Tensor::zeros(1, DType::U32, device)?,
        })
    }

    fn stream(&self) -> Result<std::sync::Arc<inference_tensor::cuda::cudarc::driver::CudaStream>> {
        match self.owner.device() {
            Device::Cuda(cuda) => Ok(cuda.cuda_stream()),
            _ => inference_tensor::bail!("a QSA block cache lives on a CUDA device"),
        }
    }

    // Drops the blocks holding any written cell, whose contents changed.
    fn invalidate(&self, slot_mapping: &Tensor) -> Result<()> {
        let stream = self.stream()?;
        let n = slot_mapping.elem_count();
        let slots = slot_mapping.contiguous()?;
        let status = unsafe {
            super::ffi::qsa_cache_invalidate(
                tensor_ptr::<i64>(&slots, &stream)? as *const i64,
                int(n)?,
                tensor_ptr::<u32>(&self.owner, &stream)? as *mut u32,
                int(SLOTS / WAYS)?,
                stream.cu_stream() as i64,
            )
        };
        check(status, "qsa_cache_invalidate")
    }

    fn clear(&self) -> Result<()> {
        let stream = self.stream()?;
        let status = unsafe {
            super::ffi::qsa_cache_clear(
                tensor_ptr::<u32>(&self.owner, &stream)? as *mut u32,
                int(SLOTS)?,
                stream.cu_stream() as i64,
            )
        };
        check(status, "qsa_cache_clear")
    }
}

fn int(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(inference_tensor::Error::wrap)
}

fn check(status: i32, op: &str) -> Result<()> {
    if status != 0 {
        inference_tensor::bail!("{op} failed with status {status}");
    }
    Ok(())
}

fn registry() -> &'static Mutex<HashMap<TensorId, Weak<QsaBlockCache>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<TensorId, Weak<QsaBlockCache>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The block caches of a cache engine's layers, registered under their K caches until it drops.
pub struct QsaBlockCacheRegistration {
    caches: Vec<(TensorId, Arc<QsaBlockCache>)>,
}

/// A block cache for each of `layers`' `(K, V)` caches, which their gathers and writes find through the K cache.
pub fn register(layers: &[&(Tensor, Tensor)]) -> Result<QsaBlockCacheRegistration> {
    let caches = layers
        .iter()
        .map(|(k, v)| Ok((k.id(), Arc::new(QsaBlockCache::new(k, v)?))))
        .collect::<Result<Vec<_>>>()?;
    let mut map = registry()
        .lock()
        .map_err(|_| inference_tensor::Error::msg("QSA block cache registry poisoned"))?;
    for (id, cache) in &caches {
        map.insert(*id, Arc::downgrade(cache));
    }
    Ok(QsaBlockCacheRegistration { caches })
}

impl Drop for QsaBlockCacheRegistration {
    fn drop(&mut self) {
        if let Ok(mut map) = registry().lock() {
            for (id, _) in &self.caches {
                map.remove(id);
            }
        }
    }
}

/// The block cache of the layer whose K cache is `key_cache`, if it has one.
pub fn find(key_cache: &Tensor) -> Option<Arc<QsaBlockCache>> {
    registry()
        .lock()
        .ok()?
        .get(&key_cache.id())
        .and_then(Weak::upgrade)
}

/// After writing `slot_mapping`'s cells of `key_cache`'s layer: its cached blocks holding them drop out.
pub fn invalidate_written(key_cache: &Tensor, slot_mapping: &Tensor) -> Result<()> {
    match find(key_cache) {
        Some(cache) => cache.invalidate(slot_mapping),
        None => Ok(()),
    }
}

/// Empties every registered cache, after K/V pages were written whole (a prefix import).
pub fn clear_all() -> Result<()> {
    let caches = registry()
        .lock()
        .map_err(|_| inference_tensor::Error::msg("QSA block cache registry poisoned"))?
        .values()
        .filter_map(Weak::upgrade)
        .collect::<Vec<_>>();
    caches.iter().try_for_each(|cache| cache.clear())
}

// A CUDA tensor's first element as raw bytes, whatever its dtype.
fn any_ptr(
    tensor: &Tensor,
    stream: &inference_tensor::cuda::cudarc::driver::CudaStream,
) -> Result<u64> {
    fn typed<T: CudaDType>(
        t: &Tensor,
        s: &inference_tensor::cuda::cudarc::driver::CudaStream,
    ) -> Result<u64> {
        tensor_ptr::<T>(t, s)
    }
    match tensor.dtype() {
        DType::U8 => typed::<u8>(tensor, stream),
        DType::BF16 => typed::<half::bf16>(tensor, stream),
        DType::F16 => typed::<half::f16>(tensor, stream),
        DType::F32 => typed::<f32>(tensor, stream),
        DType::F8E4M3 => typed::<float8::F8E4M3>(tensor, stream),
        dtype => inference_tensor::bail!("a QSA block cache does not take {dtype:?} caches"),
    }
}

/// As [`super::qsa::qsa_gather_cells`] for a layer's K and V caches, through its block cache: `cells` `(rows, width)`
/// kept positions (`kept` of them a row) through `table` `(rows, table_width)`, into `blocks_per_row` pages a row.
pub fn gather_cells(
    key_cache: &Tensor,
    value_cache: &Tensor,
    table: &Tensor,
    cells: &Tensor,
    kept: &Tensor,
    blocks_per_row: usize,
    cache: &QsaBlockCache,
) -> Result<(Tensor, Tensor)> {
    let stream = cache.stream()?;
    let device = key_cache.device();
    let (table, cells, kept) = (table.contiguous()?, cells.contiguous()?, kept.contiguous()?);
    let (rows, width) = cells.dims2()?;
    let table_width = table.dim(1)?;
    let block_size = key_cache.dim(2)?;
    let groups = width.div_ceil(CELLS);
    let sets = SLOTS / WAYS;
    let slot_of = Tensor::zeros(rows * groups, DType::I32, device)?;
    let block_of = Tensor::zeros(rows * groups, DType::U32, device)?;
    let set_count = Tensor::zeros(sets, DType::U32, device)?;
    let set_items = Tensor::zeros(sets * WAYS, DType::U32, device)?;
    let status = unsafe {
        super::ffi::qsa_cache_plan(
            tensor_ptr::<u32>(&table, &stream)? as *const u32,
            tensor_ptr::<u32>(&cells, &stream)? as *const u32,
            tensor_ptr::<u32>(&kept, &stream)? as *const u32,
            tensor_ptr::<u32>(&cache.owner, &stream)? as *mut u32,
            tensor_ptr::<u32>(&cache.stamp, &stream)? as *mut u32,
            tensor_ptr::<u32>(&cache.clock, &stream)? as *mut u32,
            tensor_ptr::<i32>(&slot_of, &stream)? as *mut i32,
            tensor_ptr::<u32>(&block_of, &stream)? as *mut u32,
            tensor_ptr::<u32>(&set_count, &stream)? as *mut u32,
            tensor_ptr::<u32>(&set_items, &stream)? as *mut u32,
            int(rows)?,
            int(width)?,
            int(table_width)?,
            int(block_size)?,
            int(sets)?,
            stream.cu_stream() as i64,
        )
    };
    check(status, "qsa_cache_plan")?;
    let gather = |source: &Tensor, slots: &Tensor| -> Result<Tensor> {
        let (_, heads, block_size, row) = source.dims4()?;
        let out = Tensor::zeros(
            (rows * blocks_per_row, heads, block_size, row),
            source.dtype(),
            device,
        )?;
        let status = unsafe {
            super::ffi::qsa_gather_cells_cached(
                any_ptr(source, &stream)? as *const core::ffi::c_void,
                tensor_ptr::<u32>(&table, &stream)? as *const u32,
                tensor_ptr::<u32>(&cells, &stream)? as *const u32,
                any_ptr(&out, &stream)? as *mut core::ffi::c_void,
                tensor_ptr::<i32>(&slot_of, &stream)? as *const i32,
                any_ptr(slots, &stream)? as *mut core::ffi::c_void,
                int(rows)?,
                int(width)?,
                int(table_width)?,
                int(blocks_per_row)?,
                int(heads)?,
                int(block_size)?,
                int(row * source.dtype().size_in_bytes())?,
                stream.cu_stream() as i64,
            )
        };
        check(status, "qsa_gather_cells_cached")?;
        Ok(out)
    };
    Ok((gather(key_cache, &cache.k)?, gather(value_cache, &cache.v)?))
}
