//! A device cache of the blocks QSA's decode keeps, for a K/V a discrete Vulkan GPU reads from host memory
//! (`--pa-kv-on-host`), as `cuda::qsa_cache` on CUDA: a step's kept cells come from VRAM when an earlier step kept
//! their block, from the host otherwise (filling it).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use inference_tensor::vulkan::QsaBlockSlots;
use inference_tensor::{Result, Tensor, TensorId};

// a layer's slots, each one block of four cells, as CUDA's
const SLOTS: usize = super::QSA_BLOCK_CACHE_TOKENS / 4;

fn registry() -> &'static Mutex<HashMap<TensorId, Weak<QsaBlockSlots>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<TensorId, Weak<QsaBlockSlots>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The block caches of a cache engine's layers, registered under their K caches until it drops.
pub struct Registration {
    caches: Vec<(TensorId, Arc<QsaBlockSlots>)>,
}

/// A block cache for each of `layers`' `(K, V)` caches, which their gathers and writes find through the K cache.
pub fn register(layers: &[&(Tensor, Tensor)]) -> Result<Registration> {
    let caches = layers
        .iter()
        .map(|(k, v)| Ok((k.id(), Arc::new(QsaBlockSlots::new(k, v, SLOTS)?))))
        .collect::<Result<Vec<_>>>()?;
    let mut map = registry()
        .lock()
        .map_err(|_| inference_tensor::Error::msg("QSA block cache registry poisoned"))?;
    for (id, cache) in &caches {
        map.insert(*id, Arc::downgrade(cache));
    }
    Ok(Registration { caches })
}

impl Drop for Registration {
    fn drop(&mut self) {
        if let Ok(mut map) = registry().lock() {
            for (id, _) in &self.caches {
                map.remove(id);
            }
        }
    }
}

/// The block cache of the layer whose K cache is `key_cache`, if it has one.
pub fn find(key_cache: &Tensor) -> Option<Arc<QsaBlockSlots>> {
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
