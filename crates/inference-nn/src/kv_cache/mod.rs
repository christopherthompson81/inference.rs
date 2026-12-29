use std::sync::{Arc, Mutex, MutexGuard};

use inference_tensor::{Result, Tensor};

use crate::get_mut_arcmutex;

/// Set to `1` to keep a CPU KV cache in f32 rather than the default f16.
pub const CPU_KV_F32_ENV: &str = "INFERENCE_RS_CPU_KV_F32";

// Recurrent state slots reserved past serving capacity for CUDA graph padding rows.
pub const RECURRENT_GRAPH_PAD_SLOTS: usize = 1;
/// Prefixes whose recurrent snapshot and drafter state stay on the GPU when a host prefix store holds the rest: a hit
/// past them restores from the store, and each one held costs a recurrent state slot and a drafter window of VRAM.
pub const HOST_BACKED_GPU_PREFIXES: usize = 2;

/// Live slots and retained prefixes of a drafter's windowed pool beside a recurrent pool of `recurrent_capacity` slots
/// serving `serving_capacity` sequences: a prefix restore needs the target's GDN snapshot too, and those share that pool.
pub fn windowed_kv_capacities(
    serving_capacity: usize,
    recurrent_capacity: usize,
    prefix_cache_capacity: usize,
) -> (usize, usize) {
    let snapshots = recurrent_capacity.saturating_sub(RECURRENT_GRAPH_PAD_SLOTS);
    (
        serving_capacity.saturating_add(RECURRENT_GRAPH_PAD_SLOTS),
        prefix_cache_capacity.min(snapshots),
    )
}

/// Checkpoint slots for `retained_prefixes`, one past them for the restore staged before it commits.
pub fn windowed_kv_checkpoint_capacity(retained_prefixes: usize) -> Result<usize> {
    if retained_prefixes == 0 {
        return Ok(0);
    }
    retained_prefixes
        .checked_add(1)
        .ok_or_else(|| inference_tensor::Error::msg("DFlash prefix checkpoint capacity overflow"))
}

/// Every window a drafter's pool holds for `serving_capacity` sequences beside `recurrent_capacity` recurrent slots.
pub fn windowed_kv_slots(
    serving_capacity: usize,
    recurrent_capacity: usize,
    prefix_cache_capacity: usize,
) -> usize {
    let (live, retained) =
        windowed_kv_capacities(serving_capacity, recurrent_capacity, prefix_cache_capacity);
    live.saturating_add(retained.saturating_add(usize::from(retained > 0)))
}

mod dsv4_cache;
mod full_cache;
mod hybrid_cache;
mod rotating_cache;
mod single_cache;

pub use dsv4_cache::{
    Dsv4CompressorPool, Dsv4CsaStream, Dsv4HcaStream, Dsv4LayerKind, Dsv4LayerState,
};
pub use full_cache::{EitherCache, LayerCaches};
#[cfg(feature = "cuda")]
pub use hybrid_cache::GDN_PENDING_KEY_BANK_COUNT;
#[cfg(feature = "cuda")]
pub use hybrid_cache::RecurrentCheckpointStateSnapshot;
pub use hybrid_cache::{
    AuxiliaryRecurrent, GdnDeferredStatePool, GdnDeferredStateSpec, GdnPendingTransitionPool,
    GdnPendingTransitionSpec,
};
pub use hybrid_cache::{
    HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentCapturePoint,
    RecurrentLayerConfig, RecurrentSnapshotSlot, RecurrentSnapshotState, RecurrentStateLayout,
    RecurrentStatePool, RecurrentStateSnapshot, RecurrentStateSpec, recurrent_pool_capacity,
};
pub use rotating_cache::{RotatingCache, RotatingCacheSnapshot};
pub use single_cache::{SingleCache, SingleCacheSnapshot};

/// An auxiliary prefix state on the host (a DFlash windowed KV checkpoint): its pages,
/// `[layers, pages, kv heads, page size, head dim]`, and positions.
#[derive(Clone, Debug)]
pub struct PagedAuxiliaryPrefixData {
    pub key: Tensor,
    pub value: Tensor,
    pub origin_pos: usize,
    pub valid_start_pos: usize,
    pub next_committed_pos: usize,
}

pub trait PagedAuxiliaryPrefixState: std::any::Any + Send + Sync {
    fn as_any(&self) -> &dyn std::any::Any;
    fn bytes(&self) -> usize;
}

#[derive(Debug, Clone)]
pub enum KvCache {
    Normal { k: SingleCache, v: SingleCache },
    Rotating { k: RotatingCache, v: RotatingCache },
    Shared { owner: usize },
}

#[derive(Debug, Clone)]
pub enum KvCacheSnapshot {
    Normal {
        k: SingleCacheSnapshot,
        v: SingleCacheSnapshot,
    },
    Rotating {
        k: RotatingCacheSnapshot,
        v: RotatingCacheSnapshot,
    },
    Shared {
        owner: usize,
    },
}

pub fn cpu_kv_f16() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // only worth it where the native fp16 attention kernels exist; elsewhere f16 KV would
        // push attention onto the scalar convert fallback and lose to plain f32
        #[cfg(target_arch = "x86_64")]
        let fast = std::arch::is_x86_feature_detected!("avx512f")
            || (std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c"));
        #[cfg(target_arch = "aarch64")]
        let fast = std::arch::is_aarch64_feature_detected!("fp16")
            && std::arch::is_aarch64_feature_detected!("fhm");
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let fast = false;
        let on = fast
            && !inference_tensor::quantized::cpu_exact()
            && std::env::var(CPU_KV_F32_ENV).map_or(true, |v| v == "0");
        if on {
            tracing::info!("Using f16 KV cache on CPU (set INFERENCE_RS_CPU_KV_F32=1 for f32).");
        }
        on
    })
}

impl KvCache {
    pub fn new_normal(dim: usize, max_seq_len: usize, capacity_seq_len: usize) -> Self {
        let k = SingleCache::new(dim, max_seq_len, capacity_seq_len);
        let v = SingleCache::new(dim, max_seq_len, capacity_seq_len);
        Self::Normal { k, v }
    }

    pub fn new_rotating(dim: usize, sliding_window: usize, capacity_seq_len: usize) -> Self {
        let k = RotatingCache::new(dim, sliding_window, capacity_seq_len);
        let v = RotatingCache::new(dim, sliding_window, capacity_seq_len);
        Self::Rotating { k, v }
    }

    pub fn new_shared(owner: usize) -> Self {
        Self::Shared { owner }
    }

    pub fn k(&self) -> Result<Option<Tensor>> {
        match self {
            Self::Normal { k, .. } => k.current_data(),
            Self::Rotating { k, .. } => k.current_data(),
            Self::Shared { .. } => Ok(None),
        }
    }

    pub fn v(&self) -> Result<Option<Tensor>> {
        match self {
            Self::Normal { v, .. } => v.current_data(),
            Self::Rotating { v, .. } => v.current_data(),
            Self::Shared { .. } => Ok(None),
        }
    }

    /// Return the K tensor from the last `append()` call.
    ///
    /// For Normal caches this is identical to `k()`. For Rotating caches it
    /// returns the full (retained + new) tensor that `append()` produced,
    /// which during prefill may be larger than the internal sliding-window
    /// buffer returned by `k()`.  Shared KV layers must use this instead of
    /// `k()` so they see the same K/V the donor used for its own attention.
    pub fn appended_k(&self) -> Result<Option<Tensor>> {
        match self {
            Self::Normal { k, .. } => k.current_data(),
            Self::Rotating { k, .. } => Ok(k.last_append_result().cloned()),
            Self::Shared { .. } => Ok(None),
        }
    }

    /// Same as [`appended_k`](Self::appended_k) but for the V tensor.
    pub fn appended_v(&self) -> Result<Option<Tensor>> {
        match self {
            Self::Normal { v, .. } => v.current_data(),
            Self::Rotating { v, .. } => Ok(v.last_append_result().cloned()),
            Self::Shared { .. } => Ok(None),
        }
    }

    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        // Metal fast-path: fuse the K and V slice_set calls into one kernel.
        // Skip if inputs aren't already contiguous; the slow path will fix that.
        #[cfg(feature = "metal")]
        if k.device().is_metal() && k.is_contiguous() && v.is_contiguous() {
            #[allow(clippy::collapsible_match)]
            match self {
                Self::Normal { k: kc, v: vc } => {
                    if try_kv_append_dual_metal(kc, vc, k, v)? {
                        let out_k = kc.current_data()?;
                        let out_v = vc.current_data()?;
                        return Ok((out_k.unwrap(), out_v.unwrap()));
                    }
                }
                Self::Rotating { k: kc, v: vc } => {
                    if let Some((rk, rv)) = try_kv_append_rotating_metal(kc, vc, k, v)? {
                        return Ok((rk, rv));
                    }
                }
                _ => {}
            }
        }
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        // f16 KV on CPU halves attention memory traffic; kernels read it with native
        // fp16 NEON and accumulate in f32. INFERENCE_RS_CPU_KV_F32=1 restores f32 storage.
        let (k, v) =
            if k.device().is_cpu() && k.dtype() == inference_tensor::DType::F32 && cpu_kv_f16() {
                (
                    k.to_dtype(inference_tensor::DType::F16)?,
                    v.to_dtype(inference_tensor::DType::F16)?,
                )
            } else {
                (k, v)
            };
        let (out_k, out_v) = match self {
            Self::Normal { k: kc, v: vc } => {
                kc.append(&k)?;
                vc.append(&v)?;
                (kc.current_data()?, vc.current_data()?)
            }
            Self::Rotating { k: kc, v: vc } => {
                let out_k = kc.append(&k)?;
                let out_v = vc.append(&v)?;
                (Some(out_k), Some(out_v))
            }
            Self::Shared { owner } => {
                inference_tensor::bail!(
                    "attempted to append KV data to shared cache owned by layer {owner}"
                );
            }
        };
        let k = match out_k {
            None => {
                let mut shape = k.dims().to_vec();
                match self {
                    Self::Normal { k, .. } => shape[k.dim] = 0,
                    Self::Rotating { k, .. } => shape[k.dim] = 0,
                    Self::Shared { .. } => unreachable!(),
                }
                Tensor::zeros(shape, k.dtype(), k.device())?
            }
            Some(k) => k,
        };
        let v = match out_v {
            None => {
                let mut shape = v.dims().to_vec();
                match self {
                    Self::Normal { v, .. } => shape[v.dim] = 0,
                    Self::Rotating { v, .. } => shape[v.dim] = 0,
                    Self::Shared { .. } => unreachable!(),
                }
                Tensor::zeros(shape, v.dtype(), v.device())?
            }
            Some(v) => v,
        };
        Ok((k, v))
    }

    pub fn current_seq_len(&self) -> usize {
        match self {
            Self::Normal { k, .. } => k.current_seq_len(),
            Self::Rotating { k, .. } => k.current_seq_len(),
            Self::Shared { .. } => 0,
        }
    }

    pub fn snapshot(&self) -> Result<KvCacheSnapshot> {
        match self {
            Self::Normal { k, v } => Ok(KvCacheSnapshot::Normal {
                k: k.snapshot(),
                v: v.snapshot(),
            }),
            Self::Rotating { k, v } => Ok(KvCacheSnapshot::Rotating {
                k: k.snapshot()?,
                v: v.snapshot()?,
            }),
            Self::Shared { owner } => Ok(KvCacheSnapshot::Shared { owner: *owner }),
        }
    }

    pub fn can_append_from_snapshot(
        &self,
        snapshot: &KvCacheSnapshot,
        base_len: usize,
        append_len: usize,
        max_context_len: usize,
    ) -> bool {
        if base_len + append_len > max_context_len {
            return false;
        }
        match (self, snapshot) {
            (
                Self::Normal { k, v },
                KvCacheSnapshot::Normal {
                    k: k_snapshot,
                    v: v_snapshot,
                },
            ) => {
                k.current_seq_len() == base_len
                    && v.current_seq_len() == base_len
                    && k_snapshot.current_seq_len == base_len
                    && v_snapshot.current_seq_len == base_len
                    && k.can_append_from_snapshot(k_snapshot, append_len)
                    && v.can_append_from_snapshot(v_snapshot, append_len)
            }
            (
                Self::Rotating { k, v },
                KvCacheSnapshot::Rotating {
                    k: k_snapshot,
                    v: v_snapshot,
                },
            ) => {
                k.current_seq_len() == base_len
                    && v.current_seq_len() == base_len
                    && k_snapshot.current_seq_len == base_len
                    && v_snapshot.current_seq_len == base_len
                    && k.can_append_from_snapshot(k_snapshot, append_len)
                    && v.can_append_from_snapshot(v_snapshot, append_len)
            }
            (
                Self::Shared { owner },
                KvCacheSnapshot::Shared {
                    owner: snapshot_owner,
                },
            ) => owner == snapshot_owner,
            _ => false,
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Normal { k, v } => {
                k.reset();
                v.reset();
            }
            Self::Rotating { k, v } => {
                k.reset();
                v.reset();
            }
            Self::Shared { .. } => {}
        }
    }

    /// Returns Ok if the length reassignment was successful, otherwise returns Err.
    pub fn set_len(&mut self, len: usize) -> inference_tensor::Result<()> {
        match self {
            Self::Normal { k, v } => {
                k.set_len(len)?;
                v.set_len(len)?;
                Ok(())
            }
            Self::Rotating { k, v } => {
                k.set_len(len)?;
                v.set_len(len)?;
                Ok(())
            }
            Self::Shared { .. } => Ok(()),
        }
    }

    pub fn try_set_len(&self, len: usize) -> inference_tensor::Result<()> {
        match self {
            Self::Normal { k, v } => {
                k.try_set_len(len)?;
                v.try_set_len(len)?;
                Ok(())
            }
            Self::Rotating { k, v } => {
                k.try_set_len(len)?;
                v.try_set_len(len)?;
                Ok(())
            }
            Self::Shared { .. } => Ok(()),
        }
    }

    pub fn is_rotating(&self) -> bool {
        matches!(self, Self::Rotating { .. })
    }

    pub fn is_shared(&self) -> bool {
        matches!(self, Self::Shared { .. })
    }
}

#[derive(Debug, Clone)]
pub struct NormalCache(pub Vec<KvCache>);

#[derive(Debug)]
pub enum NormalCacheType {
    Normal { max_seq_len: usize },
    SlidingWindow { window: usize },
    Shared { owner: usize },
}

impl NormalCache {
    /// The number of tokens to grow the cache by
    pub const CACHE_GROW_SIZE: usize = 512;

    pub fn new(len: usize, max_seq_len: usize) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self(vec![
            KvCache::new_normal(
                2,
                max_seq_len,
                Self::CACHE_GROW_SIZE
            );
            len
        ])))
    }

    pub fn new_sliding(
        len: usize,
        max_seq_len: usize,
        sliding_window: Option<usize>,
    ) -> Arc<Mutex<Self>> {
        match sliding_window {
            Some(sliding_window) => Arc::new(Mutex::new(Self(vec![
                KvCache::new_rotating(
                    2,
                    sliding_window,
                    Self::CACHE_GROW_SIZE
                );
                len
            ]))),
            None => Arc::new(Mutex::new(Self(vec![
                KvCache::new_normal(
                    2,
                    max_seq_len,
                    Self::CACHE_GROW_SIZE
                );
                len
            ]))),
        }
    }

    pub fn from_types(types: Vec<NormalCacheType>) -> Arc<Mutex<Self>> {
        let mut caches = Vec::new();
        for ty in types {
            match ty {
                NormalCacheType::Normal { max_seq_len } => {
                    caches.push(KvCache::new_normal(2, max_seq_len, Self::CACHE_GROW_SIZE));
                }
                NormalCacheType::SlidingWindow { window } => {
                    caches.push(KvCache::new_rotating(2, window, Self::CACHE_GROW_SIZE));
                }
                NormalCacheType::Shared { owner } => {
                    caches.push(KvCache::new_shared(owner));
                }
            }
        }
        Arc::new(Mutex::new(Self(caches)))
    }
}

#[derive(Debug, Clone)]
pub struct Cache {
    cache: Arc<Mutex<LayerCaches>>,
    draft_cache: Arc<Mutex<LayerCaches>>,
}

impl Cache {
    pub fn new(len: usize) -> Self {
        Self {
            cache: Arc::new(Mutex::new(vec![None; len])),
            draft_cache: Arc::new(Mutex::new(vec![None; len])),
        }
    }

    pub fn lock(&self) -> MutexGuard<'_, LayerCaches> {
        get_mut_arcmutex!(self.cache)
    }

    fn clear_poison(&self) {
        self.cache.clear_poison();
        self.draft_cache.clear_poison();
    }

    pub fn draft_lock(&self) -> MutexGuard<'_, LayerCaches> {
        get_mut_arcmutex!(self.draft_cache)
    }
}

#[cfg(feature = "metal")]
fn try_kv_append_dual_metal(
    kc: &mut single_cache::SingleCache,
    vc: &mut single_cache::SingleCache,
    k_src: &Tensor,
    v_src: &Tensor,
) -> Result<bool> {
    use inference_tensor::{Storage, backend::BackendStorage};

    // Layout requirements: dim=2, rank=4, source [b=1, n_kv, src_seq, head_dim],
    // dst (cache) [b=1, n_kv, max_seq, head_dim], both BF16/F16/F32.
    if kc.dim != 2 || vc.dim != 2 {
        return Ok(false);
    }
    if k_src.rank() != 4 || v_src.rank() != 4 {
        return Ok(false);
    }
    if !matches!(
        k_src.dtype(),
        inference_tensor::DType::BF16 | inference_tensor::DType::F16 | inference_tensor::DType::F32
    ) {
        return Ok(false);
    }
    if k_src.dtype() != v_src.dtype() {
        return Ok(false);
    }
    if k_src.shape() != v_src.shape() {
        return Ok(false);
    }
    let (b, n_kv, src_seq, head_dim) = k_src.dims4()?;
    if b != 1 {
        return Ok(false);
    }
    if kc.current_seq_len + src_seq > kc.capacity_seq_len {
        return Ok(false);
    }
    if vc.current_seq_len + src_seq > vc.capacity_seq_len {
        return Ok(false);
    }
    if kc.current_seq_len != vc.current_seq_len {
        return Ok(false);
    }
    if kc.all_data.is_none() || vc.all_data.is_none() {
        // First call: let the slow path allocate the cache buffers.
        return Ok(false);
    }
    let k_dst = kc.all_data.as_ref().unwrap();
    let v_dst = vc.all_data.as_ref().unwrap();
    if k_dst.shape() != v_dst.shape() {
        return Ok(false);
    }
    let max_seq = k_dst.dim(2)?;
    if k_dst.dims4()? != (b, n_kv, max_seq, head_dim) {
        return Ok(false);
    }
    if !k_dst.is_contiguous() || !v_dst.is_contiguous() {
        return Ok(false);
    }

    let (k_src_s, k_src_l) = k_src.storage_and_layout();
    let (v_src_s, v_src_l) = v_src.storage_and_layout();
    let (k_dst_s, _) = k_dst.storage_and_layout();
    let (v_dst_s, _) = v_dst.storage_and_layout();
    let (
        Storage::Metal(k_src_m),
        Storage::Metal(v_src_m),
        Storage::Metal(k_dst_m),
        Storage::Metal(v_dst_m),
    ) = (&*k_src_s, &*v_src_s, &*k_dst_s, &*v_dst_s)
    else {
        return Ok(false);
    };

    let device = k_src_m.device().clone();
    let encoder = device.command_encoder()?;
    encoder.set_label("kv-append-dual");

    inference_quant::metal_kernels::call_kv_append_dual(
        device.device(),
        &encoder,
        inference_quant::metal_kernels::Kernels::global(),
        k_src.dtype(),
        k_src_m.buffer(),
        k_src_l.start_offset() * k_src.dtype().size_in_bytes(),
        v_src_m.buffer(),
        v_src_l.start_offset() * v_src.dtype().size_in_bytes(),
        k_dst_m.buffer(),
        v_dst_m.buffer(),
        head_dim,
        n_kv,
        src_seq,
        max_seq,
        kc.current_seq_len,
    )
    .map_err(inference_tensor::Error::wrap)?;

    kc.current_seq_len += src_seq;
    vc.current_seq_len += src_seq;
    Ok(true)
}

#[cfg(feature = "metal")]
fn try_kv_append_rotating_metal(
    kc: &mut rotating_cache::RotatingCache,
    vc: &mut rotating_cache::RotatingCache,
    k_src: &Tensor,
    v_src: &Tensor,
) -> Result<Option<(Tensor, Tensor)>> {
    use inference_tensor::{Storage, backend::BackendStorage};

    // One token into the slack past the window, as the generic append would write it; relocating the window when
    // the buffer is full, and everything else, falls back.
    if kc.dim != 2 || vc.dim != 2 {
        return Ok(None);
    }
    if k_src.rank() != 4 || v_src.rank() != 4 {
        return Ok(None);
    }
    if !matches!(
        k_src.dtype(),
        inference_tensor::DType::BF16 | inference_tensor::DType::F16 | inference_tensor::DType::F32
    ) || k_src.dtype() != v_src.dtype()
    {
        return Ok(None);
    }
    if k_src.shape() != v_src.shape() {
        return Ok(None);
    }
    let (b, n_kv, src_seq, head_dim) = k_src.dims4()?;
    if b != 1 || src_seq != 1 {
        return Ok(None);
    }
    if kc.all_data.is_none() || vc.all_data.is_none() {
        return Ok(None);
    }
    if kc.current_seq_len != vc.current_seq_len
        || kc.write_pos != vc.write_pos
        || kc.capacity_seq_len != vc.capacity_seq_len
        || kc.write_pos >= kc.capacity_seq_len
    {
        return Ok(None);
    }
    let k_dst = kc.all_data.as_ref().unwrap().clone();
    let v_dst = vc.all_data.as_ref().unwrap().clone();
    if !k_dst.is_contiguous() || !v_dst.is_contiguous() {
        return Ok(None);
    }
    let capacity = kc.capacity_seq_len;
    if k_dst.dims4()? != (b, n_kv, capacity, head_dim)
        || v_dst.dims4()? != (b, n_kv, capacity, head_dim)
    {
        return Ok(None);
    }
    let slot = kc.write_pos;

    {
        let (k_src_s, k_src_l) = k_src.storage_and_layout();
        let (v_src_s, v_src_l) = v_src.storage_and_layout();
        let (k_dst_s, _) = k_dst.storage_and_layout();
        let (v_dst_s, _) = v_dst.storage_and_layout();
        let (
            Storage::Metal(k_src_m),
            Storage::Metal(v_src_m),
            Storage::Metal(k_dst_m),
            Storage::Metal(v_dst_m),
        ) = (&*k_src_s, &*v_src_s, &*k_dst_s, &*v_dst_s)
        else {
            return Ok(None);
        };

        let device = k_src_m.device().clone();
        let encoder = device.command_encoder()?;
        encoder.set_label("kv-append-rotating");

        inference_quant::metal_kernels::call_kv_append_dual(
            device.device(),
            &encoder,
            inference_quant::metal_kernels::Kernels::global(),
            k_src.dtype(),
            k_src_m.buffer(),
            k_src_l.start_offset() * k_src.dtype().size_in_bytes(),
            v_src_m.buffer(),
            v_src_l.start_offset() * v_src.dtype().size_in_bytes(),
            k_dst_m.buffer(),
            v_dst_m.buffer(),
            head_dim,
            n_kv,
            src_seq,
            capacity,
            slot,
        )
        .map_err(inference_tensor::Error::wrap)?;
    }

    for cache in [&mut *kc, &mut *vc] {
        cache.current_seq_len += src_seq;
        cache.write_pos += src_seq;
    }
    let k_out = kc.current_data()?.expect("allocated above");
    let v_out = vc.current_data()?.expect("allocated above");
    kc.last_append_result = Some(k_out.clone());
    vc.last_append_result = Some(v_out.clone());
    Ok(Some((k_out, v_out)))
}

#[cfg(all(test, feature = "metal"))]
#[allow(clippy::cast_precision_loss)]
mod metal_tests {
    use inference_tensor::{Device, Tensor};

    use super::{KvCache, NormalCache};

    const WINDOW: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 8;
    // not a multiple of the window, so the window's oldest token is not at a slot `position % WINDOW` would name
    const PROMPT: usize = 6;

    // Each position's value is the position itself
    fn tokens(start: usize, len: usize, device: &Device) -> inference_tensor::Result<Tensor> {
        Tensor::arange(start as f32, (start + len) as f32, device)?
            .reshape((1, 1, len, 1))?
            .broadcast_as((1, KV_HEADS, len, HEAD_DIM))?
            .contiguous()
    }

    // Decode steps past the slack, so the window relocates as well as taking the fused append
    #[test]
    fn metal_rotating_decode_keeps_the_last_window_in_order() -> inference_tensor::Result<()> {
        let metal = Device::new_metal(0)?;
        let mut cache = KvCache::new_rotating(2, WINDOW, WINDOW);
        cache.append(&tokens(0, PROMPT, &metal)?, &tokens(0, PROMPT, &metal)?)?;
        for pos in PROMPT..PROMPT + 3 * NormalCache::CACHE_GROW_SIZE {
            let (k, v) = cache.append(&tokens(pos, 1, &metal)?, &tokens(pos, 1, &metal)?)?;
            let want = ((pos + 1 - WINDOW)..=pos)
                .map(|p| p as f32)
                .collect::<Vec<_>>();
            for kv in [k, v] {
                let got = kv
                    .narrow(1, 0, 1)?
                    .narrow(3, 0, 1)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert_eq!(got, want, "window after position {pos}");
            }
        }
        Ok(())
    }

    // One KV head leaves the retained window contiguous, and one longer than the slack overlaps where it moves to
    #[test]
    fn metal_rotating_window_moves_over_itself() -> inference_tensor::Result<()> {
        const LONG_WINDOW: usize = 4 * NormalCache::CACHE_GROW_SIZE;
        let metal = Device::new_metal(0)?;
        let mut wrong = Vec::new();
        for head_dim in [1, 64, 256] {
            let tokens = |start: usize, len: usize| {
                Tensor::arange(start as f32, (start + len) as f32, &metal)?
                    .reshape((1, 1, len, 1))?
                    .broadcast_as((1, 1, len, head_dim))?
                    .contiguous()
            };
            let mut cache = KvCache::new_rotating(2, LONG_WINDOW, LONG_WINDOW);
            cache.append(&tokens(0, LONG_WINDOW)?, &tokens(0, LONG_WINDOW)?)?;
            // the first grows the buffer, the second fills it and the third moves the window
            let mut end = LONG_WINDOW;
            for len in [1, NormalCache::CACHE_GROW_SIZE, 1] {
                cache.append(&tokens(end, len)?, &tokens(end, len)?)?;
                end += len;
            }
            let want = tokens(end - LONG_WINDOW, LONG_WINDOW)?;
            for kv in [cache.k()?, cache.v()?] {
                let kv = kv.expect("the cache holds the window");
                let off = kv.sub(&want)?.abs()?.flatten_all()?.max(0)?;
                let off = off.to_scalar::<f32>()?;
                if off > 0. {
                    wrong.push((head_dim, off));
                }
            }
        }
        assert!(wrong.is_empty(), "(head dim, tokens off): {wrong:?}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{windowed_kv_capacities, windowed_kv_checkpoint_capacity, windowed_kv_slots};

    // Live slots follow the served sequences; retained prefixes stop at the GDN snapshots a restore also needs
    #[test]
    fn windowed_kv_capacities_follow_the_served_sequences_and_gdn_snapshots() {
        assert_eq!(windowed_kv_capacities(4, 9, 16), (5, 8));
        assert_eq!(windowed_kv_capacities(1, 9, 4), (2, 4));
        assert_eq!(windowed_kv_capacities(16, 17, 16), (17, 16));
        assert_eq!(windowed_kv_capacities(4, 9, 0), (5, 0));
    }

    #[test]
    fn prefix_checkpoint_capacity_includes_transactional_staging() -> inference_tensor::Result<()> {
        assert_eq!(windowed_kv_checkpoint_capacity(0)?, 0);
        assert_eq!(windowed_kv_checkpoint_capacity(16)?, 17);
        assert!(windowed_kv_checkpoint_capacity(usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn windowed_kv_slots_count_live_retained_and_staging_windows() {
        assert_eq!(windowed_kv_slots(4, 9, 16), 5 + 8 + 1);
        assert_eq!(windowed_kv_slots(4, 9, 0), 5);
        assert_eq!(windowed_kv_slots(2, 4, 2), 3 + 2 + 1);
    }
}
